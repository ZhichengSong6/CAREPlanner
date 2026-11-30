"""Score only registered, armed round-11 windows and pair C5 with the corresponding B4 seed."""

import argparse
from collections import Counter
import csv
import hashlib
import gzip
import json
from pathlib import Path
from statistics import median


STUDY = Path(
    "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round11"
)


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def load_if(path):
    return read(path) if path.is_file() else {}


def registration_key(row):
    return tuple(row[k] for k in ("group", "kind", "case", "scene", "repeat", "seed"))


def registered(directory, stages=("b", "c5")):
    origins, failed = [], []
    for name in stages:
        stage = directory / name
        expected = {
            registration_key(row): row
            for row in read(stage / "preregistration.json")["rows"]
        }
        accepted = {}
        for file in sorted((stage / "attempts").glob("*.json")):
            for row in read(file):
                spec = row["registered"]
                key = registration_key(spec)
                if key not in expected or spec != expected[key]:
                    raise ValueError("Unregistered attempt in " + str(file))
                if not row["valid"]:
                    failed.append(
                        dict(
                            tag=row["tag"], outcome=row.get("reason"), registration=spec
                        )
                    )
                    continue
                if (
                    key in accepted
                    or not row.get("armed")
                    or not row.get("archive_sha256")
                ):
                    raise ValueError(
                        "Duplicate or incomplete formal evidence in " + str(file)
                    )
                accepted[key] = row
        for key, spec in expected.items():
            origins.append(dict(spec=spec, stage=name, accepted=accepted.get(key)))
    return origins, failed


def pair_key(spec):
    return tuple(spec[k] for k in ("kind", "case", "scene", "repeat", "seed"))


def ensure_scores(root, directory, originals, tags):
    from c1_hold_timeline import score as hold
    from c2_score_window import score as invariant
    from c2_invariant_dispositions import score as request_dispositions
    from c3_queue_score import score as queue
    from c3_admission_latency import score as review_latency
    from c4_rejection_causes import score as refusals
    from c4_native_plan_ids import prepare as plan_ids
    from c_audit_admission_expiry import score as expiry
    from c_intervention_provenance import record as intervention
    from c_group_diagnostics import measured_motion
    from c_intervention_provenance import file_hash

    out = directory / "c"
    b4 = {
        pair_key(r["spec"]): r["accepted"]["tag"]
        for r in originals
        if r["spec"]["group"] == "B4" and r["accepted"]
    }
    for r in originals:
        e = r["accepted"]
        if e is None or (tags and e["tag"] not in tags):
            continue
        tag, stage = e["tag"], directory / r["stage"]
        case = stage / "window_inputs" / tag
        if not case.is_dir():
            case = root / ".runtime_tmp" / tag
        (archive,) = (case / "baseline/fixed/runtime").glob("*live_" + tag + ".zip")
        source = out / "inputs" / (tag + ".json")
        source.parent.mkdir(exist_ok=True, parents=True)
        stat = archive.stat()
        fp = dict(
            archive=str(archive),
            bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            archive_sha256=e["archive_sha256"],
        )
        if load_if(source) != fp:
            sha = hashlib.sha256()
            with archive.open("rb") as fd:
                for block in iter(lambda: fd.read(4 * 1024 * 1024), b""):
                    sha.update(block)
            if sha.hexdigest() != e["archive_sha256"]:
                raise ValueError("Archive differs from registered window " + tag)
            save(source, fp)
        if not (stage / "timing" / tag / "task_clock.json").is_file():
            raise ValueError("Armed clock evidence missing for " + tag)
        if not load_if(out / "c1" / tag / "summary.json").get(
            "mode_qualified_latch_attribution"
        ):
            hold(root, stage, out / "c1", tag)
        motion_bounds = out / "physical_motion" / (tag + ".json")
        c1_source = out / "c1" / tag
        measured = read(c1_source / "summary.json")
        if load_if(motion_bounds).get("ticks_sha256") != measured["ticks_sha256"]:
            ticks = c1_source / "ticks.csv.gz"
            if file_hash(ticks) != measured["ticks_sha256"]:
                raise ValueError("Physical sampling record differs from C1 for " + tag)
            with gzip.open(ticks, "rt") as stream:
                values = measured_motion(
                    csv.DictReader(stream),
                    measured["window_start_ros_ns"],
                    measured["window_end_ros_ns"],
                )
            motion_bounds.parent.mkdir(exist_ok=True, parents=True)
            save(
                motion_bounds,
                dict(values, tag=tag, ticks_sha256=measured["ticks_sha256"]),
            )
        latency = out / "admission_review" / (tag + ".json")
        if r["spec"]["group"] in ("B4", "B5", "C5", "C5r") and not latency.is_file():
            measured = read(out / "c1" / tag / "summary.json")
            latency.parent.mkdir(exist_ok=True, parents=True)
            save(
                latency,
                review_latency(
                    archive,
                    stage / "timing" / tag,
                    tag,
                    measured["window_start_ros_ns"],
                    measured["window_end_ros_ns"],
                ),
            )
        if not (out / "lease_audit" / (tag + ".json")).is_file():
            expiry(root, stage, tag, out / "lease_audit")
        original = stage / "metrics" / tag / "window_scores" / (tag + ".json")
        f = out / "c4" / (tag + ".json")
        if not f.is_file():
            mapping = original if original.is_file() else None
            if mapping is None and r["spec"]["group"] in ("B5", "C5", "C5r"):
                mapping = plan_ids(
                    case / "baseline/fixed/runtime",
                    archive,
                    tag,
                    out / "plan_identities",
                )
            if mapping is not None:
                refusals(root, stage, tag, out / "c4", mapping)
        if r["stage"] not in ("c5", "c5r"):
            continue
        if not (out / "c2" / (tag + ".json")).is_file():
            invariant(root, stage, out / "c2", out / "c1", tag)
        if not (out / "c2_dispositions" / (tag + ".json")).is_file():
            request_dispositions(root, out, tag)
        f = out / "c3" / (tag + ".json")
        paired = b4.get(pair_key(r["spec"]))
        if not f.is_file() or (
            paired and not load_if(f)["hold"].get("matched_final_review_exposure")
        ):
            queue(root, stage, tag, out / "c1", paired, out / "c3")
        baseline = [
            load_if(out / "c4" / (a["accepted"]["tag"] + ".json"))
            for a in originals
            if a["spec"]["group"] == "B5"
            and a["spec"]["kind"] == "main"
            and a["accepted"]
        ]
        expected_margin = margin_dominates([b for b in baseline if b])[
            "margin_is_principal"
        ]
        receipt = out / "processes" / (tag + ".json")
        saved = load_if(receipt)
        if not saved or saved["processes"]["solver"]["expected"] != expected_margin:
            timeline = read(out / "c1" / tag / "summary.json")
            bounds = (timeline["window_start_ros_ns"], timeline["window_end_ros_ns"])
            receipt.parent.mkdir(parents=True, exist_ok=True)
            save(
                receipt,
                intervention(
                    root,
                    stage,
                    tag,
                    bounds,
                    expected_margin,
                    e.get("actual_process_evidence_sha256"),
                ),
            )


def distribution(values):
    values = [v for v in values if v is not None]
    return dict(
        n=len(values),
        median=median(values) if values else None,
        min=min(values) if values else None,
        max=max(values) if values else None,
    )


def margin_dominates(reports, required=3):
    counts = Counter()
    for r in reports:
        counts.update(r["by_terminal_review"])
    refused = {
        k: n for k, n in counts.items() if k not in ("signed", "safe_without_commit")
    }
    known_margin = sum(n for k, n in refused.items() if k.startswith("dynamic_margin/"))
    total = sum(refused.values())
    unknown = sum(
        n
        for k, n in refused.items()
        if k.startswith(("unresolved/", "unresolved_margin/"))
        or k == "occupied_floor_or_dynamic_margin"
    )
    others = Counter()
    for k, n in refused.items():
        if (
            k.startswith(("dynamic_margin/", "unresolved/", "unresolved_margin/"))
            or k == "occupied_floor_or_dynamic_margin"
        ):
            continue
        others[k.split("/", 1)[0]] += n
    largest = max(others.values(), default=0)
    complete = len(reports) == required and all(
        r["g2_speed_envelope_applied"] for r in reports
    )
    primary = None
    if complete and total:
        if known_margin > largest + unknown:
            primary = True
        elif known_margin + unknown < largest:
            primary = False
    return dict(
        registered_windows=required,
        scored_windows=len(reports),
        comparable=complete,
        total_refusals=total,
        confirmed_margin=known_margin,
        unresolved=unknown,
        named_other_causes=dict(others),
        fraction_of_refusals=None if not total else known_margin / total,
        margin_is_principal=primary,
        numerator_unit="distinct native terminal reviews",
    )


def assemble(directory, originals):
    rows, b5 = [], []
    out = directory / "c"
    for r in originals:
        spec, e = r["spec"], r["accepted"]
        row = dict(spec)
        row.update(tag=None if e is None else e["tag"], received=e is not None)
        if e is None:
            rows.append(row)
            continue
        tag = e["tag"]
        stage = directory / r["stage"]
        c1 = load_if(out / "c1" / tag / "summary.json")
        c2 = load_if(out / "c2" / (tag + ".json"))
        c3 = load_if(out / "c3" / (tag + ".json"))
        c4 = load_if(out / "c4" / (tag + ".json"))
        if c4 and spec["group"] == "B5" and spec["kind"] == "main":
            b5.append(c4)
        original = load_if(
            stage / "metrics" / tag / "window_scores" / (tag + ".json")
        ).get("metrics", {})
        motion = load_if(stage / "metrics" / tag / "dual_motion.json")
        direct = load_if(out / "physical_motion" / (tag + ".json"))
        motion_source = (
            "standard_dual_motion"
            if motion
            else "C1_measured_speed_bins"
            if direct
            else None
        )
        motion = motion or direct
        phys = load_if(stage / "metrics" / tag / "metrics.json")
        h = c3.get("hold", {})
        tol = c4.get("denominator_solved_dynamic_fraction")
        t_final = c4.get("denominator_final_review_dynamic_fraction")
        row.update(
            archive_sha256=e["archive_sha256"],
            rtf=e["rtf"],
            m0_strict_60sim=phys.get("M0_native_strict_inside_60sim"),
            m1=original.get("M1_on_time_fraction"),
            m1_on_time=original.get("M1_on_time"),
            m1_eligible=original.get("M1_eligible"),
            m2_sim_s=motion.get("M2_near_static_ros_s"),
            m2_source=motion_source,
            m2_from_c1_measured_s=direct.get("M2_near_static_ros_s"),
            m2_standard_minus_c1_s=(
                motion["M2_near_static_ros_s"] - direct["M2_near_static_ros_s"]
            )
            if motion_source == "standard_dual_motion" and direct
            else None,
            m2_lower_sim_s=(motion.get("M2_near_static_bounds_ros_s") or [None, None])[
                0
            ],
            m2_upper_sim_s=(motion.get("M2_near_static_bounds_ros_s") or [None, None])[
                1
            ],
            m11_position_m=e.get("final_position_error_m"),
            m11_orientation_rad=e.get("final_orientation_error_rad"),
            hold_s=c1.get("hold_sim_s"),
            missing_possible_hold_s=c1.get("missing_motion_or_tracker_possible_hold_s"),
            observed_coverage=c1.get("hold_cause_coverage"),
            conservative_coverage=c1.get(
                "conservative_coverage_if_all_missing_physically_held"
            ),
            ready_idle_s=c1.get("q2_ready_without_request_s"),
            q1_pass=c1.get("q1_pass"),
            c2_confirmed_failures=c2.get("event_counts", {}).get(
                "violated_and_requested", 0
            )
            if c2.get("events_in_window")
            else None,
            c2_unconfirmed_deadlines=c2.get("event_counts", {}).get(
                "unconfirmed_deadline_and_requested", 0
            )
            if c2.get("events_in_window")
            else None,
            q2_pass=c2.get("q2_pass"),
            q3_b4_delta_sim_s=h.get("delta_sim_s"),
            q3_pass=h.get("pass_q3"),
            solved_plans=c4.get("solved_plan_ids"),
            native_terminals=c4.get("terminal_reviews"),
            solved_margin_fraction_lo=tol[0] if tol else None,
            solved_margin_fraction_hi=tol[1] if tol else None,
            final_margin_fraction_lo=t_final[0] if t_final else None,
            final_margin_fraction_hi=t_final[1] if t_final else None,
            q4_solved_pass=c4.get("certified_q4_solved"),
            q4_final_pass=c4.get("certified_q4_final_reviews"),
        )
        if r["stage"] in ("c5", "c5r"):
            receipt = load_if(out / "processes" / (tag + ".json"))
            for role in ("request", "priority", "solver"):
                row["actual_" + role + "_flag_matches"] = (
                    receipt.get("processes", {}).get(role, {}).get("matches_expected")
                )
            row["native_scp_margin_iterations"] = (
                receipt.get("margin_events", {}).get("physical_constraint_events")
                if receipt.get("native_solver_log_sha256")
                else None
            )
        for cause, value in c1.get("exclusive_sim_s", {}).items():
            row["hold_" + cause + "_sim_s"] = value
        rows.append(row)
    return rows, margin_dominates(b5)


def controls(rows):
    groups = {}
    for group in ("B4", "B5", "C5"):
        observations = [
            r
            for r in rows
            if r["group"] == group
            and r["case"] == "014"
            and r["scene"] == "baseline"
            and r["kind"] == "main"
        ]
        groups[group] = {
            k: distribution([r.get(k) for r in observations])
            for k in (
                "m1",
                "m2_sim_s",
                "m2_lower_sim_s",
                "m2_upper_sim_s",
                "m11_position_m",
                "m11_orientation_rad",
            )
        }
    result = {}
    for name in ("B4", "B5"):
        gates = {}
        for measure in ("m1", "m2_sim_s"):
            a, b = (groups[x][measure] for x in ("C5", name))
            complete = a["n"] == b["n"] == 3
            bigger = measure == "m1"
            passed = None
            if complete:
                if bigger:
                    passed = a["median"] >= b["median"]
                else:
                    al, au, bl, bu = [
                        groups[g][m]["median"]
                        for g, m in (
                            ("C5", "m2_lower_sim_s"),
                            ("C5", "m2_upper_sim_s"),
                            (name, "m2_lower_sim_s"),
                            (name, "m2_upper_sim_s"),
                        )
                    ]
                    if None not in (al, au, bl, bu):
                        passed = True if au <= bl else False if al > bu else None
            outside = (
                (a["median"] > b["max"] if bigger else a["median"] < b["min"])
                if complete
                else None
            )
            effective = outside
            if complete and not bigger:
                high = groups["C5"]["m2_upper_sim_s"]["median"]
                low = groups["C5"]["m2_lower_sim_s"]["median"]
                control_low = groups[name]["m2_lower_sim_s"]["min"]
                control_high = groups[name]["m2_upper_sim_s"]["min"]
                effective = (
                    None
                    if None in (high, low, control_low, control_high)
                    else True
                    if high < control_low
                    else False
                    if low >= control_high
                    else None
                )
            gates[measure] = dict(
                meets_direction=passed,
                median_beyond_control_range=outside,
                effective_improvement_given_evidence=effective,
                interpretation=(
                    "insufficient evidence"
                    if not complete or effective is None
                    else "median improvement beyond control range"
                    if effective
                    else "median in control range"
                    if b["min"] <= a["median"] <= b["max"]
                    else "median beyond control range in worse direction"
                ),
            )
        result[name] = gates
    return dict(groups=groups, C5_contrasts=result)


def cohort_gates(rows):
    c5 = [r for r in rows if r["group"] == "C5"]
    empty = [r for r in c5 if r["kind"] == "main" and r["scene"] == "baseline"]
    cohorts = [
        ("Q1_B_controls", "q1_pass", [r for r in rows if r["stage"] == "b"]),
        ("Q1_C5_all", "q1_pass", c5),
        ("Q2_C5_all", "q2_pass", c5),
        ("Q3_C5_empty_paired_B4", "q3_pass", empty),
        ("Q4_C5_empty_per_solved_plan", "q4_solved_pass", empty),
        ("Q4_C5_empty_per_final_review", "q4_final_pass", empty),
    ]
    result = {}
    for name, field, group in cohorts:
        received = [r for r in group if r["received"]]
        flags = [r.get(field) for r in received]
        failures = [r["tag"] for r in received if r.get(field) is False]
        verdict = (
            False
            if failures
            else True
            if group and flags.count(True) == len(group)
            else None
        )
        result[name] = dict(
            registered=len(group),
            received=len(received),
            passed=flags.count(True),
            failed=len(failures),
            failed_tags=failures,
            unqualified_received=flags.count(None),
            pending=len(group) - len(received),
            all_pass=verdict,
        )
    return result


def markdown(directory, report):
    out = directory / "c"
    lines = [
        "# C 线保持与实时规划审核",
        "",
        "正式登记 {} 个窗口，已收到 {} 个有效窗口。".format(
            report["registered"], report["accepted"]
        ),
        "",
        "保持归因采用 10 ms 仿真格。机械臂实测最大关节速度 ≤0.01 rad/s 且跟踪器保持时，按同一时刻直接责任归到一项。覆盖率下界把可能在保持但缺实测的时间也纳入分母。",
        "",
        "| 组别 | 场景与用例 | 重复 | 有效窗 | 保持秒数 | 归因覆盖率下界 | 就绪无请求秒数 | 100 ms 违例 | Q3 配对差（秒） | 裕量拒绝／已求解上下界 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]

    def fmt(value):
        return "待取证" if value is None else "{:.3f}".format(value)

    for r in report["windows"]:
        if not r["received"]:
            continue
        lines.append(
            "| {} | {} {} | {} | {} | {} | {} | {} | {} | {} | {}–{} |".format(
                r["group"],
                r["case"],
                r["scene"],
                r["repeat"],
                r["tag"],
                fmt(r["hold_s"]),
                fmt(r["conservative_coverage"]),
                fmt(r["ready_idle_s"]),
                fmt(r["c2_confirmed_failures"]),
                fmt(r["q3_b4_delta_sim_s"]),
                fmt(r["solved_margin_fraction_lo"]),
                fmt(r["solved_margin_fraction_hi"]),
            )
        )
    lines += [
        "",
        "Q2 的正式违例计数来自 C5 活性监控。Q3 以同用例、场景、种子、重复序号配对 B4。障碍组只计活性。",
        "",
    ]
    for group in ("B4", "B5", "C5"):
        g = report["empty_case014"]["groups"][group]
        m1, m2 = g["m1"], g["m2_sim_s"]
        lines.append(
            "{} 空场 M1 为 {}（范围 {}–{}，n={}），M2 为 {} 仿真秒（范围 {}–{}，n={}）。".format(
                group,
                fmt(m1["median"]),
                fmt(m1["min"]),
                fmt(m1["max"]),
                m1["n"],
                fmt(m2["median"]),
                fmt(m2["min"]),
                fmt(m2["max"]),
                m2["n"],
            )
        )
    lines += [
        "",
        "| 指标和适用窗口 | 通过 | 未通过 | 已收到但未定 | 待收 | 组判定 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for title, result in report["cohort_gates"].items():
        verdict = (
            "通过"
            if result["all_pass"] is True
            else "未通过"
            if result["all_pass"] is False
            else "待取证"
        )
        lines.append(
            "| {} | {} | {} | {} | {} | {} |".format(
                title,
                result["passed"],
                result["failed"],
                result["unqualified_received"],
                result["pending"],
                verdict,
            )
        )
    gate = report["formal_B5_margin_activation"]
    lines += [
        "",
        "正式 B5 空场已完成归因 {}/{} 窗，记录终审拒绝 {} 个，其中有明确速度裕量证据 {} 个，原因未定 {} 个。".format(
            gate["scored_windows"],
            gate["registered_windows"],
            gate["total_refusals"],
            gate["confirmed_margin"],
            gate["unresolved"],
        ),
        "",
        "逐项分母与缺测界限见 [逐窗表](stage_comparison.csv) 和 [完整数据](stage_comparison.json)。分组结果提供 [保持时长中位数与范围](hold_by_group.csv)、[GCDF 双时钟队深与分位数](gcdf_queue_dual_clock.csv)、[GCDF/VBC 整阶段双时钟耗时](review_stage_dual_clock.csv)、[求解后结果与各自分母](postsolve_outcomes.csv)、[重复阻签的连杆与体素、距离与所需裕量](speed_margin_blockers.csv)、[C5 三项开关的实际进程与求解器迭代](processes/) 和 [第十轮同流程回放](round10_replay_summary.json)。",
    ]
    if (out / "c4r/replay_gate.json").is_file():
        replay = read(out / "c4r/replay_gate.json")
        numbers = replay["counts"]
        traced = [
            read(out / "c2_dispositions" / (tag + ".json"))
            for tag in replay["original_windows"]
        ]
        faults = sum(row["faults"] for row in traced)
        declined = sum(
            ev["first_callback_kept_queued"] is False
            for row in traced
            for ev in row["records"]
        )
        lines.extend(
            [
                "",
                f"原版 C5 六窗有 {numbers['final_wire_pure_check_same_class']} 次动态裕量拒绝在原图与送审轨迹上重现。{numbers['terminal_witness_mixed_components_select_larger_bin']} 次首个违规区间跨入了两个端点单算时均未到达的速度档。修正后有 {numbers['old_wire_fails_new_qp_constraint_on_terminal_link']} 条原始输出会在求解时被拦下。见[区间重放](c4r/replay_gate.json)和[逐轨迹样本](c4_sample_comparison/)。",
                "",
                f"原版六窗有 {faults} 次 100 ms 违例，随后的首个共享回调有 {declined} 次拒绝入队。原生回调未记录请求源身份。见[逐条请求](c2_dispositions/)和[修订版配对研究](../c5r/c_metrics/report.md)。",
            ]
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument(
        "--score",
        action="store_true",
        help="Score newly accepted tags before publishing the comparison",
    )
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    root = args.workspace.resolve()
    directory = root / STUDY
    out = directory / "c"
    originals, failed = registered(directory)
    if args.score:
        ensure_scores(root, directory, originals, args.tags)
    rows, gate = assemble(directory, originals)
    report = dict(
        registered=len(rows),
        accepted=sum(r["received"] for r in rows),
        windows=rows,
        prearm_or_invalid_attempts=failed,
        formal_B5_margin_activation=gate,
        empty_case014=controls(rows),
        cohort_gates=cohort_gates(rows),
        scope="All durations are simulation seconds unless marked. C5 obstacle windows score liveness. The B4 paired waiting control exists only in case014 empty. Missing measurements and zero denominators are retained as null.",
    )
    out.mkdir(exist_ok=True, parents=True)
    save(out / "stage_comparison.json", report)
    if args.score:
        from freeze_c5_selection import freeze

        freeze(directory, originals, gate)
    from c_group_diagnostics import diagnostics

    diagnostics(out, rows)
    markdown(directory, report)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (out / "stage_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    print(
        "{} / {} accepted; B5 margin activation {}".format(
            report["accepted"], len(rows), gate["margin_is_principal"]
        )
    )


if __name__ == "__main__":
    main()
