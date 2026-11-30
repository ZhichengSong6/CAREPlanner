"""Recover actual R1 publications and compare matched scene/repeat observation opportunities."""

import argparse
import bisect
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from diagnose_r1_actions import action_sequence, compare
from slow_motion_attribution import messages
from score_replacement_evidence import grid_index


def compact(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"))


def csv_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: compact(v) if isinstance(v, (list, dict, tuple)) else v
                    for k, v in row.items()
                }
            )


def generation_outcomes(trace, win):
    transactions = {}
    refused = {}
    for e in trace:
        f = e["fields"]
        stage = e["stage"]
        token = f.get("observation_token")
        if stage == "local_r1_refused" and token:
            refused.setdefault(token, []).append(
                dict(
                    wall_s=e["monotonic_s"] - win["start_monotonic_s"],
                    reason=f.get("reason"),
                    mode_epoch=f.get("mode_epoch"),
                )
            )
        gen = f.get("generation_event_id")
        if not gen or stage not in (
            "generation_started",
            "generated",
            "scheduled",
            "near_prefix_materialized",
        ):
            continue
        row = transactions.setdefault(
            gen,
            dict(
                generation=gen,
                stages=[],
                tokens=[],
                cells=[],
                start_s=None,
                end_s=None,
                issued_s=[],
                native_refusal_after_issue=[],
                outcome="unresolved",
            ),
        )
        elapsed = e["monotonic_s"] - win["start_monotonic_s"]
        row["stages"].append(stage)
        if token and token not in row["tokens"]:
            row["tokens"].append(token)
        if f.get("points"):
            row["cells"] = sorted([list(grid_index(x)) for x in f["points"]])
        if stage == "generation_started":
            row.update(
                start_s=elapsed,
                source_trajectory_stamp_ns=f.get("source_trajectory_stamp_ns"),
                obligation_id=f.get("obligation_id"),
            )
        if stage == "generated":
            row["end_s"] = elapsed
        if stage == "scheduled":
            row["issued_s"].append(elapsed)
    for row in transactions.values():
        if row["issued_s"]:
            row["outcome"] = "published"
            row["native_refusal_after_issue"] = [
                e
                for t in row["tokens"]
                for e in refused.get(t, [])
                if e["wall_s"] >= min(row["issued_s"])
            ]
        elif row["end_s"] is not None:
            row["outcome"] = "generated_token_without_matching_publication"
        elif row["start_s"] is not None:
            row["outcome"] = "started_without_generation_result_in_window"
        else:
            row["outcome"] = "partially_observed_generation"
    return list(transactions.values())


def source_frontiers(archive, trace, win):
    """Join observed objective selection and obsolescence to the native audit AND bundle sequence."""
    result = {}
    for encoded in archive.open("run/candidate_vbc_active_set_bundle.csv"):
        if not encoded[:1].isdigit():
            continue
        r = encoded.decode().rstrip().split(",")
        received = int(r[0])
        if received < win["start_ros_ns"] or received > win["end_ros_ns"]:
            continue
        prefix = r[1].split("_")
        if len(prefix) != 5 or prefix[:3] != ["care", "vbc", "v1"]:
            raise ValueError("Unrecognized VBC bundle identity")
        source, seq = map(int, prefix[-2:])
        n = int(float(r[7]))
        points = r[8 : 8 + 3 * n]
        if len(points) != 3 * n:
            raise ValueError("Truncated real VBC bundle")
        for i in range(0, len(points), 3):
            cell = tuple(grid_index(list(map(float, points[i : i + 3]))))
            key = source, seq, cell
            if key in result:
                continue
            result[key] = dict(
                audit_stamp_ns=source,
                bundle_seq=seq,
                cell=cell,
                receipt_ns=received,
                dispositions=[],
                obsolete=[],
            )
    for e in trace:
        f = e["fields"]
        ident = f.get("vbc_identity") or {}
        if not isinstance(ident, dict):
            continue
        if "trajectory_stamp_ns" not in ident or "bundle_seq" not in ident:
            continue
        source, seq = int(ident["trajectory_stamp_ns"]), int(ident["bundle_seq"])
        if e["stage"] == "near_prefix_partition":
            for d in f.get("decisions", []):
                for k in ("focus_points", "deferred_points"):
                    for point in d.get(k, []):
                        record = result.get((source, seq, tuple(grid_index(point))))
                        if record is None:
                            continue
                        record["dispositions"].append(
                            dict(
                                kind=k,
                                relative_wall_s=e["monotonic_s"]
                                - win["start_monotonic_s"],
                            )
                        )
        elif e["stage"] == "pending_work_obsolete":
            for (r, s, _), record in result.items():
                if (r, s) == (source, seq):
                    record["obsolete"].append(
                        dict(
                            reason=f.get("reason"),
                            phase=f.get("phase"),
                            relative_wall_s=e["monotonic_s"] - win["start_monotonic_s"],
                            actual_observation_completed=f.get(
                                "actual_observation_completed"
                            ),
                        )
                    )
    return list(result.values())


def samples(stage, tag, source=None, *, registered_repeat=None, registered_scene=None):
    source = source or stage / "window_inputs" / tag
    rec = json.loads((source / "baseline/runs" / (tag + ".json")).read_text())
    result = rec["result"]
    if not result["valid_window"]:
        raise ValueError("A failed preflight cannot enter the score")
    win = result["benchmark_window"]
    rt = source / "baseline/fixed/runtime"
    trace_path = rt / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")
    trace_data = trace_path.read_bytes()
    trace = sorted(
        (
            v
            for v in map(json.loads, trace_data.splitlines())
            if win["start_monotonic_s"] <= v["monotonic_s"] <= win["end_monotonic_s"]
            and win["start_ros_s"] <= v["ros_s"] <= win["end_ros_s"]
        ),
        key=lambda v: v["monotonic_s"],
    )
    actions = action_sequence(trace, win)
    for a in actions:
        a["product"] = "issued_command"
    generation = Counter(e["stage"] for e in trace)
    count_file = stage / "window_scores" / (tag + ".json")
    if count_file.is_file():
        g = json.loads(count_file.read_text())["guards"]
        if (len(actions), generation["local_r1_observation_direction"]) != (
            g["r1_directions_published"],
            g["r1_calls"],
        ):
            raise ValueError(
                tag + " actual publish count disagrees with official scorer"
            )
    for a, z in zip(actions, (e for e in trace if e["stage"] == "scheduled")):
        if a["token"] != z["fields"]["observation_token"]:
            raise ValueError(tag + " lost token identity")
    archive = next(rt.glob("*RESULT*.zip"))
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    if result["archive_sha256"] != archive_hash:
        raise ValueError(tag + " archived benchmark SHA mismatch")
    native = []
    with ZipFile(archive) as z:
        sourced = source_frontiers(z, trace, win)
        for n, attrs in {
            "tracker_summary": ["execution_state", "source", "execution_stamp_ns"],
            "local_planner_summary": [
                "event",
                "plan_request_reason",
                "final_vbc_hold",
                "candidate_replacement_pending",
                "query_stamp_ns",
            ],
        }.items():
            stream = [
                (t, {k: f[k] for k in attrs if k in f}) for t, f in messages(z, n)
            ]
            native.append(([r[0] for r in stream], [r[1] for r in stream]))
    causes = []
    stages = {
        "pending_work_obsolete",
        "final_vbc_recovery",
        "local_r1_refused",
        "generated",
        "generation_started",
        "local_r1_reached_unseen",
        "local_r1_observation_direction",
        "unscheduled",
        "scheduled",
    }
    for e in trace:
        if e["stage"] not in stages:
            continue
        fields = e["fields"]
        causes.append(
            dict(
                stage=e["stage"],
                wall_s=e["monotonic_s"] - win["start_monotonic_s"],
                ros_ns=round(e["ros_s"] * 1e9),
                **{
                    k: fields[k]
                    for k in (
                        "reason",
                        "generation_event_id",
                        "observation_token",
                        "obligation_id",
                        "source_trajectory_stamp_ns",
                        "vbc_identity",
                        "points",
                        "sensor",
                        "local_direction",
                    )
                    if k in fields
                },
            )
        )
    anchors = (
        [(0.0, win["start_ros_s"])]
        + [(e["monotonic_s"] - win["start_monotonic_s"], e["ros_s"]) for e in trace]
        + [(win["end_monotonic_s"] - win["start_monotonic_s"], win["end_ros_s"])]
    )
    return dict(
        tag=tag,
        repeat=case_repeat(tag) if registered_repeat is None else registered_repeat,
        scene=("empty" if "empty" in tag else "height_clutter") if registered_scene is None else registered_scene,
        win=win,
        scheduled=len(actions),
        computations=generation["local_r1_observation_direction"],
        independent_guard_count=count_file.is_file(),
        archive_sha256=archive_hash,
        observation_sha256=hashlib.sha256(trace_data).hexdigest(),
        native=native,
        causes=causes,
        anchors=anchors,
        actions=actions,
        generations=generation_outcomes(trace, win),
        source_frontiers=sourced,
    )


def at(slot, measured):
    anchors = measured["anchors"]
    times = [v[0] for v in anchors]
    if slot < times[0] or slot > times[-1]:
        return dict(status="outside_real_window")
    i = max(0, min(len(times) - 2, bisect.bisect_right(times, slot) - 1))
    lo, hi = anchors[i : i + 2]
    ros = round(
        1e9
        * (
            lo[1]
            if hi[0] == lo[0]
            else lo[1] + (hi[1] - lo[1]) * (slot - lo[0]) / (hi[0] - lo[0])
        )
    )
    result = dict(
        status="same_elapsed_task_time",
        mapped_ros_ns=ros,
        clock_bracket_wall_s=[lo[0], hi[0]],
    )
    for label, (ts, vals) in zip(("tracker", "planner"), measured["native"]):
        j = bisect.bisect_right(ts, ros) - 1
        result[label] = (
            dict(stamp_ns=ts[j], age_s=(ros - ts[j]) * 1e-9, **vals[j])
            if j >= 0
            else None
        )
    result["active_token"] = next(
        (
            a["token"]
            for a in reversed(measured["actions"])
            if a["valid_from_ros_ns"] <= ros < a["valid_until_ros_ns"]
        ),
        None,
    )
    result["observed_events_in_250ms"] = [
        e for e in measured["causes"] if abs(e["wall_s"] - slot) <= 0.25
    ]
    return result


def pair(old, new):
    output = []
    for a, b in zip(old["actions"], compare(old["actions"], new["actions"])):
        context = at(a["wall_from_s"], new)
        related = [x for x in new["generations"] if x["cells"] == a["grid_cells"]]
        footprint = []
        for cell in a["grid_cells"]:
            actual = [
                x for x in new.get("source_frontiers", ()) if x["cell"] == tuple(cell)
            ]
            reasons = Counter(v["reason"] for x in actual for v in x["obsolete"])
            categories = Counter(v["kind"] for x in actual for v in x["dispositions"])
            footprint.append(
                dict(
                    cell=cell,
                    real_native_bundles=len(actual),
                    target_or_deferred_receipts=dict(categories),
                    obsoleted_source_receipts=dict(reasons),
                    example_audit_bundle_ids=[
                        [x["audit_stamp_ns"], x["bundle_seq"]] for x in actual[:3]
                    ],
                )
            )
        blockers = [
            {
                "generation": x["generation"],
                "outcome": x["outcome"],
                "start_s": x["start_s"],
                "issued_s": x["issued_s"],
                "direct_post_issue_refusal": x["native_refusal_after_issue"],
            }
            for x in related
        ]
        output.append(
            dict(
                reference=old["tag"],
                current=new["tag"],
                ordinal=a["request_id"],
                reference_wall_s=round(a["wall_from_s"], 6),
                reference_ros_ns=a["valid_from_ros_ns"],
                reference_token=a["token"],
                reference_cells=a["grid_cells"],
                reference_head=a["sensor"],
                reference_direction=a["direction"],
                reference_mask=a["mask"],
                reference_q=a["q_vis"],
                geometry_match=b["pairing"],
                match_region=b["same_region"],
                match_action=b["same_region_head_direction_mask"],
                exact_match=b["same_full_command"],
                same_cell_native_frontier_evidence=footprint,
                same_cell_generation_evidence=blockers,
                current_context=context,
            )
        )
    return output


def release_timing(root, stage, case, out):
    from audit_final_failure_recovery import score

    casefile = out / "windows" / (case["tag"] + ".json")
    details = json.loads(casefile.read_text()) if casefile.is_file() else {}
    if details.get("archive_sha256") != case["archive_sha256"]:
        details = score(root, stage, case["tag"], out)
    if details["archive_sha256"] != case["archive_sha256"]:
        raise ValueError("Independent liveness and observation archives differ")
    from audit_late_recovery import write_chains

    write_chains(root, stage, case, details, out)
    delayed = [
        (r["seq"], r["gate"], r["outcome"], r["wait_wall_s"], r["censor_lower_wall_s"])
        for r in details["final_failures"]
        if not r["within_2s"]
    ]
    onset = None
    if stage.name in ("g2", "g5"):
        from audit_start_refusal_recovery import score_onsets

        onset = score_onsets(root, stage, case, details, out)
    return dict(
        tag=case["tag"],
        physical_start_refusals=onset["physical_refusals"] if onset else None,
        refusals_joined_to_native_owner=onset["matched"] if onset else None,
        refusals_with_following_actual_work=onset["resolved"] if onset else None,
        L1_confirmed_s=details["L1_confirmed_s"],
        L1_possible_s=details["L1_possible_s"],
        L2_total=details["L2_total"],
        L2_within_2s=details["L2_within_2s"],
        late_or_censored=delayed,
        actual_start_source=details["actual_start_source"],
        archive_sha256=case["archive_sha256"],
    )


def summary(out, table, generations, pairs, liveness):
    groups = {}
    for row in table:
        groups.setdefault((row["configuration"], row["scene"]), []).append(row)
    result = [
        "# 实际发布的 R1 观测指令",
        "",
        "每条发布按本窗 scheduled 消息计一次，并核对原始归档哈希。逐窗表标明是否同时匹配独立计分器。每格按实验标签的重复 1、2、3 排列。",
        "",
        "| 配置 | 高度杂物，计算 / 发布 | 空场，计算 / 发布 |",
        "|---|---|---|",
    ]
    names = []
    for name, _ in groups:
        if name in names:
            continue
        names.append(name)
        cells = []
        for scene in ("height_clutter", "empty"):
            rows = sorted(groups.get((name, scene), []), key=lambda x: x["repeat"])
            values = {
                r["repeat"]: str(r["r1_calculated"]) + " / " + str(r["r1_published"])
                for r in rows
            }
            cells.append("、".join(values.get(r, "待采集") for r in (1, 2, 3)))
        result.append("| " + name + " | " + cells[0] + " | " + cells[1] + " |")
    result.extend(
        [
            "",
            "baseline_loaded 和 g2_loaded 是后台仍有 13 个旧 Gazebo 进程的物理有效窗。baseline 和 g2 采用清理后的同种子对照，三个旧窗各自保留配对。G5 按真实运行的视角节点源码与原生规划器二进制哈希归组。[两套各十二窗的逐窗分母](load_cohorts.csv)",
            "",
            "[逐窗分母与文件哈希](r1_by_window.csv) · [每条已发指令、时刻、目标格和关节目标](actual_publications.csv)",
            "",
            "## 空场逐窗归因",
            "",
            "下表给出各次 60 秒窗中的原始调度结果。同一代可以产生多个续行动作。生成的新代仍可能在原义务排队期间一直未发布。同一 token 有原生拒绝回执时，按回执给出下游门的原因。跨运行在相同墙秒遇到某个门，只能证明该时刻门处于活动状态。",
            "",
            "| 窗口 | 发布 | 发布过的代 | 已生成、窗内未发布的代 | 已发布 token 的原生拒绝原因和次数 |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for row in sorted(
        [r for r in table if r["scene"] == "empty"],
        key=lambda x: (names.index(x["configuration"]), x["repeat"]),
    ):
        tg = row["tag"]
        gs = [r for r in generations if r["window"] == tg]
        reasons = Counter(
            x["reason"] for r in gs for x in r["directly_matched_later_refusal"]
        )
        failures = (
            ", ".join(k + " × " + str(v) for k, v in reasons.most_common())
            or "无可匹配回执"
        )
        result.append(
            f"| {tg} | {row['r1_published']} | {sum(r['outcome'] == 'published' for r in gs)} | {sum(r['outcome'] == 'generated_token_without_matching_publication' for r in gs)} | {failures} |"
        )
    result.extend(
        [
            "",
            "[逐次原始生成和发布去向](generation_dispositions.csv) · [每个原生拒绝格在同一审核和 bundle 上的选择、延后与替代原因](source_frontier_dispositions.csv) · [旧指令的墙钟和 ROS 时刻、当前窗可匹配指令、原生门与同格候选](reference_publication_comparison.csv)",
            "",
            "原始空场六窗的 R1 实际发布数为 13–16。第六轮空场还保留了每个已发布 token 的选头、实际回波、候选、最终核准历史，以及原始六窗的逐条对照。[第六轮详细归因](../../612_round6/f4/new_window_comparison.md)",
        ]
    )
    if liveness:
        result.extend(
            [
                "",
                "## 新窗的真实规划恢复",
                "",
                "| 窗口 | 静默时间下界–上界（墙秒） | 最终拒绝后 2 秒内起算或具名终止 |",
                "|---|---:|---:|",
            ]
        )
        for r in liveness:
            den = r["L2_total"]
            l2 = f"{r['L2_within_2s']} / {den}" if den else "无终审失败"
            result.append(
                f"| {r['tag']} | {r['L1_confirmed_s']:.3f}–{r['L1_possible_s']:.3f} | {l2} |"
            )
        result.append("\n[逐窗分母、晚到与截尾](liveness_by_window.csv) · [每次超时的真实审核格、R1 身份、替代请求和保持原因](late_recovery_chains/)")
        if any(r["physical_start_refusals"] is not None for r in liveness):
            result.append(
                "\nG2 另按记录包中的执行起步拒绝、同一签发轨迹的规划器回执及后续实际起算做关联。"
                "可恢复的 start_refused_hold 继续计入静默。[逐次起步回执](execution_start_refusals/)"
            )
    (out / "r1_and_liveness.md").write_text("\n".join(result) + "\n")


def case_repeat(tag):
    return int(re.search(r"(?:clutter|empty)(\d+)(?:retry\d+)?$", tag)[1])


def configuration_of(stage, tag, source_digest=None, planner_digest=None):
    # Physical receiver proof validates these three windows; the controlled load differs from their repeats.
    if tag in {"c617btclutter1", "c617btempty1", "c617g2clutter1"}:
        return stage + "_loaded"
    if stage == "g5":
        configured = {
            "b0a29e03ee64bbcf71d7a3621f480dd7d78cd6fda4bc50b367b661285d05b1a9": "g5",
            "0718ff3ed0d825f506f0c7c7ab51623b1f4079a238fdf3b1961c14f4c385c58f": "g5r",
        }
        if source_digest is not None:
            group = configured.get(source_digest, "g5_source_" + source_digest[:12])
            if planner_digest == "4cefb0a2dcbee10c74d98bf2b27d374c43542907ce64f37b40a91ac993af616e":
                return group + "_bounded"
            if planner_digest is not None and planner_digest != "afc2a79ba81ae9959247b81a75e9ad470770e5f922aedb057738eee0010c39f3":
                return group + "_planner_" + planner_digest[:12]
            return group
        return re.fullmatch(r"c617(g5[a-z0-9]*?)(?:clutter|empty)\d+(?:retry\d+)?", tag)[1]
    if stage == "g2" and tag.startswith("c617g2dup"):
        return "g2_duplicate_replan"
    return stage


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--workspace",
        type=Path,
        help="Score L1/L2 of completed round-seven windows on the existing physical clock",
    )
    options = cli.parse_args()
    base = options.study
    out = options.out
    out.mkdir(parents=True, exist_ok=True)
    liveness = []
    excluded = []
    data = {}
    table = []
    emitted = []
    generations = []
    frontiers = []
    dirs = [
        ("historical_" + n, base / "612_round6" / n) for n in ("base", "f1", "f2", "f3")
    ]
    dirs += [(n, base / "612_round7" / n) for n in ("baseline", "g2", "g5")]
    for stage_name, stage in dirs:
        directory = stage / "window_scores"
        tags = {file.stem for file in directory.glob("*.json")}
        if options.workspace and not stage_name.startswith("historical"):
            prefix = {"g5": "c617g5", "g2": "c617g2", "baseline": "c617b"}[stage_name]
            tags.update(path.name for path in (options.workspace / ".runtime_tmp").glob(prefix + "*")
                        if re.search(r"(?:clutter|empty)\d+(?:retry\d+)?$", path.name)
                        and (path / "supervisor.cleanup.json").is_file())
        for tag in sorted(tags):
            if tag.startswith("c616owner"):
                continue
            case_root = stage / "window_inputs" / tag
            if not case_root.is_dir() and options.workspace:
                case_root = options.workspace / ".runtime_tmp" / tag
            if not (case_root / "supervisor.cleanup.json").is_file():
                continue
            run = case_root / "baseline/runs" / (tag + ".json")
            if not run.is_file():
                continue
            receipt = json.loads(run.read_bytes())
            if not receipt.get("result", {}).get("valid_window"):
                continue
            guard = directory / (tag + ".json")
            if guard.is_file() and not json.loads(guard.read_text())["guards"]["valid_window"]:
                continue
            objective = case_root / "baseline/fixed/runtime/src/care_visibility_cdf/scripts/viewpoint_goal.py"
            objective_sha = hashlib.sha256(objective.read_bytes()).hexdigest() if stage_name == "g5" else None
            planner_sha = None
            if stage_name == "g5":
                executable = "devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node"
                planner_sha = hashlib.sha256((case_root / "baseline/fixed/runtime" / executable).read_bytes()).hexdigest()
                deployed = json.loads((case_root / "deployment.json").read_bytes())["handoff_612_changes"][executable]
                if deployed != planner_sha:
                    raise ValueError(tag + " recorded and deployed planner hashes differ")
            name = configuration_of(stage_name, tag, objective_sha, planner_sha)
            if not name.startswith("historical"):
                from run_baseline import verify_calibration_controller

                real = receipt["result"]["benchmark_window"]["actuator_readiness"]
                try:
                    verify_calibration_controller(receipt)
                except ValueError as mismatch:
                    individual = out / "windows" / (tag + ".json")
                    if individual.is_file():
                        archive_dir = out / "excluded"
                        archive_dir.mkdir(exist_ok=True)
                        individual.replace(archive_dir / individual.name)
                    excluded.append(dict(tag=tag, configuration=name, reason=str(mismatch),
                                         receiver_counts=real["receiver_counts"],
                                         controller_application=real.get("controller_application"),
                                         archive_sha256=receipt["result"]["archive_sha256"]))
                    continue
            case = samples(stage, tag) if (stage / "window_inputs" / tag).is_dir() else samples(stage, tag, case_root)
            if options.workspace and not name.startswith("historical"):
                liveness.append(
                    dict(configuration=name, **release_timing(options.workspace.resolve(), stage, case, out))
                )
            key = (name, case["scene"], case["repeat"])
            if key in data:
                raise ValueError(f"Two valid trials for {key}")
            data[key] = case
            table.append(
                dict(
                    configuration=name,
                    tag=tag,
                    scene=case["scene"],
                    repeat=case["repeat"],
                    r1_calculated=case["computations"],
                    r1_published=case["scheduled"],
                    independently_scored=case["independent_guard_count"],
                    g5_goal_source_sha256=objective_sha,
                    g5_deployed_planner_sha256=planner_sha,
                    publication_ordinals=[a["request_id"] for a in case["actions"]],
                    distinct_tokens=len({a["token"] for a in case["actions"]}),
                    archive_sha256=case["archive_sha256"],
                    trace_sha256=case["observation_sha256"],
                )
            )
            for g in case["source_frontiers"]:
                frontiers.append(dict(configuration=name, window=tag, **g))
            for g in case["generations"]:
                generations.append(
                    dict(
                        configuration=name,
                        window=tag,
                        generation=g["generation"],
                        cells=g["cells"],
                        source_trajectory_stamp_ns=g.get("source_trajectory_stamp_ns"),
                        start_s=g["start_s"],
                        generated_s=g["end_s"],
                        published_s=g["issued_s"],
                        tokens=g["tokens"],
                        outcome=g["outcome"],
                        directly_matched_later_refusal=g["native_refusal_after_issue"],
                    )
                )
            for a in case["actions"]:
                emitted.append(
                    dict(
                        configuration=name,
                        window=tag,
                        ordinal=a["request_id"],
                        wall_s=a["wall_from_s"],
                        ros_ns=a["valid_from_ros_ns"],
                        token=a["token"],
                        grid_cells=a["grid_cells"],
                        head=a["sensor"],
                        direction=a["direction"],
                        q=a["q_vis"],
                        mask=a["mask"],
                        native_received=len(a["native_received"]),
                        end_reason=a["end_reason"],
                    )
                )
    original_empty = [
        samples(base / "612_round2", "c612" + s + "empty" + str(r))
        for r in (1, 2, 3)
        for s in "bt"
    ]
    pairings = []
    for (stage, scene, repeat), case in data.items():
        prior = (
            "historical_base"
            if stage.startswith("historical")
            else "historical_f2"
            if stage in ("baseline", "baseline_loaded")
            else "baseline_loaded" if stage == "g2_loaded" else "baseline"
        )
        if stage != prior and (prior, scene, repeat) in data:
            pairings += pair(data[prior, scene, repeat], case)
        if stage in ("baseline", "g2") and (stage + "_loaded", scene, repeat) in data:
            pairings += pair(data[stage + "_loaded", scene, repeat], case)
        if scene == "empty" and not stage.startswith("historical"):
            for reference in original_empty:
                pairings += pair(reference, case)
    # The original empty-seed-1 G2 window shares the clean background of the other nine,
    # but its paired original baseline was loaded. Retain both explicit, physical comparisons.
    explicit_cohorts = {}
    for scene in ("height_clutter", "empty"):
        for repeat in (1, 2, 3):
            baseline = data.get(("baseline", scene, repeat))
            g2 = data.get(("g2", scene, repeat))
            original_baseline = data.get(("baseline_loaded", scene, repeat), baseline)
            original_g2 = data.get(("g2_loaded", scene, repeat), g2)
            for cohort, old, new in (("original", original_baseline, original_g2), ("clean", baseline, g2)):
                if old and new:
                    explicit_cohorts.setdefault((old["tag"], new["tag"]), []).append(cohort)
                    if not any(r["reference"] == old["tag"] and r["current"] == new["tag"] for r in pairings):
                        pairings.extend(pair(old,new))
    for comparison in pairings:
        comparison["paired_load_cohorts"] = explicit_cohorts.get((comparison["reference"], comparison["current"]), [])
    csv_rows(out / "excluded_windows.csv", excluded)
    csv_rows(out / "r1_by_window.csv", table)
    csv_rows(out / "actual_publications.csv", emitted)
    csv_rows(out / "reference_publication_comparison.csv", pairings)
    csv_rows(out / "source_frontier_dispositions.csv", frontiers)
    csv_rows(out / "generation_dispositions.csv", generations)
    # The original and uniform-load views share nine physical windows. Preserve each raw denominator.
    views = []
    for row in table:
        group = row["configuration"]
        if group not in ("baseline", "g2", "baseline_loaded", "g2_loaded"):
            continue
        tag = row["tag"]
        metrics = next((v for v in liveness if v["tag"] == tag), {})
        for cohort in (("original",) if group.endswith("_loaded") else
                       ("clean",) if "clean" in tag else ("clean", "original")):
            views.append(dict(cohort=cohort, configuration=group.split("_")[0], tag=tag,
                              scene=row["scene"], repeat=row["repeat"], r1=row["r1_published"],
                              L1_confirmed_s=metrics.get("L1_confirmed_s"), L1_possible_s=metrics.get("L1_possible_s"),
                              L2_within_2s=metrics.get("L2_within_2s"), L2_total=metrics.get("L2_total"),
                              archive_sha256=row["archive_sha256"]))
    csv_rows(out / "load_cohorts.csv", views)
    if liveness:
        csv_rows(out / "liveness_by_window.csv", liveness)
    else:
        # A controller identity exclusion can remove the last provisional trial.
        (out / "liveness_by_window.csv").write_text("tag,L1_confirmed_s,L1_possible_s,L2_total,L2_within_2s\n")
    summary(out, table, generations, pairings, liveness)
    (out / "attribution_notes.json").write_text(
        json.dumps(
            dict(
                stage_counts=dict(Counter(row["configuration"] for row in table)),
                api="scheduled with a real R1 observation token",
                matching="Full floating-point command, or same grid/head/direction/mask, or same grid. Equal elapsed trial time is descriptive only; only same-run explicit rejection/ownership receipts establish a blocking event.",
                original_empty_R1_counts={
                    r["tag"]: r["scheduled"] for r in original_empty
                },
                comparisons=len(pairings),
                publications=len(emitted),
                excluded_windows=excluded,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
