"""Score the separately registered C5r cohort against each original C5 and empty B4 seed."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from c_stage_report import (
    assemble,
    cohort_gates,
    controls,
    distribution,
    ensure_scores,
    load_if,
    pair_key,
    read,
    registered,
    save,
    STUDY,
)


def compare_owners(current, original, statuses, digest):
    physical = [
        r for r in statuses.get("margin_events", {}).get("events", []) if "cap_mps" in r
    ]
    solver = statuses.get("processes", {}).get("solver", {})
    binaries = {v["executable_sha256"] for v in solver.get("owners", {}).values()}
    return dict(
        scene=current["scene"],
        repeat=current["repeat"],
        seed=current["seed"],
        original=original,
        revised=current,
        actual_solver_sha256=list(sorted(binaries)),
        expected_solver_sha256=digest,
        actual_solver_hash_verified=binaries == {digest} if binaries else None,
        native_scp_iterations=len(physical),
        native_interval_max_rows=sum(
            r.get("speed_support") == "interval_joint_max" and r.get("rows") == "686"
            for r in physical
        ),
        native_interval_model_verified=all(
            r.get("speed_support") == "interval_joint_max" and r.get("rows") == "686"
            for r in physical
        )
        if physical
        else None,
    )


def overview(root, tags, collect):
    directory = root / STUDY
    out = directory / "c5r/c_metrics"
    out.mkdir(parents=True, exist_ok=True)
    all_regs, excluded = registered(directory, ("b", "c5", "c5r"))
    selected = [
        x["accepted"]["tag"]
        for x in all_regs
        if x["stage"] == "c5r"
        and x["accepted"]
        and (not tags or x["accepted"]["tag"] in tags)
    ]
    if collect and selected:
        ensure_scores(root, directory, all_regs, selected)
    raw, _ = assemble(directory, all_regs)
    old = {pair_key(r): r for r in raw if r["group"] == "C5"}
    revised = [r for r in raw if r["group"] == "C5r"]
    binary = read(directory / "c/c4r/native_build.json")["binary_sha256"]
    pairs = []
    for r in revised:
        state = (
            load_if(directory / "c/processes" / (r["tag"] + ".json"))
            if r.get("tag")
            else {}
        )
        pair = compare_owners(r, old[pair_key(r)], state, binary)
        for side in ("original", "revised"):
            observation = pair[side]
            tag = observation.get("tag")
            if not tag:
                continue
            path = directory / "c/plan_funnel" / (tag + ".json")
            progression = load_if(path)
            if (
                collect
                and observation.get("solved_plans") is not None
                and not progression.get("held_sim_s_by_cause")
            ):
                from c_plan_funnel import score as score_plan_flow

                progression = score_plan_flow(root, directory / "c", tag)
            observation["native_progression"] = (
                {
                    k: progression[k]
                    for k in (
                        "counts",
                        "no_raw_reason_counts",
                        "held_sim_s_by_cause",
                        "named_stage_held_sim_s",
                        "held_while_solving_sim_s_by_plan_outcome",
                    )
                    if k in progression
                }
                if progression
                else None
            )
        if r.get("tag"):
            c4 = load_if(directory / "c/c4" / (r["tag"] + ".json"))
            pair["terminal_review_classes"] = c4.get("by_terminal_review")
            pair["confirmed_dynamic_terminals"] = (
                sum(
                    n
                    for k, n in c4.get("by_terminal_review", {}).items()
                    if k.startswith("dynamic_margin/")
                )
                if c4
                else None
            )
        pairs.append(pair)
    # Reuse unchanged preregistered C5 criteria with this *separate* cohort.
    arm = [dict(r, group="C5") for r in revised]
    controls_only = [r for r in raw if r["group"] in ("B4", "B5")]
    gates = {k: v for k, v in cohort_gates(arm).items() if "C5" in k}
    old_keys = (
        "m1",
        "m2_sim_s",
        "m11_position_m",
        "ready_idle_s",
        "c2_confirmed_failures",
        "q3_b4_delta_sim_s",
        "solved_margin_fraction_lo",
        "solved_margin_fraction_hi",
    )
    aggregate = {}
    for scene in ("baseline", "height_clutter"):
        blocks = [x for x in pairs if x["scene"] == scene]
        aggregate[scene] = {
            side: {
                k: distribution([row[side].get(k) for row in blocks]) for k in old_keys
            }
            for side in ("original", "revised")
        }
    result = dict(
        registered=len(revised),
        valid=sum(r["received"] for r in revised),
        paired_windows=pairs,
        original_vs_revised=aggregate,
        empty_b4_b5_controls=controls(controls_only + arm),
        gates=gates,
        invalid_attempts=[r for r in excluded if r["registration"]["group"] == "C5r"],
        scoring="Only the separately registered native interval-max SCP intervention changes. Scheme, 60 simulation seconds, C1–C4 definitions and protected final reviews are identical. C2 counts are the emitted 100 ms faults; ingress refusal never counts as processing. Q3 has an empty-only B4 control.",
    )
    save(out / "result.json", result)
    keys = (
        "actual_first_cdf_query_starts",
        "any_numerical_qp_solve_plans",
        "any_accepted_scp_solve_plans",
        "published_raw_plans",
        "received_review_plans",
        "gcdf_or_vbc_stage_plans",
        "terminal_reviews_in_window",
        "safe_commits_in_window",
        "no_raw_plan_count",
    )
    with (out / "plan_progression.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scene",
                "repeat",
                "seed",
                "version",
                "tag",
                *keys,
                "no_raw_reason_counts",
                "held_while_solving_sim_s_by_plan_outcome",
            ]
        )
        for pair in pairs:
            for side in ("original", "revised"):
                obs = pair[side]
                progress = obs.get("native_progression") or {}
                counts = progress.get("counts", {})
                writer.writerow(
                    [
                        obs["scene"],
                        obs["repeat"],
                        obs["seed"],
                        side,
                        obs["tag"],
                        *(counts.get(k) for k in keys),
                        json.dumps(
                            progress.get("no_raw_reason_counts"), sort_keys=True
                        ),
                        json.dumps(
                            progress.get("held_while_solving_sim_s_by_plan_outcome"),
                            sort_keys=True,
                        ),
                    ]
                )
    with (out / "per_window.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "scene",
                "repeat",
                "seed",
                "version",
                "tag",
                "Q1",
                "Q2",
                "Q3",
                "Q4_solved",
                "Q4_final",
                "solved",
                "terminal_review",
                "explicit_faults",
                "ready_idle_s",
                "B4_gcdf_delta_s",
                "margin_fraction_lo",
                "margin_fraction_hi",
                "M1",
                "M2",
                "M11_m",
            ]
        )
        for pair in pairs:
            for key in ("original", "revised"):
                r = pair[key]
                writer.writerow(
                    [
                        r["scene"],
                        r["repeat"],
                        r["seed"],
                        key,
                        r["tag"],
                        *(
                            r.get(v)
                            for v in (
                                "q1_pass",
                                "q2_pass",
                                "q3_pass",
                                "q4_solved_pass",
                                "q4_final_pass",
                                "solved_plans",
                                "native_terminals",
                                "c2_confirmed_failures",
                                "ready_idle_s",
                                "q3_b4_delta_sim_s",
                                "solved_margin_fraction_lo",
                                "solved_margin_fraction_hi",
                                "m1",
                                "m2_sim_s",
                                "m11_position_m",
                            )
                        ),
                    ]
                )
    lines = [
        "# C5r 原生区间限速配对结果",
        "",
        f"已登记 6 个场景与种子配对，已取得 {result['valid']} 个有效修订窗。每对保留原版 C5 的独立轨迹及审核结论。",
        "",
        "| 场景 | 重复 | 原版裕量拒绝／求解 | 修订版裕量拒绝／求解 | 原版 100 ms 违例 | 修订版 100 ms 违例 | 修订版相对 B4 的 GCDF 保持增量（仿真秒） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def interval(row):
        lo, hi = (row.get("solved_margin_fraction_" + s) for s in ("lo", "hi"))
        return "待计量" if lo is None else f"{lo:.1%}–{hi:.1%}"

    def number(x):
        return "待计量" if x is None else f"{x:g}"

    for p in pairs:
        a, b = p["original"], p["revised"]
        gcdf = (
            "空场配对"
            if b["scene"] != "baseline"
            else number(b.get("q3_b4_delta_sim_s"))
        )
        lines.append(
            f"| {b['scene']} | {b['repeat']} | {interval(a)} | {interval(b)} | {number(a.get('c2_confirmed_failures'))} | {number(b.get('c2_confirmed_failures'))} | {gcdf} |"
        )
    lines += [
        "",
        "逐窗两版的 Q1–Q4、实际进程 SHA、686 条区间约束是否真实启用，以及 M1、M2、M11 和源资料均可复核。[逐窗数据](per_window.csv) · [完整结果](result.json) · [修正和重放依据](../../c/c4r/replay_gate.json)",
        "",
        "### 规划启动到安全签发",
        "",
        "| 场景 | 重复 | 版本 | 真实启动 | 数值 QP 有解 | SCP 认可 | 发布原轨迹 | 进入 GCDF/VBC | 安全签发 | 无原轨迹 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pair in pairs:
        for side, title in (("original", "C5"), ("revised", "C5r")):
            obs = pair[side]
            counts = (obs.get("native_progression") or {}).get("counts", {})
            lines.append(
                "| "
                + " | ".join(
                    [obs["scene"], str(obs["repeat"]), title]
                    + [number(counts.get(keys[k])) for k in (0, 1, 2, 3, 5, 7, 8)]
                )
                + " |"
            )
    lines += [
        "",
        "真实启动以首条 CDF 查询为准。规划次数按不同 plan ID 计，签发按窗口内原生安全提交计。无原始轨迹的原因、其规划期间近静止保持时长及逐计划回执见[逐窗转换表](plan_progression.csv)和[逐计划记录](../../c/plan_funnel/)。",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", required=True, type=Path)
    cli.add_argument("--score", action="store_true")
    cli.add_argument("tags", nargs="*")
    a = cli.parse_args()
    print(json.dumps({"valid": overview(a.workspace, a.tags, a.score)["valid"]}))
