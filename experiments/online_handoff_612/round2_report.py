"""Publish the case014 relative-guard comparison, per-run release decisions and blocked-time table."""

import argparse
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from openpyxl import Workbook
from openpyxl.styles import Alignment
from openpyxl.utils import get_column_letter

from guardrails import apply, read, SCENES
from publish_study import display, metrics, ms, sheet, stat, table, ORIGINAL
from replacement_timing import measure, set_grant_metrics


STAGES = {"p1a": ("a", "P1a"), "dispatch": ("d", "P1a 修订")}
BLOCK_REASONS = (
    "replacement_pending",
    "replacement_trigger_pending",
    "state_evidence_retry_pending",
    "execution_response_blocked",
    "repair_no_progress_blocked",
    "final_vbc_no_progress_blocked",
    "safe_frontier_blocked",
    "prefix_selection_incompatible",
    "min_replan_interval",
    "missing_joint_state_or_reference",
)


def stage_decision(trials, base):
    refs = [x["timing"]["native_grants"]["distribution"]["p90"] for x in base]
    p90s = [x["timing"]["native_grants"]["distribution"]["p90"] for x in trials]
    r1_limit = 1.1 * median(x["timing"]["cycle_completion_wall_s"]["p90"] for x in base)
    m6_limit = median(x["score"]["metrics"]["M6_replacement_static_s"] for x in base)
    missing = [
        x["tag"] for x in trials if x["timing"]["native_grants"]["unserviced_50ms"]
    ]
    m4_valid = all(p is not None for p in p90s)
    primary = median(p90s) if m4_valid else None
    improved = m4_valid and primary < min(refs)
    if not m4_valid:
        noise = "处理事件不足"
    elif improved:
        noise = "中位数改善并低于基线范围"
    elif primary <= max(refs):
        noise = "差异在噪声内"
    else:
        noise = "中位数高于基线范围"
    upper = [x["timing"]["native_grants"]["p90_upper_bound_s"] for x in trials]
    checks = dict(
        m4_each_below_50ms=all(v is not None and v < 0.05 for v in upper),
        m4_improved_outside_baseline=improved,
        r1_cycle_p90_within_ten_percent=median(
            x["timing"]["cycle_completion_wall_s"]["p90"] for x in trials
        )
        <= r1_limit,
        m6_nondegraded=median(
            x["score"]["metrics"]["M6_replacement_static_s"] for x in trials
        )
        <= m6_limit,
        skips_each_below_five_percent=all(
            x["timing"]["skipped_fraction"] is not None
            and x["timing"]["skipped_fraction"] < 0.05
            for x in trials
        ),
        ticks_without_errors=all(x["timing"]["tick_errors"] == 0 for x in trials),
        absolute_all_zero=all(
            x["score"]["guardrail_absolute"]["passed"] for x in trials
        ),
        relative_each_inside_pool=all(
            x["score"]["guardrail_relative"]["within_range"] for x in trials
        ),
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        m4_effect=noise,
        m4_pool_s=stat(refs),
        m4_trial_s=stat(p90s),
        r1_limit_s=r1_limit,
        r1_windows_over_ten_percent=[
            x["tag"]
            for x in trials
            if x["timing"]["cycle_completion_wall_s"]["p90"] > r1_limit
        ],
        m6_limit_s=m6_limit,
        unserviced_windows=missing,
        relative_nondegraded_each=all(
            x["score"]["guardrail_relative"]["nondegraded"] for x in trials
        ),
        out_of_range={
            x["tag"]: [
                key
                for key, comp in x["score"]["guardrail_relative"]["metrics"].items()
                if comp["gated"] and not comp["within_range"]
            ]
            for x in trials
        },
    )


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def geometry_release(out, stages, groups):
    mask = read(out / "fixed_mount_voxels.json")
    clear = read(out / "link1_clearance_by_window.json")
    tags_pool = {r["tag"] for g in groups.values() for r in g if r["stage"] == "pool"}
    required = {"a3": set(ORIGINAL), "a3_repeats": tags_pool}
    for stage in stages:
        required["a3_" + stage] = {
            r["tag"] for g in groups.values() for r in g if r["stage"] == stage
        }
    checks = {}
    for folder, tags in required.items():
        evidence = read(out / folder / "case014_a3_cell_attribution.json")
        runs = evidence["inputs"]
        checks[folder] = dict(
            windows=len(runs),
            cells=len(evidence["cells"]),
            classifications=evidence["class_counts"],
            complete={r["tag"] for r in runs} == tags
            and all(
                r.get("status") == "complete"
                and r.get("geometry_urdf_sha256") == mask["urdf_sha256"]
                for r in runs
            ),
            verified=sum(evidence["class_counts"].get(k, 0) for k in ("a", "b"))
            == len(evidence["cells"])
            and not evidence["class_counts"].get("c", 0),
            candidate_margins_m=sorted(
                {r["candidate_margin_m"] for r in runs if "candidate_margin_m" in r}
            ),
            execution_margins_m=sorted(
                {r["execution_margin_m"] for r in runs if "execution_margin_m" in r}
            ),
        )
    windows = clear["windows"]
    link1_ok = (
        len(mask["case014_four_indices"]) == 4
        and mask["urdf_sha256"] == clear["urdf_sha256"]
        and tags_pool <= set(windows)
        and all(min(windows[t]["min_gap_to_whole_cell_m"]) > 0 for t in tags_pool)
    )
    return dict(
        a2_precheck_pass=link1_ok,
        a3=checks,
        passed=link1_ok
        and all(x["complete"] and x["verified"] for x in checks.values()),
    )


def summarize(root, out, stages):
    prev = out.parent / "612"
    pool = read(out / "guardrail_pool.json")
    groups = {}
    by_tag = {}
    ref_groups = {}
    decisions = {}
    for stage in ["pool", *stages]:
        for short, scene in SCENES.items():
            cname = "障碍" if short == "clutter" else "空场"
            name = ("基线池" if stage == "pool" else STAGES[stage][1]) + "·" + cname
            tags = (
                pool[scene]["tags"]
                if stage == "pool"
                else [f"c612{STAGES[stage][0]}{short}{i}" for i in range(1, 4)]
            )
            group = []
            for tag in tags:
                trial = (
                    prev / "window_inputs" / tag
                    if stage == "pool"
                    else root / ".runtime_tmp" / tag
                )
                if not trial.is_dir():
                    trial = out / "window_inputs" / tag
                score = read(out / "window_scores" / (tag + ".json"))
                audit = read(out / "a2" / (tag + ".json"))
                receipt = read(trial / "baseline/runs" / (tag + ".json"))
                archive = next(
                    (trial / "baseline/fixed/runtime").glob("*live_" + tag + ".zip")
                )
                with ZipFile(archive) as z:
                    goal = json.loads(z.read("run/goal_stop_status.json"))
                apply(
                    score,
                    audit,
                    pool,
                    receipt["result"]["strict_success"],
                    goal.get("success_elapsed_wall_s"),
                )
                timing = measure(root, trial, tag, stage != "pool")
                set_grant_metrics(score["metrics"], timing)
                save(out / "timing" / (tag + ".json"), timing)
                row = dict(
                    tag=tag,
                    stage=stage,
                    scene=scene,
                    score=score,
                    timing=timing,
                    audit=audit,
                )
                group.append(row)
                by_tag[tag] = row
            groups[name] = group
            if stage == "pool":
                ref_groups[scene] = group
            else:
                decisions[name] = stage_decision(group, ref_groups[scene])
    return groups, decisions, by_tag


def metric_rows(groups):
    windows = {}
    for name, group in groups.items():
        for r in group:
            timing = r["timing"]
            v = metrics(r["score"])
            issued = timing["native_grants"]
            m4 = issued["distribution"]
            v.update(
                {
                    "接收记录起点→grant_received 日志 p90，ms": ms(
                        timing["grants"]["milestones"]["grant_log_s"]["p90"]
                    ),
                    "接收记录→首次报告已有种子证据不足 p90，ms": ms(
                        timing["grants"]["milestones"]["first_seed_wait_report_s"][
                            "p90"
                        ]
                    ),
                    "M4 替代获准→首次处理 p50，ms": ms(m4["p50"]),
                    "M4 替代获准→首次处理 p90，ms": ms(m4["p90"]),
                    "接收记录→首次处理 p90，ms": ms(
                        timing["grants"]["distribution"]["p90"]
                    ),
                    "M4 含未服务慢尾的 p90 上界，ms": ms(issued["p90_upper_bound_s"]),
                    "接收记录→首次证实种子稳定 p90，ms": ms(
                        timing["grants"]["milestones"]["first_stable_seed_s"]["p90"]
                    ),
                    "接收记录→首次取得发布锁 p90，ms": ms(
                        timing["grants"]["milestones"]["first_publication_lock_s"][
                            "p90"
                        ]
                    ),
                    "接收记录→原生成器得到稳定种子 p90，ms": ms(
                        timing["grants"]["milestones"]["generation_seed_ready_s"]["p90"]
                    ),
                    "M4 超过 50 ms 仍未服务的请求": len(issued["unserviced_50ms"]),
                    "M4 窗末不足 50 ms 截尾": len(issued["right_censored"]),
                    "R1 循环完成间隔 p50，ms": ms(
                        timing["cycle_completion_wall_s"]["p50"]
                    ),
                    "R1 循环完成间隔 p90，ms": ms(
                        timing["cycle_completion_wall_s"]["p90"]
                    ),
                    "R1 循环完成间隔 p99，ms": ms(
                        timing["cycle_completion_wall_s"]["p99"]
                    ),
                    "R1 循环相对20ms ROS抖动 p90，ms": ms(
                        timing["cycle_abs_jitter_from_20ms_ros_s"]["p90"]
                    ),
                    "R1 直接测得的起始间隔 p90，ms": ms(
                        timing["cycle_start_wall_s"]["p90"]
                    ),
                    "替代 tick 耗时 p50，ms": ms(timing["tick_wall_s"]["p50"]),
                    "替代 tick 耗时 p99，ms": ms(timing["tick_wall_s"]["p99"]),
                    "替代 tick 数": timing["tick_count"]
                    if r["stage"] != "pool"
                    else None,
                    "替代 tick 跳过比例，%": 100 * timing["skipped_fraction"]
                    if timing["skipped_fraction"] is not None
                    else None,
                    "替代 tick 异常": timing["tick_errors"]
                    if r["stage"] != "pool"
                    else None,
                }
            )
            windows[r["tag"]] = v
    return windows


def write_report(root, out, stages):
    groups, decisions, by_tag = summarize(root, out, stages)
    geometry = geometry_release(out, stages, groups)
    last_stage = STAGES[stages[-1]][1]
    release = geometry["passed"] and all(
        d["passed"] for k, d in decisions.items() if k.startswith(last_stage + "·")
    )
    windows = metric_rows(groups)
    book = Workbook()
    book.remove(book.active)
    intro = sheet(book, "读表", ["项目", "说明"])
    notes = [
        (
            "实验",
            "原始 case014 和相同种子。每场基线池为 611 配置三次＋仅加 P0 计量三次，各候选配置另跑三次。所有标量以窗口计，显示中位数 [最小值, 最大值]。",
        ),
        (
            "M4",
            "起点统一为 C++ 授权时刻，由已签发的墙钟期限减 10 s 恢复。终点取首次处理事件，历史记录不足时另标已发生授权相关工作的上界。窗末不足 50 ms 的未服务请求单列，其余按慢端上界判 p90。接收端旧代码在取得锁后记时，调度修订在回调入口记时，其数据单列。",
        ),
        (
            "R1 周期",
            "基线和新窗同取 waypoint_summary 的 c47_visibility_acquisition 循环完成发布，用原记录的 ROS/墙钟锚点换算。新窗额外直接测循环开始、tick 耗时与锁竞争。",
        ),
        (
            "A2",
            "固定连杆部分单列；运动连杆覆盖掩码仍报告几何违规，另列其中无观测支持的数量。原 611 两窗各有9个始终受支持的安装关节格被运动连杆包络触及。",
        ),
        (
            "相对护栏",
            "按原始计数和每场基线范围判断；固定支撑只对照。另报有利方向单侧比较和运动样本数，便于区分观测变化与样本量变化。",
        ),
        (
            "放行",
            "M4 每窗 <50 ms 且阶段中位数低于基线范围。R1 p90 以场景中位数比基线池，M6 中位数不得升高。跳过率、绝对护栏、相对范围逐窗判断。",
        ),
        (
            "M0",
            "用原达标判据、60 s 墙钟、完整绝对护栏和相对非劣重算；本轮阶段放行与 M0 独立。",
        ),
        (
            "归档",
            "完整每窗 M0–M11、A/B/C/D/E/U 两种口径、轨迹时间线及曲线在 window_scores。A3 的原 20 个、复跑 98 个和新窗口各有独立取证表。",
        ),
    ]
    for row in notes:
        intro.append(row)
    w = sheet(book, "放行", ["阶段与场景", "通过", "主指标效应", "验收项", "结果"])
    w.append(["进入 P1b", release, None, "A2 与 A3 的几何证据完整", geometry["passed"]])
    for name, dec in decisions.items():
        for key, val in dec["checks"].items():
            w.append([name, dec["passed"], dec["m4_effect"], key, val])
    table(
        book,
        "A3 证据覆盖",
        [
            dict(
                组=k,
                窗口数=d["windows"],
                窗口体素数=d["cells"],
                证据完整=d["complete"],
                a=d["classifications"].get("a", 0),
                b=d["classifications"].get("b", 0),
                c=d["classifications"].get("c", 0),
                未决=d["cells"]
                - sum(d["classifications"].get(i, 0) for i in ("a", "b", "c")),
                在线候选膨胀毫米=", ".join(
                    str(1000 * m) for m in d["candidate_margins_m"]
                ),
                在线执行膨胀毫米=", ".join(
                    str(1000 * m) for m in d["execution_margins_m"]
                ),
            )
            for k, d in geometry["a3"].items()
        ],
    )
    w = sheet(book, "M0–M11 和计时", ["指标", *groups])
    for key in next(iter(windows.values())):
        w.append(
            [
                key,
                *[
                    display(stat([windows[r["tag"]][key] for r in g]))
                    for g in groups.values()
                ],
            ]
        )
    effects = []
    higher_prefixes = ("M0 60", "M1 刹车")
    lower_prefixes = (
        "M2 近静止",
        "M2 常规保持",
        "M3 ≥1",
        "M3 最长",
        "M4 替代获准",
        "M6 等替代",
        "M8 本请求安全提交 p",
        "M11 最终",
        "R1 循环完成间隔 p90",
    )
    for group, rows in groups.items():
        if rows[0]["stage"] == "pool":
            continue
        baseline = groups["基线池·" + group.split("·")[1]]
        for name in windows[rows[0]["tag"]]:
            if not name.startswith(higher_prefixes + lower_prefixes):
                continue
            base = stat([windows[r["tag"]][name] for r in baseline])
            sample = stat([windows[r["tag"]][name] for r in rows])
            if base["median"] is None or sample["median"] is None:
                continue
            improved = (
                sample["median"] > base["max"]
                if name.startswith(higher_prefixes)
                else sample["median"] < base["min"]
            )
            inside = base["min"] <= sample["median"] <= base["max"]
            judgement = (
                "改善超出基线范围"
                if improved
                else "差异在噪声内"
                if inside
                else "恶化超出基线范围"
            )
            effects.append(
                dict(
                    组=group,
                    指标=name,
                    基线中位=base["median"],
                    基线低=base["min"],
                    基线高=base["max"],
                    新中位=sample["median"],
                    新低=sample["min"],
                    新高=sample["max"],
                    判定=judgement,
                )
            )
    table(book, "中位数与基线范围", effects)
    table(
        book,
        "逐窗数值",
        [
            {"配置": r["stage"], "场景": r["scene"], "窗口": tag, **windows[tag]}
            for tag, r in by_tag.items()
        ],
    )
    w = sheet(book, "相对护栏", ["指标", "用途", *groups])
    for key, ref in next(iter(by_tag.values()))["score"]["guardrail_relative"][
        "metrics"
    ].items():
        w.append(
            [
                key,
                "计入放行" if ref["gated"] else "固定支撑单列",
                *[
                    display(
                        stat(
                            [
                                x["score"]["guardrail_relative"]["metrics"][key][
                                    "value"
                                ]
                                for x in g
                            ]
                        )
                    )
                    for g in groups.values()
                ],
            ]
        )
    table(
        book,
        "每窗护栏",
        [
            dict(
                配置=r["stage"],
                场景=r["scene"],
                窗口=t,
                指标=k,
                用于放行=v["gated"],
                数值=v["value"],
                基线中位=v["baseline"]["median"],
                基线低=v["baseline"]["min"],
                基线高=v["baseline"]["max"],
                在范围内=v["within_range"],
                单侧非劣=v["nondegraded"],
            )
            for t, r in by_tag.items()
            for k, v in r["score"]["guardrail_relative"]["metrics"].items()
        ],
    )
    table(
        book,
        "绝对护栏",
        [
            dict(
                组=r["stage"],
                场景=r["scene"],
                窗口=t,
                **r["score"]["guardrail_absolute"],
            )
            for t, r in by_tag.items()
        ],
    )
    w = sheet(book, "近静止归因", ["口径", "类别", "指标", *groups])
    for field, label in [("by_source", "按来源"), ("by_time", "按时间")]:
        for cat in "ABCDEU":
            for key, label2 in [("wall_s", "秒"), ("episodes", "连续段数")]:
                w.append(
                    [
                        label,
                        cat,
                        label2,
                        *[
                            display(stat([x["score"][field][cat][key] for x in g]))
                            for g in groups.values()
                        ],
                    ]
                )
    block_groups = {
        ("P0·" + name.split("·")[1] if name.startswith("基线池") else name): [
            v for v in g if v["stage"] != "pool" or v["tag"].startswith("c612t")
        ]
        for name, g in groups.items()
    }
    reasons = sorted(
        {
            k
            for g in block_groups.values()
            for x in g
            for k in x["score"]["metrics"]["M10_block_seconds"]
        }
        | {"1 " + why for why in BLOCK_REASONS}
    )
    w = sheet(book, "PLAN_BLOCKED", ["请求状态", "原因", "统计", *block_groups])
    for key in reasons:
        nums = [
            [r["score"]["metrics"]["M10_block_seconds"].get(key, 0.0) for r in g]
            for g in block_groups.values()
        ]
        requested, reason = key.split(" ", 1)
        w.append(
            [requested, reason, "秒 中位数 [范围]", *[display(stat(v)) for v in nums]]
        )
        w.append([requested, reason, "全部窗口累计秒", *[sum(v) for v in nums]])
    table(
        book,
        "接收端各处理时刻",
        [
            dict(组=r["stage"], 场景=r["scene"], 窗口=t, **entry)
            for t, r in by_tag.items()
            for entry in r["timing"]["grants"]["requests"]
        ],
    )
    table(
        book,
        "授权到首次处理",
        [
            dict(组=r["stage"], 场景=r["scene"], 窗口=t, **entry)
            for t, r in by_tag.items()
            for entry in r["timing"]["native_grants"]["requests"]
        ],
    )
    table(
        book,
        "替代结果",
        [
            dict(组=r["stage"], 场景=r["scene"], 窗口=t, 结果=k, 次数=v)
            for t, r in by_tag.items()
            for k, v in r["score"]["metrics"]["M5_outcomes"].items()
        ],
    )
    scored = dict(by_tag)
    for t in ORIGINAL:
        score = read(out / "window_scores" / (t + ".json"))
        scored[t] = dict(
            stage="611原始",
            scene=score["scene"],
            score=score,
            audit=read(out / "a2" / (t + ".json")),
        )
    table(
        book,
        "计分变化",
        [
            dict(
                配置=r["stage"],
                场景=r["scene"],
                窗口=t,
                旧M0=r["score"]["metrics"]["M0_legacy_60s_qualified"],
                新M0=r["score"]["metrics"]["M0_60s_qualified"],
                运动样本=r["audit"]["old"]["samples"],
                旧缺证样本=r["audit"]["old"]["unsupported_samples"],
                旧缺证体素=r["audit"]["old"]["unsupported_unique_voxels"],
                运动部分缺证样本=r["audit"]["new"]["unsupported_moving_samples"],
                运动部分缺证体素=r["audit"]["new"]["unsupported_moving_unique_voxels"],
                缺证运动样本比例=r["audit"]["new"]["unsupported_moving_samples"]
                / r["audit"]["new"]["samples"],
                含有支持的安装重叠后几何违规样本=r["audit"]["new"]["violation_samples"],
            )
            for t, r in scored.items()
        ],
    )
    terminal = []
    for t, r in by_tag.items():
        snap = r["timing"]["last_planner_snapshot"]
        if snap is None:
            continue
        score = r["score"]
        wall = snap["wall_s"]
        plans = score["timeline"]["plans"]
        candidates = score["timeline"]["candidates"]
        accepted = score["timeline"]["trajectories"]
        wall_end = score["summary"]["window"]["wall_s"]
        terminal.append(
            dict(
                组=r["stage"],
                窗口=t,
                最后规划器事件=snap["event"],
                规划号=snap["plan"],
                事件墙钟秒=wall,
                余下墙钟秒=wall_end - wall,
                此后近静止秒=sum(
                    max(0.0, ep["wall_to_s"] - max(wall, ep["wall_from_s"]))
                    for ep in score["timeline"]["episodes"]
                ),
                此后跟踪器接收数=sum(
                    1
                    for row in accepted
                    if row.get("tracker_accept_wall_s") is not None
                    and row["tracker_accept_wall_s"] > wall
                ),
                最后规划触发=plans[-1]["trigger"] if plans else None,
                最后审核结果=candidates[-1]["result"] if candidates else None,
                最后审核失败原因=candidates[-1]["failure"] if candidates else None,
            )
        )
    table(book, "窗口末端停等", terminal)
    w = sheet(book, "目标误差", ["组", "窗口", "墙钟 s", "ROS s", "位置 m", "姿态 rad"])
    for t, r in by_tag.items():
        for row in r["score"]["goal_curve_wall_ros_m_rad"]:
            w.append([r["stage"], t, *row])
    for ws in book:
        ws.auto_filter.ref = ws.dimensions
        for col in range(1, ws.max_column + 1):
            ws.column_dimensions[get_column_letter(col)].width = 44 if col == 1 else 24
        if ws == intro:
            ws.column_dimensions["B"].width = 100
            for cells in list(ws.rows)[1:]:
                cells[1].alignment = Alignment(wrap_text=True, vertical="center")
                ws.row_dimensions[cells[0].row].height = 39
    book.save(out / "case014_round2.xlsx")
    save(
        out / "case014_round2.json",
        dict(
            decisions=decisions,
            can_enter_p1b=release,
            geometry=geometry,
            terminal_planner_evidence=terminal,
            effects=effects,
            windows={
                t: dict(
                    stage=r["stage"],
                    scene=r["scene"],
                    values=windows[t],
                    timing=r["timing"],
                    guardrail_absolute=r["score"]["guardrail_absolute"],
                    guardrail_relative=r["score"]["guardrail_relative"],
                )
                for t, r in by_tag.items()
            },
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stages", choices=list(STAGES), nargs="+", default=["p1a"])
    args = ap.parse_args()
    write_report(args.workspace.resolve(), args.output.resolve(), args.stages)
