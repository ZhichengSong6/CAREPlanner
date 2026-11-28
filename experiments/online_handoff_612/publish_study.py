"""Export the comparison and time series for the original case014 and matched 612 windows."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import median

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


ORIGINAL = ("full48_sensing_arrival_611_matched", "empty014v611")
SCENES = ("clutter", "empty")
GROUPS = [
    (
        stage,
        scene,
        [ORIGINAL[i]] if s == "" else [f"c612{s}{scene}{j}" for j in range(1, 4)],
    )
    for stage, s in [("611 原始", ""), ("611 复跑", "b"), ("612 P0", "t")]
    for i, scene in enumerate(SCENES)
]
SCENE_ZH = {"clutter": "障碍", "empty": "空场"}


def metrics(r):
    m = r["metrics"]
    g = r["guards"]
    timing_enabled = bool(r.get("timing_log") or r.get("signed_segments"))
    body = g["body"]
    retry = m["M7_wait_s"]
    own = m["M8_own_commit_s"]
    return {
        "M0 60 秒内 qualified_task，成功为 1": int(m["M0_60s_qualified"]),
        "M1 刹车前已接收后继，%": 100 * m["M1_on_time_fraction"],
        "M1 准时段数": m["M1_on_time"],
        "M1 有窗内后继段数": m["M1_eligible"],
        "M2 近静止，s": m["M2_near_static_s"],
        "M2 常规保持期间近静止，s": m["M2_regular_hold_s"],
        "M3 ≥1 s 次数": m["M3_count"],
        "M3 ≥1 s 合计，s": m["M3_total_s"],
        "M3 最长，s": m["M3_max_s"],
        "M4 替代获准→首次处理 p50，ms": ms(m["M4_grant_to_first_s"]["p50"]),
        "M4 替代获准→首次处理 p90，ms": ms(m["M4_grant_to_first_s"]["p90"]),
        "M5 替代获准→种子就绪 p50，ms": ms(m["M5_grant_to_seed_s"]["p50"]),
        "M5 替代获准→种子就绪 p90，ms": ms(m["M5_grant_to_seed_s"]["p90"]),
        "M5 种子就绪次数": m["M5_grant_to_seed_s"]["n"],
        "M6 等替代时近静止，s": m["M6_replacement_static_s"],
        "M7 等待段数": m["M7_episode_count"],
        "M7 有明确关闭事件数": retry["n"],
        "M7 明确结束的等待总时长，s": m["M7_total_wait_s"],
        "M7 单次等待 p50，ms": ms(retry["p50"]),
        "M7 其余被截断区间上界合计，s": m["M7_upper_bound_censored_s"],
        "M8 本请求安全提交 p50，ms": ms(own["p50"]),
        "M8 本请求安全提交 p90，ms": ms(own["p90"]),
        "M8 本请求安全提交次数": own["n"],
        "M8 VBC 截短重审次数": m["M8_task_prefix_retries"],
        "M9 平均执行前缀，ROS s": m["M9_mean_committed_prefix_ros_s"],
        "M9 提交段数": m["M9_commits"],
        "M9 每墙钟秒提交段数": m["M9_commits_per_wall_s"],
        "M10 已排队请求的阻塞，s": sum(
            v for k, v in m["M10_block_seconds"].items() if k.startswith("1 ")
        )
        if timing_enabled
        else None,
        "M10 请求被门控拒绝后持续阻塞，s": sum(
            v for k, v in m["M10_block_seconds"].items() if k.startswith("0 ")
        )
        if timing_enabled
        else None,
        "M11 最终位置误差，cm": 100 * m["M11_final_position_m"],
        "M11 最终姿态误差，rad": m["M11_final_orientation_rad"],
        "归因后剩余无直接时间证据，s": r["unresolved_s"],
        "跟踪参考在动而实测近静止，s（单列状态）": r["summary"]["subcategories_s"].get(
            "U active_reference_above_threshold", 0.0
        ),
        "接触事件": g["contact_events"],
        "接触护栏触发": int(g["contact_guard_tripped"]),
        "执行审核记录数": g["execution_audits"]["records"],
        "执行审核不安全记录": g["execution_audits"]["unsafe"],
        "enforce 下执行 UNKNOWN 违规": g["execution_unknown_violations"],
        "实测关节限位超限样本": g["raw_joint_limits"]["outside_raw"],
        "机体未获观测支持样本": body["0.0"]["unobserved_samples"],
        "机体检查样本": body["0.0"]["samples"],
        "10 mm 包络未获观测支持样本": body["0.01"]["unobserved_samples"],
        "10 mm 包络运动样本": body["0.01"]["samples"],
        "10 mm 包络未获支持唯一体素数": body["0.01"]["unobserved_unique"],
        "R1 方向计算次数": g["r1_calls"],
        "R1 下发观测指令次数": g["r1_directions_published"],
        "有效阻塞观测查询": g["measured_blocker_queries"],
        "阻塞区域确认看见": g["confirmed_blocker_seen"],
        "已配对 ToF 包": g["matched_task_tof_packets"],
        "窗口内 ToF 包": g["task_tof_packets"],
        "P0 边界四项逐段核对通过": g["verified_signed_segments"]
        if timing_enabled
        else None,
        "P0 已在计算时收到忙请求": g["busy_disposition"].get("running", 0)
        if timing_enabled
        else None,
        "P0 已在排队时收到忙请求": g["busy_disposition"].get("queued", 0)
        if timing_enabled
        else None,
    }


def ms(x):
    return None if x is None else 1000 * x


def stat(values):
    a = [v for v in values if v is not None]
    return (
        dict(n=len(a), median=median(a), min=min(a), max=max(a))
        if a
        else dict(n=0, median=None, min=None, max=None)
    )


def fmt(x):
    return f"{x:.3f}".rstrip("0").rstrip(".") if x else "0"


def display(x):
    if not x["n"]:
        return "无记录"
    return f"{fmt(x['median'])} [{fmt(x['min'])}, {fmt(x['max'])}]"


def sheet(book, title, head):
    ws = book.create_sheet(title)
    ws.append(head)
    ws.freeze_panes = "B2"
    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor="224153")
        cell.font = Font(bold=True, color="FFFFFF")
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 30
    return ws


def table(book, name, rows):
    head = list(dict.fromkeys(k for row in rows for k in row))
    ws = sheet(book, name, head)
    for row in rows:
        ws.append([row.get(k) for k in head])
    return ws


def keep_inputs(root, out, scores):
    """Persist immutable archives and the small external sidecars needed to rescore each run."""
    vault = out / "window_inputs"
    for tag, r in scores.items():
        source = Path(r["summary"]["input"]["archive"])
        cases = source.parent / "outputs/cdf_model_ab"
        trial = source.parents[3]
        directory = vault / tag
        target = directory / "baseline/fixed/runtime"
        target.mkdir(parents=True, exist_ok=True)
        archive = target / source.name
        if not archive.exists():
            try:
                os.link(source, archive)
            except OSError:
                shutil.copyfile(source, archive)
        receipt = trial / "baseline/runs" / (tag + ".json")
        receipt_data = json.loads(receipt.read_text())
        expected = receipt_data["result"]["archive_sha256"]
        if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
            raise ValueError("Archive does not match its run receipt: " + tag)
        if source.absolute() == archive.absolute():
            continue
        to_copy = [(receipt, directory / "baseline/runs" / receipt.name)]
        for suffix in ("_observation.jsonl", "_continuation.jsonl"):
            p = cases / (tag + suffix)
            if p.is_file():
                to_copy.append((p, target / "outputs/cdf_model_ab" / p.name))
        for name in (
            "comparison.json",
            "supervisor.cleanup.json",
            "control_manifest.json",
            "deployment.json",
        ):
            if (trial / name).is_file():
                to_copy.append((trial / name, directory / name))
        for src, dest in to_copy:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        scratch = root / ".runtime_tmp/c612metrics" / tag
        small = directory / "native_tracker_events.log"
        with small.open("w") as outlog:
            outlog.write((scratch / "ros_filtered.log").read_text())
            for t, msg in r.get("timing_log", []):
                outlog.write(f"{t:.9f} {msg}\n")
        python_launcher = (
            source.parent
            / "devel/lib/egocentric_arm_planner/optimized_trajectory_continuity_node.py"
        )
        runtime_files = [
            source.parent / p
            for p in (
                "src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py",
                "src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py",
                "devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node",
            )
        ]
        (directory / "evidence_manifest.json").write_text(
            json.dumps(
                dict(
                    tag=tag,
                    archive_sha256=expected,
                    files={
                        str(p.relative_to(directory)): hashlib.sha256(
                            p.read_bytes()
                        ).hexdigest()
                        for p in [small, *[dest for _, dest in to_copy]]
                    },
                    deployed_sha256={
                        str(p.relative_to(source.parent)): hashlib.sha256(
                            p.read_bytes()
                        ).hexdigest()
                        for p in [python_launcher, *runtime_files]
                        if p.is_file()
                    },
                ),
                indent=2,
            )
            + "\n"
        )


def export(root, out):
    book = Workbook()
    book.remove(book.active)
    ws = sheet(book, "读表", ["内容", "说明"])
    for row in [
        (
            "实验",
            "case014；height_clutter 和空场。原始 611 各一窗。611 配置复跑与 612 P0 每场各三窗，原种子、起姿与任务时钟相同。",
        ),
        (
            "P0 开关",
            "CARE_HANDOFF_TIMING。节点默认关闭；scripts/online_planner_612.bash 默认打开，可显式设 false。611 发布使用冻结的原生构建配方。",
        ),
        (
            "统计",
            "单元格为窗口中位数 [最小值, 最大值]。p50/p90 先在各窗口按事件计算再汇总。分母为零时留为无记录。",
        ),
        (
            "时间",
            "M1 按同一个 ROS 相位钟对比，恰好同刻计入准时。近静止按 10 ms 墙钟分箱，以七关节实测最大绝对速度 ≤0.01 rad/s 判定。",
        ),
        (
            "交接",
            "逐轨迹表的提交是连续性节点签发，接收是跟踪器相位开始；窗末已知后继在窗外的区间不进入 M1。",
        ),
        (
            "A–E",
            "C 优先。A 的时间口径接受任何来源后继，来源口径只接受该请求自己直接交付紧邻后继。B 为遇忙，D 为未发请求等待，E 为执行且参考低速。U 的证据另列。",
        ),
        (
            "未解释时间",
            "仅把直接供给后继的规划与审核、具名 P0 门控和可观察的跟踪或审核状态计作有时间证据。参考运动而实测慢单列。时间重叠不能证明力学根因。",
        ),
        (
            "M7",
            "只有明确关闭的等待计入 p50 和等待总时长。被其他请求接替或到窗口末端的等待另报上界。",
        ),
        (
            "签发与安全",
            "每条新签发比对 execution_stamp_ns、运动前缀、刹车开始及结束、整段结束。执行 VBC 总违规为零且策略 enforce 时，执行 UNKNOWN 违规为零。",
        ),
        (
            "10 mm",
            "重放记录的真实 ToF 有效射线、初始地图与实测关节。沿用原约定，从首次位移超过 0.0001 rad 起计数；逐采样检查。",
        ),
        (
            "研究边界",
            "同种子仍有调度变化。运行器标识 development_not_scored=true，全部是诊断窗口。独立静止采集不进入 60 s、到达率、任务地图或计分。",
        ),
        (
            "继续条件",
            "先在同一任务真实采集中满足机体与 10 mm 包络未获观测支持样本均为零、原安全护栏通过，再进入 P1；M1 ≥80% 是 P2 后的交接指标。",
        ),
    ]:
        ws.append(row)
    scores = {
        tag: json.loads((out / "window_scores" / (tag + ".json")).read_text())
        for _, _, tags in GROUPS
        for tag in tags
    }
    keep_inputs(root, out, scores)
    flange = json.loads((out / "flange_evidence.json").read_text())
    samples = sum(view["packets"] for view in flange["views"])
    hits = sum(cell["finite_external_hit_rays"] for cell in flange["cells"])
    ws = sheet(book, "观测与阶段决定", ["项目", "研究记录"])
    ws.append(
        [
            "阶段结果",
            "P0 记录和复跑完成。10 mm 护栏失败，调度实验停在 P0；所有后续行为阶段待解锁。",
        ]
    )
    ws.append(
        [
            "原始在线窗口",
            "四个固定格心距基座轴线 100 mm，距 95 mm 法兰边缘 5 mm。原始八只传感器在已记录的起始姿态及运动中均无视场覆盖。",
        ]
    )
    ws.append(
        [
            "独立静止观测",
            f"原障碍世界内 {len(flange['views'])} 个静止姿态，{samples} 个有效融合包。端点、有效穿过、传感器及源时间戳可在 flange_evidence.json 和六份 bag 对照。",
        ]
    )
    ws.append(
        [
            "占据证据",
            f"{hits} 个外部命中端点均落在法兰以外。其高度与地平面吻合；深度消息没有物体 ID。不同视角测量了同格地面上方的空气。",
        ]
    )
    ws.append(
        [
            "观测决策",
            "独立静止数据只作机理诊断。开启 P1 需要在同一次任务的实际数据中证明每个运动样本机体、10 mm 包络均获支持，并满足原执行与接触护栏。",
        ]
    )
    ws.append(
        [
            "其他格子",
            "两个原始窗口另有 8/12 个间歇缺少先行观测证据的体素，格心高度 0.50–0.80 m。它们也计入同一验收。",
        ]
    )
    ws.append(
        [
            "启动记录",
            "首次 P0 私有 ROS 启动缺少可执行的 Python 入口，未进入任务计时。修复入口后用新运行编号完成双方各三窗。",
        ]
    )
    table(
        book,
        "四个法兰体素",
        [
            dict(
                方位=k,
                自由区间包=c["free_packets"],
                占据命中包=c["occupied_packets"],
                外部命中条数=c["finite_external_hit_rays"],
                命中高度最小毫米=1000 * c["hit_z_min_median_max_m"][0],
                命中高度最大毫米=1000 * c["hit_z_min_median_max_m"][2],
                穿过采样点最低毫米=1000 * c["free_sample_z_min_max_m"][0],
                穿过采样点最高毫米=1000 * c["free_sample_z_min_max_m"][1],
                法兰外命中=c["hits_outside_95mm_flange"],
            )
            for k, c in zip(["−X", "−Y", "+Y", "+X"], flange["cells"])
        ],
    )
    grouped = {}
    vals = {k: metrics(v) for k, v in scores.items()}
    for stage, scene, tags in GROUPS:
        grouped[stage + " " + SCENE_ZH[scene]] = {
            k: stat([vals[t][k] for t in tags]) for k in vals[tags[0]]
        }
    ws = sheet(book, "611 对比 P0", ["指标", *grouped])
    for k in next(iter(vals.values())):
        ws.append([k, *[display(v[k]) for v in grouped.values()]])
    table(book, "每窗指标", [dict(窗口=t, **v) for t, v in vals.items()])
    ws = sheet(book, "归因中位与范围", ["口径", "类别", "单位", *grouped])
    category = {}
    for key, label in [("by_time", "按时间"), ("by_source", "按来源")]:
        for cat in "ABCDEU":
            for prop, unit in [("wall_s", "s"), ("episodes", "连续段")]:
                numbers = [
                    stat([scores[t][key][cat][prop] for t in tags])
                    for _, _, tags in GROUPS
                ]
                ws.append([label, cat, unit, *map(display, numbers)])
                category[" ".join((key, cat, prop))] = numbers
    for prop, sheetname, available in [
        ("M10_block_seconds", "M10 各原因", "P0"),
        ("M5_outcomes", "M5 结果", "全部"),
        ("M7_ends", "M7 结果", "全部"),
    ]:
        ws = sheet(book, sheetname, ["原因", *grouped])
        for k in sorted({k for r in scores.values() for k in r["metrics"][prop]}):
            ws.append(
                [
                    k,
                    *[
                        display(
                            stat(
                                [scores[t]["metrics"][prop].get(k, 0) for t in tags]
                                if available != "P0" or stage == "612 P0"
                                else []
                            )
                        )
                        for stage, _, tags in GROUPS
                    ],
                ]
            )
    details = []
    for stage, scene, tags in GROUPS:
        for t in tags:
            for k, v in scores[t]["residual_evidence_s"].items():
                details.append(dict(阶段=stage, 场景=scene, 窗口=t, 剩余归因=k, 秒=v))
    table(book, "U 细分", details)
    for name, key in [
        ("逐轨迹", "trajectories"),
        ("逐秒归因", "per_second"),
        ("逐请求", "requests"),
    ]:
        table(book, name, [row for v in scores.values() for row in v["timeline"][key]])
    table(
        book,
        "状态证据等待",
        [
            dict(窗口=t, **e)
            for t, v in scores.items()
            for e in v["state_evidence_waits"]
        ],
    )
    table(
        book,
        "签发边界",
        [dict(窗口=t, **e) for t, v in scores.items() for e in v["signed_segments"]],
    )
    table(
        book,
        "忙请求",
        [dict(窗口=t, **e) for t, v in scores.items() for e in v["busy_events"]],
    )
    table(
        book,
        "阻塞区间",
        [dict(窗口=t, **e) for t, v in scores.items() for e in v["blocked_intervals"]],
    )
    ws = sheet(
        book, "末端目标误差", ["窗口", "窗内墙钟 s", "ROS s", "位置 m", "姿态 rad"]
    )
    for t, v in scores.items():
        for row in v["goal_curve_wall_ros_m_rad"]:
            ws.append([t, *row])
    for ws in book:
        ws.auto_filter.ref = ws.dimensions
        for col in range(1, ws.max_column + 1):
            heading = str(ws.cell(1, col).value)
            width = (
                42
                if ws.title == "611 对比 P0" and col == 1
                else min(40, max(16, len(heading) + 3))
            )
            if ws.title in ("读表", "观测与阶段决定") and col == 2:
                width = 122
            ws.column_dimensions[get_column_letter(col)].width = width
        if ws.title in ("读表", "观测与阶段决定"):
            for row in list(ws.rows)[1:]:
                row[1].alignment = Alignment(wrap_text=True, vertical="center")
                ws.row_dimensions[row[0].row].height = 34
    book.save(out / "case014_611_vs_612_P0.xlsx")
    result = dict(
        groups=grouped,
        attribution=category,
        group_order=list(grouped),
        windows={
            t: dict(
                metrics=r["metrics"],
                guards=r["guards"],
                residual_evidence_s=r["residual_evidence_s"],
                unresolved_s=r["unresolved_s"],
            )
            for t, r in scores.items()
        },
    )
    (out / "case014_611_vs_612_P0.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    export(args.workspace.resolve(), args.output.resolve())
