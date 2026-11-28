"""Publish the D1 observation guard, handoff and action evidence from the retained offline runs."""

import argparse
import os
from pathlib import Path
from statistics import median

from observation_gain import SWITCH, read, write
from observation_receipts import summary


def table(head, rows):
    return "\n".join(
        ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
        + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    )


def group_stage(run):
    c = run["cause_s"]

    def secs(*prefixes):
        return sum(v for k, v in c.items() if k.startswith(prefixes))

    return [
        secs("successor_local_plan"),
        secs("successor_audit", "successor_gcdf", "successor_vbc", "successor_verdict"),
        secs("planner_blocked_replacement", "replacement_wait_active"),
        secs("audited_other_", "after_audit_", "after_state_"),
        secs("unresolved_"),
    ]


def report(workspace, out):
    summary(workspace, out)
    m = read(out / "m1_groups.json")
    r1 = read(out / "r1_action_summary.json")
    o = read(out / "o4_guardrails.json")
    roi = read(out / "task_roi.json")
    cases = [r for r in o["comparison"] if r["tag"].startswith("c613s")]
    mrows = []
    sruns = m["runs"]
    for tag in m["baselines"] + m["final"]:
        r = sruns[tag]
        ss = group_stage(r)
        mrows.append(
            [
                tag,
                str(r["on_time"]) + "/" + str(r["eligible"]),
                f"{100 * r['fraction']:.1f}%",
                r["missed"],
                f"{r['late_wall_s']:.2f}",
            ]
            + [f"{v:.2f}" for v in ss]
        )
    rr = []
    for tag in sorted(r1["runs"]):
        data = read(out / "r1_windows" / (tag + ".json"))
        actions = data["actions"]
        rr.append(
            [
                tag,
                len(actions),
                sum(bool(a["native_received"]) for a in actions),
                sum(bool(a["commits"]) for a in actions),
                sum(a["first_measured_motion_ns"] is not None for a in actions),
                sum(bool(a["reached_receipts"]) for a in actions),
                sum(bool(a["prior_exact_command_ordinals"]) for a in actions),
                f"{sum(a['seen_query_count'] for a in actions)}/{data['raw_score_seen_queries']}",
                sum(a.get("verified_tof_packets", 0) for a in actions),
                sum(
                    a.get("blocker_hit_packets", 0)
                    + a.get("blocker_free_traversal_packets", 0)
                    for a in actions
                ),
                len(data["all_c3_cooldown_receipts"]),
            ]
        )
    active_loss = [
        (k, g)
        for k in m["runs"]
        for g in m["runs"][k]["native_grant_witnesses"]
        if g["confirmed_native_running_to_new_seq_without_candidate"]
    ]
    raw = [read(p) for p in sorted((out / "o4_windows").glob("*.json"))]
    recs = [read(p) for p in sorted((out / "o4_receipts").glob("*.json"))]
    old_new_counts = {
        "old": sum(c["C0_original_S2"] for c in cases),
        "with_O4_and_R1": sum(c["R1_unchanged_with_O4"] for c in cases),
        "hypothetical_only_replace_R1": sum(
            c["hypothetical_replace_only_R1"] for c in cases
        ),
    }
    groups = {}
    for name, keys in [("baseline", m["baselines"]), ("final", m["final"])]:
        vals = [sruns[k] for k in keys]
        fractions = [v["fraction"] for v in vals]
        miss = [v["late_wall_s"] for v in vals]
        groups[name] = dict(
            median_m1=median(fractions),
            range_m1=[min(fractions), max(fractions)],
            median_missed_s=median(miss),
            missed_intervals=sum(v["missed"] for v in vals),
            audit_rejections_inside=sum(v["audit_rejections_in_misses"] for v in vals),
        )
    pairs = []
    for r in r1["pairings"]:
        counts = r["unmatched_objective_products"]
        pairs.append(
            [
                r["baseline"],
                r["final"],
                r["count_difference"],
                sum(counts.values()),
                counts.get("measured_reached_commanded_pose_still_unseen", 0),
                counts.get("signed_trajectory_with_measured_motion", 0),
                r["baseline_pairings"].get("unique_identical_command", 0),
            ]
        )
    decision = dict(
        official_r1_guard="retain_original_scene_pool_minimum",
        official_tof_guard="retain_raw_source_matched_packet_count",
        additional_guard="Every wall-time bin meets the scene-matched six-window baseline minimum",
        S2_actual_final=old_new_counts,
        interpretation="The count difference mixes changed obligations with real commanded, signed and executed moves. Cross-run exact-command identities do not support isolating eliminated redundant actions. The empty-scene region gained no initially UNKNOWN cells despite substantial map acquisition elsewhere; O4 alone cannot distinguish those runs.",
        missed_groups=groups,
        observed_active_plan_invalidations=active_loss,
    )
    bins = [
        (
            r["tag"],
            "/".join(map(str, r["O4_actual"])),
            "/".join(map(str, r["O4_matched_six_window_bin_floor"])),
            str(r["O4_failed_bins"] or "—"),
            r["r1_published"],
            r["r1_minimum"],
            ", ".join(r["raw_relative_exceptions"]) or "—",
            "通过" if r["C0_original_S2"] else "未过",
            "通过" if r["R1_unchanged_with_O4"] else "未过",
            "通过" if r["hypothetical_replace_only_R1"] else "未过",
        )
        for r in sorted(cases, key=lambda c: c["tag"])
    ]
    native = [read(p) for p in sorted((out / "o4_native_map").glob("*.json"))]
    live_bounds = [
        v for row in native for v in row["native_grid_and_source_bin_bounds"]
    ]
    resolved = sum(bool(v and v["lower"] == v["upper"]) for v in live_bounds)
    exact_finals = sum(
        v["lower"] == v["upper"]
        for row in cases
        for v in row["O4_native_window_bounds"]
        if v
    )
    native_summary = dict(
        full_grid_in_window_receipts=sum(v["in_window_records"] for v in native),
        exact_ordinal_count_and_signature_receipts=sum(
            v["in_window_agreements"] for v in native
        ),
        exact_native_bins=resolved,
        all_bins=len(live_bounds),
        final_exact_bins=exact_finals,
        final_window_verdicts={r["tag"]: r["O4_native_window_verdict"] for r in cases},
        floor_ranges=o["native_pool_minimum_ranges"],
    )
    decision["native_map_evidence"] = native_summary
    write(out / "d1_decision.json", decision)
    native_paragraph = (
        f"地图节点同时保留了 {native_summary['full_grid_in_window_receipts']} 次全图 known_free、known_occupied 与累计已整合包数回执。"
        f"直接按相同输入序号核对全图已知数及末包有效/命中/无命中条数，有 {native_summary['exact_ordinal_count_and_signature_receipts']} 次完全一致。"
        "剩余回执按可能的真实输入集合处理。逐包核查适配器输出的时间戳及字节哈希；原障碍611改用原生门转发多重集、保留 header 且每输入至多发布一次的冻结适配器与实录输出，664/664对应。"
        "在线节点只能从已发布的有效射线学习；若某次回执全图已知数比此时所有可能已知格少 N，则该时刻 ROI 内至多缺 N 格。"
        "以实际末包指纹、可达到的最早源时刻以及回执收到的最晚时刻对墙钟边界再夹定。E3 的置信度计数阈值为 1e-4，"
        "所有初始图均无 1e-4 到 0.5 之间的格，活动窗在自由证据降到 0.5 之前结束。"
        f"共 {len(live_bounds)} 箱，{resolved} 箱的在线实际计数有唯一解，其余以区间交付；最终组 {exact_finals}/36 箱唯一。"
        f"原始传感账本的障碍第二箱基线下限8，对应现场原生观测的下限范围 {o['native_pool_minimum_ranges']['clutter'][1]}。最终1和2在两种证据下都低于下限。"
    )
    examples = []
    for tag, g in active_loss:
        if g["active_late_segment"] is None:
            continue
        run = read(out / "m1_windows" / (tag + ".json"))
        old = next(
            s for s in run["segments"] if s["track_seq"] == g["active_late_segment"]
        )
        examples.append(
            f"{tag} 的 plan {g['prior_native_summary']['plan']} 上一条原生记录为 {g['prior_native_summary']['event']}，"
            f"{g['native_grant_ros_ns'] * 1e-9:.3f} ROS秒授权替代请求 {g['request_id']}，随后序号递增且原计划无 raw。"
            f"关联段 {old['track_seq']} 在 {old['brake_ros_s']:.3f} 开始刹车，提前请求 {old['request_id']} 为 {old['request_disposition']}，"
            f"实际后继 plan {old['next_plan']} 于 {old['next_tracker_ros_s']:.3f} 被跟踪器接收。"
        )
    model_overlaps = "/".join(
        format(sruns[t]["measured_model_overlap_s"], ".3f") for t in m["final"]
    )
    built_overlaps = "/".join(
        format(sruns[t]["measured_after_built_overlap_s"], ".3f") for t in m["final"]
    )
    methods = f"""# 第四轮 D1 交接与观测护栏

空场 R1 发布数继续使用原下限 13。六次基线与三次最终运行按每个发布的阻塞区域、观测头、方向、关节掩码和 q_vis 配对，基线中确实执行过的观测动作落在另一运行没有出现的义务区域。同一场景、种子和重复号仍可能产生不同义务。现有证据不能把发布数的减少解释成只消除了重复尝试。

### 障碍场景的漏接

{table(["运行", "准时/有后继", "M1", "漏接次数", "漏接时长 s", "后继局部规划 s", "后继审核链 s", "替代阻塞/等待 s", "其他拒绝/超时有关 s", "未解释 s"], mrows)}

每个分母都沿用该窗原始发布与跟踪器回执，最后一个无窗内后继的轨迹按原判据排除。计时从旧段开始刹车到跟踪器收到紧邻后继；其间仍会刹车或运动。六基线 M1 中位 {100 * groups["baseline"]["median_m1"]:.1f}%（范围 {100 * groups["baseline"]["range_m1"][0]:.1f}–{100 * groups["baseline"]["range_m1"][1]:.1f}%），最终中位 {100 * groups["final"]["median_m1"]:.1f}%。相应漏接间隔总时长的每窗中位分别 {groups["baseline"]["median_missed_s"]:.2f} 和 {groups["final"]["median_missed_s"]:.2f} 秒。更少的长等候可与更频繁的短漏接同时发生。

独占时长按可证活动切分。先匹配紧邻后继的 plan、审核号和执行戳，再查询原生阻塞原因和其他候选的审核、求解。成功审核链包含 GCDF→VBC 间的传输和排队。其他拒绝/超时列包含原始拒绝的审核耗时，以及已拒绝、仍无成功后继的有记录区间；后一项只有时间关联。表内取主要类别，提交传输、最短重算间隔、其他规划等独占时长在 m1_cause_seconds.csv 中列全。原始 611 复跑没有 P0 的阻塞埋点，根据认证前缀和实际跟踪相位恢复刹车边界；P0 和最终配置额外按签发执行戳核对。最后一项未解释保留在总分母内。

最终三个窗口 C3 的冷却拒绝合计 {sum(sruns[t]["raw_cooldown_denials"] for t in m["final"])} 次，落入已开漏接间隔 {sum(sruns[t]["cooldown_denials_inside_misses"] for t in m["final"])} 次。三窗 C2 模型生成与漏接重叠 {model_overlaps} 秒，构造候选后到应用裁决重叠 {built_overlaps} 秒；两项都是并发观测，不再加到独占总时长。旧窗口没有这些 C2 阶段标记。基线 {groups["baseline"]["audit_rejections_inside"]} 个、最终 {groups["final"]["audit_rejections_inside"]} 个审核拒绝或状态超时落在漏接区间。

完整原生授权前后状态中有 {len(active_loss)} 例能关联运行规划的抢占。{"".join(examples)}逐条原生授权、前后原生状态和关联段列于 m1_windows/ 各 JSON 的 native_grant_witnesses。

### 空场每次 R1 指令的产出

{table(["运行", "发布", "原生接收", "签发", "签发后实动", "实测到位仍未见", "重复完整命令", "token内/全部查询", "溯源ToF包", "指定头命中或穿越目标", "C3冷却回执"], rr)}

签发按观测 token→实际发布的 raw 戳→精确审核戳→已发布执行戳关联，所有阶段必须处于该 token 有效期内。实动要求同一执行段前后跟踪采样包围关节状态，至少有位移且最大关节速度大于 0.01 rad/s。到位使用实测 masked-error 回执。ToF 只算该动作实际运动后、退役前、源头时间和原始载荷可核对的实测回波；命中端点和真实命中射线穿越目标格分别记数。过期查询和全窗任意来源的射线不计于动作名下。每条指令、待观测点、token、关节目标、签发与实测证据，见 r1_actions.csv 和 r1_windows/。

{table(["原窗口", "最终窗口", "基线多发布", "基线目标区未在对方出现", "其中实测到位", "其中其他签发实动", "唯一相同完整命令"], pairs)}

这里的两套重复分别与同重复号的最终窗配对。目标区域相同但头、方向或关节目标不同的动作，和多对多的匹配，分别保存在 r1_matched_actions.json。在反馈未确认目标区增加观测的情况下，达到指定姿态、真实执行的证据仍可区分动作是否发生。对本轮保留原 R1 下限，并把 O4 作为新增的区域产出护栏。

### 每10墙秒新增已知格

固定区域共 {roi["union_cells"]} 个 50 mm 格子。末端实际初始位姿到案例目标的直线走廊半径 {roi["corridor_radius_m"]:.2f} m，覆盖 {roi["corridor_cells"]} 格；参考工作空间采用原案例起始关节态到原设计 IK 的线性插值，覆盖移动连杆 URDF 碰撞实体的 {roi["nominal_body_workspace_cells"]} 格。参考关节轨迹分 {roi["reference_joint_intervals"]} 段，体素半对角为 {roi["half_cell_diagonal_m"]:.5f} m，采样间再覆盖最大 {roi["maximum_nominal_point_shift_to_nearest_sample_m"]:.5f} m 的几何位移。参考区域固定于所有运行，路径和观测结果不改变它。URDF、案例和掩码 SHA256 均在 task_roi.json。

每窗初始完整地图在区域内已知 {raw[0]["prior_roi_cells"]} 格，先验与窗开始前新获取的格只进入起始掩码。其余格以真实、源头匹配过的 ToF 有效射线首次将其空间判为空闲或命中占用的时刻计数；并包同格命中优先。可用时刻取融合包 header 和 bag 收到的较晚时刻。最老自由证据 {max(r["longest_possible_free_age_ros_s"] for r in raw):.3f} ROS秒小于 {raw[0]["free_lifetime_ros_s"]:.3f} ROS秒的失效时长，无跨失效重计。每箱规则为左开右闭，每箱比较本场景同编号箱的六基线最小值；最后一箱截至原窗口边界，保留实际时长。所有窗口都报告真实包数、占用/空闲首次分类、墙钟/ROS 边界和时钟插值前后见证给出的计数界。

运动期间仅留存 VBC 对扫掠子集的地图查询。从 {sum(r["in_window_snapshots"] for r in recs)} 份最终/执行查询回执读取 {sum(r["query_point_comparisons"] for r in recs)} 个区域点，known/UNKNOWN 与重建的矛盾数 {sum(r["known_unknown_disagreement_points"] for r in recs)}，新获格中随后被这些回执直接查询并确认的数为 {sum(r["newly_known_with_later_online_confirmation"] for r in recs)}。全域新增数由真实传感输入重建，在线每格连续状态少了直接快照。每窗可核对的地图时刻、点级不一致和直接见证下限在 o4_receipts/。空场在固定区域外仍取得全图新格，26个空场窗全图新增 {min(r["full_grid_new_cells"] for r in raw if "empty" in r["tag"])}–{max(r["full_grid_new_cells"] for r in raw if "empty" in r["tag"])}，区域内全部0。该场景的 O4 下限因此无法识别 R1 活动的减少。

{native_paragraph}

{table(["最终窗口", "O4六箱", "六窗逐箱下限", "不达箱号", "R1", "R1下限", "C0未过项", "原S2", "保留R1且加O4", "假设仅替换R1"], bins)}

障碍1、2第二箱的实际计数分别为5、6，基线最小值8；计入双时钟边界不确定度仍分别为 [5,5]、[6,6]，基线该箱下限仍为8。保留 R1 和原始 ToF 包数下限后，最终六窗 S2 通过 {old_new_counts["with_O4_and_R1"]}/6。反事实仅供复核。如需复算，先运行 observation_gain.py 固定 ROI 并按 tag 重建，再运行 observation_receipts.py 审核查询回执，observation_map_counts.py 夹定原生地图计数，diagnose_handoff_causes.py、diagnose_r1_actions.py 连接原证据，最后运行 report_observation_progress.py。离线开关与完整参数见脚本的 --help。逐箱长表在 o4_per_10_wall_seconds.csv，逐窗新旧裁决在 o4_guardrails.csv，逐段原因和耗时在 m1_missed_segments.csv/m1_cause_seconds.csv。本轮没有重新运行仿真。
"""
    (out / "d1_readout.md").write_text(methods)
    return decision


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if os.environ.get(SWITCH) != "true":
        p.error("Enable " + SWITCH + "=true for this offline report")
    result = report(a.workspace, a.output)
    print(result["S2_actual_final"])
