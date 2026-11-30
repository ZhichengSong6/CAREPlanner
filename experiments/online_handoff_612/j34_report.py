"""Write the research interpretation of the six original-goal maps and the native-clock exploration."""

import argparse
from pathlib import Path
from oracle_exploration import STUDY, read


def report(root):
    d = root / STUDY / "612_round10"
    rows = read(d / "j3/matrix.json")
    j = read(d / "j4/result.json")
    desc = {"height_clutter": "障碍", "baseline": "空场"}
    lines = [
        "# 相同原任务在六张地图上的认证结果",
        "",
        "每个终点都满足位置误差 ≤20 mm、姿态误差 ≤0.2 rad。下表中的运动时长是参考曲线在 ROS 时钟上的时长。完整认证还要求同一条轨迹通过最终 GCDF、体积、腕部接近、精确 VBC 和每段回退审核。填充 UNKNOWN 的两种地图只用于离线研究。",
        "",
        "| 场景 | 地图 | UNKNOWN / 已知占据 | 通过物理几何及静态格心合同的终点 | 最快完整认证时长 | 最快 I2 及完整刹车尾段 | 原因 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        pr = r["fixed_map_obstructions"]
        ct = r["state"]
        f = r["fully_certified_s"]
        terminal = r["rigid_motor_proof"] if "rigid_motor_proof" in r else None
        cause = []
        if "shared_start_learned_GCDF" in pr:
            cause.append("q0 的已占据地面格 17043 触发 learned GCDF")
        if terminal:
            cause.append("所有合法终点均被腕2马达与已占据格 20621 的最终体积门拒绝")
        if "every_original_goal_pose_conflicts_with_current_UNKNOWN" in pr:
            cause.append("所有合法终点均需要 UNKNOWN 格 20623")
        if "independent_native_signing" in r:
            ns = r["independent_native_signing"]
            text = "通过" if ns["start"] else "拒绝"
            pfx = (
                f"{ns['pass_final']}/{ns['full']} 段通过"
                if ns["full"]
                else "该图没有移动前缀送审"
            )
            cause.append(f"最终节点选点回放的静态起点{text}，{pfx}")
        elif r.get("selected_final_status") == "not_submitted_no_admissible_goal":
            cause.append("没有合格终点可向最终节点送审")
        if not cause:
            cause.append("等待独立终审回执")
        exact = "无" if pr else ("待核实" if f is None else f"{f:.3f} s")
        t = r["best_certified_i2_s"]
        nom = r["best_examined_nominal_s"]
        geom = (
            f"{t:.3f} s"
            if t is not None
            else ("无" if nom is None else f"未展开，名义 {nom:,.2f} s")
        )
        lines.append(
            f"| {desc[r['scene']]} | {r['map']} | {ct['unknown']:,} / {ct['occupied']:,} | {r['goal_holds_allowed']:,} | {exact} | {geom} | "
            + "。".join(cause)
            + "。 |"
        )
    lines += [
        "",
        "B1 用整块封闭 50 mm 方格与 Gazebo 原始物理实体的交集定义占据。B2 保留当前原生地图中的每一格已知占据，将其余 UNKNOWN 假设为 FREE。B3 完整保留当前原生状态。空场从原始实测 q0 起算。障碍 B2/B3 从 20623 的第一条观测动作及八头融合完成时起算，已从 q0 用去 12.262 s。此前 4.90 小时的历史路线是在另外五步探索之后计算的。",
        "",
        "两场 B1 在 q0 对 17043 的 learned GCDF 构型空间分数为 0.003697604，放行阈值为 0.010。生产预检查查询所有已占据格，起点是每条路线的必经点。最终节点只查询它所选择的部分格。空场 B1 单独复核了 33 个移动前缀，选点终审 33/33 均通过，生产全占据预检仍会在共同起点拒绝这条路径。障碍 B1 原生选点只测试了静止起点，该项通过。障碍三张地图的第二个全域证据来自腕2马达。65,183 个区间盒覆盖允许的平移、姿态和第七关节角，马达到格 20621 中心的距离在全部合格终点至多为 43.199988 mm，最终已占据体积审核要求 43.301270 mm。补充其他格的 FREE 不会消除该实体的已知占据。",
        "",
        "21,714 个不同的合格 IK 覆盖既有姿态、8 个独立随机分支种子，以及从已验证几何姿态生成的 122,880 组局部扰动。障碍 B2 的 11.526 s 参考从 q0 累计 23.788 s；最紧区间受 wrist_link2 和 20621 限至 0.010219 rad/s。47 个前缀中 35 个通过最终节点，第 36 段（零起始编号 35）首次被腕部接近门拒绝，命中 20621、21472。该次 GCDF 与精确 VBC 的原生检查均通过。障碍 B1 名义 7,759.184 s 受 21472 与 wrist_link2 限至 9.13×10⁻⁷ rad/s。空场 B2 最紧区间为 wrist_link1，图外索引 [19,19,23]，0.229275 rad/s。两张 B3 的静态终点筛选均为零，其中障碍、空场在保留姿态中最少还缺 20、27 格。",
        "",
        "S6 按真实 URDF 复核原始和地图切换姿态、入选运动前缀及全部刹车尾段。link1 的 10 mm 包络到四个固定法兰完整方格的最小净距各为 19.5 mm。22 个固定安装格未作为额外 FREE，291 格初始先验沿用。",
        "",
        "[最紧区间、格心及连杆](map_bottlenecks.png) · [六图矩阵](matrix.csv) · [逐图机器可读证据](matrix.json) · [地图、坐标与原包](maps.json) · [S6](s6.json) · [腕2严格上界](height_clutter/B2/motor_axis_witness.json) · [原生 GCDF 原值](baseline/B1/production_gcdf_preview.json)",
    ]
    historical = d / "j2/historical/native_signing/result.json"
    if historical.exists():
        old = read(historical)
        f = old.get("first_failed")
        lines += [
            "",
            f"作为单独的历史对照，五次先前观测后的路线有 {old['path_pass']}/{old['path_segments']} 段通过最终节点，首次拒绝在第 {f['index'] + 1} 段。该路线与障碍 B2 共享目标容差，地图及从 q0 开始的已耗时间不同。[五步后历史路线的原节点回执](../j2/historical/native_signing/result.json)",
        ]
    (d / "j3/report.md").write_text("\n".join(lines) + "\n")
    a = j["optical_total"]
    stats = j["runs"]
    w = j.get(
        "physically_valid_writer_with_fewest_initial_gaps",
        j.get("earliest_pose_witness_on_native_initial_map"),
    )
    q = ",".join(f"{v:.4f}" for v in w["q"])
    g = j["initial_full_pose_recount"]
    rb = j["original_goal_rigid_blocker"]["all_ik_blockers"][0]
    lines = [
        "# 空场从原始姿态到原任务终点的观测链",
        "",
        f"现有原生规则下，格 20623 在光学上可以写入 FREE。{a['internal_poses_checked']:,} 个内部关节采样中，{a['physical_world_writer_2']} 个“姿态×头×返回类别”见证通过物理和原生光学校验，保留并去重后得到 {j['retained_distinct_physically_valid_writers']} 个有效构型。所有正例都由头 0 的实体自身回波给出，适配器在反射点前截掉 25 mm，地图只写入该截断点及此前有效射线。物理自碰检验分别进行。",
        "",
        f"初始地图上 wrist_link3 的静止半径为 {j['original_goal_rigid_blocker']['radius_m'] * 1000:.6f} mm；在完整目标容差内，到 20623 格心的距离至多 {rb['sdf_upper_m'] * 1000:.6f} mm。因而该格需在最终到达前从 UNKNOWN 取得可用证据。初始图中每个保留的观测构型仍缺证，最少 {g['write20623']['unknown_count']} 格。一个视点的关节角为 [{q}] rad。逐条像素、物理反射物和截断端点保存在结果文件。",
        "",
        "对 0.750 m 高的 20623，空场仅有地面这一外部物体。头 0–5 的最大安装高度达不到既定测深距离和近裁剪所需高度。头 6/7 考虑全部 1260 个原生像素及连续腕角，分别由入射方向及臂长排除 84.72% / 81.46% 的腕角面积，其余 15.28% / 18.54% 的区域均有腕1与腕3材料交叠。两头未决角盒均为零。外部地面回波和自身回波截断后的自由区间在源文件中保留不同类别。",
        "",
        "| 起始于同一实测 q0 的有限搜索 | 保留动作数 | 末次融合 ROS 秒 | 从原图新获 FREE / OCC | 可写 20623 的视点最少仍缺格 | 原目标姿态最少仍缺格 | 实测曝光时钟覆盖全程 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for x in stats:
        rec = x["recount"]
        lines.append(
            f"| {x['folder']} | {x['step_count']} | {x['end_s']:.3f} | {x['predicted_initial_unknown_now_free']} / {x['predicted_initial_unknown_now_occupied']} | {rec['write20623']['unknown_count']} | {rec['terminal']['unknown_count']} | "
            + ("是" if x["exposed_before_real_clock_end"] else "41.085 s 后循环原相位")
            + " |"
        )
    d2 = j["supplemental"]
    improved = j.get("earliest_secondary_evidence")
    t = None
    if improved:
        counts = improved["initial_poses_requiring_cell"]
        parts = (
            "原始连续实测曝光时钟内"
            if improved["source_clock_cycle"] == 0
            else "原始41.085秒之后的相位周期复用中"
        )
        t = f"在{parts}，头 {improved['source_head']} 于 {improved['first_fused_s']:.3f} ROS 秒第一次给格 {improved['cell']} 生成 FREE。该格属于 {counts.get('terminal', 0)} 个保留的原任务终点的初始所需格，属于 {counts.get('write20623', 0)} 个保留的 20623 观测构型的初始所需格。本路线八头完成于 {improved['arrival_fusion_s']:.3f} s。结束时 20623 仍为 UNKNOWN。"

    lines += [
        "",
        "表中动作的 q、参考结点、完整回退轨迹、速度、各头源时间戳、原包 SHA 和逐包新增格均在相应种子的结果文件。空场原包 c617g2empty1retry1 的基准窗口有 41.085 ROS 秒。表中超过该时段的融合使用同一时钟的显式周期外推，另外核验的同一 BAG 收尾帧单列。所有地图写入都是对实物几何及传感器时序的离线预测。",
        "",
        f"专项预观测各抽取 72,000 个姿态，两图上分别有 {d2['support'][0]['static_available']:,}、{d2['support'][1]['static_available']:,} 个通过原生静态合同，{d2['support'][0]['eligible_optical']}、{d2['support'][1]['eligible_optical']} 个能观测至少一项候选依赖。目标中最高优先级的参考视点共同需要 17 格。对 146 个原图可待构型检查了 1,900 条直接或分关节路线及五次时间加权路网。额外 42 次通道搜索和 30 次边走边按原生时钟更新证据的试验也保留了中途可认证的部分路线。",
    ]
    if t:
        lines += ["", t]
    deps = j["shared_prerequisite_search"]
    fixed = deps["closures"]["physical_q0_map"]
    union = deps["closures"]["relaxed_union_of_verified_transits"]
    sched = deps["best_both_schedule"]
    reached = sorted(
        set(deps["shared_prerequisites"]) - set(fixed["shared_still_unproducible"])
    )
    achieved = "、".join(str(v) for v in reached)
    lines += [
        "",
        f"对 {deps['total_distinct_held_poses']:,} 个不同的真实几何姿态求观测依赖的闭包。每个已验证姿态都可瞬间移动到，只要它的静止半径要求已知，还允许忽略未来的阻挡和衰减。原地图的 {fixed['start_FREE']:,} 格 FREE 最多扩至 {fixed['end_FREE']:,} 格。再预先合并分别在原始时钟上成功走过的路径，把 {union['start_FREE']:,} 格增至 {union['end_FREE']:,} 格。原图乐观闭包能够供出 17 个公共所需格中的 {len(reached)} 个（{achieved}），最容易认证的 20623 视点仍缺 {fixed['fewest_remaining_at_any_retained_20623_writer']} 格。其余 {len(fixed['shared_still_unproducible'])} 格均有物理光路，在这组构型内用于拍摄它们的位置仍缺前置证据。首轮 44,376 个姿态只支持 14408、14409。把真实像素落格位置和完整机体格心净距同时放入优化后，额外找到 14407、15282 和 15283 的静态观测构型。逐格列出了所有来源数和最少仍缺的格。",
    ]
    possible = deps.get("geometrically_restricted_observers")
    if possible:
        phy = possible["variants"]["physical_q0_map"]
        bi = phy["bounding_yaw_interval_rad"]
        rem = "、".join(map(str, phy["potential_shared"])) or "无"
        lines += [
            "",
            f"再加入从原始 q0 出发的必要条件。已在最乐观上界地图上对两个基座转角 {bi[0]:.3f} 和 {bi[1]:.3f} rad 做连续几何证明，所有关节2角度都会在这些截面触发 link2 净距门。保留整个开区间内的 {phy['physical_poses_within_yaw_interval']:,} 个姿态，再次求依赖闭包，即使区间内可以瞬移，也只有 {len(phy['potential_shared'])} 个公用格可提供（{rem}）。以所有原始时序完整的已探索片段的 FREE 并集为起点得到的结果也在明细中。",
        ]
    if sched:
        times = sched["first_fused_by_cell"]
        lines += [
            "",
            f"在同一条通过原生 I2 与逐包证据时序核查的参考上，14408 和 14409 分别于 {times['14408']:.3f}、{times['14409']:.3f} ROS 秒首次写为 FREE，完成八头融合用时 {sched['duration_to_last_fusion_s']:.3f} 秒。",
        ]
    for cell, k in sorted(deps["independent_best_by_cell"].items()):
        a = k["first_fused_s"]
        b = k["motion_and_all_heads_end_s"]
        phase = (
            "在原始实测曝光时序内"
            if k["within_original_clock"]
            else "在原始41.085 s以后的时序周期外推区间"
        )
        lines.append(
            f"- 单独选择{cell}的最早路线，第一次融合在 {a:.3f} s，{phase}。该次完整观测后的八头结束时刻为 {b:.3f} s。"
        )
    for cell, k in sorted(deps["independent_best_by_cell"].items()):
        geometry = k.get("first_exposure_geometry")
        if geometry:
            clearance = 1000 * geometry["best_first_sample_distance_to_cell_face_m"]
            steps = "、".join(map(str, geometry["lattice_steps"]))
            lines.append(
                f"- {cell} 首次有 {geometry['native_writing_pixels']} 个原生像素写入，实际反射物是地面。射线上第 {steps} 个 25 mm 离散自由采样点进入该格，距最近格面 {clearance:.4f} mm。该余量描述参考姿态上可复算的光学见证。"
            )
    more = deps.get("same_bag_recording")
    if more and more["best_by_cell"]:
        for cell, t in sorted(more["best_by_cell"].items()):
            lines.append(
                f"- 同一份原始 BAG 在基准窗口后仍保存了回波。原始、适配及来源三方匹配的融合包由 {more['original_fused_packets']} 增至 {more['all_authenticated_fused_packets']} 组。按这段未经循环的真实时钟重新计，头 {t['physical_source_head']} 在 {t['first_fused_s']:.3f} s 将 {cell} 写为 FREE，八头在 {t['full_eight_head_end_s']:.3f} s 完成。基准窗口止于 {more['original_clock_range_s']:.3f} s，同一 BAG 物理记录止于 {more['same_bag_end_s']:.3f} s。这一列使用原始曝光时刻和反事实轨迹的光学重放。"
            )
    cut = deps["continuous_link2_sections"]["initial"]
    lines += [
        "",
        f"另外对根关节固定角作连续几何检验。保留的 {deps['originally_optically_admissible_20623']} 个 20623 视点第一关节均在 [{cut['poses_rad'][0]:.3f}, {cut['poses_rad'][1]:.3f}] rad，起点为 0。到达它们必经的 {cut['full_sections']} 个不同截面上，每一个允许的第二关节角都会违反 link2 的静止格心合同。第一关节和第二关节以外的自由度不影响 link2。原图和两张乐观图的各角度闭区间界均已留档，这项证明适用于这些已知地图和这一视点族。",
    ]
    if deps.get("partial_native_prechecks"):
        lines += [
            "",
            "| 观测轨迹 | 原图全占据 learned GCDF 最小分 | 所有后来占据格并集的最小分 | 交接时地图的原生腕部及体积门 |",
            "|---|---:|---:|---:|",
        ]
        for row in deps["partial_native_prechecks"]:
            lines.append(
                f"| [{row['folder']}]({row['receipt']}) | {row['original_map_minimum_learned']:.6f} | {row['final_union_minimum_learned']:.6f} | {row['passed_occupied_wrist_and_volume']} / {row['segments']} |"
            )
        lines += [
            "",
            "learned GCDF 构型空间放行阈值为 0.010。为审核这些部分轨迹，逐段用预测位置和速度作为该段起始状态，并重建此前已融合的地图。实际任务签发和控制器到达仍需要在线记录。",
        ]
    lines += [
        "",
        "上述有限搜索未获得从 q0 到已认证原任务终点的完整顺序，本轮离线搜索获得完整到达见证的次数为 0，未执行新的在线任务窗。外部地面来源可以排除；尚未排除其他能利用截断自由区间的姿态、不同观测顺序和绕行路径。障碍场景原目标已有固定占据导致的全域否定，J4 的障碍条件未触发。",
        "",
        "[逐试验明细](result.json) · [17 格逐项依赖与来源](prerequisite_closure.csv) · [起点可达转角域和第二次闭包](baseline/closure/yaw_reachable.json) · [两格各自首次曝光、像素和原始时钟](shared_observation_receipts.json) · [同一 BAG 实际收尾时序](baseline/extended_recording/result.json) · [固定角截面及逐格证据](baseline/yaw_barrier_initial.json) · [搜索与剩余证据表](effort.csv) · [实测控制与腕部几何上界](baseline/external_wrist_proof/results.md) · [各动作来源及写格](baseline/active_6202497/result.json) · [S6](s6.json)",
    ]
    if (d / "j4/baseline/start_aperture/report.md").is_file():
        lines.extend(["", "[空场起点三关节连续截面、八头三格定向反解与反射器证据](baseline/start_aperture/report.md)"])
    (d / "j4/report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    report(p.parse_args().workspace)
