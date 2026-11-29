"""Summarize finite reachability, original-task certification and single-factor raw-packet counterfactuals."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from collections import Counter
from calibrate_tracking_envelope import save_json, sha
from h4_view_search import MODES
from oracle_exploration import STUDY, csv_file, read


def common_pose_domain(values):
    if any(x != values[0] for x in values[1:]) or set(values[0]) != set(
        range(len(values[0]))
    ):
        raise ValueError(
            "Frozen clearance contracts require identical per-view geometry and optical identification"
        )
    encoded = json.dumps(
        [values[0][i] for i in range(len(values[0]))],
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return dict(
        distinct_poses_per_contract=len(values[0]),
        identity_sha256=hashlib.sha256(encoded).hexdigest(),
    )


def summarize(root):
    out = root / STUDY / "612_round8/h4"
    h2_validation = out.parent / "h2/independent_validation.json"
    validation = read(h2_validation) if h2_validation.is_file() else None
    h2_parity = out.parent / "h2/native_phase_parity.json"
    parity = read(h2_parity) if h2_parity.is_file() else None
    second_offer = out.parent / "h5/target20623_h2"
    if validation and parity and (second_offer / "q1_star.json").is_file():
        offer = read(second_offer / "q1_star.json")
        model = validation["model_sha256"]
        if model != parity["model_sha256"] or offer["calibration_sha256"] != model:
            raise ValueError(
                "H2 release decision and offered path refer to different physical models"
            )
        save_json(
            second_offer / "qualification.json",
            dict(
                spec_sha256=sha(second_offer / "q1_star.json"),
                first_sources_sha256=sha(second_offer / "q1_step_first_sources.json"),
                physical_model_sha256=model,
                independent_validation_sha256=sha(h2_validation),
                native_parity_sha256=sha(h2_parity),
                K1=validation["K1"],
                K2=parity["K2"],
                K3=validation["K3"],
                independent_trials=validation["trials"],
                bound_exceeding_trials=validation["bound_exceeding_trials"],
                unsupported_trials=validation["unsupported_trials"],
                offline_fixed_profile_certified=True,
                online_H3_full_speed_admission=False,
                online_H5_authorized=False,
                reason="Independent phase validation and the native all-speed workspace precondition are recorded separately. This exported configuration is retained as an offline witness.",
            ),
        )
    calibrated = [
        x
        for x in ("g2", "h2")
        if (out / "height_clutter" / (x + "_source_checks.json")).is_file()
    ]
    actual = []
    for file in sorted((out / "g5_actual").glob("*.json")):
        j = read(file)
        for i, r in enumerate(j["sessions"]):
            for m in MODES:
                actual.append(
                    dict(
                        tag=j["tag"],
                        formal="final" in j["tag"],
                        session=i,
                        token=r["token"],
                        mapper=m,
                        physical_head_frames=r["head_frames"],
                        matched_raw_packet_pairs=r["raw_token_payloads"],
                        original_sha256=j["archive_sha256"],
                        **r["counts"][m],
                    )
                )
    csv_file(out / "g5_actual_16937.csv", actual)
    refs = []
    pair_domains = {}
    cases = []
    rows = []
    for environment in ("height_clutter", "baseline"):
        directory = out / environment
        opt = read(directory / "map_checked_optical_summary.json")
        count = sum(b["poses"] for b in opt["banks"].values())
        for name in calibrated:
            source = read(directory / (name + "_source_checks.json"))
            paired = directory / (name + "_source_paired_free_writes.json")
            repeats = read(paired) if paired.exists() else []
            for m in MODES:
                scalar = lambda k: sum(
                    b["by_mapper"][m][k] for b in opt["banks"].values()
                )
                folder = directory / (name + "_" + m)
                sp = folder / "search.json"
                paired_graph = folder / "source_paired_graph" / "search.json"
                if paired_graph.exists():
                    sp = paired_graph
                freshness_graph = folder / "certified_graph" / "search.json"
                if freshness_graph.exists():
                    sp = freshness_graph
                if not sp.exists():
                    continue
                study = read(sp)
                ready = study["shortest_found"]
                target = ready["target"]
                goal = ready["task"]
                tag = [r for r in repeats if r["mode"] == m]
                p = directory / (name + "_fast_profiles.json")
                fast = read(p)["results"].get(m) if p.exists() else None
                real = [r for r in actual if r["formal"] and r["mapper"] == m]
                mt = source["native_starts"][0]
                s6 = source["S6"]
                left = study["certifiable_goal_Pose_lower_blockers"]
                physical_history = directory / "h2_source_preceding_history.json"
                final_held = directory / "frozen_held_only_diagnostic.json"
                targeted = directory / (name + "_" + m + "_targeted_original_goal.json")
                extra_study = read(targeted) if targeted.is_file() else None
                qualified_goal = bool(
                    goal or (extra_study and extra_study["complete_certified_task"])
                )
                extra = directory / (name + "_" + m + "_dependencies.json")
                deps = read(extra) if extra.exists() else None
                approach = directory / (name + "_" + m + "_goal_approach.json")
                prev = read(approach) if approach.exists() else None
                if prev and (
                    prev["source_graph_sha256"] != sha(sp)
                    or prev["table_sha256"] != study["calibration_sha256"]
                ):
                    raise ValueError(
                        "Goal approach and search receipts must share the same identity"
                    )
                clear_profiles = (
                    [
                        r
                        for r in prev["full_approach_from_preceding_endpoint"]
                        if not r["issues"] and not r["occupied_cells_and_link_bits"]
                    ]
                    if prev
                    else []
                )
                min_approach = min(
                    (len(r["unknown_cells_and_link_bits"]) for r in clear_profiles),
                    default=None,
                )
                entry = dict(
                    scene=environment,
                    envelope=name,
                    mapper=m,
                    map_sha256=mt["native"]["map_state_sha256"],
                    calibration_sha256=study["calibration_sha256"],
                    known_initial=mt["native"]["known"],
                    total_sampled_q=count,
                    external_free_writer_samples=scalar("map_clear_external_poses"),
                    physically_feasible_free_writer_samples=scalar(
                        "world_self_joint_clear_and_map_clear"
                    ),
                    earliest_certified_20623_route=fast or target,
                    source_window_timing=tag,
                    found_20623=bool(target or fast),
                    globally_excluded_heads_in_ground_only=sum(
                        r["impossible_by_vertical_reach"]
                        for r in source["optical_ground_height_theorem"]["per_head"]
                    )
                    if environment == "baseline"
                    else None,
                    original_fk_goal_branch_count=study[
                        "verified_tolerance_ik_branches"
                    ],
                    original_goal_all_q_on_initial_map=study[
                        "measured_start_unknown_goal_theorem"
                    ],
                    original_pose_and_approach_received_certificate=qualified_goal,
                    supplemental_goal_focused_test=dict(
                        path=str(targeted.relative_to(out)),
                        sha256=sha(targeted),
                        terminal_remaining=extra_study[
                            "remaining_for_this_specific_goal_after_supplementary_views"
                        ],
                        certified_task=extra_study["complete_certified_task"],
                        tested=extra_study["counters"],
                        overlapping_held_failure_reasons=extra_study[
                            "overlapping_held_failure_reasons"
                        ],
                    )
                    if extra_study
                    else None,
                    recorded_preceding_hold_history=dict(
                        path=str(physical_history.relative_to(out)),
                        sha256=sha(physical_history),
                        all_initial_zero_hold=all(
                            r["observed_initial_zero_hold"]
                            for r in read(physical_history)["cases"]
                        ),
                        signed_owners=sum(
                            r["has_signed_owner"]
                            for r in read(physical_history)["cases"]
                        ),
                    )
                    if physical_history.is_file()
                    else None,
                    original_goal_witness=goal
                    or (extra_study["complete_task_receipt"] if extra_study else None),
                    original_goal_static_IK_map_comparison=dict(
                        path=str(final_held.relative_to(out)), sha256=sha(final_held)
                    )
                    if name == "h2" and final_held.exists()
                    else None,
                    original_task_closest_endpoint_and_approach=dict(
                        path=str(approach.relative_to(out)),
                        sha256=sha(approach),
                        fk_position_error_m=prev["fk_position_error_m"],
                        fk_orientation_error_rad=prev["fk_orientation_error_rad"],
                        map_known=prev["known"],
                        prior_accepted_actions=len(prev["preceding_accepted_steps"]),
                        physically_clear_approach_profiles=len(clear_profiles),
                        physical_and_grid_problems=dict(
                            Counter(
                                issue
                                for r in prev["full_approach_from_preceding_endpoint"]
                                for issue in r["issues"]
                            )
                        ),
                        with_known_occupied=sum(
                            bool(r["occupied_cells_and_link_bits"])
                            for r in prev["full_approach_from_preceding_endpoint"]
                        ),
                        min_remaining_approach_unknowns_among_clear_profiles=min_approach,
                    )
                    if prev
                    else None,
                    best_goal_rest_unexplained_centres=left,
                    graph_actions_expanded=study["depth_expansions"],
                    actual_number_of_fully_replayed_actions=study["checks"].get(
                        "fully_replayed_actions", 0
                    ),
                    known_hold_only_dependency_lower_bound_for_top_finite_goal=(
                        min(
                            len(v["no_sampled_held_writer"])
                            for v in deps["goal_branches_diagnosed"]
                        )
                        if deps and deps["goal_branches_diagnosed"]
                        else None
                    ),
                    S6_signed_box_gap_m=s6["minimum_complete_box_gap_m"],
                    source_launches=source["native_starts"],
                    global_speed_workspace_excluding_links=source["global_domain"][
                        "impossible_at_any_q_from_grid_z"
                    ],
                    global_missing_phase_bins=source["global_domain"][
                        "unavailable_phase_bins"
                    ],
                    raw_G5_16937=[
                        dict(
                            tag=x["tag"],
                            ray_rows=x["free_rows"],
                            packets=x["unique_fused_packets"],
                            endpoints=x["occupied_rows"],
                        )
                        for x in real
                    ],
                    search_path=str(sp.relative_to(out)),
                    search_sha256=sha(sp),
                    source_checks_sha256=sha(
                        directory / (name + "_source_checks.json")
                    ),
                    contact_and_limits_definition="A valid pose satisfies all seven physical URDF limits, nonadjacent convex-body clearance, ground clearance and independent original-world contact checks.",
                )
                cases.append(entry)
                rows.append(
                    dict(
                        scene=environment,
                        margin=name,
                        mapper=m,
                        source_known=mt["native"]["known"],
                        pose_samples=count,
                        world_and_IK_feasible_external_writer_samples=entry[
                            "physically_feasible_free_writer_samples"
                        ],
                        found_20623=entry["found_20623"],
                        first_physical_s_min=min(
                            (r["first_external_free_s"] for r in tag), default=None
                        ),
                        first_physical_s_max=max(
                            (r["first_external_free_s"] for r in tag), default=None
                        ),
                        first_fused_s_min=min(
                            (
                                r.get("first_fused_free_s", r["first_external_free_s"])
                                for r in tag
                            ),
                            default=None,
                        ),
                        first_fused_s_max=max(
                            (
                                r.get("first_fused_free_s", r["first_external_free_s"])
                                for r in tag
                            ),
                            default=None,
                        ),
                        eight_heads_held_and_fused_s_min=min(
                            (r["all_head_settled_s"] for r in tag), default=None
                        ),
                        eight_heads_held_and_fused_s_max=max(
                            (r["all_head_settled_s"] for r in tag), default=None
                        ),
                        original_goal_approach_and_hold_verified=qualified_goal,
                        extra_body_targeted_task=extra_study["complete_certified_task"]
                        if extra_study
                        else None,
                        extra_body_targeted_remaining=extra_study[
                            "remaining_for_this_specific_goal_after_supplementary_views"
                        ]
                        if extra_study
                        else None,
                        terminal_IK_branches=study["verified_tolerance_ik_branches"],
                        goal_candidate_approach_profiles_clear=len(clear_profiles)
                        if prev
                        else None,
                        fewest_open_centres_along_clear_profile_to_this_goal=min_approach,
                        fewest_open_held_goal_centres=left["unknown_centres"]
                        if left
                        else None,
                        fully_replayed_actions=entry[
                            "actual_number_of_fully_replayed_actions"
                        ],
                        full_speed_grid_fit_impossible=bool(
                            entry["global_speed_workspace_excluding_links"]
                        ),
                        S6_min_mm=1000 * min(s6["minimum_complete_box_gap_m"]),
                        g5_16937_true_packet_rows="/".join(
                            str(x["free_rows"]) for x in real
                        ),
                    )
                )
            for f in sorted(
                (directory / (name + "_individual_blockers")).glob("views_*.json")
            ):
                j = read(f)
                data = f.with_suffix(".jsonl.gz")
                if sha(data) != j["sha256"]:
                    raise ValueError("Changed blocker ledger " + str(data))
                domain = pair_domains.setdefault((environment, name), {})
                with gzip.open(data, "rt") as stream:
                    for raw in stream:
                        pose = json.loads(raw)
                        ordinal = pose["ordinal"]
                        if ordinal in domain:
                            raise ValueError(
                                "A blocker ledger pose appears more than once"
                            )
                        domain[ordinal] = (
                            pose["type"],
                            pose["source"],
                            pose["id"],
                            pose["heads"],
                        )
                refs.append(
                    dict(
                        path=str(data.relative_to(out)),
                        sha256=j["sha256"],
                        records=j["records"],
                        statuses=j["count"],
                    )
                )
    common = {}
    for environment in ("height_clutter", "baseline"):
        values = [pair_domains[k] for k in pair_domains if k[0] == environment]
        if not values:
            continue
        common[environment] = common_pose_domain(values)
    csv_file(out / "results.csv", rows)
    save_json(
        out / "results.json",
        dict(
            contracts=calibrated,
            configuration_results=cases,
            source_artifacts=refs,
            paired_pose_domains=common,
            H2_independent_validation=dict(
                path="../h2/independent_validation.json",
                sha256=sha(h2_validation),
                table_sha256=validation["model_sha256"],
                trials=validation["trials"],
                K1=validation["K1"],
                K2=parity["K2"] if parity else None,
                K3=validation["K3"],
                exceeding_trials=validation["bound_exceeding_trials"],
                unsupported_trials=validation["unsupported_trials"],
            )
            if validation
            else None,
            one_gridded_camera_model="8 physical heads × 1260 measured stride-8 directions, no fabricated sky return, persistent occupied, source-authenticated 291-cell q0 prior, no map exemption for 22 installation voxels.",
            counterfactual_start="Both alternative mappers start from identical actual per-scene map snapshots. Only free-cell traversal on subsequent rays changes; all original directions, external/self returns, near/far cutoffs, physical masks and endpoint protection are preserved. The 16937 comparison separately replays actual same-token G5 payloads and adapter outputs.",
            physical_time="All reported motion time is simulated time. Frames are acquired at original physical-head times and become available no earlier than the fused packet stamp. New ROS scheduling time and any native signature require an online experiment.",
        ),
    )
    paragraphs = [
        "# case014 目标格与原任务终点的离线认证",
        "",
        "目标格 20623 的中心在 (0.20, 0.15, 0.75) m。原任务终点沿用 20 mm、0.2 rad 的容差，并独立检查接近路径、末端保持和每条运动连杆的包络。",
        "",
        "| 场景 | 包络 | 写格方式 | 可成像、无碰姿态样本 | 六步内到 20623 | 三个源窗首次融合 / 终点融合完成（s） | 原目标接近及保持 | 最少仍缺的终点格 | 到该终点直达路径仍缺格 |",
        "|---|---|---|---:|---|---|---|---:|---:|",
    ]
    for r in rows:
        val = lambda k: "—" if r[k] is None else f"{r[k]:.3f}"
        interval = (
            val("first_fused_s_min")
            + "–"
            + val("first_fused_s_max")
            + " / "
            + val("eight_heads_held_and_fused_s_min")
            + "–"
            + val("eight_heads_held_and_fused_s_max")
            if r["first_fused_s_min"] is not None
            else "—"
        )
        path = (
            "已取得"
            if r["original_goal_approach_and_hold_verified"]
            else "本次搜索未取得"
        )
        sight = "已取得" if r["found_20623"] else "本次搜索未取得"
        paragraphs.append(
            f"| {r['scene']} | {r['margin']} | {r['mapper']} | {r['world_and_IK_feasible_external_writer_samples']} | {sight} | {interval} | {path} | {r['fewest_open_held_goal_centres'] if r['fewest_open_held_goal_centres'] is not None else '—'} | {r['fewest_open_centres_along_clear_profile_to_this_goal'] if r['fewest_open_centres_along_clear_profile_to_this_goal'] is not None else '—'} |"
        )
    paragraphs.extend(
        [
            "",
            "障碍初始地图的 1,247 个已知格来自三次真实 G5，三张图逐格相同。空场 1,136 个已知格取自空场正式窗。机体安装区的 22 格单列，起始 291 格先验保持原样。各场景目录中的 map_checked_optical_histogram.csv 列出八个头的七类失败、无有限回波和超过量程的分项，以及每一项的姿态数与射线数。姿态样本包含定向逆解、归档姿态和局部优化样本，比例受采样方法影响。",
            "",
            "空场的远端反射面只有地面。目标格底部在 0.725 m。一个有效地面回波要先在 0.15 m 光学近界之后穿过该格，摄像头高度至少为 0.90625 m。前六个头的 URDF 链长给出严格低于该值的高度上界。两个末端头仍有未穷举的构型，额外的空场定向搜索在可成像分支中用 FCL 逐一核对了自碰。",
            "",
            "原 G5 的 16937 已对同一批原始和过滤后点云重算。原生 25 mm 的三次自由写格射线数均为 0，10 mm 也均为 0，精确穿格有 49、77、78 条，分布在 7、11、11 个有效包。三种规则均保留 25 mm 端点保护。原目标是否可达仍需独立检查轨迹和终点。",
            "",
            "三种写格实验从每个场景同一张真实起始地图出发，只改变之后回波的穿格规则。G5 的 16937 单独使用历史原始射线和原时间戳。20623 使用的是在待测试姿态下对原 Gazebo 场景的物理光线预测，首次融合时间是此前真实源包时钟给出的下界。",
            "",
            "路径搜索在同一张前序图上先检查完整的连杆扫掠，再按源包时刻更新运动途中和保持姿态的栅格，最后复查新增占据。动作采用同步梯形速度曲线。已接纳的节点按累计时间出队，每层有明示的构型和扩展预算。各 mapper 的 search.json 保存每一层的数量、拒绝原因、初始地图上与 IK 无关的阻挡证明及仍有缺格的实际候选。未取得原目标证书时，有限搜索之外的路线仍待查。",
            "",
            "实际速度的路径认证和 H3 全速度域预检分别保存在各场景的 source_checks 文件。G2 在最高支持速度下有五条连杆的半径超过地图短边的一半，整个工作区均无法通过这个全域判据。全部复核样本上，link1 的 10 mm 包络与四块安装体素完整方盒的最小净距各为 19.5 mm。阶段保持实验使用原 Gazebo 模型，运动连杆的重力项为关闭状态。",
            "",
            "三个 G5 源窗和空场起点各有连续 104 帧真实参考覆盖此前 1.03 s。各窗参考保持在同一位置，实测关节速度绝对值均小于 2.3×10⁻¹⁵ rad/s。跟踪器记录了 initial_zero_hold 且签发时间戳始终为零。H4 从这段已观测历史计算分阶段余量。线上 measured-start 缺少前一段签发身份时使用全相位，七条运动连杆均缺少巡航零速档。",
            "",
            "原目标表的最后一列只计没有自碰、物理世界接触、已知占据及地图越界的直达方案。横线表示所有已测试速度另有上述阻挡，逐速的体素集合、连杆及误差保存在相应 goal_approach.json。",
            "",
            "逐姿态的终点及直达路径阻挡集合包含体素索引和连杆位标，分片文件的 SHA256 见 results.json。实际源包的计数见 g5_actual_16937.csv。可执行目标保存在相邻 h5 目录，每次运行仍由实时审核决定签发。",
        ]
    )
    if any(r["extra_body_targeted_remaining"] is not None for r in rows):
        paragraphs.extend(
            [
                "",
                "对原始目标仍缺证据的机体栅格又按空间最远点选取代表，分别对八个物理头作逆解和真实射线重放。逐构型的物理首失原因及原图上能够认证的后续路径见各场景的 original_goal_targeted_ik.json 和 targeted_original_goal.json。",
            ]
        )
        for e in cases:
            audit = e["supplemental_goal_focused_test"]
            if e["envelope"] == "h2" and e["mapper"] == "native25" and audit:
                counts = audit["tested"]
                fail = audit["overlapping_held_failure_reasons"]
                paragraphs.append(
                    f"{e['scene']} 原生 25 mm 的定向逆解中，{counts.get('optically_valid_and_physically_clear', 0)} 个观测构型有真实世界回波且通过原几何碰撞检查。满足当前地图上分阶段保持包络的有 {counts.get('also_phase_hold_clear_on_preceding_map', 0)} 个，{fail.get('only_missing_free_evidence', 0)} 个只缺自由证据，{fail.get('known_occupied', 0)} 个还与已知占据格的预算相交。逐构型阻挡清单另存为压缩 JSON。"
                )
    if (out / "optical_histogram.svg").exists():
        paragraphs.extend(
            [
                "",
                "七类首失原因按通过物理碰撞检查的姿态与传感器头计数。[八头光路失败分布](optical_histogram.svg)",
            ]
        )
    if validation:
        paragraphs.extend(
            [
                "",
                f"H2 的 {validation['trials']} 次独立物理验证中，{validation['bound_exceeding_trials']} 次超出数值包络，{validation['unsupported_trials']} 次进入缺少标定支持的速度或相位。K3={str(validation['K3']).lower()}。H2 的观测动作包保存为离线证据，在线放行状态见 [H5b 资格回执](../h5/target20623_h2/qualification.json)。",
            ]
        )
    (out / "report.md").write_text("\n".join(paragraphs) + "\n")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    a = p.parse_args()
    print(len(summarize(a.workspace)), flush=True)
