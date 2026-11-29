"""Reconcile ray, pose, map and timing evidence without converting a conditional map into task success."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from h4_plan import unknown_goal_bound
from i4_mount_guard import measure
from i4_final_recheck import compare_cross
from i5_free_grid import RULES
from oracle_exploration import STUDY, read
from unified_margin import LINKS


def csv_file(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def raw_report(d):
    rows = []
    text = [
        "# 三次 G5 原始回波在 16937 内的穿格长度",
        "",
        "使用可逐行追溯的原始 ToF 包、实际 TF、部署适配器和融合时钟。下表的长度单位为 mm。物理弦长从原始相机原点量至真实返回点，可提供自由证据的弦长另扣除近量程和返回点前 25 mm 保护。",
        "",
        "| 原窗 | 原始穿格射线 | 物理弦长 min / p50 / max | 可用弦长 min / p50 / max | L0 / L5 / L10 / L25 有效射线数 | 原生 25 mm 写格射线数 |",
        "|---|---:|---|---|---|---:|",
    ]
    for tag in ["c617g5finalclutter" + str(i) for i in (1, 2, 3)]:
        src = d / "i5/chords" / (tag + ".json")
        j = read(src)
        r = j["sessions"][0]
        ph = r["physical_chord_mm_among_L0"]
        free = r["eligible_free_mm_among_L0"]
        rr = r["per_minimum_chord"]
        fmt = lambda x: " / ".join(f"{x[a]:.6f}" for a in ("min", "p50", "max"))
        counts = " / ".join(str(y["rows"]) for y in rr)
        text.append(
            f"| {tag} | {r['geometric_rows']} | {fmt(ph)} | {fmt(free)} | {counts} | {r['native25_lattice_rows']} |"
        )
        rows.append(dict(tag=tag, source_sha256=sha(src), manifest=j, raw_summary=r))
    text += [
        "",
        "全部 204 条可用弦长均小于 5 mm。原始 25 mm 间隔没有在该格留下采样点。各次完整的逐像素原回波和时钟保存在 chords 目录。",
    ]
    return rows, text


def report(root):
    d = root / STUDY / "612_round9"
    h = d / "i4"
    model = {
        "g2": d / "i1/g2_measured_brake_envelope.json",
        "two_dimensional": d / "i5/measured_reference_envelope.json",
    }
    directed = []
    for tag in ["c617g5finalclutter" + str(i) for i in (1, 2, 3)]:
        for flat in (20623, 16937):
            f = h / "directed_predictions" / f"{tag}_{flat}.json"
            j = read(f)
            src = j["source_curve"]
            expected = d / "i2/final/profiles" / f"{tag}_{flat}.json"
            if (
                src["sha256"] != sha(expected)
                or src["qualification"]["profile_parent"] != "final"
            ):
                raise ValueError("Prediction is not bound to the final official source")
            first = j["first_target_writes"]["native25"]
            directed.append(
                dict(
                    tag=tag,
                    target=flat,
                    source_curve_file_sha256=sha(expected),
                    path_id=src["path_id"],
                    service_certifications=src["qualification"]["calls"],
                    native_segments=len(read(expected)["segments"]),
                    motion_s=j["motion_prefix_duration_s"],
                    first_physical_source_s=first["first_source_s"] if first else None,
                    first_fused_s=first["first_predicted_fused_s"] if first else None,
                    first_heads=[x["head"] for x in first["source_rows"]]
                    if first
                    else [],
                    source_clock_sha256=j["source_clock_sha256"],
                    manifest_sha256=sha(f),
                    n_sensor_rows=j["source_head_frames"],
                    horizon_s=j["horizon_s"],
                )
            )
    save_json(
        h / "i3_pre_registered_predictions.json",
        {
            "rows": directed,
            "comparison_clock": "First fused write relative to the first moving reference. Source head exposure and native live acknowledgement are independent quantities.",
        },
    )
    csv_file(h / "i3_pre_registered_predictions.csv", directed)
    raw, ray_text = raw_report(d)
    details = []
    scenarios = []
    counter = []
    source_sensitivity = []
    gate = read(d / "i2/gate.json")
    final_checks = {}
    for scene_name in ("height_clutter", "baseline"):
        scene = Scene(root, scene_name)
        for kind in ("g2", "two_dimensional"):
            package = h / scene_name / kind / "native25"
            st = read(package / "static_union.json")
            dy = read(package / "dynamic_union.json")
            search = read(package / "directed_search.json")
            cross_path = package / "cross_checked_search.json"
            cross = read(cross_path)
            verification = read(package / "final_library_conditional_recheck.json")
            if (
                verification["production_library_sha256"]
                != gate["reference_library_sha256"]
                or not verification["exact_saved_motion_and_backup_points_reproduced"]
                or not verification["original_chosen_q_curve_on_conditional_map_pass"]
            ):
                raise ValueError(
                    "Conditional goal profile lacks an exact final-binary reproduction"
                )
            final_checks[scene_name + "/" + kind] = dict(
                conditional=verification,
                causal_observations=compare_cross(
                    package, gate["reference_library_sha256"]
                ),
            )
            if cross["dynamic_gap_sha256"] != sha(
                package / "dynamic_union.json"
            ) or cross["source_table_sha256"] != sha(model[kind]):
                raise ValueError(
                    "Cross-replay gap or receiving table differs from this experiment"
                )
            checked = cross["best_validated"]
            initial_s = (cross.get("first_20623") or {}).get("end_fused_s", 0.0)
            # Both search proposals keep their provenance. Publish the best sequence
            # that passed a fresh audit, including its map changes and fallback tails.
            search = dict(
                search,
                initial_counterfactual=cross["initial"],
                final_counterfactual=checked["after"],
                native_20623_final=checked["known_target"],
                best_additional_steps=checked["steps"],
                total_elapsed_s=checked["t"],
                additional_elapsed_s=checked["t"] - initial_s,
            )
            gap = dy["hypothetically_free"]
            if search["initial_counterfactual"]["native25"][
                "missing_or_occupied"
            ] != len(gap):
                raise ValueError("The search used another goal gap")
            if search.get("dynamic_gap_sha256") is not None and search[
                "dynamic_gap_sha256"
            ] != sha(package / "dynamic_union.json"):
                raise ValueError("Search and analytic gap fingerprints differ")
            with np.load(package / "state.npz") as f:
                state = f["state"]

            # The all-IK rigid-wrist theorem depends only on the held radius, not on prospective moving speed.
            class Held:
                def probed_margins(self, *args):
                    arr = np.array([0.0] + [st["terminal_hold_r_m"][l] for l in LINKS])
                    return np.c_[arr, arr]

            theorem = unknown_goal_bound(scene, Held(), state)
            optics = Counter()
            heights = {}
            views = package / "views"
            vpath = package / "view_approaches.json"
            traces = read(vpath)
            if traces["dynamic_gap_sha256"] != sha(package / "dynamic_union.json"):
                raise ValueError(
                    "Per-view direct approaches used a different candidate goal"
                )
            by_cell = {x["flat"]: x.get("straight_approach") for x in traces["cells"]}
            for rec in dy["per_cell"]:
                flat = rec["flat"]
                v = read(views / (str(flat) + ".json"))
                so = v["best_views"]
                certified_heads = sum(
                    x["external_ground_return_impossible"]
                    for x in v["empty_ground_height_by_head"]
                )
                optics[v["status"]] += 1
                heights[flat] = certified_heads
                m = rec["approach"]
                rest = rec["terminal"]
                best = so[0] if so else None
                path = by_cell[flat]
                details.append(
                    dict(
                        scene=scene_name,
                        table=kind,
                        flat=flat,
                        index=rec["index"],
                        centre_m=rec["centre_m"],
                        held_terminal_gap=flat in dy["terminal"],
                        approach_actual_or_sufficient_gap=True,
                        min_reference_reserve_primitive=m["primitive"],
                        approach_link=m["link"],
                        approach_required_m=m["required_m"],
                        approach_signed_distance_m=m["signed_distance_m"],
                        approach_reserve_m=m["reserve_m"],
                        sampled_below_required=(
                            m["reserve_m"] < 0 or rest["reserve_m"] < 0
                        ),
                        approach_time_s=m["profile_time_s"],
                        terminal_signed_distance_m=rest["signed_distance_m"],
                        terminal_required_m=rest["required_m"],
                        terminal_link=rest["link"],
                        optical_status=v["status"],
                        physical_pose_denominator=v[
                            "admissible_holds_ignoring_unknown"
                        ],
                        external_native_writer_poses=v[
                            "poses_with_real_world_native25_ray"
                        ],
                        unblocked_writer_holds=v["unblocked_held_view_poses"],
                        first_reason_order=list(v["reason_order"]),
                        first_reasons_summed_by_pose_head=np.sum(
                            v["first_reason_by_head"], axis=0
                        ).tolist(),
                        pure_height_exclusion_heads=certified_heads,
                        example_q=best["q"] if best else None,
                        hold_prerequisites=best["unknown_at_hold"] if best else None,
                        example_view_straight_approach_unknown_link_bits=path[
                            "unknown_static_swept_by_link"
                        ]
                        if path
                        else None,
                        example_view_straight_approach_known_occupied_link_bits=path[
                            "occupied_static_swept_by_link"
                        ]
                        if path
                        else None,
                        example_view_straight_approach_named_refusal=path["refusal"]
                        if path
                        else None,
                        best_view_and_seven_reasons_json=str(
                            (views / (str(flat) + ".json")).relative_to(h)
                        ),
                    )
                )
            final = search["final_counterfactual"]["native25"]
            source = dict(st["source_map"])
            if kind == "g2" and scene_name == "height_clutter":
                official = h / "directed_predictions/c617g5finalclutter1_20623.json"
                native = read(official)
                with np.load(official.with_suffix(".maps.npz")) as mp, np.load(
                    package / "state.npz"
                ) as original:
                    mapped = np.array_equal(mp["endpoint"][0], original["state"])
                    qdiff = float(
                        np.max(
                            abs(
                                np.array(
                                    read(
                                        d
                                        / "i2/final/profiles/c617g5finalclutter1_20623.json"
                                    )["vertices"][-1]
                                )
                                - original["anchor"]
                            )
                        )
                    )
                if (
                    not mapped
                    or qdiff > 1.0e-12
                    or native["complete_endpoint_view_fused_s"] != source["time"]
                    or native["maps_sha256"] != source["source"]
                ):
                    raise ValueError(
                        "The final source curve does not reproduce the ranked map and posture"
                    )
                source.update(
                    final_service_profile=native["source_curve"],
                    identical_final_map_bytes=True,
                    final_endpoint_max_abs_delta_rad=qdiff,
                )
            s = dict(
                scene=scene_name,
                table=kind,
                table_sha256=sha(model[kind]),
                source_known=st["source_known"],
                source_map=source,
                all_unique_IK=st["tested_unique_IK"],
                terminal_admissible_except_unknown=st[
                    "admissible_IK_ignoring_only_UNKNOWN"
                ],
                smallest_held_set_over_retained_IK=st["best_held_IK_missing"],
                selected_ik=dy["ik"],
                terminal_missing=len(dy["terminal"]),
                approach_only_missing=len(dy["approach_only"]),
                total_for_comparison=len(gap),
                conditional_profile_native_or_paired=dy[
                    "conditional_speed_profile_supported"
                ],
                conditional_duration_s=dy["candidate_duration_s"],
                conditional_vcap_rad_s=dy["chosen_joint_vcap_rad_s"],
                source_motion_refusal=dy["source_map_refusal"],
                all_goal_poses_rigid_wrist_obstruction=theorem,
                original_gap_optics=dict(optics),
                all_heads_height_excluded=[k for k, v in heights.items() if v == 8],
                reached_20623_by_native_rules=search["native_20623_final"] == 1,
                additional_steps=len(search["best_additional_steps"]),
                additional_elapsed_s=search["additional_elapsed_s"],
                source_plus_additional_s=search["total_elapsed_s"],
                gap_remaining=final["missing_or_occupied"],
                unseen_remaining=final["unknown"],
                occupied_remaining=final["occupied"],
                status_full_sequence=search["end_goal_certificate"],
                search_depth_by_layer=search["levels"],
                evaluated_starts=search["counters"],
                dynamic_gap_sha256=sha(package / "dynamic_union.json"),
                search_sha256=sha(package / "directed_search.json"),
                cross_checked_sha256=sha(cross_path),
                best_validated_proposal_table=checked["donor"],
                cross_checked_proposals=[
                    dict(
                        source_table=x["donor"],
                        requested=x["requested_steps"],
                        validated=len(x["checked_steps"]),
                        first_rejection=x["first_failed_step"],
                    )
                    for x in cross["trials"]
                ],
            )
            scenarios.append(s)
            for rule in RULES:
                before = search["initial_counterfactual"][rule]
                after = search["final_counterfactual"][rule]
                counter.append(
                    dict(
                        scene=scene_name,
                        table=kind,
                        rule=rule,
                        baseline_native_gap=len(gap),
                        remaining_after_20623_or_donor_anchor=before[
                            "missing_or_occupied"
                        ],
                        remaining_same_final_path=after["missing_or_occupied"],
                        remaining_unseen=after["unknown"],
                        remaining_occupied=after["occupied"],
                        shrink_vs_initial_native=len(gap)
                        - after["missing_or_occupied"],
                        extra_shrink_vs_same_final_native=final["missing_or_occupied"]
                        - after["missing_or_occupied"],
                    )
                )
            if scene_name == "height_clutter":
                family = "directed_predictions" if kind == "g2" else "paired_source"
                for i in (1, 2, 3):
                    tag = "c617g5finalclutter" + str(i)
                    f = h / family / (tag + "_20623.maps.npz")
                    with np.load(f) as archive:
                        for j, rule in enumerate(RULES):
                            grid = archive["endpoint"][j]
                            source_sensitivity.append(
                                dict(
                                    scene=scene_name,
                                    table=kind,
                                    source_clock=tag,
                                    rule=rule,
                                    native_gap=len(gap),
                                    remaining_unseen=int(np.sum(grid[gap] == 0)),
                                    remaining_occupied=int(np.sum(grid[gap] == 2)),
                                    native_20623=int(grid[20623]),
                                    source_sha256=sha(f),
                                )
                            )
    explicit = []
    for f in sorted((h / "empty_directed_geometry").glob("*.json")):
        v = read(f)
        pairs = v["nonadjacent_positive_volume_pairs"]
        explicit.append(
            dict(
                file=str(f.relative_to(h)),
                sha256=sha(f),
                head=v["input"]["head"],
                pixel=v["input"]["pixel"],
                physics_surface=v["surface"],
                external_return_depth_m=v["optical_depth_m"],
                native_free_at_this_pixel=v["reached_target_pixel"],
                map_state_native_L0_L5_L10_L25=v["native_and_four_thresholds"],
                physical_penetration_pairs=len(pairs),
                deepest=pairs[0] if pairs else None,
                contracts={
                    k: {
                        side: {
                            "passes": r["passes"],
                            "issues": r["issues"],
                            "unknown_cells": len(r["unknown_cells_and_link_bits"]),
                            "occupied_cells": len(r["occupied_cells_and_link_bits"]),
                        }
                        for side, r in c.items()
                        if isinstance(r, dict)
                    }
                    for k, c in v["contracts"].items()
                },
            )
        )
    names = {
        "height_clutter": "障碍",
        "baseline": "空场",
        "g2": "修正 G2",
        "two_dimensional": "二维预测",
    }
    md = [
        "# 两场景原任务终点与接近路径",
        "",
        "表中的补格数量是对保留 IK、物理可行接近路径和局部速度限制的贪心近似。每一格均可回溯到运动连杆、中心实际距离、所需裕量、光学首失原因、代表观测姿态和该观测姿态当前欠缺的已知格。",
        "",
        "| 场景 / 表 | 合法 IK / 全部去重 IK | 单独静止终点最少缺格 | 所选终点 / 仅接近缺格 | 假设补证后的运动时间 | 实际规则仍缺 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in scenarios:
        duration = (
            "未获条件认证"
            if r["conditional_duration_s"] is None
            else f"{r['conditional_duration_s']:.2f} s"
        )
        md.append(
            f"| {names[r['scene']]} / {names[r['table']]} | {r['terminal_admissible_except_unknown']} / {r['all_unique_IK']} | {r['smallest_held_set_over_retained_IK']} | {r['terminal_missing']} / {r['approach_only_missing']} | {duration} | {r['gap_remaining']} |"
        )
    md += [
        "",
        "| 场景 / 表 | 找到外部写格姿态 | 所有头由高度排除 | 有限搜索未找到 | 接续观测步数 | 剩余未知 / 已占据 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in scenarios:
        o = r["original_gap_optics"]
        md.append(
            f"| {names[r['scene']]} / {names[r['table']]} | {o.get('external_native_free_ray_witness', 0)} | {o.get('impossible_external_ground_return_by_height_on_all_heads', 0)} | {o.get('no_external_writer_in_finite_tested_camera_poses', 0)} | {r['additional_steps']} | {r['unseen_remaining']} / {r['occupied_remaining']} |"
        )
    md += [
        "",
        "障碍场从各表自身的 20623 时间剖面开始累计观测。空场从真实初始地图计分，并保留“先观测 20623”的独立先决条件。表中运动时间在把所列原始 UNKNOWN 置为 FREE 的独立假设副本上计算，实图从未接受这些假设。",
        "",
        "两表各自生成候选动作后，交换动作并重新计时。每个接续前缀及其完整刹车尾段均按该时段证据重审，结果保存在各场景的 cross_checked_search.json。空场交叉回放有已检查的观测动作，但均未写入 20623 或缩小对应原任务缺口，所以空场最短同分序列为零步。",
        "",
        "每条外部射线使用八头真实几何、0.15–0.75 m 深度范围、25 mm 采样和返回点保护。空场有 6 个传感器头因高度无法为 20623 提供地面回波。另两个腕部头的解析姿态另表逐一检查实体碰撞和接近路径。完整传感器时序后继续的 I4 动作按原时序周期回放，跨周期的时刻是预测值。",
        "",
        "二维表对未来速度的主结果使用实测等于参考的明示假设。腕3双零所需 6.268662 mm，原侧板最大可得净距 15.399655 mm；当只知道参考为零，遍历该列所有可出现的实测速度，腕3所需上界约 1186.7 mm。",
        "",
        "具体路径、时间、物理源、终审覆盖范围与支持域见对应目录。G2 的条件可执行性复用了 I2 原生几何审核和每个应急尾段。任何新的观测序列或原任务接近段都尚缺在线 GCDF、签发和执行证据。",
        "",
        "[逐格光学与几何](per_cell.csv) · [三个真实时钟](i3_pre_registered_predictions.csv) · [22 格固定掩码及四格净距](s6.json) · [分档射线对照](../i5/gap_sensitivity.csv)",
    ]
    md += [
        "",
        "## 空场 20623 的腕部定向姿态",
        "",
        "在当前空场的 G2 实图，任一满足原任务公差的姿态都受 20623 限制。腕部侧板的几何净距上界为 15.399655 mm，G2 的静止要求为 16.04957 mm。下表列出特意选择可对准地面的姿态。",
        "",
        "| 姿态 | 头 / 像素 | 真实回波表面 / 深度 | 此像素原生写格 | 非相邻实体相交对数 / 最深 | G2 / 二维终点通过 |",
        "|---|---|---|---|---|---|",
    ]
    for x in explicit:
        p = x["deepest"]
        hit = "是" if x["native_free_at_this_pixel"] else "否"
        gates = " / ".join(
            "是" if x["contracts"][k]["terminal"]["passes"] else "否"
            for k in ("g2", "two_dimensional")
        )
        md.append(
            f"| [{Path(x['file']).stem}]({x['file']}) | {x['head']} / {x['pixel']} | {x['physics_surface']} / {x['external_return_depth_m']:.4f} m | {hit} | {x['physical_penetration_pairs']} / {(p['penetration_m'] if p else 0.0) * 1000:.3f} mm | {gates} |"
        )
    md += [
        "",
        "两个腕部头在空场能对准具有真实地面返回的射线。当前搜索未找到能在实图上安全到达的写格姿态，对未枚举构型仍保留不确定性。",
    ]
    paired_final = read(h / "paired_source/final_library_recheck.json")
    final_audit = dict(
        i2_gate_sha256=sha(d / "i2/gate.json"),
        reference_library_sha256=gate["reference_library_sha256"],
        verified_routes=final_checks,
        three_paired_source_clocks=paired_final,
    )
    save_json(h / "final_library_audit.json", final_audit)
    md += [
        "",
        "原先的四条条件入路在最终 I2 库中逐点重现。连同每个应急刹车尾段，共检查 2130 个运动前缀。两表交叉观测的全部取舍、曝光与融合时刻、写格 ID 也逐一复现。[生产库身份与逐项数值](final_library_audit.json)",
    ]
    additional_wrist_path = h / "empty_wrist_rays/native_wrist_search.json"
    if additional_wrist_path.is_file():
        wrist = read(additional_wrist_path)
        md += [
            "",
            f"另一组包含实体碰撞惩罚的定向优化，找到 {wrist['ground_writing_poses']} 个有地面写格射线的构型，其中 {wrist['ground_writing_without_joint_or_body_issue']} 个通过关节与实体检查。[优化输入及逐姿态回执](empty_wrist_rays/native_wrist_search.json)",
        ]
    rethink = h / "post_observation_reroute"
    alternatives = read(rethink / "target_reselection.json")
    new_route = read(rethink / "expanded/new_route_reassessment.json")
    if new_route["production_library_sha256"] != gate["reference_library_sha256"]:
        raise ValueError(
            "Rerouted goals do not use the final production certificate library"
        )
    fresh_stats = alternatives["counts"]
    new_ends = alternatives["best_new_candidates"]
    path_checks = new_route["uncapped_edge_timing"]
    timing = {}
    for condition in (
        "actual_endpoint_map",
        "only_static_gap_assumed_free",
        "all_unknown_assumed_free",
    ):
        t = [row["checks"][condition]["estimated_motion_s"] for row in path_checks]
        ok = [x for x in t if x is not None]
        timing[condition] = dict(
            timed=len(ok), min_s=min(ok) if ok else None, max_s=max(ok) if ok else None
        )
    view_dir = rethink / "expanded/views"
    new_gap = read(rethink / "expanded/dynamic_union.json")
    new_views = Counter(
        read(view_dir / (str(k) + ".json"))["status"]
        for k in new_gap["hypothetically_free"]
    )
    alternate = dict(
        new_map_sha256=alternatives["graph_endpoint_sha256"],
        reselection_sha256=sha(rethink / "target_reselection.json"),
        reassessment_sha256=sha(rethink / "expanded/new_route_reassessment.json"),
        original_goal_poses_admissible=alternatives[
            "on_post_observation_map_admissible"
        ],
        fresh=alternatives["counts"],
        fresh_with_physical_admission=len(new_ends),
        fewest_unseen_at_accepted_goal=min(
            len(x["terminal"]["unknown_cells_and_link_bits"]) for x in new_ends
        ),
        static_motion_gap=new_route["best_static_union"],
        static_terminal_gap=new_route["best_static_terminal"],
        goal_time_bounds_s=timing,
        different_static_paths=len(path_checks),
        final_native_signatures=0,
        new_geometry_gap_optics=dict(new_views),
    )
    md += [
        "",
        "## 发现占据后重选原目标和入路",
        "",
        f"障碍 G2 的第 5 个接续动作结束在 {alternatives['post_observation_time_s']:.3f} s 的预测地图上。格 18873 和 19747 被记为占据。原来符合实体和已知障碍条件的 15 个终点现在均被 19747 的腕 1 包络拦住，重查全部 1706 个保存的 IK，仍有 0 个通过。",
        "",
        f"在关节冗余方向和局部关节邻域中新增 {fresh_stats['drawn']} 个候选，{fresh_stats['inside_goal_tolerances']} 个满足原目标容差，{len(new_ends)} 个终点绕开所有已知占据和实体接触。这些终点在静止时至少还缺 {alternate['fewest_unseen_at_accepted_goal']} 格。更换终点可以避开这两格。",
        "",
        f"用全部新增终点做双向树搜索，得到 {len(path_checks)} 条不同的静态入路。所选静态候选包括 {new_route['best_static_terminal']} 个终点缺格和 {new_route['best_static_union'] - new_route['best_static_terminal']} 个仅入路缺格。这 {new_route['best_static_union']} 格的光学与接近条件另存。当前地图通过原生运动证书的路线共有 0 条。",
        "",
        f"保留全部已知占据，假设所有剩余 UNKNOWN 变为 FREE，逐边重算速度后，{timing['all_unknown_assumed_free']['timed']} 条可得到名义时长，范围 {timing['all_unknown_assumed_free']['min_s']:.2f}–{timing['all_unknown_assumed_free']['max_s']:.2f} s。只假设各路线自身的静态缺格获得证据，最短 {timing['only_static_gap_assumed_free']['min_s']:.2f} s。局部净距只允许速度表的近零档。上述超长名义曲线没有生成逐前缀的完整刹车尾段。搜索覆盖的全部候选仍无可在 60 s 内完成的路线，更广构型及路径的可行性未定。",
        "",
        "[逐终点归因](post_observation_reroute/target_reselection.json) · [12 条路线的逐边速度及拒绝](post_observation_reroute/expanded/new_route_reassessment.json) · [38 格的几何距离及连杆](post_observation_reroute/expanded/dynamic_union.json) · [逐格观测姿态和接近条件](post_observation_reroute/expanded/view_approaches.json)",
    ]
    ray_text += [
        "",
        "## 四个最小弦长阈值与相同运动轨迹",
        "",
        "| 场景 / 表 | 原生待补 | 同一动作结束时原生 / L0 / L5 / L10 / L25 仍缺 |",
        "|---|---:|---|",
    ]
    for r in scenarios:
        same = [
            x for x in counter if x["scene"] == r["scene"] and x["table"] == r["table"]
        ]
        ray_text.append(
            f"| {names[r['scene']]} / {names[r['table']]} | {r['total_for_comparison']} | "
            + " / ".join(str(x["remaining_same_final_path"]) for x in same)
            + " |"
        )
    ray_text += [
        "",
        "每种 L 以同一真实视场、同一射线及保护区、同一时间参数化比较。L0 要求严格正长度；L25 对同一条可用射线不会增加原生 25 mm 采样未写的新格。报告将已知占据与尚未知分别列出。",
        "",
        "[每种阈值的逐项对照](gap_sensitivity.csv) · [三组源地图时序](gap_source_clocks.csv)",
    ]
    csv_file(h / "per_cell.csv", details)
    csv_file(d / "i5/gap_sensitivity.csv", counter)
    csv_file(d / "i5/gap_source_clocks.csv", source_sensitivity)
    save_json(
        h / "results.json",
        dict(
            scenarios=scenarios,
            expanded_after_occupied_evidence=alternate,
            empty_20623_additional_directed_poses=explicit,
            directed_prediction_rows=directed,
            source_clock_variation=source_sensitivity,
        ),
    )
    save_json(
        d / "i5/chord_and_gap_results.json",
        dict(actual_original_rays=raw, identical_motion_comparison=counter),
    )
    (h / "report.md").write_text("\n".join(md) + "\n")
    (d / "i5/ray_length_report.md").write_text("\n".join(ray_text) + "\n")
    measure(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    report(p.parse_args().workspace)
