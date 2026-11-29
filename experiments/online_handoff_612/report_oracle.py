#!/usr/bin/env python3
"""Report case014 G4 spatial agreement, revision-bound timing uncertainty, and finite search outcomes."""

import argparse
import csv
from pathlib import Path
import xml.etree.ElementTree as ET

from oracle_exploration import STUDY, WINDOWS, csv_file, read, write
from oracle_ray_model import digest

SOURCE = Path(__file__).resolve().parent


def validation(root, out):
    data = []
    for tag in WINDOWS:
        src = read(out / tag / "validation.json")
        native = read(out / tag / "native_receipt_bounds.json")
        end = src["end_comparison"]
        data.append(
            dict(
                tag=tag,
                fused=src["fused_deliveries"],
                source_poses=src["source_head_frames"],
                snapshots=src["native_snapshots"],
                full_grid=end["all_cells"]["n"],
                known=end["all_cells"]["true_known"],
                new_union=end["new_known_union"]["n"],
                false_known=end["all_cells"]["false_known"],
                missed_known=end["all_cells"]["missed_known"],
                roi=end["task_roi"]["n"],
                roi_new=end["task_roi_new_known_union"]["n"],
                roi_false_known=end["task_roi"]["false_known"],
                roi_missed_known=end["task_roi"]["missed_known"],
                free_occupied_conflicts=src[
                    "end_free_occupied_conflicts_among_both_known"
                ],
                terminal_agreement=end["all_cells"]["agreement"],
                spacetime_agreement=src["time_aggregated_all_cell_agreement"],
                minimum_naive_agreement=src["minimum_snapshot_all_cell_agreement"],
                frames_bound_99=native[
                    "frames_with_independent_99_percent_lower_bound"
                ],
                exact_counter_frames=native["exact_native_packet_count_frames"],
                minimum_exact_counter_bound=native[
                    "minimum_agreement_lower_bound_when_count_exact"
                ],
                minimum_independent_bound=native["minimum_agreement_lower_bound_all"],
                largest_certain_disagreement=native["largest_certain_disagreement"],
            )
        )
    csv_file(out / "validation_windows.csv", data)
    ground = Path("/usr/share/gazebo-11/models/ground_plane/model.sdf")
    visual = ET.parse(ground).getroot().find(".//visual/geometry/plane")
    if visual.findtext("normal") != "0 0 1" or visual.findtext("size") != "100 100":
        raise ValueError("Different physical ground-plane visual")
    w = SOURCE.parents[1]
    manifest = dict(
        geometry_validation_commit="185f1e9",
        revision_comparison_commit="69523d7",
        predictor_input="Seven measured Gazebo joint angles, interpolated at each registered optical head's physical timestamp; packet transport identity and schedule only.",
        masks={
            "q0_URDF_prior_count": 291,
            "fixed_support_voxels": 22,
            "fixed_support_added_to_free": False,
        },
        physical_ground=dict(
            path=str(ground),
            sha256=digest(ground.read_bytes()),
            visual_size_m=[100, 100],
            normal=[0, 0, 1],
            analytic_known_ground=False,
            explanation="The world and possible robot camera ranges are inside the 100 m square.",
        ),
        predictor_sources={
            str(p.relative_to(w)): digest(p.read_bytes())
            for p in [
                SOURCE / "oracle_ray_model.py",
                SOURCE / "oracle_raster.cpp",
                SOURCE / "oracle_exploration.py",
                SOURCE / "oracle_native_sync.py",
                SOURCE / "compute_fixed_mount_mask.py",
                SOURCE / "monitor_grid_replay.py",
            ]
        },
        experimental_sources={
            t: {
                k: read(out / t / "validation.json")[k]
                for k in (
                    "world",
                    "world_sha256",
                    "robot_sha256",
                    "collision_sha256",
                    "archive",
                    "archive_sha256",
                    "bag_sha256",
                    "adapter_trace_sha256",
                    "task_roi_sha256",
                    "fixed_mask_sha256",
                )
            }
            for t in WINDOWS
        },
    )
    write(out / "validation_sources.json", manifest)
    lines = [
        "# case014 离线传感器地图验证",
        "",
        "三条实测轨迹均用七个关节角和原始 URDF 独立做 FK。每窗结束时，33,212 个格子的 UNKNOWN、FREE、OCCUPIED 三态全部相同。每幅图均包含固定安装区的四个未知法兰格。",
        "",
        "|历史窗口|最终已知|先验外新增|任务区新增|终图假已知 / 漏已知|全部快照累计一致|按录包时钟的最差帧|逐帧可独立保证 ≥99%|包数唯一的帧及最差下界|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for x in data:
        lines.append(
            f"|{x['tag']}|{x['known']}|{x['new_union']}|{x['roi_new']}|{x['false_known']} / {x['missed_known']}|{100 * x['spacetime_agreement']:.4f}%|{100 * x['minimum_naive_agreement']:.4f}%|{x['frames_bound_99']} / {x['snapshots']}|{x['exact_counter_frames']}，{100 * x['minimum_exact_counter_bound']:.4f}%|"
        )
    lines += [
        "",
        "每窗原始先验为 291 格，固定安装掩码 22 格，任务区并集 919 格。空场任务区新增为零，该窗“任务区新增集合”分母为零。全图和任务区对照均保留 UNKNOWN，新增集合取终图两边已知格的并集减原始先验。",
        "",
        "八头原始相机为 240×335，水平 55°，由宽高比得到垂直 72.006°，每八像素选一条射线。模型使用原始 SDF 障碍物、地面及 26 个视觉实体的第一交点。深度超出 0.15–0.75 m 和无回波的射线均丢弃。自体返回只计截短的测量前缀。每条保留射线移至光学近面，以 25 mm 步长和 25 mm 端点保护写入 50 mm 地图，按 0.05–1.5 m 审核该有效段。",
        "",
        "录包器和地图回调异步。第一障碍窗的 30.256 ROS s 两帧，录包器已收到第一包，产生 956 个预测新增格，地图仍持有初始 291 格。两张原生地图修订均为 702；随后修订 703 的实图才含第一包。处理包数可能来自多个物理输入，结果保留所有与累计回执、源时间及修订相容的区间。各窗下界不足 99% 的瞬间和每格差异均可逐条复查。",
        "",
        "逐格及时间证据见每窗的 cells.npz、disagreements.csv、snapshots.csv 与 native_receipt_snapshots.csv。源文件、真实场景、原 ROS 包、掩码和版本摘要见 validation_sources.json。",
    ]
    (out / "validation_report.md").write_text("\n".join(lines) + "\n")


def exploration(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    combined = []
    classifications = []
    blocking = []
    first_steps = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), constrained_layout=True)
    colors = ["#09726e", "#b65b30", "#564499"]
    lines = [
        "# case014 离线视点探索",
        "",
        "地图输入由 291 个 q0 先验格开始，每头按原始物理曝光时钟获取模拟深度。每条路径按统一速度裕量及 0.01 rad 欧氏关节步距审核。真实仿真在线执行和离线估时分别记录。",
        "",
        "|场景|种子|到达|轮数|关节路长 rad|运动及观测 s|最后位置误差 cm|最后姿态误差 rad|最后未知任务格|终止原因|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for col, scene in enumerate(("baseline", "height_clutter")):
        for j, seed in enumerate((6171401, 6171402, 6171403)):
            d = out / "exploration" / (scene + "_" + str(seed))
            r = read(d / "result.json")
            curve = read(d / "growth.json")
            blocked = read(d / "remaining_summary.json")
            bound = read(d / "terminal_clearance_certificate.json")
            first = read(d / "q1_step_first_sources.json") if r["q1_star"] else None
            labels = (
                "only_inside_minimum_depth",
                "no_sampled_in_range_field_of_view",
                "occluded_by_known_occupied_in_all_sampled_in_range_rays",
                "visible_only_from_sampled_poses_rejected_by_UNKNOWN",
                "visible_from_rejected_samples_mixed_or_other_reason",
                "visible_from_certified_sample_path_or_selection_unresolved",
                "in_view_without_finite_return",
                "self_occluded",
                "mixed_optical_evidence_or_no_valid_mapper_segment",
            )
            counts = {k: blocked["categories"].get(k, 0) for k in labels}
            if sum(counts.values()) != blocked["unknown_roi_cells"]:
                raise ValueError("Optical classification denominator differs")
            classifications.append(dict(scene=scene, seed=seed, **counts))
            if first:
                exposure = first["target_first_known"]
                first_steps.append(
                    dict(
                        scene=scene,
                        seed=seed,
                        flat=first["target_flat"],
                        motion_and_dwell_s=first["first_step_end_time_s"],
                        end_view_new=first["endpoint_view_gain"],
                        whole_step_new=first["full_motion_gain"],
                        whole_step_new_roi=len(first["full_motion_new_roi_cells"]),
                        first_known_time_s=exposure["time_since_start_s"],
                        first_known_state=exposure["state"],
                        q1_star=first["q1_star"],
                        source=exposure["simultaneous_head_witnesses"],
                    )
                )
            domain = r["goal_rest_witness"] or []
            with (d / "remaining_corridor_cells.csv").open() as stream:
                optics_rows = {int(a["flat"]): a for a in csv.DictReader(stream)}
            for record in bound["universally_blocking_unknown_cells"]:
                opt = optics_rows.get(record["flat"], {})
                blocking.append(
                    dict(
                        scene=scene,
                        seed=seed,
                        **record,
                        required_r0_m=bound["required_unknown_center_static_margin_m"],
                        finite_diagnostic_poses=blocked["finite_joint_poses"],
                        seen_from_unknown_rejected=opt.get(
                            "seen_from_unknown_rejected"
                        ),
                        seen_from_other_rejected=opt.get("seen_from_other_rejected"),
                        seen_from_certified=opt.get("seen_from_certified"),
                        optical_category=opt.get("category"),
                    )
                )
            if blocked["unknown_roi_cells"] != r["final"]["unknown_corridor"]:
                raise ValueError("Unattributed corridor cells")
            row = dict(
                scene=scene,
                seed=seed,
                success=r["success"],
                rounds=r["rounds"],
                stop=r["reason"],
                joint_path_rad=r["final"]["joint_path_length_rad"],
                end_effector_path_m=r["end_effector_path_m"],
                motion_s=r["final"]["estimated_motion_s"],
                observations_wait_s=r["final"]["endpoint_exposure_wait_s"],
                estimated_s=r["final"]["estimated_motion_and_exposure_s"],
                last_position_error_m=r["final_position_error_m"],
                last_orientation_error_rad=r["final_orientation_error_rad"],
                unknown_roi=r["final"]["unknown_corridor"],
                final_known=r["final"]["known"],
                task_tolerance_ik_candidates=r["qualifying_distinct_ik"],
                statically_certified_ik_candidates_among_tested=sum(
                    a.get("static") is None for a in domain
                ),
                final_tested_goal_candidates=len(domain),
                domain_rejected_edges=r["domain_rejected_edges"],
                edges_tested=r["edges"],
                first_target_cell=(r["q1_star"] or {})
                .get("suggested_cell", {})
                .get("flat"),
                q1_star=(r["q1_star"] or {}).get("q1_star"),
                g1_sha256=r["g1_sha256"],
            )
            rows.append(row)
            lines.append(
                f"|{scene}|{seed}|{int(r['success'])}|{r['rounds']}|{row['joint_path_rad']:.2f}|{row['estimated_s']:.2f}|{100 * row['last_position_error_m']:.2f}|{row['last_orientation_error_rad']:.3f}|{row['unknown_roi']}|{r['reason']}|"
            )
            for metric, ax in (("known", axes[0, col]), ("roi_known", axes[1, col])):
                ax.step(
                    [q["round"] for q in curve],
                    [q[metric] for q in curve],
                    where="post",
                    color=colors[j],
                    label=str(seed),
                    linewidth=1.7,
                )
                ax.plot(
                    curve[-1]["round"],
                    curve[-1][metric],
                    "o",
                    color=colors[j],
                    markersize=3,
                )
            combined.append(
                dict(
                    scene=scene,
                    seed=seed,
                    stop=r["reason"],
                    goal_final_witness=r["goal_rest_witness"],
                    remaining_corridor=blocked,
                    terminal_certificate=bound,
                    q1_star=r["q1_star"],
                )
            )
        axes[0, col].set_title("Empty" if scene == "baseline" else "Height clutter")
        axes[1, col].set_xlabel("Exploration round")
        for ax in axes[:, col]:
            ax.grid(axis="y", alpha=0.18)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        axes[0, col].legend(title="Random seed", frameon=False, fontsize=8)
    axes[0, 0].set_ylabel("Known map cells")
    axes[1, 0].set_ylabel("Known task-region cells")
    report = out / "exploration"
    fig.savefig(report / "growth_curves.png", dpi=180)
    fig.savefig(report / "growth_curves.pdf")
    plt.close(fig)
    csv_file(report / "six_runs.csv", rows)
    csv_file(report / "remaining_cell_counts.csv", classifications)
    csv_file(report / "universally_blocking_cells.csv", blocking)
    csv_file(report / "first_steps.csv", first_steps)
    write(report / "six_runs.json", dict(runs=rows, details=combined))
    lines += [
        "",
        "目标使用原场景末端位置、四元数及 2 cm / 0.2 rad 容差，静止保持计 0.1 s。每种子包括原设计关节构型及 128 个起点产生的满足容差关节解。RRT-Connect 次数和 GPU 采样规模均有限。未找到的窗口只限该种子和搜索预算。",
        "",
        "每份 remaining_corridor_cells.csv 覆盖该试验最终仍未知的全部任务格；对应的逐姿态、连杆、格索引和光学见证在同目录。估时包括以每轴 0.1 rad/s、0.5 rad/s² 对每条边设计的运动以及终点等待各头获得新曝光的时间。传感器按历史物理时间，在该离线模型中立即更新地图。具体块状场景的时间戳、发布排队和真实跟踪误差需由在线实验给出。",
    ]
    if blocking:
        common = set.intersection(
            *(
                set(
                    x["flat"]
                    for x in blocking
                    if (x["scene"], x["seed"]) == (row["scene"], row["seed"])
                )
                for row in rows
            )
        )
        for flat in sorted(common):
            witness = next(x for x in blocking if x["flat"] == flat)
            pos = ", ".join(f"{v:.2f}" for v in witness["center_m"])
            lines.extend(
                [
                    "",
                    (
                        f"六张终图的格 {flat}（{pos} m）均为 UNKNOWN。腕部实体 {witness['primitive']} 对该格心的有符号距离在标称目标为 "
                        f"{1000 * witness['nominal_sdf_m']:.3f} mm。允许任意 IK、20 mm 平移及 0.2 rad 转动后，该距离仍至多 "
                        f"{1000 * witness['sdf_upper_for_any_allowed_task_pose_m']:.3f} mm，要求的静止净距为 "
                        f"{1000 * witness['required_r0_m']:.3f} mm。任何满足原任务位姿容差的终点，都需要先改变这个格子的证据状态。"
                    ),
                ]
            )
    lines.extend(
        [
            "",
            f"六次共审核 {sum(x['edges_tested'] for x in rows):,} 条路径边，速度域外拒绝 {sum(x['domain_rejected_edges'] for x in rows)} 次。所用标定文件的 SHA256 为 {rows[0]['g1_sha256']}。独立 44 次全速验收的 2 个域外高速样本仍计入 G1 的 K1 结果。",
            "",
            "六个首步的目标、终点新增格、整步新增格与首个写入的时间在 first_steps.csv。每个实验的 q1_step_first_sources.json 同时列出全程每个新增格的首帧关节姿态、头、像素、有限深度和端点坐标。remaining_cell_counts.csv 单列四类指定原因，以及无有限回波、已有可见但未访问的安全姿态和多种光学原因同时存在的格子。",
        ]
    )
    (report / "readout.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--exploration", action="store_true")
    args = p.parse_args()
    root = args.workspace.resolve()
    output = root / STUDY / "612_round7/g4"
    validation(root, output)
    if args.exploration:
        exploration(output)
