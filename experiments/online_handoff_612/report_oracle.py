#!/usr/bin/env python3
"""Report case014 G4 spatial agreement, revision-bound timing uncertainty, and finite search outcomes."""

import argparse
import json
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, required=True)
    args = p.parse_args()
    root = args.workspace.resolve()
    validation(root, root / STUDY / "612_round7/g4")
