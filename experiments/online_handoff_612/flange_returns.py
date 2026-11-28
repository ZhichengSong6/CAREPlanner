"""Locate finite external ToF returns inside the four 50 mm cells from parked recordings."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import rosbag


def inspect(root, capture, output):
    support = (
        root
        / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime/scripts"
    )
    sys.path.insert(0, str(support))
    from valid_ray_node import array

    rows = []
    traversals = []
    reports = []
    for folder in sorted(capture.glob("view_*")):
        report = json.loads((folder / "report.json").read_text())
        if not report["completed"] or report["task_window"]:
            raise ValueError(f"Incomplete parked capture {folder}")
        targets = np.array(report["targets_m"])
        checks = {p["stamp_ns"]: p for p in report["samples"]}
        found = set()
        with rosbag.Bag(str(folder / "stationary_rays.bag")) as bag:
            for _, packet, _ in bag.read_messages(
                topics=["/parked/valid_interval_fused_rays"]
            ):
                stamp = packet.header.stamp.to_nsec()
                if (
                    stamp in found
                    or hashlib.sha256(packet.data).hexdigest()
                    != checks[stamp]["valid_sha256"]
                ):
                    raise ValueError(
                        f"Packet hash or identity mismatch {folder} {stamp}"
                    )
                found.add(stamp)
                beams = array(packet)
                ray_origin = np.column_stack(
                    [beams["origin_" + k] for k in "xyz"]
                ).astype(float)
                ray_end = np.column_stack([beams[k] for k in "xyz"]).astype(float)
                length = np.linalg.norm(ray_end - ray_origin, axis=1)
                valid_segments = (length >= 0.05) & (length <= 1.5)
                unit = (ray_end - ray_origin) / length[:, None]
                free_end = np.where(beams["hit"] != 0, length - 0.025, length)
                for i, center in enumerate(targets):
                    if not checks[stamp]["free"][i]:
                        continue
                    # Bounding boxes only prune rays. Replay the mapper's actual 25 mm
                    # sampling lattice and the occupied-endpoint veto before recording evidence.
                    possible = valid_segments & np.all(
                        (np.maximum(ray_origin, ray_end) >= center - 0.025)
                        & (np.minimum(ray_origin, ray_end) < center + 0.025),
                        axis=1,
                    )
                    select = np.flatnonzero(possible)
                    packet_z = []
                    for step in np.arange(0.0, 1.50001, 0.025):
                        ids = select[step < free_end[select]]
                        pts = ray_origin[ids] + step * unit[ids]
                        packet_z.extend(
                            pts[
                                np.all(
                                    (pts >= center - 0.025) & (pts < center + 0.025),
                                    axis=1,
                                ),
                                2,
                            ].tolist()
                        )
                    endpoints = ray_end[select[beams["hit"][select] == 0]]
                    packet_z.extend(
                        endpoints[
                            np.all(
                                (endpoints >= center - 0.025)
                                & (endpoints < center + 0.025),
                                axis=1,
                            ),
                            2,
                        ].tolist()
                    )
                    if not packet_z:
                        raise ValueError("Mapper FREE has no measured ray samples")
                    traversals.append(
                        dict(
                            view=folder.name,
                            target=i,
                            fused_stamp_ns=stamp,
                            samples=len(packet_z),
                            lowest_z_m=min(packet_z),
                            highest_z_m=max(packet_z),
                        )
                    )
                beams = beams[beams["hit"] == 1]
                xyz = np.column_stack([beams[k] for k in "xyz"]).astype(float)
                origin = np.column_stack([beams["origin_" + k] for k in "xyz"]).astype(
                    float
                )
                distances = np.linalg.norm(xyz - origin, axis=1)
                valid = (distances >= 0.05) & (distances <= 1.5)
                for i, center in enumerate(targets):
                    match = np.flatnonzero(
                        valid
                        & np.all(
                            (xyz >= center - 0.025) & (xyz < center + 0.025), axis=1
                        )
                    )
                    if bool(len(match)) != checks[stamp]["hit"][i]:
                        raise ValueError(
                            "External endpoints disagree with the original mapper"
                        )
                    for j in match:
                        ray = beams[j]
                        rows.append(
                            dict(
                                view=folder.name,
                                target=i,
                                fused_stamp_ns=stamp,
                                source_stamp_ns=int(ray["source_stamp_sec"]) * 10**9
                                + int(ray["source_stamp_nsec"]),
                                sensor=report["sensor_frames"][int(ray["sensor_id"])],
                                valid_origin_m=origin[j].tolist(),
                                hit_m=xyz[j].tolist(),
                            )
                        )
        if found != checks.keys():
            raise ValueError(f"Missing packets {folder}")
        reports.append(
            dict(
                view=folder.name,
                packets=len(found),
                free_packets=report["free_packets"],
                occupied_packets=report["occupied_packets"],
                q_rad=report["prescribed_q_rad"],
                max_stationary_error_rad=max(
                    report[k]
                    for k in (
                        "initial_max_joint_error_rad",
                        "final_max_joint_error_rad",
                    )
                ),
                bag_sha256=hashlib.sha256(
                    (folder / "stationary_rays.bag").read_bytes()
                ).hexdigest(),
            )
        )
    cells = []
    for i, center in enumerate(targets):
        sample = [r for r in rows if r["target"] == i]
        free = [r for r in traversals if r["target"] == i]
        points = np.array([r["hit_m"] for r in sample])
        radial = np.linalg.norm(points[:, :2], axis=1)
        cells.append(
            dict(
                center_m=center.tolist(),
                free_packets=sum(p["free_packets"][i] for p in reports),
                occupied_packets=sum(p["occupied_packets"][i] for p in reports),
                finite_external_hit_rays=len(sample),
                free_sample_z_min_max_m=[
                    min(r["lowest_z_m"] for r in free),
                    max(r["highest_z_m"] for r in free),
                ],
                hit_z_min_median_max_m=np.percentile(
                    points[:, 2], [0, 50, 100]
                ).tolist(),
                hit_radial_min_max_m=[float(radial.min()), float(radial.max())],
                hits_within_2mm_ground_plane=int(np.sum(abs(points[:, 2]) <= 0.002)),
                hits_outside_95mm_flange=int(np.sum(radial > 0.095)),
                by_sensor=dict(Counter(r["sensor"] for r in sample)),
            )
        )
    record = dict(
        world_sha256=report["world_sha256"],
        task_window=False,
        views=reports,
        cells=cells,
        endpoints=rows,
        traversals=traversals,
    )
    output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    inspect(args.workspace.resolve(), args.capture.resolve(), args.output.resolve())
