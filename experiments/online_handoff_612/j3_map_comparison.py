"""Build the six-map comparison from the immutable candidate ledgers and independent signing receipts."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from audit_mount_envelope import FLANGE_CENTERS, flange_gaps
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from j2_time_diagnosis import distribution, speed_attribution
from j3_route_search import compressed
from oracle_exploration import STUDY, read


def low_speed_witness(rows):
    if not rows:
        return None
    return min(rows, key=lambda x: (x["v_lim_rad_s"], -x["duration_s"]))


def make(root):
    d = root / STUDY / "612_round10"
    records = []
    supports = {}
    for name in ("height_clutter", "baseline"):
        scene = Scene(root, name)
        au = ProfileAudit(
            scene, d.parent / "612_round9/i1/g2_measured_brake_envelope.json", "g2"
        )
        supports[name] = {}
        for code in ("B1", "B2", "B3"):
            p = d / "j3" / name / code
            with np.load(p / "map.npz") as z:
                state = z["state"]
                start = z["q_start"]
                fixed = z["mount_mask"]
            m = read(p / "metadata.json")
            hold = read(p / "goal_hold.json")
            res = read(p / "route_result.json")
            with gzip.open(p / "route_candidates.json.gz", "rt") as f:
                rs = json.load(f)["candidates"]
            verified = [r for r in rs if r["g2_verified"]]
            finite = [r for r in rs if r.get("nominal_s") is not None]
            nominee = (
                min(verified, key=lambda r: r["g2_time_s"])
                if verified
                else (min(finite, key=lambda r: r["nominal_s"]) if finite else None)
            )
            row = dict(
                scene=name,
                map=code,
                map_tag=m["tag"],
                state=m["state_counts"],
                source=m["source"],
                start_elapsed_s=m["elapsed_from_original_start_s"],
                known_20623=m["cell_20623"],
                physically_feasible_goal_poses=hold["legal_static_geometry"],
                goal_holds_allowed=hold["qualified_holds"],
                goals_in_tolerance=hold["goal_in_tolerance"],
                minimum_missing_at_sampled_goal=hold[
                    "fewest_unknown_given_no_occupied"
                ],
                all_goal_rigid_wrist_bounds=hold["universal_ee_rigid_wrist_bounds"],
                different_routes=len(rs),
                finite_i2_estimates=len(finite),
                per_prefix_certified_routes=len(verified),
                best_route=res["best_id"],
                best_certified_i2_s=res["best_duration_s"],
                best_certified_i2_total_from_q0_s=res["best_total_from_original_q0_s"],
                best_examined_nominal_s=nominee.get("nominal_s") if nominee else None,
                native_final_signing_status="see_independent_signing",
                source_npz_sha256=sha(p / "map.npz"),
                sources_sha256=sha(p / "route_candidates.json.gz"),
            )
            if nominee:
                record = p / "speed_intervals.json.gz"
                if record.exists():
                    with gzip.open(record, "rt") as f:
                        metrics = json.load(f)
                else:
                    metrics = speed_attribution(au, state, nominee["vertices"])
                    compressed(record, metrics)
                row.update(
                    limiting=low_speed_witness(metrics),
                    longest_interval=distribution(metrics)["largest_interval"],
                    goal_q=nominee["vertices"][-1],
                    original_goal_position_error_m=nominee[
                        "original_goal_position_error_m"
                    ],
                    original_goal_angle_error_rad=nominee[
                        "original_goal_orientation_error_rad"
                    ],
                )
            snapshots = [start]
            path_file = p / "best_trajectory.json.gz"
            if path_file.is_file():
                with gzip.open(path_file, "rt") as f:
                    trajectory = json.load(f)
                snapshots.extend(
                    x[1]
                    for segment in trajectory["segments"]
                    for x in segment["points"]
                )
            snapshots = np.asarray(snapshots)
            shell = flange_gaps(scene.optics.robot, snapshots)[1]
            supports[name][code] = dict(
                mask_counts=int(len(fixed)),
                fixed_mask_source_sha256=m["mount_mask_sha256"],
                urdf_sha256=m["collision_urdf_sha256"],
                moving_link="link1",
                link_shell_m=0.010,
                q_samples_including_all_best_trajectory_prefix_and_brake_knots=len(
                    snapshots
                ),
                gap_from_shell_to_closed_cell_face_m=np.min(shell, axis=0).tolist()
                if shell.ndim == 2
                else shell.tolist(),
                centres_world_m=FLANGE_CENTERS.tolist(),
                mask_treated_as_free=m["mask_forced_free"],
            )
            records.append(row)
    save_json(d / "j3/s6.json", supports)
    save_json(d / "j3/matrix.json", records)
    with (d / "j3/matrix.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scene",
                "map",
                "unknown",
                "free",
                "occupied",
                "goal_holds",
                "different_routes",
                "I2_approved_routes",
                "I2_best_s",
                "I2_total_from_q0_s",
                "best_nominal_s",
                "limiting_link",
                "limiting_cell",
                "limiting_grid_indices",
                "limiting_speed_rad_s",
                "minimum_sampled_terminal_missing",
            ]
        )
        for r in records:
            c = r["state"]
            w = r.get("limiting", {})
            writer.writerow(
                [
                    r["scene"],
                    r["map"],
                    c["unknown"],
                    c["free"],
                    c["occupied"],
                    r["goal_holds_allowed"],
                    r["different_routes"],
                    r["per_prefix_certified_routes"],
                    r["best_certified_i2_s"],
                    r["best_certified_i2_total_from_q0_s"],
                    r["best_examined_nominal_s"],
                    w.get("link"),
                    w.get("cell"),
                    w.get("index"),
                    w.get("v_lim_rad_s"),
                    r["minimum_missing_at_sampled_goal"],
                ]
            )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    make(p.parse_args().workspace)
