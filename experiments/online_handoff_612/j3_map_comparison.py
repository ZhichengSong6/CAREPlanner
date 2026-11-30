"""Build the six-map comparison from the immutable candidate ledgers and independent signing receipts."""

import argparse
import csv
import gzip
import hashlib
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


def production_result(directory, row):
    proofs = []
    preview = directory / "production_gcdf_preview.json"
    if preview.exists():
        v = read(preview)
        st = v["start"]
        row["production_occupied_preview"] = dict(
            file=preview.name,
            sha256=sha(preview),
            start_score=st.get("learned_score", st.get("distance_m")),
            threshold=v.get("learned_threshold", v.get("threshold_m")),
            units="learned configuration-space distance",
            start_cell=st["cell"],
            at_shared_start_passed=st["passes"],
            query_all_edges=v["evaluated_every_edge"],
            edge_passes=sum(k["passes"] for k in v["edge_results"]),
        )
        if v["all_paths_excluded_at_shared_start"]:
            proofs.append("shared_start_learned_GCDF")
    motor = directory / "motor_axis_witness.json"
    if motor.exists():
        m = read(motor)
        if m["minimum_final_occupied_volume_deficit_m"] > 0:
            proofs.append("every_original_goal_pose_intersects_occupied_volume_guard")
            row["rigid_motor_proof"] = dict(
                file=motor.name,
                sha256=sha(motor),
                solid=m["solid"],
                cell=m["cell"],
                boxes=m["cylinder_over_all_poses"]["boxes_evaluated"],
                upper_clearance_m=m["cylinder_over_all_poses"]["certified_upper_m"],
                required_clearance_m=m["occupied_half_diagonal_m"],
                minimum_deficit_m=m["minimum_final_occupied_volume_deficit_m"],
            )
    r = row["all_goal_rigid_wrist_bounds"]["UNKNOWN"]
    if r["all_ik_blockers"]:
        proofs.append("every_original_goal_pose_conflicts_with_current_UNKNOWN")
    w = directory / "wrist_preview.json"
    if w.exists():
        v = read(w)
        row["measured_wrist_preview"] = dict(
            file=w.name,
            sha256=sha(w),
            prefixes=v["segments"],
            rejects=v["rejected"],
            first=v["first"],
        )
    ns = directory / "native_signing/result.json"
    row["selected_final_status"] = (
        "not_submitted_no_admissible_goal"
        if row.get("goal_holds_allowed") == 0
        else "not_evaluated"
    )
    row["fully_certified_s"] = None
    row["fully_certified_s_from_original"] = None
    if ns.is_file():
        native = read(ns)
        if native["input_map"] != row["native_grid_state_sha256"]:
            raise ValueError("Selected-point signing map identity differs")
        ledger = ns.with_name("segments.jsonl")
        with ledger.open() as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        moving = [r for r in records if r["role"] == "moving_path"]
        if (
            not records
            or records[0]["role"] != "start_hold"
            or records[0]["pass_final"] != native["start_hold"]["pass_final"]
            or len(moving) != native["path_segments"]
            or [r["index"] for r in moving] != list(range(len(moving)))
            or sum(r["pass_final"] for r in moving) != native["path_pass"]
        ):
            raise ValueError(
                "Selected-point signing receipt differs from its native prefix ledger"
            )
        first_failure = next((r for r in moving if not r["pass_final"]), None)
        if first_failure != native["first_failed"]:
            raise ValueError(
                "The first native refusal must match its complete prefix record"
            )
        approved = (
            native["start_hold"]["pass_final"]
            and native["path_pass"] == native["path_segments"]
            and native["path_segments"] > 0
        )
        row["independent_native_signing"] = dict(
            file=str(ns.relative_to(directory)),
            sha256=sha(ns),
            start=native["start_hold"]["pass_final"],
            full=native["path_segments"],
            pass_final=native["path_pass"],
            first_failed_index=(native["first_failed"] or {}).get("index"),
            first_failed_prefix_number=(first_failure["index"] + 1)
            if first_failure
            else None,
            first_failed_wrist_cells=first_failure.get("wrist_occupied_cell_ids", [])
            if first_failure
            else [],
            first_failed_gcdf_pass=first_failure.get("gcdf") if first_failure else None,
            first_failed_vbc_pass=(
                not first_failure.get("vbc", {}).get("violation", True)
                and first_failure.get("vbc", {}).get("success", False)
            )
            if first_failure
            else None,
            ledger_file=str(ledger.relative_to(directory)),
            ledger_sha256=sha(ledger),
        )
        row["selected_final_status"] = (
            "all_selected_prefixes_pass"
            if approved
            else "tested_start_only"
            if not native["path_segments"]
            else "selected_start_or_prefix_refused"
        )
        if native["path_segments"] and native["trajectory_file_sha256"] != sha(
            directory / "best_trajectory.json.gz"
        ):
            raise ValueError("Selected-point signing trajectory identity differs")
        if approved and any(p != "shared_start_learned_GCDF" for p in proofs):
            raise ValueError(
                "A final-node approval conflicts with a proven original-goal geometric obstruction"
            )
        if approved and not proofs:
            row["fully_certified_s"] = row["best_certified_i2_s"]
            row["fully_certified_s_from_original"] = row[
                "best_certified_i2_total_from_q0_s"
            ]
    row["fixed_map_obstructions"] = proofs
    row["native_final_signing_status"] = (
        "excluded_on_this_map"
        if proofs
        else "approved"
        if row["fully_certified_s"] is not None
        else "pending_or_no_final_certificate"
    )
    row["within_60s_from_original"] = (
        False
        if proofs
        else (
            row["fully_certified_s_from_original"] <= 60
            if row["fully_certified_s_from_original"] is not None
            else None
        )
    )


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
                native_grid_state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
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
            production_result(p, row)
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
                "all_occupied_precheck_at_start",
                "selected_final_start_hold",
                "selected_final_passed_prefixes",
                "selected_final_tested_prefixes",
                "selected_final_status",
                "production_pipeline_status",
                "full_certified_duration_s",
                "full_certified_from_original_q0_s",
                "within_60s",
                "proofs",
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
                    r.get("production_occupied_preview", {}).get(
                        "at_shared_start_passed"
                    ),
                    r.get("independent_native_signing", {}).get("start"),
                    r.get("independent_native_signing", {}).get("pass_final"),
                    r.get("independent_native_signing", {}).get("full"),
                    r["selected_final_status"],
                    r["native_final_signing_status"],
                    r["fully_certified_s"],
                    r["fully_certified_s_from_original"],
                    r["within_60s_from_original"],
                    "|".join(r["fixed_map_obstructions"]),
                ]
            )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    make(p.parse_args().workspace)
