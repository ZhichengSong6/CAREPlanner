"""Replay the actual D2 incident against frozen E1 calibration without issuing commands."""

import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag, replay
from calibrate_tracking_envelope import (
    JOINT_TOPIC,
    SLOP,
    resolve,
    save_json,
    sha,
)
from compute_fixed_mount_mask import RobotGeometry
from signed_path_clearance import SignedGeometry, center_curve, midpoints_and_bounds
from slow_motion_attribution import STUDY, messages
from slow_motion_solves import trajectories
from unknown_distance_tracking import measured_evidence


TAG = "c614d2empty3"


def applied_margin(original, link_inflation):
    return max(original, link_inflation)


def whole_robot_stop_clearance(geometry, curve, cell, margin):
    q, v, times = curve[:, :7], curve[:, 7:14], curve[:, -1] * 1e-9
    curvature = center_curve(q, v, times)
    upper = float(geometry.solid_distances(q, cell[None, :]).min())
    lower = -float("inf")
    for divisions in (1, 2, 4, 8, 16, 32, 64, 128):
        mid, excursion = midpoints_and_bounds(q, curvature, divisions, geometry.lever)
        gap = geometry.solid_distances(mid, cell[None, :])[:, 0, :]
        upper = min(upper, float(gap.min()))
        lower = max(lower, float(np.min(gap - excursion)) - 1e-10)
        if lower > margin + 1e-9 or upper <= margin - 1e-9:
            break
    return dict(
        continuous_lower_m=lower,
        sampled_upper_m=upper,
        subdivisions_per_knot=divisions,
        primitives=len(geometry.primitives),
        status=(
            "proved_outside"
            if lower > margin + 1e-9
            else "recorded_reference_inside"
            if upper <= margin - 1e-9
            else "inconclusive"
        ),
    )


def stop_knot_times(v, acceleration, reaction, hold_s=None):
    times = np.r_[0.0, reaction, reaction + np.abs(v) / acceleration]
    if hold_s is not None:
        times = np.r_[times, reaction + (np.abs(v) / acceleration).max() + hold_s]
    return np.unique(times)


def stop_path(q, v, acceleration, age_s, period_s):
    if min(age_s, period_s) < 0 or np.any(acceleration <= 0):
        raise ValueError("Invalid stopping contract")
    reaction = age_s + period_s
    duration = np.abs(v) / acceleration
    times = stop_knot_times(v, acceleration, reaction, period_s)
    brake_t = np.maximum(0.0, np.minimum(times[:, None] - reaction, duration))
    pre = np.minimum(times[:, None], reaction)
    p = q + v * pre + v * brake_t - 0.5 * np.sign(v) * acceleration * brake_t**2
    speeds = v - np.sign(v) * acceleration * brake_t
    # Include every acceleration discontinuity so center_curve represents the exact
    # constant-velocity reaction and each independently decelerating joint interval.
    return np.column_stack((p, speeds, np.zeros_like(p), times * 1e9))


def support_point(geom, q, cell, link):
    primitives = [i for i, p in enumerate(geom.primitives) if p["link"] == link]
    ds = geom.solid_distances(np.array(q)[None, :], cell[None, :])[0, 0]
    idx = min(primitives, key=lambda i: ds[i])
    p = geom.primitives[idx]
    pose = geom.fk(np.array(q)[None, :], [link], geom.kin)[0, 0] @ p["origin"]
    local = pose[:3, :3].T @ (cell - pose[:3, 3])
    if p["type"] == "box":
        half = np.asarray(p["geometry"].size) / 2
        xyz = np.clip(local, -half, half)
        if np.all(np.abs(local) <= half):
            axis = np.argmin(half - np.abs(local))
            xyz[axis] = half[axis] * (1 if local[axis] >= 0 else -1)
    elif p["type"] == "cylinder":
        radius = p["geometry"].radius
        h = p["geometry"].length / 2
        rho = np.linalg.norm(local[:2])
        radial = local[:2] / rho if rho else np.array([1.0, 0.0])
        xyz = np.r_[radial * min(radius, rho), np.clip(local[2], -h, h)]
        if rho <= radius and abs(local[2]) <= h:
            if radius - rho < h - abs(local[2]):
                xyz[:2] = radius * radial
            else:
                xyz[2] = h * (1 if local[2] >= 0 else -1)
    else:
        raise ValueError(p["type"])
    world = pose[:3, :3] @ xyz + pose[:3, 3]
    if abs(np.linalg.norm(world - cell) - abs(ds[idx])) > 1e-8:
        raise ValueError("Support point mismatch")
    return dict(
        link=link,
        primitive=p["name"],
        signed_distance_m=float(ds[idx]),
        material_point_in_primitive_m=xyz.tolist(),
        support_world_m=world.tolist(),
        unknown_center_m=cell.tolist(),
    )


def replay_incident(root, calibration, out):
    frozen = json.loads(calibration.read_text())
    case, archive, record, model = resolve(root, TAG)
    if frozen["urdf_sha256"] != sha(model):
        raise ValueError("Mismatched historical geometry")
    d2 = root / STUDY / "612_round4/d2"
    previous = json.loads((d2 / (TAG + "_safety_incident.json")).read_text())
    if sha(archive) != previous["archive_sha256"]:
        raise ValueError("Wrong incident recording")
    body = json.loads((d2 / "repeated_body" / (TAG + "_whole_body.json")).read_text())
    a2 = json.loads((d2 / "a2" / (TAG + ".json")).read_text())
    ledger = d2 / "repeated_body" / (TAG + "_first_free.npz")
    runtime = model.parents[3]
    geom = SignedGeometry(runtime, root)
    robot = RobotGeometry(model)
    joints = robot.joints
    cell = np.array(previous["targeted_center_xyz_m"])
    cid = int(replay.indices(cell[None, :])[0])
    # Zero is a lower bound on every retained, nonnegative original margin.
    # A witness inside this bound also fails max(original, calibrated).
    link = "link4"
    margin = applied_margin(0.0, frozen["links"][link]["tracking_inflation_m"])
    entry = previous["measured_body_analytic"]["first_entry_ros_ns"]
    ex = previous["execution_stamp_ns"]
    audit = previous["audit_stamp_ns"]
    link_index = geom.links.index(link)
    with ZipFile(archive) as z:
        mark = json.loads(z.read("run/goal_stop_status.json"))["benchmark_window"]
        start, end = mark["start_ros_ns"], mark["end_ros_ns"]
        evidence, _, _, source_meta = measured_evidence(
            z, body, a2, ledger, robot, start, end
        )
        expected_snapshot = int(previous["at_original_candidate"]["map_stamp_ns"])
        at = [audit, expected_snapshot, ex, entry]
        known = evidence.unknown(
            np.array(at, dtype=np.int64), np.array([cid], dtype=int)
        )[:, 0]
        if not np.all(known):
            raise ValueError(
                "UNKNOWN at the audited cell was not established by raw evidence"
            )
        signed = trajectories(z, "committed_trajectory")[ex]
        submitted = trajectories(z, "audited_candidate_trajectory")[audit]
        if not np.allclose(signed, submitted, atol=1e-10, rtol=0):
            raise ValueError("Signed and audited paths differ")
        outcome = next(
            (t, d)
            for t, d in messages(z, "verification_outcome")
            if d.get("committed") == "1"
            and d.get("raw_candidate_stamp_ns")
            == str(previous["raw_candidate_stamp_ns"])
            and d.get("audited_trajectory_stamp_ns") == str(audit)
            and d.get("execution_stamp_ns") == str(ex)
        )
        signed_support = [support_point(geom, q, cell, link) for q in signed[:, :7]]
        for s, t in zip(signed_support, signed[:, -1]):
            s["phase_ns"] = int(t)
        witness = next(
            (s for s in signed_support if s["signed_distance_m"] <= margin), None
        )
        nearest = min(signed_support, key=lambda s: s["signed_distance_m"])
        if witness is None or not outcome[0] < entry:
            raise ValueError("No pre-entry veto of a real audited knot")
        params = z.read("logs/low_level_tracker.log").decode(errors="replace")

        def param(key):
            matches = re.findall(
                r"\* /trajectory_execution_manager_node/"
                + re.escape(key)
                + r": ([.0-9eE+-]+)",
                params,
            )
            if len(matches) != 1:
                raise ValueError("No unique deployed parameter: " + key)
            return float(matches[0])

        acceleration = np.array(
            [param("mpc/joint_acceleration_limits/" + j) for j in joints]
        )
        rate = param("execution/rate")
        tracker = sorted(
            {
                int(d["sample_ros_ns"])
                for _, d in messages(z, "tracker_summary")
                if d.get("execution_stamp_ns") == str(ex)
                and d.get("source") == "active_trajectory"
            }
        )
        packets = []
        with open_bag(z.read("run/geometry_observations.bag")) as bag:
            for _, m, receipt in bag.read_messages(topics=[JOINT_TOPIC]):
                ts = m.header.stamp.to_nsec()
                available = max(ts, receipt.to_nsec())
                if available > end:
                    continue
                qi = [m.name.index(j) for j in joints]
                packets.append(
                    (
                        available,
                        ts,
                        np.array([m.position[i] for i in qi]),
                        np.array([m.velocity[i] for i in qi]),
                    )
                )
        packets.sort(key=lambda m: (m[0], m[1]))
        costamps = np.array([m[0] for m in packets])
        candidate = None
        for tick in tracker:
            if tick >= entry:
                break
            i = np.searchsorted(costamps, tick, side="right") - 1
            if i < 0:
                continue
            available, ts, q, v = packets[i]
            age = (tick - ts) * 1e-9
            if age < 0 or age > 0.05:
                continue
            curve = stop_path(q, v, acceleration, age, 1 / rate)
            values = geom.link_distances(curve[:, :7], cell[None, :])[:, 0, link_index]
            if not evidence.unknown(np.array([tick]), np.array([cid]))[0, 0]:
                continue
            if values.min() > margin or values.min() >= values[0] - 1e-8:
                continue
            stop_proof = whole_robot_stop_clearance(geom, curve, cell, 0.0)
            candidate = dict(
                tracker_sample_ns=tick,
                measured_header_ns=ts,
                measured_available_ns=available,
                age_s=age,
                reaction_from_measurement_s=age + 1 / rate,
                decision_to_model_brake_s=1 / rate,
                lead_before_physical_entry_ms=(entry - tick) / 1e6,
                measured_q=q.tolist(),
                measured_dq=v.tolist(),
                start_link4_gap_m=float(values[0]),
                lowest_link4_knot_gap_m=float(values.min()),
                stop_time_after_measurement_s=age
                + 1 / rate
                + float((np.abs(v) / acceleration).max()),
                final_speed_inf_rad_s=float(abs(curve[-1, 7:14]).max()),
                continuous_stop_sweep_to_target_unknown=stop_proof,
                measured_state_stop_with_full_tracking_margin=whole_robot_stop_clearance(
                    geom, curve, cell, margin
                ),
            )
            break
        ids = np.array([i for i, v in enumerate(packets) if start <= v[0] < entry])
        clear = geom.link_distances(
            np.vstack([packets[i][2] for i in ids]), cell[None, :]
        )[:, 0, link_index]
        index = ids[np.argmax(clear)]
        available, ts, q, v = packets[index]
        far = stop_path(q, v, acceleration, (available - ts) * 1e-9, 1 / rate)
        far_proof = whole_robot_stop_clearance(geom, far, cell, margin)
        stop_requests = [
            t
            for t, d in messages(z, "execution_vbc_stop_request")
            if d.get("execution_stamp_ns") == str(ex)
        ]
        tracker_stop = next(
            (
                int(d["sample_ros_ns"])
                for _, d in messages(z, "tracker_summary")
                if d.get("execution_stamp_ns") == str(ex)
                and d.get("execution_state") == "STOPPING"
            ),
            None,
        )
        match = re.search(
            r"\[ERROR\] \[[^,]+, ([\d.]+)\]: \[TrajectoryExecutionManager\] execution VBC stop token="
            + str(ex),
            params,
        )
        actual_callback = int(round(float(match.group(1)) * 1e9)) if match else None
    frames = calibration.parent / "frames"
    if not frames.is_dir():
        raise ValueError(
            "Calibration per-window frames needed for held-out incident check"
        )
    col = list(frozen["windows"][0]["links"]).index(link)
    samples = []
    for r in frozen["windows"]:
        if r["tag"] == TAG:
            continue
        p = frames / (r["tag"] + ".npz")
        if sha(p) != r["frames_sha256"]:
            raise ValueError("Changed calibration cohort evidence")
        with np.load(p) as f:
            samples.append(f["upper"][:, col])
    heldout = float(np.percentile(np.concatenate(samples), 99.9)) + SLOP
    manager_rel = Path(
        "src/egocentric_arm_planner/scripts/c4_4_verified_regime_manager_node.py"
    )
    manifest_path = case / "baseline/versions" / TAG / "runtime_sha256.json"
    if not manifest_path.is_file():
        manifest_path = Path(record["runtime_manifest"])
    manifest = json.loads(manifest_path.read_text())
    producer_sha = manifest["runtime/" + str(manager_rel)]
    deployed = [
        root
        / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
        / manager_rel,
        case / "baseline/fixed/runtime" / manager_rel,
        Path(__file__).resolve().parents[2] / manager_rel,
        root / ".runtime_tmp" / TAG / "baseline/fixed/runtime" / manager_rel,
    ]
    producer = next(
        (p for p in deployed if p.is_file() and sha(p) == producer_sha), None
    )
    if producer is None:
        raise ValueError("Unverified execution stop publisher source")
    logic = producer.read_text()
    if (
        logic.count("execution_vbc_stop_pub.publish") != 1
        or 'unsafe = _as_bool(f.get("has_violation")) is True' not in logic
        or "if self.tracker_active:" not in logic
    ):
        raise ValueError("Unexpected deployed stop semantics")
    if (
        candidate is None
        or candidate["tracker_sample_ns"] >= entry
        or candidate["continuous_stop_sweep_to_target_unknown"]["status"]
        != "proved_outside"
    ):
        raise ValueError(
            "No actual pre-entry sample supports a collision-free modeled stop to this cell"
        )
    if (
        far_proof["status"] != "proved_outside"
        or witness["signed_distance_m"] > heldout
    ):
        raise ValueError(
            "Far negative control or leave-one-incident-out rejection did not reproduce"
        )

    def first_observed(x):
        return None if x == np.iinfo(np.int64).max else int(x)

    result = dict(
        schema="care_tracking_incident_replay_v1",
        tag=TAG,
        archive_sha256=sha(archive),
        urdf_sha256=sha(model),
        calibration_sha256=sha(calibration),
        code_sha256=sha(Path(__file__)),
        raw_evidence=source_meta,
        executed_stamp_ns=ex,
        raw_candidate_stamp_ns=previous["raw_candidate_stamp_ns"],
        audited_candidate_stamp_ns=audit,
        verification_recorder_ns=outcome[0],
        observed_first_measured_entry_ns=entry,
        target_cell_id=cid,
        unknown_center_m=cell.tolist(),
        original_candidate_map_reply=previous["at_original_candidate"],
        original_execution_map_reply=previous[
            "at_first_identifiable_execution_unsafe_bundle"
        ],
        reconstructed_unknown_at_stamps=dict(zip(map(str, at), map(bool, known))),
        first_observed_free_ns=first_observed(evidence.first_free[cid]),
        first_observed_hit_ns=first_observed(evidence.first_hit[cid]),
        initially_known_free=bool(evidence.initial[cid]),
        candidate=dict(
            link_margin_m=margin,
            first_vetoed_knot=witness,
            nearest_knot=nearest,
            old_continuous_gap_m=previous["actual_signed_curve_to_center"],
            would_veto=True,
            signed_time_before_first_entry_ms=(entry - ex) / 1e6,
            decision_receipt_before_entry_ms=(entry - outcome[0]) / 1e6,
            same_candidate_veto_without_incident_in_training=bool(
                witness["signed_distance_m"] <= heldout
            ),
            margin_from_other_63_windows_m=heldout,
        ),
        actual_stop=dict(
            first_request_recorder_ns=min(stop_requests),
            tracker_stop_callback_ros_ns=actual_callback,
            first_tracker_sample_stopping_ns=tracker_stop,
            publisher_sha256=producer_sha,
            rule="matched current signed execution, fresh execution VBC has_violation=true, active tracker; token-only request",
        ),
        brake_counterfactual=candidate,
        check_clear_of_this_target=dict(
            measurement_ns=ts,
            available_ns=available,
            margin_m=margin,
            continuous_sweep_to_target=far_proof,
            triggered=far_proof["status"] != "proved_outside",
        ),
        acceleration_rad_s2=acceleration.tolist(),
        controller_period_s=1 / rate,
        causal_limits="No alternate trajectory was physically executed. Only counterfactual clearance to this source-authenticated UNKNOWN centre is certified on the explicit piecewise brake model. The original candidate never queried this centre; its pre-audit state is reconstructed from the full initial map and time-available genuine source packets.",
    )
    save_json(out, result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "candidate",
                    "brake_counterfactual",
                    "check_clear_of_this_target",
                    "actual_stop",
                )
            },
            indent=2,
        )
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    replay_incident(a.workspace.resolve(), a.calibration.resolve(), a.output.resolve())
