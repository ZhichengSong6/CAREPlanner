"""Follow measured physical joint states from a signed F-stage stop to its own settled receipt."""

import argparse
import os
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
from audit_mount_envelope import open_bag
from calibrate_tracking_envelope import MODEL
from compute_fixed_mount_mask import RobotGeometry
from f2_speed_calibration import group_speed
from observation_gain import STUDY, read, sha, write
from signed_path_clearance import SignedGeometry
from slow_motion_attribution import messages, write_csv


def owner_interval(decision, settled, next_receive, end):
    finish = min(s for s in (settled, next_receive, end) if s is not None)
    return (
        finish,
        "replaced"
        if finish == next_receive
        else "settled"
        if finish == settled
        else "right_censored",
    )


def measured_stop_verdict(projected, outcomes):
    """A measured tube entry under the same braking owner contradicts a projected false stop."""
    from score_tracking_stops import s4_decision

    if len(outcomes) != projected["total_logged_stops"]:
        raise ValueError(
            "Measured braking decisions do not cover the signed stop population"
        )
    matched = []
    corrected = []
    for sample in outcomes:
        outcome = dict(sample["native"])
        if sample["measured_unknown_certain_inside"]:
            outcome.update(
                spatial_status="within", lower_extra_m=0.0, upper_extra_m=0.0
            )
            matched.append(sample["owner"])
        elif (
            sample["actual_samples"] == 0 or sample["measured_unknown_possibly_inside"]
        ) and outcome["spatial_status"] == "far":
            outcome.update(spatial_status="unresolved", lower_extra_m=None)
        corrected.append(outcome)
    result = s4_decision(corrected, projected["owner_receipts_complete"])
    # At the nominal floor a measured crossing cannot be a possible false alert.
    result["sensitivity_extra_clearance_mm"]["0"] = dict(
        confirmed=result["confirmed_far"], possible=result["possibly_far"]
    )
    result["measured_entry_owners"] = matched
    result["method"] = (
        "Ideal stopping projection, corrected by confirmed or ambiguous physical UNKNOWN entries while the same braking owner remains active. Reports measured samples; no intersample physical trajectory is implied."
    )
    return result


def audit(root, phase, tag):
    d = root / STUDY / "612_round6"
    stage = d / phase
    record = read(stage / "online_windows" / (tag + ".json"))
    scores = read(stage / "window_scores" / (tag + ".json"))
    original = read(stage / "window_inputs" / tag / "baseline/runs" / (tag + ".json"))[
        "result"
    ]["benchmark_window"]
    f2 = read(d / "f2/new_windows" / (tag + ".json"))
    frames = d / "f2/new_windows/clearance_frames" / (tag + ".npz")
    if sha(frames.read_bytes()) != f2["clearance_frames_sha256"] or any(
        record[k] != f2[k]
        for k in ("tag", "archive_sha256", "bag_sha256", "urdf_sha256")
    ):
        raise ValueError("Different signed stop and measured-body evidence")
    runtime = stage / "window_inputs" / tag / "baseline/fixed/runtime"
    sys.path.insert(
        0,
        str(
            root
            / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime/src/egocentric_arm_planner/scripts"
        ),
    )
    robot = RobotGeometry(runtime / MODEL)
    signed = SignedGeometry(runtime, root)
    cal = read(root / STUDY / "612_round5/e1/tracking_envelope.json")
    speed = read(d / "f2/tracking_speed_envelope.json")
    if record["speed_artifact_sha256"] != sha(
        (d / "f2/tracking_speed_envelope.json").read_bytes()
    ):
        raise ValueError("Wrong deployed speed-band file")
    traj = {x["exec_ns"]: x for x in scores["timeline"]["trajectories"]}
    with ZipFile(next(runtime.glob("*RESULT*.zip"))) as z:
        tracker = [v for _, v in messages(z, "tracker_summary")]
        payload = z.read("run/geometry_observations.bag")
    if sha(payload) != f2["bag_sha256"]:
        raise ValueError("Different original physical source")
    with np.load(frames) as stored:
        t = stored["t_ns"]
        lo = stored["deployed_possible"]
        hi = stored["deployed_definite"]
        ee = stored["measured_ee_mps"]
    outcomes = []
    for s in record["stops"]:
        stamp = s["execution_stamp_ns"]
        decision = s["replayed_decision_ns"]
        settled = min(
            (
                int(x["sample_ros_ns"])
                for x in tracker
                if x["execution_state"] == "STOPPED_HOLD"
                and int(x["execution_stamp_ns"]) == stamp
                and int(x["sample_ros_ns"]) >= decision
            ),
            default=None,
        )
        succ = traj.get(stamp, {}).get("next_tracker_accept_ros_s")
        end, why = owner_interval(
            decision,
            settled,
            round(succ * 1e9) if succ is not None else None,
            original["end_ros_ns"],
        )
        keep = (t >= decision) & ((t < end) if why == "replaced" else (t <= end))
        times = t[keep]
        outcomes.append(
            dict(
                owner=stamp,
                decision_ns=decision,
                end_ns=end,
                end_reason=why,
                reason=s["reason"],
                native=s,
                measured_times_ns=times.tolist(),
                end_effector_speed_mps=ee[keep].tolist(),
                maximum_measured_gap_ms=float(np.diff(times).max() / 1e6)
                if len(times) > 1
                else None,
                actual_samples=len(times),
                measured_full_body_to_UNKNOWN_minus_deployed_margin_interval_m=[
                    float(lo[keep].min()),
                    float(hi[keep].min()),
                ]
                if len(times)
                else None,
                measured_unknown_certain_inside=int(np.sum(hi[keep] <= 1e-9)),
                measured_unknown_possibly_inside=int(np.sum(lo[keep] <= 1e-9)),
            )
        )
    requested = {st for v in outcomes for st in v["measured_times_ns"]}
    physical = {}
    with open_bag(payload) as bag:
        for _, m, _ in bag.read_messages(topics=["/care_arm/joint_states"]):
            stamp = m.header.stamp.to_nsec()
            if stamp in requested:
                order = [m.name.index(j) for j in robot.joints]
                physical[stamp] = (
                    np.array(m.position)[order],
                    np.array(m.velocity)[order],
                )
    if not requested.issubset(physical):
        raise ValueError("Missing independent physical state inside braking interval")
    for e in outcomes:
        native = e["native"]
        keep = e["measured_times_ns"]
        if keep:
            q = np.array([physical[s][0] for s in keep])
            v = np.array([physical[s][1] for s in keep])
            e["joint_speed_max_rad_s"] = float(abs(v).max())
            e["physical_q_rad"] = q.tolist()
            e["physical_dq_rad_s"] = v.tolist()
            if "center_m" in native:
                link = native["link"]
                cols = [i for i, k in enumerate(signed.primitives) if k["link"] == link]
                ds = signed.solid_distances(q, np.array(native["center_m"])[None])[
                    :, 0, cols
                ].min(axis=1)
                bins = group_speed(np.array(e["end_effector_speed_mps"]))
                m = np.array(speed["links"][link]["margin_m"])[bins]
                if native["reason"] == "occupied":
                    m = np.maximum(m, cal["links"][link]["tracking_inflation_m"])
                best = int(np.argmin(ds - m))
                e["cited_target_actual"] = dict(
                    link=link,
                    center_m=native["center_m"],
                    minimum_signed_sdf_m=float(ds.min()),
                    minimum_clearance_minus_applied_m=float((ds - m)[best]),
                    worst_pose_stamp_ns=keep[best],
                    applied_margin_m=float(m[best]),
                    first_sdf_m=float(ds[0]),
                    last_sdf_m=float(ds[-1]),
                    speed_bins=bins.tolist(),
                )
    out = d / "f3/physical_sweeps"
    projected = record.get("S4_ideal_projection", record["S4"])
    write(
        out / (tag + ".json"),
        dict(
            tag=tag,
            phase=phase,
            window_ros_ns=[original["start_ros_ns"], original["end_ros_ns"]],
            S4_ideal_projection=projected,
            S4=measured_stop_verdict(projected, outcomes),
            source="Whole moving body to native-knowledge UNKNOWN at actual physics timestamps, with the unique per-frame deployed speed band. Original native trigger position is evaluated separately at every measured pose. Inter-frame positions are not reconstructed from desired commands.",
            bag_sha256=f2["bag_sha256"],
            clearance_frames_sha256=f2["clearance_frames_sha256"],
            braking_response_sha256=record.get("braking_response_sha256"),
            stops=outcomes,
            out_of_window=record["out_of_window_monitor_events"],
        ),
    )
    flat = []
    counts = []
    for p in sorted(out.glob("c616*.json")):
        req = read(p)
        counts.append(
            dict(
                tag=req["tag"],
                phase=req["phase"],
                inside=len(req["stops"]),
                outside=len(req["out_of_window"]),
                inside_map_stale=sum(s["reason"] == "map_stale" for s in req["stops"]),
                outside_map_stale=sum(
                    s["reason"] == "map_stale" for s in req["out_of_window"]
                ),
                inside_geometry=sum(
                    s["reason"] in ("unknown", "occupied") for s in req["stops"]
                ),
                stop_spatial_status_resolved=sum(
                    s["native"]["spatial_status"] in ("far", "within")
                    for s in req["stops"]
                ),
                S4_decided=req["S4"]["status"] != "unresolved",
                S4=req["S4"]["status"],
                S4_mistaken_lower=req["S4"]["confirmed_far"],
                S4_mistaken_upper=req["S4"]["possibly_far"],
                S4_ideal_lower=req.get("S4_ideal_projection", req["S4"])[
                    "confirmed_far"
                ],
                S4_ideal_upper=req.get("S4_ideal_projection", req["S4"])[
                    "possibly_far"
                ],
                S4_measured_entry_owners=req["S4"].get("measured_entry_owners"),
            )
        )
        for event in req["stops"]:
            x = event["native"]
            flat.append(
                dict(
                    phase=req["phase"],
                    tag=req["tag"],
                    inside=True,
                    owner=event["owner"],
                    decision_ros_ns=event["decision_ns"],
                    reason=event["reason"],
                    projected_status=x["spatial_status"],
                    projected_lower_margin_m=x.get("lower_extra_m"),
                    projected_upper_margin_m=x.get("upper_extra_m"),
                    physical_samples=event["actual_samples"],
                    physical_min_unknown_margin_m=event[
                        "measured_full_body_to_UNKNOWN_minus_deployed_margin_interval_m"
                    ],
                    measured_cited_target_margin_m=event.get(
                        "cited_target_actual", {}
                    ).get("minimum_clearance_minus_applied_m"),
                    end=event["end_reason"],
                )
            )
        for e in req["out_of_window"]:
            flat.append(
                dict(
                    phase=req["phase"],
                    tag=req["tag"],
                    inside=False,
                    owner=e["execution_stamp_ns"],
                    decision_ros_ns=e.get("decision_ros_ns", e["stamp_ns"]),
                    reason=e["reason"],
                    projected_status="outside_armed_window",
                )
            )
    write_csv(out / "all_stop_decisions.csv", flat)
    write_csv(out / "counts_by_window.csv", counts)
    return outcomes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--stage", choices=("f2", "f3"), required=True)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    if os.environ.get("CARE_STOP_CAUSE_AUDIT") != "true":
        p.error("Set CARE_STOP_CAUSE_AUDIT=true for offline scoring")
    for tag in a.tags:
        result = audit(a.workspace.resolve(), a.stage, tag)
        print(
            tag,
            [
                (
                    e["reason"],
                    e["actual_samples"],
                    e.get("cited_target_actual", {}).get("minimum_signed_sdf_m"),
                    e["measured_full_body_to_UNKNOWN_minus_deployed_margin_interval_m"],
                )
                for e in result
            ],
            flush=True,
        )
