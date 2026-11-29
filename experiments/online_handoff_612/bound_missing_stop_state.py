"""Test whether adjacent physics states and velocity limits identify two historical S4 stops."""

import argparse
import os
from pathlib import Path
import re
import sys
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np
from attribute_stop_causes_f3 import measured_clearance, physical_stream
from calibrate_tracking_envelope import MODEL
from compute_fixed_mount_mask import RobotGeometry
from observation_gain import STUDY, read, sha, write
from replay_tracking_envelope_incident import stop_path
from score_tracking_stops import (
    known_bounds,
    native_knowledge,
    possible_inputs,
    stop_bounds,
)
from signed_path_clearance import SignedGeometry

DECISIONS = {"c615e1rclutter1": 53767000000, "c615e1rempty1": 39507000000}


def bridge_speed_bounds(q0, v0, q1, v1, h):
    """Magnitude upper bound on each joint's speed for the whole cubic through both q,dq."""
    middle = 3 * (q1 - q0) / h - v0 - v1
    return np.maximum.reduce((abs(v0), abs(middle), abs(v1)))


def assess(root, out, tag):
    historic = root / STUDY / "612_round5/e1r"
    case = historic / "window_inputs" / tag
    retained = case / "baseline/fixed/runtime"
    runtime = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
    sys.path.insert(0, str(runtime / "src/egocentric_arm_planner/scripts"))
    model = RobotGeometry(retained / MODEL)
    signed = SignedGeometry(retained, root)
    fixed = read(root / STUDY / "612_round5/e1/tracking_envelope.json")
    margins = {k: v["tracking_inflation_m"] for k, v in fixed["links"].items()}
    t = DECISIONS[tag]
    archives = read(out / "windows" / (tag + ".json"))
    e = next(x for x in archives["stops"] if x["decision_ros_ns"] == t)
    c0 = read(historic / "c0" / (tag + ".json"))
    bagfile = next(retained.glob("*RESULT*.zip"))
    if sha(bagfile.read_bytes()) != c0["archive_sha256"]:
        raise ValueError("Physical recording identity changed")
    original = read(case / "baseline/runs" / (tag + ".json"))["result"][
        "benchmark_window"
    ]
    with ZipFile(bagfile) as z:
        q_all, _, topics = physical_stream(z, model.joints, {t})
        prior, first, hit, complete = possible_inputs(z, historic, tag)
        known, through, occupied, _ = native_knowledge(
            case, prior, c0["unknown_distance"]["source"]["initial_snapshot_ros_ns"]
        )
        knowledge = (prior, known, through, occupied, first, hit, complete)
        log = z.read("logs/low_level_tracker.log").decode(errors="replace")

    def param(name):
        vals = re.findall(
            r"\* /trajectory_execution_manager_node/"
            + re.escape(name)
            + r": ([\d.eE+-]+)",
            log,
        )
        if len(vals) != 1:
            raise ValueError("Missing unique operational tracker parameter " + name)
        return float(vals[0])

    ceiling = np.array([param("mpc/joint_velocity_limits/" + j) for j in model.joints])
    braking = np.array(
        [param("mpc/joint_acceleration_limits/" + j) for j in model.joints]
    )
    tick = 1 / param("execution/rate")
    stamps = np.array(sorted(q_all), np.int64)
    stamps = stamps[
        (stamps >= original["start_ros_ns"]) & (stamps <= original["end_ros_ns"])
    ]
    v = np.array([q_all[int(x)][1] for x in stamps])
    dt = np.diff(stamps) * 1e-9
    adj = np.isclose(dt, 0.01, rtol=0.0, atol=1e-9)
    seen_accel = abs(np.diff(v, axis=0) / dt[:, None])
    k = int(np.searchsorted(stamps, t))
    if not (0 < k < len(stamps) and stamps[k - 1] < t < stamps[k]):
        raise ValueError("No two-sided independent source gap")
    a, b = map(int, stamps[k - 1 : k + 1])
    qa, va = q_all[a]
    qb, vb = q_all[b]
    t1, t2 = (t - a) * 1e-9, (b - t) * 1e-9
    # Fixed intermediary position; high speeds are hypothetical. At no point are these used as physical truth.
    qt = qa + (qb - qa) * t1 / (t1 + t2)
    pattern = []
    for speed in (0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.70):
        for j in range(7):
            for sign in (-1, 1):
                vv = np.zeros(7)
                vv[j] = sign * speed
                upper = np.maximum(
                    bridge_speed_bounds(qa, va, qt, vv, t1),
                    bridge_speed_bounds(qt, vv, qb, vb, t2),
                )
                if np.any(upper > ceiling):
                    continue
                curve = stop_path(qt, vv, braking, 0.0, tick)
                pattern.append((speed, j, sign, vv, upper, curve))
    endpoints = np.array([x[-1][-1, :7] for x in pattern])
    scores = measured_clearance(
        model, [t] * len(endpoints), endpoints, knowledge, margins
    )
    reached = next(
        ((rec, s) for rec, s in zip(pattern, scores) if s["status"] == "within"), None
    )
    witness = None
    _, _, sure, maybe = known_bounds(t, *knowledge)
    if reached:
        rec, score = reached
        witness = dict(
            speed_rad_s=rec[0],
            joint=model.joints[rec[1]],
            sign=rec[2],
            joint_speed_at_gap=rec[3].tolist(),
            bridge_speed_upper_rad_s=rec[4].tolist(),
            stop_duration_s=(rec[5][-2, -1] * 1e-9),
            signed_stop=stop_bounds(model, signed, rec[5], sure, maybe, margins),
            definite_cell_at_terminal=score["definite_witness"],
            status_at_terminal=score["status"],
        )
    quiet_v = (qb - qa) / (t1 + t2)
    quiet = stop_bounds(
        model, signed, stop_path(qt, quiet_v, braking, 0.0, tick), sure, maybe, margins
    )
    deployed_arm = runtime / "src/arm_description/urdf/Arm.urdf"
    limits = {
        j.attrib["name"]: float(j.find("limit").attrib["velocity"])
        for j in ET.parse(str(deployed_arm)).getroot().findall("joint")
        if j.find("limit") is not None
    }
    # C++ displacementBounds sums lever[j]*angularRange[j]; use the closest time boundary.
    movement = abs(signed.lever) @ (ceiling * min(t1, t2))
    cfg = read(historic / "online_windows" / (tag + ".json"))
    result = dict(
        tag=tag,
        event_owner=e["execution_stamp_ns"],
        decision_ns=t,
        physical_neighbor_stamps_ns=[a, b],
        times_to_decision_ms=[1000 * t1, 1000 * t2],
        observed_q_at_gap=False,
        hypothetical_q_at_gap_rad=qt.tolist(),
        source_pose_q=[qa.tolist(), qb.tolist()],
        source_pose_v=[va.tolist(), vb.tolist()],
        oldest_controller_source_ns=e["native_measured_header"],
        native_stale_age_s=e["native_measured_age_s"],
        eligible_sensor_topics=topics,
        urdf_velocity_limits_rad_s={j: limits[j] for j in model.joints},
        command_limits_rad_s=ceiling.tolist(),
        command_braking_accel_rad_s2=braking.tolist(),
        physical_joint_accel_via_adjacent_10ms=dict(
            full_window_frame_pairs=int(adj.sum()),
            pairs_sample_mean_accel_exceeds_controller_limit=int(
                (adj & (seen_accel > braking + 1e-4).any(axis=1)).sum()
            ),
            maximum_rad_s2=float(seen_accel[adj].max()),
            maximum_within_100ms_rad_s2=float(
                seen_accel[adj & (abs(stamps[1:] - t) <= 100_000_000)].max()
            ),
        ),
        displacement_under_hypothetical_command_speed_cap_by_link_m={
            ln: float(
                max(
                    movement[i]
                    for i, p in enumerate(signed.primitives)
                    if p["link"] == ln
                )
            )
            for ln in margins
        },
        compatible_quiet_velocity_rad_s=quiet_v.tolist(),
        compatible_quiet_stop_sweep=quiet,
        compatible_other_kinematic_branch=witness,
        preserved_window_S4={
            key: cfg["S4"][key] for key in ("status", "confirmed_far", "possibly_far")
        },
        actual_post_stop_sampled_lower_m=e["actual_measured_sweep"]["lower_extra_m"],
        actual_post_stop_samples=e["actual_pose_count"],
        conclusion="The archived constraints on measured q,dq and the velocity command ceiling alone permit both clearance outcomes under smooth interpolation. The alternative branch is a kinematic counterexample to inference from those specified bounds, not a replay of ODE; the simulator joint dynamics and unsampled impulses were not archived at the decision tick.",
        verified_software={
            "gazebo_ros_control": "2.9.3",
            "gazebo": "11.15.1",
            "ODE": "0.16",
            "motor_command_source": "https://github.com/ros-simulation/gazebo_ros_pkgs/blob/2.9.3/gazebo_ros_control/src/default_robot_hw_sim.cpp#L332-L340",
            "force_cap_source": "https://github.com/ros-simulation/gazebo_ros_pkgs/blob/2.9.3/gazebo_ros_control/src/default_robot_hw_sim.cpp#L219-L226",
            "ode_parameter_source": "https://github.com/gazebosim/gazebo-classic/blob/gazebo11_11.15.1/gazebo/physics/ode/ODEJoint.cc#L413-L422",
        },
        sources={
            str(p.relative_to(root)): sha(p.read_bytes())
            for p in [
                bagfile,
                deployed_arm,
                runtime / "src/arm_description/config/controllers.yaml",
                runtime / "src/arm_description/launch/gazebo_maixsense_world.launch",
            ]
        },
    )
    write(out / "missing_state_bounds" / (tag + ".json"), result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    a = p.parse_args()
    if os.environ.get("CARE_STOP_CAUSE_AUDIT") != "true":
        p.error("Set CARE_STOP_CAUSE_AUDIT=true for offline scoring")
    root = a.workspace.resolve()
    for tag in DECISIONS:
        result = assess(root, root / STUDY / "612_round6/f3", tag)
        print(
            tag,
            result["preserved_window_S4"],
            result["compatible_other_kinematic_branch"],
            flush=True,
        )
