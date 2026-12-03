"""Deterministic physical calibration design for a private Gazebo instance."""

from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from calibrate_tracking_envelope import MODEL, primitive_samples
from compute_fixed_mount_mask import RobotGeometry
from slow_motion_attribution import STUDY

EDGES = np.array([1e-6, 0.01, 0.03, 0.08, 0.18, 0.4, 1.0, 2.0, 4.0, 8.0, 16.0])
KINDS = ("start", "early_stop", "cruise_stop")
PEAKS = np.array([0.05, 0.15, 0.35, 0.75, 2.0])
ACCEL = 0.47  # Leaves a 6% nominal command allowance under the deployed 0.50.
PLATEAU = 0.17  # Includes a real constant-velocity interval before native stop.
FLOOR = 0.005
HISTORY = "612_round4/d0/evidence"


def read(path):
    return json.loads(Path(path).read_text())


def historical_poses(root):
    directory = root / STUDY / HISTORY
    pool = []
    for path in sorted(directory.glob("*.npz")):
        with np.load(path) as f:
            t, q = f["measured_stamps"], f["measured_poses"][1:]
            assert len(t) == len(q)
            for i in np.linspace(0, len(t) - 1, 100, dtype=int):
                pool.append(
                    dict(
                        tag=path.stem,
                        stamp_ns=int(t[i]),
                        q=q[i].tolist(),
                        bag_sha256=str(f["bag_sha256"]),
                        archive_sha256=str(f["archive_sha256"]),
                    )
                )
    if not pool:
        raise ValueError("Historical time-stamped physical poses are required")
    # Select 45 genuinely different measured configurations by farthest-point
    # traversal. The archive/source stamp is retained for every chosen vector.
    q = np.array([p["q"] for p in pool])
    closest = np.full(len(q), np.inf)
    result = []
    i = 0
    for _ in range(45):
        result.append(pool[i])
        closest = np.minimum(closest, np.abs(q - q[i]).max(axis=1))
        i = int(closest.argmax())
        if closest[i] < 0.0005:
            break
    if len(result) < 30:
        raise ValueError("Fewer than 30 distinct historical measured poses")
    return result


def kinematics(geom):
    links = list(set(geom.geometry_by_link) - geom.fixed_links)
    depth = {}
    levers = {}
    for link in links:
        local = max(
            np.linalg.norm(pts, axis=1).max() + err
            for pts, err in map(primitive_samples, geom.geometry_by_link[link])
        )
        node = link
        arm = float(local)
        coefficients = np.zeros(len(geom.joints))
        number = 0
        while node in geom.parents:
            joint = geom.parents[node]
            if joint.type != "fixed":
                if joint.type not in ("revolute", "continuous"):
                    raise ValueError("Unimplemented linear joint")
                coefficients[geom.joints.index(joint.name)] = arm
                number += 1
            if joint.origin and joint.origin.xyz:
                arm += np.linalg.norm(joint.origin.xyz)
            node = joint.parent
        levers[link] = coefficients.tolist()
        depth[link] = number
    links.sort(key=lambda link: (depth[link], link))
    return links, levers


def joint_limits(geom):
    return np.array(
        [
            [j.limit.lower, j.limit.upper]
            for n in geom.joints
            for j in geom.parents.values()
            if j.name == n
        ]
    )


def design(root, worktree, out, per_kind=200, seed=6170029, cohort="main"):
    geom = RobotGeometry(worktree / MODEL)
    links, levers = kinematics(geom)
    poses = historical_poses(root)
    lim = joint_limits(geom)
    rng = np.random.default_rng(seed)
    if per_kind % 5:
        raise ValueError("Exposure counts must balance the five requested joint speeds")
    rows = []
    for k, kind in enumerate(KINDS):
        for i in range(per_kind):
            tier = i % 5
            pose_id = (i * 7 + k * 11) % len(poses)
            q = np.array(poses[pose_id]["q"])
            # Concentrate the peak on different physical axes while sampling
            # full multi-joint sign combinations and both rotation directions.
            candidates = rng.normal(size=(28, len(q)))
            candidates /= np.abs(candidates).max(axis=1)[:, None]
            clearance = np.where(
                candidates > 0, lim[:, 1] - 0.10 - q, q - (lim[:, 0] + 0.10)
            )
            line = np.min(clearance / np.maximum(np.abs(candidates), 1e-15), axis=1)
            # Full, motion-valid reference includes its own terminal brake.
            # We also leave the end reserve for feedback and a delayed stop.
            possible = 0.5 * ACCEL * (-PLATEAU + np.sqrt(PLATEAU**2 + 4 * line / ACCEL))
            ok = np.flatnonzero(possible >= PEAKS[tier])
            j = int(rng.choice(ok)) if len(ok) else int(possible.argmax())
            peak = min(PEAKS[tier], float(possible[j]) * 0.96)
            direction = candidates[j]
            if peak <= 0:
                raise RuntimeError("Unavailable collision-free joint excursion")
            early = (
                float(rng.uniform(0, 0.27)) if i % 11 else float(rng.uniform(0, 0.013))
            )
            rows.append(
                dict(
                    index=len(rows),
                    kind=kind,
                    pose=pose_id,
                    requested_tier=tier,
                    requested_peak_rad_s=float(PEAKS[tier]),
                    peak_rad_s=float(peak),
                    direction=direction.tolist(),
                    q_initial=q.tolist(),
                    acceleration=ACCEL,
                    plateau_s=PLATEAU,
                    planned_trigger_phase_s=early
                    if kind == "early_stop"
                    else float(peak / ACCEL + 0.105),
                    feasible_direction_limit_rad_s=float(possible[j]),
                    adjusted_to_physical_range=bool(peak + 1e-7 < PEAKS[tier]),
                )
            )
    # Fixed before collecting any physical trace. Balanced exact 70/30 within
    # each experiment class and requested target-speed stratum.
    by_group = defaultdict(list)
    for row in rows:
        by_group[(row["kind"], row["requested_tier"])].append(row)
    for group in by_group.values():
        order = rng.permutation(len(group))
        for rank, i in enumerate(order):
            group[i]["split"] = (
                "external"
                if cohort != "main"
                else "train"
                if rank < round(0.70 * len(group))
                else "validation"
            )
    rng.shuffle(rows)
    result = dict(
        schema="care_brake_start_design_v1",
        cohort=cohort,
        seed=seed,
        control_acceleration_limit_rad_s2=0.5,
        global_target_velocity_limit_rad_s=2.0,
        longest_single_joint_range_rad=float((lim[:, 1] - lim[:, 0]).max()),
        ideal_range_for_2rad_s_full_rest_to_rest_rad=8.0,
        speed_upper_mps=EDGES.tolist(),
        joints=geom.joints,
        links=links,
        lever_m=levers,
        urdf_sha256=geom.sha,
        initial_pose_archive=HISTORY,
        poses=poses,
        rows=rows,
    )
    return result


def profile(row, q):
    v = np.array(row["direction"]) * row["peak_rad_s"]
    ramp = row["peak_rad_s"] / row["acceleration"]
    plateau = row["plateau_s"]
    points = [
        (0.0, q, np.zeros_like(v)),
        (ramp, q + 0.5 * ramp * v, v),
        (ramp + plateau, q + (0.5 * ramp + plateau) * v, v),
        (2 * ramp + plateau, q + (ramp + plateau) * v, np.zeros_like(v)),
    ]
    if 'initial_hold_s' in row:
        import os
        if os.environ.get('CARE_CALIBRATION_SOURCE_ADVERSARY')!='true':
            raise ValueError('Source-age adversary defaults off')
        hold=float(row['initial_hold_s'])
        if not 0<hold<=.2:raise ValueError('Invalid source-age setup hold')
        return [(0.,q,np.zeros_like(v))]+[(t+hold,p,u) for t,p,u in points]
    return points


def pose_floor(geometry, row):
    q = np.asarray(row["q_initial"])
    end = profile(row, q)[-1][1]
    t = np.linspace(0.0, 1.0, max(5, 1 + int(np.ceil(np.abs(end - q).max() / 0.06))))
    links, _ = kinematics(geometry)
    trans = geometry.poses(links, q + (end - q) * t[:, None])
    bottom = {}
    for link in links:
        bottom[link] = min(
            float(np.min(pts @ trans[link][:, 2, :3].T + trans[link][:, 2, 3])) - sag
            for pts, sag in map(primitive_samples, geometry.geometry_by_link[link])
        )
    return min(bottom.values())


def screen_design(d, geom):
    """Skip impossible ground intersections before Gazebo; reselect feasible signs."""
    rng = np.random.default_rng(d["seed"] + 81)
    lim = joint_limits(geom)
    for row in d["rows"]:
        for attempt in range(80):
            if pose_floor(geom, row) > 0.004:
                row["ground_direction_attempts"] = attempt + 1
                break
            q = np.array(row["q_initial"])
            v = rng.normal(size=7)
            v /= abs(v).max()
            dist = np.where(
                v > 0, lim[:, 1] - 0.10 - q, q - (lim[:, 0] + 0.10)
            ) / np.maximum(abs(v), 1e-15)
            cap = (
                0.5 * ACCEL * (-PLATEAU + np.sqrt(PLATEAU**2 + 4 * dist.min() / ACCEL))
            )
            row.update(
                direction=v.tolist(),
                peak_rad_s=float(min(row["requested_peak_rad_s"], cap * 0.96)),
                feasible_direction_limit_rad_s=float(cap),
            )
            row["adjusted_to_physical_range"] = (
                row["peak_rad_s"] + 1e-7 < row["requested_peak_rad_s"]
            )
            if row["kind"] != "early_stop":
                row["planned_trigger_phase_s"] = row["peak_rad_s"] / ACCEL + 0.105
        else:
            raise ValueError("Could not select a feasible historical direction")
