"""Bound permissible goal clearance from an occupied centre to the exact finite wrist cylinder."""

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from calibrate_tracking_envelope import save_json
from compute_fixed_mount_mask import distance, radius
from h4_scene import Scene, replay
from oracle_exploration import STUDY


def terminal_upper(offset, nominal_material, translation, angle):
    """Maximum point-to-sphere-centre distance over independent translation and SO(3) balls."""
    rho = np.linalg.norm(offset, axis=-1)
    lever = np.linalg.norm(nominal_material)
    cosine = (offset @ nominal_material) / np.maximum(lever * rho, 1.0e-100)
    spread = np.minimum(np.pi, np.arccos(np.clip(cosine, -1.0, 1.0)) + angle)
    return translation + np.sqrt(
        np.maximum(0.0, rho * rho + lever * lever - 2 * rho * lever * np.cos(spread))
    )


def cylinder_upper(scene, cell, solid, rotation_lever, desired):
    """Cover all last-joint angles and all directions of a cell in the allowed EE frame."""
    robot = scene.optics.robot
    angle = scene.goal["task_orientation_tolerance_rad"]
    translation = scene.goal["task_position_tolerance_m"]
    offset = (replay.COORDS[cell] - scene.goal["goal_xyz"]) @ Rotation.from_quat(
        scene.goal["goal_quat_xyzw"]
    ).as_matrix()
    rho = np.linalg.norm(offset)
    axis = offset / rho
    side = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    # Each cell excursion in translation is bounded by translation (1-Lipschitz SDF).
    # In the nominal EE frame, an orientation ball rotates a point into this entire
    # spherical cap. Every joint-limited FK reaching the goal is covered.
    lo = np.array([[0.0, -np.pi, scene.cert.lower[-1]]])
    hi = np.array([[angle, np.pi, scene.cert.upper[-1]]])
    upper_certified = -np.inf
    nominal_max = -np.inf
    boxes = 0
    levels = []
    while len(lo):
        if boxes > 3000000:
            raise RuntimeError("motor bound not established in search budget")
        centre = (lo + hi) * 0.5
        half = (hi - lo) * 0.5
        theta, azimuth, joint = centre.T
        p = rho * (
            np.cos(theta[:, None]) * axis
            + np.sin(theta[:, None])
            * (np.cos(azimuth[:, None]) * side + np.sin(azimuth[:, None]) * other)
        )
        values, order = np.unique(joint, return_inverse=True)
        qs = np.zeros((len(values), 7))
        qs[:, -1] = values
        body = robot.poses(["EE_link", "wrist_link2"], qs)
        frames = (
            np.linalg.inv(body["EE_link"]) @ body["wrist_link2"] @ solid["origin"]
        )[order]
        local = np.einsum("ni,nij->nj", p - frames[:, :3, 3], frames[:, :3, :3])
        sdf = distance(solid, local)
        nominal_max = max(nominal_max, float(sdf.max()))
        uncertainty = half * np.column_stack(
            (
                np.full(len(lo), rho),
                rho * np.sin(hi[:, 0]),
                np.full(len(lo), rotation_lever),
            )
        )
        upper = sdf + translation + uncertainty.sum(1) + 1e-10
        boxes += len(lo)
        resolved = upper < desired
        if resolved.any():
            upper_certified = max(upper_certified, float(upper[resolved].max()))
        levels.append([len(lo), int(resolved.sum())])
        if resolved.all():
            break
        if np.any((~resolved) & (half.max(axis=1) < 1.0e-8)):
            raise ValueError(
                "Cell and tolerance do not support the proposed global upper bound"
            )
        choose = np.argmax(uncertainty[~resolved], axis=1)
        lo, hi, centre = lo[~resolved], hi[~resolved], centre[~resolved]
        i = np.arange(len(lo))
        right = lo.copy()
        left = hi.copy()
        right[i, choose] = left[i, choose] = centre[i, choose]
        lo = np.vstack((lo, right))
        hi = np.vstack((left, hi))
    return dict(
        certified_upper_m=upper_certified,
        original_endpoint_translation_m=translation,
        maximum_untranslated_sdf_evaluated_m=nominal_max,
        required_comparison_m=desired,
        boxes_evaluated=boxes,
        coverage_by_subdivision=levels,
        q7_lower_rad=float(scene.cert.lower[-1]),
        q7_upper_rad=float(scene.cert.upper[-1]),
        rotation_motion_lever_m=rotation_lever,
        roundoff_allowance_m=1e-10,
        proof="Cylinder signed distance is 1-Lipschitz. Translation contributes at most the original tolerance. The spherical-cap polar/azimuth rectangle contributes rho*(half_theta + sin(theta_max)*half_phi); the last joint contributes its half-width times the largest material lever about its axis.",
    )


def run(root):
    s = Scene(root, "height_clutter")
    robot = s.optics.robot
    keys = ["EE_link", "wrist_link2", "wrist_link3"]
    f = robot.poses(keys, np.zeros(7))
    parent_joint = np.linalg.inv(f["wrist_link2"][0]) @ f["wrist_link3"][0]
    axis = parent_joint[:3, :3] @ robot.parents["wrist_link3"].axis
    axis /= np.linalg.norm(axis)
    solid = next(
        p
        for p in robot.geometry_by_link["wrist_link2"]
        if p["name"] == "wrist_link2_motor"
    )
    motor = solid["origin"]
    centre = motor[:3, 3]
    on_axis = parent_joint[:3, 3] + axis * np.dot(axis, centre - parent_joint[:3, 3])
    rr = -float(distance(solid, (on_axis - centre) @ motor[:3, :3]))
    if rr <= 0:
        raise ValueError("The joint-axis point is outside the motor")
    base = f["wrist_link2"][0] @ np.r_[on_axis, 1.0]
    local = (np.linalg.inv(f["EE_link"][0]) @ base)[:3]
    # Check the rigid set identity even when the last joint and all upstream angles change.
    q = np.random.default_rng(620021).uniform(s.cert.lower, s.cert.upper, (512, 7))
    frames = robot.poses(keys, q)
    relative = (
        np.linalg.inv(frames["EE_link"]) @ frames["wrist_link2"] @ np.r_[on_axis, 1.0]
    )
    if np.max(abs(relative[:, :3] - local)) > 1.0e-10:
        raise ValueError("Wrist sphere is not invariant")
    goal = np.asarray(s.goal["goal_xyz"])
    nominal = Rotation.from_quat(s.goal["goal_quat_xyzw"]).apply(local)
    root_store = root / STUDY / "612_round10/j3"
    cap_report = None
    for code in ("B1", "B2", "B3"):
        d = root_store / "height_clutter" / code
        with np.load(d / "map.npz") as f:
            state, start = f["state"], f["q_start"]
        occ = np.flatnonzero(state == 2)
        offset = replay.COORDS[occ] - goal
        upper = (
            terminal_upper(
                offset,
                nominal,
                s.goal["task_position_tolerance_m"],
                s.goal["task_orientation_tolerance_rad"],
            )
            - rr
        )
        bound = float(upper.min())
        cell = int(occ[np.argmin(upper)])
        xyz = replay.COORDS[cell]
        weakest = np.inf
        tf = robot.poses(["wrist_link1", "wrist_link2", "wrist_link3"], start)
        for link, poses in tf.items():
            for p in robot.geometry_by_link[link]:
                trans = poses[0] @ p["origin"]
                weakest = min(
                    weakest, distance(p, (xyz - trans[:3, 3]) @ trans[:3, :3])
                )
        veto = 0.5 * np.sqrt(3) * replay.RES + 0.020
        decrement = 1.0e-5
        steps = max(
            0, math.ceil((min(float(weakest), veto) - bound) / decrement - 1e-9)
        )
        if cap_report is None:
            cap_report = (
                cell,
                cylinder_upper(
                    s,
                    cell,
                    solid,
                    np.linalg.norm(on_axis - centre) + radius(solid),
                    0.0432,
                ),
            )
        if cap_report[0] != cell:
            raise ValueError("Use separate cell bounds on different maps")
        cap_result = cap_report[1]
        save_json(
            d / "motor_axis_witness.json",
            dict(
                solid=solid["name"],
                joint_axis_in_parent=axis.tolist(),
                sphere_in_parent_m=on_axis.tolist(),
                sphere_in_EE_m=local.tolist(),
                sphere_radius_m=rr,
                clearance_upper_over_goal_tolerance_m=bound,
                cell=cell,
                centre=xyz.tolist(),
                initial_wrist_distance_m=float(weakest),
                wrist_approach_radius_m=veto,
                numerical_comparison_epsilon_m=decrement,
                minimum_distinct_nominal_handoffs_for_this_witness=steps,
                cylinder_over_all_poses=cap_result,
                occupied_half_diagonal_m=0.5 * np.sqrt(3) * replay.RES,
                minimum_final_occupied_volume_deficit_m=0.5 * np.sqrt(3) * replay.RES
                - cap_result["certified_upper_m"],
                scope="The motor contains this sphere for every IK. Each accepted nominal prefix includes its endpoint and can decrease below min(start,W) by at most the numerical comparison epsilon. This does not demonstrate that a sub-epsilon path can be executed safely.",
            ),
        )
        print(code, cell, bound, weakest, steps, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    run(p.parse_args().workspace.resolve())
