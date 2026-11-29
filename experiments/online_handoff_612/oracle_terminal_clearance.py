#!/usr/bin/env python3
"""Prove cell-clearance bounds for every pose in the original terminal tolerance ball."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from audit_mount_envelope import replay
from compute_fixed_mount_mask import RobotGeometry, distance
from oracle_exploration import STUDY, read, write
from oracle_ray_model import digest

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE / "src/egocentric_arm_planner/scripts"))
from unified_margin import UnifiedMargin


def sdf_upper(nominal, cell_radius_from_goal, translation_radius, orientation_radius):
    """Maximum SDF from a fixed world point to any admissible transformed solid."""
    return (
        nominal
        + translation_radius
        + 2 * np.sin(orientation_radius / 2) * cell_radius_from_goal
    )


def terminal_bound(root, out, directory, table):
    result = read(directory / "result.json")
    tag = "c616f2empty1" if result["scene"] == "baseline" else "c616f2clutter1"
    urdf = (
        root / ".runtime_tmp" / tag / "baseline/fixed/runtime/src/arm_description/urdf"
    )
    model = RobotGeometry(urdf / "Arm.urdf")
    physical = urdf / "Arm_with_self_filter_collision.urdf"
    if (
        model.sha != result["robot_sha256"]
        or digest(physical.read_bytes()) != result["collision_sha256"]
    ):
        raise ValueError(
            "Kinematic or body model differs from the original exploration"
        )
    g2 = UnifiedMargin.load(table, physical, model.joints)
    if g2.sha256 != result["g1_sha256"]:
        raise ValueError("Different speed table")
    ee, wrist = "EE_link", "wrist_link3"
    parent = ee
    while parent != wrist:
        joint = model.parents[parent]
        if joint.type != "fixed":
            raise ValueError(
                "The inspected solids must be rigidly attached to the task endpoint"
            )
        parent = joint.parent
    frames = model.poses([ee, wrist], np.zeros(7))
    ee_from_wrist = np.linalg.inv(frames[ee][0]) @ frames[wrist][0]
    goal = np.asarray(result["goal_xyz"])
    rotation = Rotation.from_quat(result["goal_quat_xyzw"]).as_matrix()
    pos = result["task_position_tolerance_m"]
    ang = result["task_orientation_tolerance_rad"]
    margin = g2.at(wrist, np.zeros(7)).r_m
    with np.load(directory / "trajectory.npz") as data:
        indices = np.flatnonzero(data["map"] == 0)
    offset = replay.COORDS[indices] - goal
    in_ee = offset @ rotation
    rho = np.linalg.norm(offset, axis=1)
    primitives = model.geometry_by_link[wrist]
    solids = []
    for primitive in primitives:
        ee_from_solid = ee_from_wrist @ primitive["origin"]
        local = (in_ee - ee_from_solid[:3, 3]) @ ee_from_solid[:3, :3]
        solids.append(distance(primitive, local))
    closest = np.argmin(solids, axis=0)
    nominal = np.min(solids, axis=0)
    upper = sdf_upper(nominal, rho, pos, ang)
    witnesses = []
    for i in np.flatnonzero(upper < margin - 1e-9):
        flat = int(indices[i])
        witnesses.append(
            dict(
                flat=flat,
                index=np.unravel_index(flat, replay.SHAPE),
                center_m=replay.COORDS[flat].tolist(),
                state="UNKNOWN",
                primitive=primitives[closest[i]]["name"],
                nominal_sdf_m=nominal[i],
                cell_distance_to_target_origin_m=rho[i],
                max_rotational_displacement_m=2 * np.sin(ang / 2) * rho[i],
                max_translation_m=pos,
                sdf_upper_for_any_allowed_task_pose_m=upper[i],
                strict_spare_below_required_r0_m=margin - upper[i],
            )
        )
        witnesses[-1]["index"] = [int(k) for k in witnesses[-1]["index"]]
    proof = dict(
        scene=result["scene"],
        seed=result["seed"],
        source_table_sha256=g2.sha256,
        kinematic_urdf_sha256=model.sha,
        collision_urdf_sha256=result["collision_sha256"],
        endpoint_link=ee,
        rigid_body_link=wrist,
        original_goal_xyz=goal.tolist(),
        original_goal_quaternion_xyzw=result["goal_quat_xyzw"],
        position_tolerance_m=pos,
        orientation_tolerance_rad=ang,
        required_unknown_center_static_margin_m=margin,
        grid_cells_tested=int(len(indices)),
        universally_blocking_unknown_cells=witnesses,
        theorem="For a goal transform (R0,t0) and cell c, any allowed inverse-frame point lies within pos_tol + 2*sin(ang_tol/2)*norm(c-t0) of R0^T*(c-t0). Signed Euclidean distance to a fixed primitive is 1-Lipschitz. Its nominal SDF plus this radius is an upper bound for every allowed terminal pose, independent of IK.",
        scope="Independent of IK on this fixed end-of-run map. Subsequent valid source evidence can change a currently UNKNOWN cell.",
    )
    write(directory / "terminal_clearance_certificate.json", proof)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    output = workspace / STUDY / "612_round7/g4"
    for directory in sorted((output / "exploration").glob("*_61714*")):
        proof = terminal_bound(workspace, output, directory, args.calibration)
        print(directory.name, len(proof["universally_blocking_unknown_cells"]))
