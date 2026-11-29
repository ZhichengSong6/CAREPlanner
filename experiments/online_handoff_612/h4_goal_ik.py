"""Original goal tolerance and map-aware branch selection, without changing the source map."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from calibrate_tracking_envelope import save_json
from h4_plan import goal_errors
from h4_scene import Scene
from oracle_goal import Goal


def main(scene, seeds):
    g = object.__new__(Goal)
    g.robot = scene.optics.robot
    g.xyz = np.asarray(scene.goal["goal_xyz"])
    g.rotation = Rotation.from_quat(scene.goal["goal_quat_xyzw"])
    g.distance = scene.goal["task_position_tolerance_m"]
    g.angle = scene.goal["task_orientation_tolerance_rad"]
    g.reference = np.asarray(scene.goal["q_goal"])
    clipped = []
    pre = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        x = rng.random((384, 15))
        # Last two columns are fractions of the pose tolerance, not joint
        # angles. Include near-boundary optima while rechecking original FK.
        x[:192, 13:15] = rng.uniform(0.97, 1.0, (192, 2)) / np.array([0.85, 0.8])
        poses = g.sample_branches(x)
        ep, ea = goal_errors(scene, poses)
        within = (ep <= g.distance) & (ea <= g.angle)
        clipped.extend(poses[within])
        pre.append(dict(seed=seed, starts=len(x), qualified=int(within.sum())))
    distinct = np.unique(np.round(clipped, 11), axis=0)
    ep, ea = goal_errors(scene, distinct)
    distinct = distinct[(ep <= g.distance) & (ea <= g.angle)]
    for name in ("baseline", "height_clutter"):
        # Both scenarios deliberately use the same original task pose and robot.
        target = scene.out / name
        np.save(target / "additional_goal_ik.npy", distinct)
        save_json(
            target / "additional_goal_ik.json",
            dict(
                seeds=pre,
                distinct=len(distinct),
                original_tolerance_m=g.distance,
                original_angle_tolerance_rad=g.angle,
                max_pos_m=float(ep.max()),
                max_orient_rad=float(ea.max()),
                body_and_map_screened_later=True,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    a = p.parse_args()
    main(Scene(a.workspace, "height_clutter"), list(range(61820626, 61820634)))
