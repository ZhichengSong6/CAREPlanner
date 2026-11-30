"""Compare measured-wrist approach rules with the full original goal tolerance."""

import argparse
from pathlib import Path
import numpy as np
from compute_fixed_mount_mask import distance
from calibrate_tracking_envelope import save_json
from h4_plan import unknown_goal_bound
from h4_scene import Scene, replay
from j3_goal_hold import Held
from oracle_exploration import STUDY


def bound(scene, state, start):
    margin = 0.5 * np.sqrt(3.0) * 0.05 + 0.020
    r = np.full(8, margin)
    hits = unknown_goal_bound(scene, Held(r), np.where(state == 2, 0, 1))[
        "all_ik_blockers"
    ]
    ids = np.array([x["flat"] for x in hits], int)
    if len(ids):
        pos = replay.COORDS[ids]
        ds = []
        links = [n for n in scene.links if n.startswith("wrist_link")]
        transforms = scene.optics.robot.poses(links, start)
        for l in links:
            for part in scene.optics.robot.geometry_by_link[l]:
                frame = transforms[l][0] @ part["origin"]
                ds.append(distance(part, (pos - frame[:3, 3]) @ frame[:3, :3]))
        dist = np.min(ds, axis=0)
        for x, v in zip(hits, dist):
            diff = float(min(v, margin) - x["sdf_upper_m"])
            x.update(
                start_wrist_sdf_m=float(v),
                nominal_gap_to_goal_m=diff,
                necessary_ideal_state_prefixes=int(np.ceil(max(0.0, diff) / 1e-5)),
            )
    return dict(
        wrist_margin_m=margin,
        native_decrease_tolerance_per_prefix_m=1e-5,
        all_goal_centres_by_rigid_wrist3=hits,
        scope="The native wrist approach rule samples each prefix endpoint. With exact chained measured/reference states its accepted decrease to any occupied centre below the guard radius is at most 10 micrometres per prefix. No universal elapsed-time lower bound or tracking-error claim follows.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    a = p.parse_args()
    d = a.workspace / STUDY / "612_round10/j3"
    for name in ("height_clutter", "baseline"):
        scene = Scene(a.workspace, name)
        for code in ("B1", "B2", "B3"):
            path = d / name / code
            with np.load(path / "map.npz") as z:
                out = bound(scene, z["state"], z["q_start"])
            save_json(path / "wrist_goal_bound.json", out)
            print(
                name,
                code,
                [
                    (r["flat"], r["necessary_ideal_state_prefixes"])
                    for r in out["all_goal_centres_by_rigid_wrist3"]
                ],
                flush=True,
            )
