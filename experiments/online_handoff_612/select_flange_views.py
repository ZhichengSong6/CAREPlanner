"""Choose static sensor exposures for a separate Gazebo measurement of the fixed flange shell."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import yaml

TARGETS = np.array(
    [[-0.1, 0.0, 0.0], [0.0, -0.1, 0.0], [0.0, 0.1, 0.0], [0.1, 0.0, 0.0]]
)


def run(root, scene, samples, budget):
    study = root / "experiments/unknown_task_lookahead_20261117"
    sys.path.insert(0, str(study / "revisions/full48_restored"))
    import search_panel_observation_route as optics

    body, kin, lo, hi = optics.transforms_and_body()
    camera = yaml.safe_load(optics.lib.PRIOR.read_text())["sensor_model"]
    frames = [s["frame"] for s in camera["sensors"]]
    objs = json.loads(optics.lib.SCENES.read_text())["configurations"][scene][
        "obstacles"
    ]
    world = optics.make_scene(objs)
    separation = optics.review.load_separation()
    ids = optics.lib.grid.indices(TARGETS)
    rng = np.random.default_rng(612)
    poses = rng.uniform(lo + 0.025, hi - 0.025, (samples, 7))
    rank = []
    for a in range(0, len(poses), 500):
        chunk = poses[a : a + 500]
        sensor = optics.review.link_poses(chunk, frames, kin)
        delta = TARGETS[None, None, :, :] - sensor[:, :, None, :3, 3]
        xyz = np.einsum("nski,nsij->nskj", delta, sensor[:, :, :3, :3])
        x, y, z = np.moveaxis(xyz, -1, 0)
        margin = np.minimum.reduce(
            (z - 0.15, 0.75 - z, 0.5205 * z - abs(x), 0.727 * z - abs(y))
        )
        best = margin.max(axis=1)
        # Favor a shallow line of sight to the ground cell; use stratified draws later for diversity.
        visible = margin > -0.015
        elevation = abs(delta[:, :, :, 2]) / np.maximum(
            np.linalg.norm(delta, axis=3), 1e-6
        )
        visual = np.max(
            np.where(visible, 0.5 - elevation + np.clip(margin, -0.02, 0.04), -2.0),
            axis=1,
        )
        rank.extend(zip(best.tolist(), visual.tolist()))
    best, visual = (np.asarray(x) for x in zip(*rank))
    pools = []
    for k in range(4):
        selected = np.flatnonzero(best[:, k] > -0.013)
        rng.shuffle(selected)
        pools.append(selected[np.argsort(-visual[selected, k], kind="stable")].tolist())
    rows = []
    examined = set()
    cursor = [0] * 4
    ids = np.asarray(ids, int)
    for it in range(4 * budget * 3):
        k = it % 4
        if cursor[k] >= len(pools[k]):
            continue
        i = pools[k][cursor[k]]
        cursor[k] += 1
        if i in examined:
            continue
        examined.add(i)
        q = poses[i]
        if optics.review.scene_gap(q[None, :], body, objs, separation) <= 0.01:
            continue
        bodypose = optics.review.link_poses(
            q[None, :], [p["link"] for p in body.primitives], body.task_model.kinematics
        )[0] @ np.stack([p["origin"] for p in body.primitives])
        bottoms = bodypose[:, 2, 3] - np.sum(
            abs(bodypose[:, 2, :3]) * body.halves, axis=1
        )
        if any(
            z < 0.025
            for z, p in zip(bottoms, body.primitives)
            if p["link"] not in ("base_link", "link1")
        ):
            continue
        if any(np.linalg.norm(q - np.asarray(v["q"])) < 0.35 for v in rows):
            continue
        free, hit = optics.finite_rays(q, body, kin, camera, *world)
        rows.append(
            dict(
                q=q.tolist(),
                expected_free=free[ids].tolist(),
                expected_hit=hit[ids].tolist(),
                fov=best[i].tolist(),
                max_joint_excursion=float(max(abs(q))),
            )
        )
        if len(rows) >= budget:
            break
    rows.sort(
        key=lambda r: (
            -sum(r["expected_free"]),
            sum(r["expected_hit"]),
            r["max_joint_excursion"],
        )
    )
    selected = []
    covered = np.zeros(4, bool)
    while rows and not covered.all():
        best = max(
            rows,
            key=lambda v: (
                sum(np.asarray(v["expected_free"]) & ~covered),
                -sum(v["expected_hit"]),
                -v["max_joint_excursion"],
            ),
        )
        if not np.any(np.asarray(best["expected_free"]) & ~covered):
            break
        selected.append(best)
        covered |= best["expected_free"]
        rows.remove(best)
    # Also retain poses that can discriminate an actual floor hit from no return.
    return dict(
        targets=TARGETS.tolist(),
        scene=scene,
        seed=612,
        sampled=samples,
        modeled_positions=len(rows) + len(selected),
        selected=selected,
        alternatives=rows[:20],
        modeled_union=covered.tolist(),
        same_pose_required_for_a_single_capture=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--scene", default="height_clutter")
    ap.add_argument("--samples", type=int, default=16000)
    ap.add_argument("--budget", type=int, default=160)
    a = ap.parse_args()
    a.output.write_text(
        json.dumps(run(a.workspace.resolve(), a.scene, a.samples, a.budget), indent=2)
        + "\n"
    )
