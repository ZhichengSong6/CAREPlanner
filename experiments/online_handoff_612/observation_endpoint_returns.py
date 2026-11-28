"""Finite sensor returns at a D3 frozen witness, separate from live token evidence."""

import argparse
from pathlib import Path

import numpy as np

from observation_feasibility import (
    CASE,
    FrozenObservation,
    HALF,
    kernel,
    read,
    save,
    sha,
)
from observation_routes import ReturnModel


def finite_intersection(start, end, center):
    delta = end - start
    parallel = np.abs(delta) < 1e-12
    low = center - HALF - start
    high = center + HALF - start
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = low / delta, high / delta
    enter = np.maximum(0.0, np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1))
    exit_at = np.minimum(1.0, np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1))
    return (~(parallel & ((low > 0.0) | (high < 0.0))).any(axis=1)) & (enter <= exit_at)


def count_rays(sets, center):
    counts = [
        dict(sensor=h, finite_segments=0, traversals=0, environment_hit_endpoints=0)
        for h in range(8)
    ]
    for rows in sets:
        h = int(rows["sensor_id"][0])
        if not np.all(rows["sensor_id"] == h):
            raise ValueError("Expected one optical head")
        start = np.stack([rows["origin_" + axis] for axis in "xyz"], axis=1)
        end = np.stack([rows[axis] for axis in "xyz"], axis=1)
        meets = finite_intersection(start, end, center)
        target_hit = (np.abs(end - center) < HALF).all(axis=1) & rows["hit"].astype(
            bool
        )
        counts[h] = dict(
            sensor=h,
            finite_segments=len(end),
            traversals=int(meets.sum()),
            environment_hit_endpoints=int(target_hit.sum()),
        )
    return counts


def predict(root, data, target_id):
    native_path = data / ("native_%d.json" % target_id)
    certified = read(native_path)
    if certified["stage"] != "finished" or not certified["qualified"]:
        raise ValueError("An audited D3 route is required")
    scene = FrozenObservation(
        root, certified["target"], kernel(root, root / ".runtime_tmp/c614d3")
    )
    sensor = ReturnModel(root, scene)
    answer = []
    for row in certified["qualified"]:
        q = np.asarray(row["q"])
        delta = np.abs(q - scene.q0)
        env_only_ground = not sensor.shapes
        answer.append(
            dict(
                sensor=row["sensor"],
                q=q,
                q0=scene.q0,
                source_tag=scene.row["tag"],
                requested_target=scene.point,
                max_joint_displacement_rad=delta.max(),
                limiting_joint=scene.body.joints[int(np.argmax(delta))],
                lower_bound_steps_to_this_q_at_0p05_rad=int(
                    np.ceil(delta.max() / 0.05)
                ),
                max_chain_steps=6,
                calibrated_model_returns_by_head=count_rays(
                    sensor.rays(q), scene.point
                ),
                model_has_only_ground_environment=env_only_ground,
                target_clear_of_ground=scene.point[2] - HALF > 0,
                environment_endpoint_physically_excluded_by_world_geometry=env_only_ground
                and bool(scene.point[2] - HALF > 0),
                assumptions="Source-calibrated, static, noiseless optical first returns. Ring/sample and excluded self returns follow the archived floor/world model. Live ray packets and timely reception are separate measurements.",
            )
        )
    save(
        data / ("endpoint_returns_%d.json" % target_id),
        dict(
            target_id=target_id,
            world_sha256=sensor.world_sha,
            native_evidence_sha256=sha(native_path),
            simulated=True,
            observations=answer,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--target", type=int, default=2)
    a = p.parse_args()
    root = a.workspace.resolve()
    predict(root, a.output or root / CASE / "612_round4/d3", a.target)
