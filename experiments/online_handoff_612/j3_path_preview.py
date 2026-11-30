"""Apply I2's all-occupied learned precheck to the original start and selected J3 routes."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene, replay
from j2_gcdf_gradient import FrozenGradient
from oracle_exploration import STUDY
from oracle_path import lattice


def run(root, name, code):
    scene = Scene(root, name)
    folder = root / STUDY / "612_round10/j3" / name / code
    with np.load(folder / "map.npz") as f:
        state, start = f["state"], f["q_start"]
    occ = np.flatnonzero(state == 2)
    curve = folder / "best_trajectory.json.gz"
    grad = FrozenGradient(scene, state)

    def inspect(q):
        row = grad.minimum(q)
        k = row["occupied_index"]
        if k is not None:
            row.update(
                cell=int(occ[k]),
                xyz_m=replay.COORDS[occ[k]].tolist(),
                q=q[row["pose"]].tolist(),
            )
        row["passes"] = row["learned_score"] >= 0.010
        return row

    try:
        origin = inspect(np.array([start]))
        origin["all_rejected_occupied_pairs"] = [
            dict(
                cell=int(occ[k]),
                learned_score=score,
                xyz_m=replay.COORDS[occ[k]].tolist(),
                in_offline_fixed_mount_mask=bool(occ[k] in scene.mask),
            )
            for k, score in grad.failed_start_pairs(start, 0.010)
        ]
        edges = []
        if origin["passes"] and curve.is_file():
            verts = np.asarray(json.load(gzip.open(curve, "rt"))["vertices"])
            for a, b in zip(verts, verts[1:]):
                edges.append(inspect(lattice(a, b)))
    finally:
        grad.close()
    result = dict(
        source_map=sha(folder / "map.npz"),
        candidate_sha256=sha(curve) if curve.exists() else None,
        checkpoint_sha256=grad.receipt["checkpoint_sha256"],
        learned_threshold=0.010,
        start=origin,
        edge_results=edges,
        evaluated_every_edge=bool(edges),
        all_paths_excluded_at_shared_start=not origin["passes"],
    )
    save_json(folder / "production_gcdf_preview.json", result)
    print(
        name,
        code,
        origin["learned_score"],
        [r["learned_score"] for r in edges],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--scene", required=True)
    p.add_argument("--map", required=True)
    a = p.parse_args()
    run(a.workspace.resolve(), a.scene, a.map)
