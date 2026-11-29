"""Preserve per-view and per-goal static/motion blockers on the three native case014 source maps."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_certification import Contract
from h4_scene import Scene
from h4_view_search import MODES
from h4_optical_ledger import members, read_view_bank
from oracle_path import LINKS


def iter_poses(scene):
    folder = scene.out / scene.scene
    for f in members(scene):
        q, why, phys = read_view_bank(scene, f)
        for i in np.flatnonzero(np.any(why == 0, axis=(1, 2))):
            if f == "collision_refined_views.npz" and phys is not None and not phys[i]:
                continue
            heads = {
                m: np.flatnonzero(why[i, :, j] == 0).tolist()
                for j, m in enumerate(MODES)
            }
            yield "20623", f, int(i), q[i], heads
    groups = [("archived_goal_ik", scene.branches)]
    if (folder / "additional_goal_ik.npy").exists():
        groups.append(
            ("additional_goal_ik.npy", np.load(folder / "additional_goal_ik.npy"))
        )
    for name, qs in groups:
        for i, q in enumerate(qs):
            yield "original_goal", name, i, q, {}


def run(scene, contract, speed, start, stop):
    out = scene.out / scene.scene / (contract.name + "_individual_blockers")
    out.mkdir(parents=True, exist_ok=True)
    stem = "views_" + str(start) + "_" + str(stop)
    data = out / (stem + ".jsonl.gz")
    tmp = out / (stem + ".partial")
    tally = Counter()
    num = 0
    with gzip.open(tmp, "wt", encoding="utf8") as stream:
        for ordinal, (kind, origin, i, q, heads) in enumerate(iter_poses(scene)):
            if ordinal < start:
                continue
            if ordinal >= stop:
                break
            hold = contract.rest(q)
            path = contract.edge(scene.q0, q, speed)
            line = dict(
                ordinal=ordinal,
                type=kind,
                source=origin,
                id=i,
                heads=heads,
                q=q.tolist(),
                hold=hold.describe(scene.grid),
                direct_path=path.describe(scene.grid),
            )
            stream.write(
                json.dumps(line, separators=(",", ":"), allow_nan=False) + "\n"
            )
            tally[(kind, "tested")] += 1
            tally[(kind, "hold_allowed")] += int(line["hold"]["passes"])
            tally[(kind, "path_allowed")] += int(line["direct_path"]["passes"])
            num += 1
            if num % 500 == 0:
                print(scene.scene, contract.name, ordinal, flush=True)
    tmp.replace(data)
    save_json(
        out / (stem + ".json"),
        dict(
            scene=scene.scene,
            contract=contract.name,
            calibration_sha256=contract.table.sha256,
            map=scene.map_info,
            source_index_interval=[start, stop],
            records=num,
            sha256=sha(data),
            frame="source q0 to the selected y by synchronous rest-to-rest trapezoid, includes terminal hold",
            tested_peak_rad_s=speed,
            cell_encoding="[flat,link_mask] where bit 1<<i denotes link i in the ordered array",
            links=LINKS,
            count={"/".join(k): int(v) for k, v in tally.items()},
        ),
    )
    print(scene.scene, contract.name, num, dict(tally), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--phase-table", type=Path)
    p.add_argument("--peak", type=float, default=0.1)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=1000000)
    a = p.parse_args()
    s = Scene(a.workspace, a.scene)
    run(s, Contract(s, a.phase_table), a.peak, a.start, a.stop)
