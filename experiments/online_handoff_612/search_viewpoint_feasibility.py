"""Offline full-grid search for joint feasibility of E1, known-space optical support, and whole-target FOV."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from evaluate_viewpoint_search import STUDY, offline_runtime, save, sha
from audit_viewpoint_optics import exact
from observation_feasibility import kernel
from viewpoint_search import _Snapshot, ViewpointSearch


def grid_clearance(native, search, scene, grid, parts):
    n = len(parts)
    worst = np.full(n, 0.045)
    dims = np.array(scene.shape, dtype=np.int32)
    for link, margin in search.margins.items():
        group = [i for i, p in enumerate(search.robot.solids) if p["link"] == link]
        shapes = []
        for i in group:
            p = search.robot.solids[i]
            g = p["geometry"]
            if p["type"] == "box":
                shapes.append([0.0, *(np.array(g.size) / 2)])
            elif p["type"] == "cylinder":
                shapes.append([1.0, g.radius, g.length / 2, 0.0])
            else:
                shapes.append([2.0, g.radius, 0.0, 0.0])
        out = np.empty((n, 7))
        native(
            n,
            len(group),
            np.ascontiguousarray(parts[:, group], dtype=float),
            np.array(shapes),
            grid,
            dims,
            scene.origin,
            scene.res,
            margin,
            0.045,
            out,
        )
        lower = np.minimum(out[:, 0] - margin, out[:, 1] - search.occupied_margin)
        lower = np.where(out[:, 6] > 0, np.minimum(lower, -0.025), lower)
        worst = np.minimum(worst, lower)
    return worst


def backing_bound(origins, target, scene, maxray):
    """Optimistic upper bounds from cell circumspheres; all saved witnesses use exact selected pixels."""
    v = target - origins
    dist = np.linalg.norm(v, axis=2)
    unit = v / np.maximum(dist[:, :, None], 1e-8)
    rad = scene.res * np.sqrt(3) / 2
    down = np.minimum(1.0, -unit[:, :, 2] + rad / np.maximum(dist - rad, 1e-6))
    best = np.minimum(maxray * np.maximum(down, 0.0) - origins[:, :, 2], down * dist)
    for ii in range(0, len(origins), 96):
        o = origins[ii : ii + 96]
        unit2 = unit[ii : ii + 96]
        d = dist[ii : ii + 96]
        occ = scene.occupied
        if not len(occ):
            continue
        sq = (
            (o * o).sum(2)[:, :, None]
            + (occ * occ).sum(1)[None, None, :]
            - 2 * o @ occ.T
        )
        along = unit2 @ occ.T - (unit2 * o).sum(2)[:, :, None]
        perp = np.sqrt(np.maximum(0.0, sq - along**2))
        tang = rad / np.sqrt(np.maximum(d**2 - rad**2, 1e-12))
        gap = np.minimum.reduce(
            np.broadcast_arrays(
                along - d[:, :, None] + 2 * rad,
                maxray + rad - np.sqrt(np.maximum(sq, 0.0)),
                (along + rad) * tang[:, :, None] + rad - perp,
            )
        )
        best[ii : ii + len(o)] = np.maximum(best[ii : ii + len(o)], gap.max(2))
    return best


def run(search, native, source, frontiers, rounds, seed_records):
    with np.load(frontiers / source["snapshot"]) as f:
        scene = _Snapshot(
            dict(
                origin=f["origin"],
                resolution=float(f["resolution"]),
                state=f["state"],
                stamp_ns=int(f["stamp_ns"]),
                frame="base_link",
            )
        )
        measured = f["q"]
    grid = np.array(
        np.where(scene.grid == 0, 1, np.where(scene.grid == 1, 0, 2)),
        dtype=np.uint8,
        order="C",
    ).ravel()
    target = scene.origin + np.array(source["target_cell"]) * scene.res
    maxray = max(float(c / np.min(r[:, 2])) for _, r, _, c in search.pixels)
    rng = np.random.default_rng(615421)
    lo, hi = search.limits
    anchors = [measured] + [b["q"] for b in seed_records if b]
    best = source["best"]
    bank = []
    tested = set()
    stats = dict(
        poses=0,
        full_grid_clear_poses=0,
        whole_fov_grid_clear_pairs=0,
        backed_bound_and_grid_clear_pairs=0,
        actual_finite_pixel_checks=0,
        actual_optical=0,
    )
    begin = time.monotonic()
    closest_F = -100.0
    best_e1_on_possible = -100.0
    for step in range(rounds):
        n = 640
        q = rng.uniform(lo, hi, (n, 7))
        which = np.arange(n) % 4
        q[which == 0] = measured + rng.normal(0, 0.1, (int(np.sum(which == 0)), 7))
        for axis in (1, 3):
            q[which == 1, axis] = measured[axis] + rng.normal(
                0, 0.13, int(np.sum(which == 1))
            )
        if anchors:
            ids = np.flatnonzero(which >= 2)
            parents = np.asarray(anchors)[rng.integers(0, len(anchors), len(ids))]
            q[ids] = parents + rng.normal(size=(len(ids), 7)) * rng.choice(
                [0.018, 0.04, 0.09, 0.18, 0.45, 0.8], size=(len(ids), 1)
            )
        q = np.clip(q, lo, hi)
        q[0] = measured
        with torch.no_grad():
            hh, ss = search.robot.poses(search.robot.tensor(q))
        heads = hh.numpy().astype(float)
        parts = ss.numpy().astype(float)
        reserve = grid_clearance(native, search, scene, grid, parts)
        o = heads[:, :, :3, 3]
        nworld = heads[:, :, :3, :3] @ search.cpu_normals.T
        full = (
            ((target - o)[:, :, :, None] * nworld).sum(2)
            + search.cpu_offsets
            - scene.res / 2 * np.abs(nworld).sum(2)
        )
        G = full.min(2)
        B = backing_bound(o, target, scene, maxray)
        opt = np.minimum(G, B)
        stats["poses"] += len(q)
        stats["full_grid_clear_poses"] += int(np.sum(reserve > 0.0))
        stats["whole_fov_grid_clear_pairs"] += int(
            ((G >= 0) & (reserve > 0.0)[:, None]).sum()
        )
        stats["backed_bound_and_grid_clear_pairs"] += int(
            ((opt >= 0) & (reserve > 0.0)[:, None]).sum()
        )
        if np.any(reserve > 0):
            closest_F = max(closest_F, float(np.max(opt[reserve > 0.0])))
        if (opt >= 0).any():
            best_e1_on_possible = max(
                best_e1_on_possible, float(np.max(reserve[(opt >= 0).any(1)]))
            )
        # Retain head-specific diverse candidates on both sides of the
        # visibility/clearance boundary. The exact native all-centre scan
        # participates in every iteration, including optically invalid seeds.
        cur = np.column_stack((q, G, B, reserve))
        pool = np.vstack(([cur] + bank)) if bank else cur
        out = []
        all_q = pool[:, :7]
        g = pool[:, 7:15]
        b = pool[:, 15:23]
        R = pool[:, 23]
        for h in range(8):
            O = np.minimum(g[:, h], b[:, h])
            selected = []
            for merit in (
                O + 3 * np.minimum(R, 0),
                O + 12 * np.minimum(R, 0),
                R + 0.6 * np.minimum(O, 0),
                np.where(R > 0, O, -10.0),
                np.where(O > 0, R, -10.0),
            ):
                top = np.argsort(-merit)[: min(len(merit), 100)]
                picked = []
                for j in top:
                    if merit[j] < -2.0:
                        break
                    if all(np.max(abs(all_q[j] - all_q[k])) > 0.22 for k in picked):
                        picked.append(j)
                    if len(picked) >= 3:
                        break
                selected.extend(picked)
            out.extend(selected)
            possible = np.flatnonzero(O >= 0)
            for j in possible[np.argsort(-R[possible])[:8]]:
                key = (h, *np.rint(all_q[j] * 2000).astype(int))
                if key in tested:
                    continue
                tested.add(key)
                stats["actual_finite_pixel_checks"] += 1
                v = exact(search, scene, all_q[j], h, target)
                if v:
                    stats["actual_optical"] += 1
                    if best is None or v["worst_reserve_m"] > best["worst_reserve_m"]:
                        best = v
        chosen = np.unique(out)
        bank = [pool[chosen]]
        anchors = all_q[chosen].tolist() + [measured.tolist()]
        if best is not None:
            anchors += [best["q"]] * 8
        if best is not None and best["passes_E1_at_endpoint"]:
            break
    return dict(
        stats=stats,
        best=best,
        best_optimistic_optics_slack_on_full_grid_safe_m=closest_F,
        best_full_grid_reserve_on_optimistic_optics_m=best_e1_on_possible,
        elapsed_s=time.monotonic() - begin,
        endpoint_feasible_found=bool(best and best["passes_E1_at_endpoint"]),
        infeasibility_certified=False,
        source_record=source["snapshot"],
        tag=source["tag"],
        target_cell=source["target_cell"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--frontiers", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--rounds", type=int, default=96)
    p.add_argument("--cell", default="21_20_14")
    a = p.parse_args()
    torch.set_num_threads(1)
    files = list((a.frontiers / "optics").glob("*_" + a.cell + ".json"))
    sources = [json.loads(f.read_text()) for f in files]
    cases = [r for r in sources if r["tag"] == a.tag and r.get("best")]
    if not cases:
        raise ValueError("A real historical optical witness is required")
    chosen = max(cases, key=lambda x: x["best"]["worst_reserve_m"])
    seeds = [r["best"] for r in sources if r["best"]]
    for f in (a.frontiers / "clearance_refinement").glob("*_" + a.cell + ".json"):
        seeds.append(json.loads(f.read_text())["best"])
    rt = offline_runtime(json.loads((a.frontiers / (a.tag + ".json")).read_text()))
    rt.device = torch.device("cpu")
    solver = ViewpointSearch(
        rt,
        a.root / STUDY / "612_round5/e1/tracking_envelope.json",
        original_unknown_m=0.00075,
        pose_count=16,
    )
    f = kernel(a.root, a.root / ".runtime_tmp/c615_viewpoint_optics")
    result = run(solver, f, chosen, a.frontiers, a.rounds, seeds)
    save(
        a.frontiers / "joint_feasibility" / (a.tag + "_" + a.cell + ".json"),
        dict(
            snapshot_sha256=chosen["snapshot_sha256"],
            solver_sha256=sha(__file__),
            **result,
        ),
    )
    print(result["stats"], result["best"]["worst_reserve_m"], flush=True)
