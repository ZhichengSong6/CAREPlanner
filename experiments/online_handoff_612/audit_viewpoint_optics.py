"""Separate optical reachability from exact tracking-envelope clearance on real archived maps."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_viewpoint_search import STUDY, offline_runtime, save, sha
from viewpoint_search import ViewpointSearch, _axis_extent, _sdf, _Snapshot
from validate_visibility_oracle import DEFAULT_JOINT_NAMES, fk_transform


def clearance_reserves(search, scene, parts):
    links = {}
    for index in search.active:
        p = search.robot.solids[index]
        link = p["link"]
        T = parts[index]
        o = T[:3, 3]
        R = T[:3, :3]
        ext = _axis_extent(p, R)
        edge = float(
            np.min(
                np.r_[
                    o - ext - (scene.origin - 0.5 * scene.res),
                    scene.origin + (scene.shape - 0.5) * scene.res - o - ext,
                ]
            )
        )
        required = search.margins[link]
        out = links.setdefault(
            link,
            dict(reserve_m=0.05, kind="lower_bound", point=None, required_m=required),
        )
        if edge - required < out["reserve_m"]:
            out.update(
                reserve_m=edge - required,
                kind="outside_grid",
                point=None,
                clearance_m=edge,
                required_m=required,
            )
        ids = scene.tree.query_ball_point(
            o, search.radii[index] + max(0.05, required, search.occupied_margin)
        )
        if not ids:
            continue
        ds = _sdf(p, (scene.points[ids] - o) @ R)
        for occ in (True, False):
            ix = np.flatnonzero((scene.states[ids] == 2) == occ)
            if not len(ix):
                continue
            j = int(ix[np.argmin(ds[ix])])
            floor = search.occupied_margin if occ else required
            reserve = float(ds[j]) - floor
            if reserve < out["reserve_m"]:
                cell = scene.indices(scene.points[ids[j]])
                out.update(
                    reserve_m=reserve,
                    kind="known_occupied" if occ else "unknown",
                    point=cell.tolist(),
                    clearance_m=float(ds[j]),
                    required_m=floor,
                    primitive=index,
                )
    return links


def exact(search, scene, q, sid, target):
    m = dict(zip(DEFAULT_JOINT_NAMES, q))
    head = fk_transform(search.sensor_chains[sid], m)
    normals = search.cpu_normals @ head[:3, :3].T
    G = float(
        np.min(
            normals @ (target - head[:3, 3])
            + search.cpu_offsets
            - scene.res / 2 * np.abs(normals).sum(1)
        )
    )
    if G < 0:
        return None
    links = {}
    parts = []
    for chain, p in zip(search.collision_chains, search.robot.solids):
        if p["link"] not in links:
            links[p["link"]] = fk_transform(chain, m)
        parts.append(links[p["link"]] @ p["origin"])
    sight = search._witness(scene, target, head, parts, sid)
    if sight is None:
        return None
    reserves = clearance_reserves(search, scene, parts)
    worst = min(reserves, key=lambda k: reserves[k]["reserve_m"])
    return dict(
        q=q.tolist(),
        sensor_id=sid,
        whole_voxel_G_m=G,
        predicted_ray=sight,
        links=reserves,
        worst_link=worst,
        worst_reserve_m=reserves[worst]["reserve_m"],
        passes_E1_at_endpoint=reserves[worst]["reserve_m"] > 1e-6,
        measured_ray=False,
        native_release=False,
    )


@torch.no_grad()
def optical_search(search, rec, freeze, config):
    with np.load(freeze) as f:
        scene = _Snapshot(
            dict(
                state=f["state"],
                origin=f["origin"],
                resolution=float(f["resolution"]),
                frame="base_link",
                stamp_ns=int(f["stamp_ns"]),
            )
        )
        q0 = f["q"].copy()
    target = scene.origin + np.array(rec["target_cell"]) * scene.res
    dev = search.robot.device
    T = search.robot.tensor
    goal = T(target)
    occ = T(scene.occupied)
    size = config.poses
    batch = 768
    shape_q = search.robot.lo.shape
    sobol = torch.quasirandom.SobolEngine(7, scramble=True, seed=615014)
    qseed = T(q0)
    rng = np.random.default_rng(615014)
    tested = 0
    optical = 0
    valid = 0
    winners = []
    start = time.monotonic()
    counts = Counter()
    heads = Counter()
    maxray = max(float(far / np.min(d[:, 2])) for _, d, _, far in search.pixels)
    roi_radius = np.sqrt(3) * scene.res / 2
    for it in range(0, size, batch):
        n = min(batch, size - it)
        u = sobol.draw(n).to(dev)
        q = search.robot.lo + (search.robot.hi - search.robot.lo) * u
        gaussian = torch.erfinv((2 * u - 1.0).clamp(-0.999999, 0.999999)) * np.sqrt(2)
        # Include the frozen measured neighbourhood and optically favourable
        # upright poses. Joint ranges and scene checks stay identical.
        idx = torch.tensor(rng.permutation(n), device=dev)
        sizes = T([0.05, 0.16, 0.35, 0.60, 1.2])
        q[idx[: n // 4]] = (
            qseed
            + gaussian[idx[: n // 4]]
            * sizes[torch.arange(n // 4, device=dev) % 5, None]
        )
        prox = idx[n // 4 : 3 * n // 4]
        spread = T([0.02, 0.08, 0.20, 0.48])[(torch.arange(len(prox), device=dev) % 4)]
        for j in (1, 3):
            q[prox, j] = qseed[j] + gaussian[prox, j] * spread
        if winners:
            refine = idx[-n // 4 :]
            sel = rng.integers(0, len(winners), size=len(refine))
            q[refine] = (
                T(np.asarray([winners[j]["q"] for j in sel]))
                + gaussian[refine]
                * sizes[torch.arange(len(refine), device=dev) % 5, None]
            )
        q = torch.maximum(search.robot.lo, torch.minimum(search.robot.hi, q))
        q[0] = qseed
        optics, _ = search.robot.poses(q)
        oo = optics[:, :, :3, 3]
        R = optics[:, :, :3, :3]
        normals = R @ search.normals.T
        delta = goal - oo
        margins = (
            (delta[:, :, :, None] * normals).sum(2)
            + search.offsets
            - scene.res / 2 * normals.abs().sum(2)
        ).amin(2)
        candidate = torch.nonzero(margins >= 2e-6)
        counts["joint_poses"] += n
        counts["whole_voxel_pairs"] += len(candidate)
        if not len(candidate):
            continue
        ii, sids = candidate.T
        orig = oo[ii, sids]
        v = goal - orig
        target_dist = torch.linalg.norm(v, dim=1)
        direction = v / target_dist[:, None]
        # Necessary cone/ball test only. Final answers always use a real
        # sampled pixel through both closed cubes and the full URDF LOS.
        tan = roi_radius / torch.sqrt((target_dist**2 - roi_radius**2).clamp(min=1e-12))
        possible = torch.zeros(len(candidate), dtype=torch.bool, device=dev)
        if len(occ):
            along = direction @ occ.T - (direction * orig).sum(1)[:, None]
            sq = (
                orig.square().sum(1)[:, None]
                + occ.square().sum(1)[None]
                - 2 * (orig @ occ.T)
            )
            perp = (sq - along**2).clamp(min=0.0).sqrt()
            possible = (
                (along > target_dist[:, None] - 2 * roi_radius)
                & (sq < (maxray + roi_radius) ** 2)
                & (perp < (along + roi_radius) * tan[:, None] + roi_radius + 1e-5)
            ).any(1)
        # A sphere around the target contains every allowed ray direction.
        max_down = (-direction[:, 2] + roi_radius / (target_dist - roi_radius)).clamp(
            min=0.0
        )
        floor_possible = (orig[:, 2] >= 0) & (orig[:, 2] <= maxray * max_down + 1e-6)
        eligible = torch.nonzero(possible | floor_possible).flatten()
        counts["possible_supported_pairs"] += len(eligible)
        if not len(eligible):
            continue
        pose_id = ii[eligible].cpu().numpy()
        hs = sids[eligible].cpu().numpy()
        qq = q[ii[eligible]].cpu().numpy().astype(float)
        weights = np.array([0.08, 1.0, 0.15, 0.75, 0.06, 0.22, 0.05])
        cost = np.max(abs(qq - q0) * weights[None, :], axis=1)
        # Inspect a mixture of nearby and diverse orientations per batch.
        order = np.unique(
            np.r_[
                np.argsort(cost)[:12],
                rng.choice(len(eligible), size=min(12, len(eligible)), replace=False),
            ]
        )
        for k in order:
            result = exact(
                search, scene, np.clip(qq[k], *search.limits), int(hs[k]), target
            )
            tested += 1
            if result is None:
                continue
            optical += 1
            heads[int(hs[k])] += 1
            valid += int(result["passes_E1_at_endpoint"])
            if all(np.max(abs(qq[k] - w["q"])) > 0.025 for w in winners):
                winners.append(result)
                winners.sort(key=lambda x: -x["worst_reserve_m"])
                del winners[8:]
        if winners and (
            valid
            or (optical >= config.optical and counts["joint_poses"] >= min(size, 16000))
        ):
            break
    return dict(
        **rec,
        elapsed_s=time.monotonic() - start,
        counters=dict(counts),
        exact_optical_tests=tested,
        optical_passes=optical,
        optical_and_E1=valid,
        heads=dict(heads),
        best=winners[0] if winners else None,
        note="Archived counterfactual endpoint only. No command, execution, measured return or native approval.",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--poses", type=int, default=48000)
    p.add_argument("--optical", type=int, default=30)
    p.add_argument("--unbound", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--limit", type=int, default=30)
    a = p.parse_args()
    torch.set_num_threads(1)
    meta = [json.loads((a.output / (tag + ".json")).read_text()) for tag in a.tags]
    rt = offline_runtime(meta[0])
    rt.device = torch.device(a.device)
    solver = ViewpointSearch(
        rt,
        a.root / STUDY / "612_round5/e1/tracking_envelope.json",
        original_unknown_m=0.00075,
    )
    records = [r for m in meta for r in m["records"] if r["token_bound"] or a.unbound]
    records.sort(
        key=lambda r: (
            not r["token_bound"],
            tuple(r["target_cell"]) != (22, 19, 19),
            -r["ros_ns"],
        )
    )
    for r in records[: a.limit]:
        path = (
            a.output
            / "optics"
            / (
                r["tag"]
                + "_"
                + str(r["ros_ns"])
                + "_"
                + "_".join(map(str, r["target_cell"]))
                + ".json"
            )
        )
        if path.exists():
            continue
        out = optical_search(solver, r, a.output / r["snapshot"], a)
        out["script_sha256"] = sha(__file__)
        save(path, out)
        print(
            r["tag"],
            r["ros_ns"],
            r["target_cell"],
            out["optical_passes"],
            out["optical_and_E1"],
            out["best"]["worst_reserve_m"] if out["best"] else None,
            flush=True,
        )


if __name__ == "__main__":
    main()
