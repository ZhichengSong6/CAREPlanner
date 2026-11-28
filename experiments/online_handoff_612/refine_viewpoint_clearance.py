"""Improve a real backstopped optical witness offline; re-check the exact finite pixel after every search."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
import torch

from audit_viewpoint_optics import clearance_reserves, exact
from evaluate_viewpoint_search import STUDY, offline_runtime, save, sha
from viewpoint_search import ViewpointSearch, _Snapshot, _slabs


class NumericFK:
    def __init__(self, robot):
        self.links = [
            (
                parent,
                org.cpu().numpy().astype(float),
                index,
                axis.cpu().numpy().astype(float),
                skew.cpu().numpy().astype(float),
            )
            for parent, org, index, axis, skew in robot.paths
        ]
        self.heads = robot.heads
        self.parts = robot.parts
        self.ex = [p["origin"] for p in robot.solids]

    def __call__(self, q, sid):
        frames = [np.eye(4)]
        for parent, org, index, A, K in self.links:
            m = frames[parent] @ org
            if index >= 0:
                c = np.cos(q[index])
                s = np.sin(q[index])
                m[:3, :3] = m[:3, :3] @ (c * np.eye(3) + (1 - c) * A + s * K)
            frames.append(m)
        return frames[self.heads[sid]], [
            frames[i] @ ex for i, ex in zip(self.parts, self.ex)
        ]


def improve(search, source, frontiers, steps):
    best = source["best"]
    cell = np.array(source["target_cell"])
    seed = np.array(best["q"])
    sid = best["sensor_id"]
    prev = best["predicted_ray"]
    area = prev["background_cell"]
    if area is None:
        return dict(best=best, reason="seed_backed_by_floor")
    with np.load(frontiers / source["snapshot"]) as f:
        scene = _Snapshot(
            dict(
                state=f["state"],
                origin=f["origin"],
                resolution=float(f["resolution"]),
                frame="base_link",
                stamp_ns=int(f["stamp_ns"]),
            )
        )
    target = scene.origin + scene.res * cell
    back = scene.origin + scene.res * np.array(area)
    if scene.grid[tuple(area)] != 2:
        raise ValueError("Original optical back cell is not known occupied")
    fk = NumericFK(search.robot)
    o, parts = fk(seed, sid)
    r = o[:3, :3].T @ np.array(prev["direction"])
    start = np.r_[seed, r[:2] / r[2], best["worst_reserve_m"] - 0.00001]
    original = best["worst_reserve_m"]
    collected = [best]
    counts = 0

    def constrained(x):
        nonlocal counts
        counts += 1
        head, parts = fk(x[:7], sid)
        o = head[:3, 3]
        n = search.cpu_normals @ head[:3, :3].T
        planes = (
            n @ (target - o) + search.cpu_offsets - scene.res / 2 * np.abs(n).sum(1)
        )
        ray = head[:3, :3] @ np.r_[x[7:9], 1.0]
        ray /= np.linalg.norm(ray)
        lo, hi = _slabs(o, ray[None, :], np.stack((target, back)), scene.res / 2)
        a, b = lo[0], hi[0]
        axial = ray @ head[:3, 2]
        support = np.array(
            [
                b[0] - a[0] - 0.0001,
                b[1] - a[1] - 0.0001,
                a[1] - b[0] - 0.0001,
                a[0] * axial - 0.15,
                0.75 - a[1] * axial,
            ]
        )
        reserves = clearance_reserves(search, scene, parts)
        slack = np.array([v["reserve_m"] - x[-1] for v in reserves.values()])
        return np.r_[planes, support, slack]

    def record(x):
        point = exact(search, scene, x[:7], sid, target)
        if point and point["worst_reserve_m"] > collected[-1]["worst_reserve_m"]:
            collected.append(point)

    lo = np.r_[search.limits[0], -0.53, -0.75, -0.3]
    hi = np.r_[search.limits[1], 0.53, 0.75, 0.04]

    def objective(x):
        return -x[-1] + 0.000001 * np.sum((x[:7] - seed) ** 2)

    res = minimize(
        objective,
        start,
        method="SLSQP",
        bounds=list(zip(lo, hi)),
        constraints=[dict(type="ineq", fun=constrained)],
        callback=record,
        options=dict(ftol=2e-6, maxiter=steps, eps=2e-5),
    )
    record(res.x)
    return dict(
        best=collected[-1],
        initial_reserve_m=original,
        iterations=int(res.nit),
        constraint_evaluations=counts,
        optimizer_status=str(res.message),
        intermediate_optical_improvements=len(collected) - 1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--frontiers", type=Path, required=True)
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--steps", type=int, default=65)
    args = p.parse_args()
    torch.set_num_threads(1)
    files = [
        (f, json.loads(f.read_text()))
        for f in (args.frontiers / "optics").glob("*.json")
    ]
    ordered = sorted(
        [(f, r) for f, r in files if r.get("best")],
        key=lambda item: -item[1]["best"]["worst_reserve_m"],
    )
    if not ordered:
        raise ValueError("Real optical evidence required")
    meta = json.loads((args.frontiers / (ordered[0][1]["tag"] + ".json")).read_text())
    rt = offline_runtime(meta)
    rt.device = torch.device("cpu")
    s = ViewpointSearch(
        rt,
        args.root / STUDY / "612_round5/e1/tracking_envelope.json",
        original_unknown_m=0.00075,
        pose_count=16,
    )
    for f, r in ordered[: args.limit]:
        out = args.frontiers / "clearance_refinement" / f.name
        if out.exists():
            continue
        began = time.monotonic()
        report = improve(s, r, args.frontiers, args.steps)
        save(
            out,
            dict(
                source=str(f),
                source_sha256=sha(f),
                snapshot_sha256=r["snapshot_sha256"],
                tag=r["tag"],
                actual_caller_budget_ms=None,
                elapsed_s=time.monotonic() - began,
                target_cell=r["target_cell"],
                **report,
            ),
        )
        print(
            r["tag"],
            r["target_cell"],
            report["initial_reserve_m"],
            report["best"]["worst_reserve_m"],
            flush=True,
        )
