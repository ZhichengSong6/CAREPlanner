"""Bounded RRT-Connect and cost-aware shortening across physically admissible original-goal IKs."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from i4_joint_gap import edge, static_contract
from oracle_exploration import read
from oracle_path import connect


def search(scene, directory, table, kind, iterations, seed, creep=0.0, all_ends=False):
    base = read(directory / "static_union.json")
    with np.load(directory / "state.npz") as f:
        state, anchor = f["state"], f["anchor"]
    with gzip.open(directory / "terminal.jsonl.gz", "rt") as f:
        ends = [r for r in json.load(f) if r["geometry_ok"]]
    c, margin = static_contract(scene, table, kind)
    if kind == "g2":
        projected = c.table
    else:
        from i4_dynamic_gap import ProjectedMargin

        projected = ProjectedMargin(c.table)
    rng = np.random.default_rng(seed)
    stats = Counter()
    ends.sort(key=lambda e: len(e["terminal"]["unknown_cells_and_link_bits"]))
    costs = []
    records = []
    start_options = [anchor]
    if np.max(abs(anchor - scene.q0)) > 1e-5:
        start_options.append(scene.q0)

    @lru_cache(maxsize=8192)
    def lookup(left, right):
        a, b = np.array(left), np.array(right)
        delta = b - a
        length = np.max(abs(delta))
        m = margin
        if creep and length:
            unit = delta / length
            gain = np.abs(unit) @ c.lever.T
            spatial = length / max(2, int(np.ceil(np.linalg.norm(delta) / 0.01)))
            try:
                values = np.r_[
                    0.0,
                    [
                        projected.at_speed(l, g * creep).r_m
                        for l, g in zip(scene.links, gain[1:])
                    ],
                ]
            except ValueError:
                return None
            radius = values + 0.5 * spatial * gain + 0.02 * creep * gain
            m = np.column_stack([radius, radius + c.old])
        test = edge(c, m, a, b, 0.012)
        u, o = test.blocked(state)
        if test.issues or len(o):
            # A coarse material displacement bound can bridge tight self clearance even
            # with no overlap. Check point witnesses first, then reduce the interval.
            sample = a + np.linspace(
                0.0, 1.0, max(3, int(np.ceil(np.max(abs(b - a)) / 0.035)) + 1)
            )[:, None] * (b - a)
            pts = c.collect(sample, [m] * len(sample), np.zeros((len(sample), 8)))
            if not pts.issues and not len(pts.blocked(state)[1]):
                for resolution in (0.003, 0.001):
                    test = edge(c, m, a, b, resolution)
                    u, o = test.blocked(state)
                    if not test.issues and not len(o):
                        break
        if test.issues or len(o):
            stats[(test.issues or ("known_occupied",))[0]] += 1
            return None
        return frozenset(u.tolist())

    def gaps(a, b):
        left, right = tuple(a), tuple(b)
        return lookup(*sorted((left, right)))

    def check(a, b):
        return "physical_or_occupied" if gaps(a, b) is None else None

    def cost(path):
        cells = set()
        dist = 0.0
        for a, b in zip(path, path[1:]):
            u = gaps(a, b)
            if u is None:
                return None
            cells.update(u)
            dist += np.linalg.norm(np.array(b) - a)
        return (len(cells), float(dist)), cells

    for e in ends if all_ends else ends[: min(16, len(ends))]:
        b = np.array(e["q"])
        term = set(x[0] for x in e["terminal"]["unknown_cells_and_link_bits"])
        for a in start_options:

            def sample(i, trees):
                if i % 8 == 0:
                    return b if i % 2 == 0 else a
                if i % 7 < 5:
                    frac = rng.random()
                    return np.clip(
                        (1 - frac) * a
                        + frac * b
                        + rng.normal(0, rng.choice([0.22, 0.50, 1.0]), 7),
                        scene.cert.lower,
                        scene.cert.upper,
                    )
                return rng.uniform(scene.cert.lower, scene.cert.upper)

            path, report = connect(
                a, b, check, sample, limit=iterations, extension=0.25
            )
            record = dict(ik=e["ik"], start=a.tolist(), report=report)
            if path is not None:
                if np.max(abs(a - anchor)) > 1e-6:
                    path = [anchor] + path
                initial = cost(path)
                if initial is None:
                    record["reason"] = "approach_from_anchor_not_physical"
                else:
                    # Greedily replace subpaths only when cardinality of the entire union does not rise.
                    path = [np.array(x) for x in path]
                    upper, cells = initial
                    for stride in (50, 24, 12, 6, 3, 2):
                        j = 0
                        while j + 2 < len(path):
                            k = min(len(path) - 1, j + stride)
                            alt = path[: j + 1] + path[k:]
                            cc = cost(alt)
                            if cc is not None and cc[0] < upper:
                                path, upper, cells = alt, cc[0], cc[1]
                            else:
                                j += 1
                    row = dict(
                        ik=e["ik"],
                        route="bounded_rrt_connect",
                        terminal=sorted(term),
                        approach=sorted(cells),
                        approach_excluding_terminal=sorted(cells - term),
                        union=sorted(term | cells),
                        vertices=[x.tolist() for x in path],
                        joint_length=upper[1],
                    )
                    costs.append(((len(row["union"]), len(term), upper[1]), row))
                    record.update(
                        valid_path=row,
                        initial_length=initial[0][1],
                        initial_unknowns=initial[0][0],
                    )
            records.append(record)
        if not all_ends and costs and len(records) >= 8:
            break
    if base["winner"] and not creep:
        w = base["winner"]
        costs.append(((len(w["union"]), len(w["terminal"]), w["joint_length"]), w))
    best = min(costs, key=lambda e: e[0])[1] if costs else None
    out = dict(
        static_union_sha256=sha(directory / "static_union.json"),
        seed=seed,
        iterations_per_tree_pair=iterations,
        explored_all_admissible_goal_branches=all_ends,
        geometric_rejections=dict(stats),
        num_eligible_goal_IK=len(ends),
        unique_edges=lookup.cache_info().misses,
        attempts=records,
        winner=best,
    )
    out["construction_joint_vcap_rad_s"] = creep
    save_json(directory / ("rrt_motion_union.json" if creep else "rrt_union.json"), out)
    print(
        scene.scene,
        len(records),
        None
        if best is None
        else [
            best["ik"],
            len(best["union"]),
            len(best["terminal"]),
            len(best["vertices"]),
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--kind", default="g2")
    p.add_argument("--iterations", type=int, default=320)
    p.add_argument("--seed", type=int, default=6191942)
    p.add_argument("--creep", type=float, default=0.0)
    p.add_argument("--all-ends", action="store_true")
    a = p.parse_args()
    search(
        Scene(a.workspace, a.scene),
        a.directory,
        a.table,
        a.kind,
        a.iterations,
        a.seed,
        a.creep,
        a.all_ends,
    )
