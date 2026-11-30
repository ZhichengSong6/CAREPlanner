"""Use continuous link2 separator sections to tighten the optimistic 17-cell reachability bound."""

import argparse
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from j4_support_closure import fixed_point, restore_mat
from oracle_exploration import STUDY, read


def bound(folder):
    base = folder / "closure"
    relaxed = read(base / "result.json")
    results = {}
    poses = []
    deps = []
    writes = []
    unique = set()
    for key in relaxed["sources"]:
        f = base / (key + ".npz")
        if sha(f) != relaxed["sources"][key]["source"]:
            raise ValueError("Changed closure input")
        with np.load(f) as z:
            d = restore_mat(z["prereq_index"], z["prereq"])
            w = restore_mat(z["free_index"], z["free"])
            for q, req, free in zip(z["q"], d, w):
                k = tuple(q.round(8))
                if k in unique:
                    continue
                unique.add(k)
                poses.append(q)
                deps.append(req)
                writes.append(free)
    qs = np.asarray(poses)
    for label, info in relaxed["variants"].items():
        name = "derivations_" + label
        source = base / (name + ".npz")
        gridsha = sha(source)
        pos = read(folder / ("yaw_positive_" + name + ".json"))
        neg = read(folder / ("yaw_barrier_" + name + ".json"))
        if pos["map_sha256"] != gridsha or neg["map_sha256"] != gridsha:
            raise ValueError("Changed independent separator map")
        lower = max(
            row["q1_barrier_rad"]
            for row in neg["tested_yaws"]
            if row["proved_full_joint2"] and row["q1_barrier_rad"] < 0
        )
        upper = min(
            row["q1_barrier_rad"]
            for row in pos["tested_yaws"]
            if row["proved_full_joint2"] and row["q1_barrier_rad"] > 0
        )
        ok = (qs[:, 0] > lower) & (qs[:, 0] < upper)
        ix = np.flatnonzero(ok)
        with np.load(source) as z:
            start = z["indices"][:, 0] == 0
        state, layer, _, supported, hist = fixed_point(
            start,
            [deps[i] for i in ix],
            [writes[i] for i in ix],
            np.linalg.norm(qs[ix], axis=1),
        )
        eligible = ix[supported]
        counts = {}
        cells = sorted(map(int, info["per_cell"]))
        by = {k: [] for k in cells}
        for i in eligible:
            for k in np.intersect1d(writes[i], cells, assume_unique=True):
                by[k].append(int(i))
        for k in cells:
            src = by[k]
            counts[k] = dict(
                in_positive_closure=bool(state[k]),
                newly_free_level=int(layer[k]),
                signed_start_to_pose_not_assumed=True,
                pose_count_with_satisfied_prerequisites=len(src),
                examples=[
                    dict(q=qs[i].tolist(), requires=deps[i].tolist())
                    for i in sorted(
                        src, key=lambda i: (len(deps[i]), np.linalg.norm(qs[i]))
                    )[:3]
                ],
            )
        primary = info["originally_shared_unknown"]
        before_counts = {
            k: info["per_cell"][str(k)]["optimistically_applicable_providers"]
            for k in primary
        }
        results[label] = dict(
            unrestricted_sha256=gridsha,
            bounding_yaw_interval_rad=[lower, upper],
            physical_poses_within_yaw_interval=len(ix),
            applicable_after_filter=len(eligible),
            possible_free_cells=int(state.sum()),
            layers=hist,
            unrestricted_eligible_provider_counts=before_counts,
            unproducible_shared=[k for k in primary if not state[k]],
            potential_shared=[k for k in primary if state[k]],
            counts=counts,
            source_upper_sha256=sha(folder / ("yaw_positive_" + name + ".json")),
            source_lower_sha256=sha(folder / ("yaw_barrier_" + name + ".json")),
        )
    doc = dict(
        total_distinct_pose_count=len(qs),
        unrestricted_result_sha256=sha(base / "result.json"),
        variants=results,
        interpretation="The continuous link2 bounds were proved on the optimistic all-reachable-view map. Every causal known-free set made solely by this finite observer bank is a subset, so every reachable observer must remain strictly between the two blocked yaw sections. The restricted fixed point still teleports anywhere in that interval and disregards timing, future OCC and other moving links.",
    )
    save_json(base / "yaw_reachable.json", doc)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    a = p.parse_args()
    v = bound(a.workspace / STUDY / "612_round10/j4/baseline")
    print(
        [
            (k, r["potential_shared"], r["bounding_yaw_interval_rad"])
            for k, r in v["variants"].items()
        ]
    )
