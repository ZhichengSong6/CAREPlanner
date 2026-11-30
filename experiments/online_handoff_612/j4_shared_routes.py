"""Target originally shared prerequisite cells on I2-audited motions from the original known map."""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_route_replay import initial_last_seen
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from i4_goal_observations import native_pose, audit_evidence_timing
from j2_time_search import TimeSearch
from j3_route_search import compressed
from j4_causal_exploration import advance_native
from oracle_exploration import STUDY, read


def sources(folder, targets):
    collected = {}
    for fn in sorted(
        list(folder.glob("generic_*.npz")) + list(folder.glob("directed.npz"))
    ):
        with np.load(fn) as z:
            qi = z["q"]
            inds = z["free_index"]
            data = z["free"]
            empty = np.diff(z["prereq_index"]) == 0
            # Each element of the original flat write list belongs to exactly one camera pose.
            owner = np.searchsorted(
                inds[1:], np.flatnonzero(np.isin(data, targets)), side="right"
            )
            for i in np.unique(owner[empty[owner]]):
                q = qi[i]
                collected[tuple(q.round(8))] = q
    return np.stack(list(collected.values()))


def optimize(root, seed, common, count):
    d = root / STUDY / "612_round10"
    p = d / "j4/baseline"
    dst = p / ("shared_" + str(seed))
    dst.mkdir(exist_ok=True)
    s = Scene(root, "baseline")
    s.load_source_clock("c617g2empty1retry1")
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        state = z["state"]
        q0 = z["q_start"]
    model = d.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    au = ProfileAudit(s, model, "g2")
    au.grid(state)
    rng = np.random.default_rng(seed)
    target = np.array(common, int)
    seed_q = sources(p / "closure", target)
    comfortable = seed_q[abs(seed_q[:, 0]) < 0.26]
    if not len(comfortable):
        raise ValueError("No optically valid start-region observer seeds")
    actual = read(p / "earlier_gap_observation/refined_6202503/result.json")["best"]
    landmarks = [np.array(v) for v in actual["vertices"][1:]]
    for v in landmarks.copy():
        a = v.copy()
        a[[0, 2, 4, 6]] *= -1
        landmarks.append(a)
    found = {}
    tried = Counter()
    all_rows = []
    reference = np.array([au.table.at_speed(l, 0.001).r_m for l in s.links])

    def add(q, lab):
        k = tuple(q.round(8))
        if k in found:
            return
        rq = au.c.rest(q, au.hold)
        if not rq.allowed(state):
            return
        grid = native_pose(s, q)
        write = target[grid[target] == 1]
        if not len(write):
            return
        found[k] = (q, lab, write.tolist())

    for q in comfortable:
        add(q, "fixed_closure")
    outseed = comfortable
    for gen in range(3):
        draws = outseed[rng.integers(len(outseed), size=count // 3)].copy()
        draws += (
            rng.normal(size=draws.shape)
            * rng.choice([0.05, 0.14, 0.35, 0.7, 1.1], size=(len(draws), 1))
            * np.array([0.13, 0.045, 0.38, 0.16, 0.55, 0.32, 0.22])
        )
        draws[:, 2] *= rng.uniform(0.79, 1.01, len(draws))
        for q in np.clip(draws, s.cert.lower, s.cert.upper):
            add(q, "optical_and_known_map_perturbation")
        a = np.array([v[0] for v in found.values()])
        gaps = np.vstack([au.distances(a[i : i + 160]) for i in range(0, len(a), 160)])
        spare = np.min(gaps - reference, axis=1)
        order = np.argsort(
            abs(a[:, 2]) - 0.9 * spare / 0.015 - 1.2 * np.minimum(spare, 0) / 0.003
        )
        outseed = a[order[: min(64, len(a))]]
    coords = np.array([v[0] for v in found.values()])
    info = list(found.values())
    au.grid(state)
    distances = np.vstack(
        [au.distances(coords[i : i + 160]) for i in range(0, len(coords), 160)]
    )
    slack = np.min(distances - reference, axis=1)
    mag = abs(coords[:, 2])
    choices = []
    for n, order in enumerate(
        (
            np.argsort(mag),
            np.argsort(-slack),
            np.argsort(mag - 10 * np.minimum(slack, 0.03)),
            np.argsort(mag - 0.9 * slack / 0.015),
        )
    ):
        for ix in order:
            if all(np.max(abs(coords[ix] - coords[k])) > 0.075 for k in choices):
                choices.append(int(ix))
            if len(choices) >= (n + 1) * 35:
                break
    pts = TimeSearch(au, state, seed=seed)
    top = []
    for direction in [-1, 1]:
        for a in (0.65, 1.0, 1.35, 1.7, 2.0):
            for j2, j4 in [
                (0.0, 0.0),
                (0.025, 0.04),
                (0.045, 0.085),
                (0.055, 0.15),
                (-0.035, 0.095),
            ]:
                mid = q0.copy()
                mid[1] = j2
                mid[2] = direction * a
                mid[3] = j4
                landmarks.append(mid)
    # Shortest over direct routes, proven faster prefixes and structured yaw/bend waypoints.
    basecost = [pts.time_path([q0, m]) for m in landmarks]
    for ix in choices:
        q = coords[ix]
        variants = [(pts.time_path([q0, q]), [q0, q])]
        for i, mid in enumerate(landmarks):
            if not np.isfinite(basecost[i]) or basecost[i] > 58.0 or mid[2] * q[2] < 0:
                continue
            cost = basecost[i] + pts.time_path([mid, q])
            variants.append((cost, [q0, mid, q]))
        value, path = min(variants, key=lambda z: z[0])
        all_rows.append(
            dict(
                q=q.tolist(),
                writes=info[ix][2],
                source=info[ix][1],
                spare_m=float(slack[ix]),
                best_s=float(value) if np.isfinite(value) else None,
            )
        )
        if value < 65.0:
            top.append((value, path, ix))
    top.sort(key=lambda r: r[0])
    best = None
    age = initial_last_seen(s)
    focus = np.zeros(len(state), bool)
    focus[target] = True
    for value, path, ix in top[:16]:
        try:
            au.grid(state)
            segments = pts.certify(path, 60.0)
            after, _, end, tr, opt = advance_native(s, segments, 0.0, state, age, focus)
            audit_evidence_timing(au, segments, state, 0.0, tr)
        except ValueError:
            tried["causal_or_fallback_refusal"] += 1
            continue
        times = [
            (ev["fused_s"], set(ev["free"]) & set(common), ev)
            for ev in opt["fused_packets_with_state_changes"]
            if set(ev["free"]) & set(common)
        ]
        if not times:
            tried["no_source_write"] += 1
            continue
        tried["certified_with_optical_evidence"] += 1
        count_real = len(
            set.intersection(
                set(common),
                set(
                    i for _, ks, e in times if e["source_clock_cycle"] == 0 for i in ks
                ),
            )
        )
        score = (-count_real, min(t for t, ks, e in times), end)
        if best is None or score < tuple(best["score"]):
            best = dict(
                score=score,
                q=path[-1].tolist(),
                vertices=[v.tolist() for v in path],
                prefixes=len(segments),
                physical_source_seconds=s.clock.duration,
                first_time_by_cell={
                    k: next((t for t, ks, e in times if k in ks), None) for k in common
                },
                route_time_s=value,
                eight_head_final_s=end,
                confirmed_targets=target[after[target] == 1].tolist(),
                effects=opt,
            )
            compressed(
                dst / "curve.json.gz",
                dict(vertices=best["vertices"], segments=segments),
            )
            np.savez_compressed(dst / "after.npz", state=after, q=path[-1], t=end)
    save_json(
        dst / "result.json",
        dict(
            seed=seed,
            targets=common,
            start_clock_sha256=sha(s.clock_path),
            start_map_sha256=sha(d / "j3/baseline/B3/map.npz"),
            originally_eligible=len(seed_q),
            original_q1_near_start=len(comfortable),
            total_unique_perturbed_writers=len(found),
            timed_poses=len(choices),
            finite_under_65=len(top),
            test_counts=dict(tried),
            edge_counts=dict(pts.stats),
            checks=all_rows,
            best=best,
        ),
    )
    print(
        seed,
        len(found),
        len(choices),
        len(top),
        best and [best["score"], best["first_time_by_cell"]],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--seed", type=int, default=6202550)
    p.add_argument("--count", type=int, default=18000)
    p.add_argument("--targets", nargs="+", type=int, default=[14408, 14409])
    a = p.parse_args()
    optimize(a.workspace, a.seed, a.targets, a.count)
