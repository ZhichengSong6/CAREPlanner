"""Try earlier real-clock writes by cutting the physically verified observer corridor at its true exposure pose."""

import argparse
from collections import Counter
import gzip, json
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_route_replay import initial_last_seen
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from i4_goal_observations import audit_evidence_timing, native_pose
from i4_replay_profile import Curve
from j2_time_search import TimeSearch
from j3_route_search import compressed
from j4_causal_exploration import advance_native
from oracle_exploration import STUDY, read


def shortest(nodes, search):
    paths = [(0.0, [nodes[0]])]
    for j in range(1, len(nodes)):
        best = (np.inf, None)
        for i, (t, path) in enumerate(paths):
            if path is None:
                continue
            travel = search.time_path([nodes[i], nodes[j]])
            if t + travel < best[0]:
                best = (t + travel, path + [nodes[j]])
        paths.append(best)
    return paths[-1]


def run(root, seed, cell):
    d = root / STUDY / "612_round10"
    p = d / "j4/baseline"
    dst = p / "earlier_gap_observation"
    dst.mkdir(exist_ok=True)
    source = p / ("active_" + str(seed))
    guide = read(source / "result.json")["best"]
    s = Scene(root, "baseline")
    s.load_source_clock("c617g2empty1retry1")
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        gr = z["state"]
        start = z["q_start"]
    model = d.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    au = ProfileAudit(s, model, "g2")
    path = []
    target = None
    optical = None
    for step in guide["steps"]:
        with gzip.open(source / step["curve"], "rt") as f:
            tr = json.load(f)
        ev = next(
            (
                r
                for r in step["packet_receipts"]["fused_packets_with_state_changes"]
                if cell in r["free"]
            ),
            None,
        )
        if ev:
            curve = Curve(tr)
            t = ev["physical_s"] - step["start_s"]
            target = curve.sample(np.array([t]))[0][0]
            ix = int(np.searchsorted(curve.offset[1:], t))
            edge = tr["segments"][ix]["edge"]
            path += tr["vertices"][: edge + 1] + [target.tolist()]
            optical = ev
            break
        path += tr["vertices"]
    if target is None:
        raise ValueError("Missing unmodified raw-source forward map write")
    path = [
        np.asarray(q)
        for i, q in enumerate(path)
        if i == 0 or np.max(abs(np.asarray(q) - path[i - 1])) > 1e-7
    ]
    ts = TimeSearch(au, gr, seed=seed)
    r = au.c.rest(target, au.hold)
    rng = np.random.default_rng(seed)
    scores = []
    poses = np.vstack(
        [
            target,
            target
            + rng.normal(size=(500, 7))
            * rng.choice([0.004, 0.015, 0.04, 0.10, 0.2], size=(500, 1)),
        ]
    )
    for q in poses:
        if au.c.rest(q, au.hold).allowed(gr) and native_pose(s, q)[cell] == 1:
            scores.append(q)
    checked = Counter()
    best = None
    fixed = np.zeros(len(gr), bool)
    fixed[cell] = True
    age = initial_last_seen(s)

    def offer(verts, role):
        nonlocal best
        au.grid(gr)
        t, ps = shortest(verts, ts)
        if ps is None or t > 60.0:
            checked["over_budget_or_uncertifiable"] += 1
            return
        if best and t > best["first_native_free_s"] + 1:
            checked["dominated_estimate"] += 1
            return
        try:
            parts = ts.certify(ps, 60.0)
            new, _, end, changes, op = advance_native(s, parts, 0.0, gr, age, fixed)
            audit_evidence_timing(au, parts, gr, 0.0, changes)
        except ValueError:
            checked["causal_refusal"] += 1
            return
        writes = [
            z for z in op["fused_packets_with_state_changes"] if cell in z["free"]
        ]
        if not writes:
            checked["no_source_write_on_retimed_motion"] += 1
            return
        checked["full_native_positive"] += 1
        first = writes[0]
        row = dict(
            role=role,
            first_native_free_s=first["fused_s"],
            first_event=first,
            curve_duration_s=t,
            eight_head_complete_s=end,
            vertices=[q.tolist() for q in ps],
            prefixes=len(parts),
            evidence=op,
        )
        if best is None or row["first_native_free_s"] < best["first_native_free_s"]:
            best = row
            compressed(
                dst / "curve.json.gz", dict(vertices=row["vertices"], segments=parts)
            )
            np.savez_compressed(dst / "after.npz", state=new, q=ps[-1], t=end)

    offer(path, "clipped_original")
    for q in scores:
        offer(path[:-1] + [q], "perturbed_original")
    for i in range(2):
        tt = TimeSearch(au, gr, seed=seed + i)
        qbest = sorted(scores, key=lambda q: np.max(abs(q - start)))[:24]
        if qbest:
            out = tt.solve(
                start,
                qbest,
                seeds=[path],
                samples=140 + 80 * i,
                neighbors=9,
                smooth_rounds=2,
            )
            if out["vertices"]:
                offer([np.asarray(q) for q in out["vertices"]], "time_costed_roadmap")
    save_json(
        dst / "result.json",
        dict(
            cell=cell,
            source=sha(source / "result.json"),
            raw_original_first_fused_s=optical["fused_s"],
            target_q=target.tolist(),
            original_map_static=r.describe(gr),
            locally_perturbed_and_confirmed_source_view_count=len(scores),
            native_clock_duration_s=s.clock.duration,
            checks=dict(checked),
            best=best,
        ),
    )
    print(checked, best and best["first_native_free_s"], flush=True)


def refine(
    root, seed, cell, guide=None, shared_source=None, explore_optical_pose=False
):
    d = root / STUDY / "612_round10"
    parent = d / "j4/baseline/earlier_gap_observation"
    if shared_source is not None:
        parent = parent.parent
        donor = parent / shared_source
        dst = parent / ("shared_refined_%d_%d" % (cell, seed))
    else:
        donor = parent / ("refined_" + str(guide)) if guide is not None else parent
        dst = parent / ("refined_" + str(seed))
    dst.mkdir(exist_ok=True)
    original = read(donor / "result.json")["best"]
    if not original:
        raise ValueError("No signed source guide for refinement")
    scene = Scene(root, "baseline")
    scene.load_source_clock("c617g2empty1retry1")
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        state = z["state"]
    au = ProfileAudit(
        scene, d.parent / "612_round9/i1/g2_measured_brake_envelope.json", "g2"
    )
    search = TimeSearch(au, state, seed=seed)
    rng = np.random.default_rng(seed)
    source = np.array(original["vertices"])
    assert len(source) >= 2
    t0 = search.time_path(source)
    top = [(t0, source)]
    if shared_source is not None:
        sensor_events = (original.get("effects") or original["evidence"])[
            "fused_packets_with_state_changes"
        ]
        first = next(ev for ev in sensor_events if cell in ev["free"])
        with gzip.open(donor / "curve.json.gz", "rt") as f:
            trajectory = json.load(f)
        curve = Curve(trajectory)
        at = first["physical_s"]
        part = min(
            int(np.searchsorted(curve.offset[1:], at)), len(trajectory["segments"]) - 1
        )
        stop = curve.sample(np.array([at]))[0][0]
        edge = trajectory["segments"][part]["edge"]
        cutpath = np.array(trajectory["vertices"][: edge + 1] + [stop.tolist()])
        alt = [source, cutpath]
        # Reuse a physically navigated elbow corridor with either handedness; each retimed route
        # is still checked on the original map and on actual causal packet updates.
        earlier = read(parent / "earlier_gap_observation/refined_6202503/result.json")[
            "best"
        ]
        for dest in (stop, source[-1]):
            for middle in [np.array(v) for v in earlier["vertices"][1:]]:
                middle[[0, 2, 4, 6]] *= np.sign(middle[2] * dest[2])
                alt.append(np.stack((source[0], middle, dest)))
            # Defer side-joint rotations until after the tight neutral-start corridor, or start them before it.
            for p in (0.55, 0.68, 0.79, 0.87):
                for rate in (0.0, 0.1, 0.3, 0.5, 0.8):
                    mid = rate * dest
                    mid[2] = dest[2] * p
                    for q2 in (-0.045, 0.0, 0.04, 0.07):
                        m = mid.copy()
                        m[1] = q2
                        alt.append(np.stack((source[0], m, dest)))
        # Link 4 and the proximal axes dominate the slow section out of q0. Rotations of
        # downstream wrists can occur concurrently but may invalidate the physical clearance.
        # Enumerate the timing of those rotations independently, and certify any adopted route.
        for dest in (stop, source[-1]):
            for _ in range(220):
                elbow_fraction = rng.uniform(0.66, 0.97)
                mid = source[1].copy()
                mid[2] = dest[2] * elbow_fraction
                mid[1] = rng.uniform(-0.085, 0.055)
                mid[0] = rng.uniform(-0.030, 0.030)
                mid[3] = rng.uniform(-0.055, 0.16)
                mid[4:] = dest[4:] * rng.uniform(-0.08, 1.20, 3)
                alt.append(np.stack((source[0], mid, dest)))
                early = mid.copy()
                early[2] = dest[2] * rng.uniform(0.30, 0.60)
                early[1] = rng.uniform(-0.045, 0.045)
                early[3] = rng.uniform(-0.055, 0.10)
                early[4:] *= rng.uniform(0.1, 0.9)
                alt.append(np.stack((source[0], early, mid, dest)))
        for candidate in alt:
            t = search.time_path(candidate)
            if np.isfinite(t):
                top.append((t, candidate))
        top.sort(key=lambda e: e[0])
        top = top[:8]
    if guide is not None or shared_source is not None:
        smoothed, estimate = search._smooth(list(top[0][1]), 2)
        if np.isfinite(estimate):
            top.append((estimate, np.asarray(smoothed)))
    if explore_optical_pose:
        focus_path = top[0][1]
        viable = []
        for k in range(3000):
            g = focus_path[-1].copy()
            scales = np.array(
                [0.04, 0.045, 0.25, 0.12, 0.40, 0.40, 0.45]
            ) * rng.uniform(0.15, 1.2)
            g += rng.normal(size=7) * scales
            if k % 2 == 0:
                g[2] -= np.sign(g[2]) * abs(rng.normal(0, 0.15))
            if (
                not au.c.rest(g, au.hold).allowed(state)
                or native_pose(scene, g)[cell] != 1
            ):
                continue
            variant = np.vstack((focus_path[:-1], g))
            t = search.time_path(variant)
            if np.isfinite(t):
                viable.append((t, variant))
        top.extend(viable)
        top.sort(key=lambda a: a[0])
        top = top[:8]
    n = 0
    valid = 0
    pw = 0
    focus = np.zeros(len(state), bool)
    focus[cell] = True
    best = None
    done = 0
    causal_errors = Counter()
    age = initial_last_seen(scene)
    for gen in range(5):
        bank = list(top)
        for i in range(144 if guide is not None or shared_source is not None else 72):
            prior = top[int(rng.integers(len(top)))][1].copy()
            changed = rng.uniform() < 0.52
            pos = (
                len(prior) - 1
                if changed or len(prior) == 2
                else int(rng.integers(1, len(prior) - 1))
            )
            width = rng.choice([0.06, 0.12, 0.22, 0.4, 0.7, 1.1]) * 0.7**gen
            scales = np.array([0.05, 0.023, 0.22, 0.065, 0.11, 0.045, 0.10])
            if explore_optical_pose and changed:
                scales = np.array([0.05, 0.035, 0.30, 0.10, 0.26, 0.36, 0.29])
            prior[pos] += rng.normal(size=7) * width * scales
            if not au.c.rest(prior[pos], au.hold).allowed(state):
                continue
            if changed and native_pose(scene, prior[-1])[cell] != 1:
                continue
            pw += 1
            au.grid(state)
            cost = search.time_path(prior)
            n += 1
            if np.isfinite(cost):
                valid += 1
                bank.append((cost, prior))
        bank.sort(key=lambda x: x[0])
        top = []
        for cost, p in bank:
            if all(p.shape != v.shape or np.max(abs(p - v)) > 0.0025 for _, v in top):
                top.append((cost, p))
            if len(top) >= 6:
                break
        for cost, p in top[:2]:
            try:
                parts = search.certify(p, 60.0)
                new, _, end, tr, op = advance_native(
                    scene, parts, 0.0, state, age, focus
                )
                audit_evidence_timing(au, parts, state, 0.0, tr)
            except ValueError as e:
                causal_errors[str(e).split(":")[0]] += 1
                continue
            writes = [
                v for v in op["fused_packets_with_state_changes"] if cell in v["free"]
            ]
            if not writes:
                continue
            done += 1
            first = writes[0]
            if best is None or first["fused_s"] < best["first_native_free_s"]:
                best = dict(
                    first_native_free_s=first["fused_s"],
                    first_event=first,
                    source_clock_cycled=bool(first["source_clock_cycle"]),
                    curve_duration_s=cost,
                    eight_head_complete_s=end,
                    vertices=p.tolist(),
                    prefixes=len(parts),
                    evidence=op,
                )
                compressed(
                    dst / "curve.json.gz", dict(vertices=p.tolist(), segments=parts)
                )
                np.savez_compressed(dst / "after.npz", state=new, q=p[-1], t=end)
        save_json(
            dst / "result.json",
            dict(
                seed=seed,
                cell=cell,
                initial_trajectory_sha256=sha(donor / "curve.json.gz"),
                native_map_sha256=sha(d / "j3/baseline/B3/map.npz"),
                explore_optical_pose=explore_optical_pose,
                nominal_evaluated=n,
                static_and_optical_candidates=pw,
                finite_geometry_routes=valid,
                full_passes=done,
                verified_failures=dict(causal_errors),
                completed_generations=gen + 1,
                best=best,
            ),
        )
        print(seed, gen, top[0][0], best and best["first_native_free_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--seed", default=6202497, type=int)
    p.add_argument("--cell", default=15352, type=int)
    p.add_argument("--refine", action="store_true")
    p.add_argument("--explore-optical-pose", action="store_true")
    p.add_argument("--guide", type=int)
    p.add_argument(
        "--shared-source",
        help="Existing fully replayed shared observer folder under J4/baseline",
    )
    a = p.parse_args()
    if a.refine:
        refine(
            a.workspace,
            a.seed,
            a.cell,
            a.guide,
            a.shared_source,
            a.explore_optical_pose,
        )
    else:
        run(a.workspace, a.seed, a.cell)
