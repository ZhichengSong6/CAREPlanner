"""Finite-view optimistic and causal reachability of the joint prerequisite cells for observing 20623."""

import argparse
from collections import Counter
import gzip, json
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from i4_goal_observations import native_pose
from i4_joint_gap import static_contract
from oracle_exploration import STUDY, read


def csr(rows):
    a = np.array([len(x) for x in rows], np.int64)
    return np.r_[0, np.cumsum(a)], (
        np.concatenate(rows).astype(np.int32) if len(rows) else np.array([], np.int32)
    )


def restore_mat(ind, data):
    return [data[ind[i] : ind[i + 1]] for i in range(len(ind) - 1)]


def chunk(root, seed, count, focused=False, shared=False):
    d = root / STUDY / "612_round10"
    p = d / "j4/baseline"
    out = p / "closure"
    out.mkdir(exist_ok=True)
    s = Scene(root, "baseline")
    c, r = static_contract(
        s, d.parent / "612_round9/i1/g2_measured_brake_envelope.json", "g2"
    )
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        state = z["state"]
        q0 = z["q_start"]
    rng = np.random.default_rng(seed)
    bank = {}
    parents = {}

    def add(q, lab):
        q = np.asarray(q)
        if np.all(q >= s.cert.lower) and np.all(q <= s.cert.upper):
            bank.setdefault(tuple(np.round(q, 8)), (q, lab))

    arch = []
    if shared:
        for f in sorted(p.glob("pixel_gap_*/*/result.json")):
            parents[str(f.relative_to(p))] = sha(f)
            for row in read(f)["proposals"]:
                add(row["q"], "native_pixel_constrained_" + f.parent.name)
        for f in sorted(p.glob("shared*/result.json")):
            doc = read(f)
            parents[str(f.relative_to(p))] = sha(f)
            for row in doc.get("checks", []):
                if isinstance(row, dict) and "q" in row:
                    add(row["q"], "approached_shared_observer")
        for f in sorted(p.glob("shared*/**/*.json.gz")):
            with gzip.open(f, "rt") as h:
                segments = json.load(h).get("segments", [])
            parents[str(f.relative_to(p))] = sha(f)
            for segment in segments[:: max(1, len(segments) // 45)]:
                add(segment["points"][0][1], "shared_observer_approach")
    elif focused:
        for f in sorted((p / "dependency_optics").glob("*/*.json")):
            parents[str(f.relative_to(p))] = sha(f)
            for row in read(f)["reported_diverse_witnesses"]:
                add(row["q"], "directed_" + f.parent.name)
    else:
        for f in sorted(p.glob("radial_*.json")):
            parents[str(f.relative_to(p))] = sha(f)
            for row in read(f)["reported_diverse_witnesses"]:
                add(row["q"], "writer_20623")
                arch.append(row["q"])
        for f in sorted(p.glob("support_*.json")):
            parents[str(f.relative_to(p))] = sha(f)
            for row in read(f)["best"]:
                add(row["q"], "candidate_gap_observer")
                arch.append(row["q"])
        add(q0, "physical_initial")
        prev = d.parent / "612_round9/i4/baseline/g2/native25/views"
        for f in sorted(prev.glob("*.json")):
            if not f.stem.isdigit():
                continue
            for row in read(f)["best_views"]:
                add(row["q"], "old_directed_" + f.stem)
        for f in sorted((s.out / "baseline").glob("*.npz")):
            if f.stem not in (
                "target_views",
                "refined_views",
                "collision_refined_views",
            ):
                continue
            with np.load(f) as z:
                samples = z["q"]
                take = rng.choice(len(samples), min(1000, len(samples)), replace=False)
                for ix in take:
                    add(samples[ix], "archived_optical_bank")
        lo, hi = s.cert.lower, s.cert.upper
        u = rng.uniform(lo, hi, (count, 7))
        n = count // 5
        # The first link yaw and the final wrist rolls often have wide reach even near the native starting pillar.
        width = rng.choice([0.01, 0.035, 0.09, 0.16, 0.35, 0.6], size=(n, 1))
        u[n : 2 * n, 1::2] *= width
        u[2 * n : 3 * n] = q0 + rng.normal(size=(n, 7)) * rng.choice(
            [0.04, 0.12, 0.25, 0.5, 1.25], size=(n, 1)
        )
        a = np.asarray(arch)
        u[3 * n : 4 * n] = a[rng.integers(len(a), size=n)] + rng.normal(
            size=(n, 7)
        ) * rng.choice([0.035, 0.085, 0.22, 0.45], size=(n, 1))
        alpha = rng.random((n, 1))
        u[4 * n : 5 * n] = (
            q0
            + alpha * (a[rng.integers(len(a), size=n)] - q0)
            + rng.normal(size=(n, 7)) * 0.065
        )
        for q in np.clip(u, lo, hi):
            add(q, "global_or_biased_random")
        # Material states sampled along physically certified search paths offer a relaxed transit model as well.
        for f in sorted(p.glob("causal_*/*.json.gz")):
            with gzip.open(f, "rt") as h:
                seg = json.load(h).get("segments")
            if not seg:
                continue
            stride = max(1, len(seg) // 8)
            for z in seg[::stride]:
                add(z["points"][0][1], "previous_signed_transit_pose")
    qs = []
    deps = []
    free = []
    labels = []
    reject = Counter()
    for q, lab in bank.values():
        rq = c.rest(q, r)
        missing, occ = rq.blocked(state)
        if rq.issues:
            reject["physical"] += 1
            continue
        if len(occ):
            reject["initial_occupied"] += 1
            continue
        g = native_pose(s, q)
        w = np.flatnonzero((g == 1) & (state == 0))
        if not len(w):
            reject["no_initial_unknown_FREE_writes"] += 1
            continue
        qs.append(q)
        deps.append(missing.copy())
        free.append(w)
        labels.append(lab)
    u, uu = csr(deps)
    a, aa = csr(free)
    nm = (
        "shared_observers"
        if shared
        else ("directed" if focused else "generic_" + str(seed))
    )
    np.savez_compressed(
        out / (nm + ".npz"),
        q=np.asarray(qs),
        labels=labels,
        prereq_index=u,
        prereq=uu,
        free_index=a,
        free=aa,
    )
    save_json(
        out / (nm + ".json"),
        dict(
            seed=seed,
            focused=focused,
            proposed=len(bank),
            retained=len(qs),
            rejected=dict(reject),
            input_hashes=parents,
            source_map_sha256=sha(d / "j3/baseline/B3/map.npz"),
            csr_sha256=sha(out / (nm + ".npz")),
        ),
    )
    print(nm, len(bank), len(qs), flush=True)


def fixed_point(free, deps, writes, weights):
    current = free.copy()
    used = np.zeros(len(deps), bool)
    first = np.full(len(current), -1, int)
    level = np.where(current, 0, -1)
    layers = []
    for k in range(1, len(deps) + 2):
        applicable = [i for i, u in enumerate(deps) if not used[i] and current[u].all()]
        if not applicable:
            break
        before = current.copy()
        for i in sorted(applicable, key=lambda i: (len(deps[i]), weights[i])):
            cells = writes[i]
            new = cells[~current[cells]]
            current[new] = True
            level[new] = k
            first[new] = i
            used[i] = True
        n = int(np.sum(current & ~before))
        layers.append(dict(layer=k, poses=len(applicable), previously_unknown_gained=n))
        if not n:
            break
    return current, level, first, used, layers


def solve(root):
    d = root / STUDY / "612_round10"
    p = d / "j4/baseline"
    out = p / "closure"
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        native = z["state"]
        q0 = z["q_start"]
    qs = []
    ds = []
    ws = []
    labels = []
    keys = {}
    sourcefiles = {}
    frozen = native == 1
    relaxed = frozen.copy()
    for f in sorted(
        list(out.glob("generic_*.npz"))
        + list(out.glob("directed.npz"))
        + list(out.glob("shared_observers.npz"))
    ):
        meta = read(f.with_suffix(".json"))
        if meta["csr_sha256"] != sha(f):
            raise ValueError("Certificate input mismatch")
        sourcefiles[f.stem] = dict(
            proposed=meta["proposed"], source=sha(f), retained=meta["retained"]
        )
        with np.load(f) as z:
            dep = restore_mat(z["prereq_index"], z["prereq"])
            w = restore_mat(z["free_index"], z["free"])
            for q, d0, w0, lab in zip(z["q"], dep, w, z["labels"]):
                k = tuple(np.round(q, 8))
                if k not in keys:
                    keys[k] = len(qs)
                    qs.append(q)
                    ds.append(d0)
                    ws.append(w0)
                    labels.append(str(lab))
    # All independently navigated real-clock alternatives can be freely unioned only for this upper bound.
    from_actual = []
    for f in sorted(
        list(p.glob("causal_*/result.json")) + list(p.glob("active_*/result.json"))
    ):
        v = read(f)
        steps = (
            v["best_path"]
            if "best_path" in v
            else (v.get("best") or {}).get("steps", [])
        )
        for st in steps:
            for e in (st.get("optics") or st.get("packet_receipts"))[
                "fused_packets_with_state_changes"
            ]:
                if e["source_clock_cycle"] == 0:
                    relaxed[e["free"]] = True
        from_actual.append(f.parent.name)
    ff = d / "j4/result.json"
    if ff.exists():
        early = read(ff).get("earliest_secondary_evidence")
        if early:
            ef = d / "j4" / early["relative_result"]
            eb = read(ef)["best"]
            for e in eb["evidence"]["fused_packets_with_state_changes"]:
                if not e["source_clock_cycle"]:
                    relaxed[e["free"]] = True
            from_actual.append(early["relative_result"])
    for f in sorted(
        list(p.glob("shared_*/result.json"))
        + list(p.glob("shared_updates/*/result.json"))
    ):
        v = read(f)
        best = v.get("best") or {}
        packets = []
        if "effects" in best or "evidence" in best:
            packets.append(best.get("effects") or best["evidence"])
        packets.extend(step["packet_receipts"] for step in v.get("steps", []))
        if packets:
            for pack in packets:
                for event in pack["fused_packets_with_state_changes"]:
                    if event["source_clock_cycle"] == 0:
                        relaxed[event["free"]] = True
            from_actual.append(str(f.relative_to(p)))
    writers = [
        r
        for f in sorted(p.glob("radial_*.json"))
        for r in read(f)["reported_diverse_witnesses"]
    ]
    distinct = {tuple(np.round(r["q"], 8)): r for r in writers}
    common = sorted(
        set.intersection(*(set(r["required_unknown"]) for r in distinct.values()))
    )
    weights = np.max(abs(np.asarray(qs) - q0), axis=1)
    tracked = common + [20623, 18801, 17974, 18802, 17001, 15311, 17875, 16127]
    res = {}
    for name, start in [
        ("physical_q0_map", frozen),
        ("relaxed_union_of_verified_transits", relaxed),
    ]:
        result, level, first, used, history = fixed_point(start, ds, ws, weights)
        certs = {}

        def witness(cell, ancestors):
            i = int(first[cell])
            if i < 0:
                return None
            if i in ancestors:
                raise ValueError("Causal layers contain a cycle")
            return dict(
                pose=i,
                q=qs[i].tolist(),
                source=labels[i],
                layer=int(level[cell]),
                required=ds[i].tolist(),
                producer_pose_for_each_requirement=[int(first[k]) for k in ds[i]],
                each_requirement_level=level[ds[i]].tolist(),
                expected_native_free_under_initial_map=ws[i].tolist(),
            )

        for cell in tracked:
            providers = [i for i, w in enumerate(ws) if np.any(w == cell)]
            nearest = sorted(
                providers,
                key=lambda i: (np.sum(~result[ds[i]]), len(ds[i]), weights[i]),
            )[:3]
            closed_providers = sorted(
                [i for i in providers if used[i]],
                key=lambda i: (len(ds[i]), weights[i]),
            )
            certs[cell] = dict(
                optically_and_physically_valid_held_providers=len(providers),
                optimistically_applicable_providers=len(closed_providers),
                in_optimistic_closure=bool(result[cell]),
                first_layer=int(level[cell]),
                first_producer=witness(cell, set()),
                best_blocked_or_relaxed_producers=[
                    dict(
                        pose=i,
                        q=qs[i].tolist(),
                        still_required=ds[i][~result[ds[i]]].tolist(),
                        source=labels[i],
                    )
                    for i in nearest
                ],
                best_source_known_providers=[
                    dict(
                        pose=i,
                        q=qs[i].tolist(),
                        source=labels[i],
                        required=ds[i].tolist(),
                    )
                    for i in closed_providers[:5]
                ],
            )
        remaining = [
            (int(np.sum(~result[ds[keys[k]]])), keys[k]) for k in distinct if k in keys
        ]
        needed = sorted(remaining)[0]
        res[name] = dict(
            start_FREE=int(start.sum()),
            end_FREE=int(result.sum()),
            applicable=len(np.flatnonzero(used)),
            layers=history,
            per_cell=certs,
            originally_shared_unknown=common,
            shared_still_unproducible=[k for k in common if not result[k]],
            fewest_remaining_at_any_retained_20623_writer=needed[0],
            best_writer=dict(
                q=qs[needed[1]].tolist(),
                remaining=ds[needed[1]][~result[ds[needed[1]]]].tolist(),
            ),
        )
        tables = np.c_[level, first]
        np.savez_compressed(
            out / ("derivations_" + name + ".npz"), indices=tables, pose=qs
        )
    save_json(
        out / "result.json",
        dict(
            native_map_file_sha256=sha(d / "j3/baseline/B3/map.npz"),
            sources=sourcefiles,
            total_unique_eligible_poses=len(qs),
            initial_physical_writers=len(distinct),
            transit_sources=from_actual,
            variants=res,
            interpretation="Optimistic fixed point for this finite set of exact URDF poses and native25 rays. All eligible positions can be visited instantly from anywhere. Future OCC expirations, new collisions, camera cadence, motion and competition between branches are relaxed. Closure exclusion is a necessary impossibility within this finite observation set, not continuous space.",
        ),
    )
    print(
        len(qs),
        [
            (
                k,
                v["shared_still_unproducible"],
                v["fewest_remaining_at_any_retained_20623_writer"],
            )
            for k, v in res.items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--seed", type=int, default=6202520)
    p.add_argument("--count", type=int, default=20000)
    p.add_argument("--directed", action="store_true")
    p.add_argument("--shared-observers", action="store_true")
    p.add_argument("--solve", action="store_true")
    a = p.parse_args()
    if a.solve:
        solve(a.workspace)
    else:
        chunk(a.workspace, a.seed, a.count, a.directed, a.shared_observers)
