"""Look for time-certified routes through narrow regions leading to empty-scene prerequisite observers."""

import argparse
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_route_replay import initial_last_seen
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from i4_goal_observations import audit_evidence_timing
from j2_time_search import TimeSearch, lower_time
from j3_route_search import compressed, key
from j4_causal_exploration import advance_native
from oracle_exploration import STUDY, read


def layers(au, state, start, goal, rng, div=6, draw=140):
    path = []
    low, high = au.scene.cert.lower, au.scene.cert.upper
    norm = np.array([0.24, 0.065, 0.4, 0.12, 0.5, 0.32, 0.32])
    rs = np.array([au.table.at_speed(l, 0.001).r_m for l in au.scene.links])
    for a in np.arange(1, div) / div:
        centre = start + a * (goal - start)
        draws = np.repeat(centre[None], draw, axis=0)
        draws[1:] += (
            rng.normal(size=(draw - 1, 7))
            * rng.choice([0.16, 0.42, 0.85, 1.8], size=(draw - 1, 1))
            * norm
        )
        # Yaw/roll can be moved at constant bend, then move the elbow in separate edges.
        for i in range(1, 12):
            draws[i] = centre.copy()
            for j in (0, 1, 3, 4, 5, 6):
                if rng.uniform() < 0.65:
                    draws[i, j] = rng.choice([start[j], goal[j]])
        draws = np.clip(draws, low, high)
        ds = au.distances(draws)
        score = np.min(ds - rs, axis=1)
        indices = np.unique(
            np.r_[
                np.argsort(-score)[:32],
                np.argsort(np.max(abs(draws - centre), axis=1))[:8],
            ]
        )
        selected = []
        for i in sorted(
            indices.tolist(), key=lambda i: (-score[i], np.max(abs(draws[i] - centre)))
        ):
            p = draws[i]
            rq = au.c.rest(p, au.hold)
            if rq.allowed(state) and all(
                np.max(abs(p - ss)) > 0.008 for ss in selected
            ):
                selected.append(p)
            if len(selected) >= 12:
                break
        path.append(selected)
    return path + [[goal]]


def beam_path(au, state, start, goal, rng, seed):
    ts = TimeSearch(au, state, seed=seed)
    layers_ = layers(au, state, start, goal, rng)
    prev = [(0.0, [start])]
    progress = []
    for layer in layers_:
        nex = []
        for q in layer:
            ordered = sorted(prev, key=lambda w: w[0] + lower_time(w[1][-1], q, 0.46))
            top = None
            for old, trail in ordered[:5]:
                lower = old + lower_time(trail[-1], q, 0.46)
                if lower > 60.0 or (top and lower >= top[0]):
                    continue
                cost = ts.time_path([trail[-1], q])
                if (
                    np.isfinite(cost)
                    and old + cost <= 60.0
                    and (not top or old + cost < top[0])
                ):
                    top = (old + cost, trail + [q])
            if top:
                nex.append(top)
        nex.sort(key=lambda x: x[0] + lower_time(x[1][-1], goal, 0.46))
        prev = nex[:10]
        progress.append(
            dict(
                sampled=len(layer),
                connected=len(nex),
                nearest_dist_rad=min(
                    (max(abs(x[1][-1] - goal)) for x in prev), default=None
                ),
            )
        )
        if not prev:
            break
    return (
        (prev[0] if prev and len(progress) == len(layers_) else None),
        progress,
        dict(ts.stats),
    )


def run(root, seed, cases):
    d = root / STUDY / "612_round10"
    p = d / "j4/baseline"
    dst = p / ("corridors_" + str(seed))
    dst.mkdir(exist_ok=True)
    s = Scene(root, "baseline")
    s.load_source_clock("c617g2empty1retry1")
    model = d.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    au = ProfileAudit(s, model, "g2")
    with np.load(d / "j3/baseline/B3/map.npz") as f:
        state = f["state"]
        q0 = f["q_start"]
    au.grid(state)
    seen = initial_last_seen(s)
    rng = np.random.default_rng(seed)
    rr = [row for f in sorted(p.glob("support_*.json")) for row in read(f)["best"]]
    candidates = []
    for r in rr:
        q = np.array(r["q"])
        required = au.c.rest(q, au.hold)
        if required.allowed(state):
            candidates.append((q, r))
    qs = np.array([q for q, r in candidates])
    ds = au.distances(qs)
    m = np.array([au.table.at_speed(l, 0.001).r_m for l in au.scene.links])
    slack = np.min(ds - m, axis=1)
    norm = np.max(abs(qs - q0), axis=1)
    selected = []
    for rank, keyvals in enumerate(
        (
            norm - 10 * np.minimum(slack, 0.02),
            -slack,
            norm - 0.022 * np.array([r["score"] for q, r in candidates]),
        )
    ):
        for i in np.argsort(keyvals):
            if all(np.linalg.norm(qs[i] - qs[j]) > 0.14 for j in selected):
                selected.append(int(i))
            # At least a third of work remains available to the other two priorities.
            if len(selected) >= (
                len(keyvals) if cases == 0 else (rank + 1) * int(np.ceil(cases / 3.0))
            ):
                break
    checked = []
    best = None
    targets = np.zeros(len(state), bool)
    for r in rr:
        targets[r["writes"]] = True
    for i in selected[:cases]:
        r = candidates[i][1]
        au.grid(state)
        path, levels, why = beam_path(au, state, q0, qs[i], rng, seed)
        row = dict(
            q=qs[i].tolist(),
            projected_new=r["writes"],
            moving_first_margin_spare_m=float(slack[i]),
            layers=levels,
            edge_checks=why,
        )
        if path:
            try:
                t, ps = path
                parts = TimeSearch(au, state, seed=seed).certify(ps, 60.0)
                new, _, end, tr, opt = advance_native(
                    s, parts, 0.0, state, seen, targets
                )
                audit_evidence_timing(au, parts, state, 0.0, tr)
            except ValueError as exc:
                row["rejection"] = str(exc)
            else:
                changed = np.flatnonzero(targets & (state == 0) & (new == 1)).tolist()
                row.update(
                    end_s=end,
                    source_clock_s=s.clock.duration,
                    duration_s=t,
                    new_target_cells=changed,
                    vertices=np.array(ps).tolist(),
                    prefixes=len(parts),
                    curve_id=key(ps),
                    complete_optical=opt,
                )
                if end <= 60 and (
                    best is None
                    or (-len(changed), end)
                    < (-len(best["new_target_cells"]), best["end_s"])
                ):
                    best = row
                    compressed(
                        dst / "curve.json.gz",
                        dict(vertices=row["vertices"], segments=parts),
                    )
                    np.savez_compressed(dst / "after.npz", state=new, q=qs[i], t=end)
        checked.append(row)
        save_json(
            dst / "result.json",
            dict(
                seed=seed,
                source_map_sha256=sha(d / "j3/baseline/B3/map.npz"),
                processed=len(checked),
                planned=cases,
                trials=checked,
                best=best,
            ),
        )
        print(seed, len(checked), len(levels), row.get("end_s"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--seed", type=int, default=6202495)
    p.add_argument("--cases", type=int, default=24)
    a = p.parse_args()
    run(a.workspace, a.seed, a.cases)
