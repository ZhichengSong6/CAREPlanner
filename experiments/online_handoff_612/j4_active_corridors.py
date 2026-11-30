"""Observe from reachable intermediate points of a support corridor and replan on the causal updated map."""

import argparse
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_route_replay import initial_last_seen
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from i4_goal_observations import native_pose, audit_evidence_timing
from j2_time_search import TimeSearch, lower_time
from j3_route_search import compressed, key
from j4_causal_exploration import advance_native, state_id
from j4_observer_corridors import layers
from oracle_exploration import STUDY, read


def partial(au, gr, start, goal, rng, seed, wall, focus):
    t = TimeSearch(au, gr, seed=seed)
    levels = layers(au, gr, start, goal, rng, div=8, draw=180)
    prev = [(0.0, [start])]
    choices = []
    depth = []
    for layer in levels:
        nex = []
        for q in layer:
            for old, verts in sorted(
                prev, key=lambda s: s[0] + lower_time(s[1][-1], q, 0.46)
            )[:4]:
                if old + lower_time(verts[-1], q, 0.46) > wall:
                    continue
                z = t.time_path([verts[-1], q])
                if old + z < wall:
                    nex.append((old + z, verts + [q]))
                    break
        short = sorted(nex, key=lambda s: s[0] + lower_time(s[1][-1], goal, 0.46))
        prev = short[:9]
        depth.append(len(nex))
        for d, vs in short:
            pose = vs[-1]
            im = native_pose(au.scene, pose)
            new = np.flatnonzero((gr == 0) & (im == 1) & focus)
            gain = int(np.sum((gr == 0) & (im == 1)))
            progress = np.max(abs(start - goal)) - np.max(abs(pose - goal))
            if progress > 0.018 or len(new):
                choices.append(
                    ((-len(new), -progress + 0.002 * d - 0.00035 * gain, d), vs)
                )
        if not prev:
            break
    choices.sort(key=lambda x: x[0])
    return choices[:8], depth, dict(t.stats)


def run(root, seed, count):
    d = root / STUDY / "612_round10"
    p = d / "j4/baseline"
    dst = p / ("active_" + str(seed))
    dst.mkdir(exist_ok=True)
    scene = Scene(root, "baseline")
    scene.load_source_clock("c617g2empty1retry1")
    model = d.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    au = ProfileAudit(scene, model, "g2")
    with np.load(d / "j3/baseline/B3/map.npz") as f:
        state, q0 = f["state"], f["q_start"]
    ages = initial_last_seen(scene)
    rng = np.random.default_rng(seed)
    rows = [
        v
        for f in sorted(p.glob("support_*.json"))
        for v in read(f)["best"]
        if au.c.rest(np.asarray(v["q"]), au.hold).allowed(state)
    ]
    union = set(i for r in rows for i in r["writes"])
    focus = np.zeros(len(state), bool)
    focus[list(union)] = True
    common = set(i for r in rows for i in r["shared_writer_prerequisites"])
    sel = []
    for n, crit in enumerate(
        (
            lambda r: np.linalg.norm(r["q"]),
            lambda r: -r["score"],
            lambda r: max(abs(x) for x in r["q"]) - 0.02 * r["score"],
        )
    ):
        for r in sorted(rows, key=crit):
            if all(np.linalg.norm(np.array(r["q"]) - v["q"]) > 0.2 for v in sel):
                sel.append(r)
            if len(sel) >= (n + 1) * int(np.ceil(count / 3)):
                break
    snapshots = []
    best = None
    best_score = None
    for i, r in enumerate(sel[:count]):
        target = np.array(r["q"])
        q, gr, age, t = q0, state, ages, 0.0
        steps = []
        attempts = []
        for stage in range(4):
            if t > 58.0:
                break
            au.grid(gr)
            choices, levels, stats = partial(
                au, gr, q, target, rng, seed, min(60.0 - t, 38.0), focus
            )
            attempt = dict(level_size=levels, graph=stats, causal_cert_failures=[])
            attempts.append(attempt)
            took = False
            for tie, vs in choices:
                try:
                    pts = TimeSearch(au, gr, seed=seed).certify(vs, 60.0 - t)
                    new, latest, end, tr, op = advance_native(
                        scene, pts, t, gr, age, focus
                    )
                    if end > 60.0:
                        continue
                    audit_evidence_timing(au, pts, gr, t, tr)
                except ValueError as e:
                    attempt["causal_cert_failures"].append(str(e))
                    continue
                gained = np.flatnonzero(focus & (gr == 0) & (new == 1)).tolist()
                union_free = np.flatnonzero(focus & (state == 0) & (new == 1)).tolist()
                curve = key(vs) + ".json.gz"
                compressed(
                    dst / curve, dict(vertices=np.array(vs).tolist(), segments=pts)
                )
                steps.append(
                    dict(
                        start_s=t,
                        end_s=end,
                        curve=curve,
                        contract_sha256=au.library_sha,
                        q_start=q.tolist(),
                        q_end=vs[-1].tolist(),
                        source_grid=state_id(gr),
                        updated_grid=state_id(new),
                        relevant_new_free=gained,
                        relevant_from_q0=union_free,
                        reached_target_q=bool(max(abs(vs[-1] - target)) < 1e-6),
                        newly_confirmed_free=int(np.sum((gr == 0) & (new == 1))),
                        packet_receipts=op,
                    )
                )
                score = (
                    len(common.intersection(union_free)),
                    len(union_free),
                    -np.max(abs(vs[-1] - target)),
                    -end,
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best = dict(
                        trial=i,
                        target=r,
                        steps=steps.copy(),
                        relevant_freed=union_free,
                        covered_common=sorted(common.intersection(union_free)),
                        end_s=end,
                    )
                    np.savez_compressed(
                        dst / "best_map.npz", state=new, q=vs[-1], t=end
                    )
                q, gr, age, t = vs[-1], new, latest, end
                took = True
                break
            if not took or np.max(abs(q - target)) < 1e-6:
                break
        snapshots.append(dict(target=r, steps=steps, attempts=attempts))
        compressed(dst / "all_routes.json.gz", snapshots)
        save_json(
            dst / "result.json",
            dict(
                seed=seed,
                trials_complete=len(snapshots),
                trials_requested=count,
                source_native_map=sha(d / "j3/baseline/B3/map.npz"),
                native_library_sha256=au.library_sha,
                source_clock_sha256=sha(scene.clock_path),
                best=best,
            ),
        )
        print(seed, i, len(steps), t, (best or {}).get("relevant_freed"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--seed", type=int, default=6202497)
    p.add_argument("--count", type=int, default=15)
    a = p.parse_args()
    run(a.workspace, a.seed, a.count)
