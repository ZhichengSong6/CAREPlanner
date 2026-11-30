"""Try distinct certified approaches to directly targeted prerequisite observers from the native start."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_route_replay import initial_last_seen
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from i4_goal_observations import audit_evidence_timing
from j2_time_search import TimeSearch
from j3_route_search import compressed, key
from j4_causal_exploration import advance_native, state_id
from oracle_exploration import STUDY, read


def templates(start, q):
    yield "direct", np.stack([start, q])
    for first in (
        (0, 2, 4, 6),
        (0, 2, 4, 5, 6),
        (4, 5, 6),
        (0, 2, 3),
        (0, 1, 2, 3),
        (0, 2),
        (2,),
        (6,),
    ):
        mid = start.copy()
        mid[list(first)] = q[list(first)]
        if np.max(abs(mid - start)) > 1e-8 and np.max(abs(mid - q)) > 1e-8:
            yield "joints_first_" + ",".join(map(str, first)), np.stack([start, mid, q])
    for q4 in (0.0, 0.4, 0.8, -0.4):
        mid = 0.5 * (start + q)
        mid[3] = q4
        yield "bend_mid_" + str(q4), np.stack([start, mid, q])


def run(root, seed, goals, branches):
    d = root / STUDY / "612_round10"
    p = d / "j4/baseline"
    sub = p / ("support_routes_" + str(seed))
    sub.mkdir(exist_ok=True)
    s = Scene(root, "baseline")
    s.load_source_clock("c617g2empty1retry1")
    model = d.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        gr = z["state"]
        start = z["q_start"]
    au = ProfileAudit(s, model, "g2")
    ts = TimeSearch(au, gr, seed=seed)
    ages = initial_last_seen(s)
    allrows = []
    bank = {}
    files = []
    for f in sorted(p.glob("support_*.json")):
        doc = read(f)
        files.append([f.name, sha(f)])
        for r in doc["best"]:
            bank[tuple(np.round(r["q"], 9))] = r
    if not bank:
        raise ValueError("No targeted native observations found")
    targets = set(int(k) for r in bank.values() for k in r["writes"])
    tracked = np.zeros(len(gr), bool)
    tracked[list(targets)] = True
    status = Counter()
    rows = []
    best = None
    for r in sorted(
        bank.values(), key=lambda r: (-r["score"], max(abs(np.array(r["q"]) - start)))
    ):
        q = np.array(r["q"])
        req = au.c.rest(q, au.hold)
        if any(np.linalg.norm(q - n[0]) < 0.22 for n in rows):
            continue
        if not req.allowed(gr):
            status["endpoint_static_rejected"] += 1
            continue
        rows.append((q, r))
        if len(rows) >= goals:
            break

    def attempt(label, path):
        nonlocal best
        au.grid(gr)  # The previous causal recheck may have loaded a later map.
        t = ts.time_path(path)
        if not np.isfinite(t) or t > 60.0:
            status["route_unsafe_or_greater_than_60"] += 1
            return
        try:
            parts = ts.certify(path, 60.0)
        except ValueError as exc:
            status["native_cannot_sign_" + str(exc).split(":")[0][:65]] += 1
            return
        new, _, end, tr, opt = advance_native(s, parts, 0.0, gr, ages, tracked)
        try:
            audit_evidence_timing(au, parts, gr, 0.0, tr)
        except ValueError:
            status["new_evidence_blocks_motion"] += 1
            return
        if end > 60.0:
            status["over_60s_after_fusion"] += 1
            return
        changed = np.flatnonzero(tracked & (gr == 0) & (new == 1)).tolist()
        row = dict(
            id=key(path),
            source=label,
            end_s=end,
            motion_s=float(t),
            prefixes=len(parts),
            vertices=np.asarray(path).tolist(),
            targetmost_20623_before=int(gr[20623]),
            targetmost_20623_after=int(new[20623]),
            target_cells_confirmed_free=changed,
            known_after=int(np.sum(new > 0)),
            map_state_sha256=state_id(new),
            optical=opt,
        )
        allrows.append(row)
        status["causal_native_verified"] += 1
        if best is None or (-len(changed), end) < (
            -len(best["target_cells_confirmed_free"]),
            best["end_s"],
        ):
            best = row
            compressed(
                sub / "best_trajectory.json.gz",
                dict(vertices=row["vertices"], segments=parts),
            )
            np.savez_compressed(sub / "best_map.npz", state=new, q=path[-1], t=end)

    for q, r in rows:
        for name, path in templates(start, q):
            attempt(name, path)
    for k in range(branches):
        u = TimeSearch(au, gr, seed=seed + k)
        group = [r[0] for r in rows[k :: max(branches, 1)]] or [r[0] for r in rows]
        if group:
            out = u.solve(
                start, group, samples=112 + 48 * k, neighbors=8, smooth_rounds=1
            )
            status["joint_roadmap_trials"] += 1
            if out["vertices"]:
                attempt("costed_roadmap_" + str(k), out["vertices"])
    compressed(sub / "all_verified.json.gz", allrows)
    save_json(
        sub / "result.json",
        dict(
            seed=seed,
            original_map_sha256=sha(d / "j3/baseline/B3/map.npz"),
            envelope_sha256=sha(model),
            source_clock_sha256=sha(s.clock_path),
            projected_view_banks=files,
            candidate_rows=len(bank),
            diverse_source_known_holds_checked=len(rows),
            targets=sorted(targets),
            checks=dict(status),
            static_reachable_proposals=[
                dict(q=q.tolist(), writes=r["writes"], score=r["score"])
                for q, r in rows
            ],
            best=best,
            previous_or_other_map_receipts_used_for_certification=False,
        ),
    )
    print(
        "support",
        seed,
        len(rows),
        dict(status),
        (best and best["target_cells_confirmed_free"]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--seed", type=int, default=6202490)
    p.add_argument("--goals", type=int, default=28)
    p.add_argument("--branches", type=int, default=3)
    a = p.parse_args()
    run(a.workspace, a.seed, a.goals, a.branches)
