"""Find candidate observers of the remaining original-task blockers on the actual case014 map."""

import argparse
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json
from h4_certification import Contract
from h4_optical_ledger import members
from h4_route_replay import write_gz
from h4_scene import Scene
from oracle_exploration import read


def run(scene, c, mode, budget):
    out = scene.out / scene.scene
    folder = out / (c.name + "_" + mode)
    current = scene.grid.copy()
    known_from = "initial"
    p = folder / "fastest_first_write.map.npz"
    if p.is_file():
        current = np.load(p)["final"]
        known_from = str(p.relative_to(out))
    qs = np.vstack([scene.branches, np.load(out / "additional_goal_ik.npy")])
    goals = []
    for i, q in enumerate(qs):
        rr = c.rest(q)
        u, o = rr.blocked(current)
        if not rr.issues and not len(o):
            goals.append((len(u), int(i), set(u.tolist())))
    goals.sort(key=lambda row: row[:2])
    initial = set()
    dedup = set()
    for n, i, u in goals[:32]:
        initial.update(u)
    desired = np.array(sorted(initial), dtype=np.int32)
    rng = np.random.default_rng(61820636)
    bank = []
    for name in members(scene):
        f = np.load(out / name)
        allq = f["q"]
        for j in rng.choice(len(allq), min(2400, len(allq)), replace=False):
            bank.append((allq[j], name + ":" + str(j)))
    # Near-start views include large arbitrary wrist and axial rotations while
    # limiting proximal deflection, where bracketing unknowns were observed.
    for k in range(2500):
        q = scene.q0.copy()
        for i, s in enumerate([1.75, 0.16, 0.25, 0.6, 1.75, 1.4, 0.75]):
            q[i] += rng.normal() * s
        bank.append(
            (np.clip(q, scene.cert.lower, scene.cert.upper), "near_proximal_" + str(k))
        )
    rng.shuffle(bank)
    records = []
    evaluated = 0
    reached = 0
    for q, label in bank:
        key = tuple(np.round(q, 6))
        if key in dedup:
            continue
        dedup.add(key)
        evaluated += 1
        req = c.rest(q)
        if not req.allowed(current):
            continue
        reached += 1
        img, _ = scene.full_image(q, mode)
        gain = set(desired[img[desired] == 1].tolist())
        if gain:
            records.append((q, label, gain))
        if reached >= budget:
            break
    kept = {}
    for gn, gid, need in goals[:32]:
        ranked = sorted(
            range(len(records)),
            key=lambda j: (
                -len(need & records[j][2]),
                np.linalg.norm(records[j][0] - scene.q0),
            ),
        )
        for j in ranked[:3]:
            if len(need & records[j][2]):
                kept[j] = True
    for cell in desired:
        idx = [j for j, r in enumerate(records) if cell in r[2]]
        if idx:
            best = min(idx, key=lambda j: np.linalg.norm(records[j][0] - scene.q0))
            kept[best] = True
    for j in sorted(
        range(len(records)),
        key=lambda j: (-len(records[j][2]), np.linalg.norm(records[j][0] - scene.q0)),
    )[:35]:
        kept[j] = True
    ids = list(kept)
    np.savez_compressed(
        out / (c.name + "_" + mode + "_dependency_views.npz"),
        q=np.array([records[j][0] for j in ids]).reshape(-1, 7),
        source=np.array([records[j][1] for j in ids]),
    )
    union = set().union(*(r[2] for r in records))
    rows = [
        dict(
            goal=g,
            initial_missing=n,
            finite_supported_sighting=sorted(m & union),
            no_sampled_held_writer=sorted(m - union),
        )
        for n, g, m in goals
    ]
    write_gz(
        out / (c.name + "_" + mode + "_dependency_writes.json.gz"),
        [
            dict(id=j, source=label, q=q.tolist(), gain=sorted(g))
            for j, (q, label, g) in enumerate(records)
        ],
    )
    save_json(
        out / (c.name + "_" + mode + "_dependencies.json"),
        dict(
            scene=scene.scene,
            mapper=mode,
            contract=c.name,
            baseline_for_pose_ranking=known_from,
            proposed=len(bank),
            unique_checked=evaluated,
            held_initial_map_supported=reached,
            at_least_one_desired_write=len(records),
            selected_for_action_search=len(ids),
            goal_branches_diagnosed=rows,
            desired_cells=desired.tolist(),
            all_generated_endpoint_writers_for=sorted(union),
            label="Dependency candidates use a previously certified first-observation map when present. Every action is rechecked against its own native starting state. Finite held-view counts do not exclude continuous-path writes or other IK.",
        ),
    )
    print(
        scene.scene,
        c.name,
        mode,
        evaluated,
        reached,
        len(records),
        len(ids),
        [(r["goal"], len(r["no_sampled_held_writer"])) for r in rows[:8]],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--phase-table", type=Path)
    p.add_argument("--mode", required=True)
    p.add_argument("--held-budget", type=int, default=1300)
    a = p.parse_args()
    s = Scene(a.workspace, a.scene)
    run(s, Contract(s, a.phase_table), a.mode, a.held_budget)
