"""Find optically useful poses constrained to the known native empty-map holding space."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from i4_goal_observations import native_pose
from i4_joint_gap import static_contract
from oracle_exploration import STUDY, read


def run(root, seed, total, map_file):
    scene = Scene(root, "baseline")
    d = root / STUDY / "612_round10"
    folder = d / "j4/baseline"
    frozen = map_file or d / "j3/baseline/B3/map.npz"
    with np.load(frozen) as z:
        state = z["state"]
        q0 = z["q_start"] if "q_start" in z.files else z["q"]
    # A progressing beam can update its best map while this long sampler runs.
    # Persist the exact starting state and pose used for this proposal batch.
    fixed = folder / ("support_seed_" + str(seed) + ".npz")
    np.savez_compressed(fixed, state=state, q=q0)
    fixed_sha = sha(fixed)
    c, r = static_contract(
        scene, d.parent / "612_round9/i1/g2_measured_brake_envelope.json", "g2"
    )
    writers = [
        rr
        for f in sorted(folder.glob("radial_*.json"))
        for rr in read(f)["reported_diverse_witnesses"]
        if not rr["occupied"]
    ]
    wu = set.union(*(set(row["required_unknown"]) for row in writers))
    wi = set.intersection(*(set(row["required_unknown"]) for row in writers))
    with np.load(d / "j3/goal_bank.npz") as z:
        q = z["q"]
    with np.load(d / "j3/baseline/B3/goals.npz") as z:
        end = z["physical_candidate_cells"]
    goals = []
    gu = set()
    for i, u, o in sorted(end.tolist(), key=lambda z: (z[2], z[1])):
        if not o and all(np.linalg.norm(q[i] - g) > 0.32 for g in goals):
            goals.append(q[i])
            gu.update(c.rest(q[i], r).blocked(state)[0].tolist())
        if len(goals) >= 32:
            break
    rng = np.random.default_rng(seed)
    keys = np.array(sorted(wu | gu | {20623}), int)
    counts = np.zeros(len(keys), np.int64)
    counts_any = np.zeros(len(keys), np.int64)
    qlo = scene.cert.lower
    qhi = scene.cert.upper
    physical = Counter()
    card = Counter()
    good = []
    refine = []
    for generation in range(3):
        if generation and not refine:
            break
        n = total // 3
        random = rng.uniform(qlo, qhi, (n, 7))
        if generation:
            s = [x[1] for x in refine]
            base = np.array(s)[rng.integers(len(s), size=n)]
            random = np.clip(
                base
                + rng.normal(size=(n, 7))
                * rng.choice([0.075, 0.18, 0.40, 0.8], size=(n, 1)),
                qlo,
                qhi,
            )
        else:
            # At q0 limits in the bend joints strongly restrict motion; yaw and distal roll still have large ranges.
            small = rng.choice([0.006, 0.025, 0.07, 0.13, 0.26, 0.5, 0.9], size=(n, 1))
            random[: n * 3 // 4, 1::2] *= small[: n * 3 // 4]
            random[n * 3 // 4 : n * 7 // 8] = np.clip(
                q0 + rng.normal(size=(n // 8, 7)) * 0.32, qlo, qhi
            )
        refinements = []
        for p in random:
            req = c.rest(p, r)
            u, o = req.blocked(state)
            if req.issues or len(o):
                physical["physical_or_known_occ"] += 1
                continue
            if len(u) > 5:
                physical["over_five_missing"] += 1
                continue
            grid = native_pose(scene, p)
            mask = grid[keys] == 1
            counts_any += mask
            missing = state[keys] != 1
            hit = keys[mask & missing]
            hs = set(hit.tolist())
            metric = (
                (150 if 20623 in hs else 0)
                + 10 * len(hs & wi)
                + 3 * len(hs & wu)
                + len(hs & gu)
            )
            if not len(u):
                physical["g2_static_clear"] += 1
                counts += mask
                card[len(hit)] += 1
            if metric and len(u) <= 5:
                score = metric - 2.5 * len(u)
                refinements.append((score, p))
                if not len(u):
                    row = dict(
                        q=p.tolist(),
                        writes=hit.tolist(),
                        shared_writer_prerequisites=sorted(hs & wi),
                        writer_prerequisites=sorted(hs & wu),
                        goal_prerequisites=sorted(hs & gu),
                        max_joint_distance=float(np.max(abs(q0 - p))),
                        generation=generation,
                        score=score,
                    )
                    good.append(row)
        if not refinements:
            break
        for x in sorted(refinements, key=lambda x: -x[0]):
            if all(np.linalg.norm(x[1] - s[1]) > 0.2 for s in refine):
                refine.append(x)
            if len(refine) > 100:
                break
        refine.sort(key=lambda x: -x[0])
        refine = refine[:80]
    good.sort(key=lambda x: (-x["score"], x["max_joint_distance"]))
    result = []
    for row in good:
        if all(np.linalg.norm(np.array(r["q"]) - row["q"]) > 0.12 for r in result):
            result.append(row)
        if len(result) >= 128:
            break
    out = dict(
        seed=seed,
        requested_configurations=total,
        map_path=str(frozen),
        map_sha256=fixed_sha,
        map_snapshot=str(fixed),
        proposed_static_writes_on_clear_targets_only=True,
        tested=dict(physical),
        clear_pose_histogram_by_new_goal_or_writer_cells=dict(card),
        writer_common_initial=sorted(wi),
        source_writer_poses=len(writers),
        target_cells=keys.tolist(),
        source_static_poses_writing=counts.tolist(),
        clear_or_up_to_five_missing_poses_writing=counts_any.tolist(),
        best=result,
    )
    save_json(folder / ("support_" + str(seed) + ".json"), out)
    print(seed, dict(physical), len(result), result[:1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, default=72000)
    p.add_argument("--map", type=Path)
    a = p.parse_args()
    run(a.workspace, a.seed, a.count, a.map)
