"""Seek physical observer poses specifically for the original goal's remaining body cells."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_certification import Contract
from h4_route_replay import initial_last_seen, measure, verify, write_gz
from h4_scene import Scene, replay
from h4_view_search import inspect, inverse, MODES, REASONS
from oracle_exploration import read


def representatives(flat, n):
    flat = sorted(set(flat))
    if not flat:
        return []
    selected = [flat[0]]
    while len(selected) < min(n, len(flat)):
        gap = np.linalg.norm(
            replay.COORDS[np.asarray(flat), None] - replay.COORDS[selected], axis=2
        )
        selected.append(flat[int(np.argmax(gap.min(axis=1)))])
    return selected


def make_bank(scene, n):
    folder = scene.out / scene.scene
    primary = folder / "h2_native25_goal_approach.json"
    before = read(primary)
    with np.load(folder / "h2_native25_goal_source_map.npz") as f:
        state = f["state"]
        anchor = f["preceding_q"]
    required = [k for k, _ in before["best_rest"]["unknown_cells_and_link_bits"]]
    cells = representatives(required, 6)
    rng = np.random.default_rng(618206240)
    qs = []
    targets = []
    heads = []
    sources = []
    reasons = []
    phys = []
    all_free = np.ones(replay.N, np.uint8)
    zero = np.zeros((8, 2))
    uninflated = Contract(scene)
    for cell in cells:
        for sid in range(8):
            for guided in (False, True):
                p, _, _ = inverse(
                    scene, sid, n, rng, guided, target_flat=cell, start_q=anchor
                )
                body, cameras = scene.optics.frames(p)
                for i, q in enumerate(p):
                    why, *_ = inspect(scene.optics, body[i], cameras[i], cell, state)
                    if np.any(why == 0):
                        flags = uninflated.collect(
                            q[None, :], [zero], [np.zeros(8)]
                        ).issues
                        physical = not any(
                            f in flags
                            for f in (
                                "joint_limit",
                                "physical_ground",
                                "nonadjacent_self_contact",
                                "independent_world_contact",
                            )
                        )
                    else:
                        physical = (
                            scene.cert.check(q, body[i], all_free, zero) is None
                            and scene.cert.actual_contact(body[i]) is None
                        )
                    qs.append(q)
                    targets.append(cell)
                    heads.append(sid)
                    sources.append(guided)
                    reasons.append(why)
                    phys.append(physical)
    path = folder / "original_goal_targeted_ik.npz"
    np.savez_compressed(
        path,
        q=qs,
        cell=targets,
        directed_head=heads,
        world_guided=sources,
        reason=reasons,
        physical=phys,
    )
    why = np.array(reasons)
    physical = np.array(phys)
    targets = np.array(targets)
    rows = []
    for cell in cells:
        idx = targets == cell
        for mi, m in enumerate(MODES):
            ray = (why[:, :, mi] == 0).any(axis=1)
            rows.append(
                dict(
                    flat=cell,
                    centre_m=replay.COORDS[cell].tolist(),
                    mapper=m,
                    poses=int(idx.sum()),
                    true_external_writer_poses=int((idx & ray).sum()),
                    world_self_limit_clear_writer_poses=int(
                        (idx & ray & physical).sum()
                    ),
                    first_reason_count_by_head={
                        str(h): {
                            reason: int(np.sum(idx & (why[:, h, mi] == i)))
                            for i, reason in enumerate(REASONS)
                        }
                        for h in range(8)
                    },
                )
            )
    save_json(
        folder / "original_goal_targeted_ik.json",
        dict(
            scene=scene.scene,
            source_goal_sha256=sha(primary),
            target_selection="Farthest-point representatives sampled across the actual residual UNKNOWN centres of the best phase-native terminal candidate.",
            target_flats=cells,
            distribution=rows,
            source_map_sha256=before["map_at_preceding_endpoint_sha256"],
            body_source_sha256=scene.meta["collision_sha256"],
            world_sha256=scene.meta["world_sha256"],
            sample_sha256=sha(path),
            seed=618206240,
            poses=len(qs),
            samples_per_head_per_aim_per_model=n,
        ),
    )
    print(
        scene.scene,
        "poses",
        len(qs),
        "clear native per target",
        [
            (r["flat"], r["world_self_limit_clear_writer_poses"])
            for r in rows
            if r["mapper"] == "native25"
        ],
        flush=True,
    )


def advance(scene, c, mode, grid, last, q, t, b, speed):
    cert = c.edge(q, b, speed)
    if not cert.allowed(grid):
        return None
    seen = last.copy()
    out, ev = measure(
        scene, c, mode, grid, q, b, speed, t, last_seen=seen, needed=cert.u
    )
    if ev["source_expiry_unconfirmed_required_centres"] or not cert.allowed(out):
        return None
    return out, seen, ev["all_exposures_fused_s"]


def audit(scene, c, mode, budget):
    folder = scene.out / scene.scene
    source = folder / (c.name + "_" + mode + "_goal_approach.json")
    a = read(source)
    prefix = [
        dict(q=x["q"], speed=x["peak_rad_s"]) for x in a["preceding_accepted_steps"]
    ]
    grid = scene.grid.copy()
    last = initial_last_seen(scene)
    t = 0.0
    q = scene.q0.copy()
    for move in prefix:
        b = np.asarray(move["q"])
        state = advance(scene, c, mode, grid, last, q, t, b, move["speed"])
        if state is None:
            raise ValueError("Source prefix not reproduced")
        grid, last, t = state
        q = b
    with np.load(folder / (c.name + "_" + mode + "_goal_source_map.npz")) as f:
        if not np.array_equal(grid, f["state"]) or not np.allclose(
            q, f["preceding_q"], atol=1e-10, rtol=0
        ):
            raise ValueError("Wrong causal predecessor map")
    goal = np.array(a["final_q_candidate"])
    rest = c.rest(goal)
    initial = set(rest.blocked(grid)[0].tolist())
    k = MODES.index(mode)
    p = folder / "original_goal_targeted_ik.npz"
    with np.load(p) as f:
        qs = f["q"]
        cells = f["cell"]
        physical = f["physical"]
        eligible = (f["reason"][:, :, k] == 0).any(axis=1) & physical
    ranks = []
    status = Counter()
    blocked_holds = []
    diagnosis = Counter()
    for i in np.flatnonzero(eligible):
        flat = int(cells[i])
        if flat not in initial:
            continue
        body, camera = scene.optics.frames(qs[i : i + 1])
        why, *_ = inspect(scene.optics, body[0], camera[0], flat, grid)
        if not np.any(why[:, k] == 0):
            continue
        status["optically_valid_and_physically_clear"] += 1
        hold = c.rest(qs[i])
        u, o = hold.blocked(grid)
        if not hold.allowed(grid):
            missing = set(u.tolist())
            if not hold.issues and not len(o):
                diagnosis["only_missing_free_evidence"] += 1
            if len(o):
                diagnosis["known_occupied"] += 1
            diagnosis.update(hold.issues)
            if flat in missing:
                diagnosis["own_target_needed_before_view"] += 1
            if initial & missing:
                diagnosis["any_original_goal_residual_needed_before_view"] += 1
            if missing - initial:
                diagnosis["additional_non_goal_unknown_needed_before_view"] += 1
            blocked_holds.append(
                dict(
                    q_bank_index=int(i),
                    target_flat=flat,
                    missing_original_cells=sorted(initial & missing),
                    hold=hold.describe(grid),
                )
            )
            continue
        status["also_phase_hold_clear_on_preceding_map"] += 1
        image, _ = scene.image_at_frames(body[0], camera[0], mode)
        gain = [j for j in initial if image[j] == 1]
        if flat not in gain:
            continue
        ranks.append((-len(gain), float(np.linalg.norm(qs[i] - q)), int(i), gain))
    selected = []
    for row in sorted(ranks):
        if all(np.linalg.norm(qs[row[2]] - qs[prev[2]]) > 0.15 for prev in selected):
            selected.append(row)
        if len(selected) >= budget:
            break
    rows = []
    best = len(initial)
    witness = None
    target = None
    for _, _, i, held in selected:
        b = qs[i]
        row = dict(
            index=i, target_flat=int(cells[i]), held_gain=held, path_speed_tests=[]
        )
        for v in (0.5, 0.35, 0.25, 0.16, 0.10, 0.05, 0.025):
            state = advance(scene, c, mode, grid, last, q, t, b, v)
            row["path_speed_tests"].append([v, state is not None])
            status["speed_attempts"] += 1
            if state is None:
                continue
            status["replayed_causal_view_moves"] += 1
            after, _, future = state
            remaining = rest.blocked(after)[0].tolist()
            row.update(
                remaining=remaining,
                added=list(sorted(initial - set(remaining))),
                total_s=future,
            )
            if len(remaining) < best:
                best = len(remaining)
                witness = prefix + [dict(q=b.tolist(), speed=v)]
            if not remaining and len(prefix) + 2 <= 6 and rest.allowed(after):
                for speed in (0.35, 0.25, 0.16, 0.1, 0.05, 0.025):
                    if not c.edge(b, goal, speed).allowed(after):
                        continue
                    candidate = prefix + [
                        dict(q=b.tolist(), speed=v),
                        dict(
                            q=goal.tolist(),
                            speed=speed,
                            minimum_hold=scene.goal["task_required_hold_s"],
                        ),
                    ]
                    try:
                        target = verify(
                            scene,
                            c,
                            mode,
                            candidate,
                            folder
                            / (c.name + "_" + mode + "_targeted_task_witness.json"),
                        )
                    except ValueError:
                        continue
                    break
            break
        rows.append(row)
        if target is not None:
            break
    dest = c.name + "_" + mode + "_targeted_original_goal"
    if witness:
        verify(scene, c, mode, witness, folder / (dest + "_improving_witness.json"))
    write_gz(folder / (dest + "_routes.json.gz"), rows)
    hold_file = folder / (dest + "_held_blockers.json.gz")
    write_gz(hold_file, blocked_holds)
    save_json(
        folder / (dest + ".json"),
        dict(
            scene=scene.scene,
            contract=c.name,
            mapper=mode,
            calibration_sha256=c.table.sha256,
            starting_goal_residual=sorted(initial),
            after_existing_actions=len(prefix),
            prior_approach_sha256=sha(source),
            ik_source_sha256=sha(p),
            counters=dict(status),
            held_failures=len(blocked_holds),
            overlapping_held_failure_reasons=dict(diagnosis),
            held_blocker_receipts_sha256=sha(hold_file),
            distinct_promising_held_views=len(ranks),
            selection_budget=budget,
            selected=len(selected),
            remaining_for_this_specific_goal_after_supplementary_views=best,
            improving_witness=witness,
            complete_certified_task=target is not None,
            complete_task_receipt=target,
            source_info="An optical candidate must have a real finite external ray to its specifically targeted missing cell. Every selected trajectory uses its own causal grid and velocity table. Negatives are restricted to these candidate generations and trajectories.",
        ),
    )
    print(
        scene.scene,
        c.name,
        mode,
        len(initial),
        best,
        dict(status),
        "target",
        target is not None,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--build", action="store_true")
    p.add_argument("--phase-table", type=Path)
    p.add_argument("--mode", choices=MODES, default="native25")
    p.add_argument("--per-head", type=int, default=96)
    p.add_argument("--route-budget", type=int, default=32)
    args = p.parse_args()
    s = Scene(args.workspace, args.scene)
    if args.build:
        make_bank(s, args.per_head)
    else:
        audit(s, Contract(s, args.phase_table), args.mode, args.route_budget)
