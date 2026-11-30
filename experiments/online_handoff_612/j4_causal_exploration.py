"""Search for an empty-scene case014 task trajectory using native ToF observations and time-varying evidence."""

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import json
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
from oracle_exploration import STUDY, read


def state_id(grid):
    return hashlib.sha256(np.asarray(grid, dtype=np.uint8).tobytes()).hexdigest()


def evidence_groups(scene, start, arrival):
    """Use source hardware and corresponding fused clocks to close the last complete eight-head shot."""
    lag = max(
        (r["fused_stamp_ns"] - r["physical_stamp_ns"]) * 1e-9
        for r in scene.clock_identity.values()
    )
    horizon = scene.clock.settle_until(arrival) + lag + scene.clock.max_gap
    groups = {}
    for t, heads in scene.clock.events(max(0.0, start - lag - 1e-8), horizon).items():
        cycle = int(t // scene.clock.duration)
        stamp = round((t - cycle * scene.clock.duration) * 1e9)
        for head in heads:
            entry = scene.clock_identity[(head, stamp)]
            fused = t + (entry["fused_stamp_ns"] - entry["physical_stamp_ns"]) * 1e-9
            if fused > start + 1e-10:
                groups.setdefault((round(fused, 9), entry["input_sha256"]), []).append(
                    (fused, t, head, cycle, entry)
                )
    sequence = []
    arrived = set()
    for key, members in sorted(groups.items()):
        members.sort(key=lambda x: (x[1], x[2]))
        sequence.extend(members)
        arrived.update(h for _, t, h, _, _ in members if t >= arrival)
        if len(arrived) == 8:
            return sequence
    raise ValueError("No complete fused observation from all eight heads")


def raw_image(scene, body, transform):
    op = scene.optics
    return op.map_rays(transform, op.rays(body, transform))[0]


def advance_native(scene, parts, start, state, age, tracked):
    curve = Curve(dict(segments=parts))
    arrival = start + curve.total
    events = evidence_groups(scene, start, arrival)
    times = np.array([event[1] for event in events])
    poses = curve.sample(times - start)[0]
    grid = state.copy()
    last = age.copy()
    counts = np.zeros(8, int)
    transitions = []
    writes = []
    changed_packets = []
    for first in range(0, len(events), 96):
        body, heads = scene.optics.frames(poses[first : first + 96])
        for i, (fused, t, head, cycle, source) in enumerate(events[first : first + 96]):
            counts[head] += 1
            old = grid.copy()
            if fused + scene.tick["map_origin_ros_ns"] * 1e-9 >= scene.max_free_age:
                grid[(grid == 1) & (last <= fused - scene.max_free_age)] = 0
            new = raw_image(scene, body[i], heads[i, head])
            np.maximum(grid, new, out=grid)
            last[(new == 1) & (grid == 1)] = fused
            last[scene.prior > 0] = np.inf
            cells = np.flatnonzero(grid != old)
            if len(cells):
                values = grid[cells].copy()
                transitions.append((fused, cells, values))
                row = dict(
                    fused_s=fused,
                    physical_s=t,
                    source_clock_cycle=cycle,
                    head=int(head),
                    physical_stamp_ns=source["physical_stamp_ns"],
                    fused_stamp_ns=source["fused_stamp_ns"],
                    source_sha256=source["input_sha256"],
                    free=cells[values == 1].tolist(),
                    occupied=cells[values == 2].tolist(),
                    expired=cells[values == 0].tolist(),
                )
                changed_packets.append(row)
                if np.any(tracked[cells] & (values == 1)):
                    writes.append(row)
    receipt = dict(
        moving_start_s=start,
        reached_q_s=arrival,
        all_heads_fused_s=events[-1][0],
        original_head_frames=counts.tolist(),
        clock_cycles=sorted(set(x[3] for x in events)),
        fused_packets_with_state_changes=changed_packets,
        first_free_packets_over_task_or_view_gaps=len(writes),
    )
    return grid, last, events[-1][0], transitions, receipt


@dataclass
class Node:
    q: np.ndarray
    label: str
    required: object
    free: np.ndarray
    occupied: np.ndarray


def build_nodes(scene, au, folder, state, start, seed, number):
    old = folder.parents[2] / "612_round9/i4/baseline/g2/native25"
    rng = np.random.default_rng(seed)
    united = {}

    def add(q, label):
        q = np.asarray(q, dtype=float)
        if np.all(q >= scene.cert.lower) and np.all(q <= scene.cert.upper):
            united.setdefault(tuple(np.round(q, 9)), (q, label))

    add(start, "native_start")
    writers = {}
    for path in sorted(folder.glob("radial_*.json")):
        for row in read(path)["reported_diverse_witnesses"]:
            if not row["occupied"]:
                writers.setdefault(tuple(np.round(row["q"], 9)), row)
    write_q = []
    for row in sorted(
        writers.values(),
        key=lambda r: (len(r["required_unknown"]), r["max_joint_from_start"]),
    ):
        q = np.asarray(row["q"])
        if len(write_q) >= 28:
            break
        if all(np.linalg.norm(q - s) > 0.30 for s in write_q):
            write_q.append(q)
    for q in write_q:
        add(q, "native_20623_writer")
        for alpha in (0.04, 0.08, 0.14, 0.24, 0.36, 0.52, 0.72, 0.86):
            add(start + alpha * (q - start), "approach_native_20623_writer")
    # Include specifically chosen low-unknown terminal poses, geometrically distinct, without assuming those cells known.
    j3 = folder.parents[1] / "j3"
    with np.load(j3 / "goal_bank.npz") as z:
        qs = z["q"]
    with np.load(j3 / "baseline/B3/goals.npz") as z:
        gaps = z["physical_candidate_cells"]
    finals = []
    for idx, u, o in sorted(gaps.tolist(), key=lambda z: (z[2], z[1])):
        if o == 0 and all(np.linalg.norm(qs[idx] - q) > 0.32 for q in finals):
            finals.append(qs[idx])
        if len(finals) >= 28:
            break
    with gzip.open(j3 / "baseline/B2/best_trajectory.json.gz", "rt") as f:
        fast = json.load(f)
    finals.append(np.array(fast["vertices"][-1]))
    for q in finals:
        add(q, "original_goal")
        for alpha in (0.08, 0.2, 0.38, 0.6, 0.8):
            add(start + alpha * (q - start), "approach_goal")
    for row in read(scene.out / "baseline/g2_native25/search.json")["nodes"]:
        add(row["q"], "previous_exploration")
    for path in sorted((old / "views").glob("*.json")):
        if not path.stem.isdigit():
            continue
        for v in read(path)["best_views"][:3]:
            q = np.array(v["q"])
            add(q, "receiver_for_" + path.stem)
            for alpha in (0.13, 0.36, 0.65):
                add(start + alpha * (q - start), "approach_to_gap_receiver")
    support_sources = []
    for support in sorted(folder.glob("support_*.json")):
        # These candidates only propose a sensor pose. Admission uses the current
        # complete map and every causal prefix again, independently of its donor.
        record = read(support)
        support_sources.append((support.name, sha(support)))
        for v in record["best"][:64]:
            q = np.array(v["q"])
            add(q, "targeted_support_gap")
            for alpha in (0.12, 0.28, 0.50, 0.73, 0.88):
                add(start + alpha * (q - start), "approach_support_gap")
            # Some roll joints move at a fixed arm shape; moving them first can
            # leave real field-of-view support before attempting any arm bend.
            add(np.r_[start[:4], q[4:]], "orient_wrist_to_support")
            for group in ((0, 2, 4, 5, 6), (0, 2, 4, 6), (0, 4, 6)):
                mid = start.copy()
                mid[list(group)] = q[list(group)]
                add(mid, "orient_axes_to_support")
    for a in range(7):
        for v in (
            -3.0,
            -2.0,
            -1.45,
            -1.0,
            -0.65,
            -0.38,
            -0.18,
            -0.09,
            0.09,
            0.18,
            0.38,
            0.65,
            1.0,
            1.45,
            2.0,
            3.0,
        ):
            q = start.copy()
            q[a] += v
            add(q, "single_axis")
    for k in range(number):
        scale = rng.choice([0.1, 0.25, 0.48, 0.8, 1.2, 2.0])
        q = start + rng.normal(0, scale, 7)
        if k % 3 == 0:
            q[::2] = start[::2]
        elif k % 3 == 1:
            q[1:4] = start[1:4]
        add(q, "near_initial_multiaxis_" + str(seed))
    nodes = []
    nstatus = Counter()
    group = Counter()
    for q, label in united.values():
        r = au.c.rest(q, au.hold)
        if r.issues:
            nstatus.update(r.issues)
            continue
        _, occupied = r.blocked(state)
        if len(occupied):
            nstatus["initial_known_occupied"] += 1
            continue
        g = native_pose(scene, q)
        nodes.append(Node(q, label, r, np.flatnonzero(g == 1), np.flatnonzero(g == 2)))
        group[label] += 1
    if not write_q or not finals:
        raise ValueError("Missing source candidates")
    writer_sets = [au.c.rest(q, au.hold).u for q in write_q]
    goal_sets = [au.c.rest(q, au.hold).u for q in finals]
    return (
        nodes,
        writer_sets,
        goal_sets,
        dict(
            proposed=len(united),
            rejections=dict(nstatus),
            source_counts=dict(group),
            directed_support_inputs=support_sources,
            reference_writers=len(write_q),
            reference_goals=len(finals),
        ),
    )


def rank_state(state, view_sets, goal_sets, pool, priority="writers"):
    def count(group):
        return min(sum(state[a] != 1) for a in group)

    v, g = count(view_sets), count(goal_sets)
    return (
        (int(state[20623] != 1), int(v), int(g), int(np.sum(state[pool] != 1)))
        if priority == "writers"
        else (int(state[20623] != 1), int(g), int(v), int(np.sum(state[pool] != 1)))
    )


def run(root, seed, number, width, depth, budget, priority, explore=False):
    d = root / STUDY / "612_round10"
    folder = d / "j4/baseline"
    out = folder / ("causal_" + str(seed))
    out.mkdir(exist_ok=True, parents=True)
    s = Scene(root, "baseline")
    md = read(d / "j3/baseline/B3/metadata.json")
    s.load_source_clock(md["source"]["tag"])
    with np.load(d / "j3/baseline/B3/map.npz") as f:
        state, start = f["state"], f["q_start"]
    if sha(s.clock_path) != md["source"]["clock_sha256"]:
        raise ValueError("Causal replay clock differs from stored starting master")
    table = d.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    au = ProfileAudit(s, table, "g2")
    au.stamp = md["source"]["native_grid_stamp_ns"]
    au.grid(state)
    nodes, vs, gs, info = build_nodes(s, au, folder, state, start, seed, number)
    pool = np.unique(np.concatenate([a for a in vs + gs]))
    tracked = np.zeros(len(state), bool)
    tracked[pool] = True
    subpool = np.unique(np.concatenate([n.required.u for n in nodes]))
    summary = dict(
        seed=seed,
        scene="baseline",
        map="B3",
        source_tag=md["source"]["tag"],
        clock_sha256=sha(s.clock_path),
        source_clock_s=s.clock.duration,
        map_file_sha256=sha(d / "j3/baseline/B3/map.npz"),
        native_library_sha256=au.library_sha,
        envelope_sha256=sha(table),
        time_budget_s=60.0,
        width=width,
        max_steps=depth,
        chosen_per_expansion=budget,
        priority=priority,
        rank_frontier_within_primary_ties=explore,
        collection=info,
        initial_rank=rank_state(state, vs, gs, pool, priority),
        levels=[],
    )

    def rank(grid):
        return rank_state(grid, vs, gs, pool, priority)

    def best_key(item):
        return (
            (
                rank(item[1]),
                int(np.sum(item[1][subpool] == 0)),
                int(np.sum(item[1] == 0)),
                item[3],
            )
            if explore
            else (rank(item[1]), item[3])
        )

    age = initial_last_seen(s)
    root_node = (start, state, age, 0.0, [])
    beam = [root_node]
    best = root_node
    checked = Counter()
    discarded = Counter()
    reject = {}
    goal = None

    def save():
        q, g, _, t, path = best
        save_json(
            out / "result.json",
            dict(
                **summary,
                evaluated=dict(checked),
                rejected=dict(discarded),
                first_rejection=reject,
                best_end_s=t,
                best_q=q.tolist(),
                best_rank=rank(g),
                best_path=path,
                final_task=goal,
                target_20623_state=int(g[20623]),
                initially_known_count=int(np.sum(state != 0)),
                final_known_count=int(np.sum(g != 0)),
                best_observable_20623_hold_unknown=min(len(a[g[a] != 1]) for a in vs),
                best_original_goal_hold_unknown=min(len(a[g[a] != 1]) for a in gs),
            ),
        )
        np.savez_compressed(out / "best_map.npz", state=g, q=q, t=t)

    save()
    for layer in range(depth):
        children = []
        for q, gr, ages, st, path in beam:
            trial = TimeSearch(au, gr, seed=seed)
            cand = []
            for j, n in enumerate(nodes):
                if np.max(np.abs(n.q - q)) < 0.00001 or not n.required.allowed(gr):
                    continue
                if any(step["node"] == j for step in path):
                    continue
                future = gr.copy()
                future[n.free] = np.maximum(future[n.free], 1)
                future[n.occupied] = 2
                delta = float(np.max(abs(n.q - q)))
                cand.append((rank(future), int(np.sum(future[subpool] == 0)), delta, j))
            all_ranked = sorted(cand)
            chosen = []
            for seq, cap in [
                (all_ranked, budget * 2 // 3),
                (sorted(cand, key=lambda x: (x[2], x[0])), 2),
                (sorted(cand, key=lambda x: (x[1], x[0])), 2),
                (all_ranked, budget),
            ]:
                added = 0
                for _, _, _, j in seq:
                    if j in chosen:
                        continue
                    coord = nodes[j].q
                    if any(np.max(abs(coord - nodes[x].q)) < 0.10 for x in chosen):
                        continue
                    chosen.append(j)
                    added += 1
                    if added >= cap or len(chosen) >= budget:
                        break
                if len(chosen) >= budget:
                    break
            checked["static_qualified_proposals"] += len(cand)
            for j in chosen:
                n = nodes[j]
                verts = [q, n.q]
                try:
                    parts = trial.certify(verts, max_evaluated_s=min(60.0 - st, 25.0))
                except ValueError as exc:
                    r = str(exc)
                    name = r[: r.index(":")] if ":" in r else r.split("=")[0]
                    discarded[name] += 1
                    reject.setdefault(name, r)
                    continue
                checked["frozen_native_and_physical_paths"] += 1
                new, seen, ft, tr, exposures = advance_native(
                    s, parts, st, gr, ages, tracked
                )
                if ft > 60.0:
                    discarded["exceeds_60s_including_fusion"] += 1
                    continue
                try:
                    audit_evidence_timing(au, parts, gr, st, tr)
                except ValueError as exc:
                    discarded["causal_execution_rejection"] += 1
                    reject.setdefault("causal_execution_rejection", str(exc))
                    continue
                checked["causally_valid_native_edges"] += 1
                uid = hashlib.sha256(
                    (str(j) + str(st) + state_id(gr) + state_id(new)).encode()
                ).hexdigest()[:22]
                step = dict(
                    node=j,
                    label=n.label,
                    q=n.q.tolist(),
                    from_q=q.tolist(),
                    start_s=st,
                    end_s=ft,
                    duration_s=sum(p["prefix_s"] for p in parts),
                    prefixes=len(parts),
                    map_before_sha256=state_id(gr),
                    map_after_sha256=state_id(new),
                    native_20623_after=int(new[20623]),
                    predicted_additional_free=np.flatnonzero(
                        (gr == 0) & (new == 1)
                    ).tolist(),
                    predicted_additional_occ=np.flatnonzero(
                        (gr != 2) & (new == 2)
                    ).tolist(),
                    before=rank(gr),
                    after=rank(new),
                    curve_file=uid + ".json.gz",
                    optics=exposures,
                )
                item = (n.q, new, seen, ft, path + [step])
                if n.label == "original_goal":
                    goal = dict(end_s=ft, path=path + [step])
                    best = item
                if best_key(item) < best_key(best):
                    best = item
                # Retain stable wire data for any state that could enter the beam.
                compressed(
                    out / (uid + ".json.gz"),
                    dict(vertices=[q.tolist(), n.q.tolist()], segments=parts),
                )
                children.append(item)
        children.sort(key=best_key)
        beam = []
        for x in children:
            if all(
                np.linalg.norm(x[0] - p[0]) > 0.15 or np.any(x[1][pool] != p[1][pool])
                for p in beam
            ):
                beam.append(x)
            if len(beam) == width:
                break
        summary["levels"].append(
            dict(
                iteration=layer + 1,
                causally_valid_children=len(children),
                selected=len(beam),
                best_rank=rank(best[1]),
                elapsed=best[3],
            )
        )
        save()
        print(
            seed,
            layer + 1,
            len(children),
            rank(best[1]),
            best[3],
            dict(discarded),
            flush=True,
        )
        if not beam or goal:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--seed", type=int, default=6202401)
    p.add_argument("--number", type=int, default=640)
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--depth", type=int, default=9)
    p.add_argument("--budget", type=int, default=9)
    p.add_argument("--priority", choices=["writers", "goals"], default="writers")
    p.add_argument("--explore", action="store_true")
    a = p.parse_args()
    run(
        a.workspace, a.seed, a.number, a.width, a.depth, a.budget, a.priority, a.explore
    )
