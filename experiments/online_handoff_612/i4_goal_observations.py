"""Gap-directed physical observation search with signed-motion curves, causal sensor clocks, and a 12-action limit."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_route_replay import initial_last_seen
from h4_scene import Scene, replay
from i4_dynamic_gap import ProfileAudit
from i4_replay_profile import Curve
from i5_free_grid import RULES, head_image
from oracle_exploration import read


def native_pose(scene, q):
    op = scene.optics
    b, h = op.frames(np.atleast_2d(q))
    s = np.zeros(replay.N, np.uint8)
    for head in h[0]:
        np.maximum(s, op.map_rays(head, op.rays(b[0], head))[0], out=s)
    return s


def advance(scene, curve, start, states, seen, targets):
    arrival = start + curve.total
    end = scene.clock.settle_until(arrival)
    if end - start > 120.0:
        return None
    lag = max(
        (r["fused_stamp_ns"] - r["physical_stamp_ns"]) * 1.0e-9
        for r in scene.clock_identity.values()
    )
    events = scene.clock.events(
        max(0.0, start - lag - 1e-8), end + lag + scene.clock.max_gap
    )
    frames = []
    for t, heads in events.items():
        cycle = int(t // scene.clock.duration)
        label = round((t - cycle * scene.clock.duration) * 1e9)
        for sid in heads:
            identity = scene.clock_identity.get((sid, label))
            if identity is None:
                raise ValueError(
                    "Cannot resolve an authentic source exposure within the replayed clock"
                )
            fused = (
                t + (identity["fused_stamp_ns"] - identity["physical_stamp_ns"]) * 1e-9
            )
            if fused > start + 1e-10:
                frames.append((fused, t, sid, cycle, identity))
    if not frames:
        return None
    frames.sort(key=lambda s: (round(s[0], 9), s[4]["input_sha256"], s[1], s[2]))
    heads_after = set()
    boundary = None
    for fused, t, sid, _, identity in frames:
        if t >= arrival:
            heads_after.add(sid)
        if len(heads_after) == 8:
            boundary = (round(fused, 9), identity["input_sha256"])
            break
    if boundary is None:
        return None
    frames = [r for r in frames if (round(r[0], 9), r[4]["input_sha256"]) <= boundary]
    times = np.array([r[1] for r in frames])
    q = curve.sample(times - start)[0]
    new = states.copy()
    last = seen.copy()
    packet_rows = []
    transitions = []
    exposure_counts = np.zeros(8, int)
    held = [False] * 8
    for off in range(0, len(frames), 128):
        b, h = scene.optics.frames(q[off : off + 128])
        for i, (fused, t, sid, cycle, source) in enumerate(frames[off : off + 128]):
            if t >= arrival:
                held[sid] = True
            exposure_counts[sid] += 1
            old = new[:, targets] == 0
            before = new[0].copy()
            if fused + scene.tick["map_origin_ros_ns"] * 1e-9 >= scene.max_free_age:
                new[(new == 1) & (last <= fused - scene.max_free_age)] = 0
            packet, _ = head_image(scene, b[i], h[i, sid], sid)
            np.maximum(new, packet, out=new)
            changed = np.flatnonzero(before != new[0])
            if len(changed):
                transitions.append((fused, changed, new[0, changed].copy()))
            last[(packet == 1) & (new == 1)] = fused
            last[(scene.prior > 0)[None, :].repeat(len(RULES), axis=0)] = np.inf
            gain = np.flatnonzero(old[0] & (new[0, targets] == 1))
            if len(gain):
                converted = [int(targets[j]) for j in gain]
                packet_rows.append(
                    dict(
                        fused_s=fused,
                        physical_s=t,
                        head=sid,
                        source_clock_cycle=cycle,
                        original_source_stamp_ns=source["physical_stamp_ns"],
                        original_fused_stamp_ns=source["fused_stamp_ns"],
                        archived_clock_packet_sha256=source["input_sha256"],
                        new_missing_cells=converted,
                    )
                )
    if not all(held):
        return None
    return (
        new,
        last,
        max(r[0] for r in frames),
        dict(
            transitions=transitions,
            first_fused_s=frames[0][0],
            last_fused_s=frames[-1][0],
            held_all_heads=held,
            source_frames_per_head=exposure_counts.tolist(),
            source_clock_cycles=sorted(set(r[3] for r in frames)),
            first_free_sources_for_original_gaps=packet_rows,
        ),
    )


def audit_evidence_timing(au, parts, source_map, start, changes):
    """Bound every scheduled moving prefix and its contingent brake on the evidence valid during that prefix."""
    state = source_map.copy()
    k = 0
    t = start
    for i, part in enumerate(parts):
        while k < len(changes) and changes[k][0] <= t:
            _, cells, values = changes[k]
            state[cells] = values
            k += 1
        before = state.copy()
        end = t + part["prefix_s"]
        # A loss is relevant only when this moving or fallback trajectory could
        # still be active. Keep the most restrictive state in the closed period.
        until = t + part["points"][-1][0]
        j = k
        while j < len(changes) and changes[j][0] <= until:
            _, cells, values = changes[j]
            before[cells[values == 2]] = 2
            missing = cells[values == 0]
            before[missing[before[missing] != 2]] = 0
            j += 1
        try:
            au.verify_parts([part], before)
        except ValueError as exc:
            raise ValueError("native_or_paired_prefix_" + str(i) + ":" + str(exc))
        t = end
    return len(parts)


def compare(states, targets):
    return {
        r: dict(
            unknown=int(np.sum(states[i, targets] == 0)),
            free=int(np.sum(states[i, targets] == 1)),
            occupied=int(np.sum(states[i, targets] == 2)),
            missing_or_occupied=int(np.sum(states[i, targets] != 1)),
            unknown_ids=targets[states[i, targets] == 0].tolist(),
            occupied_ids=targets[states[i, targets] == 2].tolist(),
        )
        for i, r in enumerate(RULES)
    }


def run(scene, directory, model, kind, budget, width, depth):
    au = ProfileAudit(scene, model, kind)
    base = read(directory / "static_union.json")
    dynamic_bytes = (directory / "dynamic_union.json").read_bytes()
    dy = json.loads(dynamic_bytes)
    gap_identity = hashlib.sha256(dynamic_bytes).hexdigest()
    with np.load(directory / "state.npz") as f:
        state = f["state"]
        anchor = f["anchor"]
    missing = np.array(dy["hypothetically_free"], dtype=int)
    targets = np.unique(np.r_[missing, 20623]).astype(int)
    origin = base["source_map"]
    initial = initial_last_seen(scene)
    if scene.scene == "height_clutter":
        tag = origin["source_clock"]
        snap = Path(
            origin.get(
                "map_file",
                directory.parents[2]
                / "directed_predictions"
                / (tag + "_20623.maps.npz"),
            )
        )
        with np.load(snap) as f:
            grids = f["endpoint"]
            if "endpoint_age" in f.files:
                initial = f["endpoint_age"].copy()
            else:
                first = f["first_known_by_cell_s"]
                initial = np.broadcast_to(initial, grids.shape).copy()
                # The first observation is a lower bound for the latest one.
                ranges = np.isfinite(first) & (first <= origin["time"]) & (grids == 1)
                initial[ranges] = first[ranges]
        start_t = origin["time"]
        from_depth = 1 + origin["profile"].get("num_validated_additional_steps", 0)
    else:
        grids = np.broadcast_to(state, (len(RULES), len(state))).copy()
        initial = np.broadcast_to(initial, grids.shape).copy()
        start_t = 0.0
        from_depth = 0
    if not np.array_equal(grids[0], state):
        raise ValueError("The path and source clock maps do not match")
    bank = {}

    def include(q, identity):
        q = np.array(q)
        k = tuple(np.round(q, 9))
        if k not in bank:
            bank[k] = [q, identity]

    include(anchor, "source_anchor")
    include(scene.q0, "original_source")
    folder = scene.out / scene.scene / "g2_native25"
    prior = read(folder / "search.json")
    for row in prior["nodes"]:
        if isinstance(row, dict) and "q" in row:
            include(row["q"], "round8_legal_view_bank")
    for folder in sorted((scene.old / "exploration").glob(scene.scene + "_617*")):
        for r in read(folder / "selections.json"):
            if "q" in r:
                include(r["q"], "prior_accepted_optical_view")
    views = directory / "views"
    for k in targets:
        f = views / (str(k) + ".json")
        if not f.is_file():
            continue
        for row in read(f)["best_views"][:4]:
            q = np.array(row["q"])
            include(q, "directed_view_for_" + str(k))
            for a in (0.16, 0.36, 0.65):
                include(anchor + a * (q - anchor), "approach_to_view_" + str(k))
    # Restart from the original posture is useful even when its intermediate pose
    # does not immediately expose a gap that the target's own view can observe.
    for factor in (0.15, 0.30, 0.50, 0.75):
        include(anchor + factor * (scene.q0 - anchor), "reverse_certified_20623_path")
    nodes = []
    for q, label in bank.values():
        req = au.c.rest(q, au.hold)
        if req.issues or len(req.blocked(state)[1]):
            continue
        grid = native_pose(scene, q)
        prereq = req.u
        nodes.append((q, label, grid, prereq))
    aim = np.array([x[2][targets] == 1 for x in nodes])
    pool = np.zeros(replay.N, bool)
    for row in nodes:
        pool[row[3]] = True
    all_pool = np.flatnonzero(pool)
    checks = Counter()
    reject_examples = {}
    levels = []

    def rank(gr):
        return (
            int(gr[20623] != 1),
            int(np.sum(gr[missing] != 1)),
            int(np.sum(gr[all_pool] == 0)),
        )

    root = (anchor, grids, initial, start_t, [])
    beam = [root]
    best = root
    limit_hits = 0
    goal_receipt = None
    for layer in range(from_depth, depth):
        child = []
        reached = set()
        for source, gs, last, t, trail in beam:
            if gs[0, 20623] == 1:
                verts = [source] + dy["vertices"]
                verts = [
                    q
                    for i, q in enumerate(verts)
                    if i == 0 or np.max(abs(np.array(q) - verts[i - 1])) > 1e-8
                ]
                path, fail = au.certificate(verts, gs[0])
                if path:
                    goal_receipt = dict(
                        motion_s=sum(p["prefix_s"] for p in path),
                        prefixes=len(path),
                        goal_ik=dy["ik"],
                        trail=trail,
                        note="Native geometric/profile result; live final GCDF request would still be required.",
                    )
                    best = (source, gs, last, t, trail)
                    break
            order = []
            for j, (q, label, g, prereq) in enumerate(nodes):
                if np.max(abs(q - source)) < 1e-5 or np.any(gs[0, prereq] != 1):
                    continue
                gained = int(np.sum(aim[j] & (gs[0, targets] == 0)))
                near = int(np.sum((gs[0, all_pool] == 0) & (g[all_pool] == 1)))
                dist = np.linalg.norm(q - source)
                target_gained = int(gs[0, 20623] != 1 and g[20623] == 1)
                order.append(((-target_gained, -gained, -near, dist), j))
            by_dist = sorted(order, key=lambda x: x[0][3])
            by_gain = sorted(order)
            choices = list(
                dict.fromkeys(
                    j for _, j in by_gain[:budget] + by_dist[: max(4, budget // 3)]
                )
            )
            for i in choices:
                q, label, g, prereq = nodes[i]
                dyn, why = au.certificate([source, q], gs[0], max_evaluated_s=120.0)
                if dyn is None:
                    reason = why.split(":")[0][:70]
                    checks["rejected_motion"] += 1
                    reject_examples.setdefault(
                        reason, dict(label=label, cause=why, q=q.tolist())
                    )
                    continue
                res = advance(scene, Curve(dict(segments=dyn)), t, gs, last, targets)
                if res is None:
                    checks["outside_action_or_clock_budget"] += 1
                    continue
                after, ages, ended, sources = res
                transitions = sources.pop("transitions")
                try:
                    sources["causally_checked_prefixes_and_fallbacks"] = (
                        audit_evidence_timing(au, dyn, gs[0], t, transitions)
                    )
                except ValueError as exc:
                    checks["new_occupied_or_expired_blocks_motion"] += 1
                    reject_examples.setdefault(
                        "map_changed_during_reference",
                        dict(label=label, cause=str(exc), q=q.tolist()),
                    )
                    continue
                key = (i, tuple(np.flatnonzero((after[0] > 0) & pool)))
                if key in reached:
                    continue
                reached.add(key)
                before = rank(gs[0])
                after_score = rank(after[0])
                if after_score[:2] > before[:2]:
                    continue
                gain = sum(before) - sum(after_score)
                if gain <= 0 and any(s["node"] == i for s in trail):
                    continue
                step = dict(
                    node=i,
                    source=label,
                    q=q.tolist(),
                    start_s=t,
                    motion_duration_s=sum(p["prefix_s"] for p in dyn),
                    end_fused_s=ended,
                    prefixes=len(dyn),
                    source_grid_known=int(np.count_nonzero(gs[0])),
                    after_grid_known=int(np.count_nonzero(after[0])),
                    original_gap_before=before[1],
                    original_gap_after=after_score[1],
                    optical=sources,
                )
                node = (q, after, ages, ended, trail + [step])
                child.append(node)
                checks["accepted"] += 1
                if (after_score, ended) < (rank(best[1][0]), best[3]):
                    best = node
            if goal_receipt:
                break
        if goal_receipt:
            break
        child.sort(key=lambda x: (rank(x[1][0]), x[3]))
        print(
            scene.scene,
            kind,
            "depth",
            layer + 1,
            "accepted",
            len(child),
            "remaining",
            rank(child[0][1][0]) if child else None,
            flush=True,
        )
        levels.append(
            dict(
                depth=layer + 1,
                expansions=len(beam),
                accepted=len(child),
                best_remaining=rank(child[0][1][0]) if child else None,
            )
        )
        if not child:
            break
        if len(child) > width:
            limit_hits += len(child) - width
        beam = child[:width]
    output = dict(
        scene=scene.scene,
        dynamic_gap_sha256=gap_identity,
        kind=kind,
        table_sha256=sha(model),
        source_map=origin,
        depth_limit=depth,
        beam_width=width,
        candidates_per_expansion=budget,
        physical_held_nodes=len(nodes),
        rejected_named=reject_examples,
        counters=dict(checks),
        levels=levels,
        pruned_beam_nodes=limit_hits,
        first_20623_action_included=(from_depth >= 1),
        initial_observation_depth=from_depth,
        best_additional_steps=best[4],
        additional_elapsed_s=best[3] - start_t,
        total_elapsed_s=best[3],
        initial_counterfactual=compare(grids, missing),
        final_counterfactual=compare(best[1], missing),
        native_20623_final=int(best[1][0, 20623]),
        end_goal_certificate=goal_receipt,
        scope="Bounded gap-directed beam. Positive packet times after the original clock window cyclically reuse its recorded head phases. Actual live maps and ACKs are separate. A failed bounded search does not prove global invisibility.",
    )
    save_json(directory / "directed_search.json", output)
    print(
        scene.scene,
        kind,
        "steps",
        len(best[4]),
        "left",
        rank(best[1][0]),
        "n",
        len(nodes),
        dict(checks),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--kind", default="g2")
    p.add_argument("--budget", type=int, default=9)
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--depth", type=int, default=12)
    a = p.parse_args()
    run(
        Scene(a.workspace, a.scene),
        a.directory,
        a.table,
        a.kind,
        a.budget,
        a.width,
        a.depth,
    )
