"""Minimize the union of original-goal terminal and approach UNKNOWNs across source IK and paths."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_certification import Contract
from h4_plan import goal_errors
from h4_scene import Scene
from h4_route_replay import write_gz
from i5_free_grid import RULES
from oracle_exploration import read
from oracle_path import LINKS
from unified_margin import UnifiedMargin


def static_contract(scene, source, kind):
    c = Contract(scene)
    if kind == "g2":
        c.table = UnifiedMargin.load(source, scene.collision, scene.optics.robot.joints)
        r = np.array([0.0] + [c.table.at_speed(l, 0.0).r_m for l in LINKS[1:]])
    else:
        from measured_reference_margin import MeasuredReferenceMargin

        c.table = MeasuredReferenceMargin.load(
            source, scene.collision, scene.optics.robot.joints
        )
        r = np.array([0.0] + [c.table.at_speed(l, 0.0, 0.0).r_m for l in LINKS[1:]])
    return c, np.column_stack([r, r + c.old])


def edge(c, margin, a, b, step=0.012):
    delta = np.asarray(b) - np.asarray(a)
    n = max(1, int(np.ceil(np.max(abs(delta)) / step)))
    endpoints = np.asarray(a) + np.linspace(0.0, 1.0, n + 1)[:, None] * delta
    mid = (endpoints[:-1] + endpoints[1:]) * 0.5
    sweep = (0.5 * abs(delta) / n) @ c.lever.T
    qs = np.vstack([a, mid, b])
    displacement = np.vstack(
        [np.zeros(8), np.broadcast_to(sweep, (len(mid), 8)), np.zeros(8)]
    )
    return c.collect(qs, [margin] * len(qs), displacement)


def input_map(scene, path, rule):
    if not path:
        return (
            scene.grid.copy(),
            scene.q0.copy(),
            dict(
                origin="native_before_any_20623_observation",
                source=scene.map_info["states_file_sha256"],
                target_already_mapped=bool(scene.grid[20623]),
            ),
        )
    with np.load(path) as f:
        grid = f["endpoint"][RULES.index(rule)]
    profile = read(path.with_name(path.name[: -len(".maps.npz")] + ".json"))
    if not profile["complete_endpoint_view"]:
        raise ValueError("No eight-head endpoint reached on source timeline")
    endpoint_type = profile["source_curve"].get("kind")
    if endpoint_type == "validated_observation_endpoint":
        if profile["source_curve"]["map_sha256"] != sha(path):
            raise ValueError("Validated observation endpoint map differs")
        q = np.asarray(profile["source_curve"]["q_end"])
    elif endpoint_type == "conditional_measured_reference_prediction":
        q = np.asarray(profile["source_curve"]["q_end"])
    elif "file" in profile["source_curve"]:
        service = scene.out.parent.parent / "612_round9/i2"
        real = next(
            (
                f
                for base in (
                    "final/profiles",
                    "production/profiles",
                    "profiles",
                    "debug/profiles",
                )
                for f in [service / base / profile["source_curve"]["file"]]
                if f.is_file() and sha(f) == profile["source_curve"]["sha256"]
            ),
            None,
        )
        if real is None:
            raise ValueError("Signed profile source identity differs")
        doc = read(real)
        q = np.array(doc["vertices"][-1])
    else:
        q = np.array(
            read(
                scene.out / "height_clutter/g2_native25/fastest_first_write_moves.json"
            )[0]["q"]
        )
    return (
        grid,
        q,
        dict(
            origin="after_additional_validated_observations"
            if endpoint_type == "validated_observation_endpoint"
            else "after_20623_endpoint_and_eight_head_fusion",
            source=sha(path),
            map_file=str(path.resolve()),
            profile=profile["source_curve"],
            source_clock=profile["tag"],
            time=profile["complete_endpoint_view_fused_s"],
            target_already_mapped=bool(grid[20623]),
        ),
    )


def rank(
    scene, source, kind, profile, rule, output, step=0.012, budget=72, extra_goals=None
):
    c, margin = static_contract(scene, source, kind)
    s, gq, origin = input_map(scene, profile, rule)
    h = scene.out / scene.scene
    extra = np.load(h / "additional_goal_ik.npy")
    both = np.vstack([scene.branches, extra])
    stored_count = len(both)
    if extra_goals is not None:
        record = read(extra_goals)
        if record["graph_endpoint_sha256"] != sha(profile) or record[
            "source_table_sha256"
        ] != sha(source):
            raise ValueError(
                "Additional goal proposals refer to another endpoint map or table"
            )
        added = [x["q"] for x in record["best_new_candidates"]]
        if added:
            both = np.vstack([both, added])
    goals = np.unique(np.round(both, 11), axis=0)
    ep, ea = goal_errors(scene, goals)
    if (
        np.max(ep) > scene.goal["task_position_tolerance_m"] + 1e-8
        or np.max(ea) > scene.goal["task_orientation_tolerance_rad"] + 1e-8
    ):
        raise ValueError("Original tolerance violation")
    stats = Counter()
    term = []
    ledger = []
    routes = []
    best = None
    for i, b in enumerate(goals):
        req = c.rest(b, margin)
        u, o = req.blocked(s)
        ok = not req.issues and not len(o)
        ledger.append(
            dict(ik=i, geometry_ok=ok, q=b.tolist(), terminal=req.describe(s))
        )
        if ok:
            term.append((len(u), i, frozenset(u.tolist())))
    term.sort()

    def proposal(i, target_u, vertices, label):
        nonlocal best
        stats["route_candidates"] += 1
        vertices = [
            np.asarray(x)
            for j, x in enumerate(vertices)
            if j == 0 or np.max(abs(np.asarray(x) - vertices[j - 1])) > 1e-10
        ]
        if len(vertices) <= 1:
            return
        union = set(target_u)
        path_only = set()
        parts = []
        issues = []
        for a, b in zip(vertices, vertices[1:]):
            knots = np.linspace(0.125, 0.875, 7)[:, None]
            q = a + knots * (b - a)
            small = c.collect(q, [margin] * len(q), np.zeros((len(q), 8)))
            u, o = small.blocked(s)
            if small.issues or len(o):
                issues = list(small.issues) or ["known_occupied"]
                stats["rejected_physical_or_occupied"] += 1
                break
            if best and len(union | set(u.tolist())) > best[0]:
                issues = ["route_sample_lower_bound_exceeds_incumbent"]
                stats["sample_lower_bound"] += 1
                break
            large = edge(c, margin, a, b, step)
            u, o = large.blocked(s)
            if large.issues or len(o):
                issues = list(large.issues) or ["known_occupied"]
                stats["rejected_continuous_or_occupied"] += 1
                break
            path_only.update(u.tolist())
            union.update(u.tolist())
            parts.append(dict(a=a.tolist(), b=b.tolist(), k=large.knots))
            if best and len(union) > best[0]:
                issues = ["route_prefix_count_exceeds_incumbent"]
                stats["sweep_lower_or_conservative_bound"] += 1
                break
        if issues:
            routes.append(dict(ik=i, route=label, reason=issues))
            return
        length = sum(
            float(np.linalg.norm(b - a)) for a, b in zip(vertices, vertices[1:])
        )
        cost = (len(union), len(target_u), length)
        row = dict(
            ik=i,
            route=label,
            vertices=[x.tolist() for x in vertices],
            terminal=sorted(target_u),
            approach=sorted(path_only),
            approach_excluding_terminal=sorted(path_only - target_u),
            union=sorted(union),
            joint_length=length,
            intervals=parts,
        )
        routes.append(row)
        stats["full_candidate_static_paths"] += 1
        if best is None or cost < best[:3]:
            best = (*cost, row)

    # Static terminal constraints form a lower bound for every possible approach to that exact IK.
    for n, i, u in term:
        if best and n > best[0]:
            continue
        proposal(i, u, [gq, goals[i]], "direct")
        if not np.allclose(gq, scene.q0, rtol=0, atol=1e-8):
            proposal(i, u, [gq, scene.q0, goals[i]], "return_through_native_start")
    for n, i, u in term[:budget]:
        if best and n > best[0]:
            continue
        b = goals[i]
        for idx in (2, 3, 4):
            for distal in (False, True):
                for anchor, name in (
                    (gq, "post_observation"),
                    (scene.q0, "native_start"),
                ):
                    if name == "native_start" and np.allclose(
                        gq, scene.q0, rtol=0, atol=1e-8
                    ):
                        continue
                    via = anchor.copy()
                    if distal:
                        via[idx:] = b[idx:]
                    else:
                        via[:idx] = b[:idx]
                    proposal(
                        i,
                        u,
                        [gq, anchor, via, b],
                        name
                        + "_split_"
                        + str(idx)
                        + "_"
                        + ("distal" if distal else "proximal"),
                    )
    if best is None:
        # Try measured legal view poses and source-independent via points when all endpoint-nearest direct options conflict.
        remaining = np.load(h / "target_views.npz")["q"]
        rng = np.random.default_rng(6191402)
        for j in rng.choice(len(remaining), min(48, len(remaining)), replace=False):
            via = remaining[j]
            for n, i, u in term[: min(24, len(term))]:
                proposal(i, u, [gq, via, goals[i]], "archived_via_" + str(j))
    output.mkdir(exist_ok=True, parents=True)
    goal_file = output / "terminal.jsonl.gz"
    route_file = output / "path_candidates.jsonl.gz"
    write_gz(goal_file, ledger)
    write_gz(route_file, routes)
    if best and not set(best[3]["terminal"]) <= set(best[3]["union"]):
        raise ValueError("Endpoint omitted from route gaps")
    ans = dict(
        scene=scene.scene,
        contract=kind,
        table_sha256=sha(source),
        rule=rule,
        source_map=origin,
        source_known=int(np.count_nonzero(s)),
        tested_unique_IK=len(goals),
        original_stored_IK=stored_count,
        additional_independently_screened_goals=len(both) - stored_count,
        additional_goals_sha256=sha(extra_goals) if extra_goals is not None else None,
        admissible_IK_ignoring_only_UNKNOWN=len(term),
        best_held_IK_missing=len(term[0][2]) if term else None,
        original_goal=scene.goal["goal_xyz"],
        goal_position_tolerance_m=scene.goal["task_position_tolerance_m"],
        goal_orientation_tolerance_rad=scene.goal["task_orientation_tolerance_rad"],
        scan_max_abs_joint_increment=step,
        terminal_hold_r_m=dict(zip(LINKS[1:], margin[1:, 0].tolist())),
        counters=dict(stats),
        winner=best[3] if best else None,
        goal_ledger_sha256=sha(goal_file),
        path_ledger_sha256=sha(route_file),
        approach_method="Finite greedy lexicographic union of all unknown centres required by the static end and continuous approaches; then smaller held end set, then joint-space length. Each full moving primitive sweep has a midpoint Lipschitz displacement bound. Early physical and set-dominance pruning is reported.",
        scope="This geometric stage proves necessary static witnesses and reports a sufficient set for the sampled geometries, at rest margin. Passing motion still needs the actual I2 speed profile, native whole-curve and fallback-tail checks. Unsearched IK and paths remain.",
    )
    save_json(output / "static_union.json", ans)
    np.savez_compressed(output / "state.npz", state=s, anchor=gq)
    print(
        scene.scene,
        kind,
        rule,
        len(goals),
        len(term),
        ans["best_held_IK_missing"],
        None if best is None else best[:3],
        dict(stats),
        flush=True,
    )
    return ans


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--table", required=True, type=Path)
    p.add_argument("--kind", choices=("g2", "two_dimensional"), default="g2")
    p.add_argument("--map", type=Path)
    p.add_argument("--rule", choices=RULES, default="native25")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--budget", type=int, default=72)
    p.add_argument("--extra-goals", type=Path)
    a = p.parse_args()
    rank(
        Scene(a.workspace, a.scene),
        a.table,
        a.kind,
        a.map,
        a.rule,
        a.output,
        budget=a.budget,
        extra_goals=a.extra_goals,
    )
