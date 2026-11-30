"""Run the J2 time-weighted roadmap against each J3 map and retain geometry, timing and full rollback receipts."""

import argparse
from pathlib import Path
import gzip, json, hashlib
import numpy as np
from h4_scene import Scene
from h4_plan import goal_errors
from i4_dynamic_gap import ProfileAudit
from j2_time_search import TimeSearch, lower_time
from j2_time_diagnosis import speed_attribution, distribution
from j2_gcdf_gradient import FrozenGradient
from oracle_exploration import read, STUDY
from calibrate_tracking_envelope import save_json, sha


def compressed(path, obj):
    with gzip.open(path.with_suffix(".tmp"), "wt") as f:
        json.dump(obj, f, allow_nan=False, separators=(",", ":"))
    path.with_suffix(".tmp").replace(path)


def key(path):
    return hashlib.sha256(np.array(path, dtype="<f8").tobytes()).hexdigest()


def representatives(audit, start, goals, count=44):
    if len(goals) <= count:
        return goals
    d = np.vstack(
        [audit.distances(goals[k : k + 192]) for k in range(0, len(goals), 192)]
    )
    spare = d - np.array(
        [audit.table.at_speed(l, 0.010).r_m for l in audit.scene.links]
    )
    h = np.max(abs(goals - start), axis=1)
    native = np.min(spare, axis=1)
    priority = np.unique(
        np.r_[
            np.argsort(h)[:96],
            np.argsort(-native)[:96],
            np.argsort(h - 10 * np.clip(native, -0.02, 0.08))[:96],
        ]
    )
    chosen = []
    for rank, a in enumerate(
        (
            np.argsort(h),
            np.argsort(-native),
            np.argsort(h - 10 * np.clip(native, -0.02, 0.08)),
        ),
        1,
    ):
        for i in a[:64]:
            if all(np.linalg.norm(goals[i] - goals[j]) > 0.12 for j in chosen):
                chosen.append(i)
            if len(chosen) >= count // 4 * rank:
                break
    if len(chosen) > count:
        chosen = chosen[:count]
    while len(chosen) < min(len(priority), count):
        norm = np.min(
            np.max(abs(goals[priority, None, :] - goals[chosen][None, :, :]), axis=2),
            axis=1,
        )
        j = int(priority[np.argmax(norm)])
        if norm.max() < 1e-10:
            break
        chosen.append(j)
    return goals[chosen]


def seed_paths(scene, d, start, goals):
    name = scene.scene
    old = d.parent.parent / "612_round9/i4"
    data = []
    for kind in ("g2", "two_dimensional"):
        parent = old / name / kind / "native25"
        data += [("previous:" + kind, read(parent / "dynamic_union.json")["vertices"])]
        for fn in ("rrt_union.json", "rrt_motion_union.json"):
            src = parent / fn
            if src.is_file():
                data.extend(
                    ("previous_roadmap:" + kind, row["valid_path"]["vertices"])
                    for row in read(src)["attempts"]
                    if row.get("valid_path")
                )
    if name == "height_clutter":
        src = old / "post_observation_reroute/expanded/new_route_reassessment.json"
        data.extend(
            ("previous_post_observation", x["route_vertices"])
            for x in read(src)["uncapped_edge_timing"]
        )
    permitted = {tuple(q.round(9)): q for q in goals}
    bank = {}
    for source, parts in data:
        ps = [np.asarray(q) for q in parts]
        g = tuple(ps[-1].round(9))
        if g not in permitted:
            continue
        ps[-1] = permitted[g]
        if np.max(abs(ps[0] - start)) < 1e-8:
            ps[0] = start
        else:
            ps = [start] + ps
        ps = [
            q.tolist()
            for i, q in enumerate(ps)
            if not i or np.max(abs(q - ps[i - 1])) > 1e-10
        ]
        bank[key(ps)] = (source, ps)
    return list(bank.values())


def run(root, name, code, samples=96, trials=2):
    d = root / STUDY / "612_round10/j3"
    base = d / name / code
    s = Scene(root, name)
    m = read(base / "metadata.json")
    with np.load(base / "map.npz") as z:
        state, start = z["state"], z["q_start"]
    with np.load(base / "goals.npz") as z:
        goals = z["q"]
    model = d.parent.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    au = ProfileAudit(s, model, "g2")
    au.stamp = m["source"].get(
        "last_fusion_ros_ns",
        m["source"].get(
            "native_grid_stamp_ns", m["source"].get("grid_header_ns", au.stamp)
        ),
    )
    au.grid(state)
    receipts = []
    byid = set()
    qgoals = representatives(au, start, goals)
    seeds = seed_paths(s, d, start, goals)
    hold = read(base / "goal_hold.json")
    facts = dict(
        scene=name,
        map=code,
        map_sha256=sha(base / "map.npz"),
        reference_library_sha256=au.library_sha,
        starting_map_ros_ns=au.stamp,
        starting_q=start.tolist(),
        additional_elapsed_s=m["elapsed_from_original_start_s"],
        table_sha256=sha(model),
        goal_hold_sha256=sha(base / "goal_hold.json"),
        screened_hold_count=len(goals),
        selected_initial_holds=len(qgoals),
        search_trials=[],
        best_id=None,
    )

    def dump():
        valid = [x for x in receipts if x.get("g2_verified")]
        best = min(valid, key=lambda x: x["g2_time_s"]) if valid else None
        facts["best_id"] = best["id"] if best else None
        facts["best_duration_s"] = best["g2_time_s"] if best else None
        facts["best_total_from_original_q0_s"] = (
            best["g2_time_s"] + m["elapsed_from_original_start_s"] if best else None
        )
        compressed(
            base / "route_candidates.json.gz", dict(**facts, candidates=receipts)
        )
        save_json(
            base / "route_result.json",
            dict(
                **facts,
                all_candidates=len(receipts),
                fully_issued_by_gcdf_vbc="separate_native_signing_required",
                status="retained_native_I2_trajectory_and_every_brake_tail"
                if valid
                else "no_certified_path_in_examined_set",
            ),
        )

    def offer(source, path, trial, estimate=None):
        pp = np.asarray(path)
        eid = key(path)
        if eid in byid:
            return
        byid.add(eid)
        ep, ea = goal_errors(s, pp[-1])
        row = dict(
            id=eid,
            source=source,
            vertices=pp.tolist(),
            g2_time_s=None,
            g2_verified=False,
            reason=None,
            original_goal_position_error_m=float(ep[0]),
            original_goal_orientation_error_rad=float(ea[0]),
        )
        if (
            ep[0] > s.goal["task_position_tolerance_m"]
            or ea[0] > s.goal["task_orientation_tolerance_rad"]
        ):
            raise ValueError("Source path does not reach the original goal tolerance")
        t = estimate if estimate is not None else trial.time_path(path)
        if np.isfinite(t):
            row["nominal_s"] = float(t)
        if not np.isfinite(t):
            row["reason"] = "I2_or_static_map_edge_refusal"
        elif t > 420.0:
            row["reason"] = "nominal_above_420s_not_expanded"
        else:
            try:
                parts = trial.certify(path)
            except ValueError as exc:
                row["reason"] = str(exc)
            else:
                exact = sum(p["prefix_s"] for p in parts)
                row.update(
                    g2_time_s=float(exact),
                    g2_verified=True,
                    prefixes=len(parts),
                    full_knots=sum(len(p["points"]) for p in parts),
                )
                if not receipts or exact < min(
                    (r["g2_time_s"] for r in receipts if r["g2_verified"]),
                    default=np.inf,
                ):
                    compressed(
                        base / "best_trajectory.json.gz",
                        dict(
                            map_sha256=facts["map_sha256"],
                            path_id=eid,
                            vertices=pp.tolist(),
                            segments=parts,
                        ),
                    )
        receipts.append(row)

    if not len(goals):
        facts.update(
            universal_wrist_bounds=hold["universal_ee_rigid_wrist_bounds"],
            unobserved_at_best_retained_pose=hold["fewest_unknown_given_no_occupied"],
        )
        dump()
        return
    trial = TimeSearch(au, state, seed=6201401)
    for source, paths in seeds:
        offer(source, paths, trial)
    # Bootstrap an actual path quickly. Keep multiple end-pose and clearance alternatives.
    for q in qgoals[: min(12, len(qgoals))]:
        offer("direct", np.vstack([start, q]), trial)
    dump()
    grad = FrozenGradient(s, state)
    try:
        genes = [ps for _, ps in seeds]
        for k in range(trials):
            strong = TimeSearch(
                au, state, seed=6201410 + k, joint_limit=0.46, gcdf_gradient=grad
            )
            gs = list(qgoals)
            offered = {tuple(q.round(9)) for q in gs}
            for path in genes:
                q = np.array(path[-1])
                b = tuple(q.round(9))
                if b not in offered:
                    gs.append(q)
                    offered.add(b)
            result = strong.solve(
                start,
                gs,
                seeds=genes,
                samples=samples if k == 0 else samples * 2,
                neighbors=8 if k == 0 else 10,
                smooth_rounds=2,
            )
            facts["search_trials"].append(
                dict(
                    seed=6201410 + k,
                    offered_goals=len(gs),
                    requested_samples=samples if k == 0 else samples * 2,
                    stats=result["stats"],
                    duration_s=result["duration_s"],
                    gradient_frozen_sha256=grad.receipt["checkpoint_sha256"],
                )
            )
            if result["vertices"]:
                offer(
                    "J2_time_roadmap_" + str(k),
                    result["vertices"],
                    strong,
                    result["duration_s"],
                )
                genes.append(result["vertices"])
            dump()
    finally:
        grad.close()
    if facts["best_id"]:
        best = next(x for x in receipts if x["id"] == facts["best_id"])
        times = speed_attribution(au, state, best["vertices"])
        compressed(base / "speed_intervals.json.gz", times)
        facts["limiting"] = distribution(times)
        dump()
    print(
        name,
        code,
        "certified",
        facts["best_duration_s"],
        "candidates",
        len(receipts),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--map", required=True)
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--trials", type=int, default=2)
    a = p.parse_args()
    run(a.workspace, a.scene, a.map, a.samples, a.trials)
