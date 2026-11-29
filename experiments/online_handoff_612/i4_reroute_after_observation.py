"""Re-evaluate tolerated case014 goals after the best causal observation chain has found occupied cells."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from calibrate_tracking_envelope import save_json, sha
from compute_fixed_mount_mask import distance
from h4_plan import goal_errors, unknown_goal_bound
from h4_scene import Scene, replay
from i4_joint_gap import static_contract
from i4_dynamic_gap import ProfileAudit
from certified_speed_profile import edge_profile
from oracle_exploration import read, STUDY


def null_direction(scene, q):
    eps = 1e-5
    ee = scene.optics.robot.poses(["EE_link"], np.vstack([q, q + eps * np.eye(7)]))[
        "EE_link"
    ]
    dx = (ee[1:, :3, 3] - ee[0, :3, 3]) / eps
    dw = (
        Rotation.from_matrix(ee[1:, :3, :3]) * Rotation.from_matrix(ee[0, :3, :3]).inv()
    ).as_rotvec() / eps
    return np.linalg.svd(np.column_stack([dx, dw]).T, full_matrices=True)[2][-1]


def wrist_cell_distance(scene, q, centres):
    model = scene.optics.robot
    link = "wrist_link1"
    to = model.poses([link], q)[link]
    result = np.full((len(q), len(centres)), np.inf)
    for primitive in model.geometry_by_link[link]:
        tf = to @ primitive["origin"]
        local = np.einsum(
            "nci,nij->ncj", centres[None] - tf[:, None, :3, 3], tf[:, :3, :3]
        )
        result = np.minimum(result, distance(primitive, local))
    return result


def run(root, seed=61919747, samples=2048):
    scene = Scene(root, "height_clutter")
    d = root / STUDY / "612_round9"
    original = d / "i4/height_clutter/g2/native25"
    folder = d / "i4/post_observation_reroute"
    c, r = static_contract(scene, d / "i1/g2_measured_brake_envelope.json", "g2")
    old = json.load(gzip.open(original / "terminal.jsonl.gz", "rt"))
    new = json.load(gzip.open(folder / "terminal.jsonl.gz", "rt"))
    topology = read(original / "cross_checked_search.json")
    with np.load(folder / "state.npz") as f:
        latest = f["state"]
    ids = topology["best_validated"]["after"]["native25"]["occupied_ids"]
    centres = replay.COORDS[ids]
    if len(ids) != 2 or not np.all(latest[ids] == 2):
        raise ValueError("Previous required cells must have been witnessed as occupied")
    previous = []
    for a, b in zip(old, new):
        if a["ik"] != b["ik"] or a["q"] != b["q"]:
            raise ValueError("Mismatched archived IK")
        if a["geometry_ok"]:
            previous.append(
                dict(
                    ik=a["ik"],
                    blocked_by=[
                        dict(
                            flat=k,
                            links=[
                                l
                                for i, l in enumerate(["base_link"] + scene.links)
                                if mask & (1 << i)
                            ],
                        )
                        for k, mask in b["terminal"]["occupied_cells_and_link_bits"]
                    ],
                )
            )

    # Only the terminal rigidly attached wrist can support this simple all-IK argument.
    # Relabeling OCCUPIED centres for this distance query does not alter a map or safety decision.
    class RigidOccupied:
        def probed_margins(self, *args):
            return np.column_stack([r[:, 1], r[:, 1]])

    selector = np.ones_like(latest)
    selector[latest == 2] = 0
    proof = unknown_goal_bound(scene, RigidOccupied(), selector)
    seeds = [row for row in old if not row["terminal"]["issues"]]
    rng = np.random.default_rng(seed)
    stats = Counter()
    eligible = []
    proposals = []
    # Original legal branches plus redundancy-preserving perturbations open a
    # new search domain; q tolerance, full collision geometry and occupied
    # inflation are rechecked on every surviving joint configuration.
    levels = np.array([0.004, 0.010, 0.025, 0.055, 0.11, 0.2])
    ri = 1 + scene.links.index("wrist_link1")
    for row in seeds:
        q = np.asarray(row["q"])
        v = null_direction(scene, q)
        pts = q + rng.normal(size=(samples, 7)) * rng.choice(levels, size=(samples, 1))
        pts += rng.uniform(-0.45, 0.45, size=(samples, 1)) * v
        ok = np.all((pts >= scene.cert.lower) & (pts <= scene.cert.upper), axis=1)
        stats["drawn"] += len(pts)
        pts = pts[ok]
        stats["in_joint_limits"] += len(pts)
        ep, ea = goal_errors(scene, pts)
        ok = (ep <= scene.goal["task_position_tolerance_m"]) & (
            ea <= scene.goal["task_orientation_tolerance_rad"]
        )
        pts = pts[ok]
        stats["inside_goal_tolerances"] += len(pts)
        if len(pts):
            dist = wrist_cell_distance(scene, pts, centres)
            for p, sdf in zip(
                pts[np.all(dist >= r[ri, 1] - 1e-10, axis=1)],
                dist[np.all(dist >= r[ri, 1] - 1e-10, axis=1)],
            ):
                proposals.append((float(np.min(sdf) - r[ri, 1]), row["ik"], p))
    stats["two_occupied_wrist_filter_pass"] = len(proposals)
    proposals.sort(key=lambda x: -x[0])
    for slack, k, p in proposals[:8192]:
        item = c.rest(p, r)
        u, o = item.blocked(latest)
        stats["full_geometry_tested"] += 1
        if not item.issues and not len(o):
            eligible.append(
                dict(
                    source_ik=k,
                    q=p.tolist(),
                    wrist_two_centres_spare_m=slack,
                    terminal=item.describe(latest),
                    ep_ea=[float(e[0]) for e in goal_errors(scene, p)],
                )
            )
        else:
            stats["failed_" + (item.issues or ("occupied",))[0]] += 1
    eligible.sort(key=lambda x: len(x["terminal"]["unknown_cells_and_link_bits"]))
    out = dict(
        graph_endpoint_sha256=sha(original / "retimed_endpoint.maps.npz"),
        source_table_sha256=sha(d / "i1/g2_measured_brake_envelope.json"),
        post_observation_time_s=topology["best_validated"]["t"],
        originally_admissible_terminal_failures=previous,
        all_archived_goal_count=len(old),
        on_post_observation_map_admissible=sum(x["geometry_ok"] for x in new),
        before_known_occupied_at_targets=ids,
        additional_sampling_seed=seed,
        samples_per_initial_branch=samples,
        initial_branches=len(seeds),
        counts=dict(stats),
        fresh_terminal_candidates_ignoring_UNKNOWN=len(eligible),
        full_contract_passed_at_hold=sum(x["terminal"]["passes"] for x in eligible),
        all_ik_rigid_wrist3_occupied_bound=dict(
            occupied_centres=len(np.flatnonzero(latest == 2)),
            hold_radius_including_occupied_inflation_m=proof["hold_radius_m"],
            all_ik_blockers=proof["all_ik_blockers"],
            theorem=proof["theorem"],
        ),
        best_new_candidates=eligible[:24],
        sample_domains="Joint Gaussian 0.004–0.2 rad plus a ±0.45 rad linearized Jacobian-null perturbation of each previously physically feasible archived configuration; original tolerance reapplied. The stated 8192 full geometry limit bounds runtime.",
        wrist1_two_occupied_threshold_m=float(r[ri, 1]),
        actual_state_counts={
            str(v): int(np.count_nonzero(latest == v)) for v in (0, 1, 2)
        },
    )
    save_json(folder / "target_reselection.json", out)
    print(
        dict(counts=stats, admissible=len(eligible), rigid=proof["all_ik_blockers"]),
        flush=True,
    )
    return out


def audit_routes(root):
    scene = Scene(root, "height_clutter")
    d = root / STUDY / "612_round9"
    folder = d / "i4/post_observation_reroute/expanded"
    table = d / "i1/g2_measured_brake_envelope.json"
    au = ProfileAudit(scene, table, "g2")
    with np.load(folder / "state.npz") as f:
        state = f["state"].copy()
    seen = set()
    proposals = []
    runs = []
    for f in [folder / "rrt_union.json", folder / "rrt_motion_union.json"]:
        r = read(f)
        routes = [a["valid_path"] for a in r["attempts"] if "valid_path" in a]
        runs.append(
            dict(
                file=f.name,
                source_sha256=sha(f),
                iterations_per_tree_pair=r["iterations_per_tree_pair"],
                attempted=len(r["attempts"]),
                passing_static=len(routes),
                distinct_edges=r["unique_edges"],
                search_construction_speed_rad_s=r["construction_joint_vcap_rad_s"],
            )
        )
        for x in routes:
            key = tuple(tuple(np.round(q, 12)) for q in x["vertices"])
            if key not in seen:
                proposals.append(x)
                seen.add(key)
    rows = []
    for x in proposals:
        details = {}
        for label in (
            "actual_endpoint_map",
            "only_static_gap_assumed_free",
            "all_unknown_assumed_free",
        ):
            grid = state.copy()
            if label == "all_unknown_assumed_free":
                grid[grid == 0] = 1
            elif label == "only_static_gap_assumed_free":
                if np.any(grid[x["union"]] != 0):
                    raise ValueError("Static gap includes known cells")
                grid[x["union"]] = 1
            au.grid(grid)
            edges = []
            why = None
            for a, b in zip(x["vertices"], x["vertices"][1:]):
                a, b = np.asarray(a), np.asarray(b)
                if np.allclose(a, b, rtol=0, atol=1.0e-12):
                    continue
                try:
                    _, v, ts, _ = edge_profile(
                        a, b, au.table, au.distances, 0.46, 0.5, 0.02, lambda: None
                    )
                except (ValueError, RuntimeError) as exc:
                    why = str(exc)
                    break
                edges.append(
                    dict(
                        duration_s=float(ts[-1]),
                        minimum_moving_path_speed_rad_s=float(np.min(v[v > 0.0])),
                        peak_path_speed_rad_s=float(np.max(v)),
                    )
                )
            details[label] = dict(
                geometrically_time_parameterised=why is None,
                estimated_motion_s=sum(e["duration_s"] for e in edges)
                if why is None
                else None,
                first_failed_edge=len(edges) if why else None,
                failure=why,
                edges=edges,
            )
        rows.append(
            dict(
                ik=x["ik"],
                static_terminal_cells=len(x["terminal"]),
                static_union_cells=len(x["union"]),
                route_vertices=x["vertices"],
                checks=details,
            )
        )
    dy = read(folder / "dynamic_union.json")
    result = dict(
        source_occupancy_sha256=sha(folder / "state.npz"),
        production_library_sha256=au.library_sha,
        main_gap_sha256=sha(folder / "dynamic_union.json"),
        rrt=runs,
        unique_route_count=len(rows),
        uncapped_edge_timing=rows,
        audit_work_budget="Whole profiles longer than 420 s and single edges longer than 3600 s are ordinarily left unexpanded. Here the nominal path timing is independently evaluated even beyond those limits, with all observed occupied cells retained. Per-knot native wire certification is separate.",
        best_static_union=len(dy["hypothetically_free"]),
        best_static_terminal=len(dy["terminal"]),
        main_approach_full_motion_certified=dy["conditional_speed_profile_supported"],
        source_certified=dy["source_map_verified_without_inference"],
    )
    save_json(folder / "new_route_reassessment.json", result)
    print(
        [
            (r["ik"], r["checks"]["all_unknown_assumed_free"]["estimated_motion_s"])
            for r in rows
        ],
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--routes", action="store_true")
    a = p.parse_args()
    if a.routes:
        audit_routes(a.workspace)
    else:
        run(a.workspace)
