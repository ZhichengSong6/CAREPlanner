"""Rebuild the best witnessed preceding map and the exact terminal/approach blockers for the original goal."""

import argparse
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from compute_fixed_mount_mask import distance
from h4_certification import Contract
from h4_plan import SPEEDS, goal_errors, unknown_goal_bound
from h4_route_replay import measure, initial_last_seen
from h4_scene import Scene, replay
from oracle_exploration import read
from oracle_path import LINKS


def frozen_held_comparison(scene, contract):
    """Retain the initial and one-view IK search under the authenticated final hold rows."""
    if contract.name != "h2":
        raise ValueError("A frozen phase table is required")
    folder = scene.out / scene.scene
    qs = np.vstack([scene.branches, np.load(folder / "additional_goal_ik.npy")])
    held = [contract.rest(q) for q in qs]
    regimes = [("original", scene.grid, scene.map_info["states_file_sha256"])]
    for mode in ("native25", "exact_dda", "step10"):
        for name in ("g2", "h2"):
            file = folder / (name + "_" + mode) / "fastest_first_write.map.npz"
            if file.is_file():
                with np.load(file) as f:
                    regimes.append(
                        ("after_20623_" + name + "_" + mode, f["final"], sha(file))
                    )
    rows = []
    for key, grid, identity in regimes:
        ranked = []
        for i, req in enumerate(held):
            u, o = req.blocked(grid)
            if not req.issues and not len(o):
                ranked.append((len(u), i, u.tolist()))
        ranked.sort()
        rows.append(
            dict(
                map=key,
                source_sha256=identity,
                map_known=int(np.count_nonzero(grid)),
                IK_tested=len(qs),
                passes=sum(n == 0 for n, _, _ in ranked),
                best_unknown_count=ranked[0][0] if ranked else None,
                best_goal_id=ranked[0][1] if ranked else None,
                best_remaining_cells=ranked[0][2] if ranked else None,
            )
        )
    measured = scene.out.parent / "h2/held_endpoint_observations.json"
    save_json(
        folder / "frozen_held_only_diagnostic.json",
        dict(
            physical_table_sha256=contract.table.sha256,
            held_original_physics_summary_sha256=sha(measured),
            per_link_hold_r_m=contract.probed_margins(np.zeros(7), ("hold",))[
                1:, 0
            ].tolist(),
            maps=rows,
            scope="Static original-goal IK only. The same source table is used for full approaches separately.",
        ),
    )


def per_link(scene, contract, q, state):
    body = scene.optics.frames(np.atleast_2d(q))[0][0]
    margins = contract.probed_margins(np.zeros(7), ("hold",))
    out = []
    for i, link in enumerate(LINKS[1:], 1):
        rec = {}
        for kind, label in ((0, "UNKNOWN"), (2, "OCCUPIED")):
            ids = np.flatnonzero(state == kind)
            if not len(ids):
                rec[label] = None
                continue
            best = None
            for k, p in enumerate(scene.optics.robot.geometry_by_link[link]):
                n = scene.optics.links.index(link) + k
                t = body[n]
                sdf = distance(p, (replay.COORDS[ids] - t[:3, 3]) @ t[:3, :3])
                j = int(np.argmin(sdf))
                cell = int(ids[j])
                if best is None or sdf[j] < best["sdf_m"]:
                    r = float(margins[i, 0 if kind == 0 else 1])
                    best = dict(
                        flat=cell,
                        centre_m=replay.COORDS[cell].tolist(),
                        primitive=p["name"],
                        sdf_m=float(sdf[j]),
                        r_m=r,
                        signed_reserve_m=float(sdf[j] - r),
                    )
            rec[label] = best
        out.append(dict(link=link, closest=rec))
    return out


def audit(scene, contract, mode, variant):
    folder = scene.out / scene.scene / (contract.name + "_" + mode)
    source = folder / variant / "search.json" if variant else folder / "search.json"
    search = read(source)
    data = search["certifiable_goal_Pose_lower_blockers"]
    if data is None:
        return
    nodes = {n["id"]: np.array(n["q"]) for n in search["nodes"]}
    plan = []
    state = scene.grid.copy()
    q = scene.q0.copy()
    t = 0.0
    last = initial_last_seen(scene)
    for i, step in enumerate(data["after_actions"]):
        b = nodes[step]
        accepted = False
        for speed in (
            [data["after_action_speeds_rad_s"][i]]
            if "after_action_speeds_rad_s" in data
            else SPEEDS
        ):
            cert = contract.edge(q, b, speed)
            if not cert.allowed(state):
                continue
            next_seen = last.copy()
            z, receipt = measure(
                scene,
                contract,
                mode,
                state,
                q,
                b,
                speed,
                t,
                last_seen=next_seen,
                needed=cert.u,
            )
            if (
                not cert.allowed(z)
                or receipt["source_expiry_unconfirmed_required_centres"]
            ):
                continue
            plan.append(
                dict(
                    q=b.tolist(),
                    peak_rad_s=speed,
                    from_s=t,
                    to_s=receipt["all_exposures_fused_s"],
                    full_source_counts=receipt["source_head_packets"],
                    known_before=int(np.count_nonzero(state)),
                    known_after=int(np.count_nonzero(z)),
                )
            )
            q = b
            t = receipt["all_exposures_fused_s"]
            last = next_seen
            state = z
            accepted = True
            break
        if not accepted:
            raise ValueError("Could not reproduce the selected preceding native action")
    goal = nodes[data["goal_id"]]
    restore = contract.rest(goal).describe(state)
    f = set(k for k, _ in restore["unknown_cells_and_link_bits"])
    if f != set(data["flat"]):
        raise ValueError("Complete replay does not reproduce terminal blockers")
    answers = []
    for v in SPEEDS:
        r = contract.edge(q, goal, v)
        answers.append(r.describe(state))
    ep, ea = goal_errors(scene, goal)
    box = (
        scene.out / scene.scene / (contract.name + "_" + mode + "_goal_source_map.npz")
    )
    np.savez_compressed(box, state=state, preceding_q=q, task_q=goal)
    save_json(
        scene.out / scene.scene / (contract.name + "_" + mode + "_goal_approach.json"),
        dict(
            scene=scene.scene,
            mapper=mode,
            contract=contract.name,
            table_sha256=contract.table.sha256,
            source_graph_sha256=sha(source),
            original_task_xyz=scene.goal["goal_xyz"],
            quat_xyzw=scene.goal["goal_quat_xyzw"],
            joint_names=scene.optics.robot.joints,
            original_tolerance_m=scene.goal["task_position_tolerance_m"],
            original_orientation_tolerance_rad=scene.goal[
                "task_orientation_tolerance_rad"
            ],
            required_hold_s=scene.goal["task_required_hold_s"],
            discarded_long_free_evidence_policy="Un-timestamped initial free cells are guaranteed only since ROS zero; subsequent native intervals refresh observed cells.",
            final_q_candidate=goal.tolist(),
            fk_position_error_m=float(ep[0]),
            fk_orientation_error_rad=float(ea[0]),
            preceding_accepted_steps=plan,
            map_at_preceding_endpoint_sha256=sha(box),
            known=int(np.count_nonzero(state)),
            best_rest=restore,
            by_link=per_link(scene, contract, goal, state),
            full_approach_from_preceding_endpoint=answers,
            candidate_is_reachable_and_qualified=bool(search["shortest_found"]["task"]),
            remaining_IK_independent_unknowns_on_preceding_map=unknown_goal_bound(
                scene, contract, state
            ),
            finite_scope="This is the smallest observed static blocker set in the retained finite search, followed by direct physical approach checks under every listed velocity. Other IK branches and curved approaches remain.",
        ),
    )
    usable = [
        r for r in answers if not r["issues"] and not r["occupied_cells_and_link_bits"]
    ]
    print(
        scene.scene,
        contract.name,
        mode,
        len(f),
        len(plan),
        min((len(r["unknown_cells_and_link_bits"]) for r in usable), default=None),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--phase-table", type=Path)
    p.add_argument("--variant", default="certified_graph")
    p.add_argument("--frozen-held-compare", action="store_true")
    a = p.parse_args()
    s = Scene(a.workspace, a.scene)
    c = Contract(s, a.phase_table)
    if a.frozen_held_compare:
        frozen_held_comparison(s, c)
    else:
        audit(s, c, a.mode, a.variant)
