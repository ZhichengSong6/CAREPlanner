"""Certificate or open boxes for a union of blockers over the complete EE tolerance (independent of IK)."""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from collections import deque
from scipy.spatial.transform import Rotation
from calibrate_tracking_envelope import save_json, sha
from compute_fixed_mount_mask import distance
from h4_scene import Scene, replay
from i4_joint_gap import static_contract
from oracle_exploration import STUDY
from j3_route_search import compressed


def box_bounds(centre, width, xyz, cells):
    """Upper displacement of inverse-frame cell coordinates throughout a pose box."""
    h = width / 2.0
    delta_t = np.linalg.norm(h[:3])
    delta_a = np.linalg.norm(h[3:])
    return delta_t + 2.0 * np.sin(min(np.pi, delta_a) / 2.0) * np.linalg.norm(
        cells - (xyz + centre[:3]), axis=1
    )


def outside_ball(c, h, r):
    return float(np.linalg.norm(np.maximum(abs(c) - h, 0.0))) > r + 1.0e-12


def run(root, name, code, mode, budget):
    d = root / STUDY / "612_round10/j3" / name / code
    s = Scene(root, name)
    e, l = "EE_link", "wrist_link3"
    with np.load(d / "map.npz") as z:
        state = z["state"]
        start = z["q_start"]
    au, r = static_contract(
        s, d.parents[3] / "612_round9/i1/g2_measured_brake_envelope.json", "g2"
    )
    c0 = np.array(s.goal["goal_xyz"])
    R0 = Rotation.from_quat(s.goal["goal_quat_xyzw"]).as_matrix()
    pr = s.goal["task_position_tolerance_m"]
    ar = s.goal["task_orientation_tolerance_rad"]
    robot = s.optics.robot
    cur = e
    while cur != l:
        if robot.parents[cur].type != "fixed":
            raise ValueError("End solid is not rigidly attached")
        cur = robot.parents[cur].parent
    tf = robot.poses([e, l], s.q0)
    rel = np.linalg.inv(tf[e][0]) @ tf[l][0]
    pset = [(p, (rel @ p["origin"])) for p in robot.geometry_by_link[l]]
    select = np.flatnonzero(
        (state != 1) & (np.linalg.norm(replay.COORDS - c0, axis=1) < 0.27)
    )
    coords = replay.COORDS[select]
    radii = np.where(state[select] == 2, r[-1, 1], r[-1, 0])
    if mode == "wrist_approach":
        select = select[state[select] == 2]
        coords = replay.COORDS[select]
        wrists = [w for w in s.links if w.startswith("wrist_link")]
        tf = robot.poses(wrists, start)
        sd = []
        for link in wrists:
            for p in robot.geometry_by_link[link]:
                T = tf[link][0] @ p["origin"]
                sd.append(distance(p, (coords - T[:3, 3]) @ T[:3, :3]))
        radii = (
            np.minimum(np.min(sd, axis=0), 0.5 * np.sqrt(3.0) * 0.05 + 0.020) - 0.0024
        )
    normc = np.linalg.norm(coords - c0, axis=1)

    def gaps(c):
        R = R0 @ Rotation.from_rotvec(c[3:]).as_matrix()
        p = (coords - c0 - c[:3]) @ R
        return (
            np.min(
                [distance(part, (p - T[:3, 3]) @ T[:3, :3]) for part, T in pset], axis=0
            )
            - radii
        )

    # Cells whose *lower* bound at the nominal pose exceeds their margin cannot obstruct this covering proof.
    base = gaps(np.zeros(6))
    keep = base - (pr + 2 * np.sin(ar / 2.0) * normc) <= 1e-9
    select, coords, radii = select[keep], coords[keep], radii[keep]
    registry = {}
    vec = np.r_[np.ones(3) * pr, np.ones(3) * ar]

    def in_ball(x):
        return np.array([1.0 - np.dot(x[:3], x[:3]), 1.0 - np.dot(x[3:6], x[3:6])])

    def cq(x):
        pose = x[:6] * vec
        return np.r_[in_ball(x), gaps(pose) * 1000 - x[-1]]

    rng = np.random.default_rng(62019747)
    opt_witness = None
    if len(select):
        for k in range(24):
            x = np.zeros(6) if k == 0 else rng.normal(size=6)
            x[:3] /= max(1.0, np.linalg.norm(x[:3]))
            x[3:] /= max(1.0, np.linalg.norm(x[3:]))
            out = minimize(
                lambda u: -u[-1],
                np.r_[x, np.min(gaps(x * vec)) * 1000],
                method="SLSQP",
                bounds=[(-1.0, 1.0)] * 6 + [(-150.0, 200.0)],
                constraints=[dict(type="ineq", fun=cq)],
                options=dict(maxiter=100, ftol=1e-8),
            )
            p = out.x[:6].copy()
            # Project onto both closed balls and evaluate the true native primitive distances again.
            p[:3] /= max(1.0, np.linalg.norm(p[:3]) / (1.0 - 1e-10))
            p[3:] /= max(1.0, np.linalg.norm(p[3:]) / (1.0 - 1e-10))
            pos = p * vec
            qg = gaps(pos)
            registry[k] = float(qg.min())
            if qg.min() > 1e-8:
                opt_witness = dict(
                    relative_ee_translation_m=pos[:3].tolist(),
                    relative_rotvec_rad=pos[3:].tolist(),
                    min_clearance_over_contract_m=float(qg.min()),
                )
                break
    stack = deque([(np.zeros(6), 2 * vec, 1)])
    certs = []
    outside = 0
    witness = opt_witness
    n = 0
    while stack and n < budget and witness is None:
        c, w, label = stack.popleft()
        if outside_ball(c[:3], w[:3] / 2.0, pr) or outside_ball(c[3:], w[3:] / 2.0, ar):
            outside += 1
            continue
        n += 1
        g = gaps(c)
        if (
            np.all(g >= 1e-8)
            and np.linalg.norm(c[:3]) <= pr
            and np.linalg.norm(c[3:]) <= ar
        ):
            witness = dict(
                relative_ee_translation_m=c[:3].tolist(),
                relative_rotvec_rad=c[3:].tolist(),
                min_clearance_over_contract_m=float(g.min()) if len(g) else None,
            )
            break
        bound = g + box_bounds(c, w, c0, coords)
        if len(bound) and np.min(bound) < -1e-9:
            i = int(np.argmin(bound))
            certs.append(
                dict(
                    path=hex(label), cell=int(select[i]), upper_slack_m=float(bound[i])
                )
            )
            continue
        # The cell-to-goal lever bounds orientation sensitivity for the cells still capable of blocking here.
        rho = max(np.linalg.norm(coords - c0, axis=1), default=0.1) + pr
        axis = int(np.argmax(w * np.r_[np.ones(3), np.full(3, rho)]))
        ww = w.copy()
        ww[axis] *= 0.5
        v = np.zeros(6)
        v[axis] = ww[axis] * 0.5
        stack.extend([(c + v, ww, label * 2 + 1), (c - v, ww, label * 2)])
    certified = not stack and witness is None
    out = dict(
        scene=name,
        map=code,
        role=mode,
        translation_radius_m=pr,
        orientation_radius_rad=ar,
        root_map_sha256=sha(d / "map.npz"),
        margin_contract="known OCC/UNKNOWN per native hold"
        if mode == "hold"
        else "occupied measured wrist nominal, maximum 240 exact-state accepted prefix decreases",
        source_cells_after_safe_pruning=len(select),
        included_cells=select.tolist(),
        included_margins_m=radii.tolist(),
        optimizer_attempts_and_minimum_gaps_m=registry,
        expanded=n,
        outside_boxes=outside,
        proved_boxes=len(certs),
        pending_boxes=len(stack),
        whole_tolerance_excluded=certified,
        rigid_wrist_free_witness=witness,
        selected_occupied_or_unknown_cells_by_proven_subbox=dict(
            Counter(r["cell"] for r in certs)
        ),
        theorem="The rotation distance between two exponential-coordinate rotations is at most the Euclidean distance of the vectors (operator norm of the SO(3) left Jacobian is at most 1). Each checked primitive SDF is 1-Lipschitz. Binary cells are disjoint except their shared faces. A feasible rigid wrist pose alone has no IK or path guarantee.",
    )
    name = "rigid_" + mode
    save_json(d / (name + ".json"), out)
    compressed(d / (name + "_leaves.json.gz"), certs)
    print(
        mode,
        code,
        out["whole_tolerance_excluded"],
        n,
        len(select),
        out["pending_boxes"],
        witness,
        flush=True,
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", default="height_clutter")
    p.add_argument("--map", required=True)
    p.add_argument("--mode", choices=("hold", "wrist_approach"), default="hold")
    p.add_argument("--budget", type=int, default=50000)
    a = p.parse_args()
    run(a.workspace, a.scene, a.map, a.mode, a.budget)
