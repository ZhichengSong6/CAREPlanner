"""Screen original and newly sampled goal-tolerance joint poses against each frozen J3 map."""

import argparse
from pathlib import Path
import gzip, json
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from h4_scene import Scene
from h4_plan import goal_errors, unknown_goal_bound
from i4_joint_gap import static_contract
from i4_reroute_after_observation import null_direction
from oracle_goal import Goal
from oracle_exploration import STUDY, read
from calibrate_tracking_envelope import save_json, sha


def pose_bank(root, batches=8, per_seed=2048):
    d = root / STUDY / "612_round10/j3"
    old = d.parent.parent / "612_round9/i4"
    scene = Scene(root, "height_clutter")
    scene_bank = np.vstack(
        [scene.branches, np.load(scene.out / scene.scene / "additional_goal_ik.npy")]
    )
    existing = read(old / "post_observation_reroute/target_reselection.json")
    extra = np.array([x["q"] for x in existing["best_new_candidates"]])
    bank = [scene_bank, extra]
    seeds = []
    g = object.__new__(Goal)
    g.robot = scene.optics.robot
    g.xyz = np.array(scene.goal["goal_xyz"])
    g.reference = np.array(scene.goal["q_goal"])
    g.rotation = Rotation.from_quat(scene.goal["goal_quat_xyzw"])
    g.distance = scene.goal["task_position_tolerance_m"]
    g.angle = scene.goal["task_orientation_tolerance_rad"]
    for k in range(batches):
        seed = 62019511 + k
        rng = np.random.default_rng(seed)
        x = rng.random((256, 15))
        x[::2, 13:] = rng.uniform(0.94, 1.0, size=(128, 2)) / np.array([0.85, 0.8])
        q = g.sample_branches(x)
        pos, ang = goal_errors(scene, q)
        ok = (pos <= g.distance) & (ang <= g.angle)
        bank.append(q[ok])
        seeds.append(dict(seed=seed, drawn=len(q), within=int(np.sum(ok))))
    with gzip.open(old / "height_clutter/g2/native25/terminal.jsonl.gz", "rt") as f:
        eligible = [x for x in json.load(f) if not x["terminal"]["issues"]]
    rng = np.random.default_rng(62019747)
    local_count = 0
    local_ok = 0
    for item in eligible:
        q = np.asarray(item["q"])
        v = null_direction(scene, q)
        x = q + rng.normal(size=(per_seed, 7)) * rng.choice(
            [0.004, 0.010, 0.025, 0.055, 0.11, 0.2], size=(per_seed, 1)
        )
        x += rng.uniform(-0.45, 0.45, (per_seed, 1)) * v
        x = x[np.all((x >= scene.cert.lower) & (x <= scene.cert.upper), axis=1)]
        pos, ang = goal_errors(scene, x)
        within = (pos <= g.distance) & (ang <= g.angle)
        local_count += per_seed
        local_ok += np.count_nonzero(within)
        bank.append(x[within])
    allq = np.unique(np.round(np.vstack(bank), 11), axis=0)
    e, a = goal_errors(scene, allq)
    ok = (e <= g.distance) & (a <= g.angle)
    allq, e, a = allq[ok], e[ok], a[ok]
    np.savez_compressed(d / "goal_bank.npz", q=allq, position_error=e, angle_error=a)
    save_json(
        d / "goal_bank.json",
        dict(
            sha256=sha(d / "goal_bank.npz"),
            old_total=len(scene_bank),
            old_additional=len(extra),
            global_random_damped_IK_seeds=seeds,
            local_seed=62019747,
            local_previously_physical_seeds=len(eligible),
            local_perturbations=local_count,
            local_in_goal_tolerance=int(local_ok),
            unique=len(allq),
            target_xyz_m=g.xyz.tolist(),
            target_quaternion_xyzw=scene.goal["goal_quat_xyzw"],
            position_tolerance_m=g.distance,
            angle_tolerance_rad=g.angle,
            collision_screening="Per scene, world collision and native map admission are checked separately.",
        ),
    )
    return allq


class Held:
    def __init__(self, r):
        self.r = r

    def probed_margins(self, *ignored):
        return np.tile(self.r, (2, 1)).T


def screen(root, scene_name):
    d = root / STUDY / "612_round10/j3"
    s = Scene(root, scene_name)
    model = d.parent.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    c, r = static_contract(s, model, "g2")
    codes = ("B1", "B2", "B3")
    maps = {k: np.load(d / scene_name / k / "map.npz")["state"] for k in codes}
    with np.load(d / "goal_bank.npz") as f:
        qs = f["q"]
    passed = {k: [] for k in codes}
    physical = []
    rows = {k: [] for k in codes}
    counts = Counter()
    for i, q in enumerate(qs):
        req = c.rest(q, r)
        if req.issues:
            counts[",".join(req.issues)] += 1
            continue
        physical.append(i)
        for k, state in maps.items():
            u, o = req.blocked(state)
            if not len(u) and not len(o):
                passed[k].append(i)
            rows[k].append((i, len(u), len(o)))
    for k, state in maps.items():
        path = d / scene_name / k
        meta = read(path / "metadata.json")
        # The wrist3 link and EE form a rigid body. A single upper bound below the
        # true margin excludes every terminal joint pose, including undiscovered IKs.
        bounds = {}
        for label, val, margin in [("UNKNOWN", 0, r[:, 0]), ("OCCUPIED", 2, r[:, 1])]:
            b = unknown_goal_bound(s, Held(margin), np.where(state == val, 0, 1))
            bounds[label] = dict(
                centres_tested=int(np.sum(state == val)),
                radius_m=float(margin[-1]),
                all_ik_blockers=b["all_ik_blockers"],
                theorem=b["theorem"],
            )
        np.savez_compressed(
            path / "goals.npz",
            indices=np.array(passed[k], int),
            q=qs[passed[k]],
            all_physical=np.array(physical, int),
            physical_candidate_cells=np.array(rows[k], int).reshape(-1, 3),
        )
        legal = np.array([u for _, u, o in rows[k] if o == 0], int)
        save_json(
            path / "goal_hold.json",
            dict(
                goal_bank_sha256=sha(d / "goal_bank.npz"),
                goals_sha256=sha(path / "goals.npz"),
                envelope_sha256=sha(model),
                native_map_sha256=meta["map_npz_sha256"],
                goal_in_tolerance=len(qs),
                legal_static_geometry=len(physical),
                judged_physical_rejections=dict(counts),
                qualified_holds=len(passed[k]),
                holds_without_known_occupied_conflict=int(len(legal)),
                fewest_unknown_given_no_occupied=int(np.min(legal))
                if len(legal)
                else None,
                universal_ee_rigid_wrist_bounds=bounds,
            ),
        )
        print(
            scene_name,
            k,
            len(qs),
            len(physical),
            len(passed[k]),
            bounds["UNKNOWN"]["all_ik_blockers"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene")
    p.add_argument("--bank", action="store_true")
    a = p.parse_args()
    if a.bank:
        pose_bank(a.workspace)
    if a.scene:
        screen(a.workspace, a.scene)
