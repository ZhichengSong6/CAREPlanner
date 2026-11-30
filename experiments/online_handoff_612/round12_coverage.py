"""Finite witnessed reachability and optical coverage under both Round 12 rules."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from audit_mount_envelope import replay
from compute_fixed_mount_mask import RobotGeometry, distance
from j3_world_maps import world_map
from oracle_goal import Goal
from oracle_path import Certificates, LINKS, lattice
from oracle_ray_model import DepthOracle
from round11_layer_probe import STUDY, W
from unified_margin import UnifiedMargin


GROUPS = {
    "014_empty": ("014", "baseline"),
    "014_clutter": ("014", "height_clutter"),
    "010_empty": ("010", "baseline"),
}


def sampled_configurations(cert, state, seeds, count, rng):
    floors = np.full((len(LINKS), 2), .005)
    floors[0] = 0
    start = np.zeros(7)
    if cert.check(start, cert.body_pose(start)[0], state, floors):
        raise ValueError("Geometric sampling start rejected")
    accepted = [start]
    checked = 0
    # Retain the predecessor of each sample. The edge is checked at the
    # same 0.01 rad resolution used by the existing offline path certifier.
    predecessors = [-1]
    tree = cKDTree([start])
    tree_size = 1
    while len(accepted) < count:
        checked += 1
        if checked > 15 * count:
            raise RuntimeError("Reached the sample budget before obtaining enough certified poses")
        if len(accepted) - tree_size >= 256:
            tree = cKDTree(accepted)
            tree_size = len(accepted)
        if len(seeds) and rng.random() < .35:
            target = seeds[rng.integers(len(seeds))] + rng.normal(0., .12, 7)
        else:
            target = rng.uniform(cert.lower, cert.upper)
        _, index = tree.query(target)
        a = accepted[index]
        diff = target - a
        q = np.clip(a + min(1., .10 / max(1e-12, np.linalg.norm(diff))) * diff,
                    cert.lower, cert.upper)
        path = lattice(a, q)[1:]
        if np.array_equal(a, q) or any(cert.check(x, body, state, floors) is not None
                                     for x, body in zip(path, cert.body_pose(path))):
            continue
        accepted.append(q)
        predecessors.append(int(index))
        if len(accepted) % 5000 == 0:
            print("geometrically_reachable", len(accepted), "attempts", checked, flush=True)
    return np.asarray(accepted), np.asarray(predecessors), checked


def raster(optics, paths, workers):
    def batch(poses):
        body, heads = optics.frames(poses)
        plain = np.zeros(replay.N, dtype=bool)
        extension = np.zeros(replay.N, dtype=np.uint8)
        for parts, cameras in zip(body, heads):
            for head in cameras:
                states, _, _ = optics.map_rays(head, optics.rays(parts, head), no_return=extension)
                plain |= states == 1
        return plain, extension.astype(bool)
    corrected = np.zeros(replay.N, dtype=bool)
    strict = corrected.copy()
    block_size = 128
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (finite, no_return) in enumerate(pool.map(batch, (
                paths[i:i+block_size] for i in range(0,len(paths),block_size)))):
            strict |= finite
            corrected |= finite | no_return
            if (i+1) % 40 == 0:
                print("optical_poses", min((i+1)*block_size, len(paths)),
                      "strict", int(strict.sum()), "corrected", int(corrected.sum()), flush=True)
    return strict, corrected


def measured(root, old, case, scene):
    choices = [row for table in ("registered_windows.csv", "c5r/registered_windows.csv")
               for row in csv.DictReader((old / table).open())
               if row["status"] == "scored" and row["case"] == case and row["scene"] == scene]
    arrays = []
    for row in choices:
        metrics = Path(row["score"]).parent
        a = np.load(metrics / (row["tag"] + "_physical.npz"))
        arrays.append(a["q"])
    return np.concatenate(arrays), choices


def goal_bank(root, task, optics, archive, rng):
    pool = root / "outputs/phase_e_goal_sampling/phase_e_obstacle_goal_pool_30.json.gz"
    with gzip.open(pool) as f:
        row = next(r for r in json.load(f)["cases"] if r["case_id"] == "phase_e_goal_" + task)
    with ZipFile(archive) as z:
        stop = json.loads(z.read("run/goal_stop_status.json"))
    goal = object.__new__(Goal)
    goal.xyz = np.asarray(row["goal_position"])
    goal.rotation = Rotation.from_quat(row["goal_orientation"])
    goal.reference = np.asarray(row["terminal_best_q"])
    goal.distance = stop["position_tolerance_m"]
    goal.angle = stop["orientation_tolerance_rad"]
    goal.robot = optics.robot
    solutions = np.vstack((goal.reference, goal.sample_branches(rng.random((1024,15)))))
    pos, ang = goal.errors(solutions)
    return solutions[(pos <= goal.distance) & (ang <= goal.angle)]


def coverage(root, name, out, count, workers):
    old = root / STUDY / "task_sweep_handoff/612_round11"
    case, scene = GROUPS[name]
    robot = W / "src/arm_description/urdf/Arm.urdf"
    collision = robot.with_name("Arm_with_self_filter_collision.urdf")
    world = root / STUDY / "baseline/fixed/scenes" / (scene + ".world")
    optics = DepthOracle(robot, collision, world, 8)
    occupied = world_map(SimpleNamespace(meta={"world": str(world)}))[0] == 2
    domain = np.where(occupied, 2, 1).astype(np.uint8)
    braking = old.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    model = UnifiedMargin.load(braking, collision, optics.robot.joints)
    cert = Certificates(optics, model, {link:.005 for link in LINKS})
    past, windows = measured(root, old, case, scene)
    rng = np.random.default_rng(622140 + int(case))
    configs, parents, attempts = sampled_configurations(cert, domain, past, count, rng)
    paths = np.unique(np.vstack((configs, past)), axis=0)
    strict, corrected = raster(optics, paths, workers)
    strict &= ~occupied
    corrected &= ~occupied
    original = json.loads((old / "b/starting_map_comparison/modern_B2_first.json").read_text())
    prior = np.zeros(replay.N, dtype=bool)
    prior[original["prior_ids"]] = True
    tag = windows[0]["tag"]
    archive = next((root / ".runtime_tmp" / tag / "baseline/fixed/runtime").glob("*live_"+tag+".zip"))
    goals = goal_bank(root, case, optics, archive, rng)
    zero_margin = cert.margins(tuple(np.zeros(7)))
    geom = RobotGeometry(collision)
    frames = geom.poses(list(set(geom.geometry_by_link)-geom.fixed_links), goals)
    rows = []
    for i, (q, body) in enumerate(zip(goals, cert.body_pose(goals))):
        physical = cert.check(q, body, domain, np.full((len(LINKS),2), .005))
        if physical is not None:
            continue
        relevant = np.zeros(replay.N, dtype=bool)
        for link, frame in frames.items():
            for primitive in geom.geometry_by_link[link]:
                t = frame[i] @ primitive["origin"]
                local = (replay.COORDS-t[:3,3]) @ t[:3,:3]
                relevant |= distance(primitive, local) < zero_margin[LINKS.index(link),0]
        for rule, seen in (("strict",strict),("no_return",corrected)):
            missing = relevant & ~(seen | prior)
            rows.append(dict(ik=i, rule=rule, q=q.tolist(), required=int(relevant.sum()),
                             coverage=float(1.-missing.sum()/max(1,relevant.sum())),
                             missing=[dict(cell=int(k),height_m=float(replay.COORDS[k,2])) for k in np.flatnonzero(missing)]))
    z = replay.COORDS[:,2]
    bands = [dict(z0=float(level), z1=float(level+.25), strict=int((strict & (z>=level)&(z<level+.25)).sum()),
                  no_return=int((corrected & (z>=level)&(z<level+.25)).sum()))
             for level in np.arange(0., max(z)+.25,.25)]
    np.savez_compressed(out / (name+"_samples.npz"), q=configs, predecessor=parents,
                        strict=strict, no_return=corrected)
    result = dict(scene=name, sampling_attempts=attempts, connected_certified_samples=len(configs),
                  measured_frames=len(past), distinct_raster_poses=len(paths), raster_settings=optics.optics,
                  height_bands=bands, measured_windows=[r["tag"] for r in windows], goal_rows=rows,
                  goal_sample_total=len(goals), finite_search_not_global_proof=True,
                  best_goal_coverage={rule:max((r["coverage"] for r in rows if r["rule"]==rule),default=None)
                                      for rule in ("strict","no_return")})
    (out / (name+".json")).write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workspace", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("scene", choices=GROUPS)
    cli.add_argument("--count", type=int, default=20000)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    coverage(args.workspace, args.scene, args.output, args.count, args.workers)
