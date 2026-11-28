"""Exercise the frozen route planner and a causal finite-return search for D3."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np

from observation_feasibility import (
    CASE,
    CELL,
    DEFAULT_SENSOR_FRAMES,
    FrozenObservation,
    RobotGeometry,
    find_chain_joints,
    fixed_targets,
    kernel,
    read,
    replay,
    save,
    sha,
    valid,
    yaw_separators,
)


def frozen_imports(scene):
    for part in (
        "src/egocentric_arm_planner/scripts",
        "src/care_visibility_cdf/scripts",
        "scripts",
    ):
        sys.path.insert(0, str((scene.runtime / part).resolve()))


class ReturnModel:
    def __init__(self, root, scene):
        frozen_imports(scene)
        from v24_return_model import CAMERA
        from ray_prediction import body_hits

        self.directions, self.intersect = CAMERA, body_hits
        self.scene = scene
        self.parts = scene.body.primitives
        self.origins = np.stack([p["origin"] for p in self.parts])
        self.links = [p["link"] for p in self.parts]
        import zipfile

        with zipfile.ZipFile(scene.archive) as z:
            semantics = dict(
                r.split("=", 1)
                for r in z.read("run/runtime_semantics.txt").decode().splitlines()
                if "=" in r
            )
        world = Path(semantics["world_file"])
        self.world_sha = sha(world)
        self.shapes = []
        self.world_poses = []
        sdf = ElementTree.parse(world).getroot().find("world")
        includes = {k.text for k in sdf.findall("include/uri")}
        if includes != {"model://ground_plane", "model://sun"}:
            raise ValueError(includes)
        from tf.transformations import euler_matrix

        def pose(e):
            values = list(map(float, e.findtext("pose", "0 0 0 0 0 0").split()))
            t = euler_matrix(*values[3:])
            t[:3, 3] = values[:3]
            return t

        for model in sdf.findall("model"):
            for link in model.findall("link"):
                for col in link.findall("collision"):
                    el = list(col.find("geometry"))[0]
                    values = {k.tag: list(map(float, k.text.split())) for k in el}
                    dims = {k: v if len(v) > 1 else v[0] for k, v in values.items()}
                    if el.tag not in ("box", "cylinder", "sphere"):
                        raise ValueError(el.tag)
                    self.shapes.append(
                        dict(type=el.tag, geometry=SimpleNamespace(**dims))
                    )
                    self.world_poses.append(pose(model) @ pose(link) @ pose(col))

    def rays(self, q):
        s = self.scene
        optical = s.optical_poses(q)[0]
        transform = s.body.poses(set(self.links), q)
        body = np.stack([transform[l][0] for l in self.links]) @ self.origins
        all_rays = []
        for h, frame in enumerate(optical):
            o = frame[:3, 3]
            d = self.directions @ frame[:3, :3].T
            floor = np.divide(
                -o[2], d[:, 2], out=np.full(len(d), np.inf), where=d[:, 2] < 0
            )
            environment = np.minimum(
                floor, self.intersect(o, d, self.shapes, self.world_poses)
            )
            self_distance = self.intersect(o, d, self.parts, body)
            nearest = np.minimum(environment, self_distance)
            self_hit = self_distance < environment
            near = 0.15 / self.directions[:, 2]
            end = nearest - 0.025 * self_hit
            keep = (
                (nearest * self.directions[:, 2] >= 0.15)
                & (nearest * self.directions[:, 2] <= 0.75)
                & (nearest - 0.025 > near)
                & (end - near >= 0.05)
            )
            if not np.any(keep):
                continue
            a = np.zeros(
                keep.sum(),
                dtype=[
                    (k, "f4")
                    for k in ["x", "y", "z", "origin_x", "origin_y", "origin_z"]
                ]
                + [("hit", "u1"), ("sensor_id", "u1")],
            )
            for j, axis in enumerate("xyz"):
                a["origin_" + axis] = o[j] + near[keep] * d[keep, j]
                a[axis] = o[j] + end[keep] * d[keep, j]
            a["sensor_id"] = h
            a["hit"] = ~self_hit[keep]
            all_rays.append(a)
        return all_rays

    def at(self, q):
        ray_sets = self.rays(q)
        if not ray_sets:
            return np.zeros(len(self.scene.grid), bool), np.array([], int)
        return replay.integrate(np.concatenate(ray_sets))


def local_track(scene, a, b, grid, ds=0.006):
    n = max(1, int(np.ceil(max(abs(b - a)) / ds)))
    q = np.linspace(a, b, n + 1)
    c = scene.clearance(q, grid)
    ids = np.flatnonzero(~valid(c))
    if len(ids):
        i = int(ids[0])
        u = int(c[i, 4])
        return dict(
            passed=False,
            first_invalid_sample=i,
            samples=n + 1,
            last_q=q[max(0, i - 1)],
            first_q=q[i],
            clearance=c[i],
            limiting_center=replay.COORDS[u] if u >= 0 else None,
        )
    return dict(
        passed=True,
        samples=n + 1,
        last_q=b,
        min_unknown_m=c[:, 0].min(),
        min_occupied_m=c[:, 1].min(),
    )


def existing_planner(scene, targets):
    """Run the archived deployed numeric roadmap with original calibrated robot and the frozen map."""
    frozen_imports(scene)
    from known_roadmap_route import calibration
    from known_ground import load_robot_frames
    import roadmap_numeric_worker as worker

    robot, joints, frames, rotations = load_robot_frames(str(scene.body.path))
    kin = SimpleNamespace(frames=frames, rotations=rotations)
    planner = SimpleNamespace(
        roadmap_body=SimpleNamespace(
            task_model=SimpleNamespace(kinematics=kin), primitives=scene.body.primitives
        )
    )
    runtime = SimpleNamespace(
        sensor_chains=[
            find_chain_joints(scene.optical_robot, "base_link", f)
            for f in DEFAULT_SENSOR_FRAMES
        ],
        task_ee_chain=find_chain_joints(scene.optical_robot, "base_link", "EE_link"),
        q_min_np=scene.lo,
        q_max_np=scene.hi,
    )
    state = worker.unpack_calibration(calibration(planner, runtime))
    bank = worker.geometry_roadmap()
    # The archived guide bank also includes the positive outer planes. The recorded
    # confidence service did not supply those cells; leave them UNKNOWN.
    guide = np.asarray(bank[1])
    ijk = np.rint((guide - replay.LO) / CELL).astype(int)
    inside = np.all((ijk >= 0) & (ijk < replay.SHAPE), axis=1)
    ids = np.ravel_multi_index(ijk[inside].T, tuple(replay.SHAPE))
    if len(np.unique(ids)) != len(scene.grid) or not np.allclose(
        guide[inside], replay.COORDS[ids]
    ):
        raise ValueError("Roadmap does not cover the recorded grid")
    frozen = np.ones(len(guide), np.uint8)
    frozen[inside] = scene.grid[ids]
    # Measured terminal velocity is brought to zero with the deployed directional acceleration bound.
    accel = np.asarray(bank[5])
    if accel.shape != (7,):
        raise ValueError(accel)
    stop = scene.q0 + scene.dq * abs(scene.dq) / (2 * accel)
    ans = []
    for dest in targets:
        q = np.asarray(dest)
        pose = RobotGeometry.poses(scene.optics_kin, ["EE_link"], q)["EE_link"][0]
        result = worker.search_graph(
            state,
            scene.q0,
            stop,
            accel,
            np.atleast_2d(q),
            frozen == 0,
            frozen == 2,
            (pose[:3, 3], pose[:3, :3]),
            SimpleNamespace(
                nom_hfov=55.0,
                nom_vfov=72.0,
                nom_z_min=0.15,
                nom_z_max=0.75,
                surface_points=[],
            ).__dict__,
        )
        route = result.get("route")
        record = dict(q_target=q, returned_route=route is not None, search=result)
        if route:
            endpoint = np.asarray(route["terminal"])
            record["joint_distance_to_requested_inf"] = np.max(abs(q - endpoint))
            record["whole_voxel_margins_at_returned_terminal_m"] = scene.margins(
                endpoint
            )[0]
        ans.append(record)
    return dict(
        code_sha=sha(Path(worker.__file__)),
        start=scene.q0,
        stopped=stop,
        accel=accel,
        routes=ans,
    )


def beam(scene, root, rounds, seed):
    """Each hypothetical ray writes only after its branch has reached the observation pose."""
    rng = np.random.default_rng(seed)
    sensor = ReturnModel(root, scene)
    root_mask = scene.grid
    start = scene.q0
    work = Counter()
    initial = dict(
        q=start, grid=root_mask, path=[], score=float(scene.margins(start).max())
    )
    states = [initial]
    best = initial
    seen = set()
    levels = []
    view_hits = []
    for k in range(1, rounds + 1):
        choices = []
        for ix, parent in enumerate(states):
            p = parent["q"]
            grid = parent["grid"]
            diff = 0.001 * np.eye(7)
            slopes = (scene.margins(p + diff) - scene.margins(p - diff)).T / 0.002
            dirs = rng.normal(size=(70, 7))
            dirs = np.vstack(
                [
                    dirs,
                    slopes,
                    slopes.repeat(5, axis=0) + rng.normal(size=(40, 7)) * 0.10,
                    np.eye(7),
                    -np.eye(7),
                ]
            )
            dirs /= np.maximum(np.max(abs(dirs), axis=1, keepdims=True), 1e-10)
            x = np.clip(p + dirs * 0.05, scene.lo, scene.hi)
            c = scene.clearance(
                np.concatenate([p + (x - p) * f for f in (0.25, 0.5, 0.75, 1)]), grid
            )
            ok = np.all(valid(c).reshape(4, len(x)), axis=0)
            work["considered_local_edges"] += len(x)
            work["point_geometry_edge_survivors"] += int(ok.sum())
            if not ok.any():
                continue
            x = x[ok]
            m = scene.margins(x)
            merit = m.max(axis=1)
            for i in np.argsort(-merit)[:10]:
                choices.append((float(merit[i]), ix, x[i], int(np.argmax(m[i]))))
        ordered = sorted(choices, key=lambda a: -a[0])
        accepted = []
        for score, ix, q, head in ordered:
            # Keep multiple basins; visited states belong to a particular parent map.
            prior = states[ix]
            key = (tuple(np.round(q / 0.04).astype(int)), hash(prior["grid"].tobytes()))
            if key in seen or any(max(abs(q - z["q"])) < 0.073 for z in accepted):
                continue
            seen.add(key)
            edge = local_track(scene, prior["q"], q, prior["grid"])
            if not edge["passed"]:
                continue
            work["projected_poses"] += 1
            free, hits = sensor.at(q)
            later = prior["grid"].copy()
            supported = free & (later == 1)
            later[supported] = 0
            later[hits] = 2
            item = dict(
                q=q,
                grid=later,
                score=score,
                path=prior["path"]
                + [
                    dict(
                        q=q,
                        head=head,
                        G_m=score,
                        point_geometry=edge,
                        simulated_new_free=int(supported.sum()),
                        simulated_target_traversal=bool(free[scene.target_id]),
                        simulated_target_hit=bool(scene.target_id in hits),
                    )
                ],
            )
            accepted.append(item)
            if score > best["score"]:
                best = item
            if score >= 0:
                los = scene.line_of_sight(q, head, prior["grid"])
                if not any(
                    los[t]
                    for t in (
                        "center_self",
                        "corners_self",
                        "center_occupied",
                        "corners_occupied",
                    )
                ):
                    view_hits.append(item)
                    break
            if len(accepted) >= 7:
                break
        levels.append(dict(level=k, survivors=len(accepted), best_m=best["score"]))
        if view_hits or not accepted:
            break
        states = accepted
    finish = view_hits[0] if view_hits else best
    return dict(
        model="finite simulated first returns, clipped at body/scene/floor, original 0.15–0.75 m adapter and grid integrator; candidate edges geometrically screened prior to simulated acquisition",
        physical_map_never_modified=True,
        source_world_sha=sensor.world_sha,
        seed=seed,
        step_inf=0.05,
        qualified_native_path=False,
        reached_full_optical_pose=bool(view_hits),
        work=work,
        levels=levels,
        terminal_q=finish["q"],
        max_G_m=finish["score"],
        route=finish["path"],
        model_separators_at_terminal=yaw_separators(scene, finish["grid"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["roadmap", "beam"], required=True)
    p.add_argument("--target", type=int)
    p.add_argument("--levels", type=int, default=44)
    a = p.parse_args()
    root = a.workspace.resolve()
    out = a.output.resolve()
    for r in fixed_targets(root / CASE / "612_round3/funnel"):
        k = r["target"]
        if a.target and a.target != k:
            continue
        s = FrozenObservation(root, r, kernel(root, root / ".runtime_tmp/c614d3"))
        if a.mode == "beam":
            save(out / ("simulated_%d.json" % k), beam(s, root, a.levels, 6141140 + k))
        else:
            files = [out / ("%s_%d.json" % (kind, k)) for kind in ("pose", "component")]
            heads = [h for f in files for h in read(f)["heads"]]
            ts = [w["q"] for h in heads for w in h["endpoints"]]
            if not ts:
                ts = [
                    max(heads, key=lambda h: h["best_admissible_G_m"])[
                        "best_admissible_q"
                    ]
                ]
            targets = np.unique(np.round(ts, 12), axis=0)
            result = existing_planner(s, targets)
            result["straight_edges"] = [
                local_track(s, s.q0, q, s.grid) for q in targets
            ]
            save(out / ("roadmap_%d.json" % k), result)
