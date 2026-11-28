"""D3 frozen-map, eight-head observation feasibility in the measured case014 windows."""

import argparse
from collections import Counter
import csv
import ctypes
import hashlib
import io
import itertools
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from compute_fixed_mount_mask import RobotGeometry, distance
from audit_mount_envelope import replay
from unknown_distance_tracking import measured_evidence
from validate_visibility_oracle import DEFAULT_SENSOR_FRAMES, find_chain_joints
from check_visibility_self_occlusion import raycast_self_occlusion_many
from urdf_parser_py.urdf import URDF


FOLDER = Path(__file__).resolve().parent
CASE = Path("outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
MARGIN = 0.00075
CELL = 0.05
HALF = CELL / 2
CAP = 0.045
RAY_ARGS = SimpleNamespace(
    min_ray_length=1e-4,
    ray_start_offset=0.03,
    point_end_offset=0.005,
    ignore_start_inside=True,
    min_hit_distance=0.0,
    ignore_links=[],
)
CORNERS = np.asarray(list(itertools.product((-HALF, HALF), repeat=3)))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)

    def scalar(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        return x.item()

    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=scalar) + "\n")


def fixed_targets(funnel):
    occurrences = {}
    for path in sorted(funnel.glob("c613s*.json")):
        for r in read(path)["requests"]:
            if (
                not r["native_granted"]
                or not r.get("old_token")
                or not r.get("terminal_ros_s")
            ):
                continue
            points = {tuple(np.round(pt, 5)) for pt in r.get("blocked_points", [])}
            for pt in sorted(points):
                occurrences.setdefault(pt, []).append(r)
    if len(occurrences) < 3:
        raise ValueError("Three distinct recorded blockers are required")
    by_frequency = min(occurrences, key=lambda p: (-len(occurrences[p]), p))
    lower = [pt for pt in occurrences if pt[2] < by_frequency[2]]
    higher = [pt for pt in occurrences if pt[2] > by_frequency[2]]
    points = [
        by_frequency,
        min(lower, key=lambda p: (p[2], -len(occurrences[p]), p)),
        min(higher, key=lambda p: (-p[2], -len(occurrences[p]), p)),
    ]
    choices = []
    for index, pt in enumerate(points):
        v = occurrences[pt][0]
        choices.append(
            dict(
                target=index + 1,
                center=list(pt),
                occurrences=len(occurrences[pt]),
                request=v["request_id"],
                tag=v["tag"],
                epoch=v["mode_epoch"],
                token=v["old_token"],
                query_ns=v["query_stamp_ns"],
                at_ns=round(v["terminal_ros_s"] * 1e9),
                failure=v["final"],
            )
        )
    return choices


def cube_margins(poses, point):
    """Minimum normalized conservative plane margin over the entire closed cube."""
    ax, ay = np.tan(np.deg2rad([25.0, 33.0]))
    normals = np.asarray(
        [
            [1.0, 0.0, ax],
            [-1.0, 0.0, ax],
            [0.0, 1.0, ay],
            [0.0, -1.0, ay],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    offsets = np.asarray([0.0, 0.0, 0.0, 0.0, -0.20, 0.70]) - 0.010
    world = poses[..., :3, :3] @ normals.T
    delta = np.asarray(point) - poses[..., :3, 3]
    center = np.sum(delta[..., :, None] * world, axis=-2) + offsets
    return np.min(center - HALF * np.abs(world).sum(axis=-2), axis=-1)


def occludes(start, end, centers):
    """Closed-box ray/voxel intersection, independent of UNKNOWN along the segment."""
    if not len(centers):
        return False
    direction = end - start
    enter = np.zeros(len(centers))
    leave = np.ones(len(centers))
    possible = np.ones(len(centers), dtype=bool)
    for axis, delta in enumerate(direction):
        low = centers[:, axis] - HALF - start[axis]
        high = low + CELL
        if abs(delta) < 1.0e-12:
            possible &= (low <= 0.0) & (high >= 0.0)
        else:
            t0, t1 = low / delta, high / delta
            enter = np.maximum(enter, np.minimum(t0, t1))
            leave = np.minimum(leave, np.maximum(t0, t1))
    return bool(np.any(possible & (leave >= enter) & (enter < 1.0 - 1e-10)))


def kernel(root, output):
    native = FOLDER / "observation_pose_geometry.cpp"
    include = (
        root
        / ".runtime_tmp"
        / "c613sclutter1/baseline/fixed/runtime/src/care_confidence_map/include"
    )
    if not (include / "care_confidence_map/primitive_geometry.hpp").is_file():
        include = FOLDER.parents[1] / "src/care_confidence_map/include"
    digest = (
        sha(native)[:16]
        + sha(include / "care_confidence_map/primitive_geometry.hpp")[:16]
    )
    out = output / ("pose_geometry_" + digest + ".so")
    output.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        subprocess.run(
            [
                "c++",
                "-std=c++14",
                "-O3",
                "-shared",
                "-fPIC",
                "-I" + str(include),
                "-I/usr/include/eigen3",
                str(native),
                "-o",
                str(out),
            ],
            check=True,
        )
    data = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integ = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    byte = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    library = ctypes.CDLL(str(out.resolve()))
    f = library.evaluate_pose_centers
    f.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        data,
        data,
        byte,
        integ,
        data,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        data,
    ]
    f.restype = None
    return f


class FrozenObservation:
    def __init__(self, root, row, native, results=None):
        self.row = row
        tag = row["tag"]
        if results is None:
            results = root / CASE / "612_round3"
        self.results = results
        trial = results / "window_inputs" / tag
        record = read(trial / "baseline/runs" / (tag + ".json"))
        self.archive = next((trial / "baseline/fixed/runtime").glob("*.zip"))
        self.archive_sha = sha(self.archive)
        self.runtime = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
        model = results / "replay_runtime/src/arm_description/urdf"
        if not (model / "Arm.urdf").is_file():
            model = self.runtime / "src/arm_description/urdf"
        collision = model / "Arm_with_self_filter_collision.urdf"
        optics = model / "Arm.urdf"
        audit = read(results / "a2" / (tag + ".json"))
        body = read(results / "repeated_body" / (tag + "_whole_body.json"))
        self.body = RobotGeometry(collision)
        pins = read(trial / "baseline/versions" / tag / "runtime_sha256.json")
        for path in (collision, optics):
            if sha(path) != pins["runtime/src/arm_description/urdf/" + path.name]:
                raise ValueError("Unpinned body/optics geometry")
        if (
            self.archive_sha != record["result"]["archive_sha256"]
            or audit["archive_sha256"] != self.archive_sha
        ):
            raise ValueError("The analysis must use the signed window")
        if (
            record["actual_environment"].get("CARE_VBC_UNKNOWN_POLICY") != "enforce"
            or float(record["actual_environment"]["VBC_SWEPT_VOLUME_MARGIN_M"])
            != MARGIN
        ):
            raise ValueError("Unexpected online UNKNOWN or candidate margin policy")
        bounds = record["result"]["benchmark_window"]
        with ZipFile(self.archive) as z:
            evidence, self.times, self.measured, self.map_meta = measured_evidence(
                z,
                body,
                audit,
                results / "repeated_body" / (tag + "_first_free.npz"),
                self.body,
                bounds["start_ros_ns"],
                bounds["end_ros_ns"],
            )
            joint_rows = (
                r
                for r in csv.DictReader(
                    io.TextIOWrapper(z.open("run/joint_states.csv"))
                )
                if r.get("field.header.stamp", "").isdigit()
            )
            earlier = [
                r for r in joint_rows if int(r["field.header.stamp"]) <= row["at_ns"]
            ]
            last = max(earlier, key=lambda r: int(r["field.header.stamp"]))
            if [last["field.name" + str(i)] for i in range(7)] != self.body.joints:
                raise ValueError("Unexpected measured joint order")
            self.dq = np.array(
                [float(last["field.velocity" + str(i)]) for i in range(7)]
            )
        at = row["at_ns"]
        idx = int(np.searchsorted(self.times, at, side="right") - 1)
        self.q0 = self.measured[idx]
        self.joint_ns = int(self.times[idx])
        if (
            self.joint_ns != int(last["field.header.stamp"])
            or at - self.joint_ns > 100_000_000
        ):
            raise ValueError("No matching measured state at the failure")
        if self.map_meta["initial_known_occupied_cells"] != 0:
            raise ValueError(
                "Initial occupied cells need to be decoded explicitly for this scene"
            )
        self.grid = evidence.unknown(np.array([at]), np.arange(len(evidence.initial)))[
            0
        ].astype("uint8")
        self.grid[evidence.first_hit <= at] = 2
        self.point = np.asarray(row["center"])
        self.target_id = int(replay.indices(self.point[None])[0])
        self.grid_sha = hashlib.sha256(self.grid.tobytes()).hexdigest()
        self.native = native
        self.dims = np.ascontiguousarray(replay.SHAPE, dtype=np.int32)
        self.origin = np.ascontiguousarray(replay.LO, dtype=float)
        # Same ignored links as the deployed point-support selector.
        self.parts = [
            p for p in self.body.primitives if p["link"] not in ("base_link", "link1")
        ]
        self.links = [p["link"] for p in self.parts]
        self.shapes = []
        for p in self.parts:
            g = p["geometry"]
            self.shapes.append(
                [0, *(np.asarray(g.size) / 2)]
                if p["type"] == "box"
                else [1, g.radius, g.length / 2, 0]
                if p["type"] == "cylinder"
                else [2, g.radius, 0, 0]
            )
        self.shapes = np.ascontiguousarray(self.shapes, dtype=float)
        self.optical_robot = URDF.from_xml_file(str(optics))
        self.lo, self.hi = np.asarray(
            [
                (
                    self.optical_robot.joint_map[j].limit.lower,
                    self.optical_robot.joint_map[j].limit.upper,
                )
                for j in self.body.joints
            ]
        ).T
        import yaml

        cfg = (
            self.runtime
            / "src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml"
        )
        mpc = yaml.safe_load(cfg.read_text())["mpc"]
        lim = mpc["joint_position_limits"]
        margin = float(mpc["joint_position_margin"])
        self.lo = np.maximum(
            self.lo, [lim[j]["lower"] + margin for j in self.body.joints]
        )
        self.hi = np.minimum(
            self.hi, [lim[j]["upper"] - margin for j in self.body.joints]
        )
        self.optics_kin = SimpleNamespace(
            root=self.optical_robot.get_root(),
            frame="base_link",
            joints=self.body.joints,
            parents={j.child: j for j in self.optical_robot.joints},
        )
        self.collision_robot = URDF.from_xml_file(str(collision))
        self.chains = [
            find_chain_joints(self.collision_robot, "base_link", p["link"])
            for p in self.body.primitives
        ]

    def optical_poses(self, q):
        transforms = RobotGeometry.poses(self.optics_kin, DEFAULT_SENSOR_FRAMES, q)
        return np.stack([transforms[frame] for frame in DEFAULT_SENSOR_FRAMES], axis=1)

    def margins(self, q):
        return cube_margins(self.optical_poses(q), self.point)

    def clearance(self, q, grid=None):
        q = np.atleast_2d(q)
        link = self.body.poses(set(self.links), q)
        poses = np.ascontiguousarray(
            np.stack([link[p["link"]] @ p["origin"] for p in self.parts], axis=1)
        )
        out = np.empty((len(q), 7))
        self.native(
            len(q),
            len(self.parts),
            poses,
            self.shapes,
            self.grid if grid is None else np.ascontiguousarray(grid, dtype="uint8"),
            self.dims,
            self.origin,
            CELL,
            MARGIN,
            CAP,
            out,
        )
        return out

    def line_of_sight(self, q, head, grid=None):
        pose = self.optical_poses(q)[0, head]
        points = np.vstack([self.point, self.point + CORNERS])
        self_hits = raycast_self_occlusion_many(
            self.collision_robot,
            self.chains,
            self.body.primitives,
            pose,
            points,
            dict(zip(self.body.joints, q)),
            RAY_ARGS,
        )
        occupied = replay.COORDS[(self.grid if grid is None else grid) == 2]
        blocks = [occludes(pose[:3, 3], pt, occupied) for pt in points]
        return dict(
            center_self=self_hits[0][0],
            corners_self=sum(bool(x[0]) for x in self_hits[1:]),
            first_self_hit=next((v[1] for v in self_hits if v[0]), None),
            center_occupied=blocks[0],
            corners_occupied=sum(blocks[1:]),
        )


def valid(clearance):
    return (np.min(clearance[:, :2], axis=1) > MARGIN + 1e-12) & (clearance[:, 6] == 0)


def yaw_separators(scene, grid):
    """Joint-1 slices on which all seven-DOF poses collide with a forbidden center.

    link2_upper_joint is a cylinder coaxial with the second joint. Its distance
    to the grid at a given yaw is invariant under joint2 and all distal joints.
    A single colliding point anywhere on the slice separates every continuous
    real-limit path crossing that yaw, including non-monotone and multi-hop paths.
    """
    body = scene.body
    p = next(p for p in body.primitives if p["name"] == "link2_upper_joint")
    j = body.parents[p["link"]]
    axis = np.asarray(j.axis)
    if not (
        p["type"] == "cylinder"
        and j.name == body.joints[1]
        and np.linalg.norm(np.cross(axis, p["origin"][:3, 2])) < 1e-10
        and np.linalg.norm(np.cross(axis, p["origin"][:3, 3])) < 1e-10
        and body.parents[j.parent].name == body.joints[0]
        and body.chain_fixed(body.parents[j.parent].parent)
    ):
        raise ValueError("Yaw separation proof requires a coaxial shoulder cylinder")
    centers = replay.COORDS
    nearby = np.flatnonzero(
        (grid != 0)
        & (np.linalg.norm(centers[:, :2], axis=1) < 0.22)
        & (centers[:, 2] < 0.4)
    )
    result = []
    for end in (scene.lo[0], scene.hi[0]):
        angles = np.linspace(scene.q0[0], end, 1001)
        q = np.tile(scene.q0, (len(angles), 1))
        q[:, 0] = angles
        tf = body.poses([p["link"]], q)[p["link"]] @ p["origin"]
        local = np.einsum(
            "nvc,ncd->nvd", centers[nearby][None] - tf[:, None, :3, 3], tf[:, :3, :3]
        )
        ds = distance(p, local)
        idx = np.flatnonzero(ds.min(axis=1) < MARGIN - 1e-6)
        if not len(idx):
            result.append(None)
            continue
        i = idx[0]
        col = np.argmin(ds[i])
        cell = int(nearby[col])
        result.append(
            dict(
                yaw=float(angles[i]),
                signed_distance_m=float(ds[i, col]),
                state=int(grid[cell]),
                center=centers[cell],
                grid_id=cell,
                primitive=p["name"],
            )
        )
    return result


def search_poses(scene, output, seed, rounds=15):
    """Stratified whole-limit sampling and separate constrained/unconstrained local searches for each head."""
    rng = np.random.default_rng(seed)
    measured = scene.measured[scene.times <= scene.row["at_ns"]][::6]
    starts = [measured, scene.q0[None], rng.uniform(scene.lo, scene.hi, (8000, 7))]
    for scale in (0.05, 0.15, 0.35, 0.7, 1.5):
        starts.append(scene.q0 + rng.normal(size=(1500, 7)) * scale)
    # At the measured nearly upright pose distal rotations can move the optics considerably
    # while the shoulder and elbow stay inside the small supported body volume.
    for spread in (0.05, 0.15, 0.35):
        x = rng.uniform(scene.lo, scene.hi, (4000, 7))
        x[:, [1, 3]] = scene.q0[[1, 3]] + rng.normal(size=(len(x), 2)) * spread
        starts.append(x)
    boxes = [[] for _ in range(8)]
    counts = dict(poses=0, body_valid=0, positive=[0] * 8, body_positive=[0] * 8)

    def add(q):
        q = np.unique(np.clip(q, scene.lo, scene.hi), axis=0)
        for begin in range(0, len(q), 400):
            x = q[begin : begin + 400]
            m = scene.margins(x)
            c = scene.clearance(x)
            v = valid(c)
            counts["poses"] += len(x)
            counts["body_valid"] += int(v.sum())
            for h, b in enumerate(boxes):
                counts["positive"][h] += int((m[:, h] >= 0).sum())
                counts["body_positive"][h] += int(((m[:, h] >= 0) & v).sum())
                scored = np.column_stack([x, m[:, h], c])
                picks = set()
                # Include optically good invalid samples to navigate the discontinuous admissible set.
                for score in (
                    m[:, h],
                    m[:, h].copy()
                    - 5 * np.maximum(0.0, MARGIN - np.min(c[:, :2], axis=1))
                    - 0.06 * (c[:, 2] + c[:, 3])
                    - 0.5 * c[:, 6],
                    np.where(v, m[:, h], -np.inf),
                    np.where(
                        v & (m[:, h] >= 0), -np.max(abs(x - scene.q0), axis=1), -np.inf
                    ),
                ):
                    picks.update(
                        i for i in np.argsort(-score)[:18] if np.isfinite(score[i])
                    )
                if picks:
                    b.append(scored[sorted(picks)])

    add(np.vstack(starts))

    def elite(b, h):
        bank = np.unique(np.vstack(b), axis=0)
        q, m, c = bank[:, :7], bank[:, 7], bank[:, 8:]
        v = valid(c)
        selected = []
        for score in (
            np.where(v, m, -np.inf),
            m
            - 5 * np.maximum(0.0, MARGIN - np.min(c[:, :2], axis=1))
            - 0.06 * (c[:, 2] + c[:, 3])
            - 0.5 * c[:, 6],
            np.where(v & (m >= 0), -np.max(abs(q - scene.q0), axis=1), -np.inf),
            m,
        ):
            picked = []
            for i in np.argsort(-score):
                if not np.isfinite(score[i]):
                    break
                if all(np.max(abs(q[i] - q[j])) > 0.18 for j in picked):
                    picked.append(i)
                if len(picked) == 5:
                    break
            selected.extend(picked)
        return bank, sorted(set(selected))

    for turn in range(rounds):
        seeds = np.unique(
            np.vstack(
                [
                    bank[ids, :7]
                    for h, b in enumerate(boxes)
                    for bank, ids in [elite(b, h)]
                ]
            ),
            axis=0,
        )
        size = (len(seeds), 12, 7)
        deviations = rng.normal(size=size) * rng.choice(
            [0.025, 0.08, 0.20, 0.5, 1.0], (len(seeds), 12, 1)
        )
        add((seeds[:, None] + deviations).reshape(-1, 7))
    result = []
    for h, b in enumerate(boxes):
        bank, _ = elite(b, h)
        q, m, c = bank[:, :7], bank[:, 7], bank[:, 8:]
        v = valid(c)
        options = np.flatnonzero(v & (m >= 0))
        order = sorted(options, key=lambda i: (np.max(abs(q[i] - scene.q0)), -m[i]))
        winners = []
        tested = Counter()
        for i in order:
            if any(np.max(abs(q[i] - np.asarray(w["q"]))) < 0.08 for w in winners):
                continue
            los = scene.line_of_sight(q[i], h)
            ok = not (
                los["center_occupied"]
                or los["center_self"]
                or los["corners_self"]
                or los["corners_occupied"]
            )
            tested["los_tested"] += 1
            if ok:
                winners.append(dict(q=q[i], G_m=m[i], clearance=c[i], los=los))
                if len(winners) >= 6:
                    break
        i = int(np.argmax(np.where(v, m, -np.inf)))
        j = int(np.argmax(m))
        result.append(
            dict(
                head=h,
                frame=DEFAULT_SENSOR_FRAMES[h],
                best_unconstrained_G_m=m[j],
                best_unconstrained_q=q[j],
                clearance_at_unconstrained=c[j],
                best_admissible_G_m=m[i] if v.any() else None,
                best_admissible_q=q[i] if v.any() else None,
                checked_los=sum(tested.values()),
                endpoints=winners,
            )
        )
    record = dict(
        target=scene.row,
        seed=seed,
        archive_sha256=scene.archive_sha,
        measured_header_ns=scene.joint_ns,
        q_measured=scene.q0,
        dq_measured=scene.dq,
        map_replay=scene.map_meta,
        map_at_failure_sha256=scene.grid_sha,
        map_counts=np.bincount(scene.grid, minlength=3),
        target_map_value=int(scene.grid[scene.target_id]),
        q_min=scene.lo,
        q_max=scene.hi,
        fast_filter_clearance_start=scene.clearance(scene.q0)[0],
        counts=counts,
        heads=result,
        rounds=rounds,
    )
    save(output, record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--target", type=int, choices=(1, 2, 3))
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--connected-yaw", action="store_true")
    args = p.parse_args()
    targets = fixed_targets(args.workspace / CASE / "612_round3/funnel")
    save(args.output / "selected_targets.json", targets)
    native = kernel(args.workspace, args.workspace / ".runtime_tmp/c614d3")
    for row in targets:
        if args.target and row["target"] != args.target:
            continue
        scene = FrozenObservation(args.workspace, row, native)
        prefix = "pose"
        if args.connected_yaw:
            separators = yaw_separators(scene, scene.grid)
            save(args.output / ("separator_%d.json" % row["target"]), separators)
            if separators[0]:
                scene.lo[0] = separators[0]["yaw"]
            if separators[1]:
                scene.hi[0] = separators[1]["yaw"]
            prefix = "component"
        result = search_poses(
            scene,
            args.output / ("%s_%d.json" % (prefix, row["target"])),
            614_014_000 + row["target"],
            args.rounds,
        )
        print(
            row["target"],
            result["counts"],
            [x["best_admissible_G_m"] for x in result["heads"]],
            flush=True,
        )


if __name__ == "__main__":
    main()
