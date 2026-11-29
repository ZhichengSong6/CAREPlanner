"""Source identities and calibrated eight-head geometry for round-eight case014."""

from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag, replay
from brake_start_trials import kinematics
from calibrate_tracking_envelope import JOINT_TOPIC, sha, save_json
from h4_rays import adapt, trace
from monitor_grid_replay import GRID, states_from_grid
from oracle_exploration import STUDY, read
from oracle_path import Certificates
from oracle_ray_model import DepthOracle, FRAMES, digest
from oracle_source_clock import ExposureClock
from slow_motion_attribution import archive_case
from sys import path as module_path

W = Path(__file__).resolve().parents[2]
module_path.insert(0, str(W / "src/egocentric_arm_planner/scripts"))
from unified_margin import UnifiedMargin

TARGET = 20623
TAGS = {"height_clutter": "c616f2clutter1", "baseline": "c616f2empty1"}


class Scene:
    def __init__(self, root, scene):
        self.root = root
        self.scene = scene
        self.g7 = root / STUDY / "612_round7"
        self.old = self.g7 / "g4"
        self.out = root / STUDY / "612_round8/h4"
        self.out.mkdir(parents=True, exist_ok=True)
        tag = TAGS[scene]
        self.meta = read(self.old / tag / "validation.json")
        rt = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
        robot = rt / "src/arm_description/urdf"
        self.collision = robot / "Arm_with_self_filter_collision.urdf"
        world = self.meta["world"]
        for f, k in (
            (world, "world_sha256"),
            (self.collision, "collision_sha256"),
            (robot / "Arm.urdf", "robot_sha256"),
        ):
            if sha(Path(f)) != self.meta[k]:
                raise ValueError(
                    "Archived plant or world differs from optical validation"
                )
        self.optics = DepthOracle(robot / "Arm.urdf", self.collision, world, 8)
        self.unified = UnifiedMargin.load(
            self.g7 / "g1/brake_start_envelope.json",
            self.collision,
            self.optics.robot.joints,
            hard_floor_m=0.005,
        )
        old = read(rt / "tracking_envelope.json")["links"]
        self.cert = Certificates(
            self.optics,
            self.unified,
            {k: v["tracking_inflation_m"] for k, v in old.items()},
        )
        self.links, self.material_levers = kinematics(self.optics.robot)
        self.clock_path = self.old / tag / "exposure_clock.json"
        self.tick = read(self.clock_path)
        self.clock = ExposureClock(
            self.tick["cycle_seconds"], self.tick["head_exposure_seconds"]
        )
        self.clock_identity = {}
        with np.load(self.old / tag / "cells.npz") as f:
            self.prior = f["initial_prior"].astype(np.uint8)
            self.mask = np.flatnonzero(f["fixed_mount"])
        if (
            np.count_nonzero(self.prior) != 291
            or len(self.mask) != 22
            or self.prior[TARGET]
        ):
            raise ValueError(
                "Frozen case014 prior, support, or unknown target mismatch"
            )
        self.q0 = np.zeros(7)
        self.grid, self.map_info = self.native_map()
        self.max_free_age = self.source_free_age()
        own = self.map_info["source_windows"][0]["tag"]
        if (self.out / "source_clocks" / (own + ".json")).is_file():
            self.load_source_clock(own)
        base = self.old / "exploration" / (scene + "_6171401")
        self.goal = read(base / "result.json")
        branches = []
        for folder in sorted((self.old / "exploration").glob(scene + "_617*")):
            branches.extend(read(folder / "goal_branches.json")["q"])
        self.branches = np.unique(np.array(branches), axis=0)

    def source_free_age(self):
        path = self.out / ("source_decay_" + self.scene + ".json")
        if path.is_file():
            record = read(path)
            if record["grid_file_sha256"] != self.map_info["states_file_sha256"]:
                raise ValueError("Temporal source contract belongs to another map")
            return record["last_free_age_s"]
        rows = []
        for sample in self.map_info["source_windows"]:
            case, arc, _ = archive_case(self.root, sample["tag"])
            with ZipFile(arc) as z:
                log = z.read("logs/controlled.log").decode(errors="replace")
            expr = (
                r"/confidence_map_node/confidence_map/temporal_decay_time:\s*([0-9.]+)"
            )
            decay = float(re.search(expr, log).group(1))
            header = (
                case
                / "baseline/fixed/runtime/src/care_confidence_map/include/care_confidence_map/tracking_evidence_grid.hpp"
            )
            max_age = float(
                re.search(
                    r"tracking_grid_max_age_s\s*=\s*([.0-9]+)", header.read_text()
                ).group(1)
            )
            rows.append(
                dict(
                    tag=sample["tag"],
                    archive_sha256=sample["archive_sha256"],
                    source_header_sha256=sha(header),
                    temporal_decay_time_s=decay,
                    tracking_grid_max_age_s=max_age,
                    last_free_age_s=decay * np.log(2.0) - max_age,
                )
            )
        ages = {r["last_free_age_s"] for r in rows}
        if len(ages) != 1:
            raise ValueError("The source maps require separate membership clocks")
        age = ages.pop()
        save_json(
            path,
            dict(
                source_windows=rows,
                last_free_age_s=age,
                grid_file_sha256=self.map_info["states_file_sha256"],
            ),
        )
        return age

    def load_source_clock(self, tag):
        source = next(r for r in self.map_info["source_windows"] if r["tag"] == tag)
        path = self.out / "source_clocks" / (tag + ".json")
        data = read(path)
        if (
            data["archive_sha256"] != source["archive_sha256"]
            or data["map_sha256"] != source["map_state_sha256"]
            or data["map_origin_ros_ns"] != source["grid_header_ns"]
            or data["unmatched_pairs"]
        ):
            raise ValueError("Source clock, clouds, map and joint identities differ")
        self.q0 = np.asarray(source["q"])
        self.clock_path = path
        self.tick = data
        self.clock = ExposureClock(data["cycle_seconds"], data["head_exposure_seconds"])
        self.clock_identity = {
            (r["head"], r["relative_ns"]): r for r in data["head_source_identities"]
        }

    def native_map(self):
        path = self.out / ("source_" + self.scene + ".npz")
        meta = path.with_suffix(".json")
        if path.is_file() and meta.is_file():
            doc = read(meta)
            if sha(path) != doc["states_file_sha256"]:
                raise ValueError("Preserved source grid changed")
            with np.load(path) as f:
                self.q0 = f["q"].copy()
                return f["map"].copy(), doc
        tags = (
            ["c617g5finalclutter" + str(i) for i in (1, 2, 3)]
            if self.scene == "height_clutter"
            else ["c617g2empty1retry1"]
        )
        samples = []
        states = []
        for tag in tags:
            case, arc, _ = archive_case(self.root, tag)
            run = read(case / "baseline/runs" / (tag + ".json"))
            win = run["result"]["benchmark_window"]
            stamp = (
                read(self.g7 / "g5" / (tag + "_directed.json"))["sessions"][0][
                    "initial_unknown_source_map_ns"
                ]
                if self.scene == "height_clutter"
                else win["start_ros_ns"] + 200000000
            )
            latest = None
            joint = None
            with ZipFile(arc) as z, open_bag(
                z.read("run/geometry_observations.bag")
            ) as bag:
                from genpy import Time

                for topic, m, _ in bag.read_messages(
                    topics=[GRID, JOINT_TOPIC],
                    start_time=Time.from_sec((stamp - 3e8) * 1e-9),
                    end_time=Time.from_sec((stamp + 3e8) * 1e-9),
                ):
                    t = m.header.stamp.to_nsec()
                    if t > stamp:
                        continue
                    if topic == GRID and (latest is None or t >= latest[0]):
                        latest = t, int(m.header.seq), states_from_grid(m)
                    if topic == JOINT_TOPIC and (joint is None or t >= joint[0]):
                        joint = (
                            t,
                            np.asarray(
                                [
                                    m.position[m.name.index(j)]
                                    for j in self.optics.robot.joints
                                ]
                            ),
                        )
            if latest is None or joint is None:
                raise ValueError("Missing joint/map at original source anchor")
            t, seq, grid = latest
            if self.scene == "height_clutter" and (
                t != stamp or np.count_nonzero(grid) != 1247
            ):
                raise ValueError("Frozen G5 offer map identity changed")
            samples.append(
                dict(
                    tag=tag,
                    archive_sha256=run["result"]["archive_sha256"],
                    grid_header_ns=t,
                    grid_seq=seq,
                    joint_header_ns=joint[0],
                    q=joint[1].tolist(),
                    map_state_sha256=digest(grid.tobytes()),
                    known=int(np.count_nonzero(grid)),
                    unknown_20623=bool(grid[TARGET] == 0),
                )
            )
            states.append(grid)
        if not all(np.array_equal(states[0], g) for g in states):
            raise ValueError("The G5 repeats require separate start maps")
        if np.any((states[0] == 0) & (self.prior > 0)):
            raise ValueError("Native map has lost frozen initial prior cells")
        self.q0 = np.asarray(samples[0]["q"])
        np.savez_compressed(
            path, map=states[0], q=self.q0, prior=self.prior, mask=self.mask
        )
        doc = dict(
            scene=self.scene,
            source_windows=samples,
            states_file_sha256=sha(path),
            collision_sha256=self.meta["collision_sha256"],
            world_sha256=self.meta["world_sha256"],
            prior_cells=291,
            mount_mask_cells=22,
            mount_added_to_map=0,
            target={
                "flat": TARGET,
                "index": np.array(np.unravel_index(TARGET, replay.SHAPE)).tolist(),
                "centre_m": replay.COORDS[TARGET].tolist(),
            },
        )
        save_json(meta, doc)
        return states[0], doc

    def full_image(self, q, mode, heads=None):
        body, cameras = self.optics.frames(np.atleast_2d(q))
        return self.image_at_frames(body[0], cameras[0], mode, heads)

    def image_at_frames(self, body, cameras, mode, heads=None):
        image = np.zeros(replay.N, np.uint8)
        witness = []
        for sid in range(8) if heads is None else heads:
            head = cameras[sid]
            rays = self.optics.rays(body, head)
            if mode == "native25":
                ordinary = self.optics.map_rays(head, rays)[0]
                np.maximum(image, ordinary, out=image)
                if not ordinary[TARGET]:
                    continue
            rows, a, b, occupied = adapt(head, self.optics.pixels, rays)
            _, flags, dist = trace(a, b, occupied, mode, TARGET, image)
            for j in np.flatnonzero(flags):
                i = rows[j]
                witness.append(
                    dict(
                        head=int(sid),
                        pixel=self.optics.uv[i].tolist(),
                        surface=self.optics.names[rays[1][i]],
                        physical_hit=int(rays[2][i]),
                        mapped=int(flags[j]),
                        depth_m=float(rays[0][i]),
                        origin_m=a[j].tolist(),
                        endpoint_m=b[j].tolist(),
                        free_sample_m=float(dist[j]),
                    )
                )
        return image, witness
