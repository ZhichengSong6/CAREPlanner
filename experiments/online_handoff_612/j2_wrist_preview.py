"""Evaluate the occupied-volume and measured-wrist gates on planned handoffs."""

import argparse
import ast
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import cKDTree

from calibrate_tracking_envelope import save_json
from h4_scene import Scene, replay
from oracle_exploration import STUDY


class WristPreview:
    def __init__(self, scene, state):
        from known_ground import load_robot_frames
        from optimized_trajectory_continuity_node import (
            OptimizedTrajectoryContinuityNode,
        )

        rt = scene.collision.parents[3]
        launch = (
            rt
            / "src/egocentric_arm_planner/launch/phaseC4_4_verified_regime_planner.launch"
        )
        p = ElementTree.parse(launch).find(
            ".//rosparam[@param='repair_acceleration_limits']"
        )
        if p is None:
            raise ValueError("Missing archived braking limits")
        self.node = OptimizedTrajectoryContinuityNode.__new__(
            OptimizedTrajectoryContinuityNode
        )
        self.node.repair_acceleration_limits = ast.literal_eval(p.text)
        kin = SimpleNamespace()
        _, _, kin.frames, kin.rotations = load_robot_frames(str(scene.collision))
        self.body = SimpleNamespace(
            task_model=SimpleNamespace(kinematics=kin),
            primitives=[
                p
                for p in scene.optics.robot.primitives
                if p["link"].startswith("wrist_link")
            ],
        )
        anchors = ElementTree.parse(
            rt / "src/care_confidence_map/launch/gcdf_primitive_anchors.launch"
        )
        ignored = anchors.find(".//rosparam[@param='ignored_risk_links']")
        excluded = {s.strip() for s in ignored.text.strip("[]").split(",")}
        self.volume_body = SimpleNamespace(
            task_model=self.body.task_model,
            primitives=[
                p for p in scene.optics.robot.primitives if p["link"] not in excluded
            ],
        )
        self.resolution = float(replay.RES)
        self.occupied_margin = float(
            ElementTree.parse(launch)
            .find(".//arg[@name='execution_gcdf_hard_margin']")
            .get("default")
        )
        self.inflation = float(
            ElementTree.parse(launch)
            .find(".//arg[@name='gcdf_body_inflation_m']")
            .get("default")
        )
        self.ids = np.flatnonzero(state == 2)
        self.points = replay.COORDS[self.ids]
        self.tree = cKDTree(self.points)

    def hits(self, part):
        from i4_dynamic_gap import wire
        from occupied_approach_execution import (
            OccupiedApproach,
            approaching_wrist_cells,
        )

        if not len(self.ids):
            return []
        msg = wire(part["points"], 1000000000)
        names = msg.joint_names
        self.node._latest_measured_stamp_ns = msg.header.stamp.to_nsec()
        self.node._latest_measured_q_by_name = dict(zip(names, msg.points[0].positions))
        self.node._latest_measured_velocity_by_name = dict(
            zip(names, msg.points[0].velocities)
        )
        measured, sweep = OccupiedApproach._sweep(
            SimpleNamespace(node=self.node, names=names), msg, 0.0, msg.header.stamp
        )
        chosen = approaching_wrist_cells(
            self.body,
            measured,
            sweep,
            self.points,
            self.tree,
            0.5 * np.sqrt(3) * 0.05 + 0.020,
        )
        return self.ids[chosen].tolist()

    def screen(self, part):
        """Check every signed knot, including the complete brake and terminal hold."""
        from batched_body import _primitive_distances
        from occupied_clearance import voxel_volume_clearance

        poses = np.asarray([p[1] for p in part["points"]])
        if not 0 < len(poses) <= 50:
            raise ValueError(
                "Cannot drop signed knots to meet the native anchor capacity"
            )
        limit = (
            0.5 * np.sqrt(3.0) * self.resolution + self.occupied_margin + self.inflation
        )
        volume = None
        for ids, distances in _primitive_distances(
            self.volume_body, poses, self.points, self.tree, search_margin=limit
        ):
            i, j = np.unravel_index(np.argmin(distances), distances.shape)
            clearance = voxel_volume_clearance(
                distances[i, j] - self.inflation, self.resolution
            )
            if clearance < self.occupied_margin and (
                volume is None or clearance < volume["clearance_m"]
            ):
                volume = dict(
                    cell=int(self.ids[ids[j]]),
                    knot=int(i),
                    clearance_m=float(clearance),
                )
        wrist = self.hits(part)
        return dict(
            index=part["index"],
            occupied_volume=volume,
            wrist_occupied=wrist,
            passed=volume is None and not wrist,
        )


def run(root):
    d = root / STUDY / "612_round10"
    old = d.parent / "612_round9/i4/post_observation_reroute/expanded"
    for sn in ("height_clutter", "baseline"):
        scene = Scene(root, sn)
        cases = [
            (
                d / "j3" / sn / k / "map.npz",
                d / "j3" / sn / k / "best_trajectory.json.gz",
                False,
            )
            for k in ("B1", "B2")
        ]
        if sn == "height_clutter":
            cases.append(
                (
                    old / "state.npz",
                    d / "j2/historical/profiles/historical_historical.json",
                    True,
                )
            )
        for mf, source, historical in cases:
            if not source.is_file():
                continue
            with np.load(mf) as f:
                state = f["state"].copy()
            if historical:
                state[state == 0] = 1
            with (
                gzip.open(source, "rt") if source.suffix == ".gz" else source.open()
            ) as f:
                path = json.load(f)
            preview = WristPreview(scene, state)
            rows = [
                dict(index=p["index"], occupied=preview.hits(p))
                for p in path["segments"]
            ]
            first = next((r for r in rows if r["occupied"]), None)
            output = mf.parent if not historical else source.parent.parent
            save_json(
                output / "wrist_preview.json",
                dict(
                    segments=len(rows),
                    rejected=sum(bool(r["occupied"]) for r in rows),
                    first=first,
                    by_segment=rows,
                    planned_start_state_at_handoff=True,
                ),
            )
            print(sn, source.parent.name, len(rows), first, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    run(p.parse_args().workspace.resolve())
