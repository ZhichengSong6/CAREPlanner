"""Finite IK coverage of the original case014 position/orientation goal region."""

import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from oracle_ray_model import digest


class Goal:
    def __init__(self, robot, workspace, roi_meta, archive, sample_uniform):
        path = (
            workspace
            / "outputs/phase_e_goal_sampling/phase_e_obstacle_goal_pool_30.json.gz"
        )
        if digest(path.read_bytes()) != roi_meta["case_sha256"]:
            raise ValueError(
                "Original case014 task goal checksum differs from the frozen corridor"
            )
        task = next(
            r
            for r in json.loads(gzip.decompress(path.read_bytes()))["cases"]
            if r["case_id"] == "phase_e_goal_014"
        )
        with ZipFile(archive) as z:
            stop = json.loads(z.read("run/goal_stop_status.json"))
        self.xyz = np.asarray(task["goal_position"], float)
        self.rotation = Rotation.from_quat(task["goal_orientation"])
        self.quat = self.rotation.as_quat()
        self.distance = float(stop["position_tolerance_m"])
        self.angle = float(stop["orientation_tolerance_rad"])
        self.hold = float(stop["required_hold_s"])
        self.robot = robot
        self.reference = np.asarray(task["terminal_best_q"], float)
        if not np.allclose(self.reference, roi_meta["terminal_design_ik_q"]):
            raise ValueError("Original IK branch differs")
        self.solutions = self.sample_branches(sample_uniform)
        if not self.contains(self.reference):
            raise ValueError("Original IK joint solution misses the actual goal")

    def errors(self, q):
        ee = self.robot.poses(["EE_link"], np.atleast_2d(q))["EE_link"]
        ep = np.linalg.norm(ee[:, :3, 3] - self.xyz, axis=1)
        ea = (Rotation.from_matrix(ee[:, :3, :3]) * self.rotation.inv()).magnitude()
        return ep, ea

    def contains(self, q):
        ep, ea = self.errors(q)
        return bool(ep[0] <= self.distance and ea[0] <= self.angle)

    def sample_branches(self, uniform):
        seed = np.asarray(uniform, float)
        n = len(seed)
        joints = [
            next(j for j in self.robot.parents.values() if j.name == name)
            for name in self.robot.joints
        ]
        low = np.array([j.limit.lower for j in joints])
        high = np.array([j.limit.upper for j in joints])
        child = [j.child for j in joints]
        axes = np.array([j.axis for j in joints])
        q = low + (high - low) * seed[:, :7]
        q[0] = self.reference
        q[1] = np.zeros(7)
        # Aim at multiple positions and orientations inside the original task ball.
        # IK poses are checked against the original goal independently after fitting.
        offsets = seed[:, 7:10] - 0.5
        offsets /= np.maximum(np.linalg.norm(offsets, axis=1, keepdims=True), 1e-12)
        shifts = seed[:, 10:13] - 0.5
        shifts /= np.maximum(np.linalg.norm(shifts, axis=1, keepdims=True), 1e-12)
        desired = self.xyz + offsets * (0.85 * self.distance * seed[:, 13, None])
        targets = (
            Rotation.from_rotvec(shifts * (0.8 * self.angle * seed[:, 14, None]))
            * self.rotation
        )
        for _ in range(75):
            frames = self.robot.poses(child + ["EE_link"], q)
            ee = frames["EE_link"]
            xyz = ee[:, :3, 3]
            rot = Rotation.from_matrix(ee[:, :3, :3])
            linear = desired - xyz
            angular = (targets * rot.inv()).as_rotvec()
            direction = np.stack(
                [(frames[j][:, :3, :3] @ a) for j, a in zip(child, axes)], axis=1
            )
            origin = np.stack([frames[j][:, :3, 3] for j in child], axis=1)
            J = np.concatenate(
                (np.cross(direction, xyz[:, None, :] - origin), direction), axis=2
            ).transpose(0, 2, 1)
            rhs = np.column_stack((linear, angular))
            dq = (
                J.transpose(0, 2, 1)
                @ np.linalg.solve(
                    J @ J.transpose(0, 2, 1) + 0.003 * np.eye(6), rhs[:, :, None]
                )
            )[:, :, 0]
            dq /= np.maximum(1.0, np.max(np.abs(dq), axis=1, keepdims=True) / 0.17)
            q = np.clip(q + dq, low, high)
        ep, ea = self.errors(q)
        result = [self.reference.copy()]
        for v in q[(ep <= self.distance) & (ea <= self.angle)]:
            if min(np.linalg.norm(v - w) for w in result) > 0.02:
                result.append(v)
        return np.asarray(result)
