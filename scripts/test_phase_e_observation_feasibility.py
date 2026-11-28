#!/usr/bin/env python3
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "experiments/online_handoff_612"),
    str(ROOT / "src/care_visibility_cdf/scripts"),
]
from observation_feasibility import (
    CORNERS,
    MARGIN,
    RobotGeometry,
    cube_margins,
    distance,
    kernel,
    occludes,
    replay,
    valid,
    yaw_separators,
)
from observation_native_replay import curves, measured_brake, summarize_vbc
from observation_endpoint_returns import count_rays


class FrozenObservationTest(unittest.TestCase):
    def test_finite_interval_crossing_and_environment_return_are_distinct(self):
        fields = [
            (k, "f8") for k in ("x", "y", "z", "origin_x", "origin_y", "origin_z")
        ]
        rows = np.zeros(4, dtype=fields + [("hit", "u1"), ("sensor_id", "u1")])
        rows["sensor_id"] = 6
        rows["origin_z"] = -0.08
        rows["z"] = [0.06, 0.0, 0.012, -0.03]
        rows["hit"] = [1, 1, 0, 1]
        head = count_rays([rows], np.zeros(3))[6]
        self.assertEqual(
            (
                head["finite_segments"],
                head["traversals"],
                head["environment_hit_endpoints"],
            ),
            (4, 3, 1),
        )

    def test_frustum_margin_equals_all_corners_in_rotated_sensor_frame(self):
        rng = np.random.RandomState(301)
        for _ in range(20):
            rot, _ = np.linalg.qr(rng.randn(3, 3))
            T = np.eye(4)
            T[:3, :3] = rot
            T[:3, 3] = rng.rand(3)
            p = T[:3, 3] + rot @ np.array([0.08, -0.06, 0.42])
            c = (p + CORNERS - T[:3, 3]) @ rot
            u, v, z = c.T
            az, el = np.deg2rad([25.0, 33.0])
            expected = (
                min(
                    np.min(z * np.sin(az) - abs(u) * np.cos(az)),
                    np.min(z * np.sin(el) - abs(v) * np.cos(el)),
                    min(z) - 0.20,
                    0.70 - max(z),
                )
                - 0.010
            )
            self.assertAlmostEqual(cube_margins(T, p), expected, places=13)

    def test_finite_segments_and_grazing_box_faces(self):
        p = np.array([0.0, 0.0, 0.0])
        end = np.array([0.5, 0.0, 0.0])
        self.assertFalse(occludes(p, end, np.empty((0, 3))))
        self.assertTrue(occludes(p, end, np.array([[0.24, 0.025, 0.0]])))
        self.assertFalse(
            occludes(p, end, np.array([[0.24, 0.0251, 0.0], [0.55, 0.0, 0.0]]))
        )

    def test_native_clearance_separates_unknown_and_occupied(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = kernel(ROOT, Path(tmp))
            dims = np.array([7] * 3, np.int32)
            origin = np.array([-0.15] * 3)
            pos = np.eye(4)[None, None].copy()
            shapes = np.array([[2.0, 0.0495, 0.0, 0.0]])
            states = np.zeros(tuple(dims), np.uint8)
            states[4, 3, 3] = 1
            states[3, 5, 3] = 2
            result = np.empty((1, 7))
            run(1, 1, pos, shapes, states, dims, origin, 0.05, MARGIN, 0.08, result)
            self.assertAlmostEqual(result[0, 0], 0.0005)
            self.assertAlmostEqual(result[0, 1], 0.0505)
            self.assertEqual(tuple(result[0, 2:4]), (1, 0))
            self.assertFalse(valid(result)[0])
            states[4, 3, 3] = 0
            run(1, 1, pos, shapes, states, dims, origin, 0.05, MARGIN, 0.08, result)
            self.assertTrue(valid(result)[0])

    def test_shoulder_proof_is_independent_of_six_distal_coordinates(self):
        body = RobotGeometry(
            ROOT / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        )
        scene = SimpleNamespace(
            body=body, q0=np.zeros(7), lo=-np.ones(7), hi=np.ones(7)
        )
        grid = np.zeros(replay.N, np.uint8)
        idx = int(np.argmin(np.linalg.norm(replay.COORDS - [0.0, -0.1, 0.20], axis=1)))
        grid[idx] = 1
        cuts = yaw_separators(scene, grid)
        self.assertEqual([c["grid_id"] for c in cuts], [idx, idx])
        primitive = next(p for p in body.primitives if p["name"] == "link2_upper_joint")
        for cut in cuts:
            q = np.random.RandomState(42).uniform(-1.0, 1.0, (20, 7))
            q[:, 0] = cut["yaw"]
            frame = (
                body.poses([primitive["link"]], q)[primitive["link"]]
                @ primitive["origin"]
            )
            xyz = np.einsum(
                "nv,nvd->nd", replay.COORDS[idx] - frame[:, :3, 3], frame[:, :3, :3]
            )
            np.testing.assert_allclose(
                distance(primitive, xyz), cut["signed_distance_m"], atol=1e-12
            )
            self.assertLess(cut["signed_distance_m"], MARGIN)

    def test_measured_braking_and_issued_quintics(self):
        q = np.linspace(-0.2, 0.5, 7)
        v = np.linspace(-0.17, 0.24, 7)
        t, pos, vel, acc = measured_brake(q, v)
        np.testing.assert_allclose(pos[-1], q + v * abs(v))
        np.testing.assert_allclose(vel[0], v)
        np.testing.assert_allclose(vel[-1], 0.0, atol=1e-14)
        self.assertGreaterEqual(t[-1] - max(abs(v)) / 0.5, 0.0999999)
        end = q + np.linspace(-0.153, 0.19, 7)
        start = pos[-1]
        for ts, path, speed, acc in curves(start, end):
            self.assertTrue(np.all(np.diff(ts) > 0))
            np.testing.assert_allclose(path[0], start)
            self.assertLessEqual(abs(path[-1] - start).max(), 0.05 + 1e-12)
            np.testing.assert_allclose(speed[[0, -1]], 0.0, atol=1e-14)
            self.assertLessEqual(abs(acc).max(), 0.5)
            self.assertLessEqual(abs(speed).max(), 0.15 + 1e-12)
            start = path[-1]
        np.testing.assert_allclose(start, end)

    def test_receipt_requires_explicit_consistent_pass_and_business_identity(self):
        header = "trajectory_stamp_ns=123 context_request_session=frozen-d3 context_request_sequence=4 success=1"

        def read(fields):
            return summarize_vbc(SimpleNamespace(data=header + " " + fields))

        good = read("has_violation=0 violation_count=0")
        self.assertTrue(good["success"])
        self.assertEqual(
            (good["stamp"], good["session"], good["sequence"]), (123, "frozen-d3", 4)
        )
        for invalid in (
            "violation_count=0",
            "has_violation=0",
            "has_violation=1 violation_count=0",
            "has_violation=0 violation_count=1",
            "has_violation=0 violation_count=none",
        ):
            self.assertFalse(read(invalid)["success"])
        self.assertTrue(read("has_violation=1 violation_count=2")["violation"])


if __name__ == "__main__":
    unittest.main()
