#!/usr/bin/env python3
"""Verify deterministic F2 trial separation and the exact physical endpoint speed convention."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from f2_speed_calibration import EDGES, ee_speed, group_speed, partition
from compute_fixed_mount_mask import RobotGeometry
from unknown_distance_tracking import endpoint_transform


class Speed(unittest.TestCase):
    def test_boundary_belongs_to_the_slower_bin(self):
        for i, v in enumerate(EDGES):
            np.testing.assert_array_equal(
                group_speed([v, np.nextafter(v, np.inf)]), [i, i + 1]
            )
        with self.assertRaises(ValueError):
            group_speed([np.nan])

    def test_disjoint_split_ignores_result_values_and_input_order(self):
        rows = [dict(tag=f"t{x}", cohort="a", scene="b", result=x) for x in range(15)]
        a = partition(rows)
        b = partition([dict(r, result=99) for r in reversed(rows)])
        self.assertEqual(a, b)
        self.assertEqual(sorted(v["role"] for v in a.values()).count("holdout"), 3)

    def test_velocity_jacobian_matches_independent_forward_kinematics(self):
        p = (
            Path(__file__).resolve().parents[1]
            / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        )
        geometry = RobotGeometry(p)
        ep = endpoint_transform(geometry)
        random = (
            np.random.default_rng(57)
            if hasattr(np.random, "default_rng")
            else np.random.RandomState(57)
        )
        q = random.uniform(-0.8, 0.8, (8, 7))
        dq = random.uniform(-1.0, 1.0, (8, 7))
        dt = 1e-6

        def xyz(z):
            return (geometry.poses([ep[0]], z)[ep[0]] @ ep[1])[:, :3, 3]

        orient = np.linalg.norm(
            (xyz(q + dq * dt) - xyz(q - dq * dt)) / (2 * dt), axis=1
        )
        np.testing.assert_allclose(
            ee_speed(geometry, q, dq, ep), orient, rtol=1e-7, atol=3e-10
        )
        np.testing.assert_array_equal(
            ee_speed(geometry, q, np.zeros_like(q), ep), np.zeros(len(q))
        )


if __name__ == "__main__":
    unittest.main()
