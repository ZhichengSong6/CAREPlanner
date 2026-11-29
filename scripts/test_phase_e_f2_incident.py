#!/usr/bin/env python3
"""Replay regression for a point on the exact curve and a non-integrated velocity knot."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from compute_fixed_mount_mask import RobotGeometry
from f2_speed_calibration import EDGES, ee_speed
from f2_speed_margins import SCHEMA
from replay_f2_incident import curve_witnesses


class Replay(unittest.TestCase):
    def test_original_curve_fallback_uses_interpolated_velocity(self):
        w = Path(__file__).resolve().parents[1]
        robot = RobotGeometry(
            w / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        )
        art = dict(
            schema=SCHEMA,
            speed_edges_mps=EDGES,
            urdf_sha256=robot.sha,
            links={
                "link4": {
                    "margin_m": [0.002, 0.015, 0.04, 0.06, 0.08, 0.12],
                    "fallback_m": 0.12,
                }
            },
        )
        a = np.zeros((2, 22))
        a[1, 1] = 0.04
        a[1, -1] = 1e9
        # Published knot velocities are inconsistent with positions. The native
        # interpolation uses the actual linear secant, which has positive EE speed.
        with patch("replay_f2_incident.support_point", return_value=None) as f:
            f.side_effect = lambda *args, **kwargs: dict(signed_distance_m=0.003)
            out = curve_witnesses(
                robot, None, art, a, np.array([0.1, 0.0, 0.7]), "link4"
            )
        expected = ee_speed(robot, a[:, :7], np.repeat(a[1:2, :7], 2, axis=0))
        np.testing.assert_allclose([r["speed_mps"] for r in out], expected)
        self.assertTrue(all(r["knot_veto"] for r in out))


if __name__ == "__main__":
    unittest.main()
