#!/usr/bin/env python3
"""Test calibration, retained low-speed residuals and the sweep of nonmonotone safety bins."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from compute_fixed_mount_mask import RobotGeometry
from f2_speed_calibration import ee_speed
from f2_speed_margins import (
    calibrated,
    interval_speed_bounds,
    margin_for_speed_interval,
    maxima,
)


class Margins(unittest.TestCase):
    def test_limited_calibration_only_increases(self):
        self.assertAlmostEqual(calibrated(0.01, 0.012)[0], 0.013)
        self.assertAlmostEqual(calibrated(0.01, 0.015)[0], 0.019)
        self.assertIsNone(calibrated(-np.inf, 0.01))

    def test_same_frame_can_test_both_roles_and_keeps_stop_residual(self):
        f = dict(
            t_ns=np.arange(2),
            links=["link"],
            reference_mps=np.array([0.0, 0.0]),
            measured_mps=np.array([0.16, 0.0]),
            upper_m=np.array([[0.011], [0.003]]),
            lower_m=np.array([[0.01], [0.003]]),
        )
        m = maxima({"w": f})
        self.assertEqual(list(m["count"]), [2, 0, 0, 0, 1, 0])
        self.assertAlmostEqual(m["upper"][0, 0], 0.011)

    def test_three_mm_fixture_retains_measured_static_margin_and_inflates_moving(self):
        from report_f2_study import three_mm
        from f2_speed_calibration import EDGES
        from f2_speed_margins import SCHEMA

        w = Path(__file__).resolve().parents[1]
        g = RobotGeometry(
            w / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        )
        links = set(g.geometry_by_link) - set(g.fixed_links)
        cfg = dict(
            schema=SCHEMA,
            urdf_sha256=g.sha,
            speed_edges_mps=list(EDGES),
            links={
                link: dict(margin_m=[0.002, 0.004, 0.005, 0.006, 0.007, 0.009])
                for link in links
            },
        )
        view = three_mm(g, cfg)
        self.assertAlmostEqual(
            view["distances_to_moving_link_solids_m"]["link1"], 0.003
        )
        self.assertTrue(view["static"]["accept"])
        self.assertFalse(view["moving"]["accept"])

    def test_crossed_interior_bin_max_is_used(self):
        a = {
            "links": {
                "q": {
                    "margin_m": [0.002, 0.015, 0.004, 0.02, 0.010, 0.011],
                    "fallback_m": 0.022,
                }
            }
        }
        self.assertEqual(margin_for_speed_interval(a, "q", -0.001, 0.2), 0.02)
        self.assertEqual(margin_for_speed_interval(a, "q", 0, 0.000001), 0.002)
        self.assertEqual(margin_for_speed_interval(a, "q", np.nan, 0.1), 0.022)

    def test_real_speed_is_covered_for_a_quadratic_segment_and_stationary(self):
        model = (
            Path(__file__).resolve().parents[1]
            / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        )
        g = RobotGeometry(model)
        q = np.linspace(-0.6, 0.5, 7)
        delta = np.linspace(-0.06, 0.055, 7)
        c = np.linspace(0.002, -0.006, 7)
        h = 0.4
        t = np.linspace(0.21, 0.47, 137)[:, None]
        state = q + t * delta + 4 * t * (1 - t) * c
        v = (delta + (4 - 8 * t) * c) / h
        truth = ee_speed(g, state, v)
        lo, hi = interval_speed_bounds(g, q, q + delta, c, h, 0.21, 0.47)
        self.assertLessEqual(lo[0], truth.min())
        self.assertGreaterEqual(hi[0], truth.max())
        x, y = interval_speed_bounds(g, q, q, np.zeros(7), h)
        self.assertEqual((x[0], y[0]), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
