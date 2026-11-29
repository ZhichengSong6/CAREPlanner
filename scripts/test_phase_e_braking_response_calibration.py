#!/usr/bin/env python3
"""Check full-link braking response residuals and token-bounded measurement windows."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from calibrate_braking_response import link_errors, valid_slice
from compute_fixed_mount_mask import RobotGeometry


class Model(unittest.TestCase):
    def test_velocity_and_reaction_domain_retained_independently(self):
        from measure_f3_stop_contract import domain

        art = {"max_abs_joint_speed_rad_s": 0.1, "max_reaction_s": 0.04}
        self.assertEqual(domain(0.1, 0.04, art), "inside")
        self.assertEqual(domain(0.11, 0.04, art), "speed_only")
        self.assertEqual(domain(0.1, 0.05, art), "reaction_only")
        self.assertEqual(domain(0.11, 0.05, art), "speed_and_reaction")

    def test_sub_picosecond_deceleration_breakpoints_keep_the_stationary_band(self):
        from measure_f3_stop_contract import analytic_braking_tube

        class Geometry:
            primitives = [{"link": "link1"}]
            links = ["link1"]
            lever = np.zeros((1, 7))

            def link_distances(self, q, c):
                return np.full((len(q), len(c), 1), 0.003)

            solid_distances = link_distances

        w = Path(__file__).resolve().parents[1]
        g = RobotGeometry(
            w / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        )
        art = {
            "links": {"link1": {"margin_m": [0.002, 0.004, 0.005, 0.006, 0.007, 0.008]}}
        }
        r = analytic_braking_tube(
            Geometry(),
            g,
            art,
            np.zeros(7),
            np.arange(7) * 1e-18,
            np.ones(7) * 0.5,
            0.02,
            np.zeros(3),
            "link1",
        )
        low, high = r["continuous_effective_clearance_interval_m"]
        self.assertLessEqual(low, 0.001)
        self.assertGreaterEqual(high, 0.001 - 1e-12)
        self.assertLess(high - low, 1e-7)

    def test_perfect_braking_model_and_distal_response(self):
        g = RobotGeometry(
            Path(__file__).resolve().parents[1]
            / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        )
        links = sorted(set(g.geometry_by_link) - set(g.fixed_links))
        q = np.zeros((2, 7))
        x = q.copy()
        x[1, 1] = 0.003
        lo, hi = link_errors(g, links, q, x)
        np.testing.assert_allclose(lo[0], 0)
        np.testing.assert_allclose(hi[0], 0)
        self.assertEqual(hi[1, links.index("link1")], 0.0)
        self.assertGreater(lo[1, links.index("link3")], 0.0005)
        self.assertTrue(np.all(lo <= hi))

    def test_no_new_token_samples_enter_old_braking_window(self):
        t = np.arange(10, 20) * 10**9
        tr = [(11 * 10**9, 5, "STOPPING"), (18 * 10**9, 5, "STOPPED_HOLD")]
        a, b, r = valid_slice(
            t, 11 * 10**9, 5, tr, {"next_tracker_accept_ros_s": 15.0}, 20 * 10**9
        )
        self.assertEqual(r["scope"], "replaced_before_recorded_settle")
        np.testing.assert_array_equal(t[a:b] // 10**9, [11, 12, 13, 14])
        a, b, r = valid_slice(t, 11 * 10**9, 5, tr, {}, 20 * 10**9)
        self.assertEqual(r["scope"], "tracker_confirmed_settle")
        self.assertEqual(t[b - 1] // 10**9, 18)


if __name__ == "__main__":
    unittest.main()
