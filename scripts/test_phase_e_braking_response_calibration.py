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
