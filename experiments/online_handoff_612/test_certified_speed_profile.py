"""State-dependent timing and identical frozen native audit regression."""

import io
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / "src/egocentric_arm_planner/scripts"))
from certified_path_contract import path_record, verify_segment
from certified_path_runtime import message, PackedPairs
from care_collision_cdf.srv import QueryCollisionCDFPairsRequest
from geometry_msgs.msg import Point
from certified_speed_profile import edge_profile, speed_limits, parameterize, execution_points
from unified_margin import H, LINKS, UnifiedMargin, Margin


def table():
    # The first axis drives each link; a wider gap allows exactly the next speed bin.
    entries = (Margin(0.001, 0.0, H + 0.001, 0.0), Margin(0.002, 0.009, H + 0.011, 0.0))
    return UnifiedMargin(
        (0.05, 0.5),
        {name: ((1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.5, entries) for name in LINKS},
        "a" * 64,
    )


class ProfileTests(unittest.TestCase):
    def test_zero_local_speed_refuses_before_subdividing(self):
        sizes = []
        floor = table().at_speed(LINKS[0], 0).r_m

        def clearance(q):
            sizes.append(len(q))
            return np.full((len(q), 7), floor)

        with self.assertRaisesRegex(ValueError, "no_supported_motion_speed"):
            edge_profile(np.zeros(7), np.eye(7)[0] * 0.20, table(), clearance,
                         0.3, 0.5, 0.02, lambda: None)
        self.assertEqual(sizes, [21])

    def test_only_tight_region_needs_additional_spatial_samples(self):
        samples = []
        floor = table().at_speed(LINKS[0], 0).r_m

        def clearance(q):
            samples.extend(q[:, 0])
            gap = floor + 0.0003 + abs(q[:, 0] - 0.10)
            return np.repeat(gap[:, None], 7, axis=1)

        x, v, t, _ = edge_profile(np.zeros(7), np.eye(7)[0] * 0.20, table(),
                                  clearance, 0.3, 0.5, 0.02, lambda: None)
        self.assertGreater(len(samples), 21)
        self.assertLess(len(samples), 48)
        self.assertTrue(all(0.09 < q < 0.11 for q in samples[21:]))
        self.assertTrue(np.all(np.diff(x) > 0))
        self.assertTrue(np.all(np.diff(t) > 0))
        self.assertLess(v[np.argmin(abs(x - 0.10))], 0.015)

    def test_inverse_includes_calibration_and_tightest_link(self):
        d = np.full((3, 7), 0.025)
        d[1, 2] = 0.010
        limits = speed_limits(table(), d, np.eye(7)[0], 1.0)
        np.testing.assert_allclose(limits, np.array([0.5, 0.05, 0.5]) * (1.0 - 1e-5))
        self.assertTrue(
            all(
                table().at_speed(name, limits[1]).r_m <= d[1, i]
                for i, name in enumerate(LINKS)
            )
        )
        d[1, 2] = 0.0055
        with self.assertRaisesRegex(
            ValueError, "static_clearance.*|.*static_clearance"
        ):
            speed_limits(table(), d, np.eye(7)[0], 1.0)

    def test_reachability_slow_region_and_checked_brake_tail(self):
        a = np.zeros(7)
        b = np.eye(7)[0] * 0.16

        def clearance(q):
            return np.repeat(
                np.where((q[:, 0] > 0.06) & (q[:, 0] < 0.10), 0.009, 0.15)[:, None],
                7,
                axis=1,
            )

        vertices = [a, b]
        parts = parameterize(vertices, table(), clearance, joint_limit=0.3)
        record = path_record(vertices, 100, "c" * 64, table().sha256)
        for part in parts:
            self.assertLessEqual(
                verify_segment(
                    record,
                    dict(part, path_id=record["path_id"]),
                    message(part["points"], 100),
                ),
                1e-6,
            )
            self.assertTrue(
                all(np.allclose(q[1:], 0.0) for t, q, v, acc in part["points"])
            )
            self.assertGreater(part["points"][-1][0], part["brake_end_s"])
        pts = execution_points(parts)
        samples = [abs(v[0]) for t, q, v, acc in pts if 0.06 < q[0] < 0.10]
        self.assertGreater(len(samples), 2)
        self.assertLessEqual(max(samples), 0.05)
        self.assertGreater(max(abs(v[0]) for t, q, v, acc in pts), 0.05)
        self.assertTrue(all(p[0] < n[0] for p, n in zip(pts, pts[1:])))
        self.assertAlmostEqual(
            pts[-1][0], sum(part["prefix_s"] for part in parts) + 0.15
        )
        np.testing.assert_allclose(pts[-1][1], b)
        np.testing.assert_allclose(pts[-1][2], 0.0)

    def test_whole_fallback_fits_final_gcdf(self):
        vertices = [np.zeros(7), np.array([0.22, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0])]
        d = lambda q: np.full((len(q), 7), 1.0)
        parts = parameterize(vertices, table(), d, joint_limit=0.4, max_knots=16)
        self.assertTrue(all(len(p["points"]) <= 16 for p in parts))
        for p in parts:
            self.assertLessEqual(
                max(np.diff([r[0] for r in p["points"][:-1]])), 0.02000001
            )
            self.assertEqual(p["points"][-1][2], [0.0] * 7)
        np.testing.assert_allclose(execution_points(parts)[-1][1], vertices[-1])

    def test_preview_batches_use_identical_ros_wire(self):
        pos = np.arange(12).reshape(4, 3) * 0.01
        q = np.arange(28).reshape(4, 7) * -0.003
        native = QueryCollisionCDFPairsRequest(
            points=[Point(*v) for v in pos], q_flat=q.ravel(), num_pairs=4
        )
        left, right = io.BytesIO(), io.BytesIO()
        native.serialize(left)
        PackedPairs(pos, q).serialize(right)
        self.assertEqual(left.getvalue(), right.getvalue())


if __name__ == "__main__":
    unittest.main()
