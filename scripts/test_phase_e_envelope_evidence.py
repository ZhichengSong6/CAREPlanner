#!/usr/bin/env python3
"""The 10 mm diagnostic needs positive path evidence before excluding an online violation."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from attribute_envelope_evidence import classify, map_state, successful_sweep
from signed_path_clearance import SignedGeometry, center_curve, midpoints_and_bounds


class EnvelopeEvidenceTests(unittest.TestCase):
    def test_midpoint_bound_includes_quadratic_overshoot(self):
        q = np.array([[0.0], [0.0]])
        c = center_curve(q, np.array([[1.0], [-1.0]]), np.array([0.0, 0.4]))
        self.assertAlmostEqual(c[0, 0], 0.1)
        mids, bounds = midpoints_and_bounds(q, c, 4, np.ones((1, 1)))
        for i in range(4):
            x = np.linspace(i / 4.0, (i + 1) / 4.0, 51)
            values = 4 * x * (1 - x) * c[0, 0]
            self.assertLessEqual(max(abs(values - mids[i, 0])), bounds[i, 0] + 1e-15)
        # Untimed position-only fallback: the integrated velocities disagree with knots.
        np.testing.assert_array_equal(
            center_curve(
                np.array([[0.0], [1.0]]), np.zeros((2, 1)), np.array([0.0, 0.4])
            ),
            [[0.0]],
        )

    def test_unknown_query_and_a_continuous_exclusion(self):
        point = [0.1, 0, 0.55, 0.0, 0.0, 1, 0.0, -1.0, 0.0, 0.002]
        summary = dict(
            swept_volume_margin_m=0.00075,
            candidate_count="0",
            shell_recovery_count="0",
            sweep_refinement_checks="1",
            sweep_refinement_excluded="1",
        )
        self.assertEqual(map_state(None), "not_queried")
        self.assertEqual(map_state(point), "UNKNOWN")
        self.assertEqual(
            successful_sweep(point, summary, dict(points=[point])),
            "continuous_sweep_proved_outside",
        )
        summary["sweep_refinement_excluded"] = "0"
        self.assertEqual(
            successful_sweep(point, summary, dict(points=[point])),
            "unknown_with_unresolved_support",
        )
        self.assertEqual(
            classify(
                "outside_query_set", {"status": "inconclusive"}, 0.009, None, 0.00075
            ),
            "unresolved",
        )

    def test_interior_crossing_and_near_miss(self):
        # A one-dimensional translating solid supplies a known signed distance and
        # a unit displacement bound, independent of the FK implementation.
        class Sphere(SignedGeometry):
            def __init__(self):
                self.primitives = [dict(link="link3")]
                self.lever = np.array([[1.0, 0, 0, 0, 0, 0, 0]])

            def solid_distances(self, q, coordinates):
                centers = np.zeros((len(q), 3))
                centers[:, 0] = q[:, 0]
                return (
                    np.linalg.norm(
                        centers[:, None, :] - coordinates[None, :, :], axis=2
                    )
                    - 0.001
                )[:, :, None]

        geom = Sphere()
        path = np.zeros((2, 22))
        path[:, 0] = [-0.02, 0.02]
        path[1, -1] = 100000000
        hit, near = geom.certify(path, np.array([[0, 0, 0], [0, 0.004, 0]]), 0.00075)
        self.assertEqual(hit["status"], "recorded_reference_inside")
        self.assertEqual(near["status"], "proved_outside")
        self.assertGreater(near["continuous_lower_m"], 0.00075)
        self.assertLessEqual(near["continuous_lower_m"], 0.003)
        unknown = [0, 0, 0, 0, 0, 1, 0, -1, 0, 0]
        self.assertEqual(
            classify("unknown_with_unresolved_support", hit, 0.0002, unknown, 0.00075),
            "c_review_required",
        )


if __name__ == "__main__":
    unittest.main()
