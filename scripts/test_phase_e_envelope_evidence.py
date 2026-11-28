#!/usr/bin/env python3
"""The 10 mm diagnostic needs positive path evidence before excluding an online violation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json
import sys
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from attribute_envelope_evidence import (
    classify,
    map_state,
    successful_sweep,
    tracker_acceptances,
)
from signed_path_clearance import SignedGeometry, center_curve, midpoints_and_bounds


class EnvelopeEvidenceTests(unittest.TestCase):
    def test_missing_score_uses_tracker_and_independent_rosout(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            path = run / "window_score.json"
            archived = run / "window.zip"
            first = (
                "accepted committed trajectory seq=2 execution_stamp_ns=123 duration=.4"
            )
            second = (
                "accepted committed trajectory seq=3 execution_stamp_ns=456 duration=.4"
            )
            with ZipFile(archived, "w") as z:
                z.writestr(
                    "logs/low_level_tracker.log",
                    "[100.3, 1.012]: " + first + "\n" + second + "\n",
                )
                z.writestr(
                    "run/tracker_summary.csv",
                    "1031000000,execution_stamp_ns=123 source=active_trajectory seq=2 sample_ros_ns=1030000000 phase_s=0.02\n",
                )
            rotation = (
                run
                / "baseline/fixed/runtime/outputs/cdf_model_ab/A_ros_logs/uuid/rosout.log.1"
            )
            rotation.parent.mkdir(parents=True)
            rotation.write_text("1.013 INFO " + first + "\n2.014 INFO " + second + "\n")
            with ZipFile(archived) as z:
                rows, info = tracker_acceptances(path, z, run, "A", {123, 456, 789})
            self.assertEqual(rows[123]["tracker_accept_log_ros_s"], 1.012)
            self.assertEqual(rows[123]["tracker_accept_ros_s"], 1.010)
            self.assertEqual(
                rows[456], dict(exec_ns=456, track_seq=3, tracker_accept_ros_s=2.014)
            )
            self.assertEqual((info["direct_count"], info["rosout_count"]), (1, 1))
            self.assertEqual(info["unmatched_signed_stamps_ns"], [789])
            self.assertEqual(info["accept_log_only_stamps_ns"], [456])

    def test_existing_timeline_takes_precedence_and_requires_signed_ids(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            score = run / "score.json"
            score.write_text(
                json.dumps(
                    {
                        "timeline": {
                            "trajectories": [
                                {
                                    "exec_ns": 82,
                                    "track_seq": 4,
                                    "tracker_accept_ros_s": 1.2,
                                }
                            ]
                        }
                    }
                )
            )
            rows, info = tracker_acceptances(score, None, run, "A", {81, 82})
            self.assertEqual(set(rows), {82})
            self.assertEqual(info["source"], "score_timeline")
            with self.assertRaises(ValueError):
                tracker_acceptances(score, None, run, "A", {81})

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
