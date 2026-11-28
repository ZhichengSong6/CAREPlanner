#!/usr/bin/env python3
"""Exercise mutually exclusive static classes, sampled timing and exact QP identities."""

import sys
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from slow_motion_attribution import classify, observed_references, run_scene, sample
from slow_motion_solves import hypotheses, raw_pairs
from run_baseline import round3_switches


class SlowMotionTest(unittest.TestCase):
    def test_directed_run_reads_the_recorded_scene(self):
        with TemporaryDirectory() as scratch:
            case = Path(scratch)
            runs = case / "baseline/runs"
            runs.mkdir(parents=True)
            (runs / "target1.json").write_text('{"configuration":"baseline"}')
            self.assertEqual(run_scene(case, "target1"), "empty")

    def test_joint_threshold_and_controller_source(self):
        labels = classify(
            np.array([0.0, 0.01, 0.01, 0.0101, 0.0, 0.0, 0.0]),
            np.array(
                [
                    "active_trajectory",
                    "active_trajectory",
                    "external_vbc_hold",
                    "last_reference_hold",
                    "active_trajectory",
                    "other",
                    "active_trajectory",
                ]
            ),
            np.array(
                [
                    "EXECUTING",
                    "EXECUTING",
                    "EXECUTING",
                    "HOLD",
                    "EXECUTING",
                    "OTHER",
                    "EXECUTING",
                ]
            ),
            np.array([True] * 6 + [False]),
            np.array([0.01, 0.011, 0.2, 0.0, 0.0, 0.0, 0.1]),
            np.array([True] * 4 + [False, True, True]),
        )
        self.assertEqual(
            labels.tolist(),
            [
                "executing_slow",
                "executing_tracking_lag",
                "hold",
                "motion",
                "missing_evidence",
                "missing_evidence",
                "missing_evidence",
            ],
        )

    def test_certified_brake_hold_and_prefix_with_lineage(self):
        t = np.arange(0.0, 0.401, 0.01)
        tr = dict(
            t=t,
            source=np.array(["active_trajectory"] * len(t)),
            state=np.array(["EXECUTING"] * len(t)),
            id=np.array([205] * len(t)),
            phase=t,
        )
        joints = np.zeros((len(t), 15))
        joints[:, 0] = t
        cat, intervals = sample(
            0.01,
            0.0,
            0.4,
            np.array([[0.0, 0.0], [0.4, 0.4]]),
            joints,
            tr,
            np.stack([t, np.zeros(len(t))], axis=1),
            {205: {"prefix": 0.25, "brake_s": 0.05, "raw": 104}},
        )
        self.assertAlmostEqual(cat["slow_task_prefix_s"], 0.25)
        self.assertAlmostEqual(cat["slow_certified_brake_s"], 0.05)
        self.assertAlmostEqual(cat["slow_certified_hold_tail_s"], 0.1)
        self.assertEqual({r["raw_stamp_ns"] for r in intervals}, {104})

    def test_candidate_identity_and_joint_families(self):
        self.assertFalse(raw_pairs([(102, {}), (105, {})], {102: None}))
        self.assertEqual(
            raw_pairs([(104, {"a": 1}), (106, {"b": 1})], {100: None, 105: None}), {}
        )
        self.assertEqual(
            raw_pairs([(100, {"a": 1}), (120, {"b": 1})], {99: None, 119: None})[99],
            {"a": 1},
        )
        e = {
            "same_qp_solution": "1",
            "fixed_recheck": "0",
            "gcdf_dual_active": "1",
            "accel_dual_active": "2",
        }
        self.assertEqual(
            hypotheses(e), (["gcdf", "accel"], "joint_constraint_evidence")
        )
        self.assertFalse(hypotheses(dict(e, fixed_recheck="1"))[0])
        self.assertFalse(hypotheses(dict(e, same_qp_solution="0"))[0])

    def test_issued_peak_requires_real_trajectory_identity(self):
        tracker = dict(
            t=np.array([0.0, 0.01, 0.02, 0.03]),
            source=np.array(["active_trajectory"] * 4),
            state=np.array(["EXECUTING"] * 4),
            id=np.array([10, 10, 20, 20]),
            phase=np.array([0.0, 0.01, 0.0, 0.01]),
        )
        command = np.array([[0.005, 0.03], [0.015, 0.8], [0.02, 0.2], [0.025, 0.1]])
        actual = observed_references(
            tracker,
            command,
            {10: {"raw": 1, "prefix": 0.25}, 20: {"raw": 2, "prefix": 0.25}},
        )
        self.assertEqual(actual[0]["issued_samples_owner_boundary"], 1)
        self.assertAlmostEqual(actual[0]["issued_peak_rad_s"], 0.03)
        self.assertAlmostEqual(actual[1]["issued_peak_rad_s"], 0.2)

    def test_frozen_switches(self):
        old, new = round3_switches("snapshot"), round3_switches("slow_measure")
        self.assertEqual(new.pop("CARE_SLOW_MOTION_DIAGNOSTICS"), "true")
        self.assertEqual(old, new)
        self.assertNotIn("CARE_SLOW_MOTION_DIAGNOSTICS", old)


if __name__ == "__main__":
    unittest.main()
