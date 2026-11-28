#!/usr/bin/env python3
"""Check policy report denominators, raw time anchors and the counterfactual stopping proxy."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from report_e2_policies import (
    audit_start,
    cohort,
    covered_runs,
    curve_rows,
    stop_proxy,
    VARIANTS,
)


def source(stamp, proven, possible):
    witness = dict(curve_phase_s=0.25, link="link1", depth_mm=3.0, depth_upper_mm=3.5)
    cfg = dict(
        first_proven=witness if proven else None,
        first_possible=witness if possible else None,
        worst_proven_depth_mm=3.0 if proven else 0.0,
        worst_upper_mm=3.5 if possible else 0.0,
    )
    return dict(
        population="signed",
        raw_stamp_ns=11,
        audit_stamp_ns=22,
        execution_stamp_ns=stamp,
        freeze_ns=12,
        decision_ns=24,
        gate="safe",
        count=5,
        outcomes={VARIANTS[0]: {"scheme2": cfg}},
    )


class TestResearchPolicyReport(unittest.TestCase):
    def test_original_and_revised_e1_are_separate_cohorts(self):
        self.assertEqual(cohort("c615e1empty1"), "E1")
        self.assertEqual(cohort("c615e1rempty1"), "E1_revised")

    def test_runs_do_not_interpolate_missing_frames(self):
        t = np.array([10, 20, 30, 100, 110, 120])
        spans = covered_runs(np.array([False, True, True, True, False, True]), t, 125)
        self.assertEqual(spans, [(1, 2, 40), (3, 3, 110), (5, 5, 125)])

    def test_occupation_preserves_curve_populations_and_simulated_start(self):
        raw = source(100, True, True)
        signed = curve_rows("s", "D2", "empty", raw, VARIANTS[0], "scheme2")
        self.assertEqual(signed["nominal_first_proven_ros_ns"], 250000100)
        raw.update(population="raw_admission_rejected", execution_stamp_ns=0)
        rejected = curve_rows("s", "D2", "empty", raw, VARIANTS[0], "scheme2")
        self.assertEqual(rejected["population"], "raw_admission_rejected")
        self.assertEqual(rejected["nominal_first_proven_ros_ns"], 250000012)

    def test_freeze_and_hold_proxy_intersects_real_motion_only(self):
        score = dict(
            timeline=dict(
                trajectories=[
                    dict(tracker_accept_wall_s=1.0, exec_ns=10),
                    dict(tracker_accept_wall_s=3.0, exec_ns=20),
                    dict(tracker_accept_wall_s=4.0, exec_ns=30),
                ],
                per_second=[dict(wall_span_s=5.0)],
                episodes=[
                    dict(wall_from_s=0.0, wall_to_s=2.0),
                    dict(wall_from_s=3.0, wall_to_s=3.5),
                ],
            ),
            metrics=dict(M2_near_static_s=2.5),
        )
        amounts = stop_proxy(
            score,
            [source(10, True, True), source(20, False, True), source(30, False, False)],
            VARIANTS[0],
            "scheme2",
        )
        self.assertEqual(amounts["withheld_source_exposure_proven_s"], 2.0)
        self.assertEqual(amounts["withheld_source_exposure_possible_s"], 3.0)
        self.assertEqual(amounts["measured_moving_exposure_proven_s"], 1.0)
        self.assertEqual(amounts["measured_moving_exposure_possible_s"], 1.5)
        self.assertEqual(amounts["new_additional_static_upper_bound_s"], 2.5)

    def test_start_keeps_unknown_cell_center_and_full_volume_distinct(self):
        c = dict(
            prior_flag=0,
            certified_tof_at_start=False,
            hit_at_start=False,
            center_signed_distance_m=0.030,
            link="link1",
        )
        c[VARIANTS[0]] = dict(definite=True, possible=True)
        c[VARIANTS[1]] = dict(definite=False, possible=False)
        out = audit_start([c], {"link1": 0.009})
        self.assertEqual(out[(VARIANTS[0], "scheme1")]["initial_verdict"], "pass")
        self.assertEqual(out[(VARIANTS[0], "scheme2")]["initial_verdict"], "fail")
        self.assertEqual(out[(VARIANTS[1], "scheme2")]["initial_verdict"], "pass")


if __name__ == "__main__":
    unittest.main()
