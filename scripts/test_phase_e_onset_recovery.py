#!/usr/bin/env python3
"""Demand the exact signed owner and an actual next task action after a start refusal."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612"))
from audit_start_refusal_recovery import join_refusals


class StartRefusal(unittest.TestCase):
    def setUp(self):
        self.window = dict(start_wall_unix_s=1000., start_monotonic_s=400., end_monotonic_s=460.,
                           start_ros_ns=900, end_ros_ns=2000)
        self.d = {"512": {"decision_ns": "1120", "measured_stamp_ns": "1100"}}
        self.s = {"512": dict(execution_stamp_ns="512", raw_candidate_stamp_ns="200",
                              audited_trajectory_stamp_ns="300", path_signature="c"*64)}
        self.p = {"512": dict(self.s["512"], goal="1", wall_ns="1010000000000",
                              action="start_refused_hold", consecutive="2")}
        self.actual = dict(event="actual_plan", wall=10.3, goal="1", plan="7")
        self.later_terminal = dict(event="named_terminal", wall=11., goal="1", reason="known_blocker")

    def events(self, starts=(), terminals=()):
        return join_refusals(self.d, self.s, self.p, {"512":9.96},
                             list(starts), list(terminals), self.window)[0]

    def test_real_solver_and_refusal_transport_have_separate_clocks(self):
        row = self.events([dict(self.actual, wall=9.99), dict(self.actual, goal="2", wall=10.1),
                           self.actual], [self.later_terminal])
        self.assertTrue(row["same_signed_candidate"])
        self.assertEqual(row["outcome"], "actual_plan")
        self.assertAlmostEqual(row["receipt_to_work_wall_s"], .3)
        self.assertAlmostEqual(row["tracker_to_work_wall_s"], .34)
        self.assertEqual(self.events([], [self.later_terminal])["outcome"], "named_terminal")

    def test_reversible_hold_does_not_close_recovery(self):
        row = self.events()
        self.assertEqual(row["outcome"], "window_censored")
        self.assertAlmostEqual(row["censored_after_receipt_s"], 50.)

    def test_foreign_audit_or_missing_negative_does_not_close_recovery(self):
        self.p["512"]["audited_trajectory_stamp_ns"] = "301"
        self.assertEqual(self.events([self.actual])["outcome"], "contradictory_planner_receipt")
        self.p.clear()
        self.assertEqual(self.events([self.actual])["outcome"], "missing_planner_receipt")
        self.s["512"].pop("path_signature")
        self.assertEqual(self.events([self.actual])["outcome"], "missing_signed_candidate")


if __name__ == "__main__":
    unittest.main()
