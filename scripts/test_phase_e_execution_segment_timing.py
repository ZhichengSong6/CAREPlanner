#!/usr/bin/env python3
"""Timing reports use the certified prefix chosen by each audit mode."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src/egocentric_arm_planner/scripts")
)
from handoff_schedule import certified_segment_times


class SegmentTiming(unittest.TestCase):
    points = [SimpleNamespace(time_from_start=SimpleNamespace(to_sec=lambda: 0.6))]

    def test_task_shortening_and_repair(self):
        diag = dict(
            task_execution_prefix_s=0.1,
            cycle_recovery_prefix_s=0.25,
            brake_duration_s=0.25,
        )
        self.assertEqual(
            certified_segment_times(self.points, diag, "full_horizon"), (0.1, 0.35, 0.6)
        )
        self.assertEqual(
            certified_segment_times(self.points, diag, "repair_prefix_brake_hold"),
            (0.25, 0.5, 0.6),
        )

    def test_no_certified_tail(self):
        for diag in ({}, dict(task_execution_prefix_s=0.45, brake_duration_s=0.25)):
            start, brake_end, end = certified_segment_times(
                self.points, diag, "full_horizon"
            )
            self.assertTrue(math.isnan(start) and math.isnan(brake_end))
            self.assertEqual(end, 0.6)


if __name__ == "__main__":
    unittest.main()
