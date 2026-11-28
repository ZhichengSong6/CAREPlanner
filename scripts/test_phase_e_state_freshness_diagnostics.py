#!/usr/bin/env python3
"""Run with the ROS overlay sourced. Exercise the unchanged wrist veto and measured clocks."""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import rospy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "src" / pkg / "scripts")
    for pkg in ("egocentric_arm_planner", "care_visibility_cdf")
]
import occupied_approach_execution as wrist
from r1_state_freshness import JointArrivalClock


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.now = rospy.Time.from_sec(1.0)
        self.t = NS(header=NS(stamp=self.now), joint_names=["j"], points=[])
        self.obj = wrist.OccupiedApproach.__new__(wrist.OccupiedApproach)
        self.obj.names = ["j"]
        self.obj.node = NS(
            _latest_measured_stamp_ns=900_000_000,
            _latest_measured_q_by_name={"j": 0.0},
            _latest_measured_velocity_by_name={"j": 0.0},
            repair_acceleration_limits=[1.0],
            _duration=lambda traj: 0.01,
            _point_at_time=lambda traj, t: NS(positions=[0.0], velocities=[0.0]),
        )
        self.obj.wrist = self.obj.wrist_tree = None
        self.obj.wrist_grid = np.zeros((1, 3))
        self.obj.margin = 0.01
        for target, value in [
            (wrist.rospy.Time, "now"),
            (wrist.rospy, "logwarn"),
            (wrist.rospy, "logwarn_throttle"),
        ]:
            m = patch.object(target, value, return_value=self.now)
            m.start()
            self.addCleanup(m.stop)
        m = patch.object(wrist, "approaching_wrist_cells", return_value=np.array([0]))
        m.start()
        self.addCleanup(m.stop)
        self.reply = NS(
            valid=True,
            clock_fault=False,
            frame="base_link",
            instance="map",
            observation_mode="tof_ray",
            reason="ok",
            snapshot_stamp=self.now,
            inside_map=[True],
            occupancy=[0.0],
        )
        self.obj.wrist_query = lambda request: self.reply

    def test_snapshot_outcomes_and_same_100ms_gate(self):
        for age, valid, reason in [
            (0.1, True, None),
            (0.101, True, "snapshot_stale"),
            (0.04, False, "snapshot_invalid"),
        ]:
            self.reply.valid = valid
            self.reply.snapshot_stamp = rospy.Time.from_sec(1.0 - age)
            detail = {}
            result = self.obj.approaching_measured_wrist(self.t, detail)
            self.assertEqual(detail.get("reason"), reason)
            self.assertEqual(result, self.obj.approaching_measured_wrist(self.t))
            if reason:
                self.assertAlmostEqual(detail["snapshot_age_s"], age)
        self.reply.valid = True
        self.reply.occupancy = [1.0]
        self.assertEqual(
            self.obj.approaching_measured_wrist(self.t, {}), [0.0, 0.0, 0.0]
        )

    def test_three_measured_failures_and_service_error(self):
        for stamp, q, reason in [
            (899_999_999, {"j": 0.0}, "measured_state_stale"),
            (990_000_000, {}, "measured_state_missing_joint"),
            (990_000_000, {"j": np.nan}, "nonfinite_sweep"),
        ]:
            self.obj.node._latest_measured_stamp_ns = stamp
            self.obj.node._latest_measured_q_by_name = q
            detail = {}
            self.assertIsNone(self.obj.approaching_measured_wrist(self.t, detail))
            self.assertEqual(detail["reason"], reason)
        self.obj.node._latest_measured_q_by_name = {"j": 0.0}

        def fail(request):
            raise rospy.ServiceException("offline")

        self.obj.wrist_query = fail
        detail = {}
        self.assertIsNone(self.obj.approaching_measured_wrist(self.t, detail))
        self.assertEqual(detail["reason"], "snapshot_service_error")

    def test_r1_freshness_uses_the_selected_header(self):
        c = JointArrivalClock()
        c.observe(4.0, 4.01, 100.0)
        c.observe(4.05, 4.065, 100.11)
        v = c.at_generation(4.05, 4.21, 100.40)
        self.assertAlmostEqual(v["state_age_ros_s"], 0.16)
        self.assertAlmostEqual(v["header_age_at_callback_s"], 0.015)
        self.assertAlmostEqual(v["callback_interval_wall_s"], 0.11)
        self.assertAlmostEqual(v["clock_rate_at_callback"], 0.5)
        self.assertNotIn("callback_wall_s", c.at_generation(3.8, 4.21, 100.4))


if __name__ == "__main__":
    unittest.main()
