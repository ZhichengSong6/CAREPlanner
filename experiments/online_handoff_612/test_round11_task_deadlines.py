"""Exercise the live sender, receiver and grant state transitions across clock rates."""
import os
import unittest
from unittest.mock import Mock, patch

import rospy
from candidate_admission import CandidateSender
from optimized_trajectory_continuity_node import OptimizedTrajectoryContinuityNode
from replacement_execution_runtime import ReplacementExecution
from task_deadlines import task_now
from trajectory_msgs.msg import JointTrajectory


class TaskClockTest(unittest.TestCase):
    def run_at_rate(self, rate):
        # A physical pause between samples advances the host only.
        sender = CandidateSender(.5, .75)
        sender.pong("boot", 0.)
        raw = JointTrajectory()
        raw.header.stamp = rospy.Time(5)
        receiver = OptimizedTrajectoryContinuityNode.__new__(OptimizedTrajectoryContinuityNode)
        receiver.admission_enabled = True
        receiver._admission_expiry_count = 0
        receiver._admission_entries = {"receipt": {"stage": "gcdf", "deadline": 5.75}}
        def cancel(key, stage):
            receiver._admission_entries[key]["stage"] = stage
        receiver._admission_cancel_locked = cancel
        execution = ReplacementExecution.__new__(ReplacementExecution)
        grant = dict(lease_timing="sim_v1", deadline_ns=5750000000,
                     wait_budget_s=3., generation_budget_s=6.)
        decisions = []
        ros = 5.
        wall = 50.
        with patch.dict(os.environ, CARE_SIM_CLOCK_DEADLINES="true"), \
             patch("rospy.Time.now", side_effect=lambda: rospy.Time.from_sec(ros)), \
             patch("time.monotonic", side_effect=lambda: wall):
            execution.now = lambda: ros
            execution._validate_clock(grant)
            sender.forward(raw, task_now())
            for offset, paused in ((0.,0.), (.25,0.), (.25,4.), (.5,4.), (.749,4.), (.75,4.), (1.,4.)):
                ros, wall = 5.+offset, 50.+offset/rate+paused
                sender.tick(task_now())
                receiver._admission_expire_locked()
                decisions.append((offset, sender.last_stage, receiver._admission_entries["receipt"]["stage"],
                                  execution._expired(grant)))
        return decisions

    def test_sender_receiver_and_grant_expire_at_same_simulated_time(self):
        slow = self.run_at_rate(.5)
        self.assertEqual(slow, self.run_at_rate(1.))
        self.assertEqual(slow[1], slow[2])
        self.assertEqual(slow[4][2:], ("gcdf", False))
        self.assertEqual(slow[5][2:], ("expired", True))

    def test_legacy_lease_and_physical_compute_budget(self):
        runtime = ReplacementExecution.__new__(ReplacementExecution)
        runtime.now = lambda: 0.
        grant = dict(lease_timing="wall_v2", deadline_wall_ns=3000000000,
                     wait_budget_s=3., generation_budget_s=6.)
        with patch.dict(os.environ, CARE_SIM_CLOCK_DEADLINES="false"), patch("time.time", return_value=2.99):
            self.assertFalse(runtime._expired(grant))
            with patch("time.monotonic", return_value=8.2):
                self.assertTrue(runtime._expired(grant, compute_start=2.))
        with patch.dict(os.environ, CARE_SIM_CLOCK_DEADLINES="true"):
            with self.assertRaises(ValueError):
                runtime._validate_clock(grant)
            with self.assertRaises(ValueError):
                runtime._expired(grant)
