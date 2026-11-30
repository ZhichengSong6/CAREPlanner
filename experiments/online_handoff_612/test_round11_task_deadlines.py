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

    def test_view_refresh_and_task_budget_use_robot_time(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from c4_4_verified_regime_manager_node import C44VerifiedRegimeManager
        from observation_research_trace import publish_task_window, completion_context
        from observation_task_rejoin import OptionalSearchBudget, OptionalSearchExpired
        manager = C44VerifiedRegimeManager.__new__(C44VerifiedRegimeManager)
        manager.qp_retry_token, manager.execution_ready = "test", True
        manager.task_stall_stamp_ns, manager.state, manager.qp_retry_mode = 0, manager.NORMAL, manager.NORMAL
        manager.qp_retry_last_send, manager.qp_retry_send_count, manager.qp_retry_pub = 0., 0, Mock()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, CARE_SIM_CLOCK_DEADLINES="true",
                CARE_TASK_FIRST_RESEARCH="true", CARE_TASK_WINDOW_FILE=str(Path(directory)/"window.json")):
            publish_task_window(500., 60., 4000000000, "experiment")
            for rate in (.5, 1.):
                ros = 4.
                steps = []
                manager.qp_retry_last_send = 0.
                with patch("rospy.Time.now", side_effect=lambda: rospy.Time.from_sec(ros)):
                    context = completion_context()
                    self.assertEqual(context["deadline_ros_s"], 64.)
                    self.assertNotIn("deadline_monotonic_s", context)
                    budget = OptionalSearchBudget({"completion": context}, limit_s=3600.)
                    for ros in (4., 4.1, 4.249, 4.25, 4.49, 4.5):
                        with patch("time.monotonic", return_value=500.+(ros-4.)/rate):
                            before = manager.qp_retry_send_count
                            manager._pump_qp_retry_locked()
                            steps.append(manager.qp_retry_send_count > before)
                    self.assertEqual(steps, [True, False, False, True, False, True])
                    ros = 64.
                    with self.assertRaises(OptionalSearchExpired):
                        budget.check("window_end")
                    self.assertIsNone(completion_context())
