#!/usr/bin/env python3
"""A native state acknowledgement admits a private simulated task only before goal publication."""

import threading
import sys
import json
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

from phase_e_actuator_readiness import ActuatorReadiness

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from audit_round7_startup import decision, summarize


class NativeStartupTests(unittest.TestCase):
    now = 1_000_000_000

    def setUp(self):
        self.calls = []
        self.node = ActuatorReadiness.__new__(ActuatorReadiness)
        self.node.lock = threading.Lock()
        self.node.state_history = deque()
        self.node.zero_history = deque([(self.now - 2_000_000, 3.0)])
        self.node.state_failure = None
        self.node.rearm_attempts = []
        self.node.rearm = lambda: (
            self.calls.append(1) or SimpleNamespace(success=True)
        )
        self.healthy = dict(
            stamp_ns=self.now - 1_000_000,
            command_stamp_ns=self.now - 2_000_000,
            mode=1,
            clock_fault=False,
            measured_max_rad_s=1e-14,
            applied_max_rad_s=0.0,
            stopped_stamp_ns=self.now - 90_000_000,
            rearm_successes=0,
            rearm_rejections=0,
        )

    def state(self, **changes):
        self.node.state_history.append((3.0, dict(self.healthy, **changes)))
        return self.node.calibrated_status(self.now, 3.0)

    def test_tracking_on_an_actually_received_zero(self):
        self.assertTrue(self.state()["ready"])
        self.assertFalse(self.state(command_stamp_ns=self.now - 5_000_000)["ready"])
        self.assertFalse(self.calls)

    def test_only_explicit_native_success_after_safe_post_stop_rearm_can_arm(self):
        self.assertFalse(self.state(mode=3)["ready"])
        self.assertFalse(self.state(mode=3)["ready"])
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(self.state()["ready"])
        self.assertTrue(self.state(rearm_successes=1)["ready"])
        self.assertEqual(len(self.calls), 1)

    def test_no_reset_during_braking_or_motion_or_stale_clock(self):
        for change in (
            dict(mode=2),
            dict(mode=3, applied_max_rad_s=1e-8),
            dict(mode=3, measured_max_rad_s=0.002),
            dict(mode=3, clock_fault=True),
            dict(mode=3, stopped_stamp_ns=self.now),
        ):
            self.assertFalse(self.state(**change)["ready"])
        self.node.zero_history.clear()
        self.assertFalse(self.state(mode=3)["ready"])
        self.assertEqual(self.calls, [])

    def test_future_latched_status_cannot_allow_an_older_tracking_ack(self):
        self.assertTrue(self.state()["ready"])
        self.assertFalse(self.state(mode=3, stamp_ns=self.now + 1_000_000)["ready"])
        self.assertFalse(self.calls)

    def test_task_time_latch_is_retained_even_before_first_nonzero(self):
        prev = dict(mode=1, fault_ns=700, rearm_successes=1)
        now = dict(mode=3, fault_ns=1_002, rearm_successes=1)
        self.assertEqual(
            decision(1_000, prev, now, True), "included_true_actuator_start"
        )
        self.assertEqual(
            decision(1_000, dict(now, fault_ns=700), dict(now, fault_ns=700), False),
            "excluded_pre_goal_native_latch",
        )

    def test_error_after_actual_arm_does_not_allow_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / ".runtime_tmp/proof/baseline"
            runs = local / "runs"
            runs.mkdir(parents=True)
            (runs / "proof.json").write_text(
                json.dumps(
                    {
                        "status": "ERROR",
                        "error": "secondary check reported 'armed': False",
                    }
                )
            )
            origin = local / "fixed/runtime/outputs/c5_5_vbc_gcdf_regime/x/run"
            origin.mkdir(parents=True)
            goal = origin / "goal_stop_status.json"
            goal.write_text(
                json.dumps(
                    {
                        "benchmark_window": {
                            "valid": True,
                            "start_ros_ns": 100,
                            "end_ros_ns": 900,
                        }
                    }
                )
            )
            row = summarize(root, "proof")
            self.assertTrue(row["armed"])
            self.assertEqual(row["admission"], "unverified_missing_native_state")
            goal.write_text(
                json.dumps(
                    {
                        "benchmark_window": {"valid": False},
                        "startup_error": "benchmark_not_armed: missing recorder",
                    }
                )
            )
            self.assertEqual(
                summarize(root, "proof")["admission"], "excluded_benchmark_not_armed"
            )


if __name__ == "__main__":
    unittest.main()
