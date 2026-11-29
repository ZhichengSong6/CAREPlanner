#!/usr/bin/env python3
"""A native state acknowledgement admits a private simulated task only before goal publication."""

import threading
import unittest
from collections import deque
from types import SimpleNamespace

from phase_e_actuator_readiness import ActuatorReadiness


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
        self.node.rearm = lambda: (self.calls.append(1) or SimpleNamespace(success=True))
        self.healthy = dict(stamp_ns=self.now-1_000_000, command_stamp_ns=self.now-2_000_000,
                            mode=1, clock_fault=False, measured_max_rad_s=1e-14,
                            applied_max_rad_s=0.0, stopped_stamp_ns=self.now-90_000_000,
                            rearm_successes=0, rearm_rejections=0)

    def state(self, **changes):
        self.node.state_history.append((3.0, dict(self.healthy, **changes)))
        return self.node.calibrated_status(self.now, 3.0)

    def test_tracking_on_an_actually_received_zero(self):
        self.assertTrue(self.state()["ready"])
        self.assertFalse(self.state(command_stamp_ns=self.now-5_000_000)["ready"])
        self.assertFalse(self.calls)

    def test_only_explicit_native_success_after_safe_post_stop_rearm_can_arm(self):
        self.assertFalse(self.state(mode=3)["ready"])
        self.assertFalse(self.state(mode=3)["ready"])
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(self.state()["ready"])
        self.assertTrue(self.state(rearm_successes=1)["ready"])
        self.assertEqual(len(self.calls), 1)

    def test_no_reset_during_braking_or_motion_or_stale_clock(self):
        for change in (dict(mode=2), dict(mode=3, applied_max_rad_s=1e-8),
                       dict(mode=3, measured_max_rad_s=.002), dict(mode=3, clock_fault=True),
                       dict(mode=3, stopped_stamp_ns=self.now)):
            self.assertFalse(self.state(**change)["ready"])
        self.node.zero_history.clear()
        self.assertFalse(self.state(mode=3)["ready"])
        self.assertEqual(self.calls, [])

    def test_future_latched_status_cannot_allow_an_older_tracking_ack(self):
        self.assertTrue(self.state()["ready"])
        self.assertFalse(self.state(mode=3, stamp_ns=self.now+1_000_000)["ready"])
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main()
