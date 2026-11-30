from collections import OrderedDict
from copy import deepcopy
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "src/egocentric_arm_planner/scripts")
)
from certified_path_runtime import Executor, registered_timing_matches


class RecoveredRegistration(unittest.TestCase):
    def setUp(self):
        self.file = dict(
            path_id="first",
            map_ns=20,
            envelope_sha256="table",
            vertices=[[0] * 7, [0.05] * 7],
            segments=[
                dict(
                    edge=0,
                    index=0,
                    final=True,
                    prefix_s=0.3,
                    brake_end_s=0.4,
                    points=[
                        [0.0, [0] * 7, [0] * 7, [0] * 7],
                        [0.3, [0.05] * 7, [0] * 7, [0] * 7],
                    ],
                )
            ],
        )
        self.next = deepcopy(self.file)
        self.next.update(path_id="rebound", map_ns=30)
        r = self.r = Executor.__new__(Executor)
        r.lock = threading.RLock()
        r.emit, r.finish, r.submit = Mock(), Mock(), Mock()
        r.certify = Mock(return_value=(self.next, {}))
        r.archive_timed_profile = Mock()
        r.registered_retry_profile = self.file
        r.grids = OrderedDict([(20, object()), (30, object())])
        r.tracker = dict(execution_state="HOLD")
        r.joints = (np.zeros(7), np.zeros(7), 1000000000)
        self.s = r.active = dict(
            token="owner",
            id=4,
            retries=0,
            phase="waiting_for_review",
            q=[0.05] * 7,
            finish_registered=True,
            recover_registered=True,
            last_raw=88,
            owner=0,
            path_id="first",
            since=0,
        )
        self.clock = patch(
            "certified_path_runtime.rospy.Time.now",
            return_value=SimpleNamespace(to_nsec=lambda: 1000000000),
        )
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def test_reject_then_safe_hold_fresh_map_full_recertification_and_unchanged_curve(
        self,
    ):
        self.r.invalidated(self.s, "snapshot_stale")
        self.assertEqual(self.s["phase"], "wait_certified_hold")
        self.r.tracker = dict(execution_state="EXECUTING")
        self.r.advance(None)
        self.r.certify.assert_not_called()
        self.r.tracker = dict(execution_state="HOLD")
        self.r.advance(None)
        self.assertEqual(self.r.certify.call_args.args[2], 30)
        self.r.submit.assert_called_once_with(self.s)
        self.assertEqual(self.s["path_id"], "rebound")
        self.assertIsNone(self.s["desc"])
        self.r.invalidated(self.s, "snapshot_stale")
        self.r.finish.assert_called_once_with(self.s, "certified_path_invalidated")

    def test_no_first_issue_on_modified_time_or_geometry(self):
        self.next["segments"][0]["points"][1][0] += 0.001
        self.r.invalidated(self.s, "snapshot_stale")
        self.r.advance(None)
        self.r.submit.assert_not_called()
        self.r.finish.assert_called_once_with(self.s, "certified_path_invalidated")
        for k, delta in ((1, 1.1e-6), (2, 1.1e-6), (3, 1.1e-6)):
            changed = deepcopy(self.file)
            changed["segments"][0]["points"][1][k][1] += delta
            self.assertFalse(registered_timing_matches(self.file, changed))

    def test_recovery_needs_live_owner_fresh_stationary_state_and_completed_brake(self):
        self.r.invalidated(dict(self.s), "stale_owner")
        self.assertEqual(self.s["retries"], 0)
        self.s.update(owner=123, hold_after=2000000000)
        self.r.invalidated(self.s, "snapshot_stale")
        self.r.advance(None)
        self.r.certify.assert_not_called()
        self.s["hold_after"] = 0
        self.r.joints = (np.zeros(7), np.zeros(7), 900000000)
        self.r.advance(None)
        self.r.certify.assert_not_called()
        self.r.joints = (np.zeros(7), np.full(7, 0.02), 1000000000)
        self.r.advance(None)
        self.r.certify.assert_not_called()
        self.r.joints = (np.zeros(7), np.zeros(7), 1000000000)
        self.next["vertices"][1][0] += 0.02
        self.r.advance(None)
        self.r.submit.assert_called_once_with(self.s)
        self.r.emit.assert_any_call(
            "registered_retry_profile",
            token="owner",
            path_id="rebound",
            prior_path_id="first",
            prior_execution_ns=123,
            matches_registered=False,
        )
