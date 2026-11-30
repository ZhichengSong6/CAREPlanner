"""R9 evidence and safety ownership survive the directed full-path retention option."""

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/care_visibility_cdf/scripts"))
sys.path.insert(0, str(ROOT / "src/egocentric_arm_planner/scripts"))
from viewpoint_goal import ViewpointRuntime
from certified_path_runtime import Executor


class RegisteredPath(TestCase):
    def setUp(self):
        v = self.v = ViewpointRuntime.__new__(ViewpointRuntime)
        v.lock = threading.RLock()
        v.log = mock.Mock()
        v.request = mock.Mock()
        v.grid = {"state": np.ones((1, 1, 1), dtype=np.uint8), "stamp_ns": 150}
        v.active = {
            "id": 19,
            "token": "match",
            "cell": (0, 0, 0),
            "start_ns": 100,
            "ended": False,
            "accepted": True,
            "finish_registered": True,
            "proven": set(),
            "counts": {},
            "updates": [
                dict(source_ns=105, fused_ns=110, map_ns=120, flat=0, sensor=2)
            ],
        }
        v.raw_frames = {110: ("raw", None)}
        v.filtered = {110: ("filter", None)}
        v.ready = {(110, 2, 105): "raw"}
        self.proof = {"map_ns": 120, "source_ns": 105, "fused_ns": 110}
        m = mock.patch("viewpoint_goal.match_update", return_value=self.proof)
        m.start()
        self.addCleanup(m.stop)
        self.cb = lambda token, step: v.certified_event_cb(
            SimpleNamespace(
                data=json.dumps(
                    dict(
                        event="committed",
                        token=token,
                        segment=step,
                        execution_ns=100,
                        path_id="frozen_path",
                    )
                )
            )
        )

    def test_first_evidence_is_latched_once_after_owned_signed_segment(self):
        v = self.v
        self.cb("wrong", 0)
        self.cb("match", 1)
        self.assertNotIn("certified_path_id", v.active)
        self.cb("match", 0)
        v.resolve()
        v.resolve()
        self.assertEqual(v.active["first_path_observation"], self.proof)
        self.assertFalse(v.active["ended"])
        v.request.publish.assert_not_called()
        self.assertEqual([c.args[0] for c in v.log.call_args_list].count("observed"), 1)
        self.assertTrue(v.check_latched_map(v.active, 180))
        self.assertFalse(v.active["ended"])
        v.check_latched_map(v.active, 100000151)
        self.assertTrue(v.active["ended"])
        self.assertEqual(
            json.loads(v.request.publish.call_args.args[0])["reason"],
            "certified_path_invalidated",
        )

    def test_unproven_or_unbound_cannot_keep_the_lease(self):
        v = self.v
        with mock.patch("viewpoint_goal.match_update", return_value=None):
            v.resolve()
            self.assertNotIn("first_path_observation", v.active)
        v.resolve()
        self.assertTrue(v.active["ended"])
        self.assertEqual(
            json.loads(v.request.publish.call_args.args[0])["reason"], "observed"
        )

    def test_default_releases_real_observation(self):
        v = self.v
        self.cb("match", 0)
        v.active["finish_registered"] = False
        v.resolve()
        self.assertTrue(v.active["ended"])
        self.assertNotIn("first_path_observation", v.active)

    def test_safety_failure_retires_matching_owner_without_replanning_curve(self):
        runtime = Executor.__new__(Executor)
        runtime.lock = threading.RLock()
        s = runtime.active = dict(
            token="match",
            id=19,
            path_id="frozen_path",
            owner=123,
            finish_registered=True,
            retries=0,
        )
        runtime.emit = mock.Mock()
        runtime.finish = mock.Mock()
        runtime.tracker_cb(
            SimpleNamespace(data="execution_stamp_ns=124 execution_state=STOPPING")
        )
        runtime.finish.assert_not_called()
        runtime.tracker_cb(
            SimpleNamespace(data="execution_stamp_ns=123 execution_state=STOPPING")
        )
        runtime.finish.assert_called_once_with(s, "certified_path_invalidated")
        runtime.finish.reset_mock()
        runtime.invalidated(s, "state_evidence")
        runtime.finish.assert_called_once_with(s, "certified_path_invalidated")
        runtime.finish.reset_mock()
        s["finish_registered"] = False
        runtime.invalidated(s, "state_evidence")
        runtime.finish.assert_not_called()
        self.assertEqual(s["phase"], "wait_certified_hold")
