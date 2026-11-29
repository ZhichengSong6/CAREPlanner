"""Round-nine observation budget starts at the real task window and retains raw path times."""

from pathlib import Path
import json
import sys
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "src/egocentric_arm_planner/scripts")
)
from certified_path_runtime import Executor
from directed_episode_watch import DirectedWindow


class RecordingTests(unittest.TestCase):
    def test_timeout_during_active_token_returns_native_owner(self):
        w = DirectedWindow.__new__(DirectedWindow)
        w.lock = threading.Lock()
        w.token, w.owner_id, w.start, w.end = "o1", "4", 19.0, None
        w.total_budget, w.budget, w.requests = True, 20.0, Mock()
        window = {"valid": True, "start_monotonic_s": 0.0}
        with patch("directed_episode_watch.time.monotonic", side_effect=[20.0, 20.31]):
            self.assertFalse(w.finished(window))
            self.assertTrue(w.finished(window))
        w.requests.publish.assert_called_once()
        req = json.loads(w.requests.publish.call_args.args[0].data)
        self.assertEqual(
            (req["token"], req["id"], req["reason"]),
            ("o1", 4, "certified_path_invalidated"),
        )
        self.assertEqual(window["directed_termination"], "directed_timeout")

    def test_profile_archive_retains_full_signed_time_curve(self):
        sink = SimpleNamespace(events=Mock())
        record = dict(
            path_id="example",
            segments=[dict(points=[[0.0, [0.0] * 7, [0.0] * 7, [0.0] * 7]])],
        )
        with patch("rospy.Time.now") as now:
            now.return_value.to_nsec.return_value = 10
            Executor.archive_timed_profile(sink, record, "token")
        event = json.loads(sink.events.publish.call_args.args[0].data)
        self.assertEqual(
            (event["event"], event["record"], event["token"]),
            ("timed_profile", record, "token"),
        )


if __name__ == "__main__":
    unittest.main()
