#!/usr/bin/env python3
"""Link an aged native input to same-host monotonic stages and an independent published sequence."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from monitor_grid_replay import states_from_grid, replay
from trace_grid_staleness import analyze_one, confirm_publisher_coverage, grid_series
from score_tracking_stops import tracker_events, joined_stop_events, event_window_ns


def stage(source, begin, acquired, send):
    return dict(
        source_ns=source * 10**6,
        revision=7,
        entered_ns=begin * 10**6,
        acquired_ns=acquired * 10**6,
        send_ns=send * 10**6,
    )


def stop():
    return dict(
        execution_stamp_ns=13,
        reason="map_stale",
        grid_stamp_ns=10**9,
        decision_ros_ns=1110 * 10**6,
        decision_mono_ns=200 * 10**6,
        grid_seq=55,
        grid_rx_mono_ns=90 * 10**6,
    )


class Tests(unittest.TestCase):
    def test_wait_for_map_lock_requires_independent_publication_sequence(self):
        rows = [stage(1000, 83, 85, 86), stage(1112, 92, 202, 203)]
        d = analyze_one(stop(), rows)
        self.assertEqual(
            d["classification"],
            "no_fresh_publication_dominant_waiting_for_map_query_mutex",
        )
        self.assertEqual(
            d["mapper_wall_occupation_ms"]["waiting_for_map_query_mutex"], 108.0
        )
        confirm_publisher_coverage(d, rows, {55: 10**9, 57: 1112 * 10**6})
        self.assertEqual(
            d["classification"], "unresolved_incomplete_grid_publication_sequence"
        )
        e = analyze_one(stop(), rows)
        confirm_publisher_coverage(e, rows, {55: 10**9, 56: 1112 * 10**6})
        self.assertTrue(e["complete_independent_publication_coverage"])

    def test_fresh_publish_with_older_tracker_latch_is_transport_interval(self):
        r = analyze_one(
            stop(),
            [
                stage(1000, 82, 85, 86),
                stage(1080, 158, 160, 166),
                stage(1115, 201, 202, 207),
            ],
        )
        self.assertEqual(r["classification"], "fresh_publish_invoked_but_not_latched")
        self.assertEqual(r["old_send_to_tracker_rx_wall_ms"], 4.0)
        self.assertEqual(r["time_after_first_fresh_publish_call_wall_ms"], 34.0)
        self.assertEqual(r["fresh_publish_calls_before_stop"], 1)

    def test_alias_clocks_and_physical_vectors_are_decoded(self):
        s = "[TRACKING_STOP_SWEEP] stamp_ns=240 execution_stamp_ns=200 reason=map_stale map_stamp_ns=10 map_age_s=0.102 decision_ros_ns=260 decision_mono_ns=270 joint_stamp_ns=255 joint_rx_mono_ns=261 grid_stamp_ns=10 grid_seq=3 grid_rx_mono_ns=30 used_q=0,0,1,0,0,0,0 used_dq=0.03,1e-9,-0.02,0,0,0,0"
        z = tracker_events(s)[0]
        self.assertEqual((z["decision_stamp_ns"], z["measured_stamp_ns"]), (260, 255))
        self.assertEqual(z["used_dq"][1], 1e-9)
        self.assertEqual(event_window_ns(z), 260)
        corrupted = s.replace("grid_seq=3 ", "grid_seq=7 ")
        self.assertEqual(joined_stop_events(corrupted, s)[0]["grid_seq"], 3)
        sample = "[TRACKING_GRID_STAGE] source_ns=10 revision=3 entered_mono_ns=4 acquired_mono_ns=5 send_mono_ns=8"
        self.assertEqual(len(grid_series(sample + "\n" + sample)), 1)
        damaged = sample.replace("send_mono_ns=8", "send_mono_ns=2[WARN]")
        self.assertEqual(grid_series(damaged + "\n" + sample), grid_series(sample))

    def test_grid_decoding_preserves_xyz_and_occupied_veto(self):
        chunks = []
        lo = np.array([-1.0, -0.5, 0.0])
        for i in range(2):
            chunks.append(
                np.array([lo[0], lo[1] + i * 0.05, 0.0, 0.05], dtype="<f8").tobytes()
                + bytes([i, i + 1])
            )
        cloud = SimpleNamespace(
            height=1,
            width=2,
            fields=[None] * 4 + [SimpleNamespace(name="state", offset=32, count=2)],
            header=SimpleNamespace(frame_id="base_link"),
            is_bigendian=False,
            point_step=34,
            row_step=68,
            data=b"".join(chunks),
        )
        with patch.object(replay, "SHAPE", (1, 2, 2)), patch.object(replay, "LO", lo):
            self.assertEqual(states_from_grid(cloud).tolist(), [0, 1, 1, 2])


if __name__ == "__main__":
    unittest.main()
