#!/usr/bin/env python3
"""Exercise native timing evidence and strict historical planner-idle HOLD bounds."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from historical_liveness import (
    Clock,
    add_span_receipts,
    native_planner_evidence,
    recorded_state_runs,
    sensor_clock_sources,
    subtract,
    summaries,
    work_by_sequence,
)


class LinearClock:
    unix = 100.0
    scale = 1.0
    duration = 20.0

    def __init__(self, time_scale=1.0):
        self.time_scale = time_scale

    def bracket(self, value):
        wall = np.asarray(value) * self.time_scale
        return wall, wall

    def inner(self, a, b):
        return self.bracket(a)[1], self.bracket(b)[0]


class HistoricalLivenessTest(unittest.TestCase):
    def test_ties_and_out_of_order_anchors_enlarge_timestamp_uncertainty(self):
        clock = Clock.__new__(Clock)
        clock.wall = np.arange(6)
        ros = np.array([0.0, 1.0, 1.2, 1.1, 1.2, 2.0])
        clock.ros_high = np.maximum.accumulate(ros)
        clock.ros_low = np.minimum.accumulate(ros[::-1])[::-1]
        self.assertEqual(clock.bracket(1.15), (1, 4))
        self.assertEqual(clock.bracket(1.2), (1, 5))

    def test_strict_duration_and_fragmented_work(self):
        spans = [(0, 4), (5, 7), (8, 14.1)]
        confirmed = [(0.0, 2.02), (8, 10.2), (11, 13.3)]
        result = summaries(spans, confirmed)
        self.assertEqual(result["episodes_lower_bound"], 2)
        self.assertEqual(result["episodes_upper_bound"], 4)
        self.assertEqual(result["unresolved_possible_contiguous_intervals"], 2)
        self.assertEqual(len(result["confirmed_long_spans"]), 3)
        self.assertEqual(summaries([(1, 3)], [(1, 3)])["episodes_upper_bound"], 0)
        self.assertEqual(subtract([(0, 8)], [(3, 4), (4, 6)]), [(0, 3), (6, 8)])

    def test_ros_freshness_for_measured_state_and_wall_freshness_for_tracker(self):
        clock = LinearClock(time_scale=4)
        measured = recorded_state_runs(
            clock, [0, 0.1, 0.21, 0.5, 0.59], [True] * 5, 0.2, ros_freshness=True
        )
        self.assertEqual(measured[0], [(0, 0.84), (2.0, 2.36)])
        tracker = recorded_state_runs(
            clock, [0, 0.1, 0.21, 0.5, 0.59], [True, True, True, False, False], 0.3
        )
        self.assertEqual(tracker[0], [])
        self.assertEqual(tracker[1], [(0, 20)])
        measured = recorded_state_runs(
            clock,
            [0, 0.1, 0.21, 0.5, 0.59],
            [True, True, True, False, False],
            0.2,
            ros_freshness=True,
        )
        self.assertEqual(measured[1], [(0.0, 2.0), (2.36, 20.0)])

    def test_plan_sequence_bounds_require_native_state_of_the_same_identity(self):
        def point(t, plan, running):
            return t, dict(plan_seq=str(plan), running=str(int(running)))

        snapshots = [
            point(1, 3, True),
            point(3, 3, True),
            point(4, 3, False),
            point(5, 3, False),
            point(7, 4, False),
            point(8, 5, True),
        ]
        running, idle = work_by_sequence(snapshots, LinearClock(), [(6.5, "5")])
        self.assertEqual(running, [(1, 3), (6.5, 8)])
        self.assertEqual(idle, [(4, 5)])

    def test_closed_queue_native_markers_match_score_and_deduplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            line = "3.5 [SMOOTH_BUSY] plan_seq=7 running=1 queued=0\n"
            (path / "native_tracker_events.log").write_text(
                "5 [PLAN_BLOCKED] reason=replacement_pending wall_s_start=102 wall_s_end=105 duration_s=3 mode_epoch=4 requested=0\n"
                "5 [PLAN_BLOCKED] reason=state_evidence_retry_pending wall_s_start=106 wall_s_end=107 duration_s=1 mode_epoch=4 requested=1\n"
                "3 [LocalSparseSCPPlanner] plan 7 started reason=accepted\n"
                + line
                + line
            )
            intervals = [
                dict(
                    from_wall_s=2,
                    to_wall_s=5,
                    reason="replacement_pending",
                    requested=0,
                    epoch=4,
                ),
                dict(
                    from_wall_s=6,
                    to_wall_s=7,
                    reason="state_evidence_retry_pending",
                    requested=1,
                    epoch=4,
                ),
            ]
            parsed = native_planner_evidence(
                path, LinearClock(), dict(blocked_intervals=intervals)
            )
            self.assertEqual(
                parsed, ([(6, 7)], [(2, 5)], [], {(3.0, "7"), (3.5, "7")}, 1)
            )
            with self.assertRaisesRegex(ValueError, "differ"):
                native_planner_evidence(path, LinearClock(), dict(blocked_intervals=[]))
            spans = [dict(start_wall_s=3, end_wall_s=5)]
            add_span_receipts(
                spans,
                [
                    dict(
                        request_id=2,
                        trigger_reason="observation_no_progress",
                        mode_epoch=7,
                        from_wall_s=2.5,
                        to_wall_s=4.5,
                    )
                ],
                parsed[1],
                [(3.1, 4.8)],
            )
            self.assertAlmostEqual(spans[0]["confirmed_l1_overlap_s"], 1.7)
            self.assertEqual(
                spans[0]["replacement_grant_receipts"][0]["overlap_s"], 1.5
            )

    def test_only_forwarded_packet_identity_from_the_same_archive_supplies_clock_evidence(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            case = base / "case"
            out = base / "study"
            adapter = (
                case
                / "baseline/fixed/runtime/logs/run_001/case_014/run/valid_interval_rays.jsonl"
            )
            adapter.parent.mkdir(parents=True)
            adapter.write_text(
                json.dumps(dict(input_stamp_ns=3, input_sha256="original")) + "\n"
            )
            sensor = base / "sensor.jsonl"
            hits = [
                dict(
                    event="forwarded",
                    stamp_ns=3,
                    sha256=sha,
                    monotonic_ns=10**9,
                    ros_ns=2 * 10**9,
                )
                for sha in ("original", "wrong")
            ]
            sensor.write_text("".join(json.dumps(hit) + "\n" for hit in hits))
            receipt = dict(actual_environment={"CARE_SENSOR_GATE_TRACE": str(sensor)})
            clocks, evidence = sensor_clock_sources(case, "case_014", receipt, out)
            self.assertEqual(clocks, [(1.0, 2.0)])
            self.assertEqual(
                (evidence["matched_to_adapter"], evidence["forwarded"]), (1, 2)
            )
            sensor.unlink()
            self.assertEqual(
                sensor_clock_sources(case, "case_014", receipt, out)[0], clocks
            )


if __name__ == "__main__":
    unittest.main()
