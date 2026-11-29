#!/usr/bin/env python3
"""Offline timeline association and the per-window release rules for case014."""

import os
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "experiments/online_handoff_612"),
    str(
        ROOT
        / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
    ),
]
os.environ.setdefault("CARE_612_ANALYSIS_TMP", "/tmp")
from handoff_data import (
    REPLAN_REQUEST,
    classify_unaccepted,
    counter_dispositions,
    finish_request_counters,
    match_raw_headers,
    transmitted_publications,
)
from replacement_timing import grant_latencies, native_grant_times, native_processing
from round2_report import geometry_release, ORIGINAL, stage_decision


class RoundTimingTests(unittest.TestCase):
    def test_explicit_raw_duplicate_refusal_is_not_a_wire_publication(self):
        actual = {1010000000, 3010000000}
        p = [(1.01, 1), (2.02, 2), (3.01, 3)]
        log = "2.015 [MONITOR_REFUSAL] action=raw_not_resubmitted raw_candidate_stamp_ns=2015000000 plan=2 reason=rejected_candidate_duplicate"
        selected, negative = transmitted_publications(p, actual, log)
        self.assertEqual(negative, {2: 2015000000})
        self.assertEqual(
            match_raw_headers(selected, actual), [(1, 1010000000), (3, 3010000000)]
        )
        with self.assertRaises(ValueError):
            match_raw_headers(transmitted_publications(p, actual, "")[0], actual)
        with self.assertRaises(ValueError):
            transmitted_publications(p, actual | {2015000000}, log)

    def test_interleaved_stdout_cannot_shorten_tracker_counter(self):
        line="smooth look-ahead replan requested execution_stamp_ns=123 phase_s=0.10 remaining_s=0.20 count="
        self.assertIsNone(REPLAN_REQUEST.search(line+"3[ERROR] ...7"))
        self.assertEqual(REPLAN_REQUEST.search(line+"37\n")[4],"37")

    def test_lazy_replacement_trace_needs_three_empty_streams_and_an_idle_scheduler(self):
        import io
        from zipfile import ZipFile
        from replacement_trace import records
        def archive(request):
            z=ZipFile(io.BytesIO(),"w")
            for key in ("trigger","request","grant"):
                z.writestr("run/candidate_replacement_"+key+".csv",request if key=="request" else "")
            z.writestr("run/local_planner_summary.csv","1200,sample candidate_replacement_trigger_count=0 candidate_replacement_pending=0 candidate_replacement_trigger_pending=0")
            return z
        with archive("") as z:self.assertEqual(records(z),[])
        with archive("1000,request_id=1") as z:
            with self.assertRaises(ValueError):records(z)

    def test_signed_during_braking_requires_a_distinct_tracker_receipt(self):
        accepted={11:{"seq":7},33:{"seq":9}}
        self.assertEqual(classify_unaccepted([11,22,33],accepted,{11,33},{},[(24,11)])[22]["stopping_execution_ns"],11)
        with self.assertRaises(ValueError):classify_unaccepted([11,22,33],accepted,{11,22},{},[(24,11)])
        with self.assertRaises(ValueError):classify_unaccepted([11,22,33],accepted,{11},{},[(34,11)])

    def test_m4_includes_flight_from_cpp_authorization_and_receiver_contention(self):
        window = dict(
            start_wall_unix_s=100.0,
            end_wall_unix_s=110.0,
            start_monotonic_s=1.0,
            end_monotonic_s=11.0,
        )
        raw = [
            b"1,request_id=1 granted=1 lease_timing=wall_v2 deadline_wall_ns=111000000000\n"
        ]
        grants = native_grant_times(raw, window)
        events = [
            dict(
                request_id=1,
                event="grant_received",
                monotonic_s=2.055,
                received_wall=2.05,
                grant=dict(granted="1", deadline_wall_ns="111000000000"),
            ),
            dict(
                request_id=1,
                event="grant_first_processed",
                monotonic_s=2.08,
                processing_delay_wall_s=0.03,
            ),
        ]
        receiver = grant_latencies(events, 1.0, 11.0, True)
        native = native_processing(events, grants, receiver, 1.0, 11.0)
        self.assertAlmostEqual(receiver["distribution"]["p90"], 0.03)
        self.assertAlmostEqual(native["p90_upper_bound_s"], 0.08)

    def test_geometry_gate_rejects_a_proven_miss_or_incomplete_evidence(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)

            def write(rel, doc):
                file = out / rel
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(json.dumps(doc))

            write(
                "fixed_mount_voxels.json",
                dict(case014_four_indices=list(range(4)), urdf_sha256="geom"),
            )
            write(
                "link1_clearance_by_window.json",
                dict(
                    urdf_sha256="geom",
                    windows={"b": {"min_gap_to_whole_cell_m": [0.0195]}},
                ),
            )
            for name, tags in [
                ("a3", ORIGINAL),
                ("a3_repeats", ["b"]),
                ("a3_p1a", ["a"]),
            ]:
                ev = dict(
                    inputs=[
                        dict(tag=t, status="complete", geometry_urdf_sha256="geom")
                        for t in tags
                    ],
                    cells=[{}],
                    class_counts={"a": 1},
                )
                write(name + "/case014_a3_cell_attribution.json", ev)
            groups = dict(
                pool=[dict(tag="b", stage="pool")], phase=[dict(tag="a", stage="p1a")]
            )
            self.assertTrue(geometry_release(out, ["p1a"], groups)["passed"])
            ev["class_counts"] = {"c": 1}
            write("a3_p1a/case014_a3_cell_attribution.json", ev)
            self.assertFalse(geometry_release(out, ["p1a"], groups)["passed"])
            ev["class_counts"] = {"a": 1}
            ev["inputs"][0]["status"] = "unresolved"
            write("a3_p1a/case014_a3_cell_attribution.json", ev)
            self.assertFalse(geometry_release(out, ["p1a"], groups)["passed"])

    def test_two_counter_changes_use_exact_execution_identity(self):
        self.assertEqual(
            counter_dispositions([11, 22], 1, 1, {22}), ["accepted", "busy"]
        )
        self.assertEqual(
            counter_dispositions([11, 22], 1, 1, {11}), ["busy", "accepted"]
        )
        self.assertEqual(
            counter_dispositions([11, 22], 1, 1, set()),
            ["ambiguous_counter_receipt"] * 2,
        )

    def test_late_unique_header_and_ambiguous_stream(self):
        self.assertEqual(
            match_raw_headers([(1.043, 7), (1.2, 8)], [10**9, 1200000000]),
            [(7, 10**9), (8, 1200000000)],
        )
        with self.assertRaises(ValueError):
            match_raw_headers([(1.0625, 7), (1.125, 8)], [10**9, 1125000000])
        with self.assertRaises(ValueError):
            match_raw_headers([(1.0, 7)], [])

    def test_keep_in_window_request_after_last_disposition(self):
        records = {1: {"t": 1.0, "kind": "busy"}, 2: {"t": 1.5}, 3: {"t": 4.1}}
        finish_request_counters(records, 1, 1.4, 4.0)
        self.assertEqual(set(records), {1, 2})
        self.assertEqual(records[2]["kind"], "no_counter_receipt")
        self.assertIsNone(records[2]["seen"])
        with self.assertRaises(ValueError):
            finish_request_counters({1: {"t": 0.5}}, 0, 1.0, 2.0)

    def test_positive_grants_real_checks_and_right_censoring(self):
        def event(key, name, t, **extra):
            return dict(request_id=key, event=name, monotonic_s=t, **extra)

        items = [
            event(1, "grant_first_processed", 1.9, processing_delay_wall_s=0.001),
            event(1, "grant_received", 2.01, received_wall=2.0, grant={"granted": "1"}),
            event(1, "grant_first_processed", 2.04, processing_delay_wall_s=0.039),
            event(1, "grant_first_stable_seed", 2.3, processing_delay_wall_s=0.3),
            event(2, "grant_received", 2.3, grant={"granted": "1"}),
            event(3, "grant_received", 2.99, grant={"granted": "1"}),
            event(4, "grant_received", 2.9, grant={"granted": "0"}),
        ]
        r = grant_latencies(items, 1.0, 3.0, True)
        self.assertEqual(r["distribution"]["p90"], 0.039)
        self.assertIsNone(r["p90_upper_bound_s"])
        self.assertEqual(r["milestones"]["first_stable_seed_s"]["p90"], 0.3)
        self.assertEqual(r["unserviced_50ms"], [2])
        self.assertEqual(r["right_censored"], [3])
        self.assertEqual(len(r["requests"]), 3)

    def test_a_late_window_prevents_release_despite_lower_median(self):
        def trial(n, p90):
            return dict(
                tag=str(n),
                timing=dict(
                    native_grants=dict(
                        distribution=dict(p90=p90),
                        p90_upper_bound_s=p90,
                        unserviced_50ms=[],
                    ),
                    cycle_completion_wall_s=dict(p90=0.1),
                    skipped_fraction=0.01,
                    tick_errors=0,
                ),
                score=dict(
                    metrics=dict(M6_replacement_static_s=1.0),
                    guardrail_absolute=dict(passed=True),
                    guardrail_relative=dict(
                        nondegraded=True, within_range=True, metrics={}
                    ),
                ),
            )

        pool = [trial(i, v) for i, v in enumerate([0.1, 0.11, 0.12, 0.13, 0.14, 0.15])]
        new = [trial(i, v) for i, v in enumerate([0.01, 0.02, 0.08])]
        dec = stage_decision(new, pool)
        self.assertTrue(dec["checks"]["m4_improved_outside_baseline"])
        self.assertFalse(dec["checks"]["m4_each_below_50ms"])
        self.assertFalse(dec["passed"])
        self.assertTrue(
            stage_decision([trial(i, 0.04) for i in range(3)], pool)["passed"]
        )


if __name__ == "__main__":
    unittest.main()
