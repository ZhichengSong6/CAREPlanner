#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from run_baseline import checked_snapshot, round3_switches, record_chain_packets
from trace_round3_window import (
    joined_exhaustions,
    native_events,
    silent_spells,
    unique_receipts,
)


class RoundThreeWindowTest(unittest.TestCase):
    def test_speed_margin_and_failure_recovery_are_staged(self):
        static=round3_switches("tracking_margin")
        recovered=round3_switches("final_recovery")
        self.assertEqual(recovered,dict(static,CARE_FINAL_FAILURE_RECOVERY="true"))
        moving=round3_switches("speed_margin")
        self.assertEqual(moving,dict(recovered,CARE_SPEED_SCHEDULED_MARGIN="true",CARE_TRACKING_INPUT_TRACE="true"))
        self.assertEqual(round3_switches("stop_recovery"),dict(moving,CARE_STOP_SWEEP_REFINEMENT="true"))
        self.assertEqual(round3_switches("final_owner_return"),dict(moving,CARE_FINAL_FAILURE_OWNER_RETURN="true"))
        self.assertNotIn("CARE_LOCAL_OBSERVATION_CHAIN",moving)

    def test_owner_return_waits_for_every_cleaned_and_armed_formal_window(self):
        from run_final_owner_window import completed_f3_windows

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def trial(tag, status, valid, cleaned=True):
                scratch = root / ".runtime_tmp" / tag
                runs = scratch / "baseline" / "runs"
                runs.mkdir(parents=True)
                (runs / (tag + ".json")).write_text(json.dumps({
                    "status": status, "result": {"benchmark_window": {"valid": valid}}}))
                if cleaned:
                    (scratch / "supervisor.cleanup.json").touch()

            trial("c616f3empty1", "COMPLETE", True)
            trial("c616f3clutter1", "COMPLETE", True, cleaned=False)
            trial("c616f3empty2", "ERROR_OR_CONTACT_ABORT", False)
            trial("c616f3rempty2", "COMPLETE", True)
            trial("c616f3empty3", "COMPLETE", False)
            self.assertEqual(completed_f3_windows(root), {("empty", "1"), ("empty", "2")})

    def test_owner_retry_is_exclusive_to_finished_prearm_failure(self):
        from run_final_owner_window import failed_before_arm

        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "original"
            runs = case / "baseline/runs"
            runs.mkdir(parents=True)
            receipt = runs / "original.json"
            (case / "supervisor.cleanup.json").touch()
            for armed, tripped, eligible in ((False, False, True), (True, False, False), (False, True, False)):
                error = repr(AssertionError({"contact_guard": {
                    "finished": True, "armed": armed, "tripped": tripped}}))
                r = {"status": "ERROR_OR_CONTACT_ABORT", "error": error}
                receipt.write_text(json.dumps(r))
                self.assertEqual(failed_before_arm(case), eligible)
                receipt.write_text(json.dumps(dict(r, result={"benchmark_window": {"valid": True}})))
                self.assertFalse(failed_before_arm(case))

    def test_chain_directed_run_preserves_frozen_configuration(self):
        base = round3_switches("slow_measure")
        chain = round3_switches("chain")
        self.assertEqual(chain, dict(base, CARE_LOCAL_OBSERVATION_CHAIN="true"))
        self.assertEqual(round3_switches("chain_target"),dict(chain, CARE_LOCAL_OBSERVATION_CHAIN_CELL="17,20,11"))
        self.assertNotIn("CARE_LOCAL_OBSERVATION_CHAIN", round3_switches("snapshot"))

    def test_only_evidence_bag_gets_original_gate_packet(self):
        first = "exec rosbag record geometry_observations.bag /clock /care_planner/perception/tof_ray_observations/source_provenance /tf\n"
        other = "exec rosbag record other.bag /clock\n"
        result = record_chain_packets(first + other)
        self.assertTrue(result.endswith(other))
        self.assertEqual(result.count("/care_planner/perception/task_tof_ray_observations"),1)
        self.assertEqual(record_chain_packets(result),result)
        with self.assertRaises(ValueError):
            record_chain_packets(other)

    def test_each_treatment_adds_exactly_one_behavior(self):
        order = ("measure_first", "measure", "contract", "budget", "snapshot")
        flags = (
            "CARE_REPLACEMENT_GRANT_DISPATCH",
            "CARE_REPLACEMENT_LOCAL_DIRECTION_CONTRACT",
            "CARE_REPLACEMENT_BUDGET_V3",
            "CARE_REPLACEMENT_SNAPSHOT_COMPUTE",
        )
        for a, b, flag in zip(order, order[1:], flags):
            before, after = round3_switches(a), round3_switches(b)
            self.assertEqual([k for k in before if before[k] != after[k]], [flag])
        self.assertEqual(
            round3_switches("snapshot")["CARE_REPLACEMENT_BUDGET_EVIDENCE_BONUS"],
            "false",
        )

    def test_source_and_binary_pinned(self):
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            binary, source = folder / "node", folder / "source.py"
            binary.write_bytes(b"binary")
            source.write_bytes(b"implementation")
            manifest = dict(
                files={source.name: digest(source)}, native_sha256=digest(binary)
            )
            (folder / "round3_sources.json").write_text(json.dumps(manifest))
            self.assertEqual(checked_snapshot(folder, binary, digest), manifest)
            source.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "Frozen source"):
                checked_snapshot(folder, binary, digest)
            binary.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "executable"):
                checked_snapshot(folder, binary, digest)

    def test_shutdown_cannot_truncate_the_duration_of_a_signed_trajectory(self):
        with patch.dict(os.environ, CARE_612_ANALYSIS_TMP=tempfile.gettempdir()):
            from handoff_data import tracker_duration

        receipt = dict(seq=116, dur=0.4)
        partial = "0[joint_velocity_rate_limiter-2] killing on exit"
        self.assertEqual(tracker_duration("0.4 s points=8", 0, 116, None), 0.4)
        self.assertEqual(tracker_duration(partial, 0, 116, receipt), 0.4)
        self.assertIsNone(tracker_duration(partial, 0, 117, receipt))
        self.assertIsNone(tracker_duration(partial, 0, 116, None))
        with self.assertRaises(ValueError):
            tracker_duration("0.2 s points=8", 0, 116, receipt)

    def test_exhaustion_at_same_raw_matches_key_and_is_window_censored(self):
        start = dict(
            event="STATE_EVIDENCE_EXHAUSTED",
            key="K",
            raw="101",
            audit="102",
            wall_s=3.0,
        )
        data = [
            start,
            dict(
                event="WRIST_EVIDENCE",
                audit="102",
                detail={"reason": "snapshot_stale"},
                wall_s=2.5,
            ),
            dict(
                event="STATE_EVIDENCE_NEXT_PLAN",
                outcome="next_plan",
                key="other",
                raw="101",
                audit="102",
                wall_s=4.0,
                wait_wall_s=1.0,
            ),
        ]
        r = joined_exhaustions(data, 6.0)[0]
        self.assertTrue(r["window_end_censored"])
        self.assertEqual(r["wait_wall_s"], 3.0)
        self.assertEqual(r["wrist"]["detail"]["reason"], "snapshot_stale")
        data.append(dict(data[-1], key="K"))
        self.assertFalse(joined_exhaustions(data, 6.0)[0]["window_end_censored"])
        # A reservation and a later hold can have identical key/raw/audit.
        # Neither a reservation nor process shutdown is evidence that the hold was followed by motion planning.
        data[-1].update(phase="ticket_reserved")
        data.append(dict(data[-1],phase="hold",outcome="censored_shutdown"))
        data.insert(0,dict(start,phase="ticket_reserved",wall_s=2.7))
        reserved,held=joined_exhaustions(data,6.)
        self.assertFalse(reserved["window_end_censored"])
        self.assertTrue(held["window_end_censored"])

    def test_silent_hold_counts_since_onset_and_keeps_separate_episodes(self):
        rows = [
            dict(event=name, wall_s=t, silent_wall_s=str(d))
            for name, t, d in (
                ("LIVENESS_SAMPLE", 1.0, 0.0),
                ("LIVENESS_STALL", 3.5, 2.5),
                ("LIVENESS_STALL", 4.0, 3.0),
                ("LIVENESS_SAMPLE", 4.5, 0.0),
                ("LIVENESS_STALL", 8.5, 2.5),
            )
        ]
        spells = silent_spells(rows, 9.0)
        self.assertEqual([x["confirmed_s"] for x in spells], [3.0, 2.5])
        self.assertEqual(spells[0]["end_uncertainty_s"], 0.5)

    def test_ros_latest_symlink_does_not_double_count_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "id").mkdir()
            (folder / "latest").symlink_to("id")
            (folder / "id/rosout.log").write_text(
                "3.05 INFO n [x] [topics: /rosout] [SMOOTH_REQUEST_RECEIPT] receipt_seq=1 wall_ns=10000000000 execution_stamp_ns=7\n"
            )
            win = dict(
                start_wall_unix_s=9.0, start_monotonic_s=0.0, end_monotonic_s=2.0
            )
            receipts = native_events(folder, win)
            self.assertEqual(len(receipts), 1)
            paired = unique_receipts(
                [dict(req=1, req_ros_s=3.0, out_exec_ns=7)], receipts
            )
            self.assertEqual(paired[0]["basis"], "execution_stamp")

    def test_cross_node_clock_skew_requires_both_request_and_execution_identity(self):
        request = dict(req=27, req_ros_s=31.017, out_exec_ns=30926000000)
        same = dict(receipt_seq="27", ros_s=31.009, execution_stamp_ns="30926000000")
        match = unique_receipts([request], [same])[0]
        self.assertEqual(match["basis"], "execution_stamp_and_ordinal")
        self.assertAlmostEqual(match["receiver_minus_tracker_ros_s"], -0.008)
        for different in (dict(same, receipt_seq="26"), dict(same, execution_stamp_ns="9")):
            self.assertIsNone(unique_receipts([request], [different])[0]["native"])

    def test_unused_credit_budget_cannot_supply_an_empirical_success_rate(self):
        from report_round3 import release

        rows = [
            dict(
                scene="empty",
                group="pool",
                M6_replacement_static_s=6.0,
                M2_static_s=25.0,
            )
            for _ in range(6)
        ]
        base = dict(
            scene="empty",
            group="snapshot",
            L1_s=0.0,
            L2_handled=0,
            L2_exhausted=0,
            L3_errors=0,
            M2_static_s=20.0,
            M3_longest_s=2.0,
            M6_replacement_static_s=5.0,
            M4_native_p90_upper_ms=100.0,
            lock_p90_upper_ms=10.0,
            guard_pass=True,
        )
        rows.extend(dict(base) for _ in range(3))
        result = release(rows, "snapshot")["empty"]
        self.assertIsNone(result["gates"]["L2"])
        self.assertFalse(result["pass_all"])
        rows[-1].update(L2_handled=1, L2_exhausted=1)
        self.assertTrue(release(rows, "snapshot")["empty"]["pass_all"])

    def test_last_action_credit_needs_its_own_execution_or_terminal_receipt(self):
        from report_round3 import signed_disposition

        debit = dict(wall_ns="1000", mode_epoch="4", lineage="9/obligation/18",
                     execution_stamp_ns="500")
        running = dict(debit, wall_ns="1001", terminal="0", state="task_continue_known_space",
                       stage="plan_request_accepted")
        stale = [dict(running, mode_epoch="3"), dict(running, execution_stamp_ns="499"),
                 dict(running, wall_ns="999"), dict(running, lineage="9/obligation/19")]
        self.assertEqual(signed_disposition(debit, stale), (False, False))
        self.assertEqual(signed_disposition(debit, [running]), (True, True))
        terminal = dict(running, terminal="1", state="task_terminal_blocked_unobservable",
                        stage="intent", execution_stamp_ns="0", intent_ros_ns="22")
        other_stop = dict(terminal, stage="tracker_hold_observed", intent_ros_ns="21")
        self.assertEqual(signed_disposition(debit, [terminal, other_stop]), (True, False))
        self.assertEqual(signed_disposition(debit, [terminal, dict(other_stop, intent_ros_ns="22")]),
                         (True, True))


if __name__ == "__main__":
    unittest.main()
