#!/usr/bin/env python3
"""Exercise the physical admission, 5 mm and censored-exposure report contracts."""

from pathlib import Path
from datetime import datetime, timezone
import sys
import unittest

import numpy as np

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / "experiments/online_handoff_612"))
from audit_round7_execution_floor import (
    classify_unsafe,
    master_enclosure,
    unified_receipt_matches,
)
from report_round7_online import (
    out_of_range,
    parse_tag,
    select_cohort,
    selection_info,
    starts_result,
    stop_result,
)
from score_start_motion import applied_samples, command_owners
from audit_round7_contacts import classify_boxes, vertical_extent, world_contact_scope
from verify_round7_delivery import select_windows
from audit_round7_state_event import curve_box, reconcile
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch


class ReportTests(unittest.TestCase):
    def test_state_replay_encloses_turning_curve_and_keeps_a_missing_native_pass(self):
        master = np.zeros((2, 22)); master[0, 7], master[1, 7] = 1., -1.
        master[1, -1] = 1e9
        lo, hi = curve_box(master, np.zeros((1, 7)))
        self.assertLessEqual(lo[0], 0.)
        self.assertGreaterEqual(hi[0], .25)
        native = dict(tag='test', unsafe_reports=[dict(unified_check='state_evidence', audit_stamp_ns=3, received_ros_ns=4)],
                      native_reports=2, unified_native_passes=1, floor_violation_upper=1, status='unresolved',
                      archive_sha256='raw', physical_sha256='poses', expected_g2_table_sha256='frozen')
        callback = dict(unified_check='state_evidence', received_ros_ns=4, success='1', unified_h_m=.005,
                        unified_envelope_sha256='frozen')
        event = dict(same_wire_callbacks=[callback], independently_excludes_h_penetration=True)
        with TemporaryDirectory() as temporary, patch('audit_round7_state_event.examine', return_value=event):
            root = Path(temporary)
            result = reconcile(root/'g2', native, root)
            self.assertEqual((result['floor_violation_upper'], result['unified_native_passes']), (0, 1))
            self.assertEqual(result['native_state_evidence_refusals'], 1)
            self.assertEqual(reconcile(root/'g2', dict(native, expected_g2_table_sha256='different'), root)['status'], 'unresolved')
            self.assertEqual(native['floor_violation_upper'], 1)

    def test_archival_replay_requires_all_independent_startup_receipts(self):
        rows = [dict(stage=stage, scene=scene, repeat=i, tag=stage + scene + str(i))
                for stage in ('baseline', 'g2') for scene in ('clutter', 'empty') for i in (1, 2, 3)]
        tags = [r['tag'] for r in rows]
        report = dict(complete=True, windows=rows)
        self.assertEqual(set(select_windows(report, tags)), set(tags))
        with self.assertRaises(ValueError):
            select_windows(report, tags[:-1] + ['unarmed_retry'])
        with self.assertRaises(ValueError):
            select_windows(dict(complete=True, windows=[dict(rows[0], tag=tags[1])] + rows[1:]), tags)

    def test_armed_empty_contact_monitor_cannot_certify_zero_for_all_bodies(self):
        latch = dict(nonempty_messages=0, contact_messages=0, armed=True, connected=True, tripped=False)
        scene = dict(contact_messages=0, nonempty_contact_messages=0)
        self.assertEqual(classify_boxes([], latch, scene, True), 'no_obstacle_objects')
        self.assertEqual(classify_boxes(['box'], latch, scene, True), 'missing_contact_stream')
        self.assertEqual(classify_boxes(['box'], dict(latch, contact_messages=40), dict(scene, contact_messages=20), True), 'instrumented_zero')
        axes = np.array([[0., 0., 1.], [1., 0., 0.]])
        np.testing.assert_allclose(vertical_extent(dict(type='cylinder',geometry=SimpleNamespace(radius=.1,length=.6)), axes), [.3,.1])

    def test_world_physics_pairs_keep_fixed_support_and_partial_exposure_separate(self):
        bounds = dict(start_ros_ns=0, end_ros_ns=2_000_000)
        raw = dict(window_start_ros_ns=0, window_end_ros_ns=2_000_000,
                   expected_ticks=3, observed_ticks=3, missing_ticks=0, whole_physics_window_observed=True,
                   whole_window_source_verified=True, cross_checks_pass=True,
                   observed_nonempty_frames=1, contacts_groups=[dict(collision1='care_arm::world::flange', collision2='ground_plane::link::floor')])
        def check(r):
            return world_contact_scope(r, bounds, {'world'}, {'link1'})
        self.assertEqual(check(raw)['all_contacts'], 'observed_contact')
        self.assertEqual(check(raw)['moving_contacts'], 'verified_zero')
        self.assertEqual((check(raw)['moving_arm_contact_frames_lower'], check(raw)['moving_arm_contact_frames_upper']), (0, 0))
        self.assertEqual(check(dict(raw, missing_ticks=1))['moving_contacts'], 'unresolved')
        self.assertEqual(check(dict(raw, missing_ticks=1))['moving_arm_contact_frames_upper'], 1)
        self.assertEqual(check(dict(raw, cross_checks_pass=False))['moving_contacts'], 'unresolved')
        raw['contacts_groups'][0]['collision1'] = 'care_arm::link1::body'
        self.assertEqual(check(dict(raw, missing_ticks=2))['moving_contacts'], 'observed_contact')
    def test_duplicate_or_development_collections_are_not_formal_tags(self):
        self.assertEqual(parse_tag("c617btclutter1"), ("baseline", "clutter", 1))
        self.assertEqual(parse_tag("c617bmclutter1"), ("baseline", "clutter", 1))
        self.assertEqual(parse_tag("c617g2empty3"), ("g2", "empty", 3))
        self.assertEqual(parse_tag("c617btcleanclutter1retry2"), ("baseline", "clutter", 1))
        self.assertIsNone(parse_tag("c617g5clutter1"))

    def test_clean_comparison_replaces_exactly_three_prescribed_trials(self):
        wall = datetime(2026, 11, 29, 9, 30, tzinfo=timezone.utc)
        before = '2026-11-29T09:00:00+00:00'
        after = '2026-11-29T10:00:00+00:00'
        historic = {'c617btclutter1', 'c617btempty1', 'c617g2clutter1'}
        slots, admission = {}, []
        for prefix in ('c617bt', 'c617g2'):
            for scene in ('clutter', 'empty'):
                for rep in (1, 2, 3):
                    tag = f'{prefix}{scene}{rep}'
                    tags = [tag] + ([f'{prefix}clean{scene}{rep}'] if tag in historic else [])
                    for t in tags:
                        row = dict(tag=t, started_utc=before if t in historic else after,
                                   state='eligible', note='ready')
                        admission.append(row)
                        slots.setdefault(parse_tag(t), []).append((row, None, None))
        first, a = select_cohort(slots, admission, False, wall)
        fresh, b = select_cohort(slots, admission, True, wall)
        old = {r['tag'] for r, _, _ in first}
        new = {r['tag'] for r, _, _ in fresh}
        self.assertEqual((len(old), len(new), len(old & new)), (12, 12, 9))
        self.assertEqual(old - new, historic)
        self.assertTrue(all(r['state'] == 'eligible' for r in admission))
        self.assertEqual(sum(r['state'] == 'other_cohort' for r in a), 3)
        self.assertEqual(sum(r['state'] == 'other_cohort' for r in b), 3)
        self.assertEqual(len(select_cohort(slots, admission, True, None)[0]), 0)

    def test_measured_transfer_without_ready_physical_controller_is_excluded(self):
        receipt = {
            "status": "COMPLETE",
            "result": {
                "valid_window": True,
                "benchmark_window": {
                    "valid": True,
                    "arm_token": "A",
                    "start_ros_ns": 100,
                    "end_ros_ns": 200,
                    "actuator_readiness": {
                        "ready": True,
                        "receiver_counts": [
                            {
                                "topic": "/care_arm/arm_group_velocity_controller/command_stamped",
                                "sender": "/joint_velocity_rate_limiter",
                                "receiver": "/gazebo",
                                "received_messages": 32,
                            }
                        ],
                    },
                },
            },
        }
        self.assertEqual(selection_info(receipt)[0], "excluded")
        receipt["result"]["benchmark_window"]["actuator_readiness"][
            "controller_application"
        ] = {"ready": False, "mode": 3, "clock_fault": True}
        self.assertEqual(selection_info(receipt)[0], "excluded")

    def test_zero_denominator_and_missing_command_evidence_do_not_pass(self):
        s = dict(
            owners=[],
            signed_in_window=0,
            tracker_accepted_in_window=0,
            signed_without_acceptance=[],
            explicit_start_refusals=[],
            refused_owners=0,
            signed_moving_zero_ros_s=0.0,
            time_without_actuator_coverage_ros_s=0.0,
            repeated_refusal_zero_ros_s=0.0,
            signed_including_stationary_zero_ros_s=0.0,
        )
        self.assertEqual(starts_result(s)["Z2"], "no_opportunity")
        self.assertEqual(starts_result(s)["Z1"], "no_opportunity")
        s.update(
            owners=[dict(motion_reference=True, all_commands_zero=None)],
            signed_in_window=1,
            tracker_accepted_in_window=1,
            time_without_actuator_coverage_ros_s=0.10,
        )
        self.assertEqual(starts_result(s)["Z2"], "unresolved")
        s["owners"][0]["all_commands_zero"] = True
        s["signed_moving_zero_ros_s"] = 0.1
        self.assertEqual(starts_result(s)["Z2"], "fail")
        q = dict(counts={}, events=[], operational_false_stops=0, unresolved=0)
        self.assertEqual(
            stop_result(q, {"physical_frames": 100})["status"], "no_opportunity"
        )
        q.update(
            counts={"unresolved": 2},
            events=[{"native": {"reason": "unknown"}}] * 2,
            unresolved=2,
        )
        self.assertEqual(
            stop_result(q, {"physical_frames": 100})["status"], "unresolved"
        )

    def test_native_geometry_shell_candidate_and_h_are_different_observables(self):
        r = {
            "has_violation": "1",
            "violation_count": "2",
            "vbc_evidence": '{"violations":[{"primitive_signed_distance_m":0.012},{"primitive_signed_distance_m":0.009}]}',
        }
        self.assertEqual(classify_unsafe(r), "all_reported_witnesses_above_h")
        r["violation_count"] = "3"
        self.assertEqual(classify_unsafe(r), "unresolved_native")
        r["vbc_evidence"] = '{"violations":[{"primitive_signed_distance_m":-0.2}]}'
        self.assertEqual(classify_unsafe(r), "unresolved_native")

    def test_full_master_includes_midsegment_bow_against_same_endpoint_positions(self):
        a = np.zeros((2, 22))
        a[0, 7] = 0.2
        a[1, 7] = -0.2
        a[1, -1] = 1_000_000_000
        lever = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        states, material_half_arc = master_enclosure(a, lever)
        self.assertGreaterEqual(states[:, 0].max(), 0.0499)
        self.assertLessEqual(material_half_arc.max(), 0.0005)

    def test_g2_execution_pass_requires_frozen_h_table_and_native_success(self):
        digest = "ab" * 32
        receipt = dict(
            success="1", unified_check="pass", unified_h_m="0.005",
            unified_envelope_sha256=digest,
        )
        self.assertTrue(unified_receipt_matches(receipt, digest))
        for changed in (
            dict(success="0"), dict(unified_envelope_sha256="cd" * 32),
            dict(unified_h_m="0.004"), dict(unified_h_m="nan"),
            dict(unified_check="unavailable"),
        ):
            self.assertFalse(unified_receipt_matches(dict(receipt, **changed), digest))

    def test_native_applied_command_time_resolves_recorder_gap(self):
        p = np.zeros((2, 22))
        p[-1, 0], p[-1, -1] = .04, 100_000_000
        rows = []
        for header, record in [(0, 0), (40_000_000, 60_000_000), (80_000_000, 80_000_000)]:
            row = {'field.header.stamp': header, '%time': record}
            row.update({'q' + str(j): '0' for j in range(7)})
            rows.append(row)
        def owners(clock):
            return command_owners({1: p}, {1: 0}, applied_samples(rows, clock, 'q'),
                                  0, 100_000_000)[0]
        self.assertIsNone(owners('%time')['all_commands_zero'])
        self.assertIs(owners('field.header.stamp')['all_commands_zero'], True)
        rows.append(dict(rows[-1], q0='0.02'))
        with self.assertRaises(ValueError):
            owners('field.header.stamp')

    def test_stage_outcome_requires_three_windows_and_exiting_prior_range(self):
        self.assertEqual(
            out_of_range([1, 1.1], [2, 3, 4], "smaller"), "incomplete_three_windows"
        )
        self.assertEqual(
            out_of_range([1, 2.5, 3], [2, 3, 4], "smaller"), "within_baseline_range"
        )
        self.assertEqual(
            out_of_range([1.8, 1.9, 2.1], [2, 3, 4], "smaller"),
            "improved_beyond_baseline_range",
        )


if __name__ == "__main__":
    unittest.main()
