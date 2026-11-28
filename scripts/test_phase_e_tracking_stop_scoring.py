#!/usr/bin/env python3
"""Offline E1 event counting, native knowledge and conservative stop geometry."""

import importlib
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/online_handoff_612"))
audit = importlib.import_module("score_tracking_stops")
INF = audit.INF
point = importlib.import_module("explain_execution_violations").classify_point


class StopTests(unittest.TestCase):
    def test_recovery_after_expired_candidate_remains_tied_to_original_stop(self):
        explain = importlib.import_module("explain_tracking_recovery").recovery_records
        score = dict(
            summary=dict(window=dict(end_ros_s=5, wall_s=6)),
            timeline=dict(
                trajectories=[
                    dict(
                        exec_ns=7,
                        next_tracker_accept_ros_s=4.0,
                        next_tracker_accept_wall_s=4.5,
                        next_exec_ns=9,
                    ),
                    dict(exec_ns=9, next_tracker_accept_ros_s=None),
                ],
                plans=[
                    dict(
                        plan=1,
                        trigger="tracking_stop_replan_measured",
                        start_ros_s=1.1,
                        finish_ros_s=1.2,
                        verdict_ros_s=1.3,
                        outcome="timeout",
                        gate="start_continuity",
                    ),
                    dict(
                        plan=2,
                        trigger="new_reference",
                        start_ros_s=4.5,
                        verdict_ros_s=4.6,
                        outcome="safe",
                    ),
                ],
            ),
        )
        evidence = dict(
            all_hold_slices=[
                dict(
                    execution_stamp_ns=7,
                    measured_near_static=True,
                    from_ros_ns=1e9,
                    to_ros_ns=4.5e9,
                    from_wall_s=1.5,
                    to_wall_s=5,
                    category="state_evidence",
                    reason="tracker/map_stale",
                    simultaneous=["other/after_terminal_until_next_attempt/none"],
                )
            ]
        )
        a, b = explain(
            score,
            evidence,
            [
                dict(stamp_ns=10**9, execution_stamp_ns=7, reason="map_stale"),
                dict(stamp_ns=4_100_000_000, execution_stamp_ns=9, reason="unknown"),
            ],
        )
        self.assertEqual(a["next_execution_stamp_ns"], 9)
        self.assertEqual(
            a["near_static_hold_after_terminal_until_next_attempt_wall_s"], 3
        )
        self.assertEqual(
            (
                a["plan_starts"],
                a["last_terminal"]["gate"],
                a["plan_starts_after_last_terminal"],
            ),
            (1, "start_continuity", 0),
        )
        self.assertEqual([v["plan"] for v in b["attempts"]], [2])
        self.assertEqual(b["near_static_hold_wall_s"], 0)
        self.assertEqual(b["status"], "window_ended_with_owner")

    def test_handoff_fraction_without_an_eligible_successor_is_unmeasured(self):
        summary = importlib.import_module("round5_online_results").quartiles
        self.assertIsNone(summary([None, ""]))
        self.assertEqual(
            summary([0, None, "", "0.5"]),
            dict(n=2, minimum=0.0, median=0.25, maximum=0.5),
        )
        with self.assertRaises(ValueError):
            summary(["nan"])

    def test_execution_unknown_requires_the_matching_bundle_or_complete_absence(self):
        self.assertEqual(point(None, False), "unresolved")
        self.assertEqual(point(None, True), "unknown_whole_window_from_complete_source")
        self.assertEqual(
            point([1, 0, 0, 0, 0, 1, 0, -1, 0, 0], False), "native_unknown"
        )
        self.assertEqual(
            point([1, 0, 0, 1, 1, 1, 1, 3, 0, 0], False), "native_occupied"
        )

    def test_map_header_is_not_a_first_known_receipt(self):
        # Original observation source clock can precede ingestion. A reported
        # FREE only bounds first acquisition by the query snapshot.
        known = np.array([100, INF, INF])
        prior = np.zeros(3, bool)
        through = np.array([-1, 105, -1])
        occ = np.full(3, INF)
        possible = np.array([5, 105, 5])
        hit = np.full(3, INF)
        unknown, known_now, guaranteed, possible_blocked = audit.known_bounds(
            95, prior, known, through, occ, possible, hit, 190
        )
        self.assertEqual(known_now.tolist(), [False, False, False])
        self.assertEqual(unknown.tolist(), [False, True, False])
        self.assertEqual(possible_blocked.tolist(), [True, True, True])
        self.assertFalse(guaranteed[0])

    def test_missing_raw_packet_removes_the_geometric_clearance_certificate(self):
        n = np.array([10, INF])
        prior = np.array([True, False])
        seen = np.array([-1, -1])
        o = np.full(2, INF)
        u, k, guaranteed, possible = audit.known_bounds(20, prior, n, seen, o, o, o, 15)
        self.assertEqual(u.tolist(), [False, False])
        self.assertEqual(k.tolist(), [True, False])
        self.assertTrue(possible.all())
        self.assertFalse(guaranteed.any())

    def test_unidentified_stop_does_not_become_zero(self):
        self.assertEqual(audit.s4_decision([], False)["status"], "unresolved")
        case = dict(trigger="evidence_unavailable", spatial_status="unresolved")
        within = dict(
            trigger="geometry",
            spatial_status="within",
            lower_extra_m=-0.001,
            upper_extra_m=-0.0001,
        )
        outside = dict(
            trigger="evidence_unavailable",
            spatial_status="far",
            lower_extra_m=0.011,
            upper_extra_m=0.012,
        )
        self.assertEqual(audit.s4_decision([case, within])["status"], "pass")
        r = audit.s4_decision([case, outside])
        self.assertEqual(
            (r["confirmed_far"], r["possibly_far"], r["status"]), (1, 2, "unresolved")
        )
        self.assertEqual(audit.s4_decision([outside, outside])["status"], "fail")
        self.assertEqual(
            r["sensitivity_extra_clearance_mm"]["10"], dict(confirmed=1, possible=2)
        )

    def test_native_owner_and_geometry_survive_mixed_log_lines(self):
        log = "[INFO] [TRACKING_STOP_SWEEP] stamp_ns=270 execution_stamp_ns=255 reason=unknown link=link4 center=  0.1 1e-16   0.7 distance_lower_m=0.0051 tracking_margin_m=0.0052 stop_t_s=.04 reaction_s=.02 measured_stamp_ns=260 map_stamp_ns=264\n[INFO][ERROR] [TRACKING_STOP_SWEEP] stamp_ns=400 execution_stamp_ns=390 reason=map_stale"
        rows = audit.tracker_events(log)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["center_m"], [0.1, 1e-16, 0.7])
        self.assertEqual(
            (rows[0]["measured_stamp_ns"], rows[0]["map_stamp_ns"]), (260, 264)
        )
        self.assertNotIn("measured_stamp_ns", rows[1])

    def test_missing_joint_state_never_asserts_a_geometric_stop(self):
        r = audit.stop_result(
            dict(
                stamp_ns=60, execution_stamp_ns=41, reason="measured_state_unavailable"
            ),
            {},
            None,
            None,
            None,
            None,
            None,
            None,
        )
        self.assertEqual(r["spatial_status"], "unresolved")
        self.assertEqual(r["trigger"], "evidence_unavailable")

    def test_retrospective_state_loss_requires_an_exact_independent_physics_header(
        self,
    ):
        e = dict(
            stamp_ns=50_000_000,
            ros_log_emit_ns=50_000_000,
            execution_stamp_ns=8,
            reason="measured_state_unavailable",
        )
        samples = {
            t: (i, np.zeros(7), np.zeros(7))
            for i, t in enumerate([40_000_000, 60_000_000])
        }
        bounds = dict(status="far", lower_extra_m=0.015, upper_extra_m=0.016)
        map_fixture = patch.object(audit, "known_bounds", return_value=(None,) * 4)
        sweep_fixture = patch.object(audit, "stop_bounds", return_value=bounds)
        with map_fixture, sweep_fixture:
            r = audit.stop_result(e, samples, None, None, np.ones(7), 100, {}, ())
            self.assertEqual(
                (r["spatial_status"], len(r["independent_physics_samples"])),
                ("unresolved", 2),
            )
            samples[50_000_000] = (1, np.zeros(7), np.zeros(7))
            r = audit.stop_result(e, samples, None, None, np.ones(7), 100, {}, ())
            self.assertEqual(
                (r["spatial_status"], r["trigger"]), ("far", "evidence_unavailable")
            )
            self.assertFalse(r["physical_header_coverage"])
            e["ros_log_emit_ns"] += 1_000_000
            r = audit.stop_result(e, samples, None, None, np.ones(7), 100, {}, ())
            self.assertEqual(r["spatial_status"], "unresolved")

    def test_continuous_stationary_sphere_searches_free_and_uncertain_centers_separately(
        self,
    ):
        geom = SimpleNamespace(
            primitives=[
                dict(
                    type="sphere",
                    geometry=SimpleNamespace(radius=0.004),
                    link="link1",
                    name="test",
                    origin=np.eye(4),
                )
            ],
            lever=np.zeros((1, 7)),
        )
        xyz = np.array([0, 0, 0.50])
        pose = np.eye(4)
        pose[:3, 3] = xyz
        geometry = SimpleNamespace(
            geometry_by_link=["link1"], poses=lambda *a: {"link1": pose[None, :, :]}
        )
        geom.solid_distances = lambda q, coords: np.broadcast_to(
            (np.linalg.norm(coords - xyz, axis=1) - 0.004)[None, :, None],
            (len(q), len(coords), 1),
        )
        curve = audit.stop_path(np.zeros(7), np.zeros(7), np.ones(7), 0, 0.01)
        cid = audit.replay.indices(xyz[None, :])[0]
        sure = np.zeros(audit.replay.N, bool)
        possible = sure.copy()
        possible[cid] = True
        uncertain = audit.stop_bounds(
            geometry, geom, curve, sure, possible, {"link1": 0.002}
        )
        self.assertEqual(uncertain["status"], "unresolved")
        sure[cid] = True
        hit = audit.stop_bounds(geometry, geom, curve, sure, possible, {"link1": 0.002})
        self.assertEqual(hit["status"], "within")
        self.assertLess(hit["witness"]["signed_distance_m"], 0)
        clear = audit.stop_bounds(
            geometry, geom, curve, ~possible, ~possible, {"link1": 0.002}
        )
        self.assertEqual(clear["status"], "far")
        self.assertGreater(clear["lower_extra_m"], 0.03)


if __name__ == "__main__":
    unittest.main()
