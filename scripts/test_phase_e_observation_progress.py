#!/usr/bin/env python3
"""Source-to-motion joins, causal voxel timing and partition invariants for the round-four offline audit."""

from pathlib import Path
from itertools import combinations
import json
import os
import subprocess
import sys
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from diagnose_handoff_causes import c2_c3_evidence, overlay_seconds, split_gap
from diagnose_r1_actions import action_sequence, compare, strict_result
from observation_gain import INF, STUDY, bound_bin_clock_gains, capsule, gain_bins
from observation_map_counts import completed_map_bounds


class RegionAudit(unittest.TestCase):
    def test_real_first_frees_hits_and_previous_observations(self):
        ft = np.array([4, 10, 12, INF, 18, 20, 22, INF, INF, 17])
        hit = np.array([INF, INF, 17, 15, 18, INF, INF, INF, 26, INF])
        initial = np.array(
            [False, False, False, False, False, False, False, False, True, False]
        )
        roi = np.ones(10, bool)
        roi[-1] = False
        bins = gain_bins(ft, hit, initial, roi, [10, 20, 30])
        self.assertEqual(
            [(b["known_new"], b["first_free"], b["first_occupied"]) for b in bins],
            [(4, 2, 2), (1, 1, 0)],
        )

    def test_bin_boundary_brackets_are_honest(self):
        ft = np.array([18, 19, 20, 21, 22])
        hi = np.full(5, INF, np.int64)
        start = np.zeros(5, bool)
        roi = ~start
        bounds = bound_bin_clock_gains(
            ft,
            hi,
            start,
            roi,
            np.array([10, 20, 30]),
            dict(edge_ros_before_ns=[19], edge_ros_after_ns=[21]),
        )
        self.assertEqual(bounds, [(2, 4), (1, 3)])

    def test_fixed_corridor_uses_caps_at_both_ends(self):
        p = np.array([[-0.05, 0, 0], [0.5, 0.1, 0], [1.05, 0, 0], [1.2, 0, 0]])
        self.assertEqual(
            capsule(p, np.zeros(3), np.array([1.0, 0.0, 0.0]), 0.1).tolist(),
            [True, True, True, False],
        )


class NativeMapCounts(unittest.TestCase):
    def test_live_total_bounds_every_possible_subset(self):
        possible = {0, 1, 2, 3, 4, 5}
        roi = {0, 1, 2}
        for n in range(len(possible) + 1):
            lo, hi = completed_map_bounds(len(possible), n, len(roi), len(roi))
            actual = [len(set(t) & roi) for t in combinations(possible, n)]
            self.assertLessEqual(lo, min(actual))
            self.assertGreaterEqual(hi, max(actual))
            if n == len(possible):
                self.assertEqual((lo, hi), (3, 3))
        self.assertIsNone(completed_map_bounds(3, 4, 1, 1))

    def test_all_offline_entrypoints_default_to_disabled(self):
        scripts = Path(__file__).resolve().parents[1] / "experiments/online_handoff_612"
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "CARE_TASK_REGION_OBSERVATION_AUDIT",
                "CARE_R1_ACTION_ATTRIBUTION",
                "CARE_HANDOFF_CAUSE_AUDIT",
            )
        }
        for name in (
            "observation_gain",
            "observation_receipts",
            "observation_map_counts",
            "diagnose_handoff_causes",
            "diagnose_r1_actions",
            "report_observation_progress",
        ):
            args = [
                sys.executable,
                "-B",
                str(scripts / (name + ".py")),
                "--workspace",
                "/unused",
                "--output",
                "/unused",
            ]
            if name == "observation_map_counts":
                args.append("fake_tag")
            p = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn("Enable CARE_", p.stderr)

    @unittest.skipUnless(
        os.environ.get("CARE_D1_TEST_DATA"), "optional actual retained evidence"
    )
    def test_armed_run_denominators_and_cross_receipts(self):
        root = Path(os.environ["CARE_D1_TEST_DATA"])
        out = root / STUDY / "612_round4/d1"
        doc = json.loads((out / "d1_decision.json").read_bytes())
        self.assertEqual(doc["native_map_evidence"]["all_bins"], 52 * 6)
        self.assertEqual(doc["native_map_evidence"]["final_exact_bins"], 36)
        self.assertEqual(
            doc["S2_actual_final"],
            dict(old=1, with_O4_and_R1=1, hypothetical_only_replace_R1=2),
        )
        for path in (out / "m1_windows").glob("*.json"):
            x = json.loads(path.read_bytes())
            self.assertEqual(x["eligible"], x["on_time"] + len(x["segments"]))
            self.assertAlmostEqual(
                x["late_wall_s"], sum(x["cause_s"].values()), places=8
            )
        spec = json.loads((out / "o4_guardrails.json").read_bytes())
        self.assertEqual(len(spec["comparison"]), 52)
        for row in spec["comparison"]:
            self.assertEqual(len(row["O4_native_window_bounds"]), 6)
            for estimated, actual in zip(
                row["O4_actual"], row["O4_native_window_bounds"]
            ):
                self.assertLessEqual(actual["lower"], actual["upper"])
                if row["tag"].startswith("c613s"):
                    self.assertEqual(
                        (actual["lower"], actual["upper"]), (estimated, estimated)
                    )


class MissedHandoff(unittest.TestCase):
    def test_direct_successor_outranks_nonspecific_ongoing_and_ends_at_receipt(self):
        intervals = [
            (1.0, 3.0, 35, "other_plan", "old"),
            (2.0, 4.0, 3, "successor_local_plan", "actual"),
            (3.5, 8.0, 4, "successor_audit", "same_actual"),
            (4.0, 5.0, 39, "running", "snapshot"),
        ]
        rows = split_gap(1.5, 6.0, intervals)
        spent = {}
        for r in rows:
            spent[r["cause"]] = spent.get(r["cause"], 0) + r["duration_wall_s"]
        self.assertEqual(
            spent, dict(other_plan=0.5, successor_local_plan=2.0, successor_audit=2.0)
        )
        self.assertTrue(any(r["simultaneous"] for r in rows))
        self.assertAlmostEqual(overlay_seconds([(0, 3), (2, 5), (6, 10)], 1, 8), 6)

    def test_unsupported_time_remains_visible_and_denial_has_no_duration(self):
        rows = split_gap(10, 12, [])
        self.assertEqual(
            [(r["cause"], r["duration_wall_s"]) for r in rows],
            [("unresolved_between_recorded_stages", 2)],
        )
        model, phase, denial = c2_c3_evidence(
            {
                "replacement_events": [
                    dict(
                        event="reservation_denied",
                        request_id="2",
                        wall_s=15,
                        evidence='{"denial_reason":"invalid_generation_cooldown"}',
                    )
                ]
            }
        )
        self.assertEqual((model, phase, denial), ([], [], [(15, "2")]))


class R1Evidence(unittest.TestCase):
    @staticmethod
    def trace(stage, wall, **fields):
        return dict(stage=stage, ros_s=wall, monotonic_s=wall, fields=fields)

    @staticmethod
    def specification(token):
        return dict(
            observation_token=token,
            sensor=1,
            local_direction=0,
            obligation_id=1,
            points=[[0, 0, 0.55]],
            region_token="region",
            q_vis=[0.1] * 7,
            q_vis_joint_mask=[1] * 7,
        )

    def test_tenure_excludes_old_delayed_feedback_and_signed_motion_is_a_product(self):
        rows = [
            self.trace("scheduled", 1, **self.specification("a")),
            self.trace(
                "local_r1_received",
                1.1,
                observation_token="a",
                sensor=1,
                direction=0,
                region="region",
                mode_epoch="1",
            ),
            self.trace(
                "local_r1_reached_unseen",
                1.3,
                observation_token="a",
                masked_error_rad=0.001,
            ),
            self.trace("scheduled", 2, **self.specification("b")),
            self.trace(
                "seen_query",
                2.4,
                observation_token="a",
                region_token="region",
                obligation_id=1,
                actual_seen=True,
            ),
            self.trace(
                "seen_query",
                2.5,
                observation_token="b",
                region_token="region",
                obligation_id=1,
                actual_seen=False,
            ),
        ]
        a, b = action_sequence(
            rows,
            dict(
                start_monotonic_s=0,
                end_monotonic_s=4,
                start_ros_s=0,
                end_ros_s=4,
                end_ros_ns=4_000_000_000,
            ),
        )
        self.assertEqual(a["actual_seen"], 0)
        self.assertEqual(b["seen_query_count"], 1)
        self.assertEqual(len(a["native_received"]), 1)
        self.assertEqual(
            strict_result(a), "measured_reached_commanded_pose_still_unseen"
        )
        b["first_measured_motion_ns"] = 3
        self.assertEqual(strict_result(b), "signed_trajectory_with_measured_motion")

    def test_repeated_objectives_and_distinct_joint_targets_are_not_one_to_one(self):
        old = dict(
            request_id=1,
            token="t",
            grid_cells=[[1, 2, 3]],
            sensor=0,
            direction=1,
            mask=[1] * 7,
            q_vis=[0.0] * 7,
            product="signed_candidate",
        )
        new = [
            dict(old, request_id=2, q_vis=[0.1] * 7),
            dict(old, request_id=3, q_vis=[0.2] * 7),
        ]
        pair = compare([old], new)[0]
        self.assertEqual(pair["pairing"], "ambiguous_objective_head_direction_mask")
        self.assertEqual(pair["same_full_command"], [])
        pair = compare([old, dict(old, request_id=4)], [old])[0]
        self.assertEqual(pair["pairing"], "ambiguous_identical_commands")
        self.assertEqual(
            compare([old], [dict(old, grid_cells=[[0, 0, 0]])])[0]["pairing"],
            "objective_unmatched_in_other_run",
        )


if __name__ == "__main__":
    unittest.main()
