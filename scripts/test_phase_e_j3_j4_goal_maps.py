#!/usr/bin/env python3
"""Regression for route-time attribution, causal native25 prediction and physical clipped-wrist evidence."""

from pathlib import Path
import json
import tempfile
import hashlib
import sys
import unittest
import numpy as np

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / "experiments/online_handoff_612"))
from h4_route_replay import initial_last_seen
from h4_scene import Scene
from i4_goal_observations import advance
from i4_replay_profile import Curve, writing_rows
from i5_free_grid import RULES
from j3_map_comparison import low_speed_witness, production_result
from j3_rigid_goal_cover import box_bounds, outside_ball
from scipy.spatial.transform import Rotation
from j4_causal_exploration import advance_native, rank_state
from j4_empty_views import cell_yaws
from j4_support_closure import fixed_point
from j4_prerequisite_evidence import shared_receipts
from j4_pixel_search import local_lattice_sample
from oracle_exploration import STUDY


class ObjectiveTests(unittest.TestCase):
    def test_speed_bound_and_longest_motion_interval_can_be_different(self):
        a = dict(v_lim_rad_s=0.1, duration_s=0.01, link="arm")
        b = dict(v_lim_rad_s=0.2, duration_s=0.40, link="wrist")
        self.assertIs(low_speed_witness([b, a]), a)
        self.assertIsNone(low_speed_witness([]))

    def test_full_occupied_precheck_and_selected_final_cannot_substitute_for_each_other(
        self,
    ):
        row = dict(
            all_goal_rigid_wrist_bounds={"UNKNOWN": {"all_ik_blockers": []}},
            best_certified_i2_s=4.0,
            native_grid_state_sha256="unit_map",
            best_certified_i2_total_from_q0_s=4.0,
        )
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            preview = dict(
                start={"learned_score": 0.003, "cell": 17043, "passes": False},
                learned_threshold=0.01,
                evaluated_every_edge=True,
                edge_results=[],
                all_paths_excluded_at_shared_start=True,
            )
            (p / "production_gcdf_preview.json").write_text(json.dumps(preview))
            (p / "best_trajectory.json.gz").write_bytes(b"frozen unit trajectory")
            trajectory_sha = hashlib.sha256(
                (p / "best_trajectory.json.gz").read_bytes()
            ).hexdigest()
            (p / "native_signing").mkdir()
            (p / "native_signing/result.json").write_text(
                json.dumps(
                    dict(
                        start_hold={"pass_final": True},
                        input_map="unit_map",
                        path_pass=1,
                        path_segments=1,
                        first_failed=None,
                        trajectory_file_sha256=trajectory_sha,
                    )
                )
            )
            (p / "native_signing/segments.jsonl").write_text(
                '{"role":"start_hold","index":0,"pass_final":true}\n{"role":"moving_path","index":0,"pass_final":true}\n'
            )
            production_result(p, row)
            self.assertEqual(row["selected_final_status"], "all_selected_prefixes_pass")
            self.assertIsNone(row["fully_certified_s"])
            self.assertFalse(row["within_60s_from_original"])
            self.assertEqual(row["independent_native_signing"]["pass_final"], 1)
            row["all_goal_rigid_wrist_bounds"]["UNKNOWN"]["all_ik_blockers"] = [20623]
            with self.assertRaisesRegex(ValueError, "proven original-goal"):
                production_result(p, row)

    def test_rigid_tolerance_box_bounds_relative_motion(self):
        rng = np.random.default_rng(62014)
        centre = np.array([0.003, -0.008, 0.011, 0.05, -0.11, 0.08])
        width = np.array([0.006, 0.008, 0.014, 0.08, 0.12, 0.1])
        xyz = np.array([0.2, 0.15, 0.7])
        cell = np.array([[0.3, 0.1, 0.63], [-0.04, 0.5, 0.62]])
        mid = (cell - xyz - centre[:3]) @ Rotation.from_rotvec(centre[3:]).as_matrix()
        upper = box_bounds(centre, width, xyz, cell)
        for u in rng.uniform(-0.5, 0.5, (32, 6)):
            x = centre + width * u
            moved = (cell - xyz - x[:3]) @ Rotation.from_rotvec(x[3:]).as_matrix()
            self.assertTrue(np.all(np.linalg.norm(moved - mid, axis=1) <= upper))
        self.assertFalse(
            outside_ball(np.array([0.025, 0, 0]), np.array([0.005, 0.001, 0.001]), 0.02)
        )
        self.assertTrue(
            outside_ball(np.array([0.026, 0, 0]), np.array([0.005, 0.001, 0.001]), 0.02)
        )

    def test_radial_cell_in_all_quadrants(self):
        for xy in (
            (-0.1, -0.05),
            (0.1, -0.05),
            (-0.1, 0.05),
            (0.1, 0.05),
            (0.0, -0.15),
        ):
            lo = np.r_[np.array(xy) - 0.025, 0.6]
            hi = np.r_[np.array(xy) + 0.025, 0.65]
            rho = np.linalg.norm(xy)
            a = cell_yaws(lo, hi, rho)
            end = rho * np.array([np.cos(a), np.sin(a)])
            self.assertTrue(np.all((end >= lo[:2]) & (end <= hi[:2])))

    def test_favouring_start_yaw_preserves_native_sample_inside_closed_cell(self):
        r = 0.16
        lb = np.array([-0.175, -0.075, 0.5])
        ub = np.array([-0.125, -0.025, 0.55])
        inside = -2.84
        answer = cell_yaws(lb, ub, r, inside)
        self.assertAlmostEqual(answer, inside)
        nearest = cell_yaws(lb, ub, r, 0.7)
        actual = r * np.array([np.cos(nearest), np.sin(nearest)])
        self.assertTrue(np.all(actual > lb[:2]))
        self.assertTrue(np.all(actual < ub[:2]))

    def test_optimistic_free_closure_keeps_unsupported_cycle_separate(self):
        free = np.array([True, False, False, False, False])
        dep = [np.array([0]), np.array([1]), np.array([3]), np.array([4])]
        writes = [np.array([1]), np.array([2]), np.array([4]), np.array([3])]
        result, level, first, used, _ = fixed_point(free, dep, writes, [1.0] * 4)
        np.testing.assert_array_equal(result, [True, True, True, False, False])
        np.testing.assert_array_equal(level, [0, 1, 2, -1, -1])
        np.testing.assert_array_equal(first, [-1, 0, 1, -1, -1])
        np.testing.assert_array_equal(used, [True, True, False, False])

    def test_occupied_or_unknown_goal_cell_prevents_completion(self):
        grid = np.ones(20624, np.uint8)
        grid[20623] = 0
        grid[2] = 2
        grid[6] = 0
        kw = (grid, [np.array([2, 7])], [np.array([6, 20623])], np.array([2, 6, 20623]))
        self.assertEqual(rank_state(*kw), (1, 1, 2, 3))
        self.assertEqual(rank_state(*kw, priority="goals"), (1, 2, 1, 3))
        grid[20623] = 2
        self.assertEqual(rank_state(*kw)[0], 1)


class ArchivedOpticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = W.parent.parent if W.parent.name == ".worktrees" else W
        p = root / STUDY / "612_round10/j3/baseline/B3/map.npz"
        if not p.exists():
            raise unittest.SkipTest("The archived round10 physical map is unavailable")
        cls.output = root / STUDY / "612_round10/j4/baseline"
        cls.s = Scene(root, "baseline")
        cls.s.load_source_clock("c617g2empty1retry1")
        with np.load(p) as z:
            cls.state = z["state"]
            cls.q = z["q_start"]

    def test_native_clock_and_head_raster_match_five_model_reference(self):
        q = self.q
        zero = np.zeros_like(q)
        parts = [
            dict(
                index=0,
                prefix_s=0.14,
                points=[
                    [0.0, q.tolist(), zero.tolist(), zero.tolist()],
                    [0.14, q.tolist(), zero.tolist(), zero.tolist()],
                ],
            )
        ]
        age = initial_last_seen(self.s)
        used = np.zeros(len(age), bool)
        used[20623] = True
        ours = advance_native(self.s, parts, 0.0, self.state, age, used)
        old = advance(
            self.s,
            Curve(dict(segments=parts)),
            0.0,
            np.tile(self.state, (len(RULES), 1)),
            np.tile(age, (len(RULES), 1)),
            np.array([20623]),
        )
        np.testing.assert_array_equal(ours[0], old[0][0])
        np.testing.assert_array_equal(ours[1], old[1][0])
        self.assertAlmostEqual(ours[2], old[2], places=10)
        self.assertEqual(
            ours[4]["original_head_frames"], old[3]["source_frames_per_head"]
        )
        self.assertTrue(all(ours[4]["original_head_frames"]))

    def test_independent_shared_cell_witness_is_backed_by_its_own_head_and_curve(self):
        if not (self.output / "shared_6202551/result.json").exists():
            self.skipTest("Optional retained approach curves unavailable")
        matched = shared_receipts(self.s, self.output)
        for cell in (14408, 14409):
            receipt = matched["best_separate_schedules_by_cell"][cell]
            self.assertTrue(receipt["native_writing_rows"])
            self.assertTrue(all(row["free"] for row in receipt["native_writing_rows"]))
            t = (
                receipt["source"]["fused_stamp_ns"] - self.s.tick["map_origin_ros_ns"]
            ) * 1e-9 + receipt["source_clock_cycle"] * self.s.clock.duration
            self.assertAlmostEqual(t, receipt["first_fused_s"], 8)
        self.assertEqual(
            set(matched["earliest_both_on_one_schedule"]["first_fused_by_cell"]),
            {14408, 14409},
        )

    def test_known_physical_pixel_matches_free_sample_in_its_camera_frame(self):
        q = np.array([0.012, 0.041, 2.555, 0.262, 0.092, -0.635, -0.389])
        bodies, heads = self.s.optics.frames(q[None])
        observed = writing_rows(self.s, bodies[0], heads[0, 5], 14408)
        self.assertTrue(observed)
        for e in observed:
            if not e["free"]:
                continue
            h = heads[0, 5]
            x = local_lattice_sample(
                self.s.optics.pixels[e["pixel_index"]],
                self.s.optics.near,
                e["adapted_start_m"],
                e["first_target_sample_m"],
            )
            np.testing.assert_allclose(
                h[:3, :3] @ x + h[:3, 3], e["first_target_sample_m"], atol=2.0e-7
            )
        with self.assertRaises(ValueError):
            local_lattice_sample([0, 0], 0.15, [0.0, 0.0, 0.0], [0.0, 0.0, 0.017])

    def test_continuous_yaw_restriction_cannot_add_any_producer(self):
        proof = self.output / "closure/yaw_reachable.json"
        if not proof.is_file():
            self.skipTest("Optional 46k-pose closure not present")
        docs = json.loads(proof.read_text())
        for row in docs["variants"].values():
            low, high = row["bounding_yaw_interval_rad"]
            self.assertLess(low, 0)
            self.assertGreater(high, 0)
            for cell, original in row["unrestricted_eligible_provider_counts"].items():
                restricted = row["counts"][cell]
                self.assertLessEqual(
                    restricted["pose_count_with_satisfied_prerequisites"], original
                )
                self.assertTrue(
                    all(low < r["q"][0] < high for r in restricted["examples"])
                )

    def test_free_cell_before_actual_self_return(self):
        q = np.array(
            [
                -2.6679606483357325,
                0.4546457405311455,
                3.1374404517421217,
                1.4163519796360202,
                1.9077811189467344,
                -0.06938909305844315,
                -0.2318618024665694,
            ]
        )
        b, h = self.s.optics.frames(q[None])
        rays = self.s.optics.rays(b[0], h[0, 0])
        native = self.s.optics.map_rays(h[0, 0], rays)[0]
        rows = writing_rows(self.s, b[0], h[0, 0], 20623)
        self.assertEqual(native[20623], 1)
        self.assertTrue(any(r["free"] and r["physical_hit"] == 2 for r in rows))
        self.assertFalse(any(r["free"] and r["physical_hit"] == 1 for r in rows))


if __name__ == "__main__":
    unittest.main()
