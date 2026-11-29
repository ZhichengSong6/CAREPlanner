#!/usr/bin/env python3
"""Native-map and geometric oracle checks for the prospective F2 evaluator."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from audit_mount_envelope import replay
from compute_fixed_mount_mask import RobotGeometry, distance
from f2_speed_margins import SCHEMA
from observation_gain import INF
from score_f2_window import causal_states, score_clearance


class Window(unittest.TestCase):
    def test_external_windows_recorded_before_during_and_after_freeze_are_distinct(
        self,
    ):
        from report_f2_prospective import recording_chronology

        f = 5_000_000_000
        self.assertEqual(recording_chronology(1.0, 3.0, f), "recorded_before_freeze")
        self.assertEqual(
            recording_chronology(4.0, 6.0, f), "recording_straddled_freeze"
        )
        self.assertEqual(
            recording_chronology(6.0, 7.0, f), "entire_recording_after_freeze"
        )

    def test_contiguous_bad_frames_preserve_disjoint_episodes(self):
        from report_f2_prospective import episodes

        first, last = episodes([-0.01, -0.001, 0.1, -0.02, 0.03, -0.03, -0.02])
        np.testing.assert_array_equal(first, [0, 3, 5])
        np.testing.assert_array_equal(last, [1, 3, 6])
        self.assertEqual(sum(last - first + 1), 5)

    def test_early_ray_is_only_a_lower_bound_on_the_native_insert_clock(self):
        times = np.array([4, 7, 9, 11])
        cid = np.array([0, 0])
        inside = np.array([True, False])
        active, maybe = causal_states(
            times,
            cid,
            inside,
            np.array([False]),
            np.array([10]),
            np.array([5]),
            np.array([3]),
            100,
        )
        self.assertEqual(active[:, 0].tolist(), [True, False, False, False])
        self.assertEqual(maybe[:, 0].tolist(), [True, True, True, False])
        self.assertTrue(active[:, 1].all())
        self.assertTrue(maybe[:, 1].all())

    def test_only_speed_selected_motion_solid_is_inflated_and_nearest_center_agrees_with_direct_geometry(
        self,
    ):
        w = Path(__file__).resolve().parents[1]
        g = RobotGeometry(
            w / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        )
        ids = np.arange(replay.N)
        all_known = np.zeros(len(ids), np.int64)
        never = np.array([INF] * len(ids), np.int64)
        cell = np.array([0.10, 0.00, 0.70])
        flat = replay.indices(cell[None])[0]
        all_known[flat] = INF
        # To keep the nearest comparison well inside the lattice, place a single
        # genuine UNKNOWN center directly inside a real moving link.
        pp = (
            g.poses(["link3"], np.zeros((1, 7)))["link3"][0]
            @ g.geometry_by_link["link3"][0]["origin"]
        )
        cell = replay.COORDS[replay.indices(pp[None, :3, 3])[0]]
        flat = replay.indices(cell[None])[0]
        all_known[:] = 0
        all_known[flat] = INF
        prior = all_known == 0
        last = np.full(len(ids), -1)
        art = dict(
            schema=SCHEMA,
            links={
                link: dict(margin_m=[0.001, 0.002, 0.003, 0.004, 0.005, 0.006])
                for link in sorted(set(g.geometry_by_link) - set(g.fixed_links))
            },
        )
        t = np.array([7, 8])
        q = np.zeros((2, 7))
        mps = np.array([0.0, 0.035])
        raw, tube, deployed, gaps = score_clearance(
            g, t, q, mps, art, (prior, all_known, last, never, INF)
        )
        poses = g.poses(art["links"], q[:1])
        direct = np.inf
        for p in g.primitives:
            if p["link"] not in poses:
                continue
            mat = poses[p["link"]][0] @ p["origin"]
            direct = min(direct, distance(p, (cell - mat[:3, 3]) @ mat[:3, :3]))
        np.testing.assert_allclose(gaps[0], np.full((2, 2), direct))
        np.testing.assert_allclose(
            gaps[1], np.tile([direct - 0.001, direct - 0.003], (2, 1))
        )
        self.assertEqual(
            raw["possible_violating_frames"], raw["confirmed_violating_frames"]
        )
        self.assertEqual(tube["identical_clearance_bounds_frames"], 2)
        self.assertEqual(tube, deployed)
        fixed = {link: 0.009 for link in art["links"]}
        _, _, other, sg = score_clearance(
            g, t, q, mps, art, (prior, all_known, last, never, INF), fixed
        )
        np.testing.assert_allclose(sg[2], np.full((2, 2), direct - 0.009))
        self.assertAlmostEqual(other["worst_definite_unknown"]["margin_m"], 0.009)


if __name__ == "__main__":
    unittest.main()
