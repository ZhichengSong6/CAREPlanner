#!/usr/bin/env python3
"""Source, map precedence and finite action timing in the offline H4 search."""

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / "experiments/online_handoff_612"))
from h4_route_replay import measure
from h4_scene import TARGET, replay
from h4_certification import Contract, motion_knots
from h4_residual_views import representatives
from h4_start_phase import covering_samples
from oracle_path import LINKS
from report_h4 import common_pose_domain
from unified_margin import UnsupportedSpeed


class SourceClockTest(unittest.TestCase):
    def test_contracts_require_identical_view_membership_and_sensors(self):
        row = ("20623", "surveys.npz", 17, {"native25": [7]})
        other = (*row[:3], {"native25": [2]})
        self.assertEqual(
            common_pose_domain([{0: row}, {0: row}])["distinct_poses_per_contract"], 1
        )
        for a, b in [
            ({0: row}, {0: other}),
            ({2: row}, {2: row}),
            ({0: row, 1: other}, {0: row}),
        ]:
            with self.assertRaises(ValueError):
                common_pose_domain([a, b])

    def test_residual_sampling_retains_distinct_spatial_extremes_and_preceding_clock(
        self,
    ):
        self.assertEqual(representatives([10, 9, 11, 9, 10], 3), [9, 11, 10])
        self.assertEqual(representatives([], 4), [])
        times = np.array([10, 22, 35, 49, 55])
        sl = covering_samples(times, 24, 50)
        self.assertEqual(times[sl].tolist(), [22, 35, 49])
        with self.assertRaises(ValueError):
            covering_samples([10, 22, 20], 15, 30)

    def test_triangular_motion_has_one_apex_and_unsupported_crossed_bins_reject(self):
        self.assertEqual(
            motion_knots([0.0, 0.5, 0.5 + 2e-16, 1.0]).tolist(), [0.0, 0.5, 1.0]
        )
        c = object.__new__(Contract)
        c.lever = np.vstack([np.zeros(7), np.eye(7)])
        c.old = np.zeros(8)
        c.table = SimpleNamespace(
            edges=(1e-6, 0.01, 0.03),
            rows={
                link: dict(
                    max_calibrated_speed_mps=0.03,
                    phases={"decel": [{"r_m": 0.005}, None, {"r_m": 0.02}]},
                )
                for link in LINKS[1:]
            },
        )
        with self.assertRaises(UnsupportedSpeed):
            c.phased_interval(np.zeros(7), np.full(7, 0.025), ("decel",))
        r = c.phased_interval(np.full(7, 0.02), np.full(7, 0.025), ("decel",))
        np.testing.assert_allclose(r[1:, 0], 0.02)
        with self.assertRaises(UnsupportedSpeed):
            c.phased_interval(np.full(7, 0.02), np.full(7, 0.035), ("decel",))

    def test_wait_for_authenticated_fusion_and_keep_later_start_independent(self):
        p = replay.COORDS[TARGET]
        grid = np.zeros(replay.N, np.uint8)

        def render(q, mode, heads):
            image = np.zeros_like(grid)
            image[TARGET] = 1
            return image, [
                dict(
                    mapped=1,
                    physical_hit=1,
                    origin_m=(p - [0.1, 0.0, 0.0]).tolist(),
                    endpoint_m=(p + [0.12, 0.0, 0.0]).tolist(),
                    free_sample_m=0.1,
                    head=heads[0],
                )
            ]

        scene = SimpleNamespace(
            clock=SimpleNamespace(
                duration=1.0,
                settle_until=lambda x, y: 0.8,
                events=lambda x, y: {0.7: [1], 0.2: [0]},
            ),
            full_image=render,
            clock_identity={
                (0, 200000000): dict(
                    physical_stamp_ns=200000000, fused_stamp_ns=250000000
                ),
                (1, 700000000): dict(
                    physical_stamp_ns=700000000, fused_stamp_ns=850000000
                ),
            },
        )
        c = SimpleNamespace(settle=0.0, table=SimpleNamespace(sha256="0" * 64))
        state, receipt = measure(
            scene, c, "native25", grid, np.zeros(7), np.zeros(7), 0.1, 0.0
        )
        self.assertEqual(state[TARGET], 1)
        self.assertEqual(grid[TARGET], 0)
        self.assertAlmostEqual(receipt["first_target_external_free_write"]["t_s"], 0.2)
        self.assertAlmostEqual(
            receipt["first_target_external_free_write"]["earliest_fused_s"], 0.25
        )
        self.assertAlmostEqual(receipt["all_heads_observed_at_end_s"], 0.8)
        self.assertAlmostEqual(receipt["all_exposures_fused_s"], 0.85)
        grid[TARGET] = 2
        state, receipt = measure(
            scene, c, "native25", grid, np.zeros(7), np.zeros(7), 0.1, 0.0
        )
        self.assertIsNone(receipt["first_target_external_free_write"])
        self.assertEqual(state[TARGET], 2)

    def test_a_nonprior_free_cell_can_expire_while_the_original_prior_stays_known(self):
        grid = np.zeros(replay.N, np.uint8)
        grid[[TARGET, TARGET + 1]] = 1
        prior = np.zeros_like(grid)
        prior[TARGET + 1] = 1
        scene = SimpleNamespace(
            clock=SimpleNamespace(
                duration=100.0,
                settle_until=lambda x, y: 1.0,
                events=lambda x, y: {0.9: [0]},
            ),
            full_image=lambda *args: (np.zeros_like(grid), []),
            clock_identity={},
            tick=dict(map_origin_ros_ns=10**9),
            prior=prior,
            max_free_age=1.0,
        )
        seen = np.zeros(replay.N)
        seen[TARGET] = -0.5
        seen[TARGET + 1] = np.inf
        c = SimpleNamespace(settle=0.0, table=SimpleNamespace(sha256="0" * 64))
        out, r = measure(
            scene,
            c,
            "native25",
            grid,
            np.zeros(7),
            np.zeros(7),
            0.1,
            0.0,
            last_seen=seen,
            needed=np.array([TARGET, TARGET + 1]),
        )
        self.assertEqual(out[TARGET], 0)
        self.assertEqual(out[TARGET + 1], 1)
        self.assertEqual(r["source_expiry_unconfirmed_required_centres"], [TARGET])


if __name__ == "__main__":
    unittest.main()
