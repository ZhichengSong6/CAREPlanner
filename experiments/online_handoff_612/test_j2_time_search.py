"""Regression cases for clearance attribution, roadmap timing and a shared blocked start."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from certified_speed_profile import speed_limits
from j2_time_diagnosis import distribution
from j2_time_search import TimeSearch, cheapest_route, lower_time
from j2_wrist_preview import WristPreview
from unified_margin import LINKS, Margin, UnifiedMargin


def fixture():
    caps = (Margin(0.001, 0.0, 0.006, 0.0), Margin(0.002, 0.009, 0.016, 0.0))
    table = UnifiedMargin(
        (0.005, 0.5),
        {k: ((1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.5, caps) for k in LINKS},
        "a" * 64,
    )

    def limits(q):
        narrow = (abs(q[:, 0] - 0.5) < 0.12) & (abs(q[:, 1]) < 0.05)
        return np.broadcast_to(np.where(narrow, 0.012, 0.2)[:, None], (len(q), 7))

    geom = SimpleNamespace(
        dims=(1, 1, 2),
        lower=np.full(7, -4.0),
        upper=np.full(7, 4.0),
        body_pose=lambda q: q,
        check=lambda *args: None,
    )
    return SimpleNamespace(
        scene=SimpleNamespace(cert=geom),
        grid=lambda state: None,
        table=table,
        hold=None,
        distances=limits,
    )


class TimeSearchTest(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_default_off(self):
        with self.assertRaisesRegex(ValueError, "CARE_TIME_OPTIMAL_CERT"):
            TimeSearch(fixture(), [1, 2])

    @patch.dict(os.environ, {"CARE_TIME_OPTIMAL_CERT": "true"})
    def test_longer_road_wins_on_actual_i2_time(self):
        a = np.zeros(7)
        b = np.eye(7)[0]
        mid = np.array([0.5, 0.22, 0, 0, 0, 0, 0])
        s = TimeSearch(fixture(), [1, 2])
        direct = s.time_path([a, b])
        r = s.solve(
            a, [b], seeds=[[a, mid, b]], samples=0, neighbors=2, smooth_rounds=0
        )
        self.assertGreater(
            sum(np.linalg.norm(y - x) for x, y in zip([a, mid], [mid, b])), 1.0
        )
        self.assertLess(r["duration_s"], direct * 0.75)
        np.testing.assert_allclose(r["vertices"], [a, mid, b])

    @patch.dict(os.environ, {"CARE_TIME_OPTIMAL_CERT": "true"})
    def test_all_paths_need_the_real_start(self):
        learned = SimpleNamespace(
            minimum=lambda q: dict(learned_score=0.003698, pose=0, occupied_index=0)
        )
        s = TimeSearch(fixture(), [1, 2], gcdf_gradient=learned)
        r = s.solve(np.zeros(7), [np.ones(7)], samples=30)
        self.assertIsNone(r["vertices"])
        self.assertEqual(r["limiting"]["scope"], "all_paths_share_start")
        self.assertEqual(r["limiting"]["cell"], 1)
        self.assertEqual(r["stats"].get("edges_evaluated", 0), 0)

    def test_witness_and_speed_are_the_same_inverse(self):
        audit = fixture()
        gap = audit.distances(
            np.array([[0.5, 0, 0, 0, 0, 0, 0], [0.1, 0, 0, 0, 0, 0, 0]])
        )
        parts = {}
        args = (audit.table, gap, np.eye(7)[0], 0.46, 0.002, 0.02)
        with_detail = speed_limits(*args, per_link=parts)
        np.testing.assert_array_equal(with_detail, speed_limits(*args))
        np.testing.assert_array_equal(
            with_detail,
            np.minimum(0.46 * (1.0 - 1.0e-5), np.min(list(parts.values()), axis=0)),
        )

    def test_blocked_graph_and_zero_duration_lower_bound(self):
        self.assertEqual(lower_time(np.zeros(7), np.zeros(7), 0.46), 0.0)
        self.assertEqual(cheapest_route([{1: np.inf}, {0: np.inf}], {1}), (np.inf, []))

    def test_weighted_time_attribution(self):
        rows = [
            dict(
                duration_s=99.0,
                v_lim_rad_s=0.001,
                source="wrist_link2",
                cell=21472,
                cell_type="OCCUPIED",
                width_rad=0.01,
                static_spare_m=0.002,
            ),
            dict(duration_s=1.0, v_lim_rad_s=0.2, source="joint_limit", width_rad=0.2),
        ]
        result = distribution(rows)
        self.assertAlmostEqual(result["below_0_01_fraction"], 0.99)
        self.assertEqual(result["v_lim_rad_s_by_time_min_p10_p50_p90_max"][2], 0.001)

    def test_all_signed_knots_count_for_occupied_volume_even_with_permitted_wrist(self):
        preview = WristPreview.__new__(WristPreview)
        preview.resolution, preview.occupied_margin, preview.inflation = 0.05, 0.0, 0.0
        preview.ids = np.array([20621])
        preview.points = np.array([[0.05, 0.0, 0.0]])
        preview.tree = cKDTree(preview.points)
        preview.volume_body = SimpleNamespace(
            task_model=SimpleNamespace(kinematics=SimpleNamespace()),
            primitives=[
                dict(
                    link="base_link",
                    origin=np.eye(4),
                    type="sphere",
                    geometry=SimpleNamespace(radius=0.007),
                )
            ],
        )
        preview.hits = lambda part: []
        q = np.zeros(7)
        part = dict(index=4, points=[(t, q, q, q) for t in (0.0, 0.4, 0.6)])
        result = preview.screen(part)
        self.assertFalse(result["passed"])
        self.assertEqual(result["occupied_volume"]["cell"], 20621)
        self.assertAlmostEqual(
            result["occupied_volume"]["clearance_m"], 0.043 - np.sqrt(3) * 0.025
        )
        preview.points[0, 0] = 0.051
        preview.tree = cKDTree(preview.points)
        self.assertTrue(preview.screen(part)["passed"])
        preview.hits = lambda part: [20621]
        self.assertFalse(preview.screen(part)["passed"])


if __name__ == "__main__":
    unittest.main()
