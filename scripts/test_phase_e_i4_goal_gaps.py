#!/usr/bin/env python3
"""Verify sensitivity, lost-observation accounting and measured/reference speed distinctions."""

from pathlib import Path
from collections import OrderedDict
import sys
import unittest
from types import SimpleNamespace
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from i4_dynamic_gap import ProjectedMargin, ProfileAudit
from i4_goal_observations import compare
from i5_free_grid import RULES
from unified_margin import Margin, UnsupportedSpeed


class GapsTest(unittest.TestCase):
    def test_native_fk_is_split_without_changing_any_source_joint_or_order(self):
        checked = []

        def echo(q):
            checked.append(len(q))
            return q.copy()

        audit = ProfileAudit.__new__(ProfileAudit)
        audit.native = SimpleNamespace(distances=echo)
        audit.grid_digest = b"known"
        audit.clearance_cache = OrderedDict()
        q = np.arange(711 * 7, dtype=float).reshape(-1, 7)
        np.testing.assert_array_equal(audit.distances(q), q)
        self.assertEqual(checked, [192, 192, 192, 135])
        np.testing.assert_array_equal(audit.distances(q), q)
        self.assertEqual(len(checked), 4)
        with self.assertRaisesRegex(ValueError, "unexpanded_native"):
            audit.distances(np.zeros((8193, 7)))

    def test_strict_projection_refuses_unknown_future_measured_speed(self):
        # A useful diagonal condition does not authorize an unmeasured high/low pair.
        slow = Margin(0.001, 0.002, 0.008, 0.01)
        fast = Margin(0.003, 0.004, 0.012, 0.02)
        m = SimpleNamespace(
            sha256="test",
            edges=(1.0e-6, 0.01),
            rows={"arm": ([1.0] * 7, 0.01, {(0, 0): slow, (1, 1): fast})},
        )
        diag = ProjectedMargin(m)
        robust = ProjectedMargin(m, "all_supported_measured")
        self.assertEqual(diag.at_speed("arm", 0.0).r_m, 0.008)
        self.assertEqual(diag.at("arm", [0.001, 0, 0, 0, 0, 0, 0]), fast)
        with self.assertRaises(UnsupportedSpeed):
            robust.at_speed("arm", 0.0)
        with self.assertRaises(UnsupportedSpeed):
            diag.at_speed("arm", 0.1)

    def test_occupied_remains_a_physical_gap_and_unknowns_are_reported_separately(self):
        grids = np.array([[0, 1, 2]] * len(RULES))
        grids[1, 0] = 1
        result = compare(grids, np.array([0, 1, 2]))
        self.assertEqual(result["native25"]["missing_or_occupied"], 2)
        self.assertEqual(result["native25"]["unknown_ids"], [0])
        self.assertEqual(result["L0"]["missing_or_occupied"], 1)
        self.assertEqual(result["L0"]["occupied_ids"], [2])


if __name__ == "__main__":
    unittest.main()
