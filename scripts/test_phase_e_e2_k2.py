#!/usr/bin/env python3
"""Check K2 whole-robot membership, positive-depth tolerance, and nested policy support."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from report_e2_k2 import counts
from report_e2_d0_matched import join_stamps, events_mask, signs


class K2(unittest.TestCase):
    def test_d0_matches_only_identical_stamps_and_separates_missing_samples(self):
        ts, i, j, m = join_stamps(np.array([10, 20, 30, 40]), np.array([10, 30, 39]))
        self.assertEqual(ts.tolist(), [10, 30])
        self.assertEqual(
            (m["unmatched_old"], m["unmatched_new"], m["maximum_matched_error_ns"]),
            (2, 1, 0),
        )
        self.assertEqual(events_mask(np.ones(2, bool), i, j), 2)

    def test_original_positive_volume_can_differ_from_a_real_surface_witness(self):
        a = np.array([[0, 2.0e-17], [0, 0.001], [1, 0.0]])
        g = signs(a)
        self.assertEqual(g["volume_center_only"].tolist(), [False, False, True])
        self.assertEqual(
            g["archived_zero_center_or_surface"].tolist(), [True, True, True]
        )
        self.assertEqual(g["center_or_surface"].tolist(), [False, True, True])

    def test_supported_subset_sweep_admits_previous_body_but_preserves_new_witness(
        self,
    ):
        a = np.zeros((4, 3, 2, 7, 5))
        a[0, [0, 2], 1, 4, 1] = 1.0e-17
        a[1, [1, 2], 1, 2, 0] = 1
        a[2, [0, 2], 1, 4, 1] = 0.006
        a[3, [1, 2], 1, 1, 0] = 9
        never, without, with_sweep = counts(a, 1)
        np.testing.assert_array_equal(never, [False, False, True, False])
        np.testing.assert_array_equal(without, [False, True, True, False])
        np.testing.assert_array_equal(with_sweep, [False, False, True, False])

    def test_whole_robot_counts_two_links_in_same_frame_once(self):
        a = np.zeros((1, 3, 2, 7, 5))
        a[0, :, 0, 4, 0] = 1
        self.assertEqual(int(counts(a, 0)[0].sum()), 1)
        a[0, 2, 0, 4, 0] = 0
        with self.assertRaises(ValueError):
            counts(a, 0)


if __name__ == "__main__":
    unittest.main()
