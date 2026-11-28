#!/usr/bin/env python3
"""Check native tracker interpolation and temporally correct reduction of raw-ray cells."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from e2_window_inputs import interpolate, to_10mm


class Measurements(unittest.TestCase):
    def test_reduction_retains_the_earliest_actual_ray_in_the_same_10mm_cell(self):
        a = np.zeros((2, 10, 10, 10), np.uint16)
        a[0, 6, 4, 7] = 8
        a[0, 7, 5, 6] = 3
        a[1, 6, 4, 7] = 5
        result = to_10mm(a.reshape(-1)).reshape(2, 5, 5, 5)
        self.assertEqual(result[0, 3, 2, 3], 3)
        self.assertEqual(result[1, 3, 2, 3], 5)
        self.assertEqual(np.count_nonzero(result), 2)

    def test_tracker_interpolates_curved_and_linear_segments_and_preserves_knots(self):
        t = np.array([0, 0.02])
        q = np.zeros((2, 7))
        q[1, 0] = 0.01
        v = q.copy()
        v[0, 0] = 1.0
        v[1, 0] = 0.0
        phase, x = interpolate(t, q, v)
        self.assertAlmostEqual(x[1, 0], 0.0075)
        self.assertAlmostEqual(phase[1], 0.01)
        np.testing.assert_allclose(x[[0, -1]], q)
        self.assertAlmostEqual(interpolate(t, q, None)[1][1, 0], 0.005)
        v[0, 1] = 0.1
        self.assertAlmostEqual(interpolate(t, q, v)[1][1, 0], 0.005)


if __name__ == "__main__":
    unittest.main()
