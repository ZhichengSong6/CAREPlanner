#!/usr/bin/env python3
"""Minimum-length cell evidence, before and after native source guards."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from i5_ray_chords import intersect_segments, qualifies
from i5_free_grid import chord_map
from h4_rays import trace
from h4_scene import replay


class ChordsTest(unittest.TestCase):
    def test_scalar_reference_and_grid_kernel_agree_under_positive_lengths(self):
        c = replay.COORDS[16937]
        z = np.array([[0.0, 0.0, 0.0], [0.0, 0.0249, 0.024], [0.0, 0.0, 0.0]])
        a = c + [[-0.14, 0.01, 0.0], [-0.14, 0.04, 0.0], [0.0, -0.12, 0.04]] + z
        b = c + [[0.14, 0.01, 0.0], [0.14, -0.01, 0.0], [0.0, 0.055, -0.02]] + z
        for start, end in zip(a, b):
            length = np.linalg.norm(end - start)
            cp = intersect_segments([start], [end], c, valid_end=length - 0.025)[2][0]
            out, w, occupied = chord_map([start], [end], [1])
            np.testing.assert_allclose(cp, out[16937], atol=1e-13)
            actual, _, _ = trace([start], [end], [1], "native25")
            self.assertFalse(np.any((out >= 0.025) & (actual == 0)))
            self.assertTrue((w[16937] >= 0) == (cp > 0))

    def test_guard_clips_the_intersection_and_does_not_extend_a_short_ray(self):
        a = np.array([[-0.1, 0.0, 0.0], [-0.1, 0.04, 0.0]])
        b = np.array([[0.01, 0.0, 0.0], [0.1, 0.04, 0.0]])
        raw = intersect_segments(a, b, [0, 0, 0])[2]
        free = intersect_segments(
            a, b, [0, 0, 0], valid_end=np.linalg.norm(b - a, axis=1) - 0.025
        )[2]
        np.testing.assert_allclose(raw, [0.035, 0], atol=1e-15)
        np.testing.assert_allclose(free, [0.010, 0], atol=1e-15)
        self.assertFalse(qualifies(free[1], 0))
        self.assertTrue(qualifies(free[0], 5))
        self.assertFalse(qualifies(free[0], 25))

    def test_corner_tangency_does_not_provide_free_evidence(self):
        _, _, d = intersect_segments([[-0.05, 0, 0]], [[0, 0.05, 0]], [0, 0, 0])
        self.assertEqual(d[0], 0.0)
        self.assertFalse(qualifies(d[0], 0))


if __name__ == "__main__":
    unittest.main()
