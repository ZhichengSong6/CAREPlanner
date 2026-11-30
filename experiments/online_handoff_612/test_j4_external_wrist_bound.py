"""Numerical controls for the necessary conditions and robust material certificate."""

from unittest import TestCase
import numpy as np
from j4_external_wrist_bound import (
    native_samples,
    support,
    intersection_depth,
    common_material_point,
)


class WristBoundTests(TestCase):
    def test_only_native_free_samples_can_reach_high_voxel_and_ground(self):
        pix = np.array([[0.0, 0.0], [0.5, 0.72]])
        axes, rows = native_samples(pix, 0.725, 0.15, 0.75)
        self.assertEqual(set(rows[:, 0]), {1})
        for i, k, d, m in rows:
            L = np.linalg.norm(np.r_[pix[int(i)], 1.0])
            self.assertAlmostEqual(d, 0.15 * L + 0.025 * k)
            self.assertLessEqual(m, 1.0)
        self.assertEqual(axes.shape, (2, 3))

    def test_physical_so3_realization_is_not_excluded(self):
        rays = np.array([[0.0, 0.0, -1.0]])
        # Rotate the optical frame by identity: the elbow is at (0,0,.45);
        # its camera is .215m above it, so the native sample is at z=.515.
        samples = np.array([[0, 0, 0.15, 0.515 / 0.6]])
        p = support(
            rays,
            samples,
            np.array([[0.0, 0.0, 0.215]]),
            np.array([0.0, 0.0, 0.515]),
            0.0,
            0.45,
            0.0,
        )
        self.assertGreaterEqual(p[0, 0], 0.0)

    def test_touching_cannot_certify_a_persistent_intersection(self):
        body = np.array([np.eye(4), np.eye(4)])
        owners = np.array([5, 7])
        kinds = np.array([1, 1])
        half = np.full((2, 3), 0.05)
        body[1, 0, 3] = 0.1
        pair = intersection_depth(
            body, body[None], owners, kinds, half, np.zeros(3), 0.0
        )
        self.assertTrue(np.all(pair < 0))
        body[1, 0, 3] = 0.08
        pair = intersection_depth(
            body, body[None], owners, kinds, half, np.zeros(3), 0.01
        )
        self.assertEqual(pair[0].tolist(), [0, 1])
        w = common_material_point(body, np.zeros(3), half, 0, 1, 0.01)
        self.assertGreater(w["guaranteed_inside_both_m"], 0.0)
        self.assertIsNone(common_material_point(body, np.zeros(3), half, 0, 1, 1.4))
