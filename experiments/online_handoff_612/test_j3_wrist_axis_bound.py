"""Validate the goal tolerance enclosure against independent rotation samples."""

import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from j3_wrist_axis_bound import terminal_upper


class GoalBoundTest(unittest.TestCase):
    def test_orientation_and_position_balls_cover_sampled_material_points(self):
        rng = np.random.default_rng(620103)
        cell, material = np.array([0.06, 0.03, 0.08]), np.array([0.03, 0.06, 0.09])
        axes = rng.normal(size=(2000, 3))
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        rotated = Rotation.from_rotvec(
            axes * rng.uniform(0, 0.2, (len(axes), 1))
        ).apply(material)
        actual = np.linalg.norm(cell - rotated, axis=1) + 0.02
        bound = terminal_upper(cell, material, 0.02, 0.2)
        self.assertLessEqual(float(actual.max()), float(bound) + 1e-12)
        self.assertAlmostEqual(
            float(terminal_upper(cell, material, 0.0, 0.0)),
            float(np.linalg.norm(cell - material)),
        )


if __name__ == "__main__":
    unittest.main()
