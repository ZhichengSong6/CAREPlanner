"""A covered box proves a bound. An unsafe artificial box centre alone proves no event."""

import unittest
from unittest.mock import patch
import numpy as np
from j1_execution_floor_cover import cover


class CoverTest(unittest.TestCase):
    def evaluate(self, base):
        def distance(_geom, _links, centres, _grid, _index):
            return base + abs(centres[:, :1]), None

        with patch("j1_execution_floor_cover.nearest_unknown", side_effect=distance):
            return cover(
                None,
                "link",
                np.array([1.0]),
                np.array([-0.003]),
                np.array([0.003]),
                np.array([0]),
            )

    def test_subdivision_resolves_floor(self):
        result = self.evaluate(0.006)
        self.assertTrue(result["proved"])
        self.assertGreater(result["boxes"], 1)
        self.assertGreaterEqual(result["lower_bound_m"], 0.005)

    def test_interior_model_point_cannot_confirm_real_trajectory_violation(self):
        result = self.evaluate(0.004)
        self.assertFalse(result["proved"])
        self.assertLess(result["sampled_box_centre_min_m"], 0.005)


if __name__ == "__main__":
    unittest.main()
