#!/usr/bin/env python3
"""The ideal map tests closed full cubes, including ground and boundary intersections."""

import sys, unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from j3_world_maps import box_overlap, cylinder_overlap


class WorldMapTest(unittest.TestCase):
    def test_tangent_and_separated_cylinder(self):
        pts = np.array(
            [[0.065, 0, 0], [0.065001, 0, 0], [0.0, 0, 0.125], [0.06, 0.06, 0.0]]
        )
        np.testing.assert_array_equal(
            cylinder_overlap(pts, 0.025, np.eye(4), 0.04, 0.20),
            [True, False, True, False],
        )

    def test_separating_oblique_axis_for_rotated_box(self):
        tf = np.eye(4)
        tf[:3, :3] = Rotation.from_euler("z", 45, degrees=True).as_matrix()
        pts = np.array(
            [[0.08, 0.08, 0], [0.08, -0.08, 0], [0, 0, 0.075], [0, 0, 0.075001]]
        )
        np.testing.assert_array_equal(
            box_overlap(pts, 0.025, tf, [0.2, 0.04, 0.1]), [True, False, True, False]
        )


if __name__ == "__main__":
    unittest.main()
