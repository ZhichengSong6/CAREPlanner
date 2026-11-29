import unittest
from types import SimpleNamespace

import numpy as np

from i4_ground_view_search import ground_writers, radial_angle
from i4_goal_obstacle_returns import centre_to_surface


class GroundViewTests(unittest.TestCase):
    def test_voxel_with_a_surface_return_can_have_its_centre_outside_the_solid(self):
        pose = np.eye(4)
        pose[:3, 3] = (0.1, 0.2, 0.3)
        optics = SimpleNamespace(
            names=["box"], nbody=0, env=[pose], sizes=[[0.05, 0.04, 0.01]], kinds=[1]
        )
        np.testing.assert_allclose(
            centre_to_surface(optics, "box", np.array([0.1, 0.2, 0.33])),
            0.02,
            atol=1e-12,
        )
        self.assertAlmostEqual(centre_to_surface(optics, "box", pose[:3, 3]), -0.01)

    def test_yaw_places_attainable_radii_inside_real_cube(self):
        lo, hi = np.array([0.175, 0.125, 0.725]), np.array([0.225, 0.175, 0.775])
        for radius in np.linspace(np.linalg.norm(lo[:2]), np.linalg.norm(hi[:2]), 101):
            phi = radial_angle(radius, lo, hi)
            xy = radius * np.array([np.cos(phi), np.sin(phi)])
            self.assertTrue(
                np.all(xy >= lo[:2] - 1e-12) and np.all(xy <= hi[:2] + 1e-12)
            )

    def test_only_native_free_writes_with_external_ground_return_count(self):
        rows = [
            dict(free=True, physical_hit=1, surface="ground_plane"),
            dict(free=False, physical_hit=1, surface="ground_plane"),
            dict(free=True, physical_hit=2, surface="arm"),
            dict(free=True, physical_hit=1, surface="clutter"),
        ]
        self.assertEqual(ground_writers(rows), rows[:1])


if __name__ == "__main__":
    unittest.main()
