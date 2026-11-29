import unittest

import numpy as np

from i4_ground_view_search import ground_writers, radial_angle


class GroundViewTests(unittest.TestCase):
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
