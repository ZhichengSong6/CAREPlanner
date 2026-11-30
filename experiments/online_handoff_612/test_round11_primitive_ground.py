import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ground_support_policy import load_ground_policy
from round11_primitive_ground import FACETS, URDF, build, outer_vertices


class PrimitiveGround(unittest.TestCase):
    def test_circumscribed_planes_and_rotated_cylinder_support(self):
        cylinder = SimpleNamespace(radius=0.095, length=0.08)
        vertices, excess = outer_vertices(dict(type="cylinder", geometry=cylinder))
        angles = np.arange(FACETS * 4) * 2 * np.pi / (FACETS * 4)
        for elevation in (-np.pi / 2, -0.7, 0, 0.47, np.pi / 2):
            normals = np.stack(
                (
                    np.cos(angles) * np.cos(elevation),
                    np.sin(angles) * np.cos(elevation),
                    np.full_like(angles, np.sin(elevation)),
                )
            )
            support = (vertices @ normals).max(axis=0)
            exact = cylinder.radius * np.linalg.norm(
                normals[:2], axis=0
            ) + cylinder.length / 2 * abs(normals[2])
            self.assertTrue(np.all(support >= exact - 2e-15))
            self.assertTrue(np.all(support <= exact + excess + 2e-15))
        self.assertLess(excess, 0.000008)

    def test_box_vertices_match_all_corners(self):
        vertices, excess = outer_vertices(
            dict(type="box", geometry=SimpleNamespace(size=[2, 4, 6]))
        )
        self.assertEqual(
            set(map(tuple, vertices)), set(itertools.product((-1, 1), (-2, 2), (-3, 3)))
        )
        self.assertEqual(excess, 0)

    def test_actual_urdf_plane_source_and_both_native_policy_checks(self):
        root = Path(__file__).resolve().parents[2]
        urdf = root / URDF
        historical = (
            root / "src/egocentric_arm_planner/config/known_ground_geometry.json"
        )
        with self.assertRaisesRegex(ValueError, "incomplete_ground_collision_geometry"):
            load_ground_policy(urdf, historical)
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "known_ground_geometry.json"
            receipt = build(urdf, historical, destination)
            contract, floors = load_ground_policy(urdf, destination)
            old = json.loads(historical.read_bytes())
            self.assertEqual(
                {
                    k: v
                    for k, v in old.items()
                    if k not in ("bodies", "sources", "geometry")
                },
                {
                    k: v
                    for k, v in contract.items()
                    if k not in ("bodies", "sources", "geometry")
                },
            )
            self.assertEqual(len(contract["bodies"]), 26)
            self.assertEqual(len(old["bodies"]), 33)
            self.assertEqual(contract["sources"], {str(URDF): receipt["urdf_sha256"]})
            self.assertEqual(sum(f == 0.02 for f in floors), 24)
            self.assertEqual(sum(f == -1e-8 for f in floors), 2)
            contract["bodies"].pop()
            destination.write_text(json.dumps(contract))
            with self.assertRaisesRegex(
                ValueError, "incomplete_ground_collision_geometry"
            ):
                load_ground_policy(urdf, destination)


if __name__ == "__main__":
    unittest.main()
