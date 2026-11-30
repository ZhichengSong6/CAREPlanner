#!/usr/bin/env python3
"""Check closed-angle exclusions against physical native positive controls."""

from pathlib import Path
import itertools
import sys
import unittest
from types import SimpleNamespace
import numpy as np

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / "experiments/online_handoff_612"))
from h4_scene import Scene
from i4_replay_profile import writing_rows
from j4_aperture_cuts import section
from j4_aperture_frustum import frustum_planes, separation
from j4_aperture_inverse import nearest_pixel
from j4_aperture_reflector import solid_distance
from j4_start_aperture import closest, oracle


class InnerDomainTests(unittest.TestCase):
    def test_cube_plane_support_uses_the_entire_rotated_voxel(self):
        m = np.eye(4)
        a = 0.72
        m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        m[:3, 3] = [0.01, -0.04, 0.02]
        cell = np.array([0.2, 0.1, 0.33])
        planes = frustum_planes(np.array([[-0.4, -0.2], [0.4, 0.2]]), 0.15, 0.75)
        corners = cell + np.array(list(itertools.product([-0.025, 0.025], repeat=3)))
        camera = (corners - m[:3, 3]) @ m[:3, :3]
        by_corners = (camera @ planes[:, :3].T + planes[:, 3]).min(axis=0).max()
        self.assertAlmostEqual(by_corners, separation(m[None, :], cell, planes)[0])
        pixels = np.array([[-0.2, -0.1], [0.2, -0.1], [-0.2, 0.1], [0.2, 0.1]])
        np.testing.assert_array_equal(
            nearest_pixel(pixels, np.vstack([np.r_[p, 1] * 0.4 for p in pixels])),
            np.arange(4),
        )
        np.testing.assert_allclose(
            solid_distance(
                np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]]),
                2,
                np.array([1.0, 0.0, 0.5]),
            ),
            [-0.5, 4.0],
        )

    def test_separator_rejects_an_omitted_revolute_axis(self):
        fake = SimpleNamespace(
            scene=SimpleNamespace(links=["link"]),
            table=SimpleNamespace(
                rows={"link": (np.array([0.1, 0.1, 0.1, 0, 0, 0, 0]),)},
                at_speed=lambda name, speed: SimpleNamespace(r_m=0.02),
            ),
        )
        with self.assertRaisesRegex(ValueError, "unsearched"):
            section(fake, None, 1, [0], {0: [-0.1, 0.1]}, [0], 0.2)

    def test_binary_wire_recovers_external_and_clipped_self_control_pixels(self):
        root = W.parents[1] if W.parent.name == ".worktrees" else W
        op = Scene(root, "baseline")
        fun, _ = oracle()
        clipped = [
            -2.6679606483357325,
            0.4546457405311455,
            3.1374404517421217,
            1.4163519796360202,
            1.9077811189467344,
            -0.06938909305844315,
            -0.2318618024665694,
        ]
        ground = [
            -1.268958948396464,
            0.05649067547713458,
            -2.714490425121632,
            2.2617506918999837,
            2.9703919261422778,
            -0.11541412976168582,
            -0.24717566277883843,
        ]
        for q, h, cell, kind in [(clipped, 0, 20623, 2), (ground, 5, 17875, 1)]:
            qs = np.atleast_2d(q)
            b, head = op.optics.frames(qs)
            got, labels = closest(op.optics, fun, qs, targets=[cell])
            slot = (0, h, 0, kind - 1)
            self.assertGreater(got[slot][0], 0)
            actual = [
                r
                for r in writing_rows(op, b[0], head[0, h], cell)
                if r["free"] and r["physical_hit"] == kind
            ]
            self.assertIn(int(labels[slot][0]), [r["pixel_index"] for r in actual])
            self.assertEqual(
                op.optics.map_rays(head[0, h], op.optics.rays(b[0], head[0, h]))[0][
                    cell
                ],
                1,
            )


if __name__ == "__main__":
    unittest.main()
