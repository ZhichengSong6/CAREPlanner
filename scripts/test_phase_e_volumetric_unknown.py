#!/usr/bin/env python3
"""Synthetic temporal D0 tests use real box surfaces, complete cubes and raw ray traversal."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from audit_volumetric_unknown import (
    evaluate,
    first_rays,
    kernel,
    N_FINE,
    MAX,
    replay,
)


class BoxRobot:
    fixed_links = set()
    geometry_by_link = {"arm": 1}
    joints = ["x"]
    primitives = [
        dict(
            name="block",
            link="arm",
            type="box",
            geometry=SimpleNamespace(size=[0.012, 0.012, 0.012]),
            origin=np.eye(4),
        )
    ]

    def poses(self, unused, q):
        T = np.tile(np.eye(4), (len(q), 1, 1))
        T[:, 0, 3] = q[:, 0]
        T[:, 2, 3] = 0.1
        return {"arm": T}


class TemporalEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = kernel()
        cls.geometry = BoxRobot()

    def run_box(self, x, rays, packets):
        g = self.geometry
        t = np.arange(len(x), dtype=np.int64) * 10
        q = np.array(x, float)[:, None]
        first, center, full = [np.zeros(N_FINE, np.uint16) for _ in range(3)]
        _, stats = evaluate(
            self.native,
            g,
            t,
            q,
            np.full(replay.N, MAX, np.int64),
            rays,
            packets,
            len(t),
            np.arange(len(t), dtype=np.uint16),
            first,
            center,
            full,
        )
        return stats

    def test_stationary_on_entirely_unknown_grid_has_only_self_swept_overlap(self):
        results = self.run_box(
            [0, 0, 0], np.zeros(N_FINE, np.uint16), np.array([], dtype=np.int64)
        )
        self.assertTrue(np.all(results[1:, -1, 0, 0] > 0))
        self.assertTrue(np.all(results[1:, -1, 1:, 0:3] == 0))
        np.testing.assert_allclose(results[1:, -1, 0, 1], 0.019, atol=0.00025)
        np.testing.assert_allclose(results[1:, -1, 0, 2], 0.019, atol=0.00025)

    def test_new_space_requires_same_location_and_an_already_available_ray(self):
        pts = np.array([[0.049, -0.019, 0.101, 0.049, 0.019, 0.101]])
        idx = np.array([1], np.uint16)
        rays = first_rays(self.native, pts, idx)
        samples = self.run_box([0, 0.050, 0.100, 0.050], rays, np.array([9], np.int64))
        self.assertGreater(samples[1, -1, 2, 0], 0)
        self.assertGreater(samples[1, -1, 1, 0], 0)
        self.assertGreater(samples[1, -1, 2, 1], 0.005)
        self.assertEqual(samples[1, -1, 0, 0], 0)
        self.assertGreater(samples[2, -1, 2, 0], 0)
        self.assertEqual(samples[2, -1, 1, 0], 0)
        self.assertGreater(samples[3, -1, 0, 0], 0)
        self.assertEqual(samples[3, -1, 2, 0], 0)
        late = self.run_box([0, 0.050], rays, np.array([11], np.int64))
        self.assertEqual(late[1, -1, 1, 0], 0)


if __name__ == "__main__":
    unittest.main()
