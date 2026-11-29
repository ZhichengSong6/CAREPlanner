#!/usr/bin/env python3
"""Check finite-depth occlusion, clipping, grid updates and G4 comparison denominators."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/online_handoff_612"))
from audit_mount_envelope import replay
from oracle_exploration import metrics, receipt_bounds, INF
from oracle_ray_model import load_native, raw_world_endpoint
from oracle_native_sync import aggregate_by_revision
from oracle_first_step import ray_record


class OracleRasterTests(unittest.TestCase):
    def setUp(self):
        self.lib = load_native()
        self.ray = np.zeros((1, 2))
        self.camera = np.eye(4)[:3].copy()

    def depths(self, objects, body=0):
        parts, kinds, sizes = [], [], []
        for kind, center, dimensions in objects:
            transform = np.eye(4)[:3].copy()
            transform[:, 3] = -np.asarray(center)
            parts.append(transform)
            kinds.append(kind)
            sizes.append(dimensions)
        depth = np.empty(1)
        obj = np.empty(1, np.int32)
        hit = np.empty(1, np.uint8)
        self.lib.oracle_rays(
            np.ascontiguousarray(parts, dtype=float),
            np.asarray(kinds, np.int32),
            np.asarray(sizes, float),
            body,
            len(parts),
            self.ray,
            1,
            0.15,
            0.75,
            depth,
            obj,
            hit,
        )
        return depth, obj, hit

    def map(self, depth, hit):
        values = np.zeros(replay.N, np.uint8)
        pixel = np.full(replay.N, -1, np.int32)
        body = pixel.copy()
        self.lib.oracle_map(
            self.camera,
            self.ray,
            1,
            np.array([depth]),
            np.array([0], np.int32),
            np.array([hit], np.uint8),
            0.15,
            0.75,
            0.025,
            0.025,
            0.05,
            1.5,
            replay.LO,
            np.array(replay.SHAPE, np.int32),
            0.05,
            values,
            pixel,
            body,
        )
        return values

    def test_true_foreground_excludes_far_obstacle_and_self_prefix_stays_free(self):
        near = (1, (0, 0, 0.36), (0.04, 0.04, 0.06))
        far = (2, (0, 0, 0.55), (0.07, 0, 0.05))
        depth, obj, hit = self.depths([near, far], body=1)
        self.assertAlmostEqual(depth[0], 0.30)
        self.assertEqual((obj[0], hit[0]), (0, 2))
        self.assertFalse(np.any(self.map(depth[0], 2) == 2))

    def test_optical_clip_near_and_no_return_are_not_empty_ray_evidence(self):
        invalid = (1, (0, 0, 0.08), (0.03, 0.03, 0.015))
        remote = (2, (0, 0, 0.45), (0.04, 0, 0.05))
        depth, obj, hit = self.depths([invalid, remote])
        self.assertAlmostEqual(depth[0], 0.40)
        self.assertEqual((obj[0], hit[0]), (1, 1))
        self.assertFalse(np.any(self.map(np.inf, 0)))
        self.assertFalse(
            np.any(self.map(0.18, 1))
        )  # physical segment too short for mapper

    def test_environment_endpoint_wins_and_no_free_before_near_plane(self):
        values = self.map(0.45, 1)
        ids = replay.indices(
            np.array([[0, 0, x] for x in (0.05, 0.15, 0.30, 0.45, 0.50)])
        )
        self.assertEqual(values[ids].tolist(), [0, 1, 1, 2, 0])
        xyz, flat = raw_world_endpoint(self.camera, (0.0, 0.0), 0.45)
        self.assertEqual(values[flat], 2)
        self.assertEqual(xyz[2], float(np.float32(0.45)))

    def test_first_known_free_traverse_keeps_the_distinct_finite_endpoint(self):
        mapped = self.map(0.45, 1)
        free = int(replay.indices(np.array([[0.0, 0.0, 0.30]]))[0])
        pixel = np.zeros(replay.N, np.int32)
        surface = np.zeros(replay.N, np.int32)
        rays = (np.array([0.45]), np.array([0]), np.array([1]))
        optics = SimpleNamespace(
            pixels=self.ray, uv=np.array([[0, 0]]), names=["test_wall"]
        )
        src = ray_record(optics, self.camera, 6, mapped, pixel, surface, rays, free)
        self.assertEqual(src["mapped_evidence"], "free_segment")
        self.assertFalse(src["endpoint_in_cell"])
        self.assertEqual(mapped[src["raw_endpoint_flat"]], 2)

    def test_duplicate_support_and_independent_native_receipts(self):
        prior = np.array([True, False, False, False])
        arrivals = [(10, np.array([1, 2])), (11, np.array([1, 3]))]
        earliest, guaranteed = receipt_bounds(arrivals, [(12, 1), (15, 2)], prior, 20)
        np.testing.assert_array_equal(earliest, [0, 10, 10, 11])
        np.testing.assert_array_equal(guaranteed, [0, 12, 15, 15])
        _, incomplete = receipt_bounds(arrivals, [(12, 1)], prior, 20)
        self.assertEqual(incomplete[2], INF)

    def test_same_revision_has_one_count_and_can_add_at_most_one_per_write(self):
        counts = aggregate_by_revision([7, 7, 8, 9], [1, 2, 2, 4], [6, 5, 5, 5])
        self.assertEqual(counts[7], (2, 5))
        with self.assertRaises(ValueError):
            aggregate_by_revision([7, 7], [3, 0], [3, 0])
        with self.assertRaises(ValueError):
            aggregate_by_revision([7, 8], [2, 4], [2, 4])

    def test_clean_confusion_counts_keep_cell_denominators(self):
        pred = np.array([1, 2, 0, 0])
        actual = np.array([2, 0, 1, 0])
        self.assertEqual(
            metrics(pred, actual, [True] * 4),
            dict(
                n=4,
                true_known=1,
                true_unknown=1,
                false_known=1,
                missed_known=1,
                agreement=0.5,
            ),
        )
        self.assertIsNone(metrics(pred, actual, np.zeros(4, bool))["agreement"])


if __name__ == "__main__":
    unittest.main()
