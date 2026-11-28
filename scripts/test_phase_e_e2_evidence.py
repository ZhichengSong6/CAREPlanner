#!/usr/bin/env python3
"""Exercise O(10 mm) attribution with measured history and exact closed cube intersections."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from audit_mount_envelope import replay
from e2_evidence_replay import Replay, same_link_center_distances


class TestSolid:
    geometry_by_link = {"moving": True}
    fixed_links = set()
    joints = ["q"]
    primitives = [
        dict(
            name="cube",
            link="moving",
            type="box",
            geometry=SimpleNamespace(size=[0.060, 0.031, 0.031]),
            origin=np.eye(4),
        )
    ]

    def poses(self, links, q):
        result = np.tile(np.eye(4), (len(q), 1, 1))
        result[:, 0, 3] = q[:, 0]
        result[:, 2, 3] = 0.30
        return {"moving": result}


def engine(radius, t, positions):
    x = np.asarray(positions, float)[:, None]
    pts = replay.COORDS
    dist = np.maximum(np.abs(pts - [x[0, 0], 0, 0.30]) - [0.030, 0.0155, 0.0155], 0.0)
    prior = (np.linalg.norm(dist, axis=1) <= radius).astype(np.uint8)
    data = dict(
        start=10,
        t=np.array(t, np.int64),
        q0=x[0],
        q=x,
        prior=prior,
        first_free=np.full(replay.N, np.iinfo(np.int64).max, np.int64),
        first_hit=np.full(replay.N, np.iinfo(np.int64).max, np.int64),
        rays=np.zeros(replay.N * 125, np.uint16),
        packets=np.array([15], np.int64),
    )
    return Replay(TestSolid(), data, {"moving": radius}, {"moving": 0.002})


class E2Evidence(unittest.TestCase):
    def test_nearest_link_solid_can_lie_completely_outside_the_intersected_cube(self):
        q = TestSolid()
        q.primitives = [
            dict(link="moving", type="sphere", geometry=SimpleNamespace(radius=0.012)),
            dict(link="moving", type="sphere", geometry=SimpleNamespace(radius=0.007)),
        ]
        tf = np.repeat(np.eye(4)[None, :3], 2, axis=0)
        tf[0, :, 3] = [0.033, 0.033, 0.30]
        tf[1, :, 3] = [0.036, 0.0, 0.30]
        # Sphere 0 intersects the cube near its corner. Sphere 1 is entirely beyond x=25 mm
        # yet its nearest surface is only 29 mm from this grid center.
        rows = [dict(link="moving", center_xyz=[0.0, 0.0, 0.3])]
        same_link_center_distances(q, tf, rows)
        self.assertAlmostEqual(
            rows[0]["minimum_same_link_radius_to_mark_this_center_m"], 0.029
        )

    def test_tangent_cube_face_has_zero_depth_despite_floating_point_surface_noise(
        self,
    ):
        q = TestSolid()
        tf = np.eye(4)[None, :3]
        variants = ["initial_prior_cell", "initial_prior_geom"]
        r = dict(link="moving", center_xyz=[0.055, 0.0, 0.0])
        for v in variants:
            r[v] = dict(
                missing_volume_cm3=0,
                verified_missing_depth_mm=2e-14,
                missing_depth_upper_mm=0.15,
            )
        same_link_center_distances(q, tf, [r])
        self.assertTrue(r["boundary_contact_only"])
        self.assertEqual([r[v]["possible"] for v in variants], [False, False])

    def test_full_coarse_bootstrap_covers_all_intersections(self):
        e = engine(np.sqrt(3) * 0.025, [11], [0.0])
        s, c, _, initial, _ = e.collect(
            np.array([[0.0]]), np.array([10], np.int64), True, True
        )
        self.assertTrue(
            all(not r["initial_prior_cell"]["possible"] for r in e.initial(initial))
        )
        self.assertGreater(s[0, 0, 0, 0, 0], 0)
        self.assertEqual(s[0, 0, 0, 4, 0], 0)

    def test_center_outside_radius_exposes_real_initial_surface_and_reports_required_radius(
        self,
    ):
        e = engine(0.010, [11], [0.0])
        _, _, _, initial, _ = e.collect(
            np.array([[0.0]]), np.array([10], np.int64), True, True
        )
        rows = [r for r in e.initial(initial) if r["initial_prior_cell"]["definite"]]
        self.assertTrue(rows)
        self.assertTrue(
            all(
                r["minimum_same_link_radius_to_mark_this_center_m"]
                > r["current_radius_m"]
                for r in rows
            )
        )
        self.assertTrue(
            all(not r["initial_prior_geom"]["possible"] for r in e.initial(initial))
        )

    def test_disjoint_ray_sweep_and_never_with_strict_time_cutoff(self):
        e = engine(0.0, [20, 30, 40], [0.0, 0.15, 0.15])
        cell = int(replay.indices(np.array([[0.15, 0, 0.30]]))[0])
        e.d["rays"][cell * 125 : cell * 125 + 63] = 1
        q = np.array([[0.0], [0.0], [0.15], [0.15]])
        stats, *_ = e.collect(q, e.past_t, True)
        total = stats[2:4, 0, 0, :, 0]
        self.assertEqual(total[0].sum(), total[1].sum())
        self.assertGreater(total[0, 1], 0)
        self.assertGreater(total[0, 4], 0)
        self.assertEqual(total[0, 2], 0)
        self.assertEqual(total[1, 4], 0)
        self.assertEqual(total[0, 1], total[1, 1])
        self.assertGreater(total[1, 2], 0)
        again, *_ = e.collect(np.array([[0.15], [0.15]]), np.array([30, 30], np.int64))
        np.testing.assert_equal(again[0, 0, 0, :, 0], again[1, 0, 0, :, 0])
        self.assertGreater(again[0, 0, 0, 4, 0], 0)


if __name__ == "__main__":
    unittest.main()
