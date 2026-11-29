#!/usr/bin/env python3
"""Offline G4 path checks on complete joint edges and original goal tolerances."""

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from oracle_path import Certificates, connect, lattice, motion_samples, profile
from oracle_optical_blockers import category, native
from oracle_source_clock import ExposureClock
from oracle_terminal_clearance import sdf_upper
from audit_mount_envelope import replay


class PathTests(unittest.TestCase):
    def test_terminal_lipschitz_bound_covers_rotated_translated_solids(self):
        from scipy.spatial.transform import Rotation

        c = np.array([0.06, -0.011, 0.013])
        half = np.array([0.04, 0.02, 0.035])

        def box_sdf(p):
            delta = abs(p) - half
            return np.linalg.norm(delta.clip(0)) + min(0.0, np.max(delta))

        upper = sdf_upper(box_sdf(c), np.linalg.norm(c), 0.02, 0.2)
        for ang in (-0.2, 0, 0.2):
            for trans in (np.array([0.02, 0, 0]), np.array([0, -0.02, 0])):
                rotated = Rotation.from_rotvec([0, 0, ang]).inv().apply(c - trans)
                self.assertLessEqual(box_sdf(rotated), upper)

    def test_l2_spacing_and_signed_synchronized_trapezoid(self):
        a = np.zeros(7)
        b = np.array([0.1, -0.1, 0.09, 0.03, 0, 0, 0.002])
        grid = lattice(a, b)
        self.assertTrue(
            np.max(np.linalg.norm(np.diff(grid, axis=0), axis=1)) <= 0.01 + 1e-12
        )
        np.testing.assert_allclose(grid[-1], b)
        peak, duration = profile(a, b)
        np.testing.assert_allclose(peak, b)
        self.assertAlmostEqual(duration, 1.2)
        q = b * 0.01
        small, t = profile(a, q)
        self.assertLess(max(abs(small)), 0.1)
        self.assertAlmostEqual(t, 2 * np.sqrt(0.001 / 0.5))

    def test_exposure_clock_independent_of_geometric_checks(self):
        a, b = np.zeros(7), np.full(7, 0.12)
        period = ExposureClock(1.0, [np.arange(1, 15) / 15.0 for _ in range(8)])
        _, duration = profile(a, b)
        timing = period.events(0.012, 0.012 + duration)
        q, t, acquire = motion_samples(a, b, 0.012, sorted(timing))
        self.assertTrue(
            np.max(np.linalg.norm(np.diff(q, axis=0), axis=1)) <= 0.010000000001
        )
        np.testing.assert_allclose(
            (t[acquire] + 0.012) * 15, np.round((t[acquire] + 0.012) * 15)
        )
        self.assertLess(acquire.sum(), len(q) - 2)
        np.testing.assert_allclose(q[-1], b)

    def test_physical_head_schedules_can_wrap_without_inventing_full_packets(self):
        clock = ExposureClock(1.0, [[0.1 + j / 100, 0.65 + j / 100] for j in range(8)])
        np.testing.assert_allclose(clock.settle_until(0.13), 0.68)
        emitted = clock.events(0.99, 1.15)
        self.assertEqual(sum(len(ids) for ids in emitted.values()), 6)
        self.assertEqual(emitted[min(emitted)], [0])

    def test_goal_hold_runs_concurrently_with_real_sensor_exposures(self):
        clock = ExposureClock(1.0, [[0.10, 0.16, 0.22] for _ in range(8)])
        self.assertAlmostEqual(clock.settle_until(0.11, 0.10), 0.21)
        self.assertAlmostEqual(clock.settle_until(0.11, 0.01), 0.16)
        self.assertEqual(len(clock.events(0.11, 0.21)[0.16]), 8)

    def test_rrt_path_checks_around_a_middle_obstacle(self):
        a = np.array([0.0, 0.0])
        b = np.array([0.2, 0.0])
        checked = []

        def edge(x, y):
            pts = lattice(x, y)
            checked.append((x.copy(), y.copy()))
            return (
                {"reason": "middle"}
                if np.any(np.linalg.norm(pts - [0.1, 0.0], axis=1) < 0.035)
                else None
            )

        route, info = connect(
            a, b, edge, lambda *_: np.array([0.1, 0.1]), limit=8, extension=0.12
        )
        self.assertEqual(info["result"], "rrt_connect")
        np.testing.assert_allclose(route[0], a)
        np.testing.assert_allclose(route[-1], b)
        for x, y in zip(route, route[1:]):
            self.assertIsNone(edge(x, y))
        self.assertGreater(len(checked), 3)

    def test_unsupported_peak_rejects_before_geometry_and_is_counted(self):
        cert = Certificates.__new__(Certificates)
        cert.lower, cert.upper = -np.ones(7), np.ones(7)
        cert.edge_evaluations = cert.rejected_domain_edges = 0

        def outside(_):
            raise ValueError("wrist_link1 exceeds measured support")

        cert.margins = outside
        issue = cert.edge(np.zeros(7), np.full(7, 0.1), None)
        self.assertEqual(issue["reason"], "calibration_domain")
        self.assertIn("wrist_link1", issue["detail"])
        self.assertEqual((cert.edge_evaluations, cert.rejected_domain_edges), (1, 1))

    def test_optical_classifications_include_unknown_return_and_safe_but_unconnected(
        self,
    ):
        self.assertEqual(
            category([1, 0, 0, 0, 0, 0, 0], 0, 0, 0), "only_inside_minimum_depth"
        )
        self.assertEqual(
            category([0, 1, 0, 0, 1, 0, 0], 0, 0, 0),
            "occluded_by_known_occupied_in_all_sampled_in_range_rays",
        )
        self.assertEqual(
            category([0, 1, 1, 0, 0, 0, 0], 0, 0, 0), "in_view_without_finite_return"
        )
        self.assertEqual(
            category([0] * 7, 1, 0, 1),
            "visible_from_certified_sample_path_or_selection_unresolved",
        )
        kernel = native()
        head = np.eye(4)[:3].copy()
        pix = np.zeros((1, 2))
        dims = np.array(replay.SHAPE, np.int32)
        cid = replay.indices(np.array([[0.0, 0.0, z] for z in (0.05, 0.25, 0.35, 0.5)]))
        state = np.zeros(replay.N, np.uint8)
        state[cid[2]] = 2
        roi = np.full(replay.N, -1, np.int32)
        roi[cid] = np.arange(4)
        bits = np.zeros(4, np.uint8)
        witness = np.full((4, 7), -1, np.int32)
        kernel(
            head,
            pix,
            1,
            np.array([0.35]),
            np.array([1], np.uint8),
            0.15,
            0.75,
            replay.LO,
            dims,
            0.05,
            state,
            roi,
            0,
            bits,
            witness,
        )
        self.assertEqual(bits.tolist(), [1, 66, 66, 18])

    def test_static_mount_ownership_and_occupied_floor(self):
        kinds = np.array([1, 1], np.int32)
        raw = dict(
            kinds=kinds,
            sizes=np.array([[0.01, 0.01, 0.01], [0.01, 0.01, 0.01]]),
            nbody=2,
            links=["base_link", "link1"],
            names=["mount", "moving"],
        )
        joint = SimpleNamespace(name="j", limit=SimpleNamespace(lower=-1, upper=1))
        m = SimpleNamespace(
            **raw, robot=SimpleNamespace(parents={"l": joint}, joints=["j"])
        )
        g = SimpleNamespace(at=lambda link, dq: {"r_m": 0.005})
        orig = {
            k: 0.018
            for k in (
                "link1",
                "link2",
                "link3",
                "link4",
                "wrist_link1",
                "wrist_link2",
                "wrist_link3",
            )
        }
        cert = Certificates(m, g, orig)
        q = np.zeros(1)
        state = np.ones(replay.N, np.uint8)
        margin = cert.margins((0.0,))
        shifted = Certificates(
            m, SimpleNamespace(at=lambda link, dq: {"r_m": 0.009}), orig
        )
        np.testing.assert_allclose(shifted.margins((0.0,))[1], [0.009, 0.022])
        a, b = np.tile(np.eye(4)[None], (2, 1, 1))
        a[:3, 3] = [0, 0, 0.25]
        b[:3, 3] = [0.3, 0, 0.35]
        id = int(replay.indices(np.array([[0.0, 0.0, 0.25]]))[0])
        state[id] = 0
        self.assertIsNone(cert.check(q, np.stack([a, b]), state, margin))
        b[:3, 3] = a[:3, 3]
        self.assertEqual(
            cert.check(q, np.stack([a, b]), state, margin)["reason"], "unknown"
        )
        b[0, 3] = 0.023
        self.assertIsNone(cert.check(q, np.stack([a, b]), state, margin))
        state[id] = 2
        self.assertEqual(
            cert.check(q, np.stack([a, b]), state, margin)["reason"], "occupied"
        )


if __name__ == "__main__":
    unittest.main()
