#!/usr/bin/env python3
"""Directional limits, synchronized tracking and full-grid UNKNOWN clearance."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from directional_guards import classify
from unknown_distance_tracking import (
    Evidence,
    aligned_positions,
    distance_chunk,
    full_grid_distance,
    replay,
)


def test_data():
    counts = dict(
        samples=6, unique_voxels=4, unsupported_samples=0, unsupported_unique_voxels=0
    )
    audit = dict(
        tag="run",
        mask_sha256="fixed",
        urdf_sha256="robot",
        classified={
            kind: counts.copy()
            for kind in (
                "fixed_support",
                "moving_link_in_mount_mask",
                "moving_envelope",
            )
        },
        old=dict(samples=11, unsupported_samples=8, unsupported_unique_voxels=5),
    )
    score = dict(
        tag="run",
        scene="baseline",
        guards=dict(
            r1_directions_published=27,
            matched_task_tof_packets=4000,
            confirmed_blocker_seen=3,
            body={"0.01": dict(samples=11, unobserved_samples=8, unobserved_unique=5)},
        ),
        guardrail_absolute=dict(
            contact=0,
            execution=0,
            raw_joint_limits=0,
            body_unknown=0,
            evidence_complete=True,
            passed=True,
        ),
        guardrail_relative=dict(within_range=False, nondegraded=False),
    )
    ranges = {
        k: dict(min=1, max=2, median=1.5)
        for k in (
            "r1_directions",
            "tof_packets",
            "confirmed_seen",
            "moving_envelope.unsupported_samples",
            "moving_envelope.unsupported_unique_voxels",
        )
    }
    pool = {
        "baseline": dict(
            tags=["a", "b"], mask_sha256="fixed", urdf_sha256="robot", ranges=ranges
        )
    }
    return score, audit, pool


class DirectionTest(unittest.TestCase):
    def test_improvements_and_mount_coverage_are_directional(self):
        score, audit, pool = test_data()
        audit["classified"]["moving_link_in_mount_mask"]["samples"] = 100_000
        row = classify(score, audit, pool)
        self.assertTrue(row["guardrails_passed"])
        self.assertEqual(
            row["descriptive"]["moving_link_in_mount_mask.samples"], 100_000
        )
        score["guards"]["r1_directions_published"] = 0
        audit["classified"]["moving_envelope"]["unsupported_samples"] = 3
        result = classify(score, audit, pool)
        self.assertEqual(
            result["failed_relative"],
            ["r1_directions", "moving_envelope.unsupported_samples"],
        )

    def test_missing_evidence_in_moveable_mask_is_absolute(self):
        score, audit, pool = test_data()
        audit["classified"]["moving_link_in_mount_mask"]["unsupported_samples"] = 1
        self.assertFalse(classify(score, audit, pool)["absolute"]["passed"])
        audit["classified"]["moving_link_in_mount_mask"]["unsupported_samples"] = 0
        score["guardrail_absolute"].update(evidence_complete=False, passed=False)
        self.assertFalse(classify(score, audit, pool)["guardrails_passed"])

    def test_state_is_synchronized_to_command_without_extrapolation(self):
        t = np.array([10, 20, 30], dtype=np.int64)
        q = np.array([[0, 5], [2, 3], [4, 1]], dtype=float)
        actual, gaps = aligned_positions(t, q, np.array([10, 15, 30]))
        np.testing.assert_array_equal(actual, [[0, 5], [1, 4], [4, 1]])
        np.testing.assert_array_equal(gaps, [0, 10, 0])
        with self.assertRaises(ValueError):
            aligned_positions(t, q, np.array([9]))

    def test_endpoint_uses_the_deployed_optical_offset_at_the_joint_phase(self):
        from compute_fixed_mount_mask import RobotGeometry
        from unknown_distance_tracking import endpoint_transform
        from urdf_parser_py.urdf import URDF
        from validate_visibility_oracle import find_chain_joints, fk_transform

        root = Path(__file__).resolve().parents[1] / "src/arm_description/urdf"
        geometry = RobotGeometry(root / "Arm_with_self_filter_collision.urdf")
        wrist, ext, _ = endpoint_transform(geometry)
        robot = URDF.from_xml_string((root / "Arm.urdf").read_bytes())
        chain = find_chain_joints(robot, "base_link", "EE_link")
        q = np.array(
            [
                [0, 0.13, -0.42, 0.17, 0.24, -0.03, 0.04],
                [0.39, -0.8, 0.12, 0.43, -0.85, 1.0, -0.22],
            ]
        )
        motion = geometry.poses([wrist], q)[wrist] @ ext
        for pos, batched in zip(q, motion):
            independent = fk_transform(chain, dict(zip(geometry.joints, pos)))
            np.testing.assert_allclose(batched, independent, atol=1e-12)

    def test_temporal_evidence_distinguishes_prior_free_hit_and_unknown(self):
        never = np.iinfo(np.int64).max
        starting = np.array([True, False, False, False])
        free = np.array([never, 50, never, never], dtype=np.int64)
        hit = np.array([never, never, 70, never], dtype=np.int64)
        ev = Evidence(starting, free, hit)
        self.assertEqual(
            ev.unknown(np.array([40, 60, 80]), np.arange(4)).tolist(),
            [
                [False, True, True, True],
                [False, False, True, True],
                [False, False, False, True],
            ],
        )
        ev = Evidence(starting, free, hit, {1: np.array([50, 100], np.int64)})
        ev.lifetime_ns = 10
        np.testing.assert_array_equal(
            ev.unknown(np.array([61, 100, 110, 111]), np.array([1])).ravel(),
            [True, False, False, True],
        )

    def test_bounded_search_matches_exhaustive_solid_distances_and_box_contact(self):
        never = np.iinfo(np.int64).max
        primitives = [
            dict(
                type="sphere",
                name=link,
                link=link,
                origin=np.eye(4),
                geometry=SimpleNamespace(radius=r),
            )
            for link, r in (("base", 0.02), ("arm", 0.01))
        ]

        def poses(links, q):
            transforms = {
                link: np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy() for link in links
            }
            transforms["arm"][:, 0, 3] = q[:, 0]
            return transforms

        robot = SimpleNamespace(
            primitives=primitives,
            geometry_by_link={"base": [], "arm": []},
            fixed_links={"base"},
            poses=poses,
        )
        ids = replay.indices(np.array([[0.05, 0, 0], [0.10, 0, 0], [0.15, 0, 0]]))
        initial = np.ones(replay.N, bool)
        initial[ids] = False
        ft = np.full(replay.N, never, np.int64)
        ft[ids[0]] = 10
        ft[ids[1]] = 21
        ev = Evidence(initial, ft, np.full(replay.N, never, np.int64))
        t = np.array([5, 10, 22], np.int64)
        q = np.array([[0.07], [0.04], [0.17]])
        result = distance_chunk(robot, ev, t, q, 0.3)[0]
        expected = []
        for i, tick in enumerate(t):
            cells = replay.COORDS[ids][ev.unknown(np.array([tick]), ids)[0]]
            fixed = np.linalg.norm(cells, axis=1).min() - 0.02
            moving = np.linalg.norm(cells - [q[i, 0], 0, 0], axis=1).min() - 0.01
            expected.append([min(fixed, moving), moving])
        np.testing.assert_allclose(result, np.array(expected).T)
        report = full_grid_distance(robot, ev, t, q)
        self.assertGreater(report["all_links"]["cube_zero_proven_samples"], 0)
        self.assertLess(
            report["all_links"]["to_closed_cubes_lower_m"]["p5"],
            report["all_links"]["to_centers_m"]["p5"],
        )


if __name__ == "__main__":
    unittest.main()
