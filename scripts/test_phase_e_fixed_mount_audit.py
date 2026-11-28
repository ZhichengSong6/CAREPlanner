#!/usr/bin/env python3
"""Test offline fixed/moving ownership and the case014 grid contract."""

import tempfile
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/online_handoff_612"))
from audit_mount_envelope import categorize, flange_gaps, prior_and_measured_support
from compute_fixed_mount_mask import (
    FLANGE_CENTERS,
    MARGIN,
    ORIGIN,
    RESOLUTION,
    RobotGeometry,
    distance,
    mask_record,
)


class FixedMountAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = RobotGeometry(
            ROOT / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        )

    def test_fixed_chain_mask_at_100_joint_configurations(self):
        geom = self.model
        reference = geom.fixed_voxels(ORIGIN, RESOLUTION, MARGIN)
        rng = np.random.RandomState(612)
        for q in rng.uniform(-1.0, 1.0, (100, len(geom.joints))):
            self.assertEqual(
                reference, geom.fixed_voxels(ORIGIN, RESOLUTION, MARGIN, q=q)
            )
        record = mask_record(geom, ORIGIN, RESOLUTION, MARGIN, [38, 38, 23])
        coords = {tuple(r["center_m"]) for r in record["voxels"]}
        expected = {tuple(p) for p in FLANGE_CENTERS}
        extra = {
            (x, y, z)
            for x in (-0.05, 0.0, 0.05)
            for y in (-0.05, 0.0, 0.05)
            for z in (0.0, 0.05)
        }
        self.assertEqual(coords, expected | extra)
        self.assertEqual(len(record["additional_indices"]), 18)

    def test_moving_owner_in_mask_is_reported_with_and_without_evidence(self):
        robot = """<robot name="slider"><link name="world"/><link name="base_link"><collision name="mount">
          <geometry><sphere radius="0.012"/></geometry></collision></link><link name="moving"><collision name="arm">
          <geometry><sphere radius="0.012"/></geometry></collision></link>
          <joint name="support" type="fixed"><parent link="world"/><child link="base_link"/></joint>
          <joint name="move" type="prismatic"><parent link="base_link"/><child link="moving"/>
          <axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint></robot>"""
        with tempfile.TemporaryDirectory() as tmp:
            urdf = Path(tmp) / "slider.urdf"
            urdf.write_text(robot)
            geom = RobotGeometry(urdf)
            self.assertEqual(
                set(geom.fixed_voxels((0.0, 0.0, 0.0), 0.05, 0.01)), {(0, 0, 0)}
            )
            q = np.array([[0.1], [0.0], [0.0]])
            poses = geom.poses(geom.geometry_by_link, q)
            ownership = {}
            for link, primitives in geom.geometry_by_link.items():
                prim = primitives[0]
                tf = poses[link] @ prim["origin"]
                p = np.einsum("bi,bij->bj", -tf[:, :3, 3], tf[:, :3, :3])
                ownership[link] = (distance(prim, p) <= 0.01)[:, None]
            known = np.array([[False], [False], [True]])
            marked = categorize(ownership, geom.fixed_links, np.array([True]), known)
            self.assertEqual(marked["fixed_support"].ravel().tolist(), [True] * 3)
            self.assertEqual(
                marked["moving_link_in_mount_mask"].ravel().tolist(),
                [False, True, True],
            )
            self.assertEqual(
                (marked["moving_link_in_mount_mask"] & ~known).ravel().tolist(),
                [False, True, False],
            )

    def test_cell_boxes_and_centers_have_different_positive_clearances(self):
        center, box = flange_gaps(
            self.model, np.array([[0.0] * 7, [1.0] * 7, [-1.0] * 7])
        )
        np.testing.assert_allclose(center, np.hypot(0.025, 0.0545) - 0.01)
        np.testing.assert_allclose(box, 0.0195)

    def test_future_ray_never_supports_an_earlier_sample(self):
        data = dict(
            first_free=np.array([4.0, np.inf]), initial_allowed=np.array([False, True])
        )
        ts = np.array([3900000000, 4000000000, 4100000000], dtype=np.int64)
        marked, _ = prior_and_measured_support(
            data, ts, dict(window_ros_s=[2.0, 5.0]), [0, 1], None
        )
        self.assertEqual(marked.tolist(), [[False, True], [True, True], [True, True]])


if __name__ == "__main__":
    unittest.main()
