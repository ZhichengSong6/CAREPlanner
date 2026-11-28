#!/usr/bin/env python3
"""A bootstrap belongs to pre-task measured solids; boundary support never clears a mixed voxel."""

import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/online_handoff_612"))
import audit_initial_prior as prior


class PriorTests(unittest.TestCase):
    def test_plane_support_is_for_a_complete_cell(self):
        centers = np.array(
            [[0, 0, 0], [0, 0, -0.025], [0, 0, 0.007 - 0.025], [0, 0, 0.1]]
        )
        self.assertEqual(
            prior.full_ground_support(centers, [0, 0, 1], 0, 0.007, 0.05).tolist(),
            [False, True, False, False],
        )

    def test_receipt_requires_the_actual_success_and_retains_the_sensor_clock(self):
        result = prior.receipt(
            [
                "[WARN] [1795863003.1, 9.300]: waiting",
                "[WARN] [1795863003.16, 9.364]: [initial_body_prior] INITIAL TRUSTED-FREE REGION LOCKED: transformed_samples=26 skipped_samples=0 updated_cells=291 attempts=1",
            ],
            prior.LOCKED,
        )
        self.assertEqual(
            (result["line"], result["ros_ns"], result["fields"]),
            (2, 9364000000, ["26", "0", "291", "1"]),
        )
        self.assertIsNone(prior.receipt(["last_updated_cells: 0"], prior.LOCKED))

    def test_q0_centers_and_link_inflated_shell_have_separate_counts(self):
        model = prior.RobotGeometry(
            ROOT / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        )
        pad = dict(
            zip(
                (
                    "base_link",
                    "link1",
                    "link2",
                    "link3",
                    "link4",
                    "wrist_link1",
                    "wrist_link2",
                    "wrist_link3",
                ),
                [0, 0, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10],
            )
        )
        actual, bounded, owners = prior.geometric_memberships(model, np.zeros(7), pad)
        self.assertEqual(
            (int(actual.sum()), int(bounded.sum()), int((bounded & ~actual).sum())),
            (90, 291, 201),
        )
        self.assertEqual({s["link"] for v in owners.values() for s in v}, set(pad))
        zero, body, _ = prior.geometric_memberships(model, np.zeros(7), {})
        self.assertTrue(np.array_equal(zero, body) and np.array_equal(actual, zero))


if __name__ == "__main__":
    unittest.main()
