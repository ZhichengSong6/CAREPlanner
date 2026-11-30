from pathlib import Path
import unittest

import numpy as np
import yaml

from round11_starting_maps import free_evidence, prior_slack
from compute_fixed_mount_mask import RobotGeometry


class StartingMapAttribution(unittest.TestCase):
    def test_prior_only_dual_evidence_and_occupied_in_prior(self):
        prior = np.array([True, True, False, True, False])
        residual = np.array([0, 1, 1, 2, 0])
        combined = np.array([1, 1, 1, 2, 0])
        evidence = free_evidence(combined, residual, prior)
        self.assertEqual(evidence["bootstrap_only_free_ids"], [0])
        self.assertEqual(evidence["residual_free_ids"], [1, 2])
        with self.assertRaises(ValueError):
            free_evidence(np.array([1, 1, 1, 1, 1]), residual, prior)

    def test_release_write_count_and_contemporary_witness_at_the_recorded_pose(self):
        root = Path(__file__).resolve().parents[2]
        geom = RobotGeometry(
            root / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        )
        # First measured sample in the archived strict-success window v2_b48_1109_base_014.
        q = [
            -3.711716622945005e-08,
            -2.005508648039722e-09,
            2.2391191123460885e-09,
            -2.0110260123828994e-09,
            8.846114951666095e-10,
            6.653301021231073e-09,
            5.577328821004812e-09,
        ]
        relative = Path("src/care_confidence_map/config")
        cfgs = [
            root
            / "experiments/phase_e_static_baseline_20261030/overlay"
            / relative
            / "confidence_map_static_box_ray.yaml",
            root / relative / "graduated_initial_prior_100mm_map.yaml",
        ]
        masks = [
            prior_slack(
                geom,
                q,
                yaml.safe_load(p.read_bytes())["current_body_prior"][
                    "link_inflation_radius"
                ],
            )
            <= 1e-12
            for p in cfgs
        ]
        old, modern = masks
        self.assertEqual([int(mask.sum()) for mask in masks], [1227, 291])
        self.assertFalse(np.any(modern & ~old))
        self.assertTrue(old[15309])
        self.assertFalse(modern[15309])
        self.assertFalse(old[20623])
        self.assertFalse(old[16937])


if __name__ == "__main__":
    unittest.main()
