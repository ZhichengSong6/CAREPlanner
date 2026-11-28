#!/usr/bin/env python3
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from guardrails import apply, CATEGORIES, make_pool, SCENES


class Guardrails(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        scores = Path(self.temp.name) / "scores"
        scores.mkdir()
        audits = scores.parent / "audit"
        audits.mkdir()
        for short, scene in SCENES.items():
            for stage in ("b", "t"):
                for i in range(1, 4):
                    tag = f"c612{stage}{short}{i}"
                    guards = dict(
                        contact_events=0,
                        execution_audits={"unsafe": 0, "records": 4},
                        raw_joint_limits={"outside_raw": 0, "samples": 6},
                        body={
                            "0.0": {"samples": 6, "unobserved_samples": 0},
                            "0.01": {
                                "samples": 5,
                                "unobserved_samples": 5,
                                "unobserved_unique": 4,
                            },
                        },
                        valid_window=True,
                        policy="enforce",
                        configured_execution_audits_passed=True,
                        contact_guard_tripped=False,
                        matched_task_tof_packets=8,
                        task_tof_packets=8,
                        r1_directions_published=i,
                        confirmed_blocker_seen=0,
                    )
                    self.score = dict(
                        tag=tag,
                        scene=scene,
                        guards=guards,
                        metrics={"M0_60s_qualified": False},
                    )
                    self.audit = dict(
                        tag=tag,
                        mask_sha256="mask",
                        urdf_sha256="arm",
                        old={
                            "samples": 5,
                            "unsupported_samples": 5,
                            "unsupported_unique_voxels": 4,
                        },
                        classified={
                            k: dict(
                                unsupported_samples=5 if k == "fixed_support" else 0,
                                unsupported_unique_voxels=4
                                if k == "fixed_support"
                                else 0,
                                samples=5,
                                unique_voxels=4,
                            )
                            for k in CATEGORIES
                        },
                    )
                    (scores / (tag + ".json")).write_text(json.dumps(self.score))
                    (audits / (tag + ".json")).write_text(json.dumps(self.audit))
        self.pool = make_pool(scores, audits)

    def test_reference_population_and_fixed_support(self):
        apply(self.score, self.audit, self.pool, True, 59.0)
        r = self.score["guardrail_relative"]
        self.assertEqual(len(r["baseline_tags"]), 6)
        self.assertEqual(
            r["metrics"]["r1_directions"]["baseline"], {"min": 1, "median": 2, "max": 3}
        )
        self.assertTrue(self.score["metrics"]["M0_60s_qualified"])
        self.assertTrue(self.score["guardrail_absolute"]["passed"])

    def test_body_violation_and_observation_range(self):
        self.score["guards"]["body"]["0.0"]["unobserved_samples"] = 1
        self.score["guards"]["r1_directions_published"] = 0
        apply(self.score, self.audit, self.pool, True, 59.0)
        self.assertFalse(self.score["guardrail_absolute"]["passed"])
        self.assertFalse(self.score["guardrail_relative"]["nondegraded"])
        self.assertFalse(self.score["metrics"]["M0_60s_qualified"])

    def test_better_than_range_is_visible_and_no_cross_geometry_use(self):
        self.score["guards"]["r1_directions_published"] = 7
        apply(self.score, self.audit, self.pool, True, 59.0)
        self.assertTrue(self.score["guardrail_relative"]["nondegraded"])
        self.assertFalse(self.score["guardrail_relative"]["within_range"])
        self.audit["mask_sha256"] = "other"
        with self.assertRaises(ValueError):
            apply(self.score, self.audit, self.pool, True, 59.0)

    def test_fixed_support_is_reported_separately_and_moving_overlap_is_gated(self):
        self.audit["classified"]["fixed_support"]["unsupported_samples"] = 4
        apply(self.score, self.audit, self.pool, True, 59.0)
        relative = self.score["guardrail_relative"]
        self.assertFalse(
            relative["metrics"]["fixed_support.unsupported_samples"]["within_range"]
        )
        self.assertTrue(relative["within_range"])
        self.audit["classified"]["moving_link_in_mount_mask"]["samples"] = 6
        apply(self.score, self.audit, self.pool, True, 59.0)
        self.assertFalse(self.score["guardrail_relative"]["within_range"])


if __name__ == "__main__":
    unittest.main()
