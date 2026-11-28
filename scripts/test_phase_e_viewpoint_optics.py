#!/usr/bin/env python3
"""Check independent frontier provenance and re-evaluate the calibration fixtures when recordings exist."""

from collections import Counter
import json
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/online_handoff_612"
sys.path.insert(0, str(EXP))
from evaluate_viewpoint_search import STUDY, offline_runtime, sha
from audit_viewpoint_optics import exact
from scan_viewpoint_frontiers import active_r1_receipt
from viewpoint_search import ViewpointSearch, _Snapshot


class OpticsTests(unittest.TestCase):
    def test_unscheduled_query_is_not_current_ownership(self):
        state, confirmed = active_r1_receipt(
            "scheduled", dict(observation_token="old"), None
        )
        self.assertTrue(confirmed)
        state, confirmed = active_r1_receipt(
            "seen_query", dict(observation_token="next"), state
        )
        self.assertEqual(state, "old")
        self.assertFalse(confirmed)
        state, confirmed = active_r1_receipt(
            "acquisition_published", dict(active_observation_token="next"), state
        )
        self.assertFalse(confirmed)
        _, confirmed = active_r1_receipt(
            "seen_query", dict(observation_token="next"), state
        )
        self.assertTrue(confirmed)

    def test_three_source_backed_views_and_cohort(self):
        r = json.loads((EXP / "evidence/case014_viewpoint_frontiers.json").read_text())
        self.assertEqual(r["cohort_count"], len(r["cohort_by_window"]))
        counts = Counter()
        for case in r["cohort_by_window"]:
            counts.update(case["token"])
        self.assertEqual(set(counts), {"22,19,19"})
        self.assertEqual(len(r["witnesses"]), 3)
        self.assertIn(
            r["selected_frontier"], [w["target_cell"] for w in r["witnesses"]]
        )
        for case in r["witnesses"]:
            b = case["witness"]
            ray = b["predicted_ray"]
            self.assertFalse(case["token_bound"])
            self.assertFalse(b["native_release"])
            self.assertFalse(b["measured_ray"])
            self.assertGreaterEqual(b["whole_voxel_G_m"], 0)
            self.assertEqual(ray["background_kind"], "known_occupied")
            self.assertGreater(ray["background_range_m"], ray["target_exit_m"])
            self.assertFalse(b["passes_E1_at_endpoint"])
            self.assertLess(b["worst_reserve_m"], 0)

    def test_archived_real_obstacle_maps_match_all_three_witnesses(self):
        r = json.loads((EXP / "evidence/case014_viewpoint_frontiers.json").read_text())
        base = next(
            (
                x / STUDY
                for x in [ROOT, *ROOT.parents]
                if (x / STUDY / "612_round5/e4/frontiers").is_dir()
            ),
            None,
        )
        if base is None:
            self.skipTest(
                "Original SHA-checked case014 geometry bags are not installed"
            )
        scenes = base / "612_round5/e4/frontiers"
        env = base / "612_round5/e1/tracking_envelope.json"
        self.assertEqual(sha(env), r["tracking_envelope_sha256"])
        rec = r["witnesses"][0]
        rt = offline_runtime(json.loads((scenes / (rec["tag"] + ".json")).read_text()))
        rt.device = torch.device("cpu")
        torch.set_num_threads(1)
        solver = ViewpointSearch(rt, env, original_unknown_m=0.00075, pose_count=16)
        for rec in r["witnesses"]:
            p = scenes / rec["snapshot"]
            self.assertEqual(sha(p), rec["snapshot_sha256"])
            with np.load(p) as f:
                snap = _Snapshot(
                    dict(
                        state=f["state"],
                        origin=f["origin"],
                        resolution=float(f["resolution"]),
                        stamp_ns=int(f["stamp_ns"]),
                        frame="base_link",
                    )
                )
            b = rec["witness"]
            confirmed = exact(
                solver,
                snap,
                np.array(b["q"]),
                b["sensor_id"],
                np.array(rec["target_xyz_m"]),
            )
            self.assertIsNotNone(confirmed)
            self.assertEqual(
                confirmed["predicted_ray"]["pixel_uv"], b["predicted_ray"]["pixel_uv"]
            )
            self.assertEqual(
                confirmed["predicted_ray"]["background_cell"],
                b["predicted_ray"]["background_cell"],
            )
            self.assertAlmostEqual(
                confirmed["worst_reserve_m"], b["worst_reserve_m"], places=8
            )


if __name__ == "__main__":
    unittest.main()
