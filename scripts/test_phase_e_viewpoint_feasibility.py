#!/usr/bin/env python3
"""Cross-check the all-centre native optimization and certified pixel at a real near-feasible pose."""

from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/online_handoff_612"
sys.path.insert(0, str(EXP))
from evaluate_viewpoint_search import STUDY, offline_runtime, sha
from viewpoint_search import ViewpointSearch, _Snapshot
from audit_viewpoint_optics import exact
from refine_viewpoint_clearance import NumericFK
from search_viewpoint_feasibility import grid_clearance, backing_bound
from observation_feasibility import kernel


class JointFeasibilityTests(unittest.TestCase):
    def test_negative_search_is_not_global_infeasibility(self):
        result = json.loads(
            (EXP / "evidence/case014_joint_viewpoint_search.json").read_text()
        )
        self.assertFalse(result["global_infeasibility_proved"])
        self.assertFalse(result["native_approval"])
        r = result["full_grid"]
        n = r["stats"]
        self.assertGreater(n["full_grid_clear_poses"], 0)
        self.assertGreater(n["actual_optical"], 0)
        self.assertEqual(n["whole_fov_grid_clear_pairs"], 0)
        self.assertFalse(r["endpoint_feasible_found"])
        self.assertGreater(
            result["fixed_backing_local"]["best"]["worst_reserve_m"],
            result["fixed_backing_local"]["initial_reserve_m"],
        )

    def test_true_witness_matches_independent_native_clearance_and_known_ray(self):
        base = next(
            (
                r
                for r in [ROOT, *ROOT.parents]
                if (r / STUDY / "612_round5/e4/frontiers").is_dir()
            ),
            None,
        )
        if base is None:
            self.skipTest("Source-authenticated historical grids unavailable")
        torch.set_num_threads(1)
        exp = base / STUDY / "612_round5"
        front = exp / "e4/frontiers"
        r = json.loads(
            (EXP / "evidence/case014_joint_viewpoint_search.json").read_text()
        )["full_grid"]
        src = front / r["source_record"]
        self.assertEqual(sha(src), r["snapshot_sha256"])
        with np.load(src) as f:
            scene = _Snapshot(
                dict(
                    state=f["state"],
                    origin=f["origin"],
                    resolution=float(f["resolution"]),
                    stamp_ns=int(f["stamp_ns"]),
                    frame="base_link",
                )
            )
        rt = offline_runtime(json.loads((front / (r["tag"] + ".json")).read_text()))
        rt.device = torch.device("cpu")
        solver = ViewpointSearch(
            rt,
            exp / "e1/tracking_envelope.json",
            original_unknown_m=0.00075,
            pose_count=16,
        )
        q = np.array(r["best"]["q"])
        sid = r["best"]["sensor_id"]
        target = scene.origin + 0.05 * np.array(r["target_cell"])
        head, parts = NumericFK(solver.robot)(q, sid)
        g = (
            np.where(scene.grid == 0, 1, np.where(scene.grid == 1, 0, 2))
            .astype(np.uint8)
            .ravel()
        )
        with TemporaryDirectory() as d:
            out = grid_clearance(
                kernel(base, Path(d)), solver, scene, g, np.array(parts)[None]
            )
        b = exact(solver, scene, q, sid, target)
        self.assertIsNotNone(b)
        self.assertLess(b["worst_reserve_m"], 0.0)
        self.assertAlmostEqual(float(out[0]), b["worst_reserve_m"], places=6)
        self.assertEqual(
            b["predicted_ray"]["pixel_uv"], r["best"]["predicted_ray"]["pixel_uv"]
        )
        raybound = backing_bound(head[None, None, :3, 3], target, scene, 1.2)
        self.assertGreaterEqual(float(raybound[0, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
