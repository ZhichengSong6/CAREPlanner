#!/usr/bin/env python3
"""Compare batched GPU witness pruning with the independent complete CPU lattice check."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / "experiments/online_handoff_612"))
sys.path.insert(0, str(W / "src/egocentric_arm_planner/scripts"))
from run_oracle_exploration import gpu_candidates, gpu_static_witnesses
from oracle_exploration import STUDY, read
from oracle_path import Certificates
from oracle_ray_model import DepthOracle, digest, replay
from unified_margin import UnifiedMargin


@unittest.skipUnless(torch.cuda.is_available(), "Requires available CUDA hardware")
class GPUWitnessTests(unittest.TestCase):
    def test_witnesses_are_real_violations_on_independent_exact_checks(self):
        root = next(
            (
                p
                for p in (W, *W.parents)
                if (p / STUDY / "612_round7/g1/brake_start_envelope.json").exists()
            ),
            None,
        )
        if root is None:
            self.skipTest("Requires actual frozen local G1 geometry")
        rt = root / ".runtime_tmp/c616f2clutter1/baseline/fixed/runtime"
        urdf = rt / "src/arm_description/urdf"
        optics = DepthOracle(
            urdf / "Arm.urdf",
            urdf / "Arm_with_self_filter_collision.urdf",
            rt.parent / "scenes/height_clutter.world",
            8,
        )
        table = root / STUDY / "612_round7/g1/brake_start_envelope.json"
        result = root / STUDY / "612_round7/g4/exploration/height_clutter_6171403/result.json"
        if result.is_file():
            executed = read(result)
            table = Path(executed["g1_file"])
            self.assertEqual(digest(table.read_bytes()), executed["g1_sha256"])
        model = UnifiedMargin.load(
            table,
            urdf / "Arm_with_self_filter_collision.urdf",
            optics.robot.joints,
        )
        old = read(rt / "tracking_envelope.json")
        cert = Certificates(
            optics,
            model,
            {k: v["tracking_inflation_m"] for k, v in old["links"].items()},
        )
        rng = torch.Generator(device="cuda").manual_seed(170197)
        q = gpu_candidates(np.zeros(7), np.ones(7), cert, rng, n=64)
        self.assertEqual(q.shape, (64, 7))
        b = cert.body_pose(q)
        grid = (
            np.random.default_rng(31)
            .choice([0, 1, 2], size=replay.N, p=[0.2, 0.7, 0.1])
            .astype(np.uint8)
        )
        failures = gpu_static_witnesses(q, b, cert, grid)
        self.assertGreater(len(failures), 10)
        margin = cert.margins((0.0,) * 7)
        self.assertTrue(all(cert.check(q[i], b[i], grid, margin) for i in failures))
        self.assertFalse(gpu_static_witnesses(q, b, cert, np.ones(replay.N, np.uint8)))


if __name__ == "__main__":
    unittest.main()
