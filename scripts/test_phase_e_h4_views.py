#!/usr/bin/env python3
"""The target-ray shortlist independently agrees with full eight-head rendering."""

from pathlib import Path
import sys
import unittest

import numpy as np

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / "experiments/online_handoff_612"))
from h4_rays import adapt, trace
from h4_scene import replay
from h4_view_search import MODES, inspect


class OpticalTests(unittest.TestCase):
    def test_real_surface_guarded_free_writer_matches_full_mapper_per_head(self):
        from oracle_ray_model import DepthOracle

        robot = W / "src/arm_description/urdf"
        world = (
            W
            / "experiments/phase_e_static_baseline_20261030/template/fixed/scenes/nonblocking_box.world"
        )
        optic = DepthOracle(
            robot / "Arm.urdf", robot / "Arm_with_self_filter_collision.urdf", world, 8
        )
        body, heads = optic.frames(np.zeros((1, 7)))
        found = 0
        for h, head in enumerate(heads[0]):
            rays = optic.rays(body[0], head)
            raw = optic.map_rays(head, rays)[0]
            candidates = np.flatnonzero(raw == 1)
            if not len(candidates):
                continue
            for target in candidates[:: max(1, len(candidates) // 6)]:
                why = inspect(optic, body[0], heads[0], target)[0]
                _, a, b, occ = adapt(head, optic.pixels, rays)
                # Only nonself surface endpoints meet this research target's contract.
                sel = occ.astype(bool)
                for m, mode in enumerate(MODES):
                    _, flags, _ = trace(a[sel], b[sel], occ[sel], mode, int(target))
                    want = np.any((flags & 1) != 0)
                    self.assertEqual(
                        bool(why[h, m] == 0), bool(want), (h, target, mode)
                    )
                    found += int(want)
        self.assertGreater(found, 0)

    def test_known_occupied_corridor_blocks_a_world_ray_before_the_target(self):
        from oracle_ray_model import DepthOracle

        robot = W / "src/arm_description/urdf"
        world = (
            W
            / "experiments/phase_e_static_baseline_20261030/template/fixed/scenes/nonblocking_box.world"
        )
        optic = DepthOracle(
            robot / "Arm.urdf", robot / "Arm_with_self_filter_collision.urdf", world, 8
        )
        body, heads = optic.frames(np.zeros((1, 7)))
        blocked = np.full(replay.N, 2, np.uint8)
        observed = False
        for sid, head in enumerate(heads[0]):
            mask = optic.map_rays(head, optic.rays(body[0], head))[0]
            far = np.linalg.norm(replay.COORDS - head[:3, 3], axis=1) > 0.35
            for k in np.flatnonzero((mask == 1) & far)[::20]:
                initial = inspect(optic, body[0], heads[0], k)[0]
                if initial[sid, 0]:
                    continue
                blocked[k] = 0
                actual = inspect(optic, body[0], heads[0], k, blocked)[0]
                blocked[k] = 2
                self.assertEqual(actual[sid, 0], 4)
                observed = True
                break
            if observed:
                break
        self.assertTrue(observed)


if __name__ == "__main__":
    unittest.main()
