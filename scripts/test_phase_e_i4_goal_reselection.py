#!/usr/bin/env python3
"""Check exact occupied-centre distances and binding the reassessment to the archived observation map."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from i4_joint_gap import input_map
from i4_reroute_after_observation import wrist_cell_distance


class GoalReselectionTest(unittest.TestCase):
    def test_translated_collision_solids_and_multiple_voxel_centres(self):
        def poses(links, q):
            frames = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
            frames[:, 0, 3] = q[:, 0]
            return {links[0]: frames}

        body = dict(
            type="sphere", geometry=SimpleNamespace(radius=0.15), origin=np.eye(4)
        )
        scene = SimpleNamespace(
            optics=SimpleNamespace(
                robot=SimpleNamespace(
                    poses=poses, geometry_by_link={"wrist_link1": [body]}
                )
            )
        )
        q = np.zeros((2, 7))
        q[1, 0] = 1.0
        result = wrist_cell_distance(scene, q, np.array([[0.0, 0, 0], [2.0, 0, 0]]))
        np.testing.assert_allclose(result, [[-0.15, 1.85], [0.85, 0.85]])

    def test_endpoint_map_and_claimed_occupied_cells_keep_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "endpoint.maps.npz"
            state = np.zeros((5, 22000), np.uint8)
            state[0, 18873] = 2
            state[0, 20623] = 1
            np.savez_compressed(p, endpoint=state)
            q = np.arange(7).tolist()
            source = dict(
                kind="validated_observation_endpoint",
                map_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                q_end=q,
            )
            m = Path(folder) / "endpoint.json"
            meta = dict(
                complete_endpoint_view=True,
                complete_endpoint_view_fused_s=24.5,
                tag="source",
                source_curve=source,
            )
            m.write_text(json.dumps(meta))
            current, pose, origin = input_map(None, p, "native25")
            self.assertEqual(current[18873], 2)
            np.testing.assert_array_equal(pose, q)
            self.assertEqual(
                origin["origin"], "after_additional_validated_observations"
            )
            source["map_sha256"] = "different"
            m.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "map differs"):
                input_map(None, p, "native25")


if __name__ == "__main__":
    unittest.main()
