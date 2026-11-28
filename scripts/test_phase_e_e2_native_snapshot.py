#!/usr/bin/env python3
"""Require the recorded native verification bundle and compare its queried map cells independently."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from audit_mount_envelope import replay
from e2_native_snapshot_sensitivity import evidence_epoch, native_equal, verify_bundle


class Snapshots(unittest.TestCase):
    def test_rejects_a_different_or_missing_map_even_when_trajectory_id_matches(self):
        verdict = {"vbc_evidence": '{"bundle_seq":4}'}
        row = {"points": []}
        self.assertEqual(
            verify_bundle(verdict, [4, 5], row), "original_native_snapshot"
        )
        self.assertEqual(
            verify_bundle(verdict, [2, 4], row),
            "winning_bundle_is_not_retained_first_query",
        )
        self.assertEqual(
            verify_bundle(verdict, [4], None), "first_native_map_row_unavailable"
        )
        self.assertEqual(
            verify_bundle({"failed_gate": "gcdf"}, None, None),
            "no_vbc_in_original_decision",
        )

    def test_receive_and_motion_boundaries_are_strictly_causal(self):
        poses = np.array([10, 20])
        packets = np.array([15, 30])
        np.testing.assert_array_equal(
            evidence_epoch(poses, packets, [10, 15, 19, 20, 21, 30]),
            [[0, 0], [1, 1], [1, 1], [1, 1], [2, 1], [2, 2]],
        )

    def test_independent_grid_reconstruction_retains_disagreements(self):
        xyz = replay.COORDS[1000]
        fields = [*xyz, 0.0, 0.0, 1.0, 0.0]
        d = {
            "prior": np.zeros(replay.N, np.uint8),
            "first_free": np.full(replay.N, 12345),
            "first_hit": np.full(replay.N, 12345),
        }
        snap = {"points": [fields], "map_stamp_ns": 30}
        self.assertEqual(native_equal(d, snap)["unsupported_state_disagreement"], 0)
        d["first_hit"][1000] = 30
        self.assertEqual(native_equal(d, snap)["unsupported_state_disagreement"], 1)
        fields[6] = 1.0
        self.assertEqual(native_equal(d, snap)["occupancy_disagreement"], 0)


if __name__ == "__main__":
    unittest.main()
