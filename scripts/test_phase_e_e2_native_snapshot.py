#!/usr/bin/env python3
"""Require the recorded native verification bundle and compare its queried map cells independently."""

from pathlib import Path
import gzip
import hashlib
import tempfile
import sys
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from audit_mount_envelope import replay
from directional_guards import STUDY
from e2_native_snapshot_sensitivity import (
    evidence_epoch,
    map_path,
    native_equal,
    retain_receipt,
    verify_bundle,
)


class Snapshots(unittest.TestCase):
    def test_mounts_archived_map_after_the_live_runtime_is_removed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            retained = (
                root / STUDY / "612_round5/e2/native_snapshots/receipts/trial.jsonl.gz"
            )
            retained.parent.mkdir(parents=True)
            retained.write_bytes(gzip.compress(b"{}"))
            record = {
                "actual_environment": {
                    "CARE_AUDIT_MAP_EVIDENCE": str(root / "old" / "map")
                }
            }
            self.assertEqual(map_path(root, root / "stage", "trial", record), retained)

    def test_snapshot_only_in_temporary_runtime_is_retained_and_hash_checked(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / ".runtime_tmp" / "selector.jsonl"
            src.parent.mkdir()
            src.write_bytes(b'{"trajectory_stamp_ns":"1"}\n')
            record = {
                "native_map_source": str(src.relative_to(root)),
                "tag": "trial",
                "map_receipt_file_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            }
            retain_receipt(root, root / "out", record)
            stored = root / record["retained_native_map"]
            self.assertEqual(gzip.decompress(stored.read_bytes()), src.read_bytes())
            src.unlink()
            retain_receipt(root, root / "out", record)
            self.assertEqual(
                hashlib.sha256(stored.read_bytes()).hexdigest(),
                record["retained_map_sha256"],
            )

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
