#!/usr/bin/env python3
"""Content identity, detached replay, and native ROS receipt coverage for round 2."""

import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
import retain_round2 as archive


class RetentionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_signed_baseline_reuses_bytes_and_detects_tampering(self):
        old = self.root / "old"
        old.mkdir()
        evidence = old / "raw.zip"
        evidence.write_bytes(b"existing archive bytes")
        old_index = dict(tag="run", files={"raw.zip": archive.sha(evidence)})
        archive.write(old / "evidence_manifest.json", old_index)
        dest = self.root / "window_inputs/run"
        archive.reuse_core(old, dest, "run")
        self.assertTrue(evidence.samefile(dest / evidence.name))
        archive.write(dest / archive.FILE_MANIFEST, old_index)
        self.assertEqual(
            archive.retain(Path("/unmounted"), Path("/unmounted"), self.root, "run"),
            old_index,
        )
        evidence.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            archive.check_case(dest)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            archive.reuse_core(old, self.root / "other", "run")

    def test_source_symlink_removal_and_destination_conflicts(self):
        data = self.root / "data"
        data.write_text("89")
        source = self.root / "transient"
        source.symlink_to(data)
        dest = self.root / "keep"
        archive.link(source, dest)
        source.unlink()
        data.unlink()
        self.assertEqual(dest.read_text(), "89")
        self.assertFalse(dest.is_symlink())
        data.write_text("98")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            archive.link(data, dest)
        self.assertEqual(dest.read_text(), "89")

    @staticmethod
    def map_line(stamp=7, truncated=False):
        return (
            json.dumps(
                dict(
                    trajectory_stamp_ns=str(stamp),
                    truncated=truncated,
                    points=[],
                    instance="original",
                    revision=37,
                    map_stamp_ns="7891",
                )
            )
            + "\n"
        ).encode()

    def test_exact_raw_and_compressed_map_replies(self):
        original = self.root / "native.jsonl"
        original.write_bytes(self.map_line() + self.map_line(8))
        gz = self.root / "copy.gz"
        gz.write_bytes(gzip.compress(original.read_bytes()))
        dest = self.root / "kept" / "recording.gz"
        receipt = archive.map_evidence([original, gz], dest)
        self.assertEqual(
            receipt,
            dict(
                raw_sha256=hashlib.sha256(original.read_bytes()).hexdigest(), records=2
            ),
        )
        self.assertTrue(gz.samefile(dest))
        original.write_bytes(self.map_line(9))
        with self.assertRaisesRegex(ValueError, "differs"):
            archive.map_evidence([original, gz], self.root / "other.gz")
        for data in (self.map_line(truncated=True), self.map_line() * 2, b""):
            original.write_bytes(data)
            with self.assertRaises(ValueError):
                archive.map_evidence([original], self.root / "invalid.gz")

    def test_missing_execution_map_needs_zero_native_signature_and_all_wire_denominators(self):
        def check(wires, result):
            scratch = BytesIO()
            with ZipFile(scratch, 'w') as z:
                for topic, data in zip(('committed_trajectory','execution_audit_identity','execution_vbc_summary'), wires):
                    z.writestr('run/' + topic + '.csv', data)
            with ZipFile(scratch) as z:
                return archive.empty_execution_queries(z, result)
        blank = b'WARNING: no messages received and simulated time is active.\n'
        result = dict(commits=0, execution_vbc=dict(records=0))
        proof = check([blank]*3, result)
        self.assertIsNone(proof['path'])
        self.assertEqual(len(proof['empty_original_streams_sha256']), 3)
        self.assertIsNone(check([blank]*2, result))
        self.assertIsNone(check([blank, blank, b'%time,x\n1,1\n'], result))
        self.assertIsNone(check([blank]*3, dict(result, commits=1)))

    def test_verify_detects_removed_run_and_preserves_pinned_index(self):
        index = self.root / "retention_manifest.json"
        archive.write(
            index,
            dict(
                windows={"removed": {"manifest_sha256": "a" * 64}},
                deployment_receipts_sha256={},
                replay_runtime_sha256={},
            ),
        )
        before = index.read_bytes()
        arguments = [
            "retain",
            "--workspace",
            str(self.root),
            "--output",
            str(self.root),
            "--verify",
        ]
        with patch.object(sys, "argv", arguments), patch("builtins.print"):
            self.assertTrue(archive.main())
        self.assertEqual(index.read_bytes(), before)

    def test_filtered_rosout_preserves_exact_native_lines_and_rotation_identity(self):
        logs = self.root / "rotation"
        logs.mkdir()
        begin = b"123.45 INFO [node] [topics: /rosout] "
        first = begin + b"[LocalSparseSCPPlanner] plan 2 started reason=test\n"
        timing = begin + b"[PLAN_BLOCKED] reason=execution_response_blocked\n"
        (logs / "rosout.log.1").write_bytes(first + begin + b"unrelated\n")
        (logs / "rosout.log").write_bytes(timing)
        (self.root / "latest").symlink_to(logs, target_is_directory=True)
        dest = self.root / "retained"
        self.assertEqual(
            archive.raw_ros(dest, self.root), dict(files=2, selected_lines=2)
        )
        self.assertEqual(
            sorted(dest.read_bytes().splitlines()),
            sorted((first + timing).splitlines()),
        )


if __name__ == "__main__":
    unittest.main()
