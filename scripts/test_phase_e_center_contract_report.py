#!/usr/bin/env python3
"""Check the physical voxel bound and the provenance of archived run summaries."""

import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from report_center_contract import penetration_depth, summarize


class CenterContract(unittest.TestCase):
    def test_physical_bound_is_tight_on_body_diagonal(self):
        half = 0.025
        for distance in (0, 0.002, 0.015, 0.025, math.sqrt(3) * half, 0.060):
            diagonal = distance / math.sqrt(3)
            self.assertAlmostEqual(
                penetration_depth(2 * half, distance), max(half - diagonal, 0)
            )
        for invalid in (-0.01, math.nan, math.inf):
            with self.assertRaises(ValueError):
                penetration_depth(2 * half, invalid)

    def test_minimum_comes_from_applied_in_window_native_receipts(self):
        with tempfile.TemporaryDirectory() as temp:
            trial = Path(temp)
            runtime = trial / "baseline/fixed/runtime"
            runtime.mkdir(parents=True)
            runs = trial / "baseline/runs"
            runs.mkdir()
            (runtime / "tracking_speed_envelope.json").write_text("{}")
            archive = runtime / "result_live_sample.zip"
            with ZipFile(archive, "w") as z:
                z.writestr(
                    "run/goal_stop_status.json",
                    json.dumps(
                        {"benchmark_window": {"start_ros_ns": 100, "end_ros_ns": 200}}
                    ),
                )
                z.writestr(
                    "run/tracker_summary.csv",
                    "%time,data\n99,speed_margin_min_m=0.00001\n150,speed_margin_min_m=0.00217\n",
                )
                z.writestr(
                    "run/candidate_vbc_summary.csv",
                    "WARNING: pending messages\n160,speed_margin_min_m=0.003\n",
                )
                z.writestr("run/execution_vbc_summary.csv", "%time,data\n")
            (runs / "sample.json").write_text(
                json.dumps(
                    {
                        "status": "COMPLETE",
                        "result": {
                            "archive_sha256": hashlib.sha256(
                                archive.read_bytes()
                            ).hexdigest()
                        },
                        "actual_environment": {
                            "CARE_TRACKING_SAFETY_MARGIN": "true",
                            "CARE_SPEED_SCHEDULED_MARGIN": "true",
                        },
                    }
                )
            )
            result = summarize(trial, "sample")
            self.assertEqual(
                result["window_receipt_counts"]["execution_vbc_summary"], 0
            )
            self.assertEqual(result["min_r_m"], 0.00217)
            self.assertEqual(result["per_node_min_r_m"]["candidate_vbc_summary"], 0.003)


if __name__ == "__main__":
    unittest.main()
