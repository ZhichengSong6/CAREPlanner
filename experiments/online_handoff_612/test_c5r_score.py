import json
from pathlib import Path
import tempfile
import unittest

from c5r_score import compare_owners, sum_progression, sum_replays


class RepairedCohortTest(unittest.TestCase):
    def test_only_observed_plans_and_physical_hold_bins_enter_totals(self):
        value = dict(
            counts={"no_raw_plan_count": 5},
            no_raw_reason_counts={
                "ladder_after/solver_max iterations reached": 1,
                "last_returned_QP/max iterations reached": 2,
                "native_ladder_superseded_running_plan": 2,
            },
            held_sim_s_by_cause={"solving": 0.62, "named_state": 1.25},
            named_stage_held_sim_s={},
            held_while_solving_sim_s_by_plan_outcome={
                "ladder_after/solver_max iterations reached": 0.17,
                "native_ladder_superseded_running_plan": 0.45,
            },
        )
        self.assertEqual(sum_progression([{}]), {"observed_windows": 0})
        obs = sum_progression(
            [{"native_progression": value}, {}, {"native_progression": value}]
        )
        self.assertEqual(obs["observed_windows"], 2)
        self.assertEqual(obs["no_raw_last_qp_iteration_limit"], 6)
        self.assertEqual(obs["held_sim_s_solving_no_raw_last_qp_iteration_limit"], 0.34)

    def test_replay_requires_named_window_and_keeps_missing_wire_out_of_pass_and_fail(
        self,
    ):
        with tempfile.TemporaryDirectory() as td:
            directory = Path(td)
            folder = directory / "c/c4_sample_comparison"
            folder.mkdir(parents=True)
            self.assertIsNone(sum_replays(directory, [{"tag": "x"}])["counts"])
            evidence = {
                "tag": "x",
                "records": [{}, {}],
                "counts": {"refused": 2, "raw/path_stop_clearance": 1},
            }
            (folder / "x.json").write_text(json.dumps(evidence))
            observed = sum_replays(directory, [{"tag": "x"}, {"tag": "y"}])
            self.assertEqual(observed["tags"], ["x"])
            self.assertEqual(
                sum(
                    n
                    for name, n in observed["counts"].items()
                    if name.startswith("raw/")
                ),
                1,
            )
            evidence["records"] = []
            (folder / "x.json").write_text(json.dumps(evidence))
            with self.assertRaises(ValueError):
                sum_replays(directory, [{"tag": "x"}])

    def test_absence_of_rows_is_unconfirmed_and_wrong_binary_is_reported(self):
        run = dict(scene="baseline", repeat=1, seed=11)
        start = compare_owners(run, run, {}, "repaired")
        self.assertIsNone(start["native_interval_model_verified"])
        self.assertIsNone(start["actual_solver_hash_verified"])
        source = dict(
            processes={
                "solver": {"owners": {"/planner": {"executable_sha256": "old"}}}
            },
            margin_events={
                "events": [
                    dict(cap_mps=".03", rows="420", speed_support="segment_constant")
                ]
            },
        )
        result = compare_owners(run, run, source, "repaired")
        self.assertFalse(result["native_interval_model_verified"])
        self.assertFalse(result["actual_solver_hash_verified"])
        source["processes"]["solver"]["owners"]["/planner"]["executable_sha256"] = (
            "repaired"
        )
        source["margin_events"]["events"] = [
            dict(cap_mps=".03", rows="686", speed_support="interval_joint_max")
        ]
        result = compare_owners(run, run, source, "repaired")
        self.assertTrue(result["native_interval_model_verified"])
        self.assertTrue(result["actual_solver_hash_verified"])
