import unittest

from c5r_score import compare_owners


class RepairedCohortTest(unittest.TestCase):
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
