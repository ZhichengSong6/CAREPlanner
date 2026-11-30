import unittest
from c4_rejection_causes import classify, summarize


class CausesTest(unittest.TestCase):
    def test_distinguish_stop_floor_and_old_map(self):
        v = dict(
            audited_trajectory_stamp_ns="101",
            map_stamp_ns="90",
            blocker_cell="1,2,3",
            unified_envelope_sha256="sha",
            unified_check="monitor_infeasible",
            failure_kind="unified_monitor_infeasible",
            safety_gate="monitor_infeasible",
            result="unsafe",
        )
        w = dict(
            v,
            trajectory_stamp_ns="101",
            unified_link="link3",
            blocker="unknown",
            unified_distance_lower_m=".037",
            unified_predicted_min_m=".004",
            unified_planning_reserve_m=".04",
            unified_h_m=".005",
        )
        self.assertTrue(classify(v, {"101": [w]})[0].startswith("dynamic_margin/"))
        self.assertTrue(
            classify(v, {"101": [dict(w, map_stamp_ns="80")]})[0].startswith(
                "unresolved_margin/"
            )
        )
        self.assertTrue(
            classify(v, {"101": [dict(w, unified_distance_lower_m=".003")]})[
                0
            ].startswith("hard_floor")
        )
        self.assertEqual(
            classify(v, {"101": [dict(w, blocker="occupied")]})[0],
            "occupied_floor_or_dynamic_margin",
        )
        self.assertTrue(
            classify(
                dict(v, result="timeout", failure_subcondition="wrist_snapshot_future"),
                {},
            )[0].endswith("wrist_snapshot_future")
        )

    def test_failed_and_retried_one_solve_has_two_reviews(self):
        def row(t, c):
            return dict(plan=2, at_ros_ns=t, **{"class": c})

        out = summarize(
            [row(3, "dynamic_margin/unified_tracking_clearance"), row(4, "signed")],
            {2: 1, 3: 8},
            {2: {100}},
            {},
            1,
            9,
        )
        self.assertEqual(out["terminal_reviews"], 2)
        self.assertEqual(out["denominator_final_review_dynamic_fraction"], [0.5, 0.5])
        self.assertTrue(out["plan_results"][2]["any_dynamic_margin_rejection"])
        self.assertEqual(out["denominator_solved_dynamic_fraction"], [0, 0.5])
        self.assertIsNone(out["certified_q4_solved"])


if __name__ == "__main__":
    unittest.main()
