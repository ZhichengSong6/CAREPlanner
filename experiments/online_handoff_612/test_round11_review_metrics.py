import unittest

from round11_review_metrics import diagnosed, matched_proof, project_delays


class ReviewDelaysTest(unittest.TestCase):
    def test_real_b6_execution_h_failure_and_same_signed_map(self):
        native = dict(unified_check="monitor_infeasible", unified_distance_lower_m=".068758665266",
                      unified_predicted_min_m=".0043799167567", unified_h_m=".005",
                      unified_planning_reserve_m=".077879526675", native_state_subcondition="measured_frame_check",
                      native_joint_stamp_ns="16776000000", map_stamp_ns="16784000000", blocker_cell="18,21,17")
        self.assertEqual(diagnosed(native, native, True), "stop_sweep_below_h")
        curve = dict(native, audited_trajectory_stamp_ns="16768000000", safety_gate="monitor_infeasible")
        self.assertEqual(diagnosed(curve, matched_proof(curve, {"16768000000":[native]})), "stop_sweep_below_h")
        self.assertIsNone(diagnosed(curve, matched_proof(curve, {"16768000000":[dict(native, map_stamp_ns="9")]})))
        smaller = dict(native, unified_check="tracking_clearance")
        self.assertEqual(diagnosed(smaller, smaller, True), "tracking_clearance_below_required")
        stale = dict(native, unified_check="state_evidence", native_state_subcondition="joint_state_future")
        self.assertEqual(diagnosed(stale, stale, True), "joint_state_future")

    def test_interleaved_stdout_does_not_create_a_partial_tracker_owner(self):
        from score_start_motion import ACCEPT

        prefix = "[INFO] [1796020820.167982444, 51.535000000]: [TrajectoryExecutionManager] "
        initial = "accepted committed trajectory seq=71 execution_stamp_ns="
        interrupted = prefix + initial + "51527[WARN] [1796020825.311345001, 56.394000000]: hold"
        full = prefix + initial + "51527000000 duration=0.45 s points=9"
        self.assertEqual(ACCEPT.findall(interrupted), [])
        self.assertEqual(ACCEPT.findall(full), [("51.535000000", "51527000000")])

    def test_native_owner_identity_or_window_censor(self):
        pair = dict(raw=1, audit=2, seq=3, gate="vbc", ros_ns=10,
                    wait_wall_s=1.2, next_plan=12, outcome="actual_plan")
        fail = dict(raw="1", audit="2", seq="3", event="F1_FINAL_FAILURE", ros_ns="8")
        result = project_delays(
            dict(actual_starts=[dict(plan=12, ros_ns=1008)],
                 final_failures=[pair, dict(pair, seq=4, next_plan=None, outcome="censored_window")]),
            [fail], 0, 2000,
        )
        self.assertEqual(result["within_2_sim_s"], 1)
        self.assertAlmostEqual(result["rows"][0]["elapsed_sim_s"], 0.000001)
        self.assertEqual(result["rows"][1]["completion"], "open_at_window_end")


if __name__ == "__main__":
    unittest.main()
