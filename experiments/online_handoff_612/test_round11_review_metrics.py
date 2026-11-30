import unittest
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

from audit_final_failure_recovery import markers, native_recovery_wall_seconds
from round11_review_metrics import diagnosed, matched_proof, project_delays, visibility_rejection


class ReviewDelaysTest(unittest.TestCase):
    def test_legacy_native_vbc_rejection_is_bound_to_the_exact_review_and_deadline(self):
        w = dict(sweeping_link="link4", point=[0.1, 0., 0.7], sweep_s=0.,
                 latest_see_s=-.3, nominally_visible=False, see_eval_k=-1, see_s=None)
        p = dict(trajectory_stamp_ns="17820000000", bundle_seq=19, required_margin_s=.3, violations=[w])
        def record(packet):
            return dict(safety_gate="vbc", result="unsafe", audited_trajectory_stamp_ns="17820000000",
                        vbc_evidence=json.dumps(packet))
        a = record(p)
        self.assertEqual(visibility_rejection(a)["condition"], "vbc_no_observation_before_swept_body_deadline")
        self.assertIsNone(visibility_rejection(dict(a, safety_gate="state_evidence")))
        self.assertIsNone(visibility_rejection(dict(a, audited_trajectory_stamp_ns="2")))
        self.assertIsNone(visibility_rejection(record(dict(p, violations=[dict(w, latest_see_s=.2)]))))
        late = record(dict(p, violations=[dict(w, see_s=.1, see_eval_k=2, nominally_visible=True)]))
        self.assertEqual(visibility_rejection(late)["condition"], "vbc_observation_later_than_swept_body_deadline")
        self.assertEqual(diagnosed(dict(safety_gate="vbc_protocol", vbc_protocol_reason="geometric_restore_path_counterexample"), {}),
                         "geometric_restore_path_counterexample")

    def test_real_sim_clock_resolution_retains_its_own_72ms_and_host_duration(self):
        failure = ("[F1_FINAL_FAILURE] wall_ns=1796020931126227660 ros_ns=18243000000 "
                   "raw=18199000000 audit=18221000000 seq=1 recovery=request_plan")
        resolution = ("[F1_FINAL_RESOLVED] wall_ns=1796020931195696453 ros_ns=18315000000 "
                      "raw=18199000000 audit=18221000000 seq=1 outcome=actual_plan "
                      "elapsed_sim_s=0.072 next_plan=2 terminal_reason=none")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(root / "native.zip", "w") as f:
                f.writestr("logs/controlled.log", failure + "\n" + resolution)
            with ZipFile(root / "native.zip") as f:
                a, b = markers(root, "example", f, dict(start_wall_unix_s=1796020931.))
        self.assertEqual(b["event"], "F1_FINAL_RESOLVED")
        self.assertAlmostEqual(native_recovery_wall_seconds(a, b), .069468793)
        pair = dict(raw=18199000000, audit=18221000000, seq=1, gate="monitor_infeasible",
                    ros_ns=18243000000, wait_wall_s=native_recovery_wall_seconds(a,b),
                    next_plan=2, outcome="actual_plan")
        result = project_delays(dict(actual_starts=[dict(plan=2, ros_ns=18315000000)],
                                     final_failures=[pair]), [a,b], 18_000_000_000, 78_000_000_000)
        self.assertEqual(result["within_2_sim_s"], 1)
        self.assertAlmostEqual(result["rows"][0]["elapsed_sim_s"], .072)
        self.assertAlmostEqual(result["rows"][0]["elapsed_wall_s"], .069468793)
        self.assertEqual(native_recovery_wall_seconds(None, {"elapsed_wall_s":"0.13"}), .13)
        recovered = project_delays(
            dict(actual_starts=[], final_failures=[]),
            [a, b, dict(event="F1_PLAN_STARTED", plan="2", ros_ns="18315000000")],
            18_000_000_000, 78_000_000_000, [pair],
        )
        self.assertEqual(recovered["within_2_sim_s"], 1)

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
        self.assertEqual(result["right_censored_before_2_sim_s"], 1)


if __name__ == "__main__":
    unittest.main()
