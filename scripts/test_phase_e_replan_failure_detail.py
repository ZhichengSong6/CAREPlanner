import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/egocentric_arm_planner/scripts"))
from replan_failure_detail import failure_detail


class FailureDetail(unittest.TestCase):
    def test_signed_age_and_state_owner(self):
        for reason, key, owner in (("snapshot_stale", "snapshot_age_s", "wrist_snapshot"),
                                   ("measured_state_stale", "measured_age_s", "joint_state")):
            for age, suffix in ((-.003, "future"), (.19, "too_old"), (None, "age_unavailable")):
                with self.subTest(reason=reason, age=age):
                    diag = {"wrist_evidence": {"reason": reason, key: age}}
                    self.assertEqual(failure_detail("state_evidence", diag, ""), owner + "_" + suffix)

    def test_provider_and_invalid_snapshot(self):
        for reason in ("snapshot_service_error", "snapshot_invalid"):
            diag = {"wrist_evidence": {"reason": reason}}
            self.assertEqual(failure_detail("state_evidence", diag, ""), "wrist_" + reason)

    def test_producing_gate(self):
        self.assertEqual(failure_detail("state_evidence", {"failure_kind": "unified_state_evidence_unavailable",
                         "native_state_subcondition": "grid_future"}, "selector"), "grid_future")
        self.assertEqual(failure_detail("vbc", {"failure_kind": "unified_tracking_clearance"}, ""),
                         "unified_tracking_clearance")
        self.assertEqual(failure_detail("start_continuity", {}, "tracker_stopping_before_commit"),
                         "tracker_stopping_before_commit")


if __name__ == "__main__":
    unittest.main()
