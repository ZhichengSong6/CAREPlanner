import unittest
from c_audit_admission_expiry import assess


class SigningClockEvidenceTests(unittest.TestCase):
    def test_post_signing_witness_and_inconclusive_late_record(self):
        def record(seq, token):
            return dict(
                session="s",
                receiver_boot_id="b",
                payload_sha256="abcdef",
                sequence=str(seq),
                raw_candidate_stamp_ns=str(seq * 10),
                admission_stage="terminal",
                result="safe",
                committed="1",
                lease_issued_ros_ns="10",
                lease_deadline_ros_ns="100",
                execution_stamp_ns=str(token),
            )

        outcomes = [
            (101, record(i + 1, token)) for i, token in enumerate((71, 72, 73, 100))
        ]
        tracker = [
            (
                90,
                dict(
                    sample_ros_ns="90",
                    execution_stamp_ns="72",
                    source="active_trajectory",
                ),
            )
        ]
        r = assess(outcomes, tracker, {71: 88, 73: 111}, 0, 110)
        self.assertEqual(r["signed_tokens_in_window"], 4)
        for name in (
            "publisher_postcommit_before_expiry",
            "tracker_active_before_expiry",
            "actual_signing_not_bracketed_before_expiry",
            "signed_token_at_or_after_expiry",
        ):
            self.assertEqual(r["signed_by_class"][name], 1)

    def test_zero_exposure_preserves_denominator(self):
        self.assertEqual(assess([], [], {}, 0, 10)["signed_tokens_in_window"], 0)


if __name__ == "__main__":
    unittest.main()
