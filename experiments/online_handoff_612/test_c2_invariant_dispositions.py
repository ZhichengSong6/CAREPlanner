import unittest

from c2_invariant_dispositions import correlate, latch_bounds
from c2_followup_outcomes import joined_dispositions


class RequestDispositionTest(unittest.TestCase):
    def test_ambiguous_shared_callback_retains_order_and_does_not_claim_sender(self):
        def event(t, seq, name, busy="False"):
            return dict(ros_ns=t, seq=str(seq), event=name, processing=busy)

        before = dict(
            ros_ns=9, request_reason="repair_failed_candidate_hold", plan="3", epoch="1"
        )
        callbacks = [
            dict(
                ros_ns=t,
                requested="0",
                running="0",
                reason=before["request_reason"],
                plan_seq="3",
                mode_epoch="1",
            )
            for t in (9, 10, 13)
        ]
        records = correlate(
            [
                event(5, 1, "requested_before_deadline"),
                event(10, 2, "violated_and_requested"),
                event(16, 3, "state", "True"),
            ],
            [before],
            callbacks,
            [dict(ros_ns=18, plan=4)],
            6,
            22,
        )
        self.assertEqual(len(records), 1)
        row = records[0]
        self.assertEqual(row["event"]["send_rank"], 2)
        self.assertIsNone(row["callback_sender_verified"])
        self.assertEqual(
            [r["ros_ns"] for r in row["shared_callbacks_in_following_100ms"]], [10, 13]
        )
        self.assertFalse(row["first_callback_kept_queued"])
        self.assertTrue(row["native_start_within_100ms"])
        self.assertTrue(row["observed_processing_within_100ms"])
        self.assertTrue(row["first_callback_same_native_pre_send_block"])
        row["next_native_plan_start"]["reason"] = "replacement_retry"
        joined = joined_dispositions(
            {"tag": "test", "records": [row]},
            {
                "tag": "test",
                "plan_results": {
                    "4": {
                        "class_of_last_terminal": "signed",
                        "raw_stamps": [19],
                        "solved_ros_ns": 18,
                    }
                },
            },
        )[0]
        self.assertEqual(joined["eventual_outcome"], "signed")
        self.assertEqual(joined["first_plan_trigger"], "replacement_retry")
        self.assertIsNone(joined["owns_next_plan"])

    def test_last_disposition_is_not_extrapolated_as_a_proven_continuous_block(self):
        sample = dict(ros_ns=10, request_reason="replan_exhausted", plan="3", epoch="1")
        tick = dict(
            cause="ready_without_request",
            near_static_hold="True",
            start_ros_ns="10",
            end_ros_ns="20",
            measurement_ros_ns="14",
        )
        old = [
            dict(
                ros_ns=9,
                requested="0",
                reason="replan_exhausted",
                plan_seq="3",
                mode_epoch="1",
            )
        ]
        result = latch_bounds([tick], [sample], old)
        self.assertEqual(result["original_ready_ns"], 10)
        self.assertNotIn("bins_containing_direct_refusal_ns", result)
        now = dict(old[0], ros_ns=13)
        self.assertEqual(
            latch_bounds([tick], [sample], [now])["bins_containing_direct_refusal_ns"],
            10,
        )
