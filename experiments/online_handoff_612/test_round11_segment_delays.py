import unittest

from round11_dual_clock import ClockPairs
from round11_segment_delays import join


class SegmentDelays(unittest.TestCase):
    def test_wall_and_sim_causality_and_owner(self):
        clock = ClockPairs(
            [dict(clock_ns=i, monotonic_ns=i * 2) for i in range(10, 151, 10)]
        )

        def submit(raw, step, prev, ns):
            return dict(
                event="submitted",
                ros_ns=ns,
                raw_ns=raw,
                segment=step,
                predecessor_ns=prev,
                token="tau",
                path_id="p",
                prefix_s=40e-9,
            )

        def commit(raw, step, owner):
            return dict(
                event="committed",
                raw_ns=raw,
                segment=step,
                execution_ns=owner,
                token="tau",
                path_id="p",
            )

        events = [
            submit(12, 0, 0, 12),
            commit(12, 0, 40),
            submit(50, 1, 40, 50),
            commit(50, 1, 70),
        ]
        offers = [
            (14, dict(raw_candidate_stamp_ns="12", admission_stage="gcdf")),
            (51, dict(raw_candidate_stamp_ns="50", admission_stage="gcdf")),
        ]
        decisions = [
            (
                40,
                dict(
                    raw_candidate_stamp_ns="12",
                    execution_stamp_ns="40",
                    committed="1",
                    result="safe",
                ),
            ),
            (
                70,
                dict(
                    raw_candidate_stamp_ns="50",
                    execution_stamp_ns="70",
                    committed="1",
                    result="safe",
                ),
            ),
        ]
        tracks = [
            (
                43,
                dict(
                    execution_state="EXECUTING",
                    source="active_trajectory",
                    execution_stamp_ns="40",
                    sample_ros_ns=41,
                    phase_s=0,
                ),
            )
        ]
        owners = [
            dict(execution_stamp_ns=40, received_ns=42, first_nonzero_command_ns=44),
            dict(execution_stamp_ns=70, received_ns=77, first_nonzero_command_ns=80),
        ]
        r = join(events, offers, decisions, tracks, owners, clock)[1]
        self.assertFalse(r["missing"])
        self.assertAlmostEqual(r["request_to_motion"]["sim_ms"], 30e-6)
        self.assertAlmostEqual(r["request_to_motion"]["wall_ms"], 60e-6)
        self.assertAlmostEqual(r["brake_slack"]["tracker_received"]["sim_ms"], 4e-6)
        decisions.append(
            (
                73,
                dict(
                    raw_candidate_stamp_ns="50",
                    execution_stamp_ns="0",
                    committed="0",
                    result="rejected",
                ),
            )
        )
        r = join(events, offers, decisions, tracks, owners, clock)[1]
        self.assertTrue(r["inconsistent_review_receipts"])
        self.assertEqual(
            r["missing"], ["review_reply", "tracker_received", "first_applied_nonzero"]
        )


if __name__ == "__main__":
    unittest.main()
