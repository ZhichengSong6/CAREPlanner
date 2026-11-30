import unittest
from c3_queue_score import totals, paired_hold


class QueueTest(unittest.TestCase):
    def test_dual_clock_and_real_queue(self):
        row = dict(
            seq="17",
            channel="final",
            anchor_stamp_ns="15",
            pairs="42",
            success="1",
            enqueued_ros_ns="100",
            ready_ros_ns="200",
            start_ros_ns="300",
            end_ros_ns="600",
            prepare_wall_ms=".4",
            wait_wall_ms=".8",
            gpu_wall_ms="2",
            queued_before="3",
            queued_at_start="1",
            active_before="1",
        )
        q = totals([row], 1, 1000)
        self.assertEqual(q["final"]["distribution"]["wait_wall_ms"]["p99"], 0.8)
        self.assertEqual(q["final"]["distribution"]["wait_sim_ms"]["p99"], 0.0001)
        self.assertEqual(q["final"]["distribution"]["queued_before"]["max"], 3.0)
        self.assertIsNone(q["view_preview"]["distribution"]["wait_wall_ms"]["p50"])
        self.assertIsNone(paired_hold(None, None)["pass_q3"])
        with self.assertRaises(ValueError):
            totals([row, row], 1, 1000)

    def test_q3_keeps_missing_seconds(self):
        def make(t, invalid):
            return dict(
                exclusive_sim_s={"gcdf_review": t},
                hold_sim_s=10.0,
                final_gcdf_bracketed_stages=3,
                assigned_known_sim_s=10.0 - invalid,
                missing_motion_or_tracker_possible_hold_s=0.02,
            )

        self.assertIsNone(paired_hold(make(1.9, 0.3), make(1.0, 0))["pass_q3"])
        self.assertTrue(paired_hold(make(1.7, 0.1), make(1.0, 0.1))["pass_q3"])
        self.assertFalse(paired_hold(make(4.0, 0.1), make(1.0, 0.1))["pass_q3"])


if __name__ == "__main__":
    unittest.main()
