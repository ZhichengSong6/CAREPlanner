import unittest

from round11_review_metrics import project_delays


class ReviewDelaysTest(unittest.TestCase):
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
