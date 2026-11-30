import unittest

from round11_review_metrics import project_delays


class ReviewDelaysTest(unittest.TestCase):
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
