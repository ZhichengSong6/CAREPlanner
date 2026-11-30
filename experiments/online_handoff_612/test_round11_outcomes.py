import unittest

from round11_outcomes import decision, ground_pairs


class GroundOutcomes(unittest.TestCase):
    def counts(self, values):
        return {
            k: dict(complete=True, success=v)
            for k, v in zip(("B0", "B0s", "B1", "B2", "B3", "B4", "B5", "B6"), values)
        }

    def test_direction_and_same_ground_contrasts(self):
        c = self.counts([3, 2, 1, 0, 2, 3, 1, 1])
        self.assertEqual(decision(c)["paired_ground_evidence"], "both_directions")
        self.assertEqual(decision(c)["same_ground_off_rate_crossings"], [["B4", "B5"]])
        c["B1"]["complete"] = False
        self.assertEqual(decision(c)["paired_ground_evidence"], "pending")
        self.assertIsNone(decision(c)["primary_cause_by_registered_criterion"])

    def test_a_complete_negative_direction_rules_out_the_joint_hypothesis(self):
        c = self.counts([0, 0, 0, 0, 0, 0, 0, 0])
        for g in ("B0", "B0s", "B1"):
            c[g]["complete"] = False
        result = decision(c)
        self.assertIs(result["primary_cause_by_registered_criterion"], False)
        self.assertIsNone(result["phase_e_direction"])
        self.assertIsNone(result["phase_e_baseline_failed_both_seeds"])
        self.assertEqual(result["matched_current_outcomes"], dict(ground_off=0, ground_on=0))

    def test_historical_nonreplication_is_distinct_from_a_ground_effect(self):
        c = self.counts([1, 0, 1, 0, 0, 0, 0, 0])
        self.assertTrue(decision(c)["phase_e_baseline_failed_both_seeds"])
        self.assertEqual(decision(c)["paired_ground_evidence"], "neither_direction")

    def test_only_matched_seed_and_repeat_contribute_to_ground_effect(self):
        row = dict(
            kind="main",
            case="014",
            scene="baseline",
            status="scored",
            seed=2,
            repeat=1,
            tag="source",
            group="B2",
            strict=False,
            final_position_m=0.28,
            M2_near_static_sim_s=33.0,
            M2_hold_sim_s=27.0,
        )
        active = dict(
            row, tag="with ground", group="B3", strict=True, final_position_m=0.01
        )
        out = ground_pairs(
            [row, dict(row, repeat=2), active, dict(active, seed=55, repeat=2)]
        )
        self.assertEqual(out["611"]["paired"], 1)
        self.assertEqual(out["611"]["on_success"], 1)
        self.assertFalse(out["611"]["complete"])
        self.assertAlmostEqual(
            out["611"]["pairs"][0]["final_position_m_on_minus_off"], -0.27
        )


if __name__ == "__main__":
    unittest.main()
