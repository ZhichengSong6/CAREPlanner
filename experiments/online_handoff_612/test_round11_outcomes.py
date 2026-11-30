import unittest
import csv
from pathlib import Path
import tempfile
from unittest.mock import patch

from round11_outcomes import blocker_heights, configuration_summary, decision, ground_pairs, revised_comparison


class GroundOutcomes(unittest.TestCase):
    def test_revised_window_is_paired_and_preserves_original_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "c5r").mkdir()
            a = dict(kind="main", case="014", scene="baseline", known_ground=False, repeat=1, seed=2,
                     status="retained", group="C5", tag="original", strict=False, final_position_m=.36)
            b = dict(a, group="C5r", tag="revised", final_position_m=.23)
            with patch("round11_outcomes.retained", side_effect=[[a], [b]]):
                revised_comparison(folder)
            self.assertFalse((folder / "registered_windows.csv").exists())
            with (folder / "c5r/paired_with_original.csv").open() as stream:
                row, = csv.DictReader(stream)
            self.assertAlmostEqual(float(row["final_position_m_difference"]), -.13)
            with patch("round11_outcomes.retained", side_effect=[[a], [dict(b, seed=3)]]):
                with self.assertRaises(ValueError):
                    revised_comparison(folder)

    def test_height_distribution_counts_repeated_reviews_but_not_unresolved_map_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            runs = []
            for tag in ("one", "two"):
                runs.append(dict(status="scored", score=str(folder / "metrics.json"), tag=tag, group="B5",
                                 kind="main", case="014", scene="baseline", known_ground=False))
                (folder / (tag + "_review_cells.csv")).write_text(
                    "seq,raw_stamp_ns,audited_stamp_ns,cell_x,cell_y,cell_z,z_m,map_state\n"
                    "1,3,4,18,17,4,0.20,UNKNOWN\n2,5,6,18,17,4,0.20,UNKNOWN\n"
                    "3,7,8,18,17,0,0.00,unresolved_missing_native_map_reply\n"
                )
            blocker_heights(runs, folder)
            with (folder / "blocking_voxel_heights.csv").open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual((float(row["height_m"]), row["review_cell_pairs"], row["unique_cells"],
                              row["windows_with_witness"]), (.2, "4", "1", "2"))

    def test_configuration_table_has_independent_denominators_and_units(self):
        common = dict(group="B5", kind="main", case="014", scene="baseline", known_ground=False)
        test = configuration_summary([
            dict(common, status="scored", strict=False, final_position_m=0.25, M1_prebrake=0.3),
            dict(common, status="retained", strict=True, final_position_m=0.01),
            dict(common, status="pending"),
        ])[0]
        self.assertEqual((test["registered"], test["valid"], test["strict_reaches"]), (3, 2, 1))
        self.assertEqual((test["goal_error_cm_n"], test["goal_error_cm_median"]), (2, 13))
        self.assertEqual((test["M1_pct_n"], test["M1_pct_median"]), (1, 30))
        self.assertIsNone(test["M2_sim_s_median"])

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
