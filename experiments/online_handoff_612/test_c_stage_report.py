import copy
import tempfile
import unittest
from pathlib import Path

from c_stage_report import controls, margin_dominates, registered, save


class CStageTests(unittest.TestCase):
    def test_decide_margin_only_from_registered_complete_exposure(self):
        counted = dict(
            g2_speed_envelope_applied=True,
            by_terminal_review={
                "dynamic_margin/braking": 9,
                "occupied/hard": 3,
                "unresolved/x": 2,
                "signed": 50,
            },
        )
        self.assertIsNone(margin_dominates([counted])["margin_is_principal"])
        self.assertTrue(margin_dominates([counted] * 3)["margin_is_principal"])
        unknown = copy.deepcopy(counted)
        unknown["by_terminal_review"]["unresolved/x"] = 12
        self.assertIsNone(margin_dominates([unknown] * 3)["margin_is_principal"])
        empty = dict(g2_speed_envelope_applied=True, by_terminal_review={"signed": 99})
        self.assertIsNone(margin_dominates([empty] * 3)["margin_is_principal"])

    def test_c5_motion_respects_missing_data_bounds_and_control_range(self):
        original = dict(
            group="B4",
            case="014",
            scene="baseline",
            kind="main",
            m1=0.4,
            m2_sim_s=15.0,
            m2_lower_sim_s=15.0,
            m2_upper_sim_s=15.0,
        )
        candidate = dict(
            original,
            group="C5",
            m1=0.4,
            m2_sim_s=12.0,
            m2_lower_sim_s=12.0,
            m2_upper_sim_s=16.0,
        )
        observed = controls([original] * 3 + [candidate] * 3)["C5_contrasts"]["B4"]
        self.assertTrue(observed["m1"]["meets_direction"])
        self.assertFalse(observed["m1"]["median_beyond_control_range"])
        self.assertIsNone(observed["m2_sim_s"]["meets_direction"])
        self.assertIsNone(observed["m2_sim_s"]["effective_improvement_given_evidence"])
        candidate["m2_upper_sim_s"] = 12.0
        self.assertTrue(
            controls([original] * 3 + [candidate] * 3)["C5_contrasts"]["B4"][
                "m2_sim_s"
            ]["meets_direction"]
        )
        self.assertIsNone(
            controls([original] * 3 + [candidate] * 2)["C5_contrasts"]["B4"]["m1"][
                "meets_direction"
            ]
        )

    def test_unarmed_missing_and_duplicate_cannot_enter_contrast(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row = dict(
                stage="b",
                group="B4",
                scene="baseline",
                kind="main",
                case="014",
                repeat=1,
                seed=2,
            )
            for stage in ("b", "c5"):
                (root / stage / "attempts").mkdir(parents=True)
                save(
                    root / stage / "preregistration.json",
                    {"rows": [row] if stage == "b" else []},
                )
            failed = dict(
                tag="old",
                valid=False,
                armed=False,
                reason="missed before arm",
                registered=row,
            )
            official = dict(
                tag="replacement",
                valid=True,
                armed=True,
                archive_sha256="digest",
                registered=row,
            )
            history = root / "b/attempts/test.json"
            save(history, [failed, official])
            rows, rejects = registered(root)
            self.assertEqual([r["accepted"]["tag"] for r in rows], ["replacement"])
            self.assertEqual([r["tag"] for r in rejects], ["old"])
            save(history, [failed, official, dict(official, tag="duplicate")])
            with self.assertRaises(ValueError):
                registered(root)


if __name__ == "__main__":
    unittest.main()
