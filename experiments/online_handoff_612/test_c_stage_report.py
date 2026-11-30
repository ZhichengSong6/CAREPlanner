import copy
import tempfile
import unittest
from pathlib import Path

from c_stage_report import cohort_gates, controls, margin_dominates, registered, save
from freeze_c5_selection import freeze, selection
from c_group_diagnostics import diagnostics, margin_blockers, measured_motion


class CStageTests(unittest.TestCase):
    def test_group_wait_and_queue_preserve_their_distinct_denominators(self):
        import csv

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "c3").mkdir()
            (out / "c4").mkdir()
            one = dict(
                group="C5",
                kind="main",
                case="014",
                scene="baseline",
                received=True,
                tag="run1",
                repeat=1,
                seed=7,
                hold_gcdf_review_sim_s=0.4,
            )
            two = dict(one, received=False, tag=None, repeat=2)
            two.pop("hold_gcdf_review_sim_s")
            save(
                out / "c3/run1.json",
                {
                    "queue": {
                        "final": {
                            "distribution": {
                                "wait_sim_ms": {
                                    "n": 0,
                                    "p50": None,
                                    "p90": None,
                                    "p99": None,
                                    "max": None,
                                }
                            }
                        }
                    }
                },
            )
            save(
                out / "c4/run1.json",
                dict(
                    terminal_reviews=3,
                    solved_plan_ids=2,
                    by_terminal_review={"signed": 2, "unresolved/missing": 1},
                    by_solved_plan_last_terminal={"signed": 2},
                ),
            )
            diagnostics(out, [one, two])
            with (out / "hold_by_group.csv").open() as f:
                wait = next(
                    r
                    for r in csv.DictReader(f)
                    if r["measure"] == "hold_gcdf_review_sim_s"
                )
            self.assertEqual(
                (wait["registered"], wait["n"], wait["median"]), ("2", "1", "0.4")
            )
            with (out / "gcdf_queue_dual_clock.csv").open() as f:
                q = next(csv.DictReader(f))
                self.assertEqual((q["n"], q["p50"]), ("0", ""))
            with (out / "postsolve_outcomes.csv").open() as f:
                outcomes = {r["unit"]: r["denominator"] for r in csv.DictReader(f)}
            self.assertEqual(
                outcomes, {"native_terminal": "3", "last_terminal_per_solved": "2"}
            )

    def test_speed_bins_keep_missing_held_data_and_inclusive_threshold(self):
        ticks = [
            dict(
                start_ros_ns=t * 10000000,
                end_ros_ns=(t + 1) * 10000000,
                peak_measured_rad_s=v,
            )
            for t, v in enumerate((".01", ".011", "", 0))
        ]
        observed = measured_motion(ticks, 0, 40000000)
        self.assertEqual(observed["M2_near_static_bounds_ros_s"], [0.02, 0.03])
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            measured_motion(ticks[1:], 0, 40000000)

    def test_repeated_margin_blocker_has_its_own_denominator_and_distance_bounds(self):
        w = dict(
            blocker="unknown",
            blocker_cell="17,19,14",
            unified_link="link4",
            unified_distance_lower_m=".040",
            unified_planning_reserve_m=".043",
            unified_predicted_min_m=".004",
        )
        m = {
            "class": "dynamic_margin/unified_monitor_infeasible",
            "at_ros_ns": 2_000_000_000,
            "plan": 3,
            "witness": w,
        }
        other = dict(m, witness=dict(w, blocker_cell="18,19,14"))
        repeated = dict(
            m, at_ros_ns=4_000_000_000, witness=dict(w, unified_distance_lower_m=".042")
        )
        a, b = list(
            margin_blockers(
                dict(
                    armed_bounds_ros_ns=[1_000_000_000, 6_000_000_000],
                    terminal_records=[
                        m,
                        dict(m, **{"class": "signed"}),
                        other,
                        repeated,
                    ],
                )
            )
        )
        self.assertEqual(
            (
                a["terminals"],
                a["known_plan_ids"],
                a["confirmed_margin_terminals"],
                b["terminals"],
            ),
            (2, 1, 3, 1),
        )
        self.assertEqual(
            (a["first_sim_s"], a["last_sim_s"], a["distance_lower_median_mm"]),
            (1, 3, 41),
        )
        self.assertEqual((a["tracking"], a["braking"]), (0, 2))

    def test_freeze_only_actual_b5_main_repeats_for_c5(self):
        rows = [
            dict(
                spec=dict(
                    group="B5", case="014", kind="main", scene="baseline", repeat=i
                ),
                accepted=dict(tag="b5" + str(i)),
            )
            for i in (1, 2, 3)
        ]
        self.assertIsNone(selection(rows, {"margin_is_principal": None}))
        decision = dict(margin_is_principal=False, comparable=True, scored_windows=3)
        _, flags = selection(rows, decision)
        self.assertEqual(
            flags,
            {
                "CARE_REQUEST_INVARIANT": "true",
                "CARE_GCDF_REVIEW_PRIORITY": "true",
                "CARE_SOLVER_MARGIN_CONSISTENT": "false",
            },
        )
        with self.assertRaises(ValueError):
            selection(rows[:-1], decision)
        rows[0]["spec"]["scene"] = "height_clutter"
        with self.assertRaises(ValueError):
            selection(rows, decision)

    def test_frozen_selection_does_not_rewrite_measurement_or_build_history(self):
        import json

        rows = [
            dict(
                spec=dict(
                    group="B5", case="014", kind="main", scene="baseline", repeat=i
                ),
                accepted=dict(tag="b5" + str(i), archive_sha256="raw-" + str(i)),
            )
            for i in (1, 2, 3)
        ]
        gate = dict(margin_is_principal=True, comparable=True, scored_windows=3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "round11"
            model = root.parent / "612_round9/i1/g2_measured_brake_envelope.json"
            native = root / "b/build/G2_H1_cap_C/native.json"
            for p in [model, native, root / "c5/preregistration.json"] + [
                root / "c/c4" / (r["accepted"]["tag"] + ".json") for r in rows
            ]:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("{}")
            self.assertIsNone(freeze(root, rows, dict(margin_is_principal=None)))
            receipt = freeze(root, rows, gate)
            first = receipt.read_bytes()
            self.assertEqual(len(json.loads(first)["source_windows"]), 3)
            native.write_text('{"updated_build": true}')
            self.assertEqual(freeze(root, rows, gate).read_bytes(), first)
            (root / "c/c4/b51.json").write_text('{"different_evidence":true}')
            with self.assertRaisesRegex(ValueError, "source_windows"):
                freeze(root, rows, gate)

    def test_obstacle_liveness_has_no_paired_empty_gcdf_gate(self):
        main = dict(
            stage="c5",
            group="C5",
            kind="main",
            scene="baseline",
            tag="empty",
            received=True,
            q1_pass=True,
            q2_pass=None,
            q3_pass=True,
        )
        box = dict(
            main,
            kind="liveness",
            scene="height_clutter",
            tag="box",
            q2_pass=False,
            q3_pass=False,
        )
        pending = dict(main, received=False, tag=None)
        r = cohort_gates([main, box, pending])
        self.assertEqual(r["Q3_C5_empty_paired_B4"]["passed"], 1)
        self.assertEqual(
            (
                r["Q3_C5_empty_paired_B4"]["failed"],
                r["Q3_C5_empty_paired_B4"]["pending"],
            ),
            (0, 1),
        )
        self.assertIsNone(r["Q3_C5_empty_paired_B4"]["all_pass"])
        self.assertIs(r["Q2_C5_all"]["all_pass"], False)
        self.assertEqual(r["Q2_C5_all"]["failed_tags"], ["box"])
        self.assertEqual(r["Q2_C5_all"]["unqualified_received"], 1)
        self.assertIsNone(r["Q1_B_controls"]["all_pass"])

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
