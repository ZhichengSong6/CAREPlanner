#!/usr/bin/env python3
"""One native clearance proof may cover several cells and repeat for the same physical owner."""

from pathlib import Path
import sys
import unittest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from actual_f2_stop_sweeps import measured_stop_verdict, owner_interval
from replay_f3_braking_decision import result as native_replay_result
from replay_f2_gate_on_f3 import stationary_owners
from score_tracking_stops import s4_decision
from score_refined_stop_proofs import decisions, group_by_owner, receipt_timing


def receipt(owner, t):
    return (
        f"[STOP_SWEEP_REFINED] execution_stamp_ns={owner} decision_ns={t} grid_seq=10 "
        "tests=2 fk=3 min_proved_gap_m=0.0005 elapsed_wall_s=0.0012 "
        "first_enclosure=unknown link=link4 center= 0.1 0 .70 distance_lower_m=.0157 tracking_margin_m=.016 "
        "stop_t_s=.03 reaction_s=.01 measured_stamp_ns=42 map_stamp_ns=43"
    )


class Tests(unittest.TestCase):
    def test_counterfactual_identical_ros_time_does_not_drop_distinct_physical_callback(
        self,
    ):
        a = receipt(11, 20)
        b = a.replace("0.0012", "0.0017")
        self.assertEqual(len(decisions(a + "\n" + b + "\n" + a)), 2)
        self.assertEqual(
            len(decisions(a + "\n" + b + "\n" + a, canonical_single_writer=True)), 3
        )

    def test_reported_timing_retains_overruns_after_the_last_native_clock_check(self):
        actual = decisions(
            receipt(11, 20) + "\n" + receipt(12, 30).replace("0.0012", "0.00298525")
        )
        t = receipt_timing(actual)
        self.assertEqual(t["native_signed_rows_over_2ms"], 1)
        self.assertEqual(
            t["long_rows"], [dict(owner=12, decision_ns=30, elapsed_wall_s=0.00298525)]
        )
        self.assertIsNone(receipt_timing([])["longest_proof_wall_s"])

    def test_stationary_buffer_stops_distinguish_consecutive_accepted_owners_and_domain(
        self,
    ):
        def event(owner, t, v=0.0, phase=0.0, extra=True, calibrated=True):
            return dict(
                buffer_only_at_failed_cell=extra,
                signed_stop=dict(
                    execution_stamp_ns=owner,
                    decision_ros_ns=t,
                    native_stop_t_s=phase,
                    used_dq=[v] * 7,
                    calibrated_brake=calibrated,
                    link="link4",
                    center_m=[0, 0, 0.7],
                    native_distance_lower_m=0.025,
                    native_margin_m=0.012,
                    stop_response_reserve_m=0.014,
                ),
            )

        rows = [
            event(1, 10),
            event(2, 20, v=1e-8, calibrated=False),
            event(3, 30, v=1.1e-8),
            event(4, 40),
            event(5, 50, phase=0.01),
            event(6, 60, extra=False),
        ]
        x = stationary_owners(rows, list(range(1, 7)))
        self.assertEqual(
            (
                x["count"],
                x["first_ns"],
                x["last_ns"],
                x["calibrated"],
                x["outside_calibrated"],
            ),
            (3, 10, 40, 2, 1),
        )
        self.assertEqual(
            [r["owners"] for r in x["consecutive_accepted_owners"]], [2, 1]
        )

    def test_same_row_in_two_logs_counts_once_and_distinct_ticks_have_one_owner(self):
        a = receipt(51, 60)
        b = receipt(51, 70)
        c = receipt(52, 80)
        records = decisions("\n".join([a, a, b, c]))
        self.assertEqual(len(records), 3)
        users = group_by_owner(
            records,
            [dict(execution_stamp_ns=51, replayed_decision_ns=76, reason="unknown")],
        )
        self.assertEqual(
            [
                (
                    q["owner"],
                    q["proved_ticks"],
                    q["proved_enclosures"],
                    len(q["later_native_stops"]),
                )
                for q in users
            ],
            [(51, 2, 4, 1), (52, 1, 2, 0)],
        )
        self.assertAlmostEqual(users[0]["first"]["native_margin_m"], 0.016)

    def test_no_clearance_or_unmapped_nonunknown_cannot_be_a_resolution(self):
        for s in (
            receipt(1, 2).replace("0.0005", "0"),
            receipt(1, 2).replace(
                "first_enclosure=unknown", "first_enclosure=occupied"
            ),
        ):
            with self.assertRaises(ValueError):
                decisions(s)

    def test_physical_owner_interval_excludes_a_successor_at_same_timestep(self):
        self.assertEqual(owner_interval(1, 6, 6, 9), (6, "replaced"))
        self.assertEqual(owner_interval(1, 7, None, 6), (6, "right_censored"))
        self.assertEqual(owner_interval(1, 5, 9, 12), (5, "settled"))

    def test_only_true_original_f2_trigger_can_count_as_avoided_braking(self):
        reserve = (
            receipt(51, 60)
            .replace("first_enclosure=", "original_coarse_tests=0 first_enclosure=")
            .replace("distance_lower_m=.0157", "distance_lower_m=.017")
            + " stop_response_reserve_m=.002 calibrated_brake=1 physical_proof_floor_m=.018"
        )
        self.assertEqual(decisions(reserve)[0]["original_coarse_tests"], 0)
        self.assertEqual(decisions(receipt(51, 60))[0]["original_coarse_tests"], 2)
        with self.assertRaises(ValueError):
            decisions(reserve.replace("calibrated_brake=1", "calibrated_brake=0"))
        with self.assertRaises(ValueError):
            decisions(
                reserve.replace(
                    "physical_proof_floor_m=.018", "physical_proof_floor_m=.019"
                )
            )

    def test_observed_unknown_under_braking_overrides_the_same_owners_ideal_far(self):
        model = dict(
            trigger="geometry",
            spatial_status="far",
            lower_extra_m=0.001,
            upper_extra_m=0.003,
        )
        old = s4_decision([model, model])
        self.assertEqual(old["status"], "fail")
        a = dict(
            owner=10,
            native=model,
            actual_samples=24,
            measured_unknown_certain_inside=8,
            measured_unknown_possibly_inside=8,
        )
        b = dict(
            a,
            owner=11,
            measured_unknown_certain_inside=0,
            measured_unknown_possibly_inside=0,
        )
        measured = measured_stop_verdict(old, [a, b])
        self.assertEqual(
            (
                measured["status"],
                measured["confirmed_far"],
                measured["possibly_far"],
                measured["measured_entry_owners"],
            ),
            ("pass", 1, 1, [10]),
        )
        uncertain = measured_stop_verdict(
            old, [dict(a, measured_unknown_certain_inside=0), b]
        )
        self.assertEqual(
            (
                uncertain["status"],
                uncertain["confirmed_far"],
                uncertain["possibly_far"],
            ),
            ("unresolved", 1, 2),
        )

    def test_native_full_grid_without_an_original_trigger_differs_from_successful_refinement(
        self,
    ):
        clear = native_replay_result("decision 1 0 0 .001")
        self.assertEqual(clear["events"], [])
        old = native_replay_result(
            "test 1 link4 17 19 14 0 .022771 .022918 .1 .16 1 .00000086 1 .022918\ndecision 1 1 1 .0002"
        )
        self.assertTrue(old["all_geometry_clear"])
        self.assertEqual(len(old["events"]), 1)


if __name__ == "__main__":
    unittest.main()
