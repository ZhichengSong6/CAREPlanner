#!/usr/bin/env python3
"""One native clearance proof may cover several cells and repeat for the same physical owner."""

from pathlib import Path
import sys
import unittest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from actual_f2_stop_sweeps import owner_interval
from score_refined_stop_proofs import decisions, group_by_owner


def receipt(owner, t):
    return (
        f"[STOP_SWEEP_REFINED] execution_stamp_ns={owner} decision_ns={t} grid_seq=10 "
        "tests=2 fk=3 min_proved_gap_m=0.0005 elapsed_wall_s=0.0012 "
        "first_enclosure=unknown link=link4 center= 0.1 0 .70 distance_lower_m=.0157 tracking_margin_m=.016 "
        "stop_t_s=.03 reaction_s=.01 measured_stamp_ns=42 map_stamp_ns=43"
    )


class Tests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
