#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments/online_handoff_612"))
from score_round4_window import compare_bin, protocol_bins


class MatchedBinTest(unittest.TestCase):
    def test_certified_comparison_of_intervals(self):
        self.assertEqual(compare_bin({"lower": 8, "upper": 8}, [8, 9]), "unresolved")
        self.assertEqual(compare_bin({"lower": 7, "upper": 7}, [8, 9]), "below")
        self.assertEqual(compare_bin({"lower": 9, "upper": 11}, [8, 9]), "pass")

    def test_nonnegative_gain_and_missing_positive_floors(self):
        self.assertEqual(compare_bin(None, [0, 0]), "pass")
        self.assertEqual(compare_bin(None, [0, 1]), "unresolved")
        self.assertEqual(compare_bin({"lower": 8, "upper": 8}, None), "unresolved")

    def test_watchdog_tail_has_no_sixty_second_credit(self):
        src = [
            dict(bin=i + 1, wall_start_s=10 * i, wall_end_s=10 * i + 10, known_new=i)
            for i in range(6)
        ]
        src.append(dict(bin=7, wall_start_s=60.0, wall_end_s=60.0011269, known_new=43))
        native = [
            dict(bin=v["bin"], lower=v["known_new"], upper=v["known_new"]) for v in src
        ]
        floor = [[0, 0]] * 6
        counts, proof, tail = protocol_bins(src, native, floor)
        self.assertEqual(
            (counts, proof, tail),
            (list(range(6)), native[:6], [dict(source=src[-1], native=native[-1])]),
        )
        with self.assertRaises(ValueError):
            protocol_bins(src, native[1:], floor)
        with self.assertRaises(ValueError):
            protocol_bins(src, native[:4] + native[3:4] + native[5:], floor)


if __name__ == "__main__":
    unittest.main()
