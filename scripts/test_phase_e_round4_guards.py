#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments/online_handoff_612"))
from score_round4_window import compare_bin


class MatchedBinTest(unittest.TestCase):
    def test_certified_comparison_of_intervals(self):
        self.assertEqual(compare_bin({"lower": 8, "upper": 8}, [8, 9]), "unresolved")
        self.assertEqual(compare_bin({"lower": 7, "upper": 7}, [8, 9]), "below")
        self.assertEqual(compare_bin({"lower": 9, "upper": 11}, [8, 9]), "pass")

    def test_nonnegative_gain_and_missing_positive_floors(self):
        self.assertEqual(compare_bin(None, [0, 0]), "pass")
        self.assertEqual(compare_bin(None, [0, 1]), "unresolved")
        self.assertEqual(compare_bin({"lower": 8, "upper": 8}, None), "unresolved")


if __name__ == "__main__":
    unittest.main()
