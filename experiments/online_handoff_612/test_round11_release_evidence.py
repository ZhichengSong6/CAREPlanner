import unittest

from round11_release_evidence import fraction, paired_group_gate, summarize


class EvidenceStatus(unittest.TestCase):
    def test_cohort_medians_require_three_seed_matched_windows(self):
        control = [dict(case="014", scene="baseline", seed=5, repeat=i, M2=x)
                   for i, x in enumerate((20., 37., 55.), start=1)]
        revised = [dict(row, M2=value) for row, value in zip(control, (51., 45., 53.))]
        lower = lambda new, old: new <= old
        self.assertFalse(paired_group_gate(control, revised, "M2", lower))
        self.assertIsNone(paired_group_gate(control, revised[:2], "M2", lower))
        self.assertIsNone(paired_group_gate(control, [*revised[:2], dict(revised[2], seed=9)], "M2", lower))
        self.assertIsNone(paired_group_gate(control, [*revised[:2], dict(revised[2], M2=None)], "M2", lower))

    def test_confirmed_failure_survives_missing_windows(self):
        line = summarize("S2", "current", "5 mm", "physics", [("failed", False), ("missing", None)])
        self.assertEqual((line["result"], line["with_evidence"], line["incomplete_count"]), ("fail", 1, 1))

    def test_censored_event_and_absent_criterion_do_not_prove_failure_or_success(self):
        r = dict(n=5, success=4, unknown=1)
        self.assertIsNone(fraction(r, "n", "success", "unknown"))
        self.assertIs(fraction(dict(r, n=6), "n", "success", "unknown"), False)
        self.assertIs(fraction(dict(r, n=4, unknown=0), "n", "success", "unknown"), True)
        self.assertIsNone(fraction(dict(n=0, success=0), "n", "success"))
        line = summarize("S5", "all", "1/window", "floor", [("not measured", None)])
        self.assertEqual((line["result"], line["pass_count"]), ("pending", 0))


if __name__ == "__main__":
    unittest.main()
