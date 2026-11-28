#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
import attribute_hold_causes as holds


class HoldsTests(unittest.TestCase):
    def test_interrupted_holds_have_two_episodes_and_separate_other_exposure(self):
        weights = np.arange(0, 7, dtype=float)
        observed = np.array([1, 1, 0, 1, 1, 1], bool)
        t, labels, rows = holds.fold(
            ["vbc", "vbc", None, "vbc", "other", "other"], weights, observed
        )
        self.assertEqual(t, 5)
        self.assertEqual(len(rows), 3)
        self.assertEqual(
            labels["vbc"], dict(hold_s=3, episodes=2, longest_s=2, share=0.6)
        )
        self.assertEqual(labels["other"]["hold_s"], 2)

    def test_wrist_requires_an_identified_wrist_check(self):
        self.assertEqual(
            holds.class_of_verdict(
                dict(safety_gate="state_evidence", failure_kind="snapshot_stale")
            ),
            "state_evidence",
        )
        self.assertEqual(
            holds.class_of_verdict(
                dict(
                    safety_gate="state_evidence",
                    wrist_evidence='{"reason":"snapshot_stale"}',
                )
            ),
            "wrist_evidence",
        )
        self.assertEqual(holds.class_of_verdict(dict(safety_gate="gcdf_mixed")), "gcdf")
        self.assertEqual(holds.class_of_block("repair_failed_candidate_hold"), "other")

    def test_prior_rejection_ends_when_a_new_plan_starts(self):
        c = dict(
            raw_ns=5,
            result="unsafe",
            verdict_ros_s=1.0,
            last_stage="vbc",
            audit_tx=3,
            plan=7,
            session="s",
            offer_wall_s=0.5,
            verdict_wall_s=1.0,
            terminal_record_wall_s=1.0,
            gate="vbc",
        )
        p = dict(
            start_wall_s=2.0,
            finish_wall_s=3.0,
            trigger="retry",
            plan=8,
            raw_ns=15,
            audit_tx=4,
        )
        s = dict(
            timeline=dict(candidates=[c], plans=[p], replacement_windows=[]),
            blocked_intervals=[],
        )
        e, matched = holds.active_intervals(
            s,
            [
                (
                    10**9,
                    dict(
                        seq="3",
                        raw_candidate_stamp_ns="5",
                        audited_trajectory_stamp_ns="6",
                        result="unsafe",
                        safety_gate="vbc",
                    ),
                )
            ],
            lambda ns: ns / 1e9,
            10.0,
        )
        a = next(v for v in e if v[4].startswith("after_terminal"))
        self.assertEqual((a[0], a[1], a[3]), (1.0, 2.0, "vbc"))
        self.assertEqual(matched[3]["raw_ns"], 5)


if __name__ == "__main__":
    unittest.main()
