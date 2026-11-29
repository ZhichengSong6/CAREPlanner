#!/usr/bin/env python3
"""Cross-run elapsed-time evidence preserves the original action and identity ambiguity."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from attribute_r1_degradation import normalized_context, nearest_state
from diagnose_r1_actions import compare


class TimingTests(unittest.TestCase):
    def test_elapsed_time_overlap_does_not_create_a_token_match(self):
        t = 21_000_000_000
        ctx = dict(
            anchors=np.array([[0, 0], [2, 2.0]]),
            start_ros=20.0,
            duration=2,
            tracker=(
                [t],
                [
                    dict(
                        source="stopped_safety_hold",
                        execution_state="STOPPED_HOLD",
                        execution_stamp_ns=3,
                    )
                ],
            ),
            holds=[],
            actions=[],
            no_attempt_hold=[(0.8, 1.2)],
            causes=[dict(stage="replacement_denied", wall_s=0.2, reason="budget")],
        )
        got = normalized_context(ctx, 1)
        self.assertTrue(got["inside_post_timeout_hold"])
        self.assertIsNone(got["active_token"])
        self.assertEqual(got["blocking_receipts_in_same_250ms"], [])
        self.assertEqual(normalized_context(ctx, 2.1)["status"], "outside_window")
        self.assertIsNone(nearest_state([t], [{}], t + 51_000_000))

    def test_same_target_does_not_prove_same_command(self):
        a = dict(
            grid_cells=[[1, 2, 3]],
            sensor=1,
            direction=0,
            mask=[1] * 7,
            q_vis=[0] * 7,
            request_id=1,
            token="old",
            product="signed",
        )
        b = dict(a, q_vis=[1] * 7, token="other")
        line = compare([a], [b])[0]
        self.assertEqual(line["same_full_command"], [])
        self.assertEqual(line["same_region_head_direction_mask"], [1])
        self.assertEqual(
            line["pairing"], "same_objective_head_direction_mask_changed_q"
        )


if __name__ == "__main__":
    unittest.main()
