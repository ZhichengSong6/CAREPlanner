#!/usr/bin/env python3
"""Native prefixes take precedence over their stand-alone emergency tails in an on-time handoff."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from i4_replay_profile import Curve


def part(i, first, last, v0, v1):
    return dict(
        index=i,
        prefix_s=1.0,
        brake_end_s=1.5,
        points=[
            (t, [q] * 7, [v] * 7, [0.0] * 7)
            for t, q, v in [
                (0.0, first, v0),
                (1.0, last, v1),
                (1.5, 9.0, 0.0),
                (2.0, 9.0, 0.0),
            ]
        ],
    )


class CurveTest(unittest.TestCase):
    def test_prefix_handoff_skips_brake_and_final_pose_is_held(self):
        c = Curve(
            dict(segments=[part(0, 0.0, 0.5, 0.0, 1.0), part(1, 0.5, 1.0, 1.0, 0.0)])
        )
        q, v = c.sample([0.5, 1.0, 1.5, 2.0, 3.0])
        np.testing.assert_allclose(q[:, 0], [0.125, 0.5, 0.875, 1.0, 1.0])
        np.testing.assert_allclose(v[:, 0], [0.5, 1.0, 0.5, 0.0, 0.0])
        self.assertEqual(c.breaks, [2, 2])

    def test_ambiguous_handoff_and_moving_terminal_arent_accepted(self):
        with self.assertRaisesRegex(ValueError, "do not agree"):
            Curve(
                dict(
                    segments=[part(0, 0.0, 0.5, 0.0, 1.0), part(1, 0.51, 1.0, 1.0, 0.0)]
                )
            )
        with self.assertRaisesRegex(ValueError, "terminal hold"):
            Curve(dict(segments=[part(0, 0.0, 0.5, 0.0, 1.0)]))


if __name__ == "__main__":
    unittest.main()
