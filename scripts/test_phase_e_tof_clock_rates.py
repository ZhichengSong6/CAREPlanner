#!/usr/bin/env python3
"""Native sensor-gate wall and /clock emission boundaries can select different packets."""

from pathlib import Path
import sys
import unittest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/online_handoff_612")
)
from report_tof_clock_rates import packet_counts


class GateWindow(unittest.TestCase):
    def test_time_bases_and_source_identity(self):
        window = dict(
            start_monotonic_ns=100, end_monotonic_ns=200, start_ros_ns=10, end_ros_ns=15
        )

        def packet(w, r, stamp=11, digest="A"):
            return dict(
                event="forwarded",
                monotonic_ns=w,
                ros_ns=r,
                stamp_ns=stamp,
                sha256=digest,
            )

        counts = packet_counts(
            [
                dict(event="started"),
                packet(99, 10),
                packet(100, 10),
                packet(105, 9),
                packet(200, 15, 12, "B"),
                packet(201, 15, 13, "C"),
            ],
            window,
        )
        self.assertAlmostEqual(counts["wall_s"], 1e-7)
        self.assertAlmostEqual(counts["ros_s"], 5e-9)
        self.assertEqual(counts["gate_forwarded_wall_window"], 3)
        self.assertEqual(counts["gate_forwarded_unique_wall_window"], 2)
        self.assertEqual(counts["gate_forwarded_ros_window"], 4)
        with self.assertRaisesRegex(ValueError, "nonpositive"):
            packet_counts([], dict(window, end_ros_ns=10))
        with self.assertRaisesRegex(ValueError, "No native"):
            packet_counts([], window)


if __name__ == "__main__":
    unittest.main()
