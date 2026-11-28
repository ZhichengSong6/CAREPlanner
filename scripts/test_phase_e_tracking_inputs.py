#!/usr/bin/env python3
"""Regressions for recorded ROS time edges used by the E1 cohort."""
from pathlib import Path
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/online_handoff_612"))
from joint_window import select_joint_window


class ClockEdges(unittest.TestCase):
    def test_task_start_sample(self):
        start_ns=24_577_000_000
        stamp_seconds=24+577_000_000/1e9
        self.assertLess(stamp_seconds,start_ns/1e9)
        states=[(start_ns-1,[0]),(start_ns,[1]),(start_ns+1,[2])]
        selected,initial=select_joint_window(states,start_ns,start_ns+1)
        self.assertEqual([q for _,q in selected],[[1],[2]])
        self.assertEqual(initial,[1])


if __name__=="__main__":
    unittest.main()
