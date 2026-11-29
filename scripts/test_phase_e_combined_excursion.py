#!/usr/bin/env python3
"""Native brake activation owns different left and right reference velocities."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/online_handoff_612'))
from h2_combined_excursion import issued_reference_indexes


class BrakeIssueTest(unittest.TestCase):
    def test_first_stop_preserves_prebrake_and_brake_reference_identities(self):
        old,new=issued_reference_indexes([10,20,30],[29,30,31],30)
        np.testing.assert_array_equal(old,[1,1,1])
        np.testing.assert_array_equal(new,[1,2,2])

    def test_no_frame_before_first_issued_reference(self):
        with self.assertRaises(ValueError):
            issued_reference_indexes([10,20],[9],20)


if __name__=='__main__':
    unittest.main()
