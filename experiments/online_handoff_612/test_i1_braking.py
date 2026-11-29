import unittest
import numpy as np
from diagnose_i1_braking import physically_settled,vectors


class BrakingDiagnostics(unittest.TestCase):
    def test_repeated_motion_resets_measured_settling(self):
        t=np.arange(101)*1_000_000;v=np.zeros(101);v[8]=.002;v[49]=-.003
        self.assertEqual(physically_settled(t,v),(50,True))
        self.assertEqual(physically_settled(t[:-1],v[:-1]),(50,False))

    def test_missing_stopping_tail_and_absent_bin_are_explicit(self):
        self.assertEqual(physically_settled(np.arange(4),[.1,.0,.01,.02]),(None,False))
        self.assertIsNone(vectors([])['median'])


if __name__=='__main__':unittest.main()
