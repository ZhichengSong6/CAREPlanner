import unittest,copy
from round18_cutoff import registered_cutoff
class CutoffPlateau(unittest.TestCase):
 def test_only_equal_ros_cutoff_receipts_can_be_reordered(self):
  d=dict(clock_domain='sim',arm_clock_ns=100,arm_monotonic_ns=1000,target_sim_duration_s=1.,cutoff_ros_ns=1000000100,
    cutoff_bracket=[[1000000100,2000001001],[1000000100,2000001000]])
  before=copy.deepcopy(d);r=registered_cutoff(d,1.)
  self.assertTrue(r['equal_ros_plateau_order_normalized']);self.assertEqual(d,before)
  d['cutoff_bracket'][0][0]-=1
  with self.assertRaises(ValueError):registered_cutoff(d,1.)
if __name__=='__main__':unittest.main()
