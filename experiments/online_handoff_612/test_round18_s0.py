import unittest
from round18_s0 import interval_status

class PhysicalVersusEnclosure(unittest.TestCase):
 def test_triangle_upper_failure_is_not_a_physical_counterexample(self):
    self.assertEqual(interval_status(.002,.020,.010),'unresolved_enclosure')
    self.assertEqual(interval_status(.002,.003,.010),'pass')
    self.assertEqual(interval_status(.011,.012,.010),'confirmed_overrun')

if __name__=='__main__':unittest.main()
