import unittest
from j5_measured_path_times import EDGES,LINKS,support


class EmpiricalModelAvailability(unittest.TestCase):
    def test_missing_bin_below_cap_and_unmeasured_tail_remain_distinct(self):
        r=[.008]*len(EDGES);r[1]=None;r[-1]=None
        row=dict(max_calibrated_speed_mps=.12,r_m=r)
        actual=support({"links":dict.fromkeys(LINKS,row)})
        for link in LINKS:
            self.assertEqual(actual[link]["missing_inside_advertised_domain"],[1])
            self.assertNotIn(len(EDGES)-1,actual[link]["measured_bins"])
