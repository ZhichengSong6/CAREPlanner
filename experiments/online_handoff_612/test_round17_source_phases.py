import copy
import unittest
from round17_source_phases import enlarge_from_training,violations


class SourcePhases(unittest.TestCase):
    def test_delayed_low_speed_source_uses_full_excursion_and_monotone_closure(self):
        original=dict(hard_floor_m=.005,links={'link1':dict(e_m=[.001,.001],s_m=[.0001,.002],
            r_m=[.0061,.008],max_calibrated_speed_mps=.1)})
        raw=dict(index=0,links={'link1':[dict(upper_m=.004,speed_mps=0.),None]})
        revised=enlarge_from_training(copy.deepcopy(original),[raw])
        self.assertEqual(revised['links']['link1']['e_m'],original['links']['link1']['e_m'])
        self.assertAlmostEqual(revised['links']['link1']['s_m'][0],1.2*.004)
        self.assertEqual(revised['links']['link1']['s_m'][0],revised['links']['link1']['s_m'][1])
        self.assertTrue(violations(original,raw))
        self.assertEqual(violations(revised,raw),[])
        self.assertEqual(original['links']['link1']['s_m'][0],.0001)


if __name__=='__main__':unittest.main()
