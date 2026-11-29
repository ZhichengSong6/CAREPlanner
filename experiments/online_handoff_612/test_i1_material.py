"""Regress source-time, whole-material and constrained empirical replacement rules."""
import unittest
import numpy as np

from audit_g2_material import material_witness
from h2_combined_excursion import issued_reference_indexes
from refit_g2_measured_braking import adjust


class MaterialTests(unittest.TestCase):
    def test_actual_reversing_motion_can_exceed_endpoint(self):
        anchor=np.eye(4);future=np.broadcast_to(anchor,(3,4,4)).copy()
        future[:,0,3]=[.01,.06,.02]
        self.assertEqual(material_witness(anchor,future,[(np.zeros((1,3)),0.)]),(.06,.06,1))

    def test_simultaneous_braking_uses_both_real_command_sides(self):
        stamps=[100,110,120];lo,hi=issued_reference_indexes(stamps,np.array([109,110,111]),110)
        self.assertEqual(lo.tolist(),[0,0,0]);self.assertEqual(hi.tolist(),[0,1,1])
        with self.assertRaises(ValueError):issued_reference_indexes(stamps,np.array([99]),110)

    def test_bounds_only_increase_from_confirmed_cells_and_their_monotone_successors(self):
        model=dict(hard_floor_m=.005,links=dict(link4=dict(s_m=[.002,.005,.011,None],e_m=[.001]*4,
                                                      r_m=[.008,.011,.017,None],max_calibrated_speed_mps=.03)))
        w=dict(link='link4',bin=1,source_s_to_witness_upper_m=.02,surface_upper_m=.021,
               source_ns=2,target_ns=5,anchor='issued_brake')
        changes=adjust(model,[dict(raw_control_sha256='original',overruns=[w])]);r=model['links']['link4']
        np.testing.assert_allclose(r['s_m'][:3],[.002,.024,.024]);self.assertIsNone(r['s_m'][-1]);self.assertEqual(r['r_m'][0],.008)
        self.assertEqual([c['cause'] for c in changes],['physical_exceedance','monotonic_closure'])
        self.assertEqual(r['max_calibrated_speed_mps'],.03)


if __name__=='__main__':unittest.main()
