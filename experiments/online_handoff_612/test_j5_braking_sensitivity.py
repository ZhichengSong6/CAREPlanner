import unittest
import numpy as np

from j5_braking_sensitivity import extremal_velocities,material_travel


class HypotheticalTravel(unittest.TestCase):
    def test_one_joint_rotary_units_and_two_fractions(self):
        lever=np.array([.25]+[0.]*6);u=np.array([1.2]+[0.]*6);a=np.ones(7)*3.
        self.assertAlmostEqual(material_travel(lever,u,.03,.5*a),.25*(1.2*.03+1.2**2/3.))
        expected=.25*(1.2*.03+1.2**2/(2*.8*3.))
        self.assertAlmostEqual(material_travel(lever,-u,.03,.8*a),expected)
        self.assertEqual(material_travel(lever,np.zeros(7),.08,a),0.)

    def test_clipped_last_bin_covers_feasible_coupled_axes(self):
        # Link 1's own support excludes (1,0). With total v <=1 and equal
        # acceleration, the largest sum u1²+u2² occurs at (0.2,0.8).
        h=np.zeros((2,7));h[0,0]=1.;h[1,0:2]=1.;caps=np.array([.4,1.]);joint=np.ones(7);joint[1]=.8
        vertices=extremal_velocities(h,1,1.,caps,joint);s=material_travel(h[1],vertices,0.,np.ones(7))
        self.assertAlmostEqual(max(s),.5*(.2**2+.8**2));self.assertLessEqual(np.max(vertices[:,0]),.4+1e-12)
        rng=np.random.default_rng(61005);u=rng.random((5000,7))*joint;valid=np.all(u@h.T<=caps,axis=1)
        self.assertLessEqual(material_travel(h[1],u[valid],0.,np.ones(7)).max(),max(s)+1e-12)

    def test_lowest_bin_and_axis_that_does_not_move_the_link(self):
        h=np.zeros((2,7));h[0,0]=.18;h[1,:2]=[.5,.2]
        v=extremal_velocities(h,0,1.e-6,np.array([.25,.75]),np.ones(7)*2.)
        self.assertAlmostEqual(np.max(v@h[0]),1e-6);self.assertTrue(np.all(v[:,1:]==0))


if __name__=='__main__':unittest.main()
