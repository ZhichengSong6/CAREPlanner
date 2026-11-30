import unittest

import numpy as np
from j5_material_replay import hypothetical_path, physical_point_path
from j5_path_times import rates


class SameMaterial(unittest.TestCase):
    def test_continuous_ideal_uses_the_same_rotating_point(self):
        transforms = np.repeat(np.eye(4)[None], 2, axis=0)
        transforms[1, :2, :2] = [[0., -1.], [1., 0.]]
        d = physical_point_path(transforms, np.array([.03, 0., 0.]), np.eye(4))
        self.assertAlmostEqual(d[1], .03*np.sqrt(2.))
        self.assertEqual(physical_point_path(transforms, np.zeros(3), np.eye(4))[1], 0.)

    def test_seven_joint_stop_integrals_with_delay_and_without_reversal(self):
        u=np.array([.1, -.2, .3, -.4, .5, -.6, 0.])
        a=np.array([1., 1., 2., 2., 3., 3., 3.])
        t,q=hypothetical_path(np.zeros(7),u,.03,a)
        np.testing.assert_allclose(q[-1],u*.03+u*np.abs(u)/(2*a))
        np.testing.assert_allclose(q[np.flatnonzero(t==.03)[0]],.03*u)
        self.assertTrue(np.all(np.diff(q,axis=0)*u >= -1e-13))

    def test_a_missing_verified_start_does_not_supply_a_duration_denominator(self):
        self.assertIsNone(rates(None, 10.))
        self.assertAlmostEqual(rates(10., 7.), .3)


if __name__=="__main__": unittest.main()
