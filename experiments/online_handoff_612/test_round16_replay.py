import unittest
import numpy as np
from round16_evidence import signed_samples


class NodalSampling(unittest.TestCase):
    def test_exact_accelerated_curve_and_endpoint(self):
        path=np.zeros((3,22));path[:,-1]=[0,100_000_000,200_000_000]
        path[:,0]=[0,.005,.02];path[:,7]=[0,.1,.2]
        t,q,v,a=signed_samples(path)
        np.testing.assert_allclose(q[:,0],.5*t*t,atol=1e-15)
        np.testing.assert_allclose(v[:,0],t,atol=1e-15)
        np.testing.assert_allclose(a[:,0],1.,atol=1e-14)
        self.assertEqual(t[-1],.2)
        self.assertLessEqual(np.diff(t).max(),.01000000001)

    def test_legacy_curve_does_not_invent_nodal_acceleration(self):
        path=np.zeros((2,22));path[1,0]=.1;path[1,-1]=100_000_000
        t,q,v,a=signed_samples(path)
        np.testing.assert_allclose(q[:,0],t)
        np.testing.assert_allclose(v[:-1,0],1.)
        np.testing.assert_array_equal(a,0.)


if __name__=='__main__':unittest.main()
