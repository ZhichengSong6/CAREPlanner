import unittest
import numpy as np
from round18_time import retime

class FixedPathTest(unittest.TestCase):
    def test_straight_rest_to_rest(self):
        s=np.linspace(0,1,1001);q=np.zeros((len(s),7));q[:,0]=1.
        seconds,v=retime(s,q,np.zeros_like(q),np.full(len(s),10.),np.ones(7))
        self.assertAlmostEqual(seconds,2.,places=5)
        self.assertEqual(v[0],0.);self.assertEqual(v[-1],0.)
    def test_joint_velocity_cap(self):
        s=np.linspace(0,1,1001);q=np.zeros((len(s),7));q[:,0]=1.
        seconds,_=retime(s,q,np.zeros_like(q),np.full(len(s),.5),np.ones(7))
        self.assertAlmostEqual(seconds,2.5,places=5)

if __name__=='__main__':unittest.main()
