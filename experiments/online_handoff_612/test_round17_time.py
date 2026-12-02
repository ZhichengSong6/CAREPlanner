import unittest
import numpy as np
from round17_time import parameterize, eliminate_next
from round17_protocol import deletion_permitted, REQUIRED


class TimeTests(unittest.TestCase):
    def test_exact_straight_line_triangle(self):
        s=np.linspace(0,1,1001)
        r=parameterize(s,np.ones((len(s),1)),np.zeros((len(s),1)),np.full(len(s),10.),[.5])
        self.assertAlmostEqual(r['time_s'][-1],2*np.sqrt(2),places=7)

    def test_joint_acceleration_not_arc_acceleration(self):
        s=np.linspace(0,1,1001)
        r=parameterize(s,np.full((len(s),1),2.),np.zeros((len(s),1)),np.full(len(s),10.),[.5])
        self.assertAlmostEqual(r['time_s'][-1],4.,places=7)

    def test_speed_limited_trapezoid(self):
        s=np.linspace(0,1,1001)
        r=parameterize(s,np.ones((len(s),1)),np.zeros((len(s),1)),np.full(len(s),.5),[.5])
        self.assertAlmostEqual(r['time_s'][-1],3.,places=7)

    def test_backward_reachable_stop(self):
        self.assertAlmostEqual(eliminate_next([(1.,-1.,.2)],0.,10.),.2)

    def test_raw_deletion_requires_all_derivations_and_delivered_report(self):
        m=dict(required_derivations=['TA','S2'],derived={'TA':True,'S2':False},
               minimal_raw={k:'recorded' for k in REQUIRED},minimal_raw_verified=True)
        self.assertFalse(deletion_permitted(m,True))
        m['derived']['S2']=True
        self.assertFalse(deletion_permitted(m,False))
        self.assertTrue(deletion_permitted(m,True))


if __name__=='__main__':unittest.main()
