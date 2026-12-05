import unittest
import numpy as np
from sensor_write_results import WIRE,outcomes

class NativeWriteResults(unittest.TestCase):
    def test_write_clock_sensor_and_horizon_are_distinct(self):
        p=np.array([[.25,-.05,.95],[.20,.10,.80]],np.float32)
        xyz=np.rint((p-[-.95,-.95,0])/.05).astype(int)
        ids=np.ravel_multi_index(tuple(xyz.T),(38,38,23))
        a=np.array([(900,1100,7,ids[0],1<<2),(1100,1200,8,ids[1],1<<4)],dtype=WIRE)
        # The first acquisition was before selection but actual map write
        # was after it. User's metric is map-write time, not source time.
        r=outcomes(a,p,2,1000,1150,False)
        self.assertEqual(r['any_sensor'],[True,None]);self.assertEqual(r['selected_sensor'],[True,None])
        r=outcomes(a,p,2,1000,1300,True)
        self.assertEqual(r['any_sensor'],[True,True]);self.assertEqual(r['selected_sensor'],[True,False])
    def test_bootstrap_absence_is_not_sensor_hit(self):
        a=np.empty(0,WIRE);r=outcomes(a,[[.25,-.05,.95]],0,100,200,True)
        self.assertEqual(r['any_sensor'],[False]);self.assertEqual(r['selected_sensor'],[False])

if __name__=='__main__':unittest.main()
