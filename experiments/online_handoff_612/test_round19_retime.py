"""A zero material-speed cap is a stop, never an omitted path interval."""
import unittest
import numpy as np
from round18_time import retime,solve_group
class Stops(unittest.TestCase):
 def test_isolated_stop_remains_traversable(self):
  tangent=np.zeros((3,7));tangent[:,0]=1
  seconds,v=retime(np.arange(3.),tangent,np.zeros_like(tangent),np.array([1.,0.,1.]),np.ones(7),False,False)
  self.assertAlmostEqual(seconds,4.);self.assertEqual(v[1],0.)
 def test_positive_length_zero_cap_is_not_zero_time(self):
  q=np.zeros((3,7));q[:,0]=np.arange(3.);qs=np.zeros_like(q);qs[:,0]=1
  model=dict(hard_floor_m=.005,speed_upper_mps=[0.,.01],links={'one':dict(e_m=[0.,0.],r_m=[.005,.010],lever_m=[1.,0.,0.,0.,0.,0.,0.],max_calibrated_speed_mps=.01)})
  data=dict(q=q,s=np.arange(3.),qs=qs,qss=np.zeros_like(q),include_zero_speed_caps=True)
  r=solve_group(data,np.full((3,1),.006),model,'T1',np.ones(7),np.ones(7))
  self.assertIsNone(r['strict_time_s']);self.assertIsNone(r['feasible_piece_time_s']);self.assertTrue(r['numerical_failures'])
if __name__=='__main__':unittest.main()
