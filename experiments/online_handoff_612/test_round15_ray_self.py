from unittest import TestCase
import numpy as np
from round15_ray_self import kernel


class NearBodyIntersection(TestCase):
    def intersects(self,z,half_z=.01,kind=1):
        T=np.ascontiguousarray(np.c_[np.eye(3),[0.,0.,-z]])
        kinds=np.array([kind],np.int32);sizes=np.array([[.03,.03,half_z]])
        pixels=np.array([[0.,0.],[3.,0.]])
        flags=np.zeros(2,np.uint8);kernel().near_self_rays(T,kinds,sizes,1,pixels,2,flags)
        return flags.tolist()

    def test_box_and_cylinder_crossing_and_far_surface(self):
        self.assertEqual(self.intersects(.05),[1,0])
        self.assertEqual(self.intersects(.05,kind=2),[1,0])
        self.assertEqual(self.intersects(.3),[0,0])

    def test_segment_already_inside_at_20mm_is_counted(self):
        self.assertEqual(self.intersects(.01,half_z=.04)[0],1)
