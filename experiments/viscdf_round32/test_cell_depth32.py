import unittest
from cube_cell_depth32 import depth_in_cell


class CellDepthTests(unittest.TestCase):
    def test_physical_point_at_free_cell_center_has25mm_depth(self):
        value,point=depth_in_cell([0,0,0],[-.001,-.001,-.001],[.001,.001,.001])
        self.assertAlmostEqual(value,.025)

    def test_surface_near_cell_face_is_not_intersection_width(self):
        value,point=depth_in_cell([0,0,0],[.024,-.025,-.025],[.025,.025,.025])
        self.assertAlmostEqual(value,.001)
        self.assertAlmostEqual(point[0],.024)

    def test_partial_cell_and_translated_coordinates(self):
        self.assertAlmostEqual(depth_in_cell([1,2,3],[.975,1.975,2.975],[.99,2.025,3.025])[0],.015)
        self.assertAlmostEqual(depth_in_cell([0,0,0],[-.025,-.025,-.025],[0,.025,.025])[0],.025)

    def test_invalid_or_nonfinite_geometry_fails(self):
        for lo,hi in [([.01,0,0],[-.01,0,0]),([-.026,0,0],[.01,0,0]),([float('nan'),0,0],[0,0,0])]:
            with self.assertRaises(ValueError):depth_in_cell([0,0,0],lo,hi)


if __name__=='__main__':unittest.main()
