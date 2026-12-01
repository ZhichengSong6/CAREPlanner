import unittest
import numpy as np
from round14_prior_dependency import dependencies


class DependencyTimes(unittest.TestCase):
    def test_never_used_is_not_a_prior_dependency(self):
        np.testing.assert_array_equal(dependencies([0,0],[0,100]),[False,False])

    def test_evidence_must_precede_first_use(self):
        np.testing.assert_array_equal(dependencies([100,100,100,100],[0,50,100,101]),[True,False,False,True])

    def test_absolute_ros_times_not_window_relative_seconds(self):
        base=np.int64(70000000000000000)
        np.testing.assert_array_equal(dependencies([base+3,base+4],[base+4,base+3]),[True,False])


if __name__=='__main__':unittest.main()
