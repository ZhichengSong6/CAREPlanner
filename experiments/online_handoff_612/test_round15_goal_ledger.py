import unittest
import numpy as np
from round15_goal_ledger import inside_goal


class GoalLedger(unittest.TestCase):
    def test_position_alone_does_not_establish_goal_and_boundary_is_inclusive(self):
        self.assertEqual(inside_goal(np.array([.005,.02,.019,.021]),np.array([.4,.2,.1,.1]),.02,.2).tolist(),[False,True,True,False])


if __name__=='__main__':unittest.main()
