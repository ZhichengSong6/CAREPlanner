#!/usr/bin/env python3
"""Same single-factor map counterfactuals for archived and simulated rays."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/online_handoff_612'))
from h4_rays import trace, VARIANTS, replay


class TraversalTests(unittest.TestCase):
    def test_exact_traversal_crosses_diagonal_cells_without_claiming_a_corner_neighbour(self):
        p=replay.COORDS[16937]
        q=p+np.array([.10,.10,0.])
        own=np.array(np.unravel_index(16937,replay.SHAPE))
        side=np.ravel_multi_index(own+[1,0,0],replay.SHAPE)
        state,flags,_=trace([p],[q],[1],'exact_dda',16937)
        self.assertEqual(flags[0],1);self.assertEqual(state[side],0)
        self.assertEqual(state[np.ravel_multi_index(own+[2,2,0],replay.SHAPE)],2)

    def test_endpoint_guard_excludes_free_evidence_on_every_algorithm(self):
        p=replay.COORDS[20623]
        for mode in VARIANTS:
            _,_,first=trace([p-[.15,0,0]],[p-[.023,0,0]],[1],mode,20623)
            grid,flags,_=trace([p-[.15,0,0]],[p-[.023,0,0]],[1],mode,20623)
            self.assertEqual(grid[20623],2);self.assertEqual(flags[0],2)
            self.assertAlmostEqual(first[0],.127)

    def test_sub_millimetre_positive_crossing_survives_only_exact_traversal(self):
        p=replay.COORDS[16937]
        delta=np.array([1.,1.,0.])/np.sqrt(2)
        clip=p+[-.0249,.0249,0.]
        a,b=clip-.103*delta,clip+.1*delta
        for mode in VARIANTS:
            grid,flags,_=trace([a],[b],[1],mode,16937)
            self.assertEqual(bool(flags[0]&1),mode=='exact_dda');self.assertEqual(grid[16937],int(mode=='exact_dda'))


if __name__=='__main__':
    unittest.main()
