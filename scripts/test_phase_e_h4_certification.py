#!/usr/bin/env python3
"""Check continuous moving-body blockers and source-clock evidence for H4."""
from pathlib import Path
import sys
import unittest

import numpy as np

W=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(W/'experiments/online_handoff_612'))
from h4_certification import Contract,Motion,blocker_library
from h4_route_replay import before_target_cells
from h4_scene import replay,TARGET


class CertificatesTest(unittest.TestCase):
    def test_profile_integrates_the_supplied_acceleration_and_stops_at_both_ends(self):
        for dt in (.003,.38):
            q0=np.zeros(7);b=np.array([dt,-.3*dt,0,0,0,0,0])
            trajectory=Motion(q0,b,.13)
            ts=np.linspace(0.,trajectory.duration,2001);q,v=trajectory.sample(ts)
            self.assertTrue(np.allclose(q[[0,-1]],[q0,b]))
            self.assertTrue(np.allclose(v[[0,-1]],0))
            self.assertTrue(np.allclose(np.trapz(v,ts,axis=0),b,atol=2.e-7))
            self.assertLessEqual(np.max(abs(np.diff(v,axis=0)/np.diff(ts)[:,None])),.500001)

    def test_moving_link_is_required_inside_a_fixed_grid_cell_and_sweep_is_conservative(self):
        native=blocker_library();pos=replay.COORDS[TARGET]
        frames=np.tile(np.eye(4),(2,1,1));frames[0,:3,3]=pos;frames[1,:3,3]=pos+[.019,0,0]
        owners=np.array([0,1],np.int32);sizes=np.full((2,3),.002);kinds=np.ones(2,np.int32)
        uc=np.zeros(replay.N,np.uint8);oc=uc.copy();margin=np.zeros((8,2));margin[1]=[.005,.023]
        dims=np.array(replay.SHAPE,np.int32);bound=np.zeros(8)
        args=frames,kinds,sizes,owners,2,2,dims,replay.LO,replay.RES,margin
        self.assertEqual(native(*args,bound,uc,oc),0)
        self.assertEqual(uc[TARGET],0);self.assertEqual(oc[TARGET],1<<1)
        bound[1]=.013;native(*args,bound,uc,oc)
        self.assertEqual(uc[TARGET],1<<1)

    def test_target_and_after_target_cells_do_not_occlude_the_observation_itself(self):
        center=replay.COORDS[TARGET]
        before=before_target_cells(dict(origin_m=(center-[.12,0,0]).tolist(),endpoint_m=(center+[.12,0,0]).tolist()))
        ix=np.array(np.unravel_index(TARGET,replay.SHAPE))
        expect=[np.ravel_multi_index(ix-[j,0,0],replay.SHAPE) for j in (1,2)]
        self.assertEqual(set(before.tolist()),set(expect))


if __name__=='__main__':
    unittest.main()
