#!/usr/bin/env python3
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/"experiments/online_handoff_612"))
from rescore_original_viewpoints import COUNTERS, EXTREMA, Captured, compare


class FrozenRankingTests(unittest.TestCase):
    def test_all_counters_and_both_extrema_are_required(self):
        original=dict.fromkeys(COUNTERS,6);original.update(dict.fromkeys(EXTREMA,-.025))
        candidate=dict(original);candidate[EXTREMA[0]]+=1e-7
        self.assertTrue(compare(original,candidate)["matches_2um"])
        self.assertFalse(compare(original,candidate)["exactly_equal_dumped_statistics"])
        candidate[COUNTERS[2]]+=1
        self.assertFalse(compare(original,candidate)["matches_2um"])
        candidate=dict(original);candidate[EXTREMA[1]]+=1e-5
        self.assertFalse(compare(original,candidate)["matches_2um"])

    def test_stationary_floor_and_zero_unknown_both_keep_occupied_clearance(self):
        # A is just clear under a 4 mm static UNKNOWN margin, B is physically
        # inside UNKNOWN and C violates original occupied clearance at 8 mm.
        observer=object.__new__(Captured)
        observer.solve=SimpleNamespace(active=[0],robot=SimpleNamespace(solids=[{"link":"arm"}]))
        observer.speed={"arm":.004};observer.occupied={"arm":.010};observer.data=[];observer.unknown_proven=None
        observer.results={m:dict(proxy_clear_poses=0,whole_fov_pairs_passing_proxy=0,
                     exact_clearance_pairs=0,finite_source_backed_pairs=0,closest=None,
                     visible_poses_by_primary_blocking_link=Counter(),raw_unknown_penetrating_visible_poses=0)
                          for m in ("f2_static","zero_unknown")}
        observer.exact_clearance=lambda *args:False
        q=torch.arange(21).reshape(3,7).float();before=q.clone()
        values=dict(q=q,margin=torch.ones(3,8)*.002,state=torch.tensor([[[0]],[[0]],[[2]]]),
                    true_sdf=torch.tensor([[[.005]],[[-.001]],[[.008]]]),
                    ijk=torch.zeros((3,1,1,3),dtype=torch.int64),begin=0,
                    scene=SimpleNamespace(origin=np.zeros(3),res=.05),parts=torch.zeros((3,1,4,4)),
                    optics=torch.zeros((3,8,4,4)))
        observer.batch(values)
        for s in observer.results.values():
            self.assertEqual(s["whole_fov_pairs_passing_proxy"],8)
            self.assertEqual(s["proxy_clear_poses"],1)
            self.assertEqual(s["raw_unknown_penetrating_visible_poses"],1)
            self.assertEqual(s["visible_poses_by_primary_blocking_link"],{"arm":2})
        np.testing.assert_array_equal(observer.data[0][0],before.numpy())
        self.assertTrue(torch.equal(q,before))

    def test_center_witness_requires_independent_unknown_and_actual_material(self):
        # Three optical rows have the same negative proxy distance. The second
        # center has no source evidence; the third is outside the real sphere.
        observer=object.__new__(Captured)
        sphere={"link":"arm","type":"sphere","origin":np.eye(4),"radius":.04}
        observer.solve=SimpleNamespace(robot=SimpleNamespace(solids=[sphere]))
        observer.mod=SimpleNamespace(_sdf=lambda p, xyz: np.linalg.norm(xyz,axis=1)-p["radius"])
        observer.double_robot=SimpleNamespace(poses=lambda links, q: {
            "arm":np.repeat(np.eye(4)[None],len(q),axis=0)})
        observer.center_audit=dict(visible=0,proven_unknown_inside_exact_solid=0,
                                   closest_escape=None,by_witness_link=Counter())
        observer.point_proofs=[]
        q=np.zeros((3,7));visual=np.ones((3,8));centers=np.zeros((3,1,1,3),int)
        centers[2,0,0,0]=2
        observer.verify_penetration(q,visual,np.ones(3,bool),-np.ones((3,1,1)),
             centers,np.array([True,False,True]).reshape(3,1,1),40,np.array([0]),
             SimpleNamespace(origin=np.zeros(3),res=.05))
        self.assertEqual(observer.center_audit["visible"],3)
        self.assertEqual(observer.center_audit["proven_unknown_inside_exact_solid"],1)
        witness=observer.center_audit["closest_escape"]
        self.assertEqual((witness["pose_id"],witness["center_index"]),(40,[0,0,0]))
        self.assertAlmostEqual(witness["signed_distance_m"],-.04)
        rows=np.concatenate(observer.point_proofs)
        self.assertEqual(rows["pose_id"].tolist(),[40])
        self.assertEqual(rows["center_index"].tolist(),[[0,0,0]])


if __name__=="__main__":unittest.main()
