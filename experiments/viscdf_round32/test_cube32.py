"""Offline metric/serialization invariants; no window data or simulation."""
import struct
import unittest
import numpy as np
from cube_geometry32 import OccupiedUnion
from cube_inputs32 import tracking_bytes
from cube_inputs32 import load_mask22


class CubeTests(unittest.TestCase):
    def test_no_occupied_support_is_not_zero(self):
        union=OccupiedUnion([])
        self.assertTrue(np.isinf(union.distance([0,0,0])))
        self.assertTrue(np.isinf(union.maximum_over_box([0,0,0],[.01,.01,.01])['upper']))

    def test_union_point_distance_matches_exhaustive_cubes(self):
        rng=np.random.default_rng(2026112620)
        centers=rng.normal(0,.1,(100,3));union=OccupiedUnion(centers)
        for point in rng.normal(0,.1,(100,3)):
            exact=np.linalg.norm(np.maximum(abs(centers-point)-.025,0),axis=1).min()
            self.assertAlmostEqual(union.distance(point),exact,places=12)

    def test_certified_box_extremum_and_containment(self):
        union=OccupiedUnion([[0,0,0]])
        zero=union.maximum_over_box([-.01,-.01,-.01],[.01,.01,.01])
        self.assertEqual(zero['upper'],0.)
        result=union.maximum_over_box([.025,-.01,-.01],[.05,.01,.01])
        self.assertLessEqual(result['lower'],.025+1e-12)
        self.assertGreaterEqual(result['upper'],.025-1e-12)
        self.assertLessEqual(result['upper']-result['lower'],.0001)

    def test_tracking_full_native_column_layout(self):
        states=(np.arange(33212,dtype=np.uint8)%3).reshape(38,38,23)
        raw=tracking_bytes(states,1234567)
        self.assertEqual(len(raw),38*38*63)
        for x,y in [(0,0),(3,17),(37,37)]:
            start=(x*38+y)*63
            self.assertEqual(struct.unpack_from('<dddd',raw,start),(-.95+x*.05,-.95+y*.05,0.,.05))
            self.assertEqual(raw[start+32:start+55],states[x,y].tobytes())
            self.assertEqual(struct.unpack_from('<Q',raw,start+55)[0],1234567)

    def test_native_mask_current_and_legacy_formats(self):
        import tempfile,json
        from pathlib import Path
        from common32 import STUDY
        current=STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'
        indices=load_mask22(current)
        self.assertEqual(len(indices),22)
        self.assertTrue(all(len(r)==3 and all(isinstance(v,int) for v in r) for r in indices))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'mask.json'
            p.write_text(json.dumps(dict(voxels=[list(r) for r in sorted(indices)])))
            self.assertEqual(load_mask22(p),indices)
            p.write_text(json.dumps(dict(voxels=[dict(index=list(r)) for r in sorted(indices)])))
            self.assertEqual(load_mask22(p),indices)
            p.write_text(json.dumps(dict(voxels=[dict(index=list(next(iter(indices))))]*22)))
            with self.assertRaises(ValueError):load_mask22(p)


if __name__=='__main__':unittest.main()
