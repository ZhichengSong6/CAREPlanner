"""Analytic independent fixtures for continuous proof/classification helpers."""
import unittest
import numpy as np
from generate_scenes import Geometry,narrow_crossing,plan

class SceneContract(unittest.TestCase):
    def test_provisional_search_edges_never_replace_final_continuous_proof(self):
        class Uncertifiable:
            oracle=type('Oracle',(),dict(limits=np.tile([-2.,2.],(7,1))))()
            def clearance(self,q,boxes):return np.ones(3)
            def edge(self,a,b,boxes):return None
        a=np.zeros(7);b=a.copy();b[0]=.2
        path,reason=plan(Uncertifiable(),a,b,[],np.random.RandomState(7),budget=25)
        self.assertIsNone(path);self.assertEqual(reason,'budget_exhausted')

    def test_pair_specific_common_motion_and_noncommon_collision(self):
        g=object.__new__(Geometry);g.body_levers=np.ones((1,7));g.internal_levers=np.array([[0.,1.,0.,0.,0.,0.,0.]])
        g.constraint_values=lambda q,b:np.array([.004])
        a=np.zeros(7);b=a.copy();b[0]=1.
        path=g.edge(a,b,[]);self.assertIsNotNone(path);self.assertLessEqual(len(path),129)
        g.constraint_values=lambda q,b:np.array([abs(q[1]-.005)-.001])
        b=a.copy();b[1]=.01
        self.assertIsNone(g.edge(a,b,[]))
    def test_adaptive_proof_accepts_close_but_clear_and_rejects_hidden_collision(self):
        g=object.__new__(Geometry);g.reach=1.
        g.clearance=lambda q,boxes:np.array([.2,.005,.2])
        a=np.zeros(7);b=a.copy();b[0]=.1
        p=g.edge(a,b,[]);self.assertIsNotNone(p);self.assertGreater(len(p),3)
        np.testing.assert_allclose(p[0],a);np.testing.assert_allclose(p[-1],b)
        # Both endpoints clear, but a true negative gap exists at the midpoint.
        g.clearance=lambda q,boxes:np.array([abs(q[0]-.05)-.005,.5,.5])
        self.assertIsNone(g.edge(a,b,[]))

    def test_channel_requires_crossing_between_walls_not_nearby_path(self):
        class Oracle:
            def transforms(self,q):
                t=np.tile(np.eye(4),(len(q),1,1));t[:,:3,3]=q[:,:3];return {'EE_link':t}
        g=type('G',(),dict(oracle=Oracle()))();boxes=np.array([[-.2,0,.5,.1,.2,.2],[.2,0,.5,.1,.2,.2]])
        path=np.zeros((2,7));path[:,1]=[-.3,.3];path[:,2]=.5
        self.assertIsNotNone(narrow_crossing(g,path,boxes,0))
        path[:,0]=.5;self.assertIsNone(narrow_crossing(g,path,boxes,0))

if __name__=='__main__':unittest.main()
