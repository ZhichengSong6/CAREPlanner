"""Independent c-component keeps native UNKNOWN priority and all motion guards."""
import ast,hashlib,importlib.util,os,sys,threading,types,unittest
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
HERE=Path(__file__).resolve().parent
NEW=HERE/'F2_source/F2_3'
OLD=HERE/'F1_source'
REL='src/care_visibility_cdf/scripts/'

def method(text,name):
    n=next(n for n in ast.walk(ast.parse(text))if isinstance(n,ast.FunctionDef)and n.name==name)
    return ast.dump(n,include_attributes=False)

class Components(unittest.TestCase):
    def module(self):
        spec=importlib.util.spec_from_file_location('f2_obstacle_c_test',NEW/REL/'f1_obstacle_observation.py')
        m=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,f1_decision_audit=types.SimpleNamespace(record=Mock())):spec.loader.exec_module(m)
        return m
    def test_original_c_and_native_queue_fix_are_reused_exactly(self):
        for name in ['f1_obstacle_observation.py','f1_decision_audit.py']:
            self.assertEqual((NEW/REL/name).read_bytes(),(OLD/REL/name).read_bytes())
        name='vbc_blocker_aware_acquisition_impl.py'
        for fn in ['_gcdf_recovery_event_cb','_process_gcdf_recovery_event']:
            self.assertEqual(method((NEW/REL/name).read_text(),fn),method((OLD/REL/name).read_text(),fn))
    def test_geometry_unknown_classification_never_includes_occupied_or_known(self):
        m=self.module();r=types.SimpleNamespace(valid=True,clock_fault=False,resolution=.05,
            inside_map=[True]*3,confidence_now=[0.,1.,0.],occupancy=[0.,0.,1.])
        self.assertEqual(m.unknown_points([[1,0,0],[2,0,0],[3,0,0]],r,.5),[[1,0,0]])
        r.resolution=.025
        with self.assertRaises(ValueError):m.unknown_points([[1,0,0]],r,.5)
        self.assertEqual(len(m.neighborhood([[0,0,0]])),26)
    def test_disabled_component_returns_no_advisory(self):
        with patch.dict(os.environ,CARE_F1_OBSTACLE_OBSERVATION='false'):
            self.assertIsNone(self.module().attach(object()))
    def process(self,accept):
        m=self.module();stamp=1000000023;key=(1,23);S=types.SimpleNamespace
        node=S(confidence_query_service='/confidence',seen_threshold=.5,
            _gcdf_recovery_lock=threading.Lock(),_gcdf_recovery_trajectory_cache={key:object()},
            _processed_gcdf_recovery_stamps=set())
        def cb(msg,**kw):
            self.assertTrue(kw['f1_advisory']);self.assertEqual(kw['f1_map_context']['instance'],'real-snapshot')
            return accept
        node._gcdf_recovery_event_cb=Mock(side_effect=cb)
        node._process_gcdf_recovery_event=Mock(side_effect=lambda:node._processed_gcdf_recovery_stamps.add(key))
        actor=m.ObstacleObservation.__new__(m.ObstacleObservation);actor.node=node;actor.lock=threading.Lock()
        actor.pending=dict(audited_stamp_ns=stamp,raw_stamp_ns=1,sequence=2,known_points=[[0,0,0]],sweep_s=.1,timestep=1)
        actor.handled=set()
        def query(req):
            n=len(req.points);return S(valid=True,clock_fault=False,resolution=.05,inside_map=[True]*n,
                confidence_now=[0.]*n,occupancy=[0.]*n,instance='real-snapshot',epoch=1,revision=2,
                snapshot_stamp=S(to_nsec=lambda:3),map_update_stamp=S(to_nsec=lambda:2))
        actor.query=query
        modules={'rospy':S(),'geometry_msgs.msg':S(Point=lambda *v:v),
            'care_confidence_map.srv':S(QueryConfidenceSnapshotRequest=lambda:S()),
            'std_msgs.msg':S(Float64MultiArray=lambda **kw:S(**kw))}
        with patch.dict(sys.modules,modules):actor.process()
        return actor,node
    def test_native_pending_work_defers_advisory_without_motion(self):
        actor,node=self.process(False)
        self.assertIsNotNone(actor.pending);self.assertEqual(actor.handled,set())
        node._process_gcdf_recovery_event.assert_not_called()
    def test_accepted_advisory_uses_original_native_generation(self):
        actor,node=self.process(True)
        self.assertIsNone(actor.pending);self.assertEqual(actor.handled,{1000000023})
        node._process_gcdf_recovery_event.assert_called_once_with()
    def test_no_native_planner_guard_change_and_failed_escape_disabled(self):
        previous=HERE/'F2_source/F2_1r1'
        for p in previous.rglob('*'):
            if p.is_file()and p.suffix in ('.cpp','.hpp','.inc'):
                self.assertEqual(p.read_bytes(),(NEW/p.relative_to(previous)).read_bytes())
        from f2_deploy32 import flags_for
        enabled,disabled=flags_for('F2_3')
        self.assertIn('CARE_F1_OBSTACLE_OBSERVATION',enabled)
        self.assertIn('CARE_F2_INITIAL_ESCAPE',disabled)
        for key in ['CARE_F1_EXHAUSTION_RECOVERY','CARE_F1_OCCUPIED_CANDIDATES','CARE_OCCUPIED_VOLUME_QP_ENABLED']:
            self.assertIn(key,disabled)

if __name__=='__main__':unittest.main()
