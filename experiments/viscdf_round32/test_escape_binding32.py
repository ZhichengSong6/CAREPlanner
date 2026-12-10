"""Actual certificate binding counterexamples, without ROS processes."""
import copy,importlib.util,json,math,unittest
from pathlib import Path
from types import SimpleNamespace as N
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('escape_binding32',HERE/'F2_source/F2_1r1/src/egocentric_arm_planner/scripts/escape_binding32.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
class Stamp:
    def __init__(self,n):self.n=n;self.secs=n//10**9;self.nsecs=n%10**9
    def to_nsec(self):return self.n

def fixture():
    q=[.1*j for j in range(7)];names=['j'+str(j)for j in range(7)]
    candidate=N(header=N(seq=21,stamp=Stamp(900_000_000),frame_id='base_link'),joint_names=names,points=[N(time_from_start=Stamp(0),positions=q,velocities=[0.]*7,accelerations=[],effort=[]),N(time_from_start=Stamp(350_000_000),positions=[x+.01 for x in q],velocities=[0.]*7,accelerations=[],effort=[])])
    e=dict(schema=32,kind='stationary_monotone_initial_escape',trajectory_stamp_ns='900000000',content_sha256=b.content_hash(candidate),request_session='s',request_sequence=1,map_instance='m',map_stamp_ns='980000000',measured_stamp_ns='980000000',measured_q=q,joint_names=names,points=[dict(point=[.025,.025,.025],floor_m=.008,start_m=.008,end_m=.009)])
    state=dict(zip(names,q));v=dict.fromkeys(names,0.)
    return candidate,e,state,v
class Binding(unittest.TestCase):
    def check(self,c,e,state,v,now=1_000_000_000,stamp=990_000_000,actuator=990_000_000):
        return b.validate(json.dumps(e),c,now,stamp,state,v,actuator,v,('s',1))
    def test_exact(self):
        c,e,s,v=fixture();self.assertEqual(self.check(c,e,s,v)['schema'],32)
    def test_ros_header_seq_excluded_but_content_included(self):
        c,e,s,v=fixture();c.header.seq+=1;self.check(c,e,s,v)
        c.points[-1].positions[0]+=.001
        with self.assertRaises(ValueError):self.check(c,e,s,v)
    def test_stale_identity_floor_and_drift(self):
        for change in ('stamp','business','map','floor','dup_point','nonfinite','pose','velocity','names'):
            c,e,s,v=fixture()
            if change=='stamp':e['trajectory_stamp_ns']='1'
            if change=='business':e['request_sequence']=2
            if change=='map':e['map_stamp_ns']='900000000'
            if change=='floor':e['points'][0]['floor_m']=.004999
            if change=='dup_point':e['points']*=2
            if change=='nonfinite':e['points'][0]['floor_m']=float('nan')
            if change=='names':e['joint_names']=list(reversed(e['joint_names']))
            if change=='pose':s['j0']+=1e-12
            if change=='velocity':v['j2']=.001
            with self.subTest(change=change),self.assertRaises(ValueError):self.check(c,e,s,v)
    def test_old_schema_not_new_authority(self):
        c,e,s,v=fixture();e['schema']=2
        with self.assertRaises(ValueError):self.check(c,e,s,v)
    def test_unbound_fields(self):
        c,e,s,v=fixture()
        for field in ('positions','velocities','accelerations','effort'):
            z=copy.deepcopy(c);setattr(z.points[-1],field,[1.]*7)
            self.assertNotEqual(b.content_hash(z),e['content_sha256'])
        z=copy.deepcopy(c);z.points[-1].time_from_start=Stamp(350000001);self.assertNotEqual(b.content_hash(z),e['content_sha256'])
    def test_forwarding_delegates_native_commit_and_binds_suffix_owner(self):
        import contextlib,os,sys
        from unittest.mock import patch
        c,e,state,v=fixture();published=[]
        class String:
            def __init__(self,data):self.data=data
        class Publisher:
            def __init__(self,*a,**k):pass
            def publish(self,msg):published.append(json.loads(msg.data))
        rospy=N(Publisher=Publisher,Time=N(now=lambda:Stamp(1_000_000_000)))
        class Actor:
            def __init__(self):
                self.execution_audit_identity_topic='/identity'
                self._outstanding=c;self._outstanding_diag={'transfer_key':('s',1)}
                self._admission_boot_id='s';self._outstanding_seq=1
                self._latest_measured_stamp_ns=990_000_000
                self._latest_measured_q_by_name=state;self._latest_measured_velocity_by_name=v
                self._latest_actuator_stamp_ns=990_000_000;self._latest_actuator_velocity=v
                self.calls=[]
            def _state_guard(self,*a):return contextlib.nullcontext()
            def _shell_commit_valid_locked(self,*a):return 'legacy'
            def _publish_committed(self,msg,source,age):
                self.calls.append(('commit',msg.header.stamp.to_nsec()))
                self._publish_execution_audit(msg,msg.header.stamp.to_nsec())
            def _publish_execution_audit(self,msg,owner):self.calls.append(('audit',owner))
        with patch.dict(os.environ,CARE_F2_INITIAL_ESCAPE='true'),patch.dict(sys.modules,{'rospy':rospy,'std_msgs':N(),'std_msgs.msg':N(String=String)}):
            b.install(Actor);actor=Actor();detail={}
            self.assertTrue(actor._shell_commit_valid_locked(json.dumps(e),900_000_000,Stamp(1_000_000_000),detail))
            committed=copy.deepcopy(c);committed.header.stamp=Stamp(999_000_000)
            actor._publish_committed(committed,'candidate_verified_safe_committed',0.)
            suffix=copy.deepcopy(committed);suffix.header.stamp=Stamp(1_000_000_001);suffix.points=suffix.points[1:]
            actor._publish_execution_audit(suffix,999_000_000)
            self.assertEqual(actor.calls,[('commit',999_000_000),('audit',999_000_000),('audit',999_000_000)])
            self.assertEqual(published[-1]['execution_owner_ns'],'999000000')
            self.assertEqual(published[-1]['audit_content_sha256'],b.content_hash(suffix))
            self.assertEqual(published[-1]['content_sha256'],b.content_hash(c))
            self.assertEqual(actor._shell_commit_valid_locked('{"schema":2}',0,Stamp(0),{}),'legacy')

    def test_actual_commit_event_records_the_published_owner(self):
        import tempfile,os
        from unittest.mock import patch
        c,e,state,v=fixture();c.header.stamp=Stamp(999_000_000)
        actor=N(_f2_owners={999_000_000:e})
        with tempfile.TemporaryDirectory()as directory,patch.dict(os.environ,CARE_F2_INITIAL_ESCAPE='true',CARE_F2_ESCAPE_EVIDENCE_FILE=str(Path(directory)/'native')):
            b.note_committed(actor,c)
            row=json.loads((Path(directory)/'native_continuity.jsonl').read_text())
            self.assertEqual(row['event'],'committed_escape')
            self.assertEqual(row['execution_owner_ns'],'999000000')
            self.assertEqual(row['content_sha256'],b.content_hash(c))

    def test_duplicate_JSON_rejected(self):
        with self.assertRaises(ValueError):json.loads('{"schema":32,"schema":2}',object_pairs_hook=b.unique)
if __name__=='__main__':unittest.main()
