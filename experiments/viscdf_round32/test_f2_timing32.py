"""Logging must preserve original queue, return values and absent old identities."""
import importlib.util,io,json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
p=HERE/'F2_source/F2_1r1/src/care_visibility_cdf/scripts/f2_decision_audit.py'
spec=importlib.util.spec_from_file_location('f2_passive_timing32',p);audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
class Message:
    def serialize(self,b):b.write(b'actual-bundle')
class Stamp:
    def to_nsec(self):return 123
class Reply:
    evidence_instance='actual-map';evidence_revision=17;evidence_stamp=Stamp()
    def serialize(self,b):b.write(b'actual-response')
class Timing(unittest.TestCase):
    def test_original_queue_identity_and_map_are_bound_without_mutation(self):
        with tempfile.TemporaryDirectory()as d,patch.dict(os.environ,CARE_F2_DECISION_AUDIT='true',CARE_VISCDF_AUDIT_DIR=d):
            original={'source':'candidate','identity':{'trajectory_stamp_ns':'99','bundle_seq':3},'generation':7,'points':[[.025,.075,.125]]}
            before=json.dumps(original,sort_keys=True);queued=[]
            class Queue:
                @audit.capture_enqueue
                def add(self,item):queued.append(item);return'enqueued'
            class Node:
                active_set_bundle_topic='/candidate';execution_active_set_bundle_topic='/execution'
                @audit.capture_bundle
                def callback(self,msg,urgent_recovery=False):return Queue().add(original)
            self.assertEqual(Node().callback(Message()),'enqueued')
            self.assertEqual(Queue().add(item=original),'enqueued')
            self.assertIs(queued[0],original);self.assertEqual(json.dumps(original,sort_keys=True),before)
            region={'points':[[.025,.075,.125]]};audit.map_result(region,Message(),Reply())
            self.assertEqual(audit.region_map(region)['revision'],17)
            self.assertIsNone(audit.region_map({'points':region['points']}))
            sentinel=object()
            class Search:
                _latest_measured_q=[0.]*7
                @audit.decision
                def run(self,*args):
                    c=audit.context();self.context=c;return sentinel
            s=Search();trajectory=N(header=N(stamp=Stamp()))
            with audit.origin(original):self.assertIs(s.run(region,trajectory,0.,None,'candidate'),sentinel)
            self.assertEqual(s.context['origin']['identity'],original['identity'])
            self.assertEqual(s.context['map']['instance'],'actual-map')
            self.assertIsNone(audit.context())
            region['points']=[[.025,.075,.175]];self.assertIsNone(audit.region_map(region))
    def test_unique_native_publisher_requires_content_not_nearest_time(self):
        from f2_metrics32 import unique_publisher,request_key
        origin=dict(topic='/candidate',message_sha256='exact',identity=dict(trajectory_stamp_ns='99',bundle_seq=3))
        key=request_key(origin);event={'monotonic_ns':100}
        self.assertIs(unique_publisher(origin,{key:[event]}),event)
        self.assertIsNone(unique_publisher(origin,{key:[event,event]}))
        wrong=dict(origin,message_sha256='different');self.assertIsNone(unique_publisher(wrong,{key:[event]}))
    def test_future_or_different_map_is_not_substituted(self):
        from f2_metrics32 import unique_map_snapshots
        record=dict(instance='m',revision=4,received_wall_ns=100)
        versions={'a':dict(instance='m',revision=4,sha256='h'),'b':dict(instance='m',revision=5,sha256='new')}
        self.assertEqual(unique_map_snapshots(record,[dict(snapshot_key='a',wall_ns=101)],versions),{})
        self.assertEqual(unique_map_snapshots(record,[dict(snapshot_key='b',wall_ns=90)],versions),{})
        self.assertEqual(list(unique_map_snapshots(record,[dict(snapshot_key='a',wall_ns=90)],versions)),['a'])
    def test_legacy_absence_is_not_invented(self):
        with tempfile.TemporaryDirectory()as d,patch.dict(os.environ,CARE_F2_DECISION_AUDIT='true',CARE_VISCDF_AUDIT_DIR=d):
            original={'source':'candidate','identity':None,'generation':8,'points':[[0.,0.,0.]]}
            class Queue:
                @audit.capture_enqueue
                def add(self,item):return'enqueued'
            Queue().add(original)
            with audit.origin(original):self.assertIsNone(audit._local.origin['identity'])
            self.assertIsNone(audit._local.origin)
    def test_failed_audit_cannot_turn_a_successful_map_query_into_exception(self):
        with tempfile.TemporaryDirectory()as d,patch.dict(os.environ,CARE_F2_DECISION_AUDIT='true',CARE_VISCDF_AUDIT_DIR=d):
            self.assertIsNone(audit.map_result({'points':[[0.,0.,0.]]},object(),Reply()))
if __name__=='__main__':unittest.main()
