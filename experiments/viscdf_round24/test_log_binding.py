"""Regression: repeated candidate stamps may not select a neighboring receipt."""
import sys,unittest
from round24_common import WORKTREE
sys.path.insert(0,str(WORKTREE/'src/care_visibility_cdf/scripts'))
from direct_identity import bind
from viscdf_filter_audit import binding

class Binding(unittest.TestCase):
    def test_repeated_candidate_exact_evaluations(self):
        node='/selector';summaries=[];links=[];receipts=[]
        for evaluation,query,sha in [(1,2,'aaa'),(2,4,'bbb')]:
            summaries.append(dict(node=node,fields=dict(map_audit_pid='10',map_audit_evaluation=str(evaluation),map_audit_query=str(query),trajectory_stamp_ns='123')))
            links.append(dict(node=node,pid=10,evaluation=evaluation,query_sequence=query,candidate_stamp_ns=123))
            receipts.append(dict(receipt=dict(node=node,pid=10,sequence=query,candidate_stamp_ns=123,request_sha256='req',response_sha256='res'),snapshot_key=sha,snapshot_sha256=sha))
        result=bind(summaries,links,receipts)
        self.assertTrue(result['passed']);self.assertEqual([r['snapshot_sha256'] for r in result['rows']],['aaa','bbb'])
        links[1]['query_sequence']=2
        self.assertFalse(bind(summaries,links,receipts)['passed'])
    def test_receipt_stays_with_sensor_and_points(self):
        r=dict(pid=10,sequence=1,sensor_id=3,q=[0.]*7,points=[[.2,.1,.3]],fov_pass=True,los_pass=True,final_pass=True)
        self.assertTrue(binding(r,[0.]*7,[[.2,.1,.3]],3,[1]*7)['valid'])
        self.assertFalse(binding(r,[0.]*7,[[.2,.1,.35]],3,[1]*7)['valid'])
        self.assertFalse(binding(r,[0.]*7,[[.2,.1,.3]],4,[1]*7)['valid'])
        self.assertFalse(binding(None,[0.]*7,[[.2,.1,.3]],3,[1]*7)['valid'])
        q=[0.]*6+[2.]
        self.assertTrue(binding(r,q,[[.2,.1,.3]],3,[1]*6+[0])['valid'])

if __name__=='__main__':unittest.main()
