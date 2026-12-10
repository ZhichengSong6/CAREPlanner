"""Replay exact dev-A native feedback into the actual old/proposed callbacks."""
import ast,copy,sys,threading,types
from common31 import *

def callback(path,new_event=False):
    module=ast.parse(Path(path).read_text());cls=next(n for n in module.body if isinstance(n,ast.ClassDef)and n.name=='BlockerAwareVisibilityAcquisitionWaypointNode')
    body=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='_final_recovery_feedback_cb'))
    if new_event:
        changed=0
        for node in ast.walk(body):
            if isinstance(node,ast.Compare)and len(node.comparators)==1 and isinstance(node.comparators[0],ast.Constant)and node.comparators[0].value=='repair_candidate_replacement_exhausted_hold':
                node.ops=[ast.In()];node.comparators=[ast.Tuple(elts=[ast.Constant('repair_candidate_replacement_exhausted_hold'),ast.Constant('repair_qp_candidate_exhausted_hold')],ctx=ast.Load())];changed+=1
        assert changed==1
    scope=dict(os=os);exec(compile(ast.fix_missing_locations(ast.Module(body=[body],type_ignores=[])),str(path),'exec'),scope)
    return scope[body.name]

def actor():
    return types.SimpleNamespace(_final_recovery_lock=threading.RLock(),_frontier_lock=threading.RLock(),
        _final_recovery_feedback_count=0,_final_recovery_latest_feedback_seq=-1,_frontier_feedback_token='',_frontier_feedback_seq=-1,_frontier_feedback_failures=0,_frontier_cache_key=None,
        _safe_stall_recovery_enabled=False,_final_recovery_enabled=False,_final_recovery_nonhold_feedback_count=0,_final_recovery_pending=None,_final_recovery_preserved_pending_count=0,_final_recovery_hold_feedback_count=0,_final_recovery_latest_seq=-1,_final_recovery_active_request=None)

def run():
    manifest=json.loads((OUT/'c/native_F1_pyfix_scope2.json').read_text());relative='src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py';path=Path(manifest['source_tree'])/relative;assert sha(path)==manifest['changed_sources'][relative]
    candidate=Path(__file__).parent/'F1_source'/relative
    old=callback(path);new=callback(candidate);inputs=json.loads((OUT/'F1prime/actual_feedback_replay_inputs.json').read_text());assert inputs['only_devA']
    recorder=types.ModuleType('f1_decision_audit');records=[];recorder.record=lambda kind,**fields:records.append(dict(kind=kind,**fields));sys.modules['f1_decision_audit']=recorder
    previous=os.environ.get('CARE_F1_EXHAUSTION_RECOVERY');rows=[];negatives=0
    try:
        os.environ['CARE_F1_EXHAUSTION_RECOVERY']='true'
        for row in inputs['rows']:
            if row['event']!='repair_qp_candidate_exhausted_hold':continue
            assert row['index']in(19,20,36)and row['tag'].startswith('c641f1g')
            text=row['raw_message'];assert hashlib.sha256(text.encode()).hexdigest()==row['raw_message_sha256'];a=actor();b=actor();old(a,types.SimpleNamespace(data=text));new(b,types.SimpleNamespace(data=text))
            assert a._final_recovery_pending is None and b._final_recovery_pending is not None
            rows.append(dict(tag=row['tag'],index=row['index'],sim_s=row['sim_s'],raw_message_sha256=row['raw_message_sha256'],old_pending=None,new_pending=list(b._final_recovery_pending)))
            for old_part,new_part in [('repair=1','repair=0'),('probe=0','probe=1'),('event=repair_qp_candidate_exhausted_hold','event=state_evidence_retry_exhausted_hold')]:
                assert old_part in text;bad=actor();new(bad,types.SimpleNamespace(data=text.replace(old_part,new_part,1)));assert bad._final_recovery_pending is None;negatives+=1
            bad=actor();bad._final_recovery_latest_feedback_seq=int(row['fields']['plan_seq'])+1;new(bad,types.SimpleNamespace(data=text));assert bad._final_recovery_pending is None;negatives+=1
            os.environ['CARE_F1_EXHAUSTION_RECOVERY']='false';bad=actor();new(bad,types.SimpleNamespace(data=text));assert bad._final_recovery_pending is None;negatives+=1;os.environ['CARE_F1_EXHAUSTION_RECOVERY']='true'
        assert len(rows)==5
    finally:
        if previous is None:os.environ.pop('CARE_F1_EXHAUSTION_RECOVERY',None)
        else:os.environ['CARE_F1_EXHAUSTION_RECOVERY']=previous
    result=dict(qualified=True,cwd=os.getcwd(),wall_ns=time.time_ns(),source_file=str(path),source_sha256=sha(path),candidate_file=str(candidate),candidate_sha256=sha(candidate),rows=rows,negative_cases=negatives,actual_callback_AST_replayed=True,only_change_is_event_name_coverage=True,callback_only_queues_recovery=True,no_robot_motion_or_model_query=True,devB_or_test_data_used=False)
    label='project'if os.getcwd()==str(ROOT)else'worktree';assert os.getcwd()in(str(ROOT),str(WORKTREE));save(OUT/'F1prime/checks'/('feedback_replay_'+label+'.json'),result)
    print('F1_FEEDBACK_REPLAY_PASS',len(rows),'old0/new5; negative',negatives,os.getcwd(),flush=True)
if __name__=='__main__':run()
