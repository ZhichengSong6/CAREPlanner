"""Replay retained native messages through the enrolled adapter and policy.

Functional replay only: no simulator, publisher, new ray labels or arrival claim.
Native CSV has simulation stamps, so callback delivery is replayed in order;
the real monotonic timeout path is exercised separately without acceleration.
"""
import argparse,csv,io,sys,threading,types
import numpy as np
from round26_common import *

def run(version):
    manifest=OUT/'c'/('native_EtP_'+version+'.json');m=json.loads(manifest.read_text());tree=Path(m['source_tree'])
    fallback=ROOT/'.runtime_tmp/c636ra002e2retry1/baseline/fixed/runtime'
    sys.path[:0]=[str(tree/'src/care_visibility_cdf/scripts'),str(tree/'src/egocentric_arm_planner/scripts'),
        str(fallback/'src/care_visibility_cdf/scripts'),str(fallback/'src/care_confidence_map/scripts'),
        str(ROOT/'devel/lib/python3/dist-packages'),'/opt/ros/noetic/lib/python3/dist-packages','/usr/lib/python3/dist-packages']
    os.environ.update(CARE_ETP_BASELINE='true',CARE_ETP_NATIVE_CACHE=m['EtP_native_cache'],
        ROS_PACKAGE_PATH=str(fallback/'src')+':/opt/ros/noetic/share')
    import rospy
    from std_msgs.msg import String
    from etp_native_adapter import selector_class
    from etp_policy import EtPPolicy
    from etp_receipt_rules import WAIT_LIMIT_WALL_S,RULE_SHA256
    from etp_geometry_oracle import Oracle
    Port=selector_class(object).NativePort;rows=[];inputs=[]
    limits=Oracle().limits
    for tag in ('c637etp010e1retry1','c637etp010e1retry2'):
        folder=R27/'windows'/tag;vf=folder/'viscdf_audit'
        prepared=json.loads((folder/'prepared.json').read_text());native=Path(prepared['folder'])/'baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime'/('phase_e_goal_010_live_'+tag)/'run'
        progress=vf/'etp_progress.jsonl';events=[json.loads(l)for l in progress.read_text().splitlines()]
        emissions=next(vf.glob('target_emissions_*.jsonl'));targets=[json.loads(l)for l in emissions.read_text().splitlines()]
        files=[progress,emissions,native/'observation_candidate_identity.csv',native/'verification_outcome.csv']
        messages=[]
        for kind,path in [('identity',files[2]),('outcome',files[3])]:
            with path.open()as f:
                for r in csv.DictReader(f):
                    text=','.join([r.get('field.data','')]+r.get(None,[]));messages.append((int(r['%time']),kind,text))
        messages.sort(key=lambda r:(r[0],r[1]=='outcome'))
        start=next(e for e in events if e['kind']=='decision_started')
        requests=[e for e in events if e['kind']=='native_replan_requested']
        for req in requests:
            if 'request_stamp_ns'not in req:
                req=dict(req,request_stamp_ns=req['ros_ns'],replay_bound_scope='Conservative recorded post-publication request event; original prepublication stamp was not retained')
                requests[requests.index(next(r for r in requests if r['event_sequence']==req['event_sequence']))]=req
        old_failures=[];submissions=[]
        def port(request):
            p=Port.__new__(Port);p.cv=threading.Condition();p.contexts={};p.outcomes={};p.receipt=None
            p.phase=request['phase'];p.phase_reply=None;p.sequence=request['native_option_sequence']
            p.policy=types.SimpleNamespace(sequence=start['sequence']);p.check_cancel=lambda:None;p.progress=lambda r:None
            p.pending=dict(phase=p.phase,stamp_ns=request['request_stamp_ns'],token=None,published_binding_verified=False)
            return p
        for req in requests:
            p=port(req);published=None
            if req['phase']=='goal':
                reply=next((e['receipt']for e in events if e['kind']=='native_phase_reply'and e['receipt']['sequence']==p.sequence),None)
                p.phase_reply=reply
            else:
                published=next(t for t in targets if t.get('observation_token')and t['ros_ns']<=req['ros_ns']
                    and t['ros_ns']>=req['ros_ns']-100_000_000)
                selected=next(e for e in events if e['kind']=='exploration_signoff_started')
                candidate=next(e['candidate']for e in events if e['kind']=='candidate_completed'
                    and e['candidate']['index']==selected['candidate_index'])
                q=np.asarray(candidate['q'])
                if not np.array_equal(q,np.asarray(published['q'])):raise RuntimeError('Recorded candidate and actual published pose differ')
                region=next(l for l in published['labels']if l.startswith('care_region_v1_'))
                actual=dict(q_vis=published['q'],region_token=region,observation_token=published['observation_token'])
                assert not p.bind_published_target(actual,q+1e-5,region)
                assert p.bind_published_target(actual,q,region)
                old_failures.append(dict(prepublication_token=req.get('observation_token'),
                    actual_published_token=published['observation_token'],old_binding_matches=False,
                    old_optional_context_absent=tag.endswith('retry1')))
            for ns,kind,text in messages:
                if ns<req['request_stamp_ns']:continue
                getattr(p,kind)(String(data=text))
                if p.receipt is not None:break
            began=time.monotonic();result=p.await_receipt(WAIT_LIMIT_WALL_S,p.pending.get('token'))
            submissions.append(dict(phase=req['phase'],original_request=req,receipt=result,
                actual_postpublication_target=published,wait_replay_wall_s=time.monotonic()-began,
                classification='signed'if result['accepted']else'unsigned',hanging=False))
        # Replay the complete original policy using retained candidate scores,
        # filters and native receipts. No missing native acceptance is invented.
        batch=[e['candidate']for e in events if e['kind']=='candidate_completed']
        keyed={tuple(r['q']):r for r in batch};policy=EtPPolicy(limits)
        def recorded(q):
            if tuple(q)not in keyed:raise RuntimeError('Replay requested an unrecorded candidate')
            return keyed[tuple(q)]
        goal=next(r['receipt']for r in submissions if r['phase']=='goal')
        exploration=next(r['receipt']for r in submissions if r['phase']=='exploration')
        original_pose=next(r['actual_postpublication_target']['q']for r in submissions if r['phase']=='exploration')
        unobserved=[]
        def exploration_receipt(candidate):
            if np.array_equal(np.asarray(candidate['q']),np.asarray(original_pose)):return exploration
            # The old run hung before these later submissions. Exercise the
            # timeout branch without inventing an old native reply or reusing
            # the first candidate's rejection for another target.
            absent=port(requests[-1]);absent.pending['stamp_ns']=max(x[0]for x in messages)+1
            result=absent.await_receipt(WAIT_LIMIT_WALL_S,None)
            unobserved.append(dict(q=candidate['q'],receipt=result,
                scope='Unobserved later policy branch, no new motion/submission or native reply fabricated'))
            return result
        begun=time.perf_counter_ns()
        decision=policy.decide(np.asarray(start['q']),lambda:start['sim_s'],start['map_identity'],
            lambda:goal,lambda q:recorded(q)['filter'],lambda q,map_id:recorded(q)['G'],
            exploration_receipt,lambda q:False)
        policy_wall_s=(time.perf_counter_ns()-begun)/1e9
        # Unmatched messages must terminate using the actual1s wall wait.
        timed=port(requests[-1]);began=time.monotonic();timeout=timed.await_receipt(WAIT_LIMIT_WALL_S,None)
        elapsed=time.monotonic()-began
        assert timeout['reason']=='native_signoff_receipt_timeout'and WAIT_LIMIT_WALL_S<=elapsed<WAIT_LIMIT_WALL_S+.5
        rows.append(dict(tag=tag,submissions=submissions,old_hang_reproduced=bool(old_failures),old_binding_failures=old_failures,
            completed_exploration_decisions=1,policy_decision=decision,policy_replay_wall_s=policy_wall_s,
            unobserved_later_policy_timeout_branches=unobserved,
            missing_receipt_timeout_wall_s=elapsed,timeout_path_verified=True))
        inputs.extend(dict(file=str(p),sha256=sha(p))for p in files)
        print('REPLAY',tag,'submissions',len(submissions),'complete decision',decision['action'],'timeout_s',round(elapsed,3),flush=True)
    receipt=dict(qualified=all(r['completed_exploration_decisions']>=1 and r['timeout_path_verified']for r in rows),
        version=version,manifest_sha256=sha(manifest),source_sha256=sha(__file__),rule_sha256=RULE_SHA256,
        rows=rows,inputs=inputs,scope='Offline native-message functional and policy replay; retained candidate/map decisions reused; no online success, timing or safety qualification claimed')
    save(OUT/'ETP/replay'/('result_'+version+'.json'),receipt)
    save(OUT/'qualification/REPLAY.json',dict(qualified=receipt['qualified'],receipt_sha256=sha(OUT/'ETP/replay'/('result_'+version+'.json')),manifest_sha256=sha(manifest)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('version');a=p.parse_args()
    with allocation('EtP retained native message replay; no Gazebo'):run(a.version)
