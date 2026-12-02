"""Join actual reference generation, selected initialization, solve outcome and signed owner."""
import argparse,re
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.spatial.transform import Rotation
from round18_protocol import stage
from round18_records import run as retain
from run_round8_regression import load,save
from slow_motion_attribution import messages,rows
from compute_fixed_mount_mask import RobotGeometry
from unknown_distance_tracking import endpoint_transform


def fields(text):return dict(re.findall(r'(\w+)=([^ ]+)',text))


def run(root,tag):
    out=stage(root);matches=list(out.glob('*/metrics/'+tag+'/metrics.json'))
    if len(matches)!=1:raise ValueError('No unique native metrics source')
    folder=matches[0].parent
    metrics=load(folder/'metrics.json');clock=metrics['clock'];lo=clock['arm_clock_ns'];hi=lo+round(clock['target_sim_duration_s']*1e9)
    retain(root,tag);events=[__import__('json').loads(s) for s in (out/'retained'/tag/'native_events.jsonl').open()]
    timeline=load(folder/'window_scores'/(tag+'.json'))['timeline'];plans={int(r['plan']):r for r in timeline['plans']};cycle={};attempts=[];live=[];proposals=[];requests={};scp_ends={};phase_records={};publish_refusals={}
    for event in events:
        text=event['text'];at=event['header_ns']
        if not lo<=at<=hi:continue
        f=fields(text)
        if '[TASK_REQUEST_BEGIN]' in text:requests.setdefault(f['request_id'],{})['begin']=f
        if '[TASK_REQUEST_END]' in text:requests.setdefault(f['request_id'],{})['end']=f
        if '[MONITOR_REFUSAL]' in text and f.get('action')=='raw_not_resubmitted' and f.get('plan'):
            publish_refusals[int(f['plan'])]=dict(at_ns=at,fields=f)
        if '[PLAN_PHASE]' in text and f.get('plan'):
            phase_records.setdefault(int(f['plan']),[]).append(f)
        if '[PLAN_PHASE]' in text and f.get('phase')=='scp_end':
            record=dict(f,status_full=re.search(r'status=(.*?) solved=',text).group(1))
            bucket=scp_ends.setdefault(int(f['plan']),[])
            if record not in bucket:bucket.append(record)
        if '[TA_PLAN]' in text:
            n=int(f['plan']);cycle.setdefault(n,{}).update(plan=n,start_ns=int(f.get('ros_ns',at)),selection=f)
        elif '[TA_REFERENCE]' in text:
            n=int(f['plan']);c=cycle.setdefault(n,dict(plan=n))
            c.update(reference=f)
            # The generation marker is an observed attempt even if the earlier
            # diagnostic TA_PLAN publication was lost. Do not invent a start.
            if 'start_ns' not in c:
                c.update(start_ns=int(f.get('ros_ns',at)),start_source='TA_REFERENCE_generation_marker')
        elif '[TA_ROUTE]' in text:cycle.setdefault(int(f['plan']),{}).update(route=f)
        elif '[HOLD_REENTRY]' in text:attempts.append(dict(at_ns=int(f.get('ros_ns',at)),**f))
        elif '[F1_LIVENESS]' in text:live.append((int(f.get('ros_ns',at)),f))
        elif '[TA_PROPOSAL]' in text:proposals.append(dict(at_ns=at,payload=text.partition('[TA_PROPOSAL] ')[2]))
    rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'))
    with ZipFile(archive) as z:
        summaries=list(messages(z,'local_planner_summary'))
        trackers=sorted(((int(v.get('sample_ros_ns',at)),v) for at,v in messages(z,'tracker_summary')),key=lambda x:x[0])
        targets=list(rows(z,'ee_target_pose'))
        admission=list(messages(z,'candidate_admission_status'))
    # Pre-audit rejections are terminal request outcomes too. The legacy
    # verification_outcome-only parser cannot see them.
    terminal_by_raw={}
    for at,f in admission:
        if f.get('admission_stage') not in ('terminal','rejected','expired','cancelled'):continue
        raw=int(f.get('raw_candidate_stamp_ns',0))
        if raw and (raw not in terminal_by_raw or at<terminal_by_raw[raw][0]):terminal_by_raw[raw]=(at,f)
    for n,p in plans.items():
        raw=p.get('raw_ns')
        if raw in terminal_by_raw:
            at,f=terminal_by_raw[raw];p['admission_terminal']=dict(at_ns=at,fields=f)
            if p.get('verdict_ros_s') is None:
                p['verdict_ros_s']=at/1e9;p['outcome']=f.get('result',f['admission_stage'])
                reason=f.get('reason','')
                p['gate']=('consistency' if 'context' in reason or 'digest' in reason or 'binding' in reason else 'freshness' if 'clock' in reason or 'stale' in reason else f.get('safety_gate','admission'))
                p['admission_rejection_reason']=reason

    statuses={};failure_events={};query_to_plan=defaultdict(set);mult=defaultdict(Counter);unmatched_dual_records=0
    for at,summary in summaries:
        n=int(summary.get('plan_seq',0))
        if lo<=at<=hi:
            statuses[n]=summary
            if summary.get('event')=='scp_failed':failure_events[n]=(at,summary)
            query=int(summary.get('query_stamp_ns',0))
            if query:query_to_plan[query].add(n)
    # These are all simultaneously active families, not an IIS or an invented unique cause.
    last_plan=0
    for event in sorted(events,key=lambda e:e['header_ns']):
        text=event['text'];f=fields(text)
        if '[TASK_REQUEST_BEGIN]' in text:requests.setdefault(f['request_id'],{})['begin']=f
        if '[TASK_REQUEST_END]' in text:requests.setdefault(f['request_id'],{})['end']=f
        if '[PLAN_PHASE]' in text and f.get('plan'):
            phase_records.setdefault(int(f['plan']),[]).append(f)
        if '[PLAN_PHASE]' in text and f.get('phase')=='scp_end':
            record=dict(f,status_full=re.search(r'status=(.*?) solved=',text).group(1))
            bucket=scp_ends.setdefault(int(f['plan']),[])
            if record not in bucket:bucket.append(record)
        if '[TA_PLAN]' in text:last_plan=int(f['plan'])
        if '[QP_ACTIVE_MULTIPLIERS]' in text and lo<=event['header_ns']<=hi:
            identities=query_to_plan[int(f.get('query_stamp_ns',0))]
            if len(identities)!=1:
                unmatched_dual_records+=1;continue
            last_plan=next(iter(identities))
            for row in f.get('rows','').split(','):
                bits=row.split(':')
                if len(bits)>=4:mult[last_plan][bits[2]]+=1
    qp_by_plan=defaultdict(list)
    qp_summary=out/'ta_qp'/tag/'summary.json'
    if qp_summary.exists():
        for stamp,value in load(qp_summary)['per_query'].items():
            matches=query_to_plan[int(stamp)]
            if len(matches)==1:qp_by_plan[next(iter(matches))].append(dict(query_stamp_ns=int(stamp),**value))
    rejected=Counter();seconds=Counter();unresolved_seconds=Counter();generated=selected=signed=0
    actual_signed={int(r['plan']) for r in timeline['trajectories'] if int(r.get('plan',0))>0}
    for n,c in sorted(cycle.items()):
        phases=phase_records.get(n,[])
        phases={tuple(sorted(r.items())):r for r in phases}
        phases=sorted(phases.values(),key=lambda r:int(r.get('ros_ns',0)))
        p=plans.get(n,{});status=statuses.get(n,{});reference=c.get('reference');route=c.get('route',{})
        c.update(timeline=p,latest_summary=status,hard_qp_certificates=qp_by_plan[n],scp_end_records=scp_ends.get(n,[]),phase_records=phase_records.get(n,[]),active_families=dict(mult[n]),generated_reference=bool(reference),
                 signed=n in actual_signed,selected_initialization=route.get('initialization','unrecorded'))
        c['phase_records']=phases
        c['native_publish_refusal']=publish_refusals.get(n)
        if not reference:continue
        generated+=1;selected+=route.get('initialization')=='task_reference';signed+=n in actual_signed
        if n in actual_signed:reason='signed_cycle'
        elif p.get('gate') not in (None,'none','') and p.get('outcome')!='safe':reason='audit/'+str(p.get('gate'))+'/'+str(p.get('outcome'))
        elif any(x['infeasible'] for x in qp_by_plan[n]):reason='scp/hard_infeasible/'+','.join(sorted({f for x in qp_by_plan[n] for f in x['families']}))
        elif n in failure_events:reason='scp/'+str(failure_events[n][1].get('status','unrecorded'))
        elif n in publish_refusals:reason='pre_admission/MonitorStartRefusal.offer/'+publish_refusals[n]['fields'].get('reason','unrecorded')
        elif not route:reason='before_reference_horizon_or_route_ready'
        elif p.get('outcome'):reason=str(p['outcome'])
        else:reason='not_signed/unresolved_native_boundary'
        c['disposition']=reason
        end=p.get('verdict_ros_s',p.get('finish_ros_s'))
        if end is None and n in failure_events:end=failure_events[n][0]/1e9
        duration=None if end is None else max(0.,end-c['start_ns']/1e9)
        c['recorded_cycle_duration_s']=duration
        if reason!='signed_cycle':
            rejected[reason]+=1
            if duration is None:unresolved_seconds[reason]+=1
            else:seconds[reason]+=duration
    # Quantify the executed source using the exact signed-owner -> plan join.
    owners={int(r['exec_ns']):r for r in timeline['trajectories']}
    with np.load(folder/(tag+'_physical.npz')) as z:t,q,dq=z['t_ns'],z['q'],z['dq']
    robot=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');ee,offset,_=endpoint_transform(robot)
    pose=robot.poses([ee],q)[ee]@offset
    tt=np.array([int(r['field.header.stamp']) for r in targets]);order=np.argsort(tt);tt=tt[order]
    tp=np.array([[float(targets[i]['field.pose.position.'+x]) for x in 'xyz'] for i in order]);ix=np.searchsorted(tt,t,'right')-1
    unavailable_goal_samples=int((ix<0).sum())
    keep=ix>=0;t,q,dq,pose,ix=(a[keep] for a in (t,q,dq,pose,ix))
    d=np.linalg.norm(pose[:,:3,3]-tp[ix],axis=1);dt=np.diff(t)/1e9;moving=abs(dq[:-1]).max(axis=1)>.01
    trt=np.array([a for a,v in trackers]);ix=np.searchsorted(trt,t[:-1],'right')-1
    by_time=Counter();by_progress=Counter();segments=[]
    for i in np.flatnonzero(moving):
        if ix[i]<0 or t[i]-trt[ix[i]]>50_000_000:key='unavailable_tracker_owner'
        else:
            tr=trackers[ix[i]][1];owner=owners.get(int(tr.get('execution_stamp_ns',0)),{});plan=int(owner.get('plan',0))
            key=cycle.get(plan,{}).get('selected_initialization','unrecorded_route')
            state=tr.get('source','')+'/'+tr.get('execution_state','')
            if 'stopping' in state.lower() or 'stopped' in state.lower():key='controlled_brake/'+key
        by_time[key]+=dt[i];by_progress[key]+=(d[i+1]-d[i])*100
    hold_gaps=[];start=None;end=None
    for at,f in live:
        held=f.get('holding')=='1' and f.get('outside')=='1' and f.get('plan_running')=='0' and f.get('plan_requested')=='0'
        if held:
            if start is None:start=at
            end=at
        elif start is not None:
            a=[start]+[int(x['at_ns']) for x in attempts if start<=int(x['at_ns'])<=end]+[end]
            hold_gaps.extend((b-a)/1e9 for a,b in zip(a,a[1:]));start=None
    if start is not None:
        a=[start]+[int(x['at_ns']) for x in attempts if start<=int(x['at_ns'])<=end]+[end]
        hold_gaps.extend((b-a)/1e9 for a,b in zip(a,a[1:]))
    result=dict(tag=tag,request_producer_records=requests,request_producer_pairs_complete=sum('begin' in r and 'end' in r for r in requests.values()),independent_scp_end_records=sum(map(len,scp_ends.values())),claimed_cycles=len(cycle),generated_task_references=generated,
        task_reference_selected_initializations=selected,signed_cycles_with_generated_task_reference=signed,
        signed_cycles_with_selected_task_initialization=sum(bool(c['signed']) and c.get('selected_initialization')=='task_reference' for c in cycle.values()),
        generated_but_selected_other_initialization=sum(bool(c.get('generated_reference')) and c.get('selected_initialization')!='task_reference' for c in cycle.values()),
        selected_task_signing_scope='Native final initialization named task_reference and an actual signed owner; generation alone does not count as task-reference signing.',
        refusal_counts=dict(rejected),recorded_refusal_cycle_seconds=dict(seconds),refusals_missing_end_timestamps=dict(unresolved_seconds),cycles=list(cycle.values()),
        task_reference_is_not_the_same_as_final_seed=True,unmatched_dual_records=unmatched_dual_records,proposal_records=proposals,
        movement_by_actual_initialization_s=dict(by_time),progress_by_actual_initialization_cm=dict(by_progress),
        progress_sign='negative means closer',unavailable_goal_samples=unavailable_goal_samples,away_movement_s=float(dt[moving&(np.diff(d)>0)].sum()),
        initial_goal_distance_cm=float(d[0]*100),final_goal_distance_cm=float(d[-1]*100),
        retry_attempts=attempts,retries_queued=sum(x.get('result')=='queued' for x in attempts),
        maximum_no_retry_hold_s=max(hold_gaps,default=0.),hold_scheduler_gate=max(hold_gaps,default=0.)<=5.,
        limitations=['Active multipliers are not an IIS. Missing reject boundaries are kept unresolved.',
            'Executed provenance is the final native initialization name, joined through actual signed owner and plan; producer identities remain in TA_PROPOSAL records.',
            'A scheduling retry may remain blocked by an unchanged safety/ownership gate; queued and attempted are separate.'])
    save(out/'ta'/(tag+'.json'),result)
    print(tag,'generated/selected/signed',generated,selected,signed,'retry_gap',result['maximum_no_retry_hold_s'],flush=True)
    return result

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
