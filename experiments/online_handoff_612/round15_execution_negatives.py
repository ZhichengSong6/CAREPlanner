"""Read-only classification and exact command-receipt joins for execution negatives."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from slow_motion_attribution import rows, messages
from run_round8_regression import STUDY, load, save


def classify(condition):
    if condition=='stop_sweep_below_h': return 'predicted_below_h'
    if condition=='tracking_clearance_below_required': return 'inside_r_above_h'
    if any(x in condition for x in ('future','stale','snapshot','state','grid')):return 'freshness_or_map_version'
    if any(x in condition for x in ('mismatch','inconsistent','identity')):return 'consistency'
    if any(x in condition for x in ('timeout','service','compute')):return 'compute_failure_or_timeout'
    return 'other:'+condition


def commands(z):
    request={(int(x['field.header.stamp']),int(x['field.header.seq'])):x for x in rows(z,'actuator_stamped_request')}
    track=sorted(((int(x.get('sample_ros_ns',t)),x) for t,x in messages(z,'tracker_summary')),key=lambda v:v[0])
    ticks=[x[0] for x in track];result=[]
    for x in rows(z,'actuator_watchdog_state'):
        applied=int(x['field.header.stamp']);stamp=int(x['field.command_stamp']);seq=int(x['field.command_sequence'])
        r=request.get((stamp,seq));j=bisect_right(ticks,stamp)-1
        if r is None or j<0 or x['field.mode']!='1' or x['field.clock_fault']!='0':continue
        ts,state=track[j]
        if not 0<=stamp-ts<=50_000_000 or not 0<=applied-stamp<=100_000_000:continue
        velocity=[float(x['field.applied_velocity'+str(k)]) for k in range(7)]
        desired=[float(r['field.velocity'+str(k)]) for k in range(7)]
        if not np.all(np.isfinite(velocity+desired)):raise ValueError('nonfinite command')
        result.append(dict(applied_ns=applied,command_ns=stamp,sequence=seq,
            owner=int(state.get('execution_stamp_ns',0)),tracker_sample_ns=ts,
            state=state.get('execution_state'),source=state.get('source'),
            applied_max_rad_s=max(map(abs,velocity)),requested_max_rad_s=max(map(abs,desired))))
    return result


def legacy_publications(z):
    track=sorted(((int(x.get('sample_ros_ns',t)),x) for t,x in messages(z,'tracker_summary')),key=lambda v:v[0]);ticks=[x[0] for x in track];result=[]
    for r in rows(z,'actuator_command'):
        at=int(r['%time']);j=bisect_right(ticks,at)-1
        if j<0 or not 0<=at-ticks[j]<=50_000_000:continue
        _,state=track[j];speed=max(abs(float(r['field.data'+str(k)])) for k in range(7))
        result.append(dict(applied_ns=None,command_ns=at,sequence=None,owner=int(state.get('execution_stamp_ns',0)),tracker_sample_ns=ticks[j],
            state=state.get('execution_state'),source=state.get('source'),applied_max_rad_s=None,requested_max_rad_s=speed,
            scope='Unstamped actuator-topic publication; receiver application is unavailable'))
    return result


def screen_window(root,tag,study_number=15):
    """Stop subsequent online windows only for continued nominal motion, not braking."""
    runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(runtime.glob('*live_'+tag+'.zip'))
    with ZipFile(archive) as z:
        owners={}
        for _,r in messages(z,'execution_audit_identity'):
            owners.setdefault(r.get('audit_trajectory_stamp_ns'),set()).add(int(r.get('execution_stamp_ns',0)))
        applied=commands(z);violations=[];negatives=[]
        for at,r in messages(z,'execution_vbc_summary'):
            try:predicted=float(r.get('unified_predicted_min_m','nan'))
            except ValueError:continue
            if not predicted<.005:continue
            belonging=owners.get(r.get('trajectory_stamp_ns'),set())
            following=[x for x in applied if x['command_ns']>at and x['owner'] in belonging and
                x['state']=='EXECUTING' and x['source']=='active_trajectory' and
                min(x['applied_max_rad_s'],x['requested_max_rad_s'])>1e-6]
            item=dict(negative_ros_ns=at,audit=r.get('trajectory_stamp_ns'),predicted_m=predicted,
                owners=sorted(belonging),first_nominal_after=min(following,key=lambda x:x['command_ns']) if following else None)
            negatives.append(item)
            if following:violations.append(item)
    out=dict(tag=tag,predicted_below_h_negatives=negatives,nominal_after_negative=violations,
        online_stop=bool(violations),rule='Controlled braking is permitted by user clarification')
    save(root/STUDY/('612_round'+str(study_number))/'s3/new_windows'/(tag+'.json'),out)
    return out


def analyze(root,round_numbers=(14,15),output_round=15,selected_tags=None):
    out=root/STUDY/('612_round'+str(output_round))/'s3';all_rows=[];counts={};outside=[]
    sources=[p for number in round_numbers for p in sorted((root/STUDY/('612_round'+str(number))).glob('*/metrics/*/review_latency_and_reasons.json'))]
    if selected_tags is not None:sources=[p for p in sources if p.parent.name in selected_tags]
    unavailable=[]
    for f in sources:
        if not (f.parent/'metrics.json').exists():continue
        tag=f.parent.name;metrics=load(f.parent/'metrics.json');interval=metrics['clock']['arm_clock_ns'];end=interval+round(metrics['clock'].get('target_sim_duration_s',60.)*1e9)
        if metrics.get('controller_scope'):
            unavailable.append(dict(tag=tag,reason=metrics['controller_scope']))
        native=load(f)['conditions']['execution']['rows'];runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime'
        archive=next(runtime.glob('*live_'+tag+'.zip'))
        with ZipFile(archive) as z:applied=legacy_publications(z) if metrics.get('controller_scope') else commands(z)
        classified=[]
        for event in native:
            owners=set(event['execution_owners']);at=event['ros_ns']
            if output_round==18 and not interval<=at<=end:
                outside.append(dict(tag=tag,event=event,reason='Outside the actual armed task interval; native archive retained'))
                continue
            after=[x for x in applied if at<x['command_ns']<=end and x['owner'] in owners]
            nonzero=[x for x in after if (x['applied_max_rad_s'] is None or x['applied_max_rad_s']>1e-6) and x['requested_max_rad_s']>1e-6]
            first=min(nonzero,key=lambda x:x['command_ns']) if nonzero else None
            geometry=event['geometry'];kind=classify(event['condition'] or 'unresolved')
            current=[x for x in applied if x['command_ns']<=at]
            active=max(current,key=lambda x:x['command_ns']) if current else None
            row=dict(tag=tag,**event,category=kind,window_relative_s=(at-interval)*1e-9,
                audited_owner_active_at_rejection=bool(active and active['owner'] in owners),
                tracker_at_rejection=active,subsequent_command_samples=len(after),
                subsequent_nonzero_samples=len(nonzero),first_subsequent_nonzero=first,
                post_negative_segments=[dict(owner=owner,
                    first_command_relative_s=(min(x['command_ns'] for x in nonzero if x['owner']==owner)-interval)/1e9,
                    last_command_relative_s=(max(x['command_ns'] for x in nonzero if x['owner']==owner)-interval)/1e9,
                    states=dict(Counter(x['state']+'/'+str(x['source']) for x in nonzero if x['owner']==owner)))
                    for owner in sorted(set(x['owner'] for x in nonzero))],
                subsequent_nonzero_by_tracker_state=dict(Counter(x['state']+'/'+str(x['source']) for x in nonzero)),
                raw_clearance_m=geometry.get('unified_distance_lower_m'),
                predicted_clearance_m=geometry.get('unified_predicted_min_m'),
                reserve_m=geometry.get('unified_planning_reserve_m'),
                command_scope='Unstamped publication, not proven receiver application' if metrics.get('controller_scope') else 'Stamped receiver application',
                global_online_stop=(kind=='predicted_below_h' and any(
                    x['state']=='EXECUTING' and x['source']=='active_trajectory' for x in nonzero)))
            classified.append(row);all_rows.append(row)
        counts[tag]=dict(Counter(x['category'] for x in classified));save(out/(tag+'.json'),classified)
        print(tag,len(classified),'post-negative nonzero',sum(x['first_subsequent_nonzero'] is not None for x in classified),flush=True)
    stop=[x for x in all_rows if x['global_online_stop']]
    result=dict(total=len(all_rows),counts=counts,rows=all_rows,online_stop=bool(stop),
        outside_task_interval=outside,
        unavailable_transports=unavailable,
        stop_events=len(stop),first_stop=min(stop,key=lambda x:(x['tag'],x['ros_ns'])) if stop else None,
        scope='Exact request stamp+sequence joined to Gazebo applied status and recent tracker owner; nonzero STOPPING commands are retained and labelled, not silently excluded.',
        interpretation='User clarification: controlled braking is permitted; only continued nominal EXECUTING/active_trajectory after a predicted<h rejection stops online windows.')
    save(out/'summary.json',result);print('execution negatives',len(all_rows),'online_stop',bool(stop),'stop_events',len(stop),flush=True)
    return result


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);analyze(p.parse_args().workspace)
