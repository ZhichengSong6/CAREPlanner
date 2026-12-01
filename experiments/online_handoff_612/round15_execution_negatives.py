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


def analyze(root):
    before=root/STUDY/'612_round14';out=root/STUDY/'612_round15/s3';all_rows=[];counts={}
    for f in sorted(before.glob('*/metrics/*/review_latency_and_reasons.json')):
        tag=f.parent.name;metrics=load(f.parent/'metrics.json');interval=metrics['clock']['arm_clock_ns'];end=interval+60_000_000_000
        native=load(f)['conditions']['execution']['rows'];runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime'
        archive=next(runtime.glob('*live_'+tag+'.zip'))
        with ZipFile(archive) as z:applied=commands(z)
        classified=[]
        for event in native:
            owners=set(event['execution_owners']);at=event['ros_ns']
            after=[x for x in applied if at<x['command_ns']<=end and x['owner'] in owners]
            nonzero=[x for x in after if x['applied_max_rad_s']>1e-6 and x['requested_max_rad_s']>1e-6]
            first=min(nonzero,key=lambda x:x['command_ns']) if nonzero else None
            geometry=event['geometry'];kind=classify(event['condition'] or 'unresolved')
            current=[x for x in applied if x['command_ns']<=at]
            active=max(current,key=lambda x:x['command_ns']) if current else None
            row=dict(tag=tag,**event,category=kind,window_relative_s=(at-interval)*1e-9,
                audited_owner_active_at_rejection=bool(active and active['owner'] in owners),
                tracker_at_rejection=active,subsequent_command_samples=len(after),
                subsequent_nonzero_samples=len(nonzero),first_subsequent_nonzero=first,
                subsequent_nonzero_by_tracker_state=dict(Counter(x['state']+'/'+str(x['source']) for x in nonzero)),
                raw_clearance_m=geometry.get('unified_distance_lower_m'),
                predicted_clearance_m=geometry.get('unified_predicted_min_m'),
                reserve_m=geometry.get('unified_planning_reserve_m'),
                global_online_stop=(kind=='predicted_below_h' and any(
                    x['state']=='EXECUTING' and x['source']=='active_trajectory' for x in nonzero)))
            classified.append(row);all_rows.append(row)
        counts[tag]=dict(Counter(x['category'] for x in classified));save(out/(tag+'.json'),classified)
        print(tag,len(classified),'post-negative nonzero',sum(x['first_subsequent_nonzero'] is not None for x in classified),flush=True)
    stop=[x for x in all_rows if x['global_online_stop']]
    result=dict(total=len(all_rows),counts=counts,rows=all_rows,online_stop=bool(stop),
        stop_events=len(stop),first_stop=min(stop,key=lambda x:(x['tag'],x['ros_ns'])) if stop else None,
        scope='Exact request stamp+sequence joined to Gazebo applied status and recent tracker owner; nonzero STOPPING commands are retained and labelled, not silently excluded.',
        interpretation='User clarification: controlled braking is permitted; only continued nominal EXECUTING/active_trajectory after a predicted<h rejection stops online windows.')
    save(out/'summary.json',result);print('execution negatives',len(all_rows),'online_stop',bool(stop),'stop_events',len(stop),flush=True)
    return result


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);analyze(p.parse_args().workspace)
