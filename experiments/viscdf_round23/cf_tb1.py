"""Candidate TB1 counterfactuals; exact new receipt identities, no nearest-map join.

Old windows provide the two requested publication-time snapshots. They are
diagnostic conventions, not a full callback replay or an aging-monotone proof.
"""
import csv
import json
from pathlib import Path
import sys
import time
import zipfile
from functools import lru_cache
import numpy as np
from round23_common import ROOT,OUT,OLD,STUDY,F0_SOURCE,WINDOWS,save,sha
from command_proof import WIRE
from tb1_forecast import Forecast
from cf_inputs import native_state

NEW=['c633lsan002e1retry3','c633lsan015n1','c633lho025e1','c633lho022e1','c633lho019e1','c633lho005d1','c633lho005n1','c633lho007n1','c633lho015d1']
XG=['c629exg014e'+str(i) for i in (1,2,3)]

def records(path):return [json.loads(line) for line in Path(path).open() if line.strip()]

def context(tag):
    if tag in NEW or tag in WINDOWS:
        folder=(OUT if tag in NEW else OLD)/'windows'/tag;result=json.loads((folder/'result.json').read_text())
        summary=json.loads(Path(result['native_summary_path']).read_text());clock=result['clock']
    else:
        folder=STUDY/'612_round19/retained'/tag
        with zipfile.ZipFile(folder/'minimal_raw.zip') as z:clock=json.loads(z.read('task_clock.json'))
        summary_path=ROOT/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/phase_e_r1_mainline_30'/('live_'+tag)/'case_summaries/phase_e_goal_014.json'
        summary=json.loads(summary_path.read_text());result=dict(arrival_sim_s=summary['time_to_success_s'])
    start=int(clock['arm_clock_ns']);end=int(summary['benchmark_window']['start_ros_ns'])+round(summary['time_to_success_s']*1e9)
    save(OUT/'CF'/tag/'native_case_summary.json',summary)
    return folder,start,end,np.asarray(summary['goal_position']),clock

def delay_bound():
    values=[];unpublished=0;total=0
    for tag in NEW:
        join=json.loads((OUT/'windows'/tag/'map_receipt_join.json').read_text())
        for row in join['rows']:
            total+=1
            if row['publication_to_use_ns'] is None:unpublished+=1
            else:values.append(row['publication_to_use_ns'])
    delta=max(0,max(values));save(OUT/'CF/delay_bound.json',dict(delta_ns=delta,joined_receipts=total,
        receipts_without_ROS_publication=unpublished,negative_signed_delays=sum(v<0 for v in values),
        scope='Observed maximum signed ROS publication->client-use delay for versions with a recorded publication. Private query views can be used before publication or never published. This is not a certified worst-case network latency.'))
    return delta

def ordered_history(times,velocities,state_stamp):
    times=np.asarray(times,np.int64);velocities=np.asarray(velocities,float)
    if not len(times) or np.any(np.diff(times)<0):raise RuntimeError('Absent or time-reversed issued history')
    keep=np.r_[times[1:]!=times[:-1],True];times=times[keep];velocities=velocities[keep]
    first=np.searchsorted(times,state_stamp,side='right')-1
    if first<0:raise RuntimeError('No issued command preceding the measured state')
    return np.ascontiguousarray(times[first:]),np.ascontiguousarray(velocities[first:])

class NewInputs:
    def __init__(self,tag,folder,grids,grid_stamps):
        self.folder=folder;parts=[np.fromfile(file,WIRE) for file in (folder/'command_audit').glob('commands_*.bin')]
        all_rows=np.concatenate(parts);self.commands=all_rows[all_rows['stage']==3];self.commands.sort(order='end')
        self.hardware=all_rows[all_rows['stage']==7];self.hardware.sort(order='sim')
        pairs=np.genfromtxt(OUT/'windows/timing'/tag/'clock_pairs.csv',delimiter=',',names=True,dtype=np.int64)
        offset=pairs['wall_unix_ns']-pairs['monotonic_ns'];self.offset_low=int(offset.min())-5_000;self.offset_high=int(offset.max())+5_000
        self.uses=[row for row in json.loads((folder/'map_receipt_join.json').read_text())['rows'] if row['receipt']['node']=='/trajectory_vbc_selector_node']
        self.uses.sort(key=lambda row:row['receipt']['received_wall_ns'])
        self.wall=np.asarray([row['receipt']['received_wall_ns'] for row in self.uses],np.int64)
        sys.path.extend([str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612'),str(ROOT/'.worktrees/online-planner-612/scripts')])
        from round19_snapshots import backing
        self.container,index=backing(folder/'float_map');self.index={row['sha256']:row for row in records(index)}
        versions={row['snapshot_key']:row for row in records(folder/'float_map.versions.jsonl')}
        published=[row for row in records(folder/'float_map.tracking.jsonl') if row['snapshot_key'] in versions]
        verified=[];failures=[]
        for number in np.unique(np.linspace(0,len(published)-1,30).astype(int)):
            publication=published[number];stamp=int(publication['map_stamp_ns']);at=np.flatnonzero(grid_stamps==stamp)
            if not len(at):continue
            version=versions[publication['snapshot_key']];predicted=native_state(self.payload(version['sha256']),stamp)
            passed=any(np.array_equal(predicted,grids[i]) for i in at)
            verified.append(dict(snapshot_key=publication['snapshot_key'],publication_ns=stamp,passed=passed))
            if not passed:failures.append(publication['snapshot_key'])
        save(OUT/'CF'/tag/'native_classifier_check.json',dict(passed=len(verified)>=10 and not failures,rows=verified,failures=failures,
            scope='Bit equality of all33212cells at30distributed actual publication times against the original retained native grid, not a thresholded visualization.'))
        if len(verified)<10 or failures:raise RuntimeError('Floating-view UNKNOWN reconstruction failed native publication cross-check '+tag)
        self.bootstrap=np.load(folder/'initial_native_state.npy').reshape(-1)
        self.clock_scope=dict(wall_minus_monotonic_offset_min_ns=int(offset.min()),wall_minus_monotonic_offset_max_ns=int(offset.max()),
            empirical_alignment_extra_pad_ns=5_000,scope='All feasible adjacent receipt versions within the measured clock-offset interval are evaluated. The additional5us is a timing-analysis pad, not a claimed hard kernel-clock bound.')
    @lru_cache(maxsize=32)
    def payload(self,sha256):
        from round19_snapshots import blob
        row=self.index[sha256];return blob(self.container,row['offset'],sha256)
    def sources(self,t,state_stamp):
        h=np.searchsorted(self.hardware['sim'],t,side='left')
        if h>=len(self.hardware) or int(self.hardware[h]['sim'])!=t:raise RuntimeError('No exact hardware-time anchor')
        mono=int(self.hardware[h]['begin']);known=self.commands[self.commands['end']<=mono]
        histories=[ordered_history(known['sim'],known['v'],state_stamp)]
        # An API publication straddling the hypothetical stop is retained as
        # an explicit alternative, never silently assigned to the past.
        crossing=self.commands[(self.commands['begin']<=mono)&(self.commands['end']>mono)]
        if len(crossing):
            other=np.concatenate((known,crossing));other.sort(order='end');histories.append(ordered_history(other['sim'],other['v'],state_stamp))
        definitely=np.searchsorted(self.wall,mono+self.offset_low,side='right')-1
        possibly=np.searchsorted(self.wall,mono+self.offset_high,side='right')-1
        maps=[]
        if definitely<0:maps.append(('bootstrap1227',self.bootstrap))
        for i in range(max(0,definitely),possibly+1):
            row=self.uses[i];maps.append((row['snapshot_key'],native_state(self.payload(row['snapshot_sha256']),t)))
        if not maps:raise RuntimeError('No causally available map')
        return histories,maps,dict(uncertain_map_versions=len(maps)>1,straddling_publications=len(crossing),hardware_mono_ns=mono)

def components(flags):
    flags=np.asarray(flags,bool);return int(np.count_nonzero(flags&~np.r_[False,flags[:-1]]))

def evaluate(tag,model,delta):
    destination=OUT/'CF'/tag;inputfile=destination/'bag_inputs.npz'
    if not inputfile.exists():raise RuntimeError('Recorded input extraction missing '+tag)
    with np.load(inputfile) as z:
        command=z['commands'].copy();joint=z['joint'].copy();grids=z['grids'].copy();grid_stamps=z['grid_stamp_ns'].copy()
    folder,start,end,target,clock=context(tag);times=np.arange(start,end,10_000_000,dtype=np.int64)
    duration=np.minimum(10_000_000,end-times).astype(float)/1e9
    if not len(times):raise RuntimeError('Empty CF arrival prefix')
    order=np.argsort(joint[:,0],kind='stable');joint=joint[order]
    order=np.argsort(command[:,0],kind='stable');command=command[order]
    order=np.argsort(grid_stamps,kind='stable');grid_stamps=grid_stamps[order];grids=grids[order]
    new=NewInputs(tag,folder,grids,grid_stamps) if tag in NEW else None
    modes=['consumed'] if new else ['latest_published','published_before_t_minus_Delta']
    rows={mode:[] for mode in modes};errors=[];non_nested=0
    from a1_oracle import Oracle
    oracle=Oracle();poses=[]
    for number,t in enumerate(times):
        state_i=np.searchsorted(joint[:,0],int(t)-1_000_000,side='right')-1
        if state_i<0:raise RuntimeError('No nonfuture measured state')
        state=joint[state_i];stamp=int(state[0]);q=state[1:8];dq=state[8:15];poses.append(q)
        if new:
            try:histories,maps,info=new.sources(int(t),stamp)
            except RuntimeError as e:errors.append(dict(t_ns=int(t),reason=str(e)));continue
            source_modes={'consumed':maps}
        else:
            issued=command[command[:,0]<=t];histories=[ordered_history(issued[:,0],issued[:,1:8],stamp)];info={}
            indices=[np.searchsorted(grid_stamps,t-lag,side='right')-1 for lag in (0,delta)]
            if min(indices)<0:raise RuntimeError('No preceding published old map')
            a,b=[grids[i] for i in indices]
            non_nested+=int(np.any((a==0)&(b!=0)))
            source_modes={mode:[('published:'+str(int(grid_stamps[i])),grids[i])] for mode,i in zip(modes,indices)}
        for mode,maps in source_modes.items():
            values=[]
            for key,states in maps:
                for history in histories:
                    try:prediction=model.evaluate(q,dq,stamp,int(t),*history,states)
                    except RuntimeError as e:errors.append(dict(t_ns=int(t),mode=mode,reason=str(e)));continue
                    prediction.update(map_key=key);values.append(prediction)
            if not values:continue
            worst=min(values,key=lambda row:row['raw_lower_m'])
            rows[mode].append(dict(t_ns=int(t),duration_s=float(duration[number]),q=q.tolist(),dq=dq.tolist(),state_age_ms=(int(t)-stamp)/1e6,
                raw_lower_min_m=min(v['raw_lower_m'] for v in values),raw_lower_max_m=max(v['raw_lower_m'] for v in values),
                tube_lower_min_m=min(v['tube_lower_m'] for v in values),tube_lower_max_m=max(v['tube_lower_m'] for v in values),
                worst=worst,input_alternatives=len(values),**info))
        if (number+1)%200==0:print('CF',tag,number+1,'/',len(times),flush=True)
    # Native goal watcher uses EE_link, not the sensor attachment named EE.
    all_q=np.asarray(poses);end_effector=oracle.transforms(all_q)['EE_link'][:,:3,3]
    position={int(t):float(np.linalg.norm(p-target)) for t,p in zip(times,end_effector)}
    summary=[]
    for mode,values in rows.items():
        dt=np.asarray([v['duration_s'] for v in values]);total=float(dt.sum())
        raw_possible=np.asarray([v['raw_lower_min_m']<.005 for v in values]);raw_certain=np.asarray([v['raw_lower_max_m']<.005 for v in values])
        tube_possible=np.asarray([v['tube_lower_min_m']<.005 for v in values]);tube_certain=np.asarray([v['tube_lower_max_m']<.005 for v in values])
        worst=min(values,key=lambda row:row['raw_lower_min_m']);speeds=np.asarray([v['worst']['geometric_source_speed_upper_mps'] for v in values]).max(axis=1)
        summary.append(dict(mode=mode,checked_samples=len(values),requested_samples=len(times),duration_s=total,
            raw_below_h_fraction_interval=[float(dt[raw_certain].sum()/total),float(dt[raw_possible].sum()/total)],
            tube_below_h_fraction_interval=[float(dt[tube_certain].sum()/total),float(dt[tube_possible].sum()/total)],
            raw_possible_segments=components(raw_possible),raw_certain_segments=components(raw_certain),
            minimum_raw_lower_signed_mm=1000*worst['raw_lower_min_m'],minimum_report_scope='Conservative outer-sweep lower bound capped at5mm; >=5mm is not an exact larger separation.',
            worst_link=worst['worst']['blocker_link_index'],worst_t_ns=worst['t_ns'],target_distance_at_worst_m=position[worst['t_ns']],
            speed_upper_mps_percentiles=np.percentile(speeds,[0,50,90,99,100]).tolist(),
            speed_upper_mps_when_raw_possible_percentiles=None if not raw_possible.any() else np.percentile(speeds[raw_possible],[0,50,90,99,100]).tolist(),
            uncertain_map_samples=sum(v.get('uncertain_map_versions',False) for v in values),straddling_command_samples=sum(v.get('straddling_publications',0)>0 for v in values)))
    for mode,values in rows.items():save(destination/(mode+'_samples.json'),values)
    result=dict(tag=tag,TB1_qualified=False,parameter_sha256=model.parameter_sha256,modes=summary,errors=errors,
        all_requested_samples_evaluated=not errors and all(len(v)==len(times) for v in rows.values()),
        old_maps_not_nested_samples=non_nested,delta_ns=delta,
        source_scope='Producer-monotonic command completion and exact consumed private map identities, with explicit clock/publication alternatives.' if new else
            'Legacy producer logical command stamps and the two requested published map snapshots; no original emission-monotonic evidence. Aging and private-query publication mean these are not guaranteed ordered mathematical bounds.',
        clock_alignment=None if new is None else new.clock_scope)
    save(destination/'result.json',result);print('CF completed',tag,[(r['mode'],r['raw_below_h_fraction_interval']) for r in summary],'errors',len(errors),flush=True)
    return result

def run(tags):
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612'),str(ROOT/'.worktrees/online-planner-612/scripts')])
    delta=delay_bound();model=Forecast()
    for tag in tags:
        cached=OUT/'CF'/tag/'result.json'
        if cached.exists():
            old=json.loads(cached.read_text())
            if old['parameter_sha256']==model.parameter_sha256 and old['delta_ns']==delta and old['all_requested_samples_evaluated']:
                print('CF retained completed',tag,flush=True);continue
        evaluate(tag,model,delta)

if __name__=='__main__':
    from exclusive_compute import allocation
    with allocation('offline candidate TB1 counterfactuals',parallel_offline=True):run(sys.argv[1:] or WINDOWS+XG+NEW)
