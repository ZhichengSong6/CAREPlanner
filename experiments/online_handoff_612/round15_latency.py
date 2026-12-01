"""Owned applied-command latency, with explicit gaps instead of tracker-receipt substitution."""
import argparse
from bisect import bisect_right
from collections import defaultdict,Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round15_execution_negatives import commands
from round11_dual_clock import ClockPairs
from slow_motion_attribution import messages,rows
from run_round8_regression import STUDY,load,save


def stats(values):
    return dict(n=len(values),**{'p'+str(p):float(np.percentile(values,p)) for p in (50,90,99)}) if values else dict(n=0)


def analyze(root):
    out=root/STUDY/'612_round15/lt';reports=[]
    for round_no in (14,15):
        base=root/STUDY/('612_round'+str(round_no))
        for file in sorted(base.glob('*/metrics/*/window_scores/*.json')):
            tag=file.stem;record_file=file.parent.parent/'metrics.json'
            if not record_file.exists() and not (file.parent.parent/'missing_geometry.json').exists():continue
            dest=out/(tag+'.json')
            if dest.exists():reports.append(load(dest));continue
            timeline=load(file)['timeline'];folder=file.parents[3];clock=ClockPairs.load(folder/'timing'/tag/'clock_pairs.csv');window=load(folder/'timing'/tag/'task_clock.json');lo=window['arm_clock_ns'];hi=lo+60_000_000_000
            runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(runtime.glob('*live_'+tag+'.zip'));first={};legacy=False
            with ZipFile(archive) as z:
                if 'run/actuator_stamped_request.csv' in z.namelist() and 'run/actuator_watchdog_state.csv' in z.namelist():
                    for r in commands(z):
                        if r['applied_max_rad_s']>1e-6 and r['requested_max_rad_s']>1e-6 and r['source']=='active_trajectory' and r['state']=='EXECUTING':first.setdefault(r['owner'],r['applied_ns'])
                else:
                    legacy=True;track=sorted(((int(v.get('sample_ros_ns',at)),v) for at,v in messages(z,'tracker_summary')),key=lambda x:x[0]);stamps=[x[0] for x in track]
                    for r in rows(z,'actuator_command'):
                        at=int(r['%time']);j=bisect_right(stamps,at)-1
                        if j<0 or at-stamps[j]>50_000_000:continue
                        state=track[j][1]
                        if state.get('source')=='active_trajectory' and max(abs(float(r['field.data'+str(k)])) for k in range(7))>1e-6:first.setdefault(int(state['execution_stamp_ns']),at)
            timings=defaultdict(list);cycles=[];slacks=[];executable=[];missing=Counter();candidates={x['audit_tx']:x for x in timeline['candidates']};plans={x['plan']:x for x in timeline['plans']}
            def interval(a,b,name):
                if a is None or b is None:missing[name]+=1;return None
                ns_a,ns_b=round(a*1e9),round(b*1e9)
                if ns_b<ns_a:missing[name+'/nonmonotone']+=1;return None
                if ns_b==ns_a:
                    timings[name+'/sim_s'].append(0.);timings[name+'/wall_s'].append(0.);return dict(ros_s=0.,wall_s=0.,scope='same recorded simulation tick')
                try:value=clock.interval(ns_a,ns_b)
                except ValueError:missing[name+'/clock_boundary']+=1;return None
                timings[name+'/sim_s'].append(value['ros_s']);timings[name+'/wall_s'].append(value['wall_s']);return value
            for plan in timeline['plans']:
                if not lo<=round(plan['start_ros_s']*1e9)<=hi:continue
                candidate=candidates.get(plan.get('audit_tx'),{});at=plan.get('exec_ns');start=first.get(at)
                phases={name:candidate.get(name+'_ros_s') for name in ('received','gcdf','vbc','verdict')}
                cycle=dict(plan=plan['plan'],trigger=plan['trigger'],mode=plan['mode'],route_ready=None,
                    scp_start_ros_s=plan['start_ros_s'],candidate_header_ros_s=plan.get('finish_ros_s'),finish_source=plan.get('finish_source'),
                    gcdf_end_ros_s=phases['vbc'],vbc_end_ros_s=phases['verdict'],signed_ros_s=(at/1e9 if at else None),first_nonzero_ros_s=start/1e9 if start else None)
                cycle['scp_to_candidate']=interval(plan['start_ros_s'],plan.get('finish_ros_s'),'scp_start_to_candidate')
                cycle['candidate_to_gcdf_end']=interval(phases['gcdf'],phases['vbc'],'gcdf_phase')
                cycle['vbc']=interval(phases['vbc'],phases['verdict'],'vbc_phase')
                cycle['signed_to_nonzero']=interval(at/1e9 if at else None,start/1e9 if start else None,'signed_to_nonzero')
                cycles.append(cycle)
            for t in timeline['trajectories']:
                if not lo<=t['exec_ns']<=hi:continue
                executable.append(t['prefix_ros_s']);following=first.get(t.get('next_exec_ns'))
                if not t.get('next_in_window'):continue
                if following is None:missing['successor_never_nonzero']+=1;continue
                slack=t['brake_ros_s']-following/1e9;accepted=t.get('tracker_accept_ros_s')
                try:
                    elapsed=clock.interval(round(accepted*1e9),following)['wall_s']
                    wall_budget=t['brake_ros_s']-accepted-elapsed
                except (ValueError,TypeError):wall_budget=None
                slacks.append(dict(execution=t['exec_ns'],successor=t['next_exec_ns'],first_nonzero_ns=following,simulation_s=slack,rtf1_wall_budget_s=wall_budget))
            result=dict(tag=tag,stages={k:stats(v) for k,v in timings.items()},executable_prefix_s=stats(executable),cycles=cycles,
                handoffs=slacks,nonpositive_sim=sum(x['simulation_s']<=0 for x in slacks),nonpositive_wall=sum(x['rtf1_wall_budget_s'] is not None and x['rtf1_wall_budget_s']<=0 for x in slacks),
                missing=dict(missing),command_scope='Unstamped command delivery joined to recent tracker owner; frozen transport does not expose applied receiver identity' if legacy else 'Exact stamped request/sequence -> Gazebo applied status -> tracker owner',
                limitation='Route-ready ownership is absent. Candidate header is labelled separately from true SCP completion. Command wall clock is interpolated from paired /clock receipts; no network latency is invented.')
            save(dest,result);reports.append(result);print(tag,'handoffs',len(slacks),result['nonpositive_sim'],result['nonpositive_wall'],flush=True)
    save(out/'summary.json',dict(windows=reports))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);analyze(p.parse_args().workspace)
