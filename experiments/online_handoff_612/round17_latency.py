"""Round17 dual-clock derivation; retain missing exact SCP completion explicitly."""
import argparse,re,json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from run_round8_regression import STUDY,load,save
from round11_dual_clock import ClockPairs

def stats(v):return dict(n=len(v),**{'p'+str(p):float(np.percentile(v,p)) for p in (50,90,99)}) if v else dict(n=0)
def fields(text):return dict(re.findall(r'(\w+)=([^\s]+)',text))

def analyze(root):
    out=root/STUDY/'612_round17';reports=[]
    for score in sorted(out.glob('*/metrics/*/window_scores/*.json')):
        folder=score.parents[3];tag=score.stem;mfile=score.parent.parent/'metrics.json'
        if not mfile.exists():continue
        m=load(mfile);lo=m['clock']['arm_clock_ns'];hi=lo+60_000_000_000
        start=score.parent.parent/(tag+'_start_motion.json')
        if not start.exists():continue
        first={r['execution_stamp_ns']:r['first_nonzero_command_ns'] for r in load(start)['owners'] if r.get('first_nonzero_command_ns') is not None}
        clock=ClockPairs.load(folder/'timing'/tag/'clock_pairs.csv');timeline=load(score)['timeline'];samples=defaultdict(list);missing=Counter();cycles=[];slacks=[]
        pf=out/'retained'/tag/'native_events.jsonl';events=[json.loads(line) for line in pf.open()] if pf.exists() else [];phase=[fields(r['text']) for r in events if '[PLAN_PHASE]' in r['text']]
        candidates={r['audit_tx']:r for r in timeline['candidates']}
        def interval(a,b,name):
            if a is None or b is None:missing[name]+=1;return None
            if b<a:missing[name+'/nonmonotonic']+=1;return None
            if a==b:value=dict(ros_s=0.,wall_s=0.)
            else:
                try:value=clock.interval(round(a*1e9),round(b*1e9))
                except (ValueError,ZeroDivisionError):missing[name+'/clock_boundary']+=1;return None
            samples[name+'/sim_s'].append(value['ros_s']);samples[name+'/wall_s'].append(value['wall_s']);return value
        for plan in timeline['plans']:
            if not lo<=round(plan['start_ros_s']*1e9)<=hi:continue
            p=str(plan['plan']);route=[r for r in phase if r.get('phase')=='route_ready' and r.get('plan')==p];scp=[r for r in phase if r.get('phase')=='scp_start' and r.get('plan')==p]
            ready=int(route[0]['ros_ns'])/1e9 if route else None
            triggers=[r for r in phase if r.get('phase')=='trigger' and r.get('next_plan_hint')==p and (ready is None or int(r['ros_ns'])<=round(ready*1e9))]
            trigger=int(triggers[0]['ros_ns'])/1e9 if triggers else None
            scp_start=int(scp[0]['ros_ns'])/1e9 if scp else plan['start_ros_s']
            candidate=candidates.get(plan.get('audit_tx'),{});owner=plan.get('exec_ns');command=first.get(owner)
            cycle=dict(plan=plan['plan'],mode=plan['mode'],trigger=plan['trigger'],trigger_ros_s=trigger,route_ready_ros_s=ready,
                trigger_records_for_plan=len(triggers),scp_start_ros_s=scp_start,scp_start_source='native_first_iteration' if scp else 'plan_start_fallback',
                candidate_complete_ros_s=plan.get('finish_ros_s'),scp_end_source='candidate header; no independent final-iteration completion tag',
                gcdf_end_ros_s=candidate.get('vbc_ros_s'),vbc_end_ros_s=candidate.get('verdict_ros_s'),signed_ros_s=owner/1e9 if owner else None,
                first_nonzero_ros_s=command/1e9 if command else None)
            for a,b,name in [(trigger,ready,'trigger_to_route_ready'),(ready,scp_start,'route_ready_to_scp'),
                (scp_start,plan.get('finish_ros_s'),'scp_to_candidate_header'),(candidate.get('gcdf_ros_s'),candidate.get('vbc_ros_s'),'gcdf_phase'),
                (candidate.get('vbc_ros_s'),candidate.get('verdict_ros_s'),'vbc_phase'),(cycle['signed_ros_s'],cycle['first_nonzero_ros_s'],'signed_to_nonzero'),
                (trigger,cycle['first_nonzero_ros_s'],'trigger_to_nonzero')]:cycle[name]=interval(a,b,name)
            cycles.append(cycle)
        for t in timeline['trajectories']:
            if not lo<=t['exec_ns']<=hi or not t.get('next_in_window'):continue
            command=first.get(t.get('next_exec_ns'))
            if command is None:missing['successor_has_no_applied_motion']+=1;continue
            brake=t.get('brake_ros_s');accepted=t.get('tracker_accept_ros_s');wall=None
            if brake is None:missing['brake_point_missing']+=1;continue
            if accepted is not None:
                try:wall=brake-accepted-clock.interval(round(accepted*1e9),command)['wall_s']
                except (ValueError,ZeroDivisionError):missing['wall_handoff_boundary']+=1
            slacks.append(dict(owner=t['exec_ns'],successor=t['next_exec_ns'],first_nonzero_ns=command,simulation_s=brake-command/1e9,rtf1_wall_budget_s=wall))
        duals=[r for r in events if '[SCP_ACTIVE_MULTIPLIERS]' in r['text']];families=Counter()
        for row in duals:
            for family in re.findall(r':(?:lower|upper):([A-Za-z_]+):',row['text']):families[family]+=1
        result=dict(tag=tag,stages={k:stats(v) for k,v in samples.items()},cycles=cycles,handoffs=slacks,
            executable_prefix_s=stats([t['prefix_ros_s'] for t in timeline['trajectories'] if lo<=t['exec_ns']<=hi]),
            nonpositive_sim=sum(r['simulation_s']<=0 for r in slacks),nonpositive_wall=sum(r['rtf1_wall_budget_s'] is not None and r['rtf1_wall_budget_s']<=0 for r in slacks),
            missing=dict(missing),dual_records=len(duals),all_active_dual_family_counts=dict(families),
            limits='All nonzero duals retained, including r speed and terminal rows. Multiple active rows do not prove a unique cause of reference-low-speed motion. Missing phases remain missing. Older code cohorts are grouped separately.',
            actuator_scope='Native applied-command first nonzero timestamp from retained start-motion score; wall mapping from true clock pairs')
        save(out/'lt'/(tag+'.json'),result);reports.append(result);print(tag,result['nonpositive_sim'],result['nonpositive_wall'],len(slacks),flush=True)
    configs=defaultdict(list)
    for r in reports:
        group='GF' if r['tag'].startswith('c627gf') else 'GM' if r['tag'].startswith('c627gm') else r['tag']
        configs[group].append(r)
    aggregate={}
    for group,records in configs.items():
        vals=defaultdict(list)
        for r in records:
            for c in r['cycles']:
                for key,value in c.items():
                    if isinstance(value,dict) and 'ros_s' in value:vals[key+'/sim_s'].append(value['ros_s']);vals[key+'/wall_s'].append(value['wall_s'])
        aggregate[group]={k:stats(v) for k,v in vals.items()}
    save(out/'lt/summary.json',dict(windows=reports,configurations=aggregate))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);analyze(p.parse_args().workspace)
