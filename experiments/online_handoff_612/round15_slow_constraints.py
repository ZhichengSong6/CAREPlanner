"""Separate certified stop tails from co-active QP constraints in reference-slow time."""
import argparse,csv,gzip,re,os
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from c1_hold_timeline import Stream
from slow_motion_attribution import messages
from run_round8_regression import STUDY,load,save


def analyze(root):
    out=root/STUDY/'612_round15';reports=[]
    os.environ.setdefault('CARE_612_WORKSPACE',str(root));os.environ.setdefault('CARE_612_ANALYSIS_TMP',str(out/'analysis_tmp'))
    from handoff_data import execution_prefix
    for window in load(out/'reply_data.json'):
        tag=window['tag'];dest=out/'slow_constraints'/(tag+'.json')
        if dest.exists():reports.append(load(dest));continue
        rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';native={};raw={};prefixes={};owners={}
        for p in (rt/'outputs/cdf_model_ab'/(tag+'_ros_logs')).glob('*/rosout.log*'):
            if p.parent.name=='latest':continue
            for line in p.open(errors='replace'):
                m=re.search(r'\[(SLOW_MOTION_SOLVE|SLOW_MOTION_RAW)\] (.*)',line)
                if not m:continue
                d=dict(re.findall(r'(\w+)=([^ ]+)',m[2]));d={k:v.strip() for k,v in d.items()}
                if m[1]=='SLOW_MOTION_SOLVE':native[int(d['solve_id'])]=d
                else:raw[int(d['raw_candidate_stamp_ns'])]=d
        with ZipFile(next(rt.glob('*live_'+tag+'.zip'))) as z:
            tracker=Stream((int(d.get('sample_ros_ns',t)),d) for t,d in messages(z,'tracker_summary'))
            for _,d in messages(z,'verification_outcome'):
                if d.get('committed')!='1' or not d.get('execution_stamp_ns','').isdigit():continue
                owner=int(d['execution_stamp_ns']);prefixes[owner]=execution_prefix(d);owners[owner]=int(d['raw_candidate_stamp_ns'])
        totals=Counter();active=Counter();modes=Counter()
        with gzip.open(out/'ledger'/tag/'ticks.csv.gz','rt') as f:
            for tick in csv.DictReader(f):
                if tick['ledger_cause']!='03_executing_slow':continue
                dt=(int(tick['end_ros_ns'])-int(tick['start_ros_ns']))/1e9
                if tick['ledger_detail'].startswith('executing_tracking_lag'):totals['tracking_lag']+=dt;continue
                owner=int(tick['tracker_execution_stamp_ns']);t=int(tick['measurement_ros_ns']);state=tracker.at(t,age=50_000_000)
                if not state or int(state.get('execution_stamp_ns',0))!=owner:totals['unmatched_tracker']+=dt;continue
                if owner in prefixes and float(state.get('phase_s','nan'))>=prefixes[owner]-1e-9:
                    totals['certified_brake_or_hold_tail']+=dt;continue
                row=raw.get(owners.get(owner));solve=native.get(int(row['solve_id'])) if row else None
                if not row or row.get('same_qp_solution')!='1' or not solve:
                    totals['prefix_without_same_qp_identity']+=dt;continue
                totals['same_qp_prefix']+=dt;modes[solve.get('mode','unknown')]+=dt
                for family in ('trust','velocity_trust','speed','accel','vbc','gcdf','gcdf_obligation','occupied','ground'):
                    if int(solve.get(family+'_dual_active','0'))>0:active[family]+=dt
        report=dict(tag=tag,exclusive_seconds=dict(totals),coactive_family_seconds=dict(active),mode_seconds=dict(modes),
            scope='Reference-slow nominal-prefix bins are joined by execution owner -> raw header -> native solve id. Positive duals are co-active evidence, not a unique causal attribution. Stop-tail bins are separated before inspecting QP activity.',
            unrecorded=['unified material-speed multiplier','terminal equality multiplier','a causal short-route test','an independently labelled probe-cap multiplier'])
        save(dest,report);reports.append(report);print(tag,dict(totals),dict(active),flush=True)
    save(out/'slow_constraints/summary.json',dict(windows=reports))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);analyze(p.parse_args().workspace)
