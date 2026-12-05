"""Diagnostic CF_M/CF_S inline-table data, no model fit or task execution."""
import json,sys
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))
from cf_tb1 import WINDOWS,XG,NEW,components,ordered_history
from tb2_forecast import Forecast

def run():
    from a1_oracle import Oracle
    final_reader=os.environ.get('CARE_CF_FINAL_M_READER')=='true'
    oracle=Oracle();model=Forecast('M','tb2_online'if final_reader else'tb2_forecast');rows=[];totals={};signoff=[]
    history_reader=ordered_history
    if final_reader:
        from cf_history import install
        from types import SimpleNamespace
        history_reader=install(SimpleNamespace(ordered_history=ordered_history))
    for tag in WINDOWS+XG+NEW:
        folder=OUT/('CF_M_final'if final_reader else('CF_M_retention_replay' if tag in NEW else 'CF_M'))/tag
        result=json.loads((folder/'result.json').read_text())
        if result['parameter_sha256']!=model.parameter_sha256 or not result['all_requested_samples_evaluated']:raise RuntimeError('CF role identity or completion differs')
        datafile=R23/'CF'/tag/'bag_inputs.npz'
        with np.load(datafile) as z:commands=z['commands'].copy();grids=z['grids'].copy();stamps=z['grid_stamp_ns'].copy()
        order=np.argsort(stamps,kind='stable');stamps=stamps[order];grids=grids[order]
        order=np.argsort(commands[:,0],kind='stable');commands=commands[order]
        for summary in result['modes']:
            mode=summary['mode'];samples=json.loads((folder/(mode+'_samples.json')).read_text());worst=min(samples,key=lambda s:s['tube_lower_min_m']);lower=np.asarray([s['tube_lower_min_m'] for s in samples]);upper=np.asarray([s['tube_lower_max_m'] for s in samples]);dt=np.asarray([s['duration_s'] for s in samples]);duration=float(dt.sum())
            forecast=worst.get('monitor_worst',worst['worst'])
            if 'tube_blocker_link_index'not in forecast:
                t=worst['t_ns'];stamp=t-round(worst['state_age_ms']*1e6);h=commands[commands[:,0]<=t];history=history_reader(h[:,0],h[:,1:8],stamp);lag=0 if mode=='latest_published' else result['delta_ns'];gi=np.searchsorted(stamps,t-lag,side='right')-1
                forecast=model.evaluate(worst['q'],worst['dq'],stamp,t,*history,grids[gi])
                if not np.isclose(forecast['tube_lower_m'],worst['tube_lower_min_m'],atol=1e-12,rtol=0):raise RuntimeError('Fresh detailed forecast differs from frozen CF '+tag)
            speeds=np.asarray([s.get('monitor_worst',s['worst'])['geometric_source_speed_upper_mps'] for s in samples]).max(axis=1);bad=lower<.005;li=forecast['tube_blocker_link_index']
            row=dict(tag=tag,mode=mode,duration_s=duration,checked_samples=len(samples),brake_fraction_interval=[float(dt[upper<.005].sum()/duration),float(dt[bad].sum()/duration)],brake_segments=components(bad),minimum_tube_lower_mm=float(lower.min()*1000),blocker_link=LINKS[li] if li>=0 else 'none',worst_t_ns=worst['t_ns'],
                goal_distance_m=None,unsupported_fail_closed_fraction=0.,speed_upper_percentiles_mps=np.percentile(speeds,[0,50,90,99,100]).tolist(),speed_upper_when_brake_percentiles_mps=None if not bad.any() else np.percentile(speeds[bad],[0,50,90,99,100]).tolist())
            # Goal is the original EE_link target from the retained native summary.
            native=json.loads((OUT/'CF_M'/tag/'native_case_summary.json').read_text());ee=oracle.transforms(np.asarray(worst['q'])[None])['EE_link'][0,:3,3];row['goal_distance_m']=float(np.linalg.norm(ee-native['goal_position']))
            rows.append(row);g=totals.setdefault('consumed' if tag in NEW else mode,dict(windows=0,duration_s=0.,brake_seconds=[0.,0.],segments=0));g['windows']+=1;g['duration_s']+=duration;g['segments']+=row['brake_segments']
            for k in (0,1):g['brake_seconds'][k]+=duration*row['brake_fraction_interval'][k]
        s=json.loads((OUT/'CF_S'/tag/'result_v4.json').read_text());blockers={}
        for r in s['rows']:
            for a in r['alternatives']:
                if a['safe']:continue
                li=a['blocker_link_index'];link=LINKS[li] if li>=0 else 'input_or_budget:'+a['reason'];v=blockers.setdefault(link,[]);v.append(r['target_distance_m'])
        signoff.append(dict(tag=tag,committed_trajectories=s['committed_trajectories'],rejection_fraction_interval=s['rejection_fraction_interval'],publication_fallback_commits=s['publication_fallback_commits'],blocked_links={k:dict(alternatives=len(v),goal_distance_m_min=min(v),goal_distance_m_max=max(v)) for k,v in blockers.items()}))
    for g in totals.values():g['brake_fraction_interval']=[v/g['duration_s'] for v in g['brake_seconds']]
    combined={}
    for mode in ('latest_published','published_before_t_minus_Delta'):
        a,b=totals[mode],totals['consumed'];duration=a['duration_s']+b['duration_s'];combined[mode]=dict(windows=a['windows']+b['windows'],duration_s=duration,brake_fraction_interval=[(a['brake_seconds'][k]+b['brake_seconds'][k])/duration for k in (0,1)],segments=a['segments']+b['segments'])
    signoff_total=dict(commits=sum(r['committed_trajectories'] for r in signoff),rejection_fraction_interval=[sum(r['committed_trajectories']*r['rejection_fraction_interval'][k] for r in signoff)/sum(r['committed_trajectories'] for r in signoff) for k in (0,1)])
    save(OUT/('CF_tables_final.json'if final_reader else'CF_tables.json'),dict(CF_M=rows,CF_M_groups=totals,CF_M_combined_scenarios=combined,CF_S=signoff,CF_S_total=signoff_total,e_M_sha256=model.parameter_sha256,
        unsupported='All original18 CF forecasts completed without unsupported bin or other input failure; therefore unsupported fraction0. This is a measured domain fact for this dataset, not a blanket domain certificate.',
        minimum_definition='Conservative outer-sweep clearance minus measured-origin error, capped above at5mm; negative does not prove an actual collision. Old map alternatives are publication conventions, not a mathematically ordered interval.',lookahead_policy_qualification_pending=True))

if __name__=='__main__':
    with allocation('CF diagnostic report table construction'):run()
