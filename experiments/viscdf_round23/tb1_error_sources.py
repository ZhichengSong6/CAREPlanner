"""Separate normal tracking and stop-source errors for reporting; no refit."""
import json
import numpy as np
from round23_common import OUT,save,sha
from tb1_materials import LINKS,SPEED_UPPER,bins,bin_speed,differences,interpolate
from tb1_measure import Session,load_trials,planned_origin
from tb1_motion import Motion


def run():
    from a1_oracle import Oracle
    from stock_compare_score import materials
    parameters=json.loads((OUT/'TB1/parameters.json').read_text());original_sha=sha(OUT/'TB1/parameters.json')
    oracle=Oracle();parts,_=materials();motion=Motion();lever=np.asarray([parameters['lever_m'][l] for l in LINKS])
    rows=load_trials('fit')+load_trials('validation1');sessions={name:Session(name) for name in sorted({r['session'] for r in rows})}
    maximum={name:np.full((7,len(SPEED_UPPER)),np.nan) for name in ('normal_tracking','planning_origin_stop')}
    def add(name,error,indices):
        for j in range(7):
            for b in np.unique(indices[:,j]):
                value=float(error[indices[:,j]==b,j].max());old=maximum[name][j,b]
                maximum[name][j,b]=value if np.isnan(old) else max(old,value)
    for number,row in enumerate(rows):
        t,q,_,_=sessions[row['session']].observed(row['start_ns'],row['end_ns']);decision=row['decision_ns']
        with np.load(row['raw']) as z:reference=z['reference'].copy()
        normal=(t<decision)&(t>=reference[0,0])&(t<=reference[-1,0]);nt=t[normal]
        rq=interpolate(reference[:,0],reference[:,1:8],nt);rv=interpolate(reference[:,0],reference[:,8:15],nt)
        add('normal_tracking',differences(oracle,parts,rq,q[normal]),bins(bin_speed(lever,rv)))
        q0,v0=planned_origin(row);prediction=motion.predict(q0,v0,decision,decision,[decision],[v0],latency_ns=parameters['latency_ns'])
        stopped=t>=decision;target=interpolate(prediction['times_ns'],prediction['q'],t[stopped]);band=bins(bin_speed(lever,v0[None]))
        add('planning_origin_stop',differences(oracle,parts,target,q[stopped]),np.repeat(band,len(target),axis=0))
        if (number+1)%100==0:print('TB1 source split',number+1,'/',len(rows),flush=True)
    for row in json.loads((OUT/'TB1/retrospective.json').read_text())['rows']:
        add('planning_origin_stop',np.asarray(row['error_max_m'])[None],np.asarray(row['speed_bins'])[None])
    result={};mismatches=[]
    for j,link in enumerate(LINKS):
        tracking=maximum['normal_tracking'][j];planned=maximum['planning_origin_stop'][j]
        expected=np.asarray([np.nan if x is None else x for x in parameters['raw_error_max_m'][link]['normal']])
        if not np.allclose(np.fmax(tracking,planned),expected,rtol=1e-12,atol=1e-12,equal_nan=True):mismatches.append(link)
        measured=np.asarray([np.nan if x is None else x for x in parameters['raw_error_max_m'][link]['brake']])
        result[link]={name:[None if np.isnan(x) else float(x) for x in values] for name,values in
            [('normal_tracking_max_m',tracking),('planning_origin_stop_max_m',planned),('measured_origin_stop_max_m',measured),('brake_phase_any_source_max_m',np.fmax(planned,measured))]}
    if sha(OUT/'TB1/parameters.json')!=original_sha:raise RuntimeError('Reporting changed frozen model')
    save(OUT/'TB1/error_phase_split.json',dict(parameter_sha256=original_sha,qualified=False,rows=result,
        matched_frozen_source_aggregate=not mismatches,mismatches=mismatches,
        scope='Fit420 + failed validation1 now-development420 + three historical stock planning-source trials. Validation2 is excluded. Normal tracking is pointwise reference versus actual; brake phase separates planning-reference-origin and measured-state-origin stops. Final e remains the frozen cumulative per-bin maximum times1.2.'))
    if mismatches:raise RuntimeError('Separated phases do not reconstruct frozen source maxima: '+str(mismatches))
    print('Error phase split exactly reconstructs frozen source maxima',flush=True)


if __name__=='__main__':
    from exclusive_compute import allocation
    with allocation('offline TB1 error-source reporting',parallel_offline=True):run()
