"""Closed-session whole-material physical scoring, independent of acceptance.

A new supported material-error counterexample fails the model, even if it would
otherwise remove a false positive from a denominator. It is never excluded.
"""
import json,sys
import numpy as np
from round24_common import *
sys.path.extend([str(WORKTREE/'experiments/viscdf_round23'),str(ROOT/'.worktrees/online-planner-612/scripts')])

def run():
    from stock_compare_score import materials
    from a1_oracle import Oracle
    from tb1_materials import differences,interpolate
    oracle=Oracle();parts,_=materials();folder=OUT/'P3/S2/boundary';rows=[];implementation=sha(__file__)
    for p in sorted((folder/'trials').glob('*.json')):
        cached=folder/'assessment'/p.name
        if cached.exists():
            saved=json.loads(cached.read_text())
            if saved.get('assessor_sha256')==implementation and saved['source_trial_sha256']==sha(p):
                rows.append(saved);continue
        r=json.loads(p.read_text());tracefile=Path(r['trial'])/'cleanup_stop.npz';observed=None;contained=False;excess=None
        if r.get('boundary_protocol')!='first_actual_query_then_immediate_cleanup_v2':raise RuntimeError('Prototype waiting protocol must not be pooled with final boundary tests')
        if r['cleanup_physical_saved']:
            if sha(tracefile)!=r['cleanup_physical_sha256']:raise RuntimeError('Actual boundary physical source changed')
            with np.load(tracefile)as z:
                physics=z['physics'];actual=physics['state'].reshape(-1,14)[:,:7].copy()
                t=np.repeat(physics['ns'],2);t[::2]-=1_000_000
                origin=int(r['cleanup_input']['decision_ns']);keep=t>=origin;t=t[keep];actual=actual[keep]
                predicted=interpolate(z['predicted_ns'],z['predicted_q'],t)
                observed=differences(oracle,parts,predicted,actual).max(axis=0);error=z['required_m']-.005
                contained=bool(np.all(observed<=error));excess=np.maximum(observed-error,0.)
                if np.any(physics['contacts']):raise RuntimeError('Physical calibration contact retained; halt calibration')
        row=dict(index=r['index'],source_trial_sha256=sha(p),assessor_sha256=implementation,independent_boundary_eligible=r['independent_boundary_eligible'],monitor_false_trigger=r['monitor_false_trigger'],whole_material_error_scored=r['cleanup_physical_saved'],
            material_covered=contained,observed_max_error_m=None if observed is None else observed.tolist(),excess_m=None if excess is None else excess.tolist(),requested_speed_mps=r['requested_speed_mps'])
        save(folder/'assessment'/p.name,row);rows.append(row)
    counterexamples=[r for r in rows if r['whole_material_error_scored']and not r['material_covered']]
    eligible=[r for r in rows if r['independent_boundary_eligible']]
    missing=[r['index']for r in eligible if not r['whole_material_error_scored']]
    false=sum(r['monitor_false_trigger']for r in eligible);rate=false/len(eligible)if eligible else None
    passed=len(eligible)>=1000 and not missing and not counterexamples and rate<=.01
    result=dict(qualified=passed,attempts=len(rows),independent_in_band=len(eligible),false_triggers=false,false_trigger_fraction=rate,missing_in_band_material_trace=missing,material_counterexamples=counterexamples,
        final_build_sha256=sha(OUT/'P3/final_build.json'),scope='All tied earliest actual monitor queries at the injected-map origin must independently lie in the1.00–1.05 band. An unsafe decision in that first query is a false trigger. Cleanup follows immediately; later queries retain their own potentially approaching origins and are not silently relabeled false alarms. Corresponding material displacement is checked at every actual1ms pre/post pose for the actual stop origin. A supported new model counterexample is a model failure, never an eligibility exclusion.')
    save(folder/'result.json',result);print('S2 independently scored actual boundary',result,flush=True)
    if counterexamples:raise RuntimeError('New actual supported M material-error counterexample; do not qualify or discard')

if __name__=='__main__':
    with allocation('Offline closed-session S2 whole-material containment'):run()
