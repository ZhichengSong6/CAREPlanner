"""Independent explicit-material witnesses for the final failed V4 case.

Uses direct transformed point differences as well as the certified whole-body
cover. Does not fit a coefficient or reinterpret an unsupported bin as success.
"""
import json,sys
import numpy as np
from round24_common import *
sys.path.extend([str(WORKTREE/'experiments/viscdf_round23'),str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])

def run():
    from a1_oracle import Oracle
    from stock_compare_score import materials
    from tb2_fit import ReadOnlySession
    from tb1_materials import levers,bin_speed,bins,interpolate,differences
    from tb1_motion import Motion
    a=json.loads((OUT/'TB2/V4/assessment.json').read_text());failed=[r['index']for r in a['violations']if not r['checks']['M']['passed']]
    model=json.loads((OUT/'TB2/e_M.json').read_text());oracle=Oracle();parts,_=materials();lever=levers(oracle,parts);motion=Motion();results=[]
    for index in failed:
        source=OUT/'TB2/V4/trials'/('%04d.json'%index);row=json.loads(source.read_text());session=ReadOnlySession(row['session'])
        t,actual,_,contacts=session.observed(row['decision_ns'],row['end_ns'])
        if contacts:raise RuntimeError('Actual contact recorded')
        if sha(row['raw'])!=row['raw_sha256']:raise RuntimeError('Raw measured-state source differs')
        initial=np.asarray(row['state_at_decision'],float)
        with np.load(row['raw'])as z:states=z['joint'].copy()
        states=states[(states[:,0]>=row['decision_ns']-50_000_000)&(states[:,0]<=row['decision_ns'])]
        states=np.vstack([initial,states[states[:,0]!=initial[0]]]);bounds=np.zeros(7);witnesses=[];bands=None
        for ordinal,state in enumerate(states):
            times,commands=session.known_history(row,**({}if ordinal==0 else dict(state_ns=int(state[0]))))
            prediction=motion.predict(state[1:8],state[8:15],int(state[0]),row['decision_ns'],times,commands,latency_ns=21_000_000)
            if bands is None:bands=bins(bin_speed(lever,prediction['command'][:1])[0])
            predicted=interpolate(prediction['times_ns'],prediction['q'],t);bounds=np.maximum(bounds,differences(oracle,parts,predicted,actual).max(axis=0))
            frames=oracle.transforms(np.concatenate((predicted,actual)));n=len(t)
            for part in parts:
                T=frames[part['link']];before=np.einsum('nij,pj->npi',T[:n,:3,:3],part['points'])+T[:n,:3,3][:,None,:];after=np.einsum('nij,pj->npi',T[n:,:3,:3],part['points'])+T[n:,:3,3][:,None,:]
                error=np.linalg.norm(after-before,axis=2);at,point=np.unravel_index(int(error.argmax()),error.shape);j=LINKS.index(part['link']);limit=model['e_m'][part['link']][int(bands[j])]
                if limit is None:raise RuntimeError('Do not call an unsupported source a numerical counterexample')
                if error[at,point]>limit:witnesses.append(dict(link=part['link'],state_age_ms=(row['decision_ns']-int(state[0]))/1e6,sim_ns=int(t[at]),actual_point_error_mm=float(error[at,point]*1000),limit_mm=limit*1000,excess_mm=float((error[at,point]-limit)*1000),speed_bin_upper_mps=model['speed_upper_mps'][int(bands[j])],local_material_point_m=part['points'][point].tolist(),cover_radius_m=part['cover'],q_actual=actual[at].tolist(),q_predicted=predicted[at].tolist()))
        f=json.loads((OUT/'TB2/V4/features'/source.name).read_text());expected=np.array([max(map(float,x.values()))for x in f['observed_maxima_m']['M']])
        if not np.allclose(bounds,expected,rtol=0,atol=1e-12):raise RuntimeError('Independent whole-material reconstruction differs')
        results.append(dict(index=index,source_trial_sha256=sha(source),raw_source_sha256=row['raw_sha256'],whole_material_maxima_reproduced=True,actual_point_counterexamples=witnesses,observed_max_error_mm=(bounds*1000).tolist(),evaluated_state_ages_ms=((row['decision_ns']-states[:,0])/1e6).tolist(),position_limit_envelope=row['position_limit_envelope'],contacts=contacts))
    receipt=dict(trials=results,M_sha256=sha(OUT/'TB2/e_M.json'),assessment_sha256=sha(OUT/'TB2/V4/assessment.json'),canonical_motion_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'),M_corrections_used=1,coefficients_changed=False,actual_point_counterexamples=sum(len(r['actual_point_counterexamples'])for r in results))
    save(OUT/'diagnostics/V4_independent_counterexamples.json',receipt);print('V4 independent explicit point witnesses',receipt['actual_point_counterexamples'],flush=True)
    for r in results:
        for w in r['actual_point_counterexamples']:print(r['index'],w['link'],'age_ms',w['state_age_ms'],'excess_mm',w['excess_mm'],'bin_mps',w['speed_bin_upper_mps'],flush=True)

if __name__=='__main__':
    with allocation('Independent final V4 material-point failure verification'):run()
