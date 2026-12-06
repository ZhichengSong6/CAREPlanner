"""All three unselected candidates: original finite-direction diagnostics."""
import sys
import numpy as np
from round25_common import *
from fit_methods import evaluate
sys.path.extend([str(WORKTREE/'experiments/viscdf_round23'),str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])

def run():
    from a1_oracle import Oracle
    from stock_compare_score import materials
    from tb1_measure import planned_origin
    from tb1_motion import Motion
    from tb1_materials import speeds,differences,bin_speed
    oracle=Oracle();parts,_=materials();motion=Motion()
    models={m:json.loads((OUT/'TB3/methods'/m/'parameters.json').read_text())for m in('M-A','M-B','M-C')}
    old=json.loads((R24/'TB2/equivalent_comparison.json').read_text());lever=np.asarray([json.loads((R24/'TB2/e_M.json').read_text())['lever_m'][l]for l in LINKS])
    chosen=[json.loads((R23/'TB1/fit/trials'/('%04d.json'%i)).read_text())for i in old['fit_indices']]
    rows=[]
    for j,link in enumerate(LINKS):
        for v in(0.,.1,.2,.5,1.,2.):
            values={m:[]for m in models};excluded={m:dict(joint_cap=0,joint_limit=0,unsupported=0,zero_direction=0)for m in models}
            for trial in chosen:
                q=np.asarray(trial['state_at_decision'][1:8]);_,direction=planned_origin(trial);speed=float(speeds(oracle,parts,q[None],direction[None],upper=False)[0,j])
                reason=None
                if v==0.:velocity=np.zeros(7)
                elif speed<1e-10:reason='zero_direction'
                else:velocity=direction*v/speed
                if reason is None and np.max(abs(velocity))>2.+1e-12:reason='joint_cap'
                if reason is not None:
                    for m in models:excluded[m][reason]+=1
                    continue
                pred=motion.predict(q,velocity,0,0,[0],[velocity],latency_ns=21_000_000);poses=pred['q']
                if np.any(poses<oracle.limits[:,0])or np.any(poses>oracle.limits[:,1]):
                    for m in models:excluded[m]['joint_limit']+=1
                    continue
                displacement=float(differences(oracle,parts,np.repeat(poses[:1],len(poses),axis=0),poses)[:,j].max())
                speed_upper=bin_speed(lever,velocity[None]);joint_upper=abs(velocity)[None]
                for m,model in models.items():
                    e=float(evaluate(model,speed_upper,joint_upper)[0,j])*1000
                    if not np.isfinite(e):excluded[m]['unsupported']+=1;continue
                    values[m].append(dict(fit_index=trial['index'],displacement_mm=displacement*1000,e_mm=e,equivalent_mm=5+1000*displacement+e))
            original=next(r for r in old['rows']if r['link']==link and r['speed_mps']==v)
            rows.append(dict(link=link,speed_mps=v,candidate_mm={m:None if not vs else max(x['equivalent_mm']for x in vs)for m,vs in values.items()},
                             TB2_M_mm=original['M_mm'],TB1_mm=original['TB1_mm'],B3_mm=original['B3_mm'],
                             measured_max_displacement_mm=original['measured_max_displacement_mm'],measured_count=original['measured_count'],family=values,excluded=excluded))
        print('Finite direction candidates',link,flush=True)
    zero=[]
    for j,l in enumerate(LINKS):
        zero.append(dict(link=l,h_mm=5.,candidate_h_plus_e0_mm={m:5+1000*float(evaluate(model,np.zeros((1,7)),np.zeros((1,7)))[0,j])for m,model in models.items()},TB2_M_h_plus_e0_mm=old['zero'][j]['M_h_plus_e0_mm']))
    save(OUT/'TB3/equivalent_comparison.json',dict(rows=rows,zero=zero,selected_method=None,qualified=False,
         model_sha256={m:sha(OUT/'TB3/methods'/m/'parameters.json')for m in models},family_definition=old['family_definition'],fit_indices=old['fit_indices'],
         scope='Unselected candidate diagnostics on the same finite direction family; not a speed-only safety bound. Empirical maxima are speed-band observations, not paired exact-speed experiments.'))

if __name__=='__main__':
    with allocation('Round25 unselected candidate finite-direction equivalents'):run()
