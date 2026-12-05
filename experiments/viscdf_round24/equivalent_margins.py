"""Finite32-direction diagnostic only; never a speed-only safety lookup."""
import json,sys
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))
from tb1_materials import LINKS,bins,bin_speed,differences,speeds

def run():
    from a1_oracle import Oracle
    from stock_compare_score import materials
    from tb1_measure import planned_origin
    from tb1_motion import Motion
    tables={role:json.loads((OUT/'TB2'/('e_'+role+'.json')).read_text()) for role in ('M','S')};old=json.loads((R23/'TB1/equivalent_comparison.json').read_text())
    oracle=Oracle();parts,_=materials();motion=Motion();lever=np.asarray([tables['M']['lever_m'][l] for l in LINKS])
    fit=[json.loads(p.read_text()) for p in sorted((R23/'TB1/fit/trials').glob('*.json'))];byindex={r['index']:r for r in fit};chosen=[byindex[i] for i in old['fit_indices']]
    observed=[]
    for cohort in ('fit','validation1','validation2'):
        observed.extend(json.loads(p.read_text()) for p in sorted((R23/'TB1'/cohort/'features').glob('*.json')))
    for cohort in ('V3','V4'):
        for p in sorted((OUT/'TB2'/cohort/'features').glob('*.json')):
            r=json.loads(p.read_text())
            if 'actual_origin_material_speed_mps' in r:observed.append(r)
    rows=[];previous={0.:0.,.1:0.,.2:.1,.5:.2,1.:.5,2.:1.}
    for j,link in enumerate(LINKS):
        for v in (0.,.1,.2,.5,1.,2.):
            values={r:[] for r in tables};excluded={r:dict(joint_cap=0,joint_limit=0,unsupported_bin=0,zero_direction=0) for r in tables}
            for row in chosen:
                q=np.asarray(row['state_at_decision'][1:8]);_,direction=planned_origin(row);actual=float(speeds(oracle,parts,q[None],direction[None],upper=False)[0,j])
                if v==0.:velocity=np.zeros(7)
                elif actual<1e-10:
                    for role in tables:excluded[role]['zero_direction']+=1
                    continue
                else:velocity=direction*v/actual
                if np.max(abs(velocity))>2.+1e-12:
                    for role in tables:excluded[role]['joint_cap']+=1
                    continue
                band=int(bins(bin_speed(lever,velocity[None]))[0,j]);pred=motion.predict(q,velocity,0,0,[0],[velocity],latency_ns=21_000_000);poses=pred['q']
                if np.any(poses<oracle.limits[:,0]) or np.any(poses>oracle.limits[:,1]):
                    for role in tables:excluded[role]['joint_limit']+=1
                    continue
                displacement=float(differences(oracle,parts,np.repeat(poses[:1],len(poses),axis=0),poses)[:,j].max())
                for role in tables:
                    e=tables[role]['e_m'][link][band]
                    if e is None:excluded[role]['unsupported_bin']+=1;continue
                    values[role].append(dict(fit_index=row['index'],displacement_mm=displacement*1000,e_mm=e*1000,equivalent_mm=1000*(.005+displacement+e),speed_error_bin_upper_mps=tables[role]['speed_upper_mps'][band]))
            empirical=[r for r in observed if (r['actual_origin_material_speed_mps'][j]<=1e-9 if v==0. else max(1e-9,previous[v])<r['actual_origin_material_speed_mps'][j]<=v)]
            oldrow=next(r for r in old['rows'] if r['link']==link and r['speed_mps']==v)
            rows.append(dict(link=link,speed_mps=v,**{r+'_mm':None if not values[r] else max(x['equivalent_mm'] for x in values[r]) for r in tables},TB1_mm=oldrow['TB1_family_max_mm'],B3_mm=oldrow['B3_r_mm'],measured_band_mps=[previous[v],v],measured_count=len(empirical),measured_max_displacement_mm=None if not empirical else 1000*max(r['measured_displacement_m'][j] for r in empirical),family=values,excluded=excluded))
        print('TB2 finite direction equivalents',link,flush=True)
    zero=[dict(link=l,h_mm=5.,M_h_plus_e0_mm=1000*(.005+tables['M']['e_m'][l][0]),S_h_plus_e0_mm=1000*(.005+tables['S']['e_m'][l][0]),F0_VBC_mm=20.) for l in LINKS]
    save(OUT/'TB2/equivalent_comparison.json',dict(rows=rows,zero=zero,family_definition=old['family'],fit_indices=old['fit_indices'],role_sha256={r:sha(OUT/'TB2'/('e_'+r+'.json')) for r in tables},scope='Finite diagnostic direction family only. Null denotes no supported admissible member in this finite direction family, with exclusion counts; not a universal r(link,v). Empirical maxima are grouped speed-band observations, not paired exact-speed values.'))

if __name__=='__main__':
    with allocation('Offline TB2 finite-direction equivalent margins'):run()
