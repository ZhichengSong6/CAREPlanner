"""Fresh, frozen TB2 measured/reference role tube assessment.

All1ms physical material frames and every recorded causal state age<=50ms.
No fresh observation is used to fit either role; incomplete cohorts cannot pass.
"""
import json,sys
import numpy as np
from round24_common import *
sys.path.insert(0,str(WORKTREE/'experiments/viscdf_round23'))
from tb1_measure import Session,feature,latency,stats
from tb1_materials import LINKS,levers
from tb1_motion import Motion

REQUIRED=dict(highest20=80,near_zero=80,accelerating=130,decelerating=130,multi_joint=360,high_multi_accelerating=60)

def run(cohort):
    from a1_oracle import Oracle
    from stock_compare_score import materials
    root=OUT/'TB2'/cohort;freeze=json.loads((OUT/'TB2'/('freeze_'+cohort+'.json')).read_text())
    models={r:json.loads((OUT/'TB2'/('e_'+r+'.json')).read_text()) for r in ('M','S')}
    for role in models:
        if sha(OUT/'TB2'/('e_'+role+'.json'))!=freeze['role_sha256'][role]:raise RuntimeError('Frozen role changed')
    rows=[json.loads(p.read_text()) for p in sorted((root/'trials').glob('*.json'))]
    if not rows:raise RuntimeError('No physical trials')
    oracle=Oracle();parts,_=materials();lever=levers(oracle,parts);motion=Motion();sessions={};summaries=[]
    envelope={r:np.asarray([[np.nan if v is None else v for v in models[r]['e_m'][link]] for link in LINKS]) for r in models}
    for n,row in enumerate(rows):
        receipt=root/'features'/('%04d.json'%row['index']);source=root/'trials'/('%04d.json'%row['index'])
        if receipt.exists() and json.loads(receipt.read_text()).get('measurement_schema')==2:
            s=json.loads(receipt.read_text())
            if s['source_trial_sha256']!=sha(source) or s['role_sha256']!=freeze['role_sha256']:raise RuntimeError('Assessment cache identity differs')
        else:
            if row['session'] not in sessions:sessions[row['session']]=Session(row['session'])
            f=feature(row,sessions[row['session']],motion,oracle,parts,lever,21_000_000,validate_recorded_state_ages=True)
            checks={};observed_maxima={}
            for role,phase in [('M','brake'),('S','normal')]:
                e=f[phase+'_error'];b=f[phase+'_bins']
                if phase=='brake':b=np.repeat(b[None],len(e),axis=0)
                limit=np.column_stack([envelope[role][j,b[:,j]] for j in range(7)])
                observed_maxima[role]=[{str(int(band)):float(e[b[:,j]==band,j].max()) for band in np.unique(b[:,j])} for j in range(7)]
                failed=~np.isfinite(limit)|(e>limit)
                excess=np.where(np.isfinite(limit),e-limit,np.inf)
                bad=[]
                for j,link in enumerate(LINKS):
                    if np.any(failed[:,j]):bad.append(dict(link=link,failed_checks=int(failed[:,j].sum()),maximum_excess_mm=None if not np.isfinite(excess[:,j]).any() else float(excess[np.isfinite(excess[:,j]),j].max()*1000),unsupported_bins=sorted(set(int(x) for x in b[~np.isfinite(limit[:,j]),j]))))
                checks[role]=dict(passed=not bool(failed.any()),checks=int(e.size),failed_checks=int(failed.sum()),maximum_error_mm=float(e.max()*1000),maximum_excess_mm=None if not np.isfinite(excess).any() else float(excess[np.isfinite(excess)].max()*1000),unsupported_checks=int((~np.isfinite(limit)).sum()),failures=bad)
            s=dict(measurement_schema=2,observed_maxima_m=observed_maxima,actual_origin_material_speed_mps=f['actual_origin_speed'].tolist(),actual_origin_material_speed_upper_mps=f['actual_origin_speed_upper'].tolist(),index=row['index'],source_trial_sha256=sha(source),role_sha256=freeze['role_sha256'],checks=checks,latency=latency(row),
                physical_acceleration_mps2=f['physical_acceleration_mps2'],actual_multi_joints=f['actual_multi_joints'],
                speed_mps=float(f['actual_origin_speed'].max()),speed_upper_mps=float(f['actual_origin_speed_upper'].max()),
                evaluated_state_ages_ns=f['evaluated_state_ages_ns'],state_age_ns=f['state_age_ns'],
                measured_displacement_m=f['measured_displacement'].tolist(),predicted_displacement_m=f['predicted_displacement'].tolist(),
                predicted_origin_material_speed_mps=f['origin_speed'].tolist(),normal_samples=f['normal_samples'],brake_samples=f['brake_samples'],
                controller_fingerprint=row['controller_fingerprint'],actuation_build_sha256=row['actuation_build_sha256'],tracker_sha256=row['tracker_sha256'],original_after_latch=row['original_after_latch'],future_command_rows_used=0)
            s['position_limit_envelope']=row.get('position_limit_envelope')
            save(receipt,s)
        summaries.append(s)
        if (n+1)%10==0:print('TB2 fresh assessment',cohort,n+1,'M failed',sum(not x['checks']['M']['passed'] for x in summaries),flush=True)
    def groups(s):
        high=s['speed_mps']>=2.;multi=s['actual_multi_joints']>=2;acc=s['physical_acceleration_mps2']>.05
        return dict(highest20=high,near_zero=s['speed_upper_mps']<=.02,accelerating=acc,decelerating=s['physical_acceleration_mps2']<-.05,multi_joint=multi,high_multi_accelerating=high and multi and acc)
    types={k:[s for s in summaries if groups(s)[k]] for k in REQUIRED};types['all']=summaries
    coverage={k:dict(n=len(v),**{r:dict(passed=sum(s['checks'][r]['passed'] for s in v),failed=sum(not s['checks'][r]['passed'] for s in v),unsupported_trials=sum(s['checks'][r].get('unsupported_checks',0)>0 for s in v),max_excess_mm=max([s['checks'][r]['maximum_excess_mm'] for s in v if s['checks'][r]['maximum_excess_mm']is not None] or [0.])) for r in ('M','S')}) for k,v in types.items()}
    ages=[a for s in summaries for a in s['evaluated_state_ages_ns']];age_bins=sorted(set(int(a//1_000_000) for a in ages))
    checks=dict(complete_count=len(rows)>=420,all_M_covered=all(s['checks']['M']['passed'] for s in summaries),strata=all(len(types[k])>=REQUIRED[k] for k in REQUIRED),
        production_position_envelope_setting=cohort!='V4'or all(s.get('position_limit_envelope')is False for s in summaries),
        state_age_0_to_50ms=all(i in age_bins for i in range(51)),controller=all(s['controller_fingerprint']==CONTROLLER for s in summaries),
        actuation_build=all(s['actuation_build_sha256']==freeze['actuation_sha256'] for s in summaries),
        tracker=all(s['tracker_sha256']=='aaa340bd26f64dfd612ec6a732bb88d337e74a526208aa6741b35be016b0750f' for s in summaries),
        original_after_latch=sum(s['original_after_latch'] for s in summaries)==0,
        latency_with_one_period_reserve=max(s['latency']['decision_to_decelerated_sim_ns'] for s in summaries)+10_000_000<=21_000_000)
    result=dict(qualified=all(checks.values()),cohort=cohort,trial_count=len(rows),role_sha256=freeze['role_sha256'],checks=checks,required=REQUIRED,coverage=coverage,state_age_ms=stats(np.asarray(ages)/1e6),state_age_bins_ms=age_bins,
        physical_max_speed_mps=max(s['speed_mps'] for s in summaries),latency_sim_ns=stats([s['latency']['decision_to_decelerated_sim_ns'] for s in summaries]),
        latency_wall_us=stats([s['latency']['decision_to_decelerated_us'] for s in summaries]),violations=[dict(index=s['index'],checks=s['checks']) for s in summaries if not s['checks']['M']['passed'] or not s['checks']['S']['passed']],
        scope='Fresh validation only; S coverage has no acceptance gate. Final task gate additionally needs production S2/S3/S4 and LOG rehearsal.')
    save(root/'assessment.json',result)
    if result['qualified']:save(OUT/'qualification/TB2_M.json',dict(qualified=True,cohort=cohort,assessment_sha256=sha(root/'assessment.json'),role_sha256=freeze['role_sha256'],scope='Tube validation only, no component release'))
    print(json.dumps({k:result[k] for k in ('qualified','trial_count','checks','coverage')},indent=2),flush=True)

if __name__=='__main__':
    with allocation('TB2 offline fresh validation evaluation'):run(sys.argv[1])
