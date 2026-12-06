"""The single authorized M-only correction; fresh V4 remains unexposed.

All initial development, all V3 and all closed boundary observations contribute.
No S coefficient, canonical predictor, delay, controller or bin rule changes.
"""
import json,shutil,sys
import numpy as np
from round24_common import *
sys.path.extend([str(WORKTREE/'experiments/viscdf_round23'),str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])

def run():
    from tb1_materials import bins,LINKS
    from s2_fixture_io import Predictor
    root=OUT/'TB2';archive=root/'pre_M_correction';marker=root/'M_correction_once.json'
    if marker.exists():raise RuntimeError('The single M correction has already been used/enrolled')
    if (root/'V4/trials').exists()and list((root/'V4/trials').glob('*.json')):raise RuntimeError('V4 must remain wholly unexposed before correction')
    old=json.loads((archive/'TB2/e_M.json').read_text())
    if sha(root/'e_M.json')!=sha(archive/'TB2/e_M.json')or sha(root/'e_S.json')!=sha(archive/'TB2/e_S.json'):raise RuntimeError('Original role tables changed before correction')
    if not json.loads((OUT/'diagnostics/boundary197_independent.json').read_text())['sampled_point_counterexamples']:raise RuntimeError('Actual supported counterexample required')
    maximum=np.array([[np.nan if x is None else x for x in old['raw_error_max_m'][link]]for link in LINKS]);records=[]
    for p in sorted((root/'V3/features').glob('*.json')):
        v=json.loads(p.read_text());trial=root/'V3/trials'/p.name
        if v['source_trial_sha256']!=sha(trial)or v['role_sha256']['M']!=sha(archive/'TB2/e_M.json'):raise RuntimeError('V3 source identity differs')
        for j,row in enumerate(v['observed_maxima_m']['M']):
            for band,error in row.items():
                b=int(band);maximum[j,b]=float(error)if np.isnan(maximum[j,b])else max(maximum[j,b],float(error))
        records.append(dict(cohort='V3_now_development',index=v['index'],source_sha256=sha(p)))
    if len(records)!=480:raise RuntimeError('All480 V3 observations required')
    predictor=Predictor();boundary=[]
    for p in sorted((OUT/'P3/S2/boundary/trials').glob('*.json')):
        v=json.loads(p.read_text());assessment=OUT/'P3/S2/boundary/assessment'/p.name;a=json.loads(assessment.read_text())
        if a['source_trial_sha256']!=sha(p)or not a['whole_material_error_scored']:raise RuntimeError('Every closed boundary material observation must be retained')
        i=v['cleanup_input'];prediction=predictor.predict(i['state'],i['decision_ns'],np.asarray(i['history'],float),i.get('pending_velocity_upper'))
        with np.load(Path(v['trial'])/'cleanup_stop.npz')as z:
            if not np.array_equal(z['predicted_q'],prediction['path']['q'])or not np.array_equal(z['predicted_ns'],prediction['path']['times_ns']):raise RuntimeError('Stored actual stop forecast differs')
        bands=bins(prediction['material_speed_upper_mps'])
        for j,b in enumerate(bands):
            error=float(a['observed_max_error_m'][j]);maximum[j,b]=error if np.isnan(maximum[j,b])else max(maximum[j,b],error)
        record=dict(cohort='production_boundary_now_development',index=v['index'],source_trial_sha256=sha(p),assessment_sha256=sha(assessment),material_speed_upper_mps=prediction['material_speed_upper_mps'].tolist(),bins=bands.tolist(),observed_error_m=a['observed_max_error_m'])
        records.append(record);boundary.append(record)
    if len(boundary)!=204:raise RuntimeError('The complete closed204-attempt boundary cohort is required')
    model=dict(old);errors={};raw={}
    for j,link in enumerate(LINKS):
        raw[link]=[None if np.isnan(x)else float(x)for x in maximum[j]]
        errors[link]=[None if np.isnan(x)else float(1.2*np.nanmax(maximum[j,:b+1])+1e-9)for b,x in enumerate(maximum[j])]
        if any(before is not None and(after is None or after<before)for before,after in zip(old['e_m'][link],errors[link])):raise RuntimeError('Correction may not reduce an existing M limit')
    model.update(e_m=errors,raw_error_max_m=raw,development_trials=1260+480+len(boundary),
        development_cohorts=old['development_cohorts']+['TB2_V3_now_development','production_boundary204_now_development'],
        independent_validation_included=True,correction_number=1,correction_reason='Actual material counterexample197 in guard-origin production boundary stopping',
        original_M_sha256=sha(archive/'TB2/e_M.json'),original_observations_definition='The observations array retains original1260 point-sample counts; added per-bin maximum records are listed in M_correction_once.json.',
        qualification_requires_fresh_cohort='V4',qualified=False)
    correction=dict(used=1,maximum_allowed=1,M_only=True,previous_M_sha256=sha(root/'e_M.json'),S_unchanged_sha256=sha(root/'e_S.json'),canonical_motion_sha256=old['implementation_sha256'],latency_ns=old['latency_ns'],
        source_old_development_trials=1260,source_V3_trials=480,source_boundary_trials=len(boundary),new_observations=records,
        independent_counterexample_sha256=sha(OUT/'diagnostics/boundary197_independent.json'),V4_not_exposed=True,physical_qualification=False)
    save(marker,correction)
    for relative in ['P3/S1','P3/S2','P3/S3','P3/S4','TB2/M_reader','TB2/M_reader_pending21']:
        source=OUT/relative;destination=archive/relative
        if source.exists():
            destination.parent.mkdir(parents=True,exist_ok=True)
            if destination.exists():raise RuntimeError('Existing development cohort archive '+relative)
            source.rename(destination)
    save(root/'e_M.json',model)
    if sha(root/'e_S.json')!=correction['S_unchanged_sha256']:raise RuntimeError('S must not change')
    correction.update(corrected_M_sha256=sha(root/'e_M.json'),completed_wall_ns=time.time_ns());save(marker,correction)
    save(root/'fit_corrected_M.json',dict(qualified=False,correction_sha256=sha(marker),role_sha256=dict(M=sha(root/'e_M.json'),S=sha(root/'e_S.json')),fresh_V4_required=True))
    print('Single M-only correction frozen',correction['corrected_M_sha256'],'S unchanged; no physical qualification',flush=True)

if __name__=='__main__':
    with allocation('Single authorized offline M-only correction before freshV4'):run()
