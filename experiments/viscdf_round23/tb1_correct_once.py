"""The single permitted correction, followed only by a new validation2 cohort.

The failed first validation becomes development data. It can never be cited
as independent evidence for this corrected parameter file.
"""
import copy
import json
from pathlib import Path
import numpy as np
from round23_common import OUT,save,sha
from tb1_measure import load_trials,Session,feature,latency
from tb1_materials import LINKS,SPEED_UPPER,levers,description
from tb1_motion import Motion

def run():
    from a1_oracle import Oracle
    from stock_compare_score import materials
    assessment=json.loads((OUT/'TB1/validation1/assessment.json').read_text())
    if assessment['physical_tube_pass'] and assessment['strata_pass'] and assessment['latency_model_covers']:
        retro=json.loads((OUT/'TB1/retrospective.json').read_text())
        if retro['passed']:raise RuntimeError('No failed requirement justifies a correction')
    if (OUT/'TB1/correction1.json').exists():raise RuntimeError('The one correction has already been used')
    source=OUT/'TB1/parameters.json';original=json.loads(source.read_text());old_sha=sha(source)
    if old_sha!=assessment['parameter_sha256']:raise RuntimeError('First-validation parameter identity changed')
    archive=OUT/'TB1/model1';archive.mkdir(exist_ok=True)
    for name in ('parameters.json','freeze.json','retrospective.json'):
        value=OUT/'TB1'/name;destination=archive/name
        if destination.exists() and destination.read_bytes()!=value.read_bytes():raise RuntimeError('Never overwrite old model evidence')
        destination.write_bytes(value.read_bytes())
    rows=load_trials('validation1');fitted=load_trials('fit')
    new_L=max(original['latency_ns'],max(latency(r)['decision_to_decelerated_sim_ns'] for r in rows)+10_000_000)
    oracle=Oracle();parts,_=materials();lever=levers(oracle,parts);motion=Motion()
    maxima={phase:np.asarray([[np.nan if v is None else v for v in original['raw_error_max_m'][link][phase]] for link in LINKS]) for phase in ('normal','brake')}
    counts={phase:np.asarray([original['observations'][link][phase] for link in LINKS],np.int64) for phase in ('normal','brake')}
    development=rows
    if new_L!=original['latency_ns']:
        # Different latency means a different predicted path: old error
        # maxima cannot be carried forward as if their prediction were equal.
        development=fitted+rows
        maxima={phase:np.full((7,len(SPEED_UPPER)),np.nan) for phase in ('normal','brake')}
        counts={phase:np.zeros((7,len(SPEED_UPPER)),np.int64) for phase in ('normal','brake')}
    sessions={path:Session(path) for path in sorted({r['session'] for r in development})}
    for number,row in enumerate(development):
        f=feature(row,sessions[row['session']],motion,oracle,parts,lever,new_L,validate_recorded_state_ages=True)
        summary={}
        for phase in ('normal','brake'):
            errors=f[phase+'_error'];indices=f[phase+'_bins']
            if phase=='brake':indices=np.repeat(indices[None],len(errors),axis=0)
            per_trial=[]
            for j in range(7):
                values={}
                for b in np.unique(indices[:,j]):
                    selected=indices[:,j]==b;maximum=float(errors[selected,j].max());values[str(int(b))]=maximum
                    old=maxima[phase][j,b];maxima[phase][j,b]=maximum if np.isnan(old) else max(maximum,old)
                    counts[phase][j,b]+=int(selected.sum())
                per_trial.append(values)
            summary[phase]=per_trial
        save(OUT/'TB1/correction1_development'/row['cohort']/('%04d.json'%row['index']),dict(
            cohort=row['cohort'],index=row['index'],per_bin_error_max_m=summary,latency_ns=new_L,
            evaluated_state_ages_ns=f['evaluated_state_ages_ns'],source_trial_sha256=sha(OUT/'TB1'/row['cohort']/'trials'/('%04d.json'%row['index']))))
        if (number+1)%20==0:print('TB1 one correction development',number+1,'/',len(development),flush=True)
    # These three historical samples have one fixed planning-origin speed bin
    # per link; their reported maximum is therefore an exact per-bin maximum.
    retro=json.loads((OUT/'TB1/retrospective.json').read_text())
    if new_L!=original['latency_ns']:
        from tb1_retrospective import run as retrospective
        retro=retrospective(latency_ns_override=new_L,destination=OUT/'TB1/correction1_retrospective_features.json')
    for row in retro['rows']:
        for j,b in enumerate(row['speed_bins']):
            maximum=row['error_max_m'][j];old=maxima['normal'][j,b]
            maxima['normal'][j,b]=maximum if np.isnan(old) else max(maximum,old)
            counts['normal'][j,b]+=row['samples_1ms_pre_post']
    corrected=copy.deepcopy(original);corrected['latency_ns']=new_L
    for j,link in enumerate(LINKS):
        merged=np.fmax(maxima['normal'][j],maxima['brake'][j])
        corrected['e_m'][link]=[None if np.isnan(v) else float(1.2*np.nanmax(merged[:b+1])+1e-9) for b,v in enumerate(merged)]
        for phase in ('normal','brake'):
            corrected['raw_error_max_m'][link][phase]=[None if np.isnan(v) else float(v) for v in maxima[phase][j]]
            corrected['observations'][link][phase]=counts[phase][j].tolist()
    corrected.update(qualified=False,correction=1,validation_used_for_fit=True,failed_validation1_used_as_development=True,
        independent_validation_cohort_required='validation2',correction_parent_sha256=old_sha,
        correction_development_trials=len(rows),retrospective_used_for_correction=True,method=description())
    save(source,corrected)
    save(OUT/'TB1/freeze.json',dict(parameter_sha256=sha(source),actuation_sha256=corrected['actuation_sha256'],fit_cohort='fit',
        correction=1,development_cohort='validation1',independent_validation_required='validation2'))
    save(OUT/'TB1/correction1.json',dict(parent_sha256=old_sha,corrected_sha256=sha(source),
        first_validation_sha256=sha(OUT/'TB1/validation1/assessment.json'),rule='Each link/bin empirical maximum across original fit and now-development validation1, plus stock retrospective, times1.2 and1nm. No high-speed maximum fills a low bin.',
        all_future_validation2_trials_must_be_new=True))
    print('TB1 correction frozen',sha(source),'L_ms',new_L/1e6,flush=True)

if __name__=='__main__':
    from exclusive_compute import allocation
    with allocation('offline TB1 one correction'):run()
