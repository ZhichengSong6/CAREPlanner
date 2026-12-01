"""Enroll new frozen-acceleration exposures without editing the deployed table."""
import argparse, os
from pathlib import Path
import numpy as np
import yaml
from concurrent.futures import ProcessPoolExecutor
import brake_start_trials as trials
from brake_start_envelope import measure, fit
from run_round8_regression import STUDY, load, save, immutable, digest
from unified_margin import JOINTS


def enroll(root, cohort):
    w=Path(__file__).resolve().parents[2]
    out=root/STUDY/'612_round16/r'
    cfg=yaml.safe_load((w/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())
    cfg['mpc']['joint_acceleration_limits']=dict(zip(JOINTS,[3.,3.,4.,4.,6.,6.,6.]))
    config=out/'frozen_tracking.yaml'
    config.parent.mkdir(exist_ok=True,parents=True)
    text=yaml.safe_dump(cfg,sort_keys=False)
    if config.exists() and config.read_text()!=text:raise ValueError('Calibration config changed')
    if not config.exists():config.write_text(text)
    file=out/cohort/'design.json'
    if file.exists():return out,load(file)
    old=trials.ACCEL
    try:
        # Reference acceleration3 is within every frozen axis bound. Actual
        # braking uses each axis's registered3/4/6 limit, including the wrists.
        trials.ACCEL=3.
        d=trials.design(root,w,file,200 if cohort=='main' else 70,
                        6261601 if cohort=='main' else 6261691,cohort)
        trials.screen_design(d,trials.RobotGeometry(w/trials.MODEL))
    finally:trials.ACCEL=old
    d.update(diagnostic_tracking_config=str(config),diagnostic_tracking_config_sha256=digest(config),
             control_acceleration_limits_rad_s2=[3.,3.,4.,4.,6.,6.,6.],
             reference_acceleration_rad_s2=3.,diagnostic_only=True,diagnostic_normalize_native_preemption=True)
    for row in d['rows']:
        if row['kind']=='early_stop':
            row['planned_trigger_phase_s']=min(row['planned_trigger_phase_s'],row['peak_rad_s']/3.+row['plateau_s']/2.)
    immutable(file,d)
    return out,d


def collect(root,cohort,limit=None):
    if os.environ.get('CARE_DIAG_FROZEN_ACCEL')!='true' or os.environ.get('CARE_DIAGNOSTIC_RUN')!='true':
        raise RuntimeError('Explicit diagnostic frozen acceleration flags are required')
    out,d=enroll(root,cohort)
    if cohort!='main':
        receipt=load(out/'freeze.json')
        if digest(out/'brake_start_envelope.json')!=receipt['sha256']:raise ValueError('Frozen table changed')
        immutable(out/cohort/'pre_exposure.json',dict(frozen_model_sha256=receipt['sha256'],
                  design_sha256=digest(out/cohort/'design.json'),independent=True))
    from calibrate_brake_and_start import private_launch
    ids=[x['index'] for x in d['rows'] if not (out/cohort/'trials'/('%04d.json'%x['index'])).exists()]
    if limit:ids=ids[:limit]
    if ids:private_launch(root,out,d,ids,cohort,1)


def assess(root,cohort):
    w=Path(__file__).resolve().parents[2];out,d=enroll(root,cohort)
    jobs=[(root,w,out,cohort,p) for p in sorted((out/cohort/'trials').glob('*.json'))]
    with ProcessPoolExecutor(max_workers=2) as pool:records=list(pool.map(measure,jobs,chunksize=1))
    if len(records)!=len(d['rows']):
        save(out/cohort/'incomplete.json',dict(complete=len(records),required=len(d['rows'])))
        raise ValueError('Incomplete cohort is not a passed calibration')
    if cohort=='main':
        model,failures=fit(out,d,records,'v2')
        save(out/'brake_start_envelope.json',model)
        immutable(out/'freeze.json',dict(sha256=digest(out/'brake_start_envelope.json'),
                  trials=len(records),independent_exposure_must_follow=True,validation_failures=failures))
    else:
        # Reuse the original role-complete audit, without adding validation
        # samples to the fitted envelope. A failure stops R, never refits it.
        model=load(out/'brake_start_envelope.json')
        jobs=[(out/cohort,p,model) for p in sorted((out/cohort/'trials').glob('*.json'))]
        with ProcessPoolExecutor(max_workers=2) as pool:audits=list(pool.map(independent_audit,jobs,chunksize=1))
        failed=[a for a in audits if not a['passed']]
        save(out/cohort/'assessment.json',dict(trials=len(records),model_sha256=digest(out/'brake_start_envelope.json'),
             failed_trials=len(failed),passed=not failed,rows=audits,role='Independent, never included in fitting. Any overrun, unresolved enclosure or unsupported source fails R.'))


def independent_audit(job):
    folder,path,model=job
    from audit_g2_material import audit
    from j1_brake_holdout import stop_evidence
    from round9_physical_sources import Trial
    trial=Trial(folder,path);metadata=load(trial.session/'provenance.json')
    for k,v in model['calibration_control_identity'].items():
        if metadata.get(k)!=v:raise ValueError('Independent control identity changed: '+k)
    tail,physical=stop_evidence(trial)
    result=audit(job,trial=trial,physical_tail=tail)
    result['physical_stop']=physical
    result['passed']=not any(result[k] for k in ('overruns','uncertain','domain')) and physical['physical_rest_confirmed'] and not physical['any_post_stop_contact']
    save(folder/'audited'/path.name,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['enroll','collect','assess']);p.add_argument('workspace',type=Path)
    p.add_argument('--cohort',choices=['main','independent'],default='main');p.add_argument('--limit',type=int);a=p.parse_args()
    if a.action=='enroll':enroll(a.workspace,a.cohort)
    elif a.action=='collect':collect(a.workspace,a.cohort,a.limit)
    else:assess(a.workspace,a.cohort)
