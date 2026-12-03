"""Round19 prospective .5rad/s2 brake stimuli; independent poses are not local perturbations."""
import argparse,fcntl,os
from pathlib import Path
import numpy as np
from brake_start_trials import MODEL,kinematics,joint_limits,pose_floor,design
from compute_fixed_mount_mask import RobotGeometry
from round20_protocol import W,stage,enroll,enabled,gazebo_gate
from run_round8_regression import STUDY,load,save,immutable,digest

NODES=np.array([0.,.01,.02,.04,.06,.08,.10,.13,.18,.25,.30,.4,1.,2.,4.,8.,16.])
TARGETS=NODES[1:11]

def candidate_paths(out):
    pointer=out/'active_fit.json'
    base=out/load(pointer)['directory'] if pointer.exists() else out
    return base/'brake_start_envelope.json',base/'freeze.json'

def make_design(root,cohort):
    out=enroll(root)/'r2';file=out/cohort/'design.json'
    if file.exists():return out,load(file)
    geom=RobotGeometry(W/MODEL);links,levers=kinematics(geom);limits=joint_limits(geom)
    rng=np.random.default_rng({'main':6302020,'independent':6302021,'independent_retry':6302031,'upper_band_supplement':6302061}[cohort])
    template=load(root/STUDY/'612_round17/calibration/R0/main/design.json')
    n=30 if cohort=='upper_band_supplement' else 240;rows=[];poses=[];fit_poses=None
    if cohort!='main':
        tablefile,freezefile=candidate_paths(out);freeze=load(freezefile)
        if digest(tablefile)!=freeze['sha256']:raise ValueError('Independent exposure requires unchanged frozen table')
        from round19_features import pools
        fit_poses=np.array([r['q_initial'] for folder in {Path(f['cohort']) for p in (root/STUDY/'612_round19/r1/features').glob('*/*.json') for f in [load(p)] if f.get('valid')} | {stage(root)/'rt/adversarial'} for r in load(folder/'design.json')['rows']])
        model=load(tablefile);caps=np.array([model['links'][l]['max_calibrated_speed_mps'] for l in links])
    for index in range(n):
        link=links[index%7];bi=index%len(TARGETS) if cohort=='upper_band_supplement' else (index//7)%len(TARGETS);upper=TARGETS[bi];lower=0. if bi==0 else TARGETS[bi-1]
        target=lower+(rng.uniform(.84,.87) if cohort=='upper_band_supplement' else rng.uniform(.88,.985))*(upper-lower)
        if cohort!='main':
            target=min(target,.974*caps[links.index(link)])
            if target<lower+.8*(upper-lower):raise ValueError('Advertised domain cannot cover the upper20%: '+link+' '+str(upper))
        chosen=None
        for attempt in range(5000):
            q=rng.uniform(limits[:,0]+.13,limits[:,1]-.13)
            direction=rng.normal(size=7);direction[np.asarray(levers[link])==0]=0.;direction/=max(abs(direction))
            coeff=np.array([abs(direction)@levers[l] for l in links]);peak=target/coeff[links.index(link)]
            if peak>1.8:continue
            if cohort!='main' and np.any(coeff*peak>caps*.985):continue
            ramp=peak/.47;plateau=.36
            row=dict(index=index,kind='cruise_stop',pose=index,split='train' if cohort=='main' else 'external',
                requested_tier=bi,requested_peak_rad_s=float(peak),peak_rad_s=float(peak),direction=direction.tolist(),
                q_initial=q.tolist(),acceleration=.47,plateau_s=plateau,planned_trigger_phase_s=float(ramp+.19),
                feasible_direction_limit_rad_s=float(peak),adjusted_to_physical_range=False,
                target_link=link,target_bin_upper_mps=float(upper),target_bin_lower_mps=float(lower),target_speed_mps=float(target),
                source_already_braking_coverage='Every native issued_brake source and measured source through settling is audited, not only trigger speed',
                ground_direction_attempts=attempt+1)
            endpoint=q+(ramp+plateau)*peak*direction
            if np.any(endpoint<limits[:,0]+.1) or np.any(endpoint>limits[:,1]-.1):continue
            if pose_floor(geom,row)<=.008:continue
            chosen=row;break
        if chosen is None:raise ValueError('No full-workspace safe stimulus for '+link+' bin '+str(upper))
        rows.append(chosen);poses.append(dict(q=q.tolist(),source='Uniform full joint-limit range; ground and complete reference limits screened'))
        if index%50==0:print('design',cohort,index,'/',n,flush=True)
    d=dict(template,rows=rows,poses=poses,seed={'main':6302020,'independent':6302021,'independent_retry':6302031,'upper_band_supplement':6302061}[cohort],
        cohort=cohort,speed_upper_mps=NODES.tolist(),diagnostic_only=True,diagnostic_normalize_native_preemption=True,
        control_acceleration_limit_rad_s2=.5,reference_acceleration_rad_s2=.47,
        sampling='Independent uniform full joint range, screened whole reference above ground; target speed upper12% of interval',
        upper_band_rule='Actual speed coverage is measured after collection; planned target is not counted as observed coverage')
    if cohort!='upper_band_supplement':
     # Sixty fresh poses use the exact near-zero accelerating-latency adversary.
     from round20_adversary import design as adversary_design
     fresh=adversary_design(root,cohort='validation_adversarial_'+cohort,seed=6302041 if cohort=='independent' else 6302051,count=60,index_offset=240)
     for row in fresh['rows']:
         r=dict(row,split='external',adversarial_validation=True,target_bin_lower_mps=0.,target_bin_upper_mps=.01)
         d['rows'].append(r);d['poses'].append(dict(q=r['q_initial'],source='Independent accelerating-latency adversary'))
     d.update(validation_total=300,ordinary_upper_band_trials=240,adversarial_trials=60)
    else:d.update(validation_total=30,ordinary_upper_band_trials=30,adversarial_trials=0,supplements='independent',reason='Table unchanged; initial300 numerical pass but149/300 actual intended upper20 coverage; add all new samples without discarding any originals')
    if fit_poses is not None:
        distances=np.array([np.linalg.norm(fit_poses-np.array(r['q_initial']),axis=1).min() for r in d['rows']])
        d['nearest_new_fit_pose_rad']=dict(p10=float(np.percentile(distances,10)),median=float(np.median(distances)),minimum=float(distances.min()))
        immutable(out/cohort/'pre_exposure.json',dict(frozen_sha256=freeze['sha256'],frozen_table_file=str(tablefile),independent=True,seed=d['seed'],fit_seed=6291901,pose_coverage=d['nearest_new_fit_pose_rad']))
    immutable(file,d);return out,d

def collect(root,cohort,limit=None):
    enabled('CARE_ROUND20_CALIBRATION');out,d=make_design(root,cohort)
    todo=[r['index'] for r in d['rows'] if not (out/cohort/'trials'/('%04d.json'%r['index'])).exists()]
    if limit:todo=todo[:limit]
    if not todo:return
    gazebo_gate(root,2_000_000_000,calibration=True)
    from calibrate_brake_and_start import private_launch
    tracker=root/'.runtime_tmp/c628_build/F18H/native/trajectory_execution_manager_node'
    if not tracker.exists():raise ValueError('Actual .5rad/s2 calibrated tracker unavailable')
    os.environ.update(CARE_DIAGNOSTIC_RUN='true',CARE_CALIBRATION_TRACKER_FILE=str(tracker),CARE_CALIBRATION_UNWRAP_RESET='true',CARE_CALIBRATION_SOURCE_ADVERSARY='true',CARE_CALIBRATION_CONTACT_STOP_FILE=str(stage(root)/'calibration_stop.json'))
    for k in ('CARE_DIAG_FROZEN_ACCEL','CARE_UNIFIED_MARGIN','CARE_LIVENESS_FIX'):os.environ.pop(k,None)
    with (root/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (stage(root)/'online_stop.json').exists():raise ValueError('Global online stop')
        private_launch(root,out,d,todo,cohort,1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['design','collect']);p.add_argument('workspace',type=Path);p.add_argument('--cohort',choices=['main','independent','independent_retry','upper_band_supplement'],default='main');p.add_argument('--limit',type=int);a=p.parse_args()
    collect(a.workspace,a.cohort,a.limit) if a.action=='collect' else make_design(a.workspace,a.cohort)
