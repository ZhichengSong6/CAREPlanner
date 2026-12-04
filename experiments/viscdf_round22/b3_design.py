"""Enroll fresh F0 calibration stimuli; no simulation starts during enrollment."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
from common import ROOT, WORKTREE, F0_SOURCE, STUDY, OUT, JOINTS, ACCELERATION, sha, save
ARCHIVE=ROOT/'.worktrees/online-planner-612'
sys.path.insert(0,str(ARCHIVE/'experiments/online_handoff_612'))
sys.path.insert(0,str(ARCHIVE/'scripts'))
from brake_start_trials import RobotGeometry, kinematics, joint_limits, pose_floor, MODEL

NODES=[0.,.001,.003,.005,.01,.02,.04,.06,.08,.1,.15,.2,.3,.4,.5,.75,1.,1.5,1.8,2.,2.3,2.5,3.,4.,6.,8.,12.,16.]
REFERENCE_ACCELERATION=2.97  # Numerical headroom only; all braking remains3/3/4/4/6/6/6.


def prefix():
    baseline=json.loads((WORKTREE/'experiments/viscdf_round22/baseline.json').read_text())
    result=ROOT/'.runtime_tmp/viscdf_round22/F0_prefix'
    (result/'lib').mkdir(parents=True,exist_ok=True)
    for rel,item in baseline['F0_binaries'].items():
        source=Path(item['file'])
        if sha(source)!=item['sha256']:raise ValueError('Frozen native file changed: '+str(source))
        if '/lib/' in rel and source.name.startswith('lib'):
            target=result/'lib'/source.name
            if not target.exists():target.symlink_to(source.resolve())
    (result/'.catkin').touch(exist_ok=True)
    (result/'share').mkdir(exist_ok=True)
    for package in (WORKTREE/'src').iterdir():
        target=result/'share'/package.name
        if (package/'package.xml').exists() and not target.exists():target.symlink_to(package.resolve(),target_is_directory=True)
    return result,baseline


def enroll(cohort):
    path=OUT/'B3'/cohort/'design.json'
    if path.exists():return json.loads(path.read_text())
    if cohort not in ('fit','validation1','validation2','near_zero','near_zero2'):raise ValueError(cohort)
    geom=RobotGeometry(WORKTREE/MODEL);links,levers=kinematics(geom);limits=joint_limits(geom)
    seed={'fit':6223101,'validation1':6223201,'validation2':6223301,'near_zero':6223401,'near_zero2':6223411}[cohort]
    near=cohort.startswith('near_zero')
    rng=np.random.default_rng(seed);n=56 if near else 308
    cfg=F0_SOURCE/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml'
    import yaml
    actual=yaml.safe_load(cfg.read_text())['mpc']['joint_acceleration_limits']
    assert [actual[j] for j in JOINTS]==ACCELERATION
    native_prefix,baseline=prefix();controller=baseline['F0_binaries']['devel/lib/libcare_velocity_controller.so']
    tracker=baseline['F0_binaries']['devel/lib/egocentric_arm_planner/trajectory_execution_manager_node']
    rows=[];low_targets=[.002,.008,.015,.03,.05,.075,.12,.18,.27,.4,.65,1.,1.5]
    for index in range(n):
        link=links[index%7];lev=np.array(levers[link]);cap=min(2.26,1.8*sum(lev))
        high=not near and (index//7)%2==0 and cap>=1.9
        target=rng.uniform(2.08,2.23) if high else min(.96*cap,low_targets[(index//7)%len(low_targets)])
        if near:target=min(.96*cap,[.3,.5,.8,1.2][(index//7)%4])
        selected=None
        for attempt in range(4000):
            q=rng.uniform(limits[:,0]+.15,limits[:,1]-.15)
            direction=rng.normal(size=7);direction[lev==0]=0.
            direction/=max(abs(direction));gain=float(abs(direction)@lev)
            peak=max(target,.0001)/gain
            if peak>1.9:continue
            ramp=peak/REFERENCE_ACCELERATION;plateau=.23
            endpoint=q+(ramp+plateau)*peak*direction
            if np.any(endpoint<limits[:,0]+.12) or np.any(endpoint>limits[:,1]-.12):continue
            b=int(np.searchsorted(NODES,target))
            row=dict(index=index,kind='cruise_stop',split='train' if cohort=='fit' else 'external',
                pose=index,q_initial=q.tolist(),direction=direction.tolist(),peak_rad_s=float(peak),
                requested_peak_rad_s=float(peak),acceleration=REFERENCE_ACCELERATION,plateau_s=plateau,
                planned_trigger_phase_s=float(ramp+.12),requested_tier=b,
                feasible_direction_limit_rad_s=float(peak),adjusted_to_physical_range=False,
                target_link=link,target_speed_mps=float(target),planned_upper20=bool(high),
                target_bin_lower_mps=0. if b==0 else NODES[b-1],target_bin_upper_mps=NODES[b],
                ground_direction_attempts=attempt+1)
            if near:
                # Hold a signed zero-speed origin, then accelerate before the
                # stop. This exercises I1 age without substituting v(trigger).
                row['kind']='early_stop';row['initial_hold_s']=.06
                row['planned_trigger_phase_s']=.06+min(ramp*.4,.045)
                row['adversarial_origin_speed_target_mps']=[0.,.0002,.001,.003,.008,.015,.025,.04][index//7]
            floor_row={k:v for k,v in row.items() if k!='initial_hold_s'}
            if pose_floor(geom,floor_row)<=.045:continue
            selected=row;break
        if selected is None:raise RuntimeError('No safe reference found: '+link+' '+str(target))
        rows.append(selected)
        if index%50==0:print('B3 enroll',cohort,index,'/',n,flush=True)
    d=dict(schema='care_round22_frozen_B3_design_v1',cohort=cohort,seed=seed,rows=rows,
        joints=JOINTS,links=links,lever_m=levers,speed_upper_mps=NODES,
        poses=[dict(q=r['q_initial'],source='Uniform independent full joint-limit pose, reference range/floor screened') for r in rows],
        control_acceleration_limits_rad_s2=ACCELERATION,reference_acceleration_rad_s2=REFERENCE_ACCELERATION,
        global_target_velocity_limit_rad_s=2.,diagnostic_only=True,
        diagnostic_tracking_config=str(cfg),diagnostic_tracking_config_sha256=sha(cfg),
        diagnostic_normalize_native_preemption=True,frozen_tracker_file=tracker['file'],
        frozen_tracker_sha256=tracker['sha256'],frozen_controller_file=controller['file'],
        frozen_controller_sha256=controller['sha256'],frozen_catkin_prefix=str(native_prefix),
        nominal_material_point_domain_floor_mps=2.05*1.1,
        speed_basis='Global geometric sum lever[j]*abs(dq[j]), a conservative whole-link material speed bound; table can cover all supported bins without extrapolation',
        safety_timers_disabled=False,calibration_contact_stops_calibration=True,bench_reference_ground_clearance_m=.045,
        old612_task_stop_sha256=sha(STUDY/'612_round21/online_stop.json'))
    save(path,d);return d


def collect(cohort,limit=None):
    d=enroll(cohort)
    os.environ['CARE_CALIBRATION_SOURCE_ADVERSARY']='true'
    from check_stimulus import check as check_reference
    if not check_reference(cohort)['passed']:raise RuntimeError('F0 rejected a bench reference; no exposure')
    if cohort.startswith(('validation','near_zero')):
        freeze=json.loads((OUT/'B3/freeze.json').read_text())
        if sha(OUT/'B3/brake_table_B3.json')!=freeze['sha256']:raise ValueError('B3 table changed')
        pre=OUT/'B3'/cohort/'pre_exposure.json'
        if not pre.exists():save(pre,dict(frozen_sha256=freeze['sha256'],design_sha256=sha(OUT/'B3'/cohort/'design.json'),
            independent=True,fit_seed=6223101,validation_seed=d['seed']))
    if (OUT/'B3/contact_stop.json').exists():raise RuntimeError('Calibration contact stop remains active')
    # This gate includes calibration. Task windows additionally require S2-S4
    # and replay receipts, checked by their own future launcher.
    from disk_watch import measure
    current=measure();gate=OUT/'disk/first_gazebo_gate.json'
    if not gate.exists():
        if current>76_000_000_000:raise RuntimeError('First Gazebo requires <=76GB')
        save(gate,dict(project_bytes=current,purpose='B3 calibration',formal_windows=0))
    if current>92_000_000_000 or current+2_000_000_000+10_000_000_000>100_000_000_000:
        raise RuntimeError('Storage startup budget failed')
    missing=[r['index'] for r in d['rows'] if not (OUT/'B3'/cohort/'trials'/('%04d.json'%r['index'])).exists()]
    if limit is not None:missing=missing[:limit]
    if not missing:return
    import bench
    os.environ.update(CARE_DIAG_FROZEN_ACCEL='true',CARE_DIAGNOSTIC_RUN='true',
        CARE_CALIBRATION_TRACKER_FILE=d['frozen_tracker_file'],CARE_CALIBRATION_UNWRAP_RESET='true',
        CARE_CALIBRATION_SOURCE_ADVERSARY='true',CARE_CALIBRATION_CONTACT_STOP_FILE=str(OUT/'B3/contact_stop.json'))
    bench.private_launch(ROOT,OUT/'B3',d,missing,cohort,1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['enroll','collect']);p.add_argument('--cohort',default='fit');p.add_argument('--limit',type=int);a=p.parse_args()
    if a.action=='enroll':enroll(a.cohort)
    else:collect(a.cohort,a.limit)
