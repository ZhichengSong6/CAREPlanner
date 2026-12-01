"""Declared diagnostic factor groups; unavailable independent safety switches are not invented."""
import argparse,copy,fcntl,json
from pathlib import Path
import yaml
from round11_sources import copy_tree
from run_round8_regression import STUDY,load,save,immutable,digest
from run_round11_b import run

# S is the combined alpha/beta/gamma activation group. The production switch
# enables their shared table and consistency check together; do not claim three
# independent restorations. The calibrated actuator is also restored in S.
GROUPS={
 'S':['CARE_TRACKING_SAFETY_MARGIN','CARE_UNIFIED_MARGIN','CARE_SPEED_SCHEDULED_MARGIN',
      'CARE_SPEED_CAP_FROM_ENVELOPE','CARE_SOLVER_MARGIN_CONSISTENT','CARE_GCDF_REVIEW_PRIORITY','CARE_BRAKE_RESPONSE_VBC'],
 'delta':['CARE_REQUEST_INVARIANT','CARE_REQUEST_INVARIANT_RECOVERY','CARE_FINAL_FAILURE_RECOVERY',
      'CARE_FINAL_FAILURE_OBSERVATION_OVERLAP','CARE_REPLAN_LADDER','CARE_LIVENESS_WATCHDOG',
      'CARE_ALTERNATE_APPROACH','CARE_CHAINED_MEASURED_ENTRY','CARE_FRONTIER_TOF_ROUTE','CARE_INDEPENDENT_VIEW',
      'CARE_LIVE_TOF_ROUTE','CARE_MEASURED_BODY_ENTRY','CARE_MEASURED_TASK_ROUTE','CARE_OCCUPIED_FEEDBACK',
      'CARE_ONLINE_MEASURED_ENTRY','CARE_OPTICAL_VIEW','CARE_PAIRED_VIEW','CARE_RETAINED_FRONTIER_ENDPOINT',
      'CARE_RETAINED_FRONTIER_ROUTE','CARE_ROLLING_EXECUTABLE_TASK','CARE_ROLLING_TOF_ROUTE',
      'CARE_STOPPED_VIEW_OBJECTIVE','CARE_TARGETED_MEASURED_ENTRY','CARE_TASK_ROUTE_COMPARISON','CARE_VIEW_EVIDENCE_HANDOFF'],
 'epsilon':['CARE_PROBE_EXECUTABLE_TASK','CARE_KINEMATIC_FEASIBLE_BOUNDS'],
 'zeta':['CARE_REPLACEMENT_BUDGET_V3','CARE_REPLACEMENT_DEDICATED_TICK','CARE_REPLACEMENT_GRANT_DISPATCH',
      'CARE_REPLACEMENT_LOCAL_DIRECTION_CONTRACT','CARE_REPLACEMENT_SNAPSHOT_COMPUTE'],
}
ACCEL=dict(zip(['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3'],[3.,3.,4.,4.,6.,6.,6.]))


def restored_flags(groups):
    if any(g not in GROUPS for g in groups):raise ValueError('Unregistered factor group')
    flags=dict(CARE_REQUEST_INVARIANT='true',CARE_GCDF_REVIEW_PRIORITY='true',CARE_SOLVER_MARGIN_CONSISTENT='true')
    flags.update({name:'false' for g in groups for name in GROUPS[g]})
    return flags


def scalar_differences(frozen,current):
    # Explicit behavioral scalars must not disappear merely because the
    # environment inventory also contains many per-trial filesystem paths.
    groups={'VBC_SWEPT_VOLUME_MARGIN_M':'S','CARE_UNKNOWN_HARD_FLOOR_M':'S'}
    return [dict(factor=k,group=g,frozen=frozen.get(k),current=current.get(k),
        restoration='Not restored in completed trials; diagnostic shared-activation rollback is not a complete frozen safety restoration')
        for k,g in groups.items() if frozen.get(k)!=current.get(k)]


def inventory(root):
    out=root/STUDY/'612_round15/b';a=root/'.runtime_tmp/c625xf1n014e1retry1/baseline';b=root/'.runtime_tmp/c625m1s014e1/baseline'
    x=load(a/'runs/c625xf1n014e1retry1.json')['actual_environment'];y=load(b/'runs/c625m1s014e1.json')['actual_environment']
    rows=[]
    for name in sorted(set(x)|set(y)):
        if not name.startswith('CARE_') or x.get(name)==y.get(name):continue
        if not (x.get(name) in ('true','false','on','off','1','0') or y.get(name) in ('true','false','on','off','1','0')):continue
        group=next((g for g,names in GROUPS.items() if name in names),'measurement_or_transport')
        rows.append(dict(factor=name,group=group,frozen=x.get(name),current=y.get(name),
            restoration='registered flag' if group in GROUPS else 'retained measurement or explicitly declared controller transport'))
    for name,v in ACCEL.items():rows.append(dict(factor='mpc.joint_acceleration_limits.'+name,group='epsilon',frozen=v,current=.5,restoration='registered configuration and deployment-fingerprint overlay'))
    rows.extend(scalar_differences(x,y))
    save(out/'factors.json',dict(groups=GROUPS,factors=rows,
        safety_group='alpha/beta/gamma merged as S before running B; shared production activation cannot be independently restored by existing switches',
        limitation='612 native implementation is retained. Only registered flags and acceleration values were restored. VBC 20mm vs 0.75mm was not restored. Completed B is a partial factor screen, not a complete frozen implementation restoration.',
        post_trial_gap='Scalar omission discovered after 17 armed B windows; no retrospective registration change and no causal factor conclusion.'))


def prepare(root):
    out=root/STUDY/'612_round15';base=load(root/STUDY/'612_round14/c/native.json');previous=Path(base['source_tree'])
    pipeline='G2_Bplanning';folder=root/'.runtime_tmp/c625_build'/pipeline;tree=folder/'tree'
    entry=copy.deepcopy(base)
    if not (out/'c/native_bp.json').exists():
        if not tree.exists():copy_tree(previous,tree)
        rel='src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml';config=yaml.safe_load((tree/rel).read_text())
        config['mpc']['joint_acceleration_limits']=ACCEL
        target=tree/rel
        if target.is_symlink():target.unlink()
        target.write_text(yaml.safe_dump(config,sort_keys=False));sha=digest(target)
        manifest=load(previous/'round3_sources.json');manifest['files'][rel]=sha;save(tree/'round3_sources.json',manifest)
        entry.update(source_tree=str(tree),pipeline=pipeline,changed_sources={**base['changed_sources'],rel:sha})
        immutable(out/'c/native_bp.json',entry)
        original=Path(load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file']);table=load(original)
        table['calibration_control_identity']['tracking_config_sha256']=sha
        immutable(out/'b/diagnostic_control_fingerprint_envelope.json',table)
    for name in ('native','safety'):
        path=folder/name;target=root/'.runtime_tmp/c624_build'/base['pipeline']/name
        if not path.exists() and not path.is_symlink():path.symlink_to(target.resolve(strict=True),target_is_directory=True)
    old=load(out/'x/preregistration.json')['rows'];rows=[]
    matched=load(root/'.runtime_tmp/c625m1s014e1/baseline/runs/c625m1s014e1.json')['actual_environment']
    matched={k:v for k,v in matched.items() if k.startswith('CARE_') and v in ('true','false') and k not in ('CARE_CALIBRATION_CONTROLLER',)}
    for group,restore in [('MinusS',['S']),('MinusP',['delta','epsilon','zeta'])]:
        for repeat in (1,2,3):
            row=dict(next(r for r in old if r['group']=='M1s' and r['repeat']==repeat),
                series='b',stage='b',group=group,restore_groups=restore,matched_baseline_flags=matched)
            row.pop('physics_rate_hz',None) # X branch 1: run unpaced current host as specified.
            if group=='MinusP':
                row.update(pipeline=pipeline,native_record='native_bp.json',diagnostic_envelope=str(out/'b/diagnostic_control_fingerprint_envelope.json'))
            rows.append(row)
    protocol=dict(rows=rows,scope='Diagnostic factor restorations only; S merged before trials',maximum_b_windows=18)
    path=out/'b/preregistration.json'
    if path.exists() and load(path)!=protocol:
        if (out/'b/preregistration_preflight_v1.json').exists():raise ValueError('Protocol already amended; inspect before changing it')
        if any(r.get('armed') for f in (out/'b/attempts').glob('*.json') for r in load(f)):raise ValueError('Cannot amend an armed comparison')
        path.rename(out/'b/preregistration_preflight_v1.json')
    immutable(path,protocol)
    confirmation=[dict(r,series='b_confirm',group='SConfirm',record_map_points=True) for r in rows if r['group']=='MinusS']
    immutable(out/'b_confirm/preregistration.json',dict(rows=confirmation,scope='Three confirmation windows for coupled safety activation S; passive full map recording is added explicitly'))
    extra=[dict(r,series='b_confirm_extra',group='SMore') for r in confirmation[:2]]
    immutable(out/'b_confirm_extra/preregistration.json',dict(rows=extra,scope='Triggered only by S confirmation 1/3; complete the prescribed five-window decision'))
    inventory(root)


def prepare_grid(root):
    from round15_grid_diagnostics import prepare as build_grids
    out=root/STUDY/'612_round15';native=build_grids(root)
    rows=[]
    for original in load(out/'b/preregistration.json')['rows']:
        key='s' if original['group']=='MinusS' else 'p'
        rows.append(dict(original,series='b_grid',group='SGrid' if key=='s' else 'PGrid',
            pipeline=native[key]['pipeline'],native_record='native_grid_'+key+'.json',diagnostic_grid=True))
    immutable(out/'b_grid/preregistration.json',dict(rows=rows,maximum_b_windows=18,
        scope='Complete paired first split with independent passive grids, after 11 retained B windows. Total 17; no additional complete split fits budget.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--group',choices=['MinusS','MinusP','SConfirm','SMore','SGrid','PGrid'],required=True);p.add_argument('--repeat',type=int,required=True);a=p.parse_args();prepare(a.workspace)
    if a.group in ('SGrid','PGrid'):prepare_grid(a.workspace)
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
        series={'SConfirm':'b_confirm','SMore':'b_confirm_extra','SGrid':'b_grid','PGrid':'b_grid'}.get(a.group,'b')
        if a.group=='SMore':
            original=[]
            for p in (a.workspace/STUDY/'612_round15/b_confirm/attempts').glob('*.json'):
                for r in load(p):
                    if r.get('armed') and r.get('archive_sha256'):
                        data=load(a.workspace/'.runtime_tmp'/r['tag']/'baseline/runs'/(r['tag']+'.json'));original.append(bool(data['result'].get('strict_success')))
            if len(original)!=3 or sum(original)!=1:raise ValueError('SMore requires the registered 1/3 confirmation trigger')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);result=run(a.workspace,(series,a.group,'014','baseline',a.repeat),study_number=15)
        print(json.dumps({k:result.get(k) for k in ['tag','armed','reason','rtf','strict_success','moving_contact_frames','native_locked_prior_cells']}),flush=True)
        if result.get('moving_contact_frames',0)>0:raise RuntimeError('Contact: stop online windows')
        if result.get('native_locked_prior_cells')!=[1227]:raise RuntimeError('Void B window: wrong prior')
        if a.group in ('MinusP','PGrid'):
            from round15_execution_negatives import screen_window
            if screen_window(a.workspace,result['tag'])['online_stop']:raise RuntimeError('Nominal continuation after floor rejection: stop online windows')
