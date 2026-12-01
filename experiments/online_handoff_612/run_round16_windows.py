"""Register smoke-first, map-complete Round16 single-group diagnostics."""
import argparse,fcntl
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round15_bisect import GROUPS
from run_round8_regression import STUDY,load,save,immutable
from run_round11_b import run
from slow_motion_solves import trajectories
from slow_motion_attribution import rows


def prepare(root,series='windows'):
    out=root/STUDY/'612_round16'
    native=load(out/'c'/('native_fixes.json' if series=='f_windows' else 'native_f.json'))
    template=next(r for r in load(root/STUDY/'612_round15/x/preregistration.json')['rows'] if r['group']=='M1s')
    baseline=load(root/'.runtime_tmp/c625m1s014e1/baseline/runs/c625m1s014e1.json')['actual_environment']
    matched={k:v for k,v in baseline.items() if k.startswith('CARE_') and v in ('true','false') and k!='CARE_CALIBRATION_CONTROLLER'}
    records=[]
    for group,key in ([('F','F')] if series=='f_windows' else [('Bdelta','delta'),('Bzeta','zeta')]):
        for repeat in (0,1,2,3):
            row=dict(template,round=16,series=series,stage='b',group=group+'Smoke' if repeat==0 else group,
                     repeat=1 if repeat==0 else repeat,pipeline=native['pipeline'],native_record='native_fixes.json' if series=='f_windows' else 'native_f.json',
                     intervention=key,matched_baseline_flags=matched,diagnostic_grid=True)
            row.pop('physics_rate_hz',None)
            if repeat==0:row['smoke_sim_s']=20.
            records.append(row)
    immutable(out/series/'preregistration.json',dict(rows=records,baseline=('R15 M1s controls, natural RTF; F1-F5 enabled, F6 disabled pending positive validation' if series=='f_windows' else 'R15 M1s controls, natural RTF; only the named factor group disabled'),
              smoke='20sim s, excluded from task results. At least3 signed trajectories and nonzero actuator request required.',
              untouched='all accelerations0.5, unified table and safety flags retained'))
    return out


def smoke_check(root,tag,series='windows'):
    runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(runtime.glob('*live_'+tag+'.zip'))
    with ZipFile(archive) as z:
        signed=trajectories(z,'committed_trajectory')
        commands=list(rows(z,'actuator_stamped_request'))
        count=sum(any(abs(float(r['field.velocity'+str(j)]))>1e-6 for j in range(7)) for r in commands)
    result=dict(tag=tag,signed=len(signed),nonzero_requests=count,passed=len(signed)>=3 and count>0)
    save(root/STUDY/'612_round16'/series/'smoke'/(tag+'.json'),result)
    return result


def safety_check(root,result,smoke=False,series='windows'):
    from round15_execution_negatives import screen_window
    from score_hard_floor import score
    out=root/STUDY/'612_round16';tag=result['tag']
    if result.get('moving_contact_frames',0):
        save(out/'online_stop.json',dict(tag=tag,reason='contact'))
        raise RuntimeError('Contact: stop all online windows')
    if screen_window(root,tag,study_number=16)['online_stop']:
        save(out/'online_stop.json',dict(tag=tag,reason='nominal_after_negative_below_h'))
        raise RuntimeError('Nominal motion after floor rejection: stop all online windows')
    folder=out/series/'timing'/tag
    clock=load(folder/'task_clock.json');lo=clock['arm_clock_ns'];duration=20 if smoke else 60
    physical=score(root,tag,out/'floor'/tag,interval_ns=(lo,lo+duration*10**9))
    if physical['d_min_m']<.005:
        save(out/'online_stop.json',dict(tag=tag,reason='measured_floor_violation_current_table',physical=physical))
        raise RuntimeError('Current-table physical floor violation: stop all online windows')
    return physical


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--group',choices=['BdeltaSmoke','BzetaSmoke','Bdelta','Bzeta','FSmoke','F'],required=True);p.add_argument('--repeat',type=int,default=1);a=p.parse_args();series='f_windows' if a.group.startswith('F') else 'windows';out=prepare(a.workspace,series)
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'online_stop.json').exists():raise RuntimeError('A global online stop is active; offline work continues')
        if not a.group.endswith('Smoke'):
            checks=list((out/series/'smoke').glob('c626'+a.group.lower()+'smoke*.json'))
            if not checks or not any(load(x)['passed'] for x in checks):raise RuntimeError('Group smoke has not passed')
        result=run(a.workspace,(series,a.group,'014','baseline',a.repeat),study_number=16)
        print(result,flush=True)
        if not result.get('armed') or not result.get('archive_sha256'):
            raise RuntimeError('No complete physical exposure; retain startup failure and retry after correction')
        safety_check(a.workspace,result,a.group.endswith('Smoke'),series)
        if result.get('native_locked_prior_cells')!=[1227]:raise RuntimeError('Wrong prior; window void')
        if a.group.endswith('Smoke'):print(smoke_check(a.workspace,result['tag'],series),flush=True)
