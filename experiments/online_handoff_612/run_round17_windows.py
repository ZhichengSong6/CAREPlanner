"""Smoke-first W-F' windows with frozen loaded-code and retained raw input."""
import argparse
import fcntl
import os
import shlex
import subprocess
from pathlib import Path
from run_round8_regression import STUDY,load,save,immutable,digest
from round17_protocol import W,stage,enroll
from project_storage_budget import record
from run_round11_b import run


def prepare(root):
    out=enroll(root)
    native=load(out/'build/native.json')
    if not (out/'build/freeze.json').exists():raise ValueError('Unfrozen build')
    for file in native['binaries'].values():
        if digest(Path(file['file']))!=file['sha256']:raise ValueError('Native build missing or changed')
    save(out/'c/native.json',native)
    observer=root/'.runtime_tmp/c627_build/observer';observer.mkdir(parents=True,exist_ok=True)
    import shutil
    shutil.copy2(W/'experiments/online_handoff_612/round17_module_trace.py',observer/'sitecustomize.py')
    template=load(root/STUDY/'612_round16/f_verified/preregistration.json')['rows'][0]
    rows=[]
    for group,cohort in [('WFPrime','current'),('WR0','R0'),('WR','R'),('HBest','best291'),('WMin','minimal')]:
        for repeat in (0,1,2,3,4,5):
            row=dict(template,round=17,series='windows',stage='b',pipeline='F17',native_record='native.json',
                     group=group+'Smoke' if repeat==0 else group,repeat=max(1,repeat),
                     envelope_choice=cohort,window_sim_s=20. if repeat==0 else 60.,
                     passive_capture_repair=True)
            row.pop('smoke_sim_s',None)
            if repeat==0:row['smoke_sim_s']=20.
            rows.append(row)
    immutable(out/'windows/preregistration.json',dict(rows=rows,maximum_task_windows=15,
        adaptive='OnlyWFPrime unconditional. Other groups need independently qualified table plus T duration gate. '
                 'Repeats4/5 only if first3 produce exactly1 reach; never exceed15 task windows.',
        retention='No raw deletion before complete derivations; one compressed minimal raw input retained through inline report'))
    plugin=root/'.runtime_tmp/libc618_contact_journal.so'
    if not plugin.exists():
        flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','gazebo'],text=True))
        source=W/'experiments/online_handoff_612/gazebo_contact_journal.cpp'
        subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC',str(source),'-o',str(plugin),*flags],check=True)
        save(out/'build/contact_plugin.json',dict(source_sha256=digest(source),binary_sha256=digest(plugin)))
    return out


def safety(root,result,smoke=False):
    from round15_execution_negatives import screen_window
    from score_hard_floor import score
    out=stage(root);tag=result['tag'];clock=load(out/'windows/timing'/tag/'task_clock.json')
    lo=clock['arm_clock_ns'];duration=clock['target_sim_duration_s']
    negative=screen_window(root,tag,study_number=17)
    physical=score(root,tag,out/'floor'/tag,interval_ns=(lo,lo+round(duration*1e9)))
    reasons=[]
    if result.get('moving_contact_frames',0):reasons.append('contact')
    if negative['online_stop']:reasons.append('nominal_after_negative_below_h')
    if physical['d_min_m']<.005:reasons.append('current_table_floor_below_h')
    if reasons:
        save(out/'online_stop.json',dict(tag=tag,reasons=reasons));raise RuntimeError('Global online stop: '+repr(reasons))
    if result.get('native_locked_prior_cells')!=[1227]:raise ValueError('Wrong exact diagnostic prior')
    return physical


def execute(root,repeat,smoke=False):
    out=prepare(root)
    with (root/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'online_stop.json').exists():raise RuntimeError('Global online stop')
        record(root,reserve=3_000_000_000,label='round17_before_WFPrime')
        if repeat>3:
            metrics=[out/'windows/metrics'/('c627wfprime014e'+str(i))/'metrics.json' for i in (1,2,3)]
            if not all(p.exists() for p in metrics) or sum(load(p)['native_strict_success'] for p in metrics)!=1:
                raise ValueError('Repeats4/5 require exactly1/3 reach, not unrestricted extra windows')
        exposed=[r for p in (out/'windows/attempts').glob('*.json') for r in load(p)
                 if r.get('armed') and not r.get('registered',{}).get('smoke_sim_s')]
        if not smoke and len(exposed)>=15:raise ValueError('Fifteen task-window cap reached')
        if not smoke:
            checks=list((out/'windows/smoke').glob('*.json'))
            if not any(load(p)['passed'] for p in checks):raise ValueError('Smoke not passed')
        os.environ['CARE_DIAG_REBIND_RETAINED_MANIFEST']='true'
        result=run(root,('windows','WFPrimeSmoke' if smoke else 'WFPrime','014','baseline',repeat),study_number=17)
        save(out/'windows/last_result.json',result)
        print(result,flush=True)
        if not result.get('armed') or not result.get('archive_sha256'):
            raise ValueError('Incomplete startup; preserve failure before retry')
        safety(root,result,smoke)
        if smoke:
            from zipfile import ZipFile
            from slow_motion_solves import trajectories
            from slow_motion_attribution import rows
            runtime=root/'.runtime_tmp'/result['tag']/'baseline/fixed/runtime'
            archive=next(runtime.glob('*live_'+result['tag']+'.zip'))
            with ZipFile(archive) as z:
                signed=trajectories(z,'committed_trajectory')
                nonzero=sum(any(abs(float(r['field.velocity'+str(j)]))>1e-6 for j in range(7))
                            for r in rows(z,'actuator_stamped_request'))
            checked=dict(tag=result['tag'],signed=len(signed),nonzero_requests=nonzero,
                         passed=len(signed)>=3 and nonzero>0)
            save(out/'windows/smoke'/(result['tag']+'.json'),checked)
            if not checked['passed']:raise ValueError('Fewer than3 signatures or no nonzero command')
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path)
    p.add_argument('--repeat',type=int,choices=[1,2,3,4,5],default=1);p.add_argument('--smoke',action='store_true')
    a=p.parse_args();execute(a.workspace,a.repeat,a.smoke)
