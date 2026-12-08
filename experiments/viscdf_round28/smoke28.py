"""Complete traced ready-before-arm deployment; no task or quota enrollment."""
import argparse,importlib.util,signal,subprocess,sys
from round26_common import *
from deployment_identity import fingerprint

def child(tag):
    folder=OUT/'windows'/tag;record=json.loads((folder/'prepared.json').read_text());os.environ.update(record['environment'])
    base=ROOT/'experiments/unknown_task_lookahead_20261117'
    sys.path[:0]=[str(base/'revisions/terminal_brake_followup'),str(base)]
    spec=importlib.util.spec_from_file_location('common',base/'common.py');m=importlib.util.module_from_spec(spec);sys.modules['common']=m;spec.loader.exec_module(m)
    import run_realtime_timing_diagnostic as runtime
    error=None;receipt=None
    try:receipt=runtime.launch_diagnostic(Path(record['folder']),record['window'],record['changes'])
    except Exception as exc:error=repr(exc)
    save(folder/'smoke_child_return.json',dict(error=error,receipt=str(receipt)if receipt else None,wall_ns=time.time_ns()))

def run(index,attempt=1):
    if(OUT/'P0/line_stop.json').exists():raise RuntimeError('P0 deployment line stopped by repeated-root-cause rule; no further smoke launches')
    if(OUT/'contact_stop.json').exists():raise RuntimeError('Contact stop forbids every Gazebo launch')
    os.environ.update(CARE_ROUND25_COHORT='SMOKE',CARE_DEPLOYMENT_SMOKE='true',CARE_FILE_OPEN_AUDIT='true')
    from register_windows import register
    from harness.round25_windows import prepare
    from run_round11_b import tag_for
    row=register('SMOKE')[index];tag=tag_for(row,attempt);folder=OUT/'windows'/tag
    if (folder/'smoke_result.json').exists():raise RuntimeError('Never reuse a completed smoke attempt')
    (OUT/'SMOKE').mkdir(exist_ok=True)
    with(OUT/'SMOKE/attempts_started.jsonl').open('a')as f:
        f.write(json.dumps(dict(tag=tag,index=index,attempt=attempt,mode=row['report_stack'],scene=row['generated_scene_index'],wall_ns=time.time_ns(),counted_start=False))+'\n');f.flush();os.fsync(f.fileno())
    from readiness_pipe import install
    install(folder)
    prepared=prepare(index,attempt)
    from disk_accounting import watch,wait_ready
    watch(tag,Path(prepared['folder']));disk=wait_ready()
    if disk['project_upper_bytes']+14e9>100e9:raise RuntimeError('Smoke Gazebo reserve unavailable; offline work remains allowed')
    from exclusive_compute import allocation
    began=time.time_ns();trace=folder/'file_opens';trace.mkdir(exist_ok=True);code=None
    with allocation('Round28 deployment smoke, never benchmark arm'):
        command=['/usr/bin/strace','--seccomp-bpf','-ff','-yy','-qq','-ttt','-s','4096','-e',
            'trace=open,openat,437,creat,execve,execveat,chdir,fchdir,clone,435,fork,vfork,exit,exit_group,readlink,readlinkat',
            '-o',str(trace/'trace'),sys.executable,'-u',str(Path(__file__).resolve()),'--child',tag]
        result=subprocess.run(command,timeout=650);code=result.returncode
    from launch_evidence import assess
    classification=assess(tag,rehearsal=True)
    checks=dict(child_completed=code==0,real_ready_receipt=(folder/'smoke_ready.json').exists(),
        arm_zero=classification['arm_count']==0,motion_zero=classification['tracker_original_outputs_total']==0,
        S6=(folder/'smoke_S6.json').exists()and json.loads((folder/'smoke_S6.json').read_text())['passed'])
    from open_dependencies import collect
    dependencies=collect(folder)
    checks['static_dependencies_present']=not dependencies['missing_static_inputs']
    checks['successful_open_paths_resolved']=not dependencies['unresolved_successes']
    from window_score import PHYSICS
    import numpy as np
    physics=folder/'physics.bin';contact=False
    if physics.exists():
        if physics.stat().st_size%PHYSICS.itemsize:raise RuntimeError('Incomplete smoke physics record')
        q=np.fromfile(physics,dtype=PHYSICS);contact=bool(np.any(q['contacts']>0))
    checks['contact_zero']=not contact
    inner=Path(prepared['folder'])/'baseline/fixed/runtime/outputs/cdf_model_ab'/(tag+'_attempt.json')
    checks['native_cleanup']=inner.exists()and not json.loads(inner.read_text()).get('cleanup',{}).get('remaining',['unknown'])
    identity=fingerprint(row);receipt=dict(qualified=all(checks.values()),checks=checks,tag=tag,index=index,
        mode=row['report_stack'],scene=row['generated_scene_index'],began_wall_ns=began,ended_wall_ns=time.time_ns(),
        counted_start=False,benchmark_arm_count=classification['arm_count'],planner_motion_commands=classification['tracker_original_outputs_total'],
        deployment_identity=identity,dependencies=dependencies,raw_retained=True)
    receipt['strace_mode']='seccomp-bpf; all successful/failed opens, exec, directory and process lifecycle syscalls; follow-fork; metadata-only stat/access omitted'
    save(folder/'smoke_result.json',receipt)
    with(OUT/'SMOKE/attempts.jsonl').open('a')as f:f.write(json.dumps(receipt)+'\n');f.flush();os.fsync(f.fileno())
    if contact:
        save(OUT/'contact_stop.json',dict(tag=tag,source='Actual1ms smoke physics',wall_ns=time.time_ns()))
        raise RuntimeError('CONTACT: all further Gazebo launches forbidden; report immediately')
    if not receipt['qualified']:raise RuntimeError('Smoke failed '+str(checks))
    save(OUT/'SMOKE/qualified'/('%s_%02d.json'%(row['report_stack'],row['generated_scene_index'])),receipt)
    print('SMOKE PASS',tag,'arm0 motion0',flush=True)
    return receipt

if __name__=='__main__':
    sys.path[:0]=[str(Path(__file__).resolve().parent/'harness'),str(WORKTREE/'experiments/viscdf_round22/harness')]
    p=argparse.ArgumentParser();p.add_argument('index',nargs='?',type=int);p.add_argument('--attempt',type=int,default=1);p.add_argument('--child');a=p.parse_args()
    (OUT/'SMOKE').mkdir(exist_ok=True)
    if a.child:child(a.child)
    else:run(a.index,a.attempt)
