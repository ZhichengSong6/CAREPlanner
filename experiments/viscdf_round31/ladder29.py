"""One registered diagnostic-ladder level, no file tracing or automatic retry."""
import argparse,importlib.util,subprocess,sys
import numpy as np
from round26_common import *

def child(tag,dry_run=False):
    folder=OUT/'windows'/tag;record=json.loads((folder/'prepared.json').read_text());os.environ.update(record['environment'])
    if os.environ.get('CARE_FILE_OPEN_AUDIT')!='false':raise RuntimeError('All ladder file tracing must be disabled')
    base=ROOT/'experiments/unknown_task_lookahead_20261117';sys.path[:0]=[str(base/'revisions/terminal_brake_followup'),str(base)]
    spec=importlib.util.spec_from_file_location('common',base/'common.py');m=importlib.util.module_from_spec(spec);sys.modules['common']=m;spec.loader.exec_module(m)
    import run_realtime_timing_diagnostic as runtime
    if dry_run:
        assert callable(runtime.launch_diagnostic)
        return
    error=None;receipt=None
    try:receipt=runtime.launch_diagnostic(Path(record['folder']),record['window'],record['changes'])
    except Exception as exc:error=repr(exc)
    save(folder/'ladder_native_return.json',dict(error=error,receipt=str(receipt)if receipt else None,wall_ns=time.time_ns()))

def quantile(values):
    a=np.asarray(values,float)
    return dict(n=len(a),max=None if not len(a)else float(a.max()),p99=None if not len(a)else float(np.percentile(a,99)),median=None if not len(a)else float(np.median(a)))

def run(level):
    if level not in(1,2,3,4):raise RuntimeError('Exactly one ladder level per invocation')
    if(OUT/'contact_stop.json').exists():raise RuntimeError('Contact forbids launches')
    os.environ.update(CARE_ROUND25_COHORT='LADDER',CARE_FILE_OPEN_AUDIT='false')
    from register_windows import register
    from harness.round25_windows import prepare
    from run_round11_b import tag_for
    rows=register('LADDER');row=rows[level-1];tag=tag_for(row,1);folder=OUT/'windows'/tag
    if(folder/'ladder_started.json').exists():raise RuntimeError('Each ladder level is run only once')
    if level>1:
        prior=OUT/'P0'/('L'+str(level-1)+'.json')
        if not prior.exists()or json.loads(prior.read_text())['passed']:raise RuntimeError('Earlier level must have failed before this level')
    if level==4:raise RuntimeError('L4 requires separately verified798d412 historical helper enrollment; never silently use current helper')
    folder.mkdir(parents=True,exist_ok=True)
    from readiness_pipe import install
    install(folder)
    prepared=prepare(level-1,1)
    if prepared['environment'].get('CARE_FILE_OPEN_AUDIT')!='false':raise RuntimeError('Tracing flag unexpectedly changed')
    from disk_accounting import watch,wait_ready
    watch(tag,Path(prepared['folder']));disk=wait_ready()
    if disk['project_upper_bytes']+14e9>100e9:raise RuntimeError('Insufficient14GB reserve; offline work remains allowed')
    folder.mkdir(parents=True,exist_ok=True);save(folder/'ladder_started.json',dict(level=level,wall_ns=time.time_ns(),tracking=False,counts_as_start=level>=3))
    code=None;began=time.time_ns()
    with allocation('Round29 ladderL'+str(level)+'; no file tracking'):
        proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__)), '--child',tag],start_new_session=True)
        observer=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('ladder_observe.py')),str(folder),str(proc.pid)])
        try:code=proc.wait(timeout=650)
        finally:
            save(folder/'ladder_child_ended.json',dict(wall_ns=time.time_ns(),returncode=code))
            observer.wait(timeout=10)
    from launch_evidence import assess
    classification=assess(tag,rehearsal=True)
    smoke=(folder/'smoke_ready.json').exists();native=Path(prepared['folder'])/'baseline/fixed/runtime/outputs/cdf_model_ab'/(tag+'_attempt.json')
    cleanup=native.exists()and not json.loads(native.read_text()).get('cleanup',{}).get('remaining',['unknown'])
    samples=[json.loads(l)for l in(folder/'ladder_host_samples.jsonl').read_text().splitlines()]
    heart=folder/'supervisor_heartbeat.jsonl';supervision=[json.loads(l)for l in heart.read_text().splitlines()]if heart.exists()else[]
    guards=[json.loads(l)for f in folder.glob('freshness_checks_*.jsonl')for l in f.read_text().splitlines()]
    phy=folder/'physics.bin';dtype=np.dtype([('ns','<i8'),('states','<f8',28),('contacts','<u4')]);contacts=0
    if phy.exists():
        a=np.memmap(phy,dtype=dtype,mode='r');contacts=int(np.count_nonzero(a['contacts']))
    passed=bool(code==0 and smoke and cleanup and classification['arm_count']==0 and classification['tracker_original_outputs_total']==0 and not contacts)if level<3 else False
    result=dict(level=level,tag=tag,passed=passed,tracking=False,no_full_process_trace=True,mode='F0L',case=row['case'],scene=row.get('generated_scene_index','original_baseline'),
        began_wall_ns=began,ended_wall_ns=time.time_ns(),native_cleanup=cleanup,smoke_ready=smoke,classification=classification,contacts=contacts,
        supervisor_backlog_sim_s=quantile([r['backlog_sim_s']for r in supervision]),freshness_checks=guards,
        RTF=quantile([r['RTF']for r in samples if'RTF'in r]),physical_step_wall_ms=quantile([r['wall_ms_per_written_physics_step']for r in samples if'wall_ms_per_written_physics_step'in r]),
        CPU_by_process={str(pid):quantile([p['CPU_percent']for r in samples for p in r['processes']if p['pid']==pid and p['CPU_percent']is not None])for pid in{p['pid']for r in samples for p in r['processes']}},
        host_load_max=[max((r['load'][i]for r in samples),default=0.)for i in range(3)],
        verdict='Tracking overhead isolated by L1 pass'if level==1 and passed else'Continue prescribed ladder; no repair inferred yet')
    save(OUT/'P0'/('L'+str(level)+'.json'),result);save(folder/'ladder_result.json',result)
    if contacts:save(OUT/'contact_stop.json',dict(level=level,tag=tag,contacts=contacts,wall_ns=time.time_ns()))
    print('LADDER',level,'passed',passed,'arm',classification['arm_count'],'motion',classification['tracker_original_outputs_total'],'contact',contacts,'backlog',result['supervisor_backlog_sim_s'],flush=True)

if __name__=='__main__'and '--infrastructure-check'in __import__('sys').argv:
    from infrastructure_check31 import entry
    entry('ladder29',__import__('sys').argv[1:]);raise SystemExit(0)
if __name__=='__main__':
    sys.path[:0]=[str(Path(__file__).resolve().parent/'harness'),str(WORKTREE/'experiments/viscdf_round22/harness')]
    p=argparse.ArgumentParser();p.add_argument('level',nargs='?',type=int);p.add_argument('--child');a=p.parse_args()
    child(a.child)if a.child else run(a.level)
