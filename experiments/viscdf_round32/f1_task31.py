"""F1-only task runner: inherited qualified launch, added scientific build gate and two-window planner trace."""
import argparse,subprocess,sys
from round26_common import *

def trace_qualification():
    """Reuse the explicitly permitted Round29 method proof, never invent a new probe."""
    from common31 import R29,sha
    proof=TRACE_METHOD_PROOF
    assert sha(proof)=='b6f6c6dbb4892bb0da206372d8e677b472d24f252da01f57e60161e5c4defe0f'
    tracer=Path(__file__).with_name('file_probe29.py')
    original=WORKTREE/'experiments/viscdf_round29/file_probe29.py'
    assert sha(tracer)==sha(original)=='0da662bce564599618e7ff747ced6aeb6a440299b29042534dd1de34626e87e8'
    value=json.loads(proof.read_text())
    assert value['qualified']and value['mandatory_native_and_waypoint_traced']and value['readiness_passed']
    assert not value['forbidden']and value['actual_guard_checks']and all(r['passed']for r in value['actual_guard_checks'])
    save(OUT/'F1/checks/inherited_trace_method.json',dict(qualified=True,source=str(proof),source_sha256=sha(proof),tracer_sha256=sha(tracer),scope='Historical method qualification only; new armed F1 NOLEAK remains mandatory',wall_ns=time.time_ns()))
    return value

def check_f1(prepared):
    registry=json.loads(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text());row=registry['rows'][prepared['index']]
    variant=row.get('incremental_variant','F1')
    assert variant in ('F1','F2_1','F2_1r1','F2_3','F2_4','F2_5')
    if(OUT/variant/'deployment_line_stop.json').exists():raise RuntimeError('Scientific deployment line stopped')
    from common31 import sha
    from gate31 import check
    deployment=json.loads((OUT/variant/'deployment_qualified.json').read_text());assert deployment['qualified']
    assert deployment['native_manifest_sha256']==prepared['native_manifest_sha256']
    registry=json.loads(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text());row=registry['rows'][prepared['index']]
    assert row['user_stack']==variant and row['f1_features']
    if not row.get('rehearsal'):
        rh=json.loads((OUT/'qualification'/('RH_'+variant+'.json')).read_text());assert rh['qualified']and rh['native_manifest_sha256']==prepared['native_manifest_sha256']
    return check(prepared)

def run(cohort,index,attempt=1,dry_run=False):
    from f1_deploy31 import setup
    setup(cohort)
    os.environ.update(CARE_ROUND25_COHORT=cohort,CARE_FILE_OPEN_AUDIT='false')
    from register_windows import register
    from harness.round25_windows import prepare
    from readiness_pipe import install
    from run_round11_b import tag_for
    row=register(cohort)[index];tag=tag_for(row,attempt);folder=OUT/'windows'/tag
    ledger=OUT/'windows/starts.jsonl'
    if ledger.exists()and any(json.loads(l)['tag']==tag for l in ledger.read_text().splitlines()):raise RuntimeError('A started attempt may not be reused')
    install(folder);prepared=prepare(index,attempt)
    assert prepared['environment']['CARE_FILE_OPEN_AUDIT']=='false'
    trace_enabled=bool(row.get('planning_file_trace'))
    if trace_enabled:
        probe=trace_qualification()
        if not probe['qualified']:raise RuntimeError('Planner-only tracing not qualified on known original010')
        from file_probe29 import patch_private
        trace_patch=folder/'planner_only_trace_patch.json'
        if trace_patch.exists():
            from common31 import sha
            prior=json.loads(trace_patch.read_text())
            assert prior['seccomp_bpf']and prior['syscalls']=='%file,execve'and not prior['Gazebo_traced']and not prior['supervisor_traced']
            assert prior['changes']and all(sha(r['file'])==r['new_sha256']for r in prior['changes']),'Previously installed planner trace patch changed'
        else:patch_private(prepared)
    from disk_accounting import watch,wait_ready
    watch(tag,Path(prepared['folder']));wait_ready()
    gate=check_f1(prepared)
    if dry_run:
        from infrastructure_check31 import verify
        return verify(prepared,row)
    from paths_config31 import CONFIG_FILE
    from common31 import sha
    reviewed=json.loads((OUT/'DA/runtime_review.json').read_text())
    sources={r['file']:r['sha256']for r in reviewed['rows']}
    variant=row.get('incremental_variant','F1')
    proofs=[json.loads(p.read_text())for p in(OUT/variant/'checks/full_chain').glob('*.json')]
    assert{str(ROOT),str(WORKTREE)}.issubset({r['cwd']for r in proofs if r['qualified']and r['native_manifest_sha256']==prepared['native_manifest_sha256']and r['path_config_sha256']==sha(CONFIG_FILE)and r.get('auxiliary_sources')==sources}),'Current auxiliary version needs two-CWD full-chain dry run before launch'
    entry=dict(tag=tag,index=index,cohort=cohort,attempt=attempt,wall_ns=time.time_ns(),rehearsal=row.get('rehearsal',False),disk=gate['disk'])
    from host_control import allocation
    with allocation('Round29 serial frozen task window; no other computation'):
        with ledger.open('a')as f:f.write(json.dumps(entry)+'\n');f.flush();os.fsync(f.fileno())
        census=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('host_monitor.py')),str(folder),str(os.getpid())])
        observer=None;trace_observer=None;code=None
        try:
            deadline=time.monotonic()+5
            while not(folder/'host_census_live.json').exists():
                if census.poll()is not None or time.monotonic()>deadline:raise RuntimeError('Host census unavailable before launch')
                time.sleep(.02)
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('ladder29.py')),'--child',tag],start_new_session=True)
            observer=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('ladder_observe.py')),str(folder),str(p.pid)])
            if trace_enabled:trace_observer=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('planner_trace_observer29.py')),tag])
            code=p.wait(timeout=650)
        finally:
            save(folder/'ladder_child_ended.json',dict(returncode=code,wall_ns=time.time_ns()))
            if observer:observer.wait(timeout=10)
            if trace_observer:trace_observer.wait(timeout=10)
            census.terminate();census.wait(timeout=10)
    from launch_evidence import assess,counts
    classification=assess(tag,rehearsal=bool(row.get('rehearsal')))
    returned=json.loads((folder/'ladder_native_return.json').read_text())
    save(folder/'launch_return.json',dict(returned,returncode=code,classification=classification,status='NATIVE_RETURNED'if not returned['error']else'LAUNCH_EXCEPTION'))
    save(OUT/'LC/current.json',counts())
    import numpy as np
    physics=folder/'physics.bin'
    if physics.exists():
        a=np.memmap(physics,dtype=[('ns','<i8'),('states','<f8',28),('contacts','<u4')],mode='r')
        if np.any(a['contacts']):
            save(OUT/'contact_stop.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()));raise RuntimeError('Contact: all further launches prohibited; immediate report required')
    if returned['error']:
        from completion29 import reconcile
        if not reconcile(tag):raise RuntimeError('Native task failed; retain evidence and diagnose before any retry: '+returned['error'])
    if trace_enabled:
        from file_probe29 import review
        leak=review(tag,armed=True)
        if not leak['qualified']:raise RuntimeError('Armed planning-node NOLEAK proof failed')
        from f1_no_leak31 import review as full_truth_review
        full_truth_review(tag)
    print('TASK_RETURNED',tag,classification['category'],flush=True)
    return tag

if __name__=='__main__':
    sys.path[:0]=[str(Path(__file__).parent/'harness'),str(WORKTREE/'experiments/viscdf_round22/harness')]
    p=argparse.ArgumentParser();p.add_argument('cohort');p.add_argument('index',type=int);p.add_argument('--attempt',type=int,default=1);p.add_argument('--dry-run',action='store_true');a=p.parse_args();run(a.cohort,a.index,a.attempt,a.dry_run)
