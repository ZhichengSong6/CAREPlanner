"""One registered Round29 window; no automatic retries or parameter changes."""
import argparse,subprocess,sys
from round26_common import *

def run(cohort,index,attempt=1,dry_run=False):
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
    trace_enabled=row.get('rehearsal')=='R-GEN'
    if trace_enabled:
        probe=json.loads((OUT/'NOLEAK/low_overhead_probe.json').read_text())
        if not probe['qualified']:raise RuntimeError('Planner-only tracing not qualified on known original010')
        from file_probe29 import patch_private
        patch_private(prepared)
    from disk_accounting import watch,wait_ready
    watch(tag,Path(prepared['folder']));wait_ready()
    from start29 import check
    gate=check(prepared)
    if dry_run:
        from infrastructure_check31 import verify
        return verify(prepared,row)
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
    print('TASK_RETURNED',tag,classification['category'],flush=True)
    return tag

if __name__=='__main__':
    sys.path[:0]=[str(Path(__file__).parent/'harness'),str(WORKTREE/'experiments/viscdf_round22/harness')]
    p=argparse.ArgumentParser();p.add_argument('cohort');p.add_argument('index',type=int);p.add_argument('--attempt',type=int,default=1);p.add_argument('--dry-run',action='store_true');a=p.parse_args();run(a.cohort,a.index,a.attempt,a.dry_run)
