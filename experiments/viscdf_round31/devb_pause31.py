"""Pause the owned generator coordinator before its workers can be respawned."""
import signal,subprocess,sys
from contextlib import contextmanager
from common31 import *
from host_control import process,group,gz_processes,registered_jobs,monitor_identity
def same(old):
    now=process(old['pid'])
    if now is None or now['state']=='Z':return None
    if any(now[k]!=old[k]for k in ('start_ticks','pgid','cmdline')):raise RuntimeError('Owned process identity changed; do not signal')
    return now
def stopped(row):return all(r['state']in('T','t')for r in group(row['pgid']))
def wait_stopped(row):
    end=time.monotonic()+5
    while not stopped(row):
        if time.monotonic()>end:raise RuntimeError('Owned generator group did not pause')
        time.sleep(.01)
@contextmanager
def pause(reason,coordinator=None,workers=None,account_budget=True):
    assert not gz_processes();monitor_identity();scratch()
    if coordinator is None:
        original=json.loads((OUT/'HOST/P0_manual_pause.json').read_text())
        rows=[r for r in original['leaders']if 'devb31.py run'in r['cmdline']];assert len(rows)==1
        coordinator=rows[0]
    state=dict(active=True,reason=reason,owner_pid=os.getpid(),began_wall_ns=time.time_ns(),began_mono_ns=time.monotonic_ns(),leaders=[],budget_accounted=account_budget)
    record=OUT/'HOST/manual_blocks'/(str(state['began_wall_ns'])+'.json');save(record,state)
    def add(old):
        current=same(old)
        if current is None or any(r['pgid']==current['pgid']for r in state['leaders']):return
        state['leaders'].append(dict(current,resume_owned=current['state']not in('T','t')));save(record,state)
        if current['state']not in('T','t'):os.killpg(current['pgid'],signal.SIGSTOP)
        wait_stopped(current)
    try:
        add(coordinator)
        # With the coordinator stopped, this enumeration cannot race a new
        # child spawned between old workers being stopped and parent waiting.
        candidates=workers()if workers else[r for r in registered_jobs()if 'devb31.py'in r['cmdline']]
        for row in candidates:add(row)
        assert all(stopped(r)for r in state['leaders']);yield state
    finally:
        if gz_processes():
            state.update(resume_blocked=True,reason='Simulation still alive; generator remains paused');save(record,state)
        else:
            state.update(active=False,resumed_wall_ns=time.time_ns(),resumed_mono_ns=time.monotonic_ns())
            if account_budget:append(OUT/'HOST/pause_intervals.jsonl',state)
            save(record,state)
            for row in reversed(state['leaders']):
                current=same(row)
                if current is not None and row['resume_owned']:os.killpg(row['pgid'],signal.SIGCONT)
def fixture():
    scratch();children=[]
    try:
        for _ in range(2):children.append(subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True))
        parent,worker=[process(p.pid)for p in children];assert parent and worker
        os.killpg(worker['pgid'],signal.SIGSTOP);wait_stopped(worker)
        def get_workers():
            assert stopped(parent),'Parent must stop before worker enumeration';return[worker]
        with pause('Offline fixture only',parent,get_workers,False)as state:assert all(stopped(r)for r in state['leaders'])
        assert not stopped(parent)and stopped(worker),'Only pause-owned running groups may resume'
        bad=dict(parent,start_ticks=parent['start_ticks']+1)
        try:same(bad)
        except RuntimeError:pass
        else:raise AssertionError('PID identity mismatch accepted')
        save(OUT/'checks/devb_pause'/('check_'+str(time.time_ns())+'.json'),dict(qualified=True,cwd=os.getcwd(),source_sha256=sha(__file__),parent_first=True,preexisting_pause_preserved=True,PID_reuse_rejected=True,real_research_not_signaled=True,global_budget_not_changed=True))
        print('DEVB_PARENT_FIRST_PAUSE_FIXTURE_PASS',os.getcwd(),flush=True)
    finally:
        for p in children:
            if p.poll()is None:os.killpg(p.pid,signal.SIGCONT);p.terminate()
            p.wait(timeout=5)
if __name__=='__main__':fixture()
