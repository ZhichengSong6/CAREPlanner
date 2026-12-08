"""Pause the identified GEN calculation without discarding its RRT state.

The old coordinator retains its kernel lease while stopped. Round26 may use
the host only when its exact registered holder and every GEN group member are
verified stopped. No old lock is removed or unlocked behind its owner.
"""
import fcntl, signal, subprocess
from contextlib import contextmanager
from round26_common import *

COORDINATOR=3594172
GEN=3594174
PAUSE=OUT/'HOST/current_GEN_pause.json'

def process(pid):
    p=Path('/proc')/str(pid)
    try:
        text=(p/'stat').read_text();v=text[text.rfind(')')+2:].split()
        return dict(pid=pid,state=v[0],ppid=int(v[1]),pgid=int(v[2]),start_ticks=int(v[19]),
            cmdline=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'))
    except (OSError,IndexError,ValueError):return None

def group(pgid):
    rows=[]
    for p in Path('/proc').glob('[0-9]*'):
        r=process(int(p.name))
        if r and r['pgid']==pgid and r['state']!='Z':rows.append(r)
    return rows

def checked_pause():
    if not PAUSE.exists():raise RuntimeError('No explicit GEN pause receipt')
    d=json.loads(PAUSE.read_text())
    if not d.get('active'):raise RuntimeError('GEN pause receipt is inactive')
    for original in d['leaders']:
        r=process(original['pid'])
        if not r or r['start_ticks']!=original['start_ticks']or r['cmdline']!=original['cmdline']:
            raise RuntimeError('GEN pause process identity changed')
        rows=group(original['pgid'])
        if not rows or any(r['state']not in('T','t')for r in rows):
            raise RuntimeError('Identified offline calculation is not fully stopped')
    return d

def may_borrow_pause(receipt,pid):
    if not receipt.get('allow_descendants'):return False
    owner=receipt.get('owner_identity',{});actual=process(owner.get('pid',-1))
    if not actual or any(actual.get(k)!=owner.get(k)for k in('pid','start_ticks','cmdline')):return False
    seen=set()
    while pid and pid not in seen:
        if pid==owner['pid']:return True
        seen.add(pid);row=process(pid)
        if not row:return False
        pid=row['ppid']
    return False

@contextmanager
def paused_GEN(reason,allow_descendants=False):
    # Host PID namespace is mandatory; PID1 and the actual disk monitor prove
    # that a restricted child namespace was not mistaken for an idle host.
    if process(2841139) is None:raise RuntimeError('Host monitor PID is invisible; use host execution context')
    existing=json.loads(PAUSE.read_text())if PAUSE.exists()else{}
    if existing.get('active'):
        if not may_borrow_pause(existing,os.getpid()):raise RuntimeError('Prior GEN pause requires explicit ownership recovery')
        checked_pause();path=OUT/'HOST/borrowed_pauses'/(str(time.time_ns())+'_'+str(os.getpid())+'.json')
        loan=dict(active=True,reason=reason,borrower_pid=os.getpid(),owner_pid=existing['owner_pid'],began_wall_ns=time.time_ns(),signals_sent=0)
        save(path,loan)
        try:yield dict(existing,borrowed=True)
        finally:
            checked_pause();loan.update(active=False,ended_wall_ns=time.time_ns());save(path,loan)
        return
    leaders=[]
    for pid,needle in ((COORDINATOR,'run_offline_continuation.py'),(GEN,'generate_native50')):
        r=process(pid)
        if r and r['state']!='Z':
            if needle not in r['cmdline']or r['pgid']!=pid:raise RuntimeError('GEN identity differs')
            if r['state']in('T','t'):raise RuntimeError('Do not take ownership of an unexplained existing pause')
            leaders.append(r)
    if leaders and len(leaders)!=2:raise RuntimeError('GEN coordinator/child lifetime requires review')
    d=dict(active=True,reason=reason,owner_pid=os.getpid(),owner_identity=process(os.getpid()),
        allow_descendants=allow_descendants,began_wall_ns=time.time_ns(),leaders=leaders)
    save(PAUSE,d)
    try:
        for r in leaders:os.killpg(r['pgid'],signal.SIGSTOP)
        deadline=time.monotonic()+5
        while leaders:
            if all(all(r['state']in('T','t')for r in group(p['pgid']))for p in leaders):break
            if time.monotonic()>deadline:raise RuntimeError('GEN failed to stop')
            time.sleep(.02)
        if leaders:checked_pause()
        d['stopped_wall_ns']=time.time_ns();save(PAUSE,d)
        yield d
    finally:
        latest=json.loads(PAUSE.read_text())
        if latest.get('resume_blocked'):
            raise RuntimeError('GEN remains paused: '+str(latest['resume_blocked']))
        gz=[r for p in Path('/proc').glob('[0-9]*')if(r:=process(int(p.name)))and
            any(x in r['cmdline'].split(' ')[0].rsplit('/',1)[-1]for x in('gzserver','gzclient'))and r['state']!='Z']
        if gz:
            d.update(error='Gazebo remains; GEN intentionally kept stopped',Gazebo=gz)
            save(PAUSE,d)
            raise RuntimeError(d['error'])
        for original in reversed(leaders):
            r=process(original['pid'])
            if r and r['start_ticks']==original['start_ticks']:os.killpg(original['pgid'],signal.SIGCONT)
        d.update(active=False,resumed_wall_ns=time.time_ns());save(PAUSE,d)
        save(OUT/'HOST/pauses'/(str(d['began_wall_ns'])+'.json'),d)

@contextmanager
def allocation(role):
    scratch_environment()
    own=(TMP/'host_allocation.lock').open('a');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    legacy=(ROOT/'.runtime_tmp/viscdf_round23/host_allocation.lock').open('a');legacy_acquired=False
    try:
        try:fcntl.flock(legacy,fcntl.LOCK_EX|fcntl.LOCK_NB);legacy_acquired=True
        except BlockingIOError:checked_pause()
        if any(Path(p).read_text().strip()in('gzserver','gzclient')for p in Path('/proc').glob('[0-9]*/comm')if Path(p).exists()):
            raise RuntimeError('Another Gazebo job is active')
        receipt=OUT/'host_allocations'/(str(time.time_ns())+'.json')
        row=dict(role=role,pid=os.getpid(),active=True,legacy_lock_acquired=legacy_acquired,
            paused_legacy_holder=None if legacy_acquired else checked_pause())
        save(receipt,row)
        try:yield
        finally:row.update(active=False,ended_wall_ns=time.time_ns());save(receipt,row)
    finally:
        if legacy_acquired:fcntl.flock(legacy,fcntl.LOCK_UN)
        legacy.close();fcntl.flock(own,fcntl.LOCK_UN);own.close()

