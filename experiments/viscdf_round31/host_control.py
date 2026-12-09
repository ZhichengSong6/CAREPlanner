"""Identity-bound offline pauses and exclusive Gazebo lease; no stale PIDs."""
import fcntl,signal
from contextlib import contextmanager
from round26_common import *
PAUSE=OUT/'HOST/current_GEN_pause.json'
def process(pid):
    p=Path('/proc')/str(pid)
    try:
        text=(p/'stat').read_text();v=text[text.rfind(')')+2:].split()
        return dict(pid=pid,state=v[0],ppid=int(v[1]),pgid=int(v[2]),start_ticks=int(v[19]),cmdline=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'))
    except(OSError,IndexError,ValueError):return None
def group(pgid):return[r for p in Path('/proc').glob('[0-9]*')if(r:=process(int(p.name)))and r['pgid']==pgid and r['state']!='Z']
def monitor_identity():
    d=json.loads((DISK/'process.json').read_text());r=process(d['pid'])
    if not r or 'disk_watch_v2.py'not in r['cmdline']:raise RuntimeError('Actual resident disk-monitor PID is not visible/valid')
    return r
def registered_jobs():
    rows=[]
    for p in(OUT/'HOST/offline_jobs').glob('*.json'):
        d=json.loads(p.read_text());r=process(d['pid'])
        if not r or r['state']=='Z':continue
        if any(r[k]!=d[k]for k in('start_ticks','cmdline','pgid')):raise RuntimeError('Offline PID reused; do not signal it')
        rows.append(r)
    return rows
def checked_pause():
    d=json.loads(PAUSE.read_text());assert d['active']
    for original in d['leaders']:
        current=process(original['pid']);assert current and current['start_ticks']==original['start_ticks']
        assert all(p['state']in('T','t')for p in group(original['pgid']))
    return d
def gz_processes():return[r for p in Path('/proc').glob('[0-9]*')if(r:=process(int(p.name)))and r['state']!='Z'and r['cmdline'].split(' ',1)[0].rsplit('/',1)[-1]in('gzserver','gzclient')]
@contextmanager
def paused_GEN(reason,allow_descendants=False):
    if PAUSE.exists():
        previous=json.loads(PAUSE.read_text())
        if previous.get('active')and previous.get('owner_pid')==os.getpid():
            checked_pause();yield previous;return
    monitor_identity();leaders=registered_jobs();d=dict(active=True,owner_pid=os.getpid(),reason=reason,leaders=leaders,began_wall_ns=time.time_ns(),began_mono_ns=time.monotonic_ns())
    save(PAUSE,d)
    try:
        for r in leaders:os.killpg(r['pgid'],signal.SIGSTOP)
        deadline=time.monotonic()+5
        while leaders:
            if all(all(p['state']in('T','t')for p in group(r['pgid']))for r in leaders):break
            if time.monotonic()>deadline:raise RuntimeError('Offline process group did not pause')
            time.sleep(.01)
        checked_pause();yield d
    finally:
        if gz_processes():
            d.update(resume_blocked=True,reason='Gazebo still alive; keep offline jobs stopped');save(PAUSE,d)
        else:
            d.update(active=False,resumed_wall_ns=time.time_ns(),resumed_mono_ns=time.monotonic_ns());save(PAUSE,d)
            path=OUT/'HOST/pause_intervals.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('a')as f:f.write(json.dumps(d)+'\n');f.flush();os.fsync(f.fileno())
            for r in leaders:
                current=process(r['pid'])
                if current and current['start_ticks']==r['start_ticks']and r['state']not in('T','t'):os.killpg(r['pgid'],signal.SIGCONT)
@contextmanager
def allocation(role):
    scratch_environment();monitor_identity()
    with paused_GEN(role):
        own=(TMP/'host_allocation.lock').open('a');legacy=(ROOT/'.runtime_tmp/viscdf_round23/host_allocation.lock').open('a')
        try:
            fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(legacy,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if gz_processes():raise RuntimeError('Another Gazebo process is running')
            receipt=OUT/'host_allocations'/(str(time.time_ns())+'.json');r=dict(active=True,role=role,pid=os.getpid(),wall_ns=time.time_ns(),legacy_lock_acquired=True);save(receipt,r)
            try:yield
            finally:r.update(active=False,ended_wall_ns=time.time_ns());save(receipt,r)
        finally:fcntl.flock(legacy,fcntl.LOCK_UN);legacy.close();fcntl.flock(own,fcntl.LOCK_UN);own.close()
