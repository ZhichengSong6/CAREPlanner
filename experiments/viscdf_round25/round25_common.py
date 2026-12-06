"""Round25 paths and authority. Importing never starts a simulator."""
import os,json,time,hashlib,fcntl
from pathlib import Path
from contextlib import contextmanager

ROOT=Path('/home/zhicheng/Project/CAREPlanner')
WORKTREE=Path(__file__).resolve().parents[2]
STUDY=ROOT/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT=STUDY/'viscdf_round25'
R24=STUDY/'viscdf_round24';R23=STUDY/'viscdf_round23';R22=STUDY/'viscdf_round22'
TMP=ROOT/'.runtime_tmp/viscdf_round25'
F0_SOURCE=ROOT/'.runtime_tmp/c629_build/phase_e_exact/tree'
DISK=R23/'disk_v2'
CONTROLLER='eb5c9ab81f15e46b4464e00e53ab278527ca4ac928937d2fb01bf8ba11df6edd'
JOINTS=['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']
LINKS=['link1','link2','link3','link4','wrist_link1','wrist_link2','wrist_link3']
TMP.mkdir(parents=True,exist_ok=True)
for name in ('TMPDIR','TMP','TEMP'):os.environ[name]=str(TMP)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+'.new.'+str(os.getpid()))
    with temporary.open('w')as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)

@contextmanager
def allocation(role):
    lock=(ROOT/'.runtime_tmp/viscdf_round23/host_allocation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for file in Path('/proc').glob('[0-9]*/comm'):
        try:name=file.read_text().strip()
        except OSError:continue
        if name in ('gzserver','gzclient'):raise RuntimeError('Gazebo active; offline bulk computation forbidden')
    file=OUT/'host_allocations'/(str(time.time_ns())+'.json');value=dict(role=role,pid=os.getpid(),active=True)
    save(file,value)
    try:yield
    finally:value.update(active=False,ended_wall_ns=time.time_ns());save(file,value);fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
