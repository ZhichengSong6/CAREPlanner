"""Round26 paper experiments; importing this module never starts a job."""
import os, json, time, hashlib
from pathlib import Path

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WORKTREE = Path(__file__).resolve().parents[2]
STUDY = ROOT/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT = STUDY/'viscdf_round31'
R25 = STUDY/'viscdf_round25'
R26 = STUDY/'viscdf_round26'
R27 = STUDY/'viscdf_round27'
R28 = STUDY/'viscdf_round28'
R29 = STUDY/'viscdf_round29'
R24 = STUDY/'viscdf_round24'
R23 = STUDY/'viscdf_round23'
R22 = STUDY/'viscdf_round22'
TMP = ROOT/'.runtime_tmp/viscdf_round31'
F0_SOURCE = ROOT/'.runtime_tmp/c629_build/phase_e_exact/tree'
FROZEN_AVX = ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree'
DISK = R23/'disk_v2'
CONTROLLER = 'eb5c9ab81f15e46b4464e00e53ab278527ca4ac928937d2fb01bf8ba11df6edd'
JOINTS = ['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']
LINKS = ['link1','link2','link3','link4','wrist_link1','wrist_link2','wrist_link3']

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20), b''): h.update(block)
    return h.hexdigest()

def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.new.'+str(os.getpid()))
    with temporary.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.write('\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(temporary, path)

def immutable(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError('Frozen registration changed: '+str(path))
    else: save(path, value)

def scratch_environment():
    TMP.mkdir(parents=True, exist_ok=True)
    for name in ('TMPDIR','TMP','TEMP'): os.environ[name] = str(TMP)

def allocation(role):
    from host_control import allocation as lease
    return lease(role)


