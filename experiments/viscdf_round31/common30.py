"""Round30 authority and paths; imports never launch research work."""
import hashlib,json,os,time
from pathlib import Path
ROOT=Path('/home/zhicheng/Project/CAREPlanner')
WORKTREE=Path(__file__).resolve().parents[2]
STUDY=ROOT/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT=STUDY/'viscdf_round31'
R29=STUDY/'viscdf_round29'
R28=STUDY/'viscdf_round28'
TMP=ROOT/'.runtime_tmp/viscdf_round31'
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.new.'+str(os.getpid()))
    with tmp.open('w')as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def under(path,base):return path==base or base in path.parents
