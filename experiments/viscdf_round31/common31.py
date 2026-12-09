"""Round31 authority. Importing never launches a process or clears a stop."""
import hashlib,json,os,time
from pathlib import Path
ROOT=Path('/home/zhicheng/Project/CAREPlanner')
WORKTREE=Path(__file__).resolve().parents[2]
STUDY=ROOT/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT=STUDY/'viscdf_round31';R30=STUDY/'viscdf_round30';R29=STUDY/'viscdf_round29';R28=STUDY/'viscdf_round28'
TMP=ROOT/'.runtime_tmp/viscdf_round31'
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def save(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.new.'+str(os.getpid()))
    with q.open('w')as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(q,p)
def scratch():
    TMP.mkdir(parents=True,exist_ok=True)
    for k in('TMPDIR','TMP','TEMP'):os.environ[k]=str(TMP)
def under(p,base):return p==base or base in p.parents
def append(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a')as f:f.write(json.dumps(value,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())
