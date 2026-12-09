"""Round31 authority. Importing never launches a process or clears a stop."""
import hashlib,json,os,time
from pathlib import Path
from paths_config31 import ROOT,WORKTREE,STUDY,OUT,TMP,R30,R29,R28,CONDA_PYTHON,SYSTEM_PYTHON,LEGACY_CHECKOUT,TRACE_METHOD_PROOF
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
