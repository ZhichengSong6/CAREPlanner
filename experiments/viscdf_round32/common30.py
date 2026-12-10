"""Round30 authority and paths; imports never launch research work."""
import hashlib,json,os,time
from pathlib import Path
from paths_config31 import ROOT,WORKTREE,STUDY,OUT,R29,R28,TMP,CONDA_PYTHON,SYSTEM_PYTHON,LEGACY_CHECKOUT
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
