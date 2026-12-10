"""Round31 A/B/C accounting. A errors cannot silently stop every stage."""
import subprocess,sys
from common31 import *
def record(check,kind,reason,attempt=1,scope=None):
    assert kind in('A','B','C')
    r=dict(wall_ns=time.time_ns(),check=check,kind=kind,reason=reason,attempt=attempt,scope=scope or check)
    append(OUT/'DR/exceptions.jsonl',r)
    if kind=='B':save(OUT/'P0/line_stop.json',dict(**r,all_launches_stopped=True,offline_work_allowed=True))
    elif kind=='A'and attempt>=3:save(OUT/'stage_stops'/(check+'.json'),dict(**r,only_dependencies_stopped=True))
    return r
def auxiliary(check,command,cwd,env=None):
    ledger=OUT/'AUX/attempts'/check;ledger.mkdir(parents=True,exist_ok=True)
    previous=list(ledger.glob('*.json'));attempt=len(previous)+1
    if attempt>3:raise RuntimeError('Auxiliary check exhausted; dependent stage only: '+check)
    with(ledger/('%02d.log'%attempt)).open('w')as f:p=subprocess.run(command,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT)
    r=dict(check=check,attempt=attempt,wall_ns=time.time_ns(),returncode=p.returncode,qualified=p.returncode==0,command=command,cwd=str(cwd))
    save(ledger/('%02d.json'%attempt),r)
    if p.returncode:record(check,'A','Auxiliary exit'+str(p.returncode),attempt)
    return r
