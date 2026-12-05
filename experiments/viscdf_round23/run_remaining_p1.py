"""Registered serial first-results only. Any failed gate returns for diagnosis."""
import json
import os
from pathlib import Path
import subprocess
import sys
from round23_common import OUT,TMP,WORKTREE

def run(first,last):
    registry=json.loads((OUT/'windows/preregistration_c2.json').read_text())['rows']
    launcher=WORKTREE/'experiments/viscdf_round23/harness/round23_windows.py'
    finish=WORKTREE/'experiments/viscdf_round23/finalize_window.py'
    for index in range(first,last+1):
        if index not in range(1,9):raise RuntimeError('Only unstarted P1 registrations1..8 allowed')
        ledger=[json.loads(line) for line in (OUT/'windows/starts.jsonl').open()]
        if any(r['index']==index for r in ledger):raise RuntimeError('This registration already started; never auto-repeat it')
        print('P1 registered launch',index,registry[index]['case'],registry[index]['scene'],flush=True)
        log=TMP/('P1_%02d_launch.log'%index)
        with log.open('wb') as stream:
            subprocess.run([sys.executable,str(launcher),'launch',str(index)],cwd=WORKTREE,env=os.environ,
                stdout=stream,stderr=subprocess.STDOUT,check=True)
        ledger=[json.loads(line) for line in (OUT/'windows/starts.jsonl').open()]
        entry=next(r for r in ledger if r['index']==index)
        log=TMP/('P1_%02d_review.log'%index)
        with log.open('wb') as stream:
            subprocess.run([sys.executable,str(finish),entry['tag']],cwd=WORKTREE,env=os.environ,
                stdout=stream,stderr=subprocess.STDOUT,check=True)
        result=json.loads((OUT/'windows'/entry['tag']/'result.json').read_text())
        print('P1 first result',entry['tag'],'reached',result['reached'],'time',result['arrival_sim_s'],
              'dmin_mm',1000*result['d_min_m'],'safe',result['safety_pass'],flush=True)

if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
