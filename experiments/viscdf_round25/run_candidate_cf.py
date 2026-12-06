"""Finish all required unqualified candidate CF diagnostics; never selects one."""
import subprocess,sys
from round25_common import *

def run():
    commands=[['build_cf.py'],['verify_cf_adapter.py']]+[['cf_methods.py',method]for method in('M-A','M-B','M-C')]
    state=dict(active=True,started_wall_ns=time.time_ns(),completed=[],model_selected=False,task_windows_started=0)
    try:
        for command in commands:
            state['phase']=command;save(OUT/'TB3/CF/workflow.json',state)
            subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(command[0])),*command[1:]],cwd=WORKTREE,check=True)
            state['completed'].append(command)
        state['qualified']=True
    except BaseException as e:state.update(qualified=False,error=repr(e));raise
    finally:state.update(active=False,ended_wall_ns=time.time_ns());save(OUT/'TB3/CF/workflow.json',state)

if __name__=='__main__':run()
