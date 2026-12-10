"""Registered development-only offline postprocessing; pauses during windows."""
import subprocess
from common32 import OUT,HERE,WORKTREE,save,sha,os,time
from p0_driver31 import environment
from host_control import process,gz_processes


def run():
    if gz_processes():raise RuntimeError('Register before a new simulation allocation')
    identity=process(os.getpid())
    if identity is None or identity['pgid']!=os.getpid():raise RuntimeError('Own process group required')
    save(OUT/'HOST/offline_jobs/CUBE_followup.json',identity)
    for script,destination in [('dev17_chronology32.py','P3/dev17_chronology.json'),('cube_paths32.py','CUBE/CUBE3_delta0.json')]:
        if (OUT/destination).exists():raise RuntimeError('Completed trial must not be overwritten')
        with (OUT/'CUBE'/(script+'.log')).open('wb') as log:
            subprocess.run(['/usr/bin/python3','-u',str(HERE/script)],cwd=WORKTREE,env=environment(),stdout=log,stderr=subprocess.STDOUT,check=True)
    save(OUT/'CUBE/followup_completed.json',dict(wall_ns=time.time_ns(),all_subprocesses_joined=True,
        outputs=[dict(file=str(OUT/n),sha256=sha(OUT/n)) for n in ['P3/dev17_chronology.json','CUBE/CUBE3_delta0.json']]))
    print('CUBE_DEVELOPMENT_FOLLOWUP_COMPLETE',flush=True)


if __name__=='__main__':run()
