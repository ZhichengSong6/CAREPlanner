"""Serial offline CUBE queue, identity-registered for existing Gazebo pauses."""
import subprocess
from pathlib import Path
from common32 import OUT,HERE,WORKTREE,SYSTEM_PYTHON,sha,save,os,time
from host_control import process,gz_processes
from p0_driver31 import environment


def run():
    if gz_processes():raise RuntimeError('Register offline work before any new Gazebo allocation')
    identity=process(os.getpid())
    if identity is None or identity['pgid']!=os.getpid():raise RuntimeError('Separate owned process group required')
    save(OUT/'HOST/offline_jobs/CUBE32.json',identity)
    steps=[('cube_build32.py','CUBE/kernel_build.json'),
           ('cube_verify32.py','CUBE/CUBE4.json'),
           ('cube_rejections32.py','CUBE/CUBE2_delta0.json'),
           ('cube_measure32.py','CUBE/CUBE1.json')]
    completed=[]
    for name,result in steps:
        path=OUT/result
        if not path.exists():
            save(OUT/'CUBE/queue_status.json',dict(state='running',step=name,
                 completed=completed,pid=os.getpid(),wall_ns=time.time_ns()))
            with (OUT/'CUBE'/(name+'.log')).open('wb') as stream:
                subprocess.run([str(SYSTEM_PYTHON),'-u',str(HERE/name)],cwd=WORKTREE,
                    env=environment(),stdout=stream,stderr=subprocess.STDOUT,check=True)
        completed.append(dict(step=name,result=str(path),result_sha256=sha(path)))
        print('CUBE_OFFLINE_STEP_COMPLETE',name,flush=True)
    save(OUT/'CUBE/queue_status.json',dict(state='completed',completed=completed,
         all_subprocesses_joined=True,pid=os.getpid(),wall_ns=time.time_ns()))


if __name__=='__main__':run()
