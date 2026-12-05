"""Serial continuation of already enrolled physical/offline work; no task arm.

Never clears stops, alters a production build, retries an adverse physical
result, or starts a task window. A failed phase leaves an explicit receipt.
"""
import argparse,os,signal,subprocess,sys,time
from round24_common import *

def command(pid):
    try:return Path('/proc/%d/cmdline'%pid).read_bytes().split(b'\0')
    except OSError:return []

def wait_owned(pid,script):
    while True:
        args=command(pid)
        if not args:return
        if not any(Path(os.fsdecode(arg)).name==script for arg in args if arg):
            raise RuntimeError('Recorded dispatcher PID now belongs to a different process')
        status=Path('/proc/%d/stat'%pid).read_text().split(') ',1)[1].split()[0]
        if status=='Z':return
        time.sleep(5)

def run(boundary_pid,s3_pid):
    receipt=OUT/'host_allocations/independent_gate_queue.json'
    state=dict(pid=os.getpid(),started_wall_ns=time.time_ns(),active=True,
               frozen_build_sha256=sha(OUT/'P3/final_build.json'),completed=[],task_windows_authorized_by_this_script=False)
    def phase(name):
        state.update(phase=name,updated_wall_ns=time.time_ns());save(receipt,state);print('Independent phase',name,flush=True)
    def step(script,*args):
        subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(script)),*map(str,args)],check=True,cwd=WORKTREE)
        state['completed'].append(script);save(receipt,state)
    try:
        phase('wait for existing fixed-enrollment S2 boundary dispatcher')
        wait_owned(boundary_pid,'run_s2_batches.py')
        result=json.loads((OUT/'P3/S2/boundary/result.json').read_text())
        if result.get('qualified')is not True or result['independent_in_band']<1000:
            raise RuntimeError('Boundary phase did not qualify; diagnose retained evidence before continuing')
        phase('finish dangerous UNKNOWN injections')
        step('s2_danger_production.py','--attempts',80)
        danger=json.loads((OUT/'P3/S2/danger/result.json').read_text())
        if not danger['qualified']or danger['valid']<50:raise RuntimeError('Danger enrollment incomplete; retain all attempts for review')
        phase('resume exact owned S3 dispatcher')
        args=command(s3_pid)
        if not any(Path(os.fsdecode(arg)).name=='run_s3_batches.py'for arg in args if arg):raise RuntimeError('Paused S3 dispatcher identity changed')
        old=OUT/'host_allocations/S3_dispatch_pause.json';r=json.loads(old.read_text())
        if r['pid']!=s3_pid:raise RuntimeError('Wrong S3 pause receipt')
        os.kill(s3_pid,signal.SIGCONT);r.update(resumed=True,resumed_wall_ns=time.time_ns(),resumed_by_pid=os.getpid());save(old,r)
        wait_owned(s3_pid,'run_s3_batches.py')
        s3=json.loads((OUT/'P3/S3/result.json').read_text())
        if not s3['qualified']or s3['trials']<1000:raise RuntimeError('S3 phase did not qualify; no automatic retry')
        step('s3_event_supplement.py');step('qualify_p3.py')
        phase('resume fixed offline scene generation')
        step('generate_scenes.py')
        phase('check all40 static scene loads without robot or benchmark arm')
        step('check_scene_loading.py')
        state.update(qualified=True)
    except BaseException as exc:
        state.update(qualified=False,error=repr(exc));raise
    finally:
        state.update(active=False,ended_wall_ns=time.time_ns());save(receipt,state)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--boundary-pid',type=int,required=True);p.add_argument('--s3-pid',type=int,required=True);a=p.parse_args();run(a.boundary_pid,a.s3_pid)
