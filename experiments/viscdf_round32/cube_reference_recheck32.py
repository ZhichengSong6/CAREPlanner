"""Offline reference repair; preserve first trial and candidate kernel bytes."""
import shlex
import subprocess
from common32 import OUT,TMP,HERE,WORKTREE,SYSTEM_PYTHON,sha,save,os,time
from host_control import process,gz_processes
from p0_driver31 import environment


def run():
    if gz_processes():raise RuntimeError('Register offline worker before Gazebo')
    identity=process(os.getpid())
    if identity is None or identity['pgid']!=os.getpid():raise RuntimeError('Own process group required')
    save(OUT/'HOST/offline_jobs/CUBE_reference2.json',identity)
    original=OUT/'CUBE/CUBE4.json';before=sha(original)
    kernel=TMP/'CUBE/cube_kernel32.so';kernel_sha=sha(kernel)
    source=HERE/'cube_reference32_v2.cpp';target=TMP/'CUBE/cube_reference32_v2.so'
    flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','fcl'],text=True))
    command=['/usr/bin/c++','-std=c++14','-O3','-shared','-fPIC',str(source),'-o',str(target),*flags]
    with (OUT/'CUBE/reference2_compiler.log').open('wb') as log:
        subprocess.run(command,cwd=WORKTREE,stdout=log,stderr=subprocess.STDOUT,check=True)
    save(OUT/'CUBE/reference2_build.json',dict(wall_ns=time.time_ns(),command=command,
        source_sha256=sha(source),file=str(target),sha256=sha(target),
        candidate_kernel_sha256=kernel_sha,original_failed_trial_sha256=before,
        API_source='round24 scene_geometry.cpp validated CollisionObjectd API; exact pkg-config fcl flags reused'))
    with (OUT/'CUBE/reference2_verification.log').open('wb') as log:
        subprocess.run([str(SYSTEM_PYTHON),'-u',str(HERE/'cube_verify32.py'),'--reference-v2'],
            cwd=WORKTREE,env=environment(),stdout=log,stderr=subprocess.STDOUT,check=True)
    if sha(original)!=before or sha(kernel)!=kernel_sha:raise RuntimeError('First trial/candidate changed')
    proof=OUT/'CUBE/CUBE4_libFCL.json'
    save(OUT/'CUBE/reference2_completed.json',dict(wall_ns=time.time_ns(),
        all_subprocesses_joined=True,result=str(proof),result_sha256=sha(proof),
        candidate_kernel_unchanged=True,first_trial_retained=True))
    print('OFFLINE_REFERENCE2_COMPLETED',flush=True)


if __name__=='__main__':run()
