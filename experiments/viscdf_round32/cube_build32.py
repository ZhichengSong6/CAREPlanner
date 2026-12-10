"""Compile offline CUBE-4 ABI only; no production library is overwritten."""
import subprocess
from common32 import OUT,TMP,HERE,sha,save,os,time


def run():
    folder=TMP/'CUBE';folder.mkdir(parents=True,exist_ok=True)
    target=folder/'cube_kernel32.so';temporary=target.with_suffix('.new')
    library='/opt/ros/noetic/lib/x86_64-linux-gnu/libhpp-fcl.so'
    source=HERE/'cube_kernel32.cpp'
    command=['/usr/bin/c++','-O3','-std=c++14','-shared','-fPIC',
        '-I/opt/ros/noetic/include','-I/usr/include/eigen3',str(source),library,
        '-Wl,-rpath,/opt/ros/noetic/lib/x86_64-linux-gnu','-o',str(temporary)]
    subprocess.run(command,check=True);os.replace(temporary,target)
    save(OUT/'CUBE/kernel_build.json',dict(wall_ns=time.time_ns(),file=str(target),
        sha256=sha(target),source_sha256=sha(source),command=command,
        library=library,library_sha256=sha(library),offline_only=True))
    print('OFFLINE_CUBE_KERNEL_BUILT',sha(target),flush=True)


if __name__=='__main__':run()
