"""Compile offline CUBE-4 ABI only; no production library is overwritten."""
import subprocess
import shlex
from common32 import OUT,TMP,HERE,sha,save,os,time


def run(libfcl=False):
    folder=TMP/'CUBE';folder.mkdir(parents=True,exist_ok=True)
    if libfcl:
        flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','fcl'],text=True))
        built=[]
        for name in ['cube_kernel32_libfcl','cube_reference32_libfcl_mesh']:
            source=HERE/(name+'.cpp');target=folder/(name+'.so')
            if target.exists():raise RuntimeError('Do not overwrite a compiled alternative')
            command=['/usr/bin/c++','-std=c++14','-O3','-shared','-fPIC',str(source),'-o',str(target),*flags]
            subprocess.run(command,check=True)
            built.append(dict(file=str(target),sha256=sha(target),source_sha256=sha(source),command=command))
        save(OUT/'CUBE/libfcl_shapes_build.json',dict(wall_ns=time.time_ns(),rows=built,offline_only=True,production_binary_changed=False))
        return
    target=folder/'cube_kernel32.so';temporary=target.with_suffix('.new')
    library='/opt/ros/noetic/lib/x86_64-linux-gnu/libhpp-fcl.so'
    source=HERE/'cube_kernel32.cpp'
    command=['/usr/bin/c++','-O3','-std=c++14','-shared','-fPIC',
        '-I/opt/ros/noetic/include','-I/usr/include/eigen3',str(source),library,
        '-Wl,-rpath,/opt/ros/noetic/lib/x86_64-linux-gnu','-o',str(temporary)]
    subprocess.run(command,check=True);os.replace(temporary,target)
    reference=folder/'cube_reference32.so';reference_tmp=reference.with_suffix('.new')
    reference_command=[v.replace('cube_kernel32.cpp','cube_reference32.cpp') if v==str(source) else v
                       for v in command]
    reference_command[-1]=str(reference_tmp)
    subprocess.run(reference_command,check=True);os.replace(reference_tmp,reference)
    save(OUT/'CUBE/kernel_build.json',dict(wall_ns=time.time_ns(),file=str(target),
        sha256=sha(target),source_sha256=sha(source),command=command,
        library=library,library_sha256=sha(library),offline_only=True,
        reference_file=str(reference),reference_sha256=sha(reference),
        reference_source_sha256=sha(HERE/'cube_reference32.cpp'),reference_command=reference_command))
    print('OFFLINE_CUBE_KERNEL_BUILT',sha(target),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--libfcl',action='store_true')
    args=parser.parse_args();run(libfcl=args.libfcl)
