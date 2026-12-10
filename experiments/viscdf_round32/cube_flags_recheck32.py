"""Offline compiler-configuration audit; keeps every previous trial unchanged."""
import shlex
import subprocess
from pathlib import Path
from common32 import OUT,TMP,HERE,ROOT,WORKTREE,SYSTEM_PYTHON,sha,save,os,time
from host_control import process,gz_processes
from p0_driver31 import environment


def run(libfcl_candidate=False):
    if gz_processes():raise RuntimeError('Register before Gazebo allocation')
    identity=process(os.getpid())
    if identity is None or identity['pgid']!=os.getpid():raise RuntimeError('Own group required')
    save(OUT/'HOST/offline_jobs'/('CUBE_independent_shapes.json' if libfcl_candidate else 'CUBE_flags_audit.json'),identity)
    if libfcl_candidate:
        steps=[('cube_build32.py',['--libfcl']),('cube_verify32.py',['--libfcl-candidate']),
               ('cube_rejections32.py',['--libfcl-candidate'])]
        for script,args in steps:
            with (OUT/'CUBE'/(script+'.independent_shapes.log')).open('wb') as log:
                subprocess.run([str(SYSTEM_PYTHON),'-u',str(HERE/script),*args],cwd=WORKTREE,
                    env=environment(),stdout=log,stderr=subprocess.STDOUT,check=True)
        save(OUT/'CUBE/libfcl_shapes_completed.json',dict(wall_ns=time.time_ns(),
            all_subprocesses_joined=True,results=[dict(file=str(OUT/'CUBE'/n),sha256=sha(OUT/'CUBE'/n))
              for n in ['CUBE4_libfcl_mesh_reference.json','CUBE2_delta0_libfcl.json']],
            prior_trials_preserved=True,production_binary_changed=False))
        print('INDEPENDENT_GEOMETRIC_REPRESENTATION_AUDIT_COMPLETED',flush=True)
        return
    recipe=ROOT/'build/care_confidence_map/CMakeFiles/trajectory_vbc_selector_temporal_cluster_node.dir/flags.make'
    entries=dict(line.split(' = ',1) for line in recipe.read_text().splitlines() if ' = ' in line)
    flags=[v for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for v in shlex.split(entries[key])]
    target=TMP/'CUBE/cube_kernel32_production_flags.so'
    library=Path('/opt/ros/noetic/lib/x86_64-linux-gnu/libhpp-fcl.so')
    command=['/usr/bin/c++','-shared','-fPIC',*flags,str(HERE/'cube_kernel32.cpp'),str(library),
        '-Wl,-rpath,/opt/ros/noetic/lib/x86_64-linux-gnu','-o',str(target)]
    with (OUT/'CUBE/production_flags_compiler.log').open('wb') as log:
        subprocess.run(command,cwd=WORKTREE,stdout=log,stderr=subprocess.STDOUT,check=True)
    save(OUT/'CUBE/production_flags_build.json',dict(wall_ns=time.time_ns(),
        recipe=str(recipe),recipe_sha256=sha(recipe),command=command,file=str(target),sha256=sha(target),
        source_sha256=sha(HERE/'cube_kernel32.cpp'),geometry_source_unchanged=True,
        old_binary_retained=True,production_binary_changed=False))
    for script,args in [('cube_verify32.py',['--reference-v2','--production-flags']),
                        ('cube_rejections32.py',['--production-flags'])]:
        with (OUT/'CUBE'/(script+'.production_flags.log')).open('wb') as log:
            subprocess.run([str(SYSTEM_PYTHON),'-u',str(HERE/script),*args],cwd=WORKTREE,
                env=environment(),stdout=log,stderr=subprocess.STDOUT,check=True)
    save(OUT/'CUBE/production_flags_completed.json',dict(wall_ns=time.time_ns(),
        all_subprocesses_joined=True,results=[dict(file=str(OUT/'CUBE'/n),sha256=sha(OUT/'CUBE'/n))
            for n in ['CUBE4_production_flags.json','CUBE2_delta0_production_flags.json']]))
    print('OFFLINE_COMPILER_AUDIT_COMPLETED',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--libfcl-candidate',action='store_true')
    args=parser.parse_args();run(libfcl_candidate=args.libfcl_candidate)
