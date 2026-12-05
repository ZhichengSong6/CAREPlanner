"""Isolated TB1 selector/monitor/geometry. The B3 executable is not a target."""
import os
from pathlib import Path
import shlex
import subprocess
from round24_common import ROOT,WORKTREE,TMP,OUT,sha,save

TARGETS={
    'tb2_signoff_bench_node':('experiments/viscdf_round24/tb2_signoff_bench_node.cpp',False),
    'tb2_online':('experiments/viscdf_round24/tb2_online_api.cpp',True),
    'tb2_reference':('experiments/viscdf_round24/tb2_forecast_api.cpp',True),
    'tb2_monitor_node':('src/care_confidence_map/src/tb1_monitor_node.cpp',False),
    'tb2_forecast':('experiments/viscdf_round24/tb2_forecast_api.cpp',True),
    'trajectory_vbc_selector_temporal_cluster_node':('src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp',False),
    'confidence_map_node':('src/care_confidence_map/src/confidence_map_node.cpp',False),
}

def build(target,syntax=False,p3=False):
    relative,shared=TARGETS[target]
    runtime=ROOT/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime'
    base=runtime/'build/care_confidence_map'
    original=target if target=='confidence_map_node' else 'trajectory_vbc_selector_temporal_cluster_node'
    recipe=base/'CMakeFiles'/(original+'.dir')
    def normalize(text):return text.replace(str(runtime).replace('r1_unknown_task_lookahead_','r1_unknown_task_continuation_'),str(runtime))
    settings=dict(line.split(' = ',1) for line in normalize((recipe/'flags.make').read_text()).splitlines() if ' = ' in line)
    flags=[word for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for word in shlex.split(settings[key])]
    includes=['-I'+str(WORKTREE/'src'/p/'include') for p in ('egocentric_arm_planner','care_confidence_map','care_collision_cdf','care_velocity_controller','arm_model','arm_trajectory')]
    includes.append('-I'+str(ROOT/'.runtime_tmp/c629_build/LV2/tree/src/care_confidence_map/include'))
    source=WORKTREE/relative;folder=TMP/('P3_native' if p3 else 'TB2_native');folder.mkdir(parents=True,exist_ok=True)
    obj=folder/(target+'.o');dependencies=folder/(target+'.d')
    command=['/usr/bin/c++',*includes,*flags,*(['-include','pinocchio/fwd.hpp'] if target=='confidence_map_node' else [])]
    if syntax:
        subprocess.run([*command,'-fsyntax-only',str(source)],cwd=base,check=True);return
    subprocess.run([*command,*(['-fPIC'] if shared else []),'-MMD','-MF',str(dependencies),'-c',str(source),'-o',str(obj)],cwd=base,check=True)
    link=shlex.split(normalize((recipe/'link.txt').read_text()))
    objects=[p for p in link if p.startswith('CMakeFiles/'+original+'.dir/src/') and p.endswith('.cpp.o')]
    insertion=link.index(objects[0]);link=[p for p in link if p not in objects];link.insert(insertion,str(obj))
    destination=folder/(target+('.so' if shared else ''));temporary=Path(str(destination)+'.new')
    link[link.index('-o')+1]=str(temporary)
    if shared:link.insert(1,'-shared')
    # Bind every native shared library to the recorded F0 artifact, rather
    # than whichever main-tree library happens to occupy a recipe pathname.
    import json
    baseline=json.loads((WORKTREE/'experiments/viscdf_round22/baseline.json').read_text())
    libraries={Path(v['file']).name:v['file'] for v in baseline['F0_binaries'].values() if v['file'].endswith('.so')}
    link=[libraries.get(Path(word).name,word) if word.endswith('.so') else word for word in link]
    subprocess.run([*link,'-lcrypto','-pthread'],cwd=base,check=True);os.replace(temporary,destination)
    deptext=dependencies.read_text()
    forbidden=['brake_bound_b3','brake_table_b3','brake_safety_b3','brake_safety_monitor_b3']
    if any(token in deptext for token in forbidden):raise RuntimeError('B3 reached the final TB1 compiler dependency graph')
    tokens=shlex.split(deptext.replace('\\\n',' ').split(':',1)[1])
    source_dependencies={}
    for token in tokens:
        dependency=Path(token)
        if not dependency.is_absolute():dependency=base/dependency
        dependency=dependency.resolve()
        if dependency.is_file():source_dependencies[str(dependency)]=sha(dependency)
    save(OUT/('P3/native_build' if p3 else 'TB2/native_build')/(target+'.json'),dict(file=str(destination),sha256=sha(destination),
        source=str(source),source_sha256=sha(source),dependency_sha256=sha(dependencies),
        source_dependencies=source_dependencies,
        frozen_libraries={name:dict(file=file,sha256=sha(file)) for name,file in libraries.items()},
        forbidden_B3_dependencies=[],compile_command=command,link_command=link,
        physical_qualification=False,controller_plugin_replaced=False))
    print('TB1 built',target,sha(destination),flush=True)
    return destination

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('targets',nargs='+',choices=list(TARGETS));parser.add_argument('--syntax',action='store_true');parser.add_argument('--p3',action='store_true')
    args=parser.parse_args()
    for target in args.targets:build(target,args.syntax,args.p3)
