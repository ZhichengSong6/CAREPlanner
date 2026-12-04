"""Isolated F+ native build from retained compiler recipes; never overwrite F0."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
from common import ROOT, WORKTREE, OUT, sha, save

TARGETS={'trajectory_execution_manager_node':'egocentric_arm_planner',
         'velocity_qp_mpc_waypoint_node':'egocentric_arm_planner',
         'local_sparse_scp_planner_node':'egocentric_arm_planner',
         'trajectory_vbc_selector_temporal_cluster_node':'care_confidence_map',
         'brake_safety_monitor_b3_node':'care_confidence_map',
         'b3_probe':'care_confidence_map',
         'window_geometry':'care_confidence_map',
         'confidence_map_node':'care_confidence_map','care_velocity_controller':'care_velocity_controller'}
FOLDER=ROOT/'.runtime_tmp/viscdf_round22/Fplus_build'


def inventory():
    files={}
    for sub in ('src','scripts'):
        for p in sorted((WORKTREE/sub).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':files[str(p.relative_to(WORKTREE))]=sha(p)
    import hashlib
    return files,hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def build(target):
    pkg=TARGETS[target];folder=FOLDER/'native';folder.mkdir(parents=True,exist_ok=True)
    runtime=ROOT/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime'
    base=(ROOT/'build'/pkg) if target=='care_velocity_controller' else runtime/'build'/pkg
    offline=target in ('b3_probe','window_geometry')
    recipe_target='trajectory_vbc_selector_temporal_cluster_node' if target in ('brake_safety_monitor_b3_node','b3_probe','window_geometry') else target
    recipe=base/'CMakeFiles'/(recipe_target+'.dir')
    def normalized(text):return text.replace(str(runtime).replace('r1_unknown_task_lookahead_','r1_unknown_task_continuation_'),str(runtime))
    settings=dict(line.split(' = ',1) for line in normalized((recipe/'flags.make').read_text()).splitlines() if ' = ' in line)
    flags=[word for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for word in shlex.split(settings[key])]
    include=['-I'+str(WORKTREE/'src'/p/'include') for p in
        ('egocentric_arm_planner','care_confidence_map','care_collision_cdf','care_velocity_controller','arm_model','arm_trajectory')]
    include+=['-I'+str(WORKTREE/'src/third_party/piqp/include'),'-I'+str(ROOT/'devel/.private/care_velocity_controller/include')]
    link=shlex.split(normalized((recipe/'link.txt').read_text()));object_items=[p for p in link if p.startswith('CMakeFiles/'+recipe_target+'.dir/src/') and p.endswith('.cpp.o')]
    units=[p.split('/src/',1)[-1][:-2] for p in object_items]
    if target=='brake_safety_monitor_b3_node':units=['brake_safety_monitor_b3_node.cpp']
    if target=='b3_probe':units=['b3_probe.cpp']
    if target=='window_geometry':units=['window_geometry.cpp']
    if target=='trajectory_execution_manager_node' and 'trajectory_execution_manager.cpp' not in units:units.append('trajectory_execution_manager.cpp')
    if not units:raise ValueError('No original source units in recipe')
    objects=[];source_hashes={};objdir=FOLDER/(target+'.objects');objdir.mkdir(exist_ok=True)
    for unit in units:
        source=(WORKTREE/'experiments/viscdf_round22'/unit) if offline else WORKTREE/'src'/pkg/'src'/unit
        obj=objdir/(unit+'.o');source_hashes[str(source.relative_to(WORKTREE))]=sha(source)
        args=['/usr/bin/c++',*include,*flags,*(['-include','pinocchio/fwd.hpp'] if unit=='local_sparse_scp_planner.cpp' else []),
              *(['-fPIC'] if offline else []),'-c',str(source),'-o',str(obj)]
        print('Compile F+',target,unit,flush=True);subprocess.run(args,cwd=base,check=True);objects.append(str(obj))
    insertion=link.index(object_items[0]);link=[p for p in link if p not in object_items];link[insertion:insertion]=objects
    filename='libcare_velocity_controller.so' if target=='care_velocity_controller' else target+'.so' if offline else target
    if offline:link.insert(1,'-shared')
    temp=folder/(filename+'.new');link[link.index('-o')+1]=str(temp)
    baseline=json.loads((WORKTREE/'experiments/viscdf_round22/baseline.json').read_text())
    libraries={Path(p['file']).name:p['file'] for p in baseline['F0_binaries'].values() if p['file'].endswith('.so')}
    link=[libraries.get(Path(p).name,p) if p.endswith('.so') else p for p in link]
    subprocess.run([*link,'-lcrypto'],cwd=base,check=True)
    # Atomic replacement is essential: an old prefix entry may be a symlink
    # to the frozen binary. Linking directly through it would damage F0.
    os.replace(temp,folder/filename)
    files,fingerprint=inventory()
    meta=dict(target=target,file=str(folder/filename),sha256=sha(folder/filename),sources=source_hashes,
        source_inventory_sha256=fingerprint,flags_recipe_sha256=sha(recipe/'flags.make'),link_recipe_sha256=sha(recipe/'link.txt'),
        frozen_libraries=libraries,baseline_commit='9331b24')
    save(OUT/'build'/(target+'.json'),meta);print('Built F+',target,meta['sha256'],flush=True)
    return meta


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('targets',nargs='+',choices=list(TARGETS));a=p.parse_args()
    for target in a.targets:build(target)
