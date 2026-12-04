"""Build the ROS bench from the actual production output translation units."""
import json
from pathlib import Path
import shlex
import subprocess
import os
from common import ROOT,WORKTREE,OUT,sha,save


def run():
    runtime=ROOT/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime'
    base=runtime/'build/egocentric_arm_planner';recipe=base/'CMakeFiles/velocity_qp_mpc_waypoint_node.dir'
    def normalize(t):return t.replace(str(runtime).replace('r1_unknown_task_lookahead_','r1_unknown_task_continuation_'),str(runtime))
    settings=dict(line.split(' = ',1) for line in normalize((recipe/'flags.make').read_text()).splitlines() if ' = ' in line)
    flags=[word for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for word in shlex.split(settings[k])]
    includes=['-I'+str(WORKTREE/'src'/p/'include') for p in ('egocentric_arm_planner','care_confidence_map','care_velocity_controller','care_collision_cdf','arm_model','arm_trajectory')]
    includes+=['-I'+str(ROOT/'devel/.private/care_velocity_controller/include'),'-I'+str(WORKTREE/'src/third_party/piqp/include')]
    folder=ROOT/'.runtime_tmp/viscdf_round23/S3_native';folder.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__).resolve().with_name('s3_stock_outputs.cpp')]+[WORKTREE/'src/egocentric_arm_planner/src'/name for name in ('trajectory_execution_manager.cpp','velocity_qp_mpc_waypoint.cpp')]
    objects=[]
    for source in sources:
        obj=folder/(source.name+'.o');print('Compile S3 actual',source.name,flush=True)
        subprocess.run(['c++',*includes,*flags,'-DCARE_STOP_LATCH_BENCH','-c',str(source),'-o',str(obj)],cwd=base,check=True);objects.append(str(obj))
    link=shlex.split(normalize((recipe/'link.txt').read_text()));old=[p for p in link if p.startswith('CMakeFiles/velocity_qp_mpc_waypoint_node.dir/') and p.endswith('.o')]
    index=link.index(old[0]);link=[x for x in link if x not in old];link[index:index]=objects
    file=folder/'s3_actual_outputs';link[link.index('-o')+1]=str(file)
    if file.exists():
        archive=folder/'archive';archive.mkdir(exist_ok=True)
        previous=archive/(sha(file)+'.bin')
        if not previous.exists():os.link(file,previous)
    baseline=json.loads((WORKTREE/'experiments/viscdf_round22/baseline.json').read_text())
    libraries={Path(x['file']).name:x['file'] for x in baseline['F0_binaries'].values() if x['file'].endswith('.so')}
    link=[libraries.get(Path(p).name,p) if p.endswith('.so') else p for p in link]
    # Never link through a frozen/archive inode; atomically publish a new file.
    link[link.index('-o')+1]=str(file)+'.new'
    subprocess.run([*link,'/opt/ros/noetic/lib/libclass_loader.so','-lcrypto'],cwd=base,check=True)
    os.replace(str(file)+'.new',file)
    save(OUT/'build/s3_actual_outputs.json',dict(file=str(file),sha256=sha(file),
        sources={str(p.relative_to(WORKTREE)):sha(p) for p in sources},
        stock_controller_library_sha256=sha('/opt/ros/noetic/lib/libvelocity_controllers.so'),
        stock_output_gate_sha256=sha(ROOT/'.runtime_tmp/viscdf_round23/libstock_output_gate.so'),
        command_audit_header_sha256=sha(WORKTREE/'src/care_velocity_controller/include/care_velocity_controller/command_audit.hpp'),
        runtime_stop_header_sha256=sha(WORKTREE/'src/care_velocity_controller/include/care_velocity_controller/shared_stop_latch.hpp'),
        native_safety_timers_disabled=False))
    print(file,flush=True)


if __name__=='__main__':run()
