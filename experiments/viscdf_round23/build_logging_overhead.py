"""Link timing fixture to the exact production tracker object, no MPC."""
import json
import os
import shlex
import subprocess
from common import ROOT,WORKTREE,TMP,OUT,sha,save

def run():
    runtime=ROOT/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime'
    base=runtime/'build/egocentric_arm_planner';recipe=base/'CMakeFiles/trajectory_execution_manager_node.dir'
    normalize=lambda s:s.replace(str(runtime).replace('r1_unknown_task_lookahead_','r1_unknown_task_continuation_'),str(runtime))
    flags=dict(line.split(' = ',1) for line in normalize((recipe/'flags.make').read_text()).splitlines() if ' = ' in line)
    args=[v for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for v in shlex.split(flags[k])]
    includes=['-I'+str(WORKTREE/'src'/p/'include') for p in ('egocentric_arm_planner','care_confidence_map','care_velocity_controller','arm_model','arm_trajectory')]
    includes+=['-I'+str(runtime/'devel/.private/care_confidence_map/include')]
    src=Path(__file__).resolve().with_name('logging_overhead.cpp');obj=TMP/'logging_overhead.o';binary=TMP/'logging_overhead'
    subprocess.run(['c++',*includes,*args,'-c',str(src),'-o',str(obj)],cwd=base,check=True)
    link=shlex.split(normalize((recipe/'link.txt').read_text()));old=[p for p in link if p.startswith('CMakeFiles/trajectory_execution_manager_node.dir/') and p.endswith('.o')]
    index=link.index(old[0]);link=[p for p in link if p not in old]
    link[index:index]=[str(obj),str(TMP/'production_build/trajectory_execution_manager_node.objects/trajectory_execution_manager.cpp.o')]
    link[link.index('-o')+1]=str(binary)+'.new'
    baseline=json.loads((WORKTREE/'experiments/viscdf_round22/baseline.json').read_text())
    libraries={Path(v['file']).name:v['file'] for v in baseline['F0_binaries'].values() if v['file'].endswith('.so')}
    link=[libraries.get(Path(v).name,v) if v.endswith('.so') else v for v in link]
    subprocess.run([*link,'-lcrypto'],cwd=base,check=True);os.replace(str(binary)+'.new',binary)
    save(OUT/'build/logging_overhead.json',dict(file=str(binary),sha256=sha(binary),source_sha256=sha(src),scope='Production tracker publish and exact passive map-receipt method; no MPC'))

from pathlib import Path
if __name__=='__main__':run()
