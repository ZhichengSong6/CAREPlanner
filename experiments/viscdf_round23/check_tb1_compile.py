"""Syntax check with the pinned native verifier compiler flags."""
from pathlib import Path
import shlex
import subprocess
from round23_common import ROOT,WORKTREE,TMP,OUT,save,sha

def run():
    runtime=ROOT/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime'
    recipe=runtime/'build/care_confidence_map/CMakeFiles/trajectory_vbc_selector_temporal_cluster_node.dir/flags.make'
    text=recipe.read_text().replace(str(runtime).replace('r1_unknown_task_lookahead_','r1_unknown_task_continuation_'),str(runtime))
    settings=dict(line.split(' = ',1) for line in text.splitlines() if ' = ' in line)
    flags=[word for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS') for word in shlex.split(settings[key])]
    includes=['-I'+str(WORKTREE/'src'/p/'include') for p in ('egocentric_arm_planner','care_confidence_map','care_collision_cdf','care_velocity_controller','arm_model','arm_trajectory')]
    source=TMP/'tb1_header_syntax.cpp';source.write_text('#include <care_confidence_map/tb1_signoff.hpp>\nint main(){return 0;}\n')
    command=['/usr/bin/c++',*includes,*flags,'-fsyntax-only',str(source)]
    subprocess.run(command,cwd=recipe.parent,check=True)
    save(OUT/'TB1/header_compile.json',dict(passed=True,command=command,
        files={str(p):sha(p) for p in (WORKTREE/'src/care_confidence_map/include/care_confidence_map').glob('tb1_*.hpp')},
        physical_qualification=False))
    print('TB1 shared safety headers compile; not physical qualification')

if __name__=='__main__':run()
