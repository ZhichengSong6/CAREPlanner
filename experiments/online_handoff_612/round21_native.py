"""Compile a read-only auditor against production headers and the frozen native ABI."""
import argparse,shlex,subprocess
from pathlib import Path
from round21_protocol import stage,W
from run_round8_regression import save,digest
def build(root):
 out=stage(root)/'xa/native';out.mkdir(parents=True,exist_ok=True);rt=root/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime';recipe=rt/'build/care_confidence_map/CMakeFiles/trajectory_vbc_selector_temporal_cluster_node.dir'
 variables=dict(l.split(' = ',1) for l in (recipe/'flags.make').read_text().splitlines() if ' = ' in l);flags=[]
 for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS'):flags+=shlex.split(variables[k].replace('r1_unknown_task_continuation_','r1_unknown_task_lookahead_'))
 includes=['-I'+str(W/'src/care_confidence_map/include'),'-I'+str(W/'src/egocentric_arm_planner/include')];source=Path(__file__).with_name('round21_native_audit.cpp');obj=out/'audit.o';binary=out/'audit'
 subprocess.run(['/usr/bin/c++',*includes,*flags,'-O2','-c',str(source),'-o',str(obj)],check=True)
 link=shlex.split((recipe/'link.txt').read_text().replace('r1_unknown_task_continuation_','r1_unknown_task_lookahead_'));link=[x for x in link if not x.endswith('.cpp.o')];link[link.index('-o')+1]=str(binary);link.insert(1,str(obj));subprocess.run([*link,'-lcrypto'],cwd=recipe.parents[1],check=True)
 save(out/'build.json',dict(binary=str(binary),sha256=digest(binary),source_sha256=digest(source),production_path_header_sha256=digest(W/'src/care_confidence_map/include/care_confidence_map/unified_reference_audit.hpp'),production_margin_header_sha256=digest(W/'src/care_confidence_map/include/care_confidence_map/unified_margin.hpp'),scope='Calls production auditUnifiedReference; no actuator or ROS node started.'))
 return binary
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);print(build(p.parse_args().root))
