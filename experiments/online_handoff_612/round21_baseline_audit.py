"""Build the e850a4e production path function for paired decision replay."""
import argparse,subprocess,shlex
from pathlib import Path
from round21_protocol import W,stage
from run_round8_regression import save,digest

def run(root):
 out=stage(root)/'xa/baseline';include=out/'include/care_confidence_map';include.mkdir(parents=True,exist_ok=True)
 source=Path(__file__).with_name('round21_native_audit.cpp').read_text();a=source.index('   double speed=0.;');b=source.index('   std::cout',a);source=source[:a]+'   double speed=0.;\n'+source[b:];cpp=out/'audit.cpp';cpp.write_text(source)
 header='src/care_confidence_map/include/care_confidence_map/unified_reference_audit.hpp';old=subprocess.check_output(['git','show','e850a4e:'+header],cwd=W,text=True);(include/'unified_reference_audit.hpp').write_text(old)
 (include/'unified_margin.hpp').write_bytes(subprocess.check_output(['git','show','e850a4e:src/care_confidence_map/include/care_confidence_map/unified_margin.hpp'],cwd=W))
 rt=root/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime';recipe=rt/'build/care_confidence_map/CMakeFiles/trajectory_vbc_selector_temporal_cluster_node.dir';variables=dict(l.split(' = ',1) for l in (recipe/'flags.make').read_text().splitlines() if ' = ' in l);flags=[]
 for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS'):flags+=shlex.split(variables[k].replace('r1_unknown_task_continuation_','r1_unknown_task_lookahead_'))
 obj=out/'audit.o';binary=out/'audit';subprocess.run(['/usr/bin/c++','-I'+str(out/'include'),'-I'+str(W/'src/care_confidence_map/include'),'-I'+str(W/'src/egocentric_arm_planner/include'),*flags,'-O2','-c',str(cpp),'-o',str(obj)],check=True)
 link=shlex.split((recipe/'link.txt').read_text().replace('r1_unknown_task_continuation_','r1_unknown_task_lookahead_'));link=[x for x in link if not x.endswith('.cpp.o')];link[link.index('-o')+1]=str(binary);link.insert(1,str(obj));subprocess.run([*link,'-lcrypto'],cwd=recipe.parents[1],check=True)
 save(out/'build.json',dict(binary=str(binary),sha256=digest(binary),baseline='e850a4e',production_path_header_sha256=digest(include/'unified_reference_audit.hpp')));print(binary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
