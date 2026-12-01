"""Freeze a separate F deployment; never rewrite an enrolled B binary or source."""
import argparse,copy,shutil,subprocess
from pathlib import Path
from round11_build import compile_target,PLANNER,VBC
from round11_sources import copy_tree
from run_round8_regression import STUDY,load,save,digest

SOURCES=[
 'src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp',
 'src/care_confidence_map/include/care_confidence_map/evidence_clock_barrier.hpp',
 'src/egocentric_arm_planner/scripts/request_invariant_node.py',
 'src/egocentric_arm_planner/scripts/request_invariant.py',
 'src/egocentric_arm_planner/scripts/occupied_approach_execution.py',
 'src/egocentric_arm_planner/scripts/wrist_sparse.py',
 'src/egocentric_arm_planner/scripts/source_clock_barrier.py',
]

def prepare(root,target):
 w=Path(__file__).resolve().parents[2];out=root/STUDY/'612_round16'
 base=load(out/'c/native_f.json');folder=root/'.runtime_tmp/c626_build/G2_Round16_F';tree=folder/'tree'
 planner='src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp'
 patch=subprocess.check_output(['git','diff','f74a9cd','--',planner],cwd=w)
 if not tree.exists():
  copy_tree(Path(base['source_tree']),tree)
  shutil.copy2(Path(base['source_tree'])/'round3_sources.json',tree/'round3_sources.json')
  subprocess.run(['patch','--batch','--forward','-p1'],input=patch,cwd=tree,check=True)
 if not (folder/'prepared.json').exists():
  for rel in SOURCES:
   (tree/rel).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(w/rel,tree/rel)
  save(folder/'prepared.json',dict(base=base['source_tree'],patch=__import__('hashlib').sha256(patch).hexdigest(),sources={r:digest(tree/r) for r in SOURCES}))
 native=copy.deepcopy(base)
 record=out/'c/native_fixes.json'
 if record.exists():native=load(record)
 native.update(pipeline='G2_Round16_F',source_tree=str(tree),round16_f_sources=SOURCES)
 meta=compile_target(root,folder,target)
 pkg='egocentric_arm_planner' if target==PLANNER else 'care_confidence_map'
 native['binaries']['devel/lib/'+pkg+'/'+target]=dict(file=str(folder/'native'/target),sha256=meta['sha256'])
 for rel in SOURCES+['src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp']:
  native['changed_sources'][rel]=digest(tree/rel)
 for rel,info in native['binaries'].items():
  file=folder/'native'/Path(rel).name
  if not file.exists():file.symlink_to(Path(info['file']).resolve(strict=True))
 if not (folder/'safety').exists():(folder/'safety').symlink_to((Path(base['source_tree']).parent/'safety').resolve(strict=True),target_is_directory=True)
 manifest=load(tree/'round3_sources.json');manifest['files'].update(native['changed_sources'])
 manifest['native_sha256']=native['binaries']['devel/lib/egocentric_arm_planner/'+PLANNER]['sha256'];save(tree/'round3_sources.json',manifest)
 save(record,native)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--target',choices=[PLANNER,VBC],required=True);a=p.parse_args();prepare(a.workspace,a.target)
