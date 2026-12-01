"""Isolated native diagnostics; preserve inherited clock and hold instrumentation."""
import argparse,copy,shutil,subprocess
from pathlib import Path
from round11_sources import copy_tree
from round11_build import compile_target, MAP, PLANNER
from run_round8_regression import STUDY,load,save,digest


def prepare(root,target):
    w=Path(__file__).resolve().parents[2]
    base=load(root/STUDY/'612_round15/c/native_grid_s.json')
    folder=root/'.runtime_tmp/c626_build/G2_Round16'
    tree=folder/'tree'
    if not tree.exists():
        copy_tree(Path(base['source_tree']),tree)
        shutil.copy2(Path(base['source_tree'])/'round3_sources.json',tree/'round3_sources.json')
        # Apply the tracked change on top of historical instrumented sources,
        # rather than replacing the planner and silently losing C1 probes.
        files=['src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp',
               'src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp']
        patch=subprocess.check_output(['git','diff','b8c4c9b','--',*files],cwd=w)
        subprocess.run(['patch','--batch','--forward','-p1'],input=patch,cwd=tree,check=True)
        for rel in ['src/care_confidence_map/src/confidence_map_node.cpp',
                    'src/egocentric_arm_planner/include/egocentric_arm_planner/named_failure_terminal.hpp']:
            shutil.copy2(w/rel,tree/rel)
        save(folder/'prepared.json',dict(base_source=base['source_tree'],patch_sha256=__import__('hashlib').sha256(patch).hexdigest(),
             source_revision='b8c4c9b plus declared Round16 changes; inherited C1 and task clock hooks retained'))
    if not (tree/'round3_sources.json').exists():
        shutil.copy2(Path(base['source_tree'])/'round3_sources.json',tree/'round3_sources.json')
    meta=compile_target(root,folder,target)
    native=copy.deepcopy(base);native.update(pipeline='G2_Round16',source_tree=str(tree))
    if (root/STUDY/'612_round16/c/native_f.json').exists():native=load(root/STUDY/'612_round16/c/native_f.json')
    pkg='care_confidence_map' if target==MAP else 'egocentric_arm_planner'
    native['binaries']['devel/lib/'+pkg+'/'+target]=dict(file=str(folder/'native'/target),sha256=meta['sha256'])
    for rel in ['src/care_confidence_map/src/confidence_map_node.cpp',
                'src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp',
                'src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp',
                'src/egocentric_arm_planner/include/egocentric_arm_planner/named_failure_terminal.hpp']:
        native['changed_sources'][rel]=digest(tree/rel)
    for rel,info in native['binaries'].items():
        path=folder/'native'/Path(rel).name
        if not path.exists():path.symlink_to(Path(info['file']).resolve(strict=True))
    safety=folder/'safety'
    if not safety.exists():safety.symlink_to((Path(base['source_tree']).parent/'safety').resolve(strict=True),target_is_directory=True)
    manifest=load(tree/'round3_sources.json')
    manifest['native_sha256']=native['binaries']['devel/lib/egocentric_arm_planner/'+PLANNER]['sha256']
    manifest['files'].update(native['changed_sources']);save(tree/'round3_sources.json',manifest)
    save(root/STUDY/'612_round16/c/native_f.json',native)
    return native


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--target',choices=[MAP,PLANNER],default=MAP);a=p.parse_args();prepare(a.workspace,a.target)
