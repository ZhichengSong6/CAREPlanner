"""Reproduce missing registered clock-instrumented frozen translation units."""
import argparse
from pathlib import Path
from round19_protocol import stage
from run_round8_regression import STUDY,load,save,digest
from round11_sources import copy_tree
from round11_build import compile_target,PLANNER,QPW,VBC

def run(root):
    old=load(root/STUDY/'612_round15/c/native_xf.json');folder=root/'.runtime_tmp/c621_build/phase_e';tree=folder/'tree';folder.mkdir(parents=True,exist_ok=True)
    if not (stage(root)/'xf/source_recovery.json').exists():
        import importlib.util,sys
        package=Path(__file__).resolve().parents[1]/'phase_e_static_baseline_20261030'
        sys.path.insert(0,str(package))
        spec=importlib.util.spec_from_file_location('frozen_publication_prepare',package/'prepare.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        manifest=load(package/'source_manifest.json')
        for entry in manifest['files']:
            target=tree/entry['path'];target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() or target.is_symlink():target.unlink()
            if entry['kind']=='symlink':target.symlink_to(entry['target'])
            else:
                try:data=mod.source_bytes(entry)
                except RuntimeError:
                    original=root/entry['path']
                    if original.is_file() and digest(original)==entry['sha256']:data=original.read_bytes()
                    elif target.suffix not in ('.cpp','.cc','.h','.hpp','.inc','.py','.sh','.launch','.urdf','.xacro','.yaml','.world'):
                        continue # Missing publication docs/CI are not executable inputs.
                    else:raise
                target.write_bytes(data);target.chmod(entry['mode'])
        from runtime_portability import apply
        apply(tree)
        from round11_clock_install import install as clocks
        from c1_install_probe import install as hold
        clocks(tree);hold(tree)
        save(stage(root)/'xf/source_recovery.json',dict(publication_manifest_sha256=digest(package/'source_manifest.json'),
             source_files=len(manifest['files']),clock_port='registered round11 transforms',hold_probe='registered C1'))
    for rel,sha in old['changed_sources'].items():
        if rel.startswith('src/egocentric_arm_planner/') and digest(tree/rel)!=sha:raise ValueError('Frozen planning source differs: '+rel)
    rows=[]
    for target in (PLANNER,QPW,VBC):
        meta=compile_target(root,folder,target);item=old['binaries']['devel/lib/'+('care_confidence_map' if target==VBC else 'egocentric_arm_planner')+'/'+target]
        row=dict(target=target,expected_sha256=item['sha256'],rebuilt_sha256=meta['sha256'],byte_identical=meta['sha256']==item['sha256'],file=str(folder/'native'/target));rows.append(row);save(stage(root)/'xf/rebuilt.json',rows);print(row,flush=True)
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
