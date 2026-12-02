"""Isolated R18 deployment; preserve every historical R17 executable and source."""
import argparse,copy,shutil,subprocess,os
from pathlib import Path
from round18_protocol import W,BASELINE,stage
from round11_sources import copy_tree
from run_round8_regression import STUDY,load,save,digest
import round11_build as build

CHANGED=['src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp',
 'src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp',
 'src/care_confidence_map/src/confidence_map_node.cpp',
 'src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp']
ADDED=['src/egocentric_arm_planner/include/egocentric_arm_planner/liveness_task_policy.hpp',
 'src/care_confidence_map/include/care_confidence_map/snapshot_receipt.hpp']

def prepare(root):
    out=stage(root);base=root/'.runtime_tmp/c627_build/F17G';folder=root/'.runtime_tmp/c628_build/F18';tree=folder/'tree'
    original=load(root/STUDY/'612_round17/c/native_g1.json');folder.mkdir(parents=True,exist_ok=True)
    patch=subprocess.check_output(['git','diff',BASELINE,'--',*CHANGED],cwd=W)
    sha=__import__('hashlib').sha256(patch).hexdigest()
    if (folder/'registration.json').exists():
        receipt=load(folder/'registration.json')
        if receipt['patch_sha256']==sha and all(digest(W/r)==v for r,v in receipt['added'].items()):
            return folder,original
        if list(out.glob('*/attempts/*.json')):
            raise ValueError('R18 code cannot change after any exposure')
    if not tree.exists():copy_tree(base/'tree',tree)
    shutil.copy2(base/'tree/round3_sources.json',tree/'round3_sources.json')
    # copy_tree uses hardlinks for immutable files. Replace mutation targets
    # before patching, including headers consumed by other archived builds.
    for rel in CHANGED:
        p=tree/rel;tmp=p.with_suffix('.r18copy');shutil.copy2(base/'tree'/rel,tmp);os.replace(tmp,p)
    subprocess.run(['patch','--batch','--fuzz=0','-p1'],input=patch,cwd=tree,check=True)
    for rel in ADDED:
        p=tree/rel;p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists() or p.is_symlink():p.unlink()
        shutil.copy2(W/rel,p)
    # Reuse the exact tracking binary and its calibrated braking law.
    for target in (build.PLANNER,build.MAP,build.VBC):
        receipt_file=folder/'native'/(target+'.json')
        if receipt_file.exists() and any(digest(tree/r)!=v for r,v in load(receipt_file)['sources'].items()):
            receipt_file.unlink()
    native=copy.deepcopy(load(out/'build/native_pending.json') if (out/'build/native_pending.json').exists() else original)
    native.update(pipeline='F18',source_tree=str(tree),tracking_base_tree=str(tree))
    native['changed_sources'].update({r:digest(tree/r) for r in CHANGED+ADDED})
    native['round16_f_sources']=list(dict.fromkeys(native['round16_f_sources']+CHANGED+ADDED))
    save(folder/'registration.json',dict(baseline=BASELINE,patch_sha256=sha,added={r:digest(W/r) for r in ADDED}))
    save(out/'build/native_pending.json',native)
    return folder,original

def run(root,target):
    folder,original=prepare(root);out=stage(root)
    native=load(out/'build/native_pending.json')
    meta=build.compile_target(root,folder,target)
    native['binaries']['devel/lib/'+build.TARGETS[target]+'/'+target]=dict(file=str(folder/'native'/target),sha256=meta['sha256'])
    save(out/'build/native_pending.json',native)
    print(target,meta['sha256'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--target',choices=[build.PLANNER,build.MAP,build.VBC],required=True);a=p.parse_args();run(a.workspace,a.target)
