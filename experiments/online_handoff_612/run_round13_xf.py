"""Frozen planning stack with the same post-arm no-return evidence as M0L."""
import fcntl
import json
from pathlib import Path
import shutil
from run_round11_b import run
from run_round8_regression import STUDY,load,save,immutable,digest


def prepare(root,checkout):
    old=load(root/STUDY/'612_round11/b/build/phase_e/native.json')
    perception=load(root/STUDY/'612_round12/c/native.json')
    directory=root/STUDY/'612_round13'
    output=directory/'c/native_xf.json'
    if output.exists():return
    folder=root/'.runtime_tmp/c623_build/phase_e'
    tree=folder/'tree'
    if not tree.exists():shutil.copytree(old['source_tree'],tree,symlinks=True)
    for name in ('native','safety'):
        if not (folder/name).exists() and not (folder/name).is_symlink(): (folder/name).symlink_to(Path(old['source_tree']).parent/name,target_is_directory=True)
    source=Path(perception['source_tree'])
    changes={}
    for rel in perception['round12_perception_sources']:
        path=tree/rel
        if path.is_symlink():path.unlink()
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source/rel,path)
        changes[rel]=digest(path)
    binaries=dict(old['binaries'])
    for key,item in perception['binaries'].items():
        if key.endswith(('/confidence_map_node','/tof_fusion_self_filter_node')):binaries[key]=item
    manifest=load(tree/'round3_sources.json') if (tree/'round3_sources.json').exists() else dict(
        revision='round11_frozen_phase_e', files={rel:digest(tree/rel) for rel in
          set(old['pristine_sha256'])|set(old['changed_sources'])},additional_files=[],
        native_sha256=next(item['sha256'] for rel,item in binaries.items() if rel.endswith('/local_sparse_scp_planner_node')))
    save(tree/'round3_sources.json',dict(manifest,files={**manifest['files'],**changes},
         additional_files=sorted(set(manifest['additional_files'])|set(changes))))
    immutable(output,dict(old,source_tree=str(tree),binaries=binaries,
              changed_sources={**old['changed_sources'],**changes},round12_perception_sources=list(changes)))
    prior=load(directory/'c/preregistration.json')['rows']
    rows=[dict(r,stage='b',series='xf',group='XF',pipeline='phase_e',cross_current_map=True,
               native_record='native_xf.json') for r in prior if r['group']=='M0L']
    immutable(directory/'xf/preregistration.json',dict(rows=rows,scope='diagnostic_only',
               adaptations=['frozen planner and safety binaries','Round12 native map and fusion',
                            'post-arm 291-cell prior and valid interval ray adapter']))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path)
    a=p.parse_args();prepare(a.workspace,Path(__file__).resolve().parents[2])
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        for i in (1,2,3):
            row=run(a.workspace,('xf','XF','014','baseline',i),study_number=13)
            print(json.dumps({k:row.get(k) for k in ('tag','valid','reason','rtf','strict_success')}),flush=True)
