"""Prospective new cohort after the first LV2 window exposed an offline import."""
import argparse,copy,shutil
from pathlib import Path
import round19_windows as windows
from round19_protocol import stage,W
from round11_sources import copy_tree
from round19_build import atomic_copy
from run_round8_regression import load,save,immutable

def prepare(root):
    from run_round8_regression import digest
    out=stage(root);file=out/'c/native_prediction_recovery.json'
    if not file.exists():
        base=copy.deepcopy(load(out/'c/native.json'))
        folder=root/'.runtime_tmp/c629_build/LV2_prediction_recovery';tree=folder/'tree'
        copy_tree(Path(base['source_tree']),tree)
        rel='src/care_visibility_cdf/scripts/lv2_repair.py'
        atomic_copy(W/rel,tree/rel);base['changed_sources'][rel]=digest(tree/rel)
        atomic_copy(Path(base['source_tree'])/'round3_sources.json',tree/'round3_sources.json')
        manifest=load(tree/'round3_sources.json');manifest['files'].update(base['changed_sources']);save(tree/'round3_sources.json',manifest)
        base.update(source_tree=str(tree),tracking_base_tree=str(tree))
        (folder/'native').symlink_to(root/'.runtime_tmp/c629_build/LV2/native',target_is_directory=True)
        safety=folder/'safety';safety.mkdir(exist_ok=True)
        previous=root/'.runtime_tmp/c629_build/LV2/safety'
        for p in previous.iterdir():
            if p.is_file() and p.name!='build.json':(safety/p.name).symlink_to(p.resolve())
        audit=load(previous/'build.json');audit['sources'].update(base['changed_sources']);save(safety/'build.json',audit)
        save(file,base)
    folder=out/'windows_prediction_recovery'
    source=next(r for r in load(out/'windows_exact/preregistration.json')['rows'] if r['group']=='WLV2')
    rows=[]
    for smoke,count in ((True,1),(False,3)):
        for repeat in range(1,count+1):
            row=dict(source,series=folder.name,group='SMOKELV2' if smoke else 'WLV2',repeat=repeat,
                round19_inventory_revision='external_v3',native_record=file.name,
                runtime_build_dir=str(root/'.runtime_tmp/c629_build/LV2_prediction_recovery'),
                window_sim_s=20. if smoke else 120.)
            row.pop('smoke_sim_s',None)
            if smoke:row['smoke_sim_s']=20.
            rows.append(row)
    immutable(folder/'preregistration.json',dict(rows=rows,baseline='73e8eea',
        reason='First LV2 formal retained separately: offline path_seed_geometry imported rosbag/Cryptodome. Actual-map grid IDs eliminate that dependency. Three replacement windows fit the original13-exposure cap; native binaries, safety table, prior and limits unchanged.'))
    return folder

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--group',choices=['SMOKELV2','WLV2'],required=True);p.add_argument('--repeat',type=int,default=1);a=p.parse_args()
    windows.prepare=prepare
    windows.execute(a.workspace,a.group,a.repeat)
