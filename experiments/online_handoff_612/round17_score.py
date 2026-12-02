"""Native60sim diagnostic scores, both maps, all22 mount cells, retained raws."""
import argparse,os
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round17_protocol import stage
from round17_records import run as retain,SHADOW
from run_round8_regression import STUDY,load,save
from score_round11_b import score
from round15_scores import ledger
from score_hard_floor import physical_streams,nearest_unknown
from compute_fixed_mount_mask import RobotGeometry
from round16_retained import mount


def run(root,tag):
    out=stage(root);folders=[]
    for p in out.glob('*/attempts/*.json'):
        if any(r.get('tag')==tag for r in load(p)):folders.append(p.parent.parent)
    if len(folders)!=1:raise ValueError('No unique registered series for tag')
    folder=folders[0];entries=[]
    for file in (folder/'attempts').glob('*.json'):entries.extend(r for r in load(file) if r['tag']==tag)
    if len(entries)!=1:raise ValueError('No unique registered exposure')
    entry=entries[0]
    if entry['registered'].get('smoke_sim_s'):raise ValueError('Smoke is not a formal score')
    os.environ['CARE_DIAGNOSTIC_SCORE_UNRESOLVED']='true'
    dest=folder/'metrics'/tag;path=dest/'metrics.json'
    result=load(path) if path.exists() else score(root,folder,entry,allow_diagnostic=True)
    book=ledger(root,folder,entry)
    rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';g=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
    with np.load(dest/(tag+'_physical.npz')) as z:q=z['q']
    mask=load(root/STUDY/'612_round2/fixed_mount_voxels.json');s6=mount(g,q,mask);save(out/'s6'/(tag+'.json'),s6)
    strict_path=out/'strict'/(tag+'.json')
    if not strict_path.exists():
        a=next(rt.glob('*live_'+tag+'.zip'));lo=result['clock']['arm_clock_ns'];hi=lo+60_000_000_000
        with ZipFile(a) as archive:t,q,dq,grids,ix,stamps,seqs=physical_streams(archive,g.joints,lo,hi,SHADOW)
        links=result['S2_measured']['moving_links'];dist,cells=nearest_unknown(g,links,q,grids,ix)
        save(strict_path,dict(tag=tag,d_min_strict_m=float(dist.min()),below_h_samples=int((dist.min(axis=1)<.005).sum()),
             samples=len(t),actual_sample_scope=True,main_strict_same_joint_stamps=True))
    retained=retain(root,tag)
    retained['derived'].update(ledger=True,physical_main_strict=True,liveness=True,delays=True)
    save(out/'retained'/tag/'manifest.json',retained)
    print(tag,'near_static_s',book['near_static_s'],'d_min_m',result['S2_measured']['d_min_m'],flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
