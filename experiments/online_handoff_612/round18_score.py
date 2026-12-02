"""Native60sim diagnostic scores, both maps, all22 mount cells, retained raws."""
import argparse,os
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round18_protocol import stage
from round18_records import run as retain,SHADOW
from run_round8_regression import STUDY,load,save
from round18_base_score import score
from round18_ledger import ledger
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
    # Historical validator hard-coded291/1227. A prospectively registered
    # custom prior is admissible only after exact native prearm-grid equality.
    adjusted_entry=entry
    flags=set(entry.get('reason','').split(','))
    obsolete={'different_native_locked_prior','wrong_initial_observation_prior'}
    if flags&obsolete:
        import copy
        from audit_mount_envelope import open_bag
        from monitor_grid_replay import GRID,states_from_grid
        configured=entry['registered'].get('matched_prior_file')
        if not configured or not entry['registered'].get('diagnostic'):raise ValueError('Unregistered custom-prior discrepancy')
        cells=load(Path(configured))['cells'];expected=np.zeros(38*38*23,bool);expected[cells]=True
        if entry.get('native_locked_prior_cells')!=[len(cells)]:raise ValueError('Native prior count differs from registered custom set')
        rt0=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';source=next(rt0.glob('*live_'+tag+'.zip'))
        clock0=load(folder/'timing'/tag/'task_clock.json');lo0=clock0['arm_clock_ns'];latest=None
        with ZipFile(source) as z:
            with open_bag(z.read('run/geometry_observations.bag')) as bag:
                for topic,msg,when in bag.read_messages(topics=[GRID]):
                    stamp=msg.header.stamp.to_nsec()
                    if stamp<=lo0 and (latest is None or stamp>=latest[0]):latest=(stamp,states_from_grid(msg))
        if latest is None or not np.array_equal(latest[1]==1,expected):raise ValueError('Exact native prearm prior-set mismatch')
        if any(r.get('forwarded')!=0 for r in entry.get('initial_prior_records',[])):raise ValueError('Prearm ray evidence present')
        save(folder/'metadata_validation'/(tag+'.json'),dict(original_reason=entry['reason'],registered_prior_file=configured,
            registered_prior_cells=len(cells),exact_native_prearm_grid_equal=True,native_grid_stamp_ns=latest[0],
            original_raw_entry_unchanged=True,scope='Correct obsolete291/1227 metadata assumptions for preregistered diagnostic347 set; no control or safety gate relaxed'))
        adjusted_entry=copy.deepcopy(entry);adjusted_entry['reason']=','.join(sorted(flags-obsolete))
        if not adjusted_entry['reason']:adjusted_entry['valid']=True
    os.environ['CARE_DIAGNOSTIC_SCORE_UNRESOLVED']='true'
    dest=folder/'metrics'/tag;path=dest/'metrics.json'
    result=load(path) if path.exists() else score(root,folder,adjusted_entry,allow_diagnostic=True)
    book=ledger(root,folder,entry)
    rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';g=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
    with np.load(dest/(tag+'_physical.npz')) as z:q=z['q']
    mask=load(root/STUDY/'612_round2/fixed_mount_voxels.json');s6=mount(g,q,mask);save(out/'s6'/(tag+'.json'),s6)
    strict_path=out/'strict'/(tag+'.json')
    if not strict_path.exists():
        a=next(rt.glob('*live_'+tag+'.zip'));lo=result['clock']['arm_clock_ns'];hi=lo+round(result['clock']['target_sim_duration_s']*1e9)
        with ZipFile(a) as archive:t,q,dq,grids,ix,stamps,seqs=physical_streams(archive,g.joints,lo,hi,SHADOW)
        links=result['S2_measured']['moving_links'];dist,cells=nearest_unknown(g,links,q,grids,ix)
        save(strict_path,dict(tag=tag,d_min_strict_m=float(dist.min()),below_h_samples=int((dist.min(axis=1)<.005).sum()),
             samples=len(t),actual_sample_scope=True,main_strict_same_joint_stamps=True))
    retained=retain(root,tag)
    retained['derived'].update(ledger=True,physical_main_strict=True,liveness=False,delays=False)
    retained['partial_analyses']={'liveness':'Native event/sample bounds retained; complete simulation-time L1 reconstruction not certified.', 'delays':'Published phase markers retained; SCP end is candidate marker, not a standalone exact end event.'}
    save(out/'retained'/tag/'manifest.json',retained)
    print(tag,'near_static_s',book['near_static_s'],'d_min_m',result['S2_measured']['d_min_m'],flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
