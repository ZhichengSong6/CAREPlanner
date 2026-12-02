"""Read-only Round19 scores; actual published main/strict grids and all22 mask cells."""
import argparse,os,shutil
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round19_protocol import stage
from round19_windows import adapt_analyses
from round19_retained import augment
from run_round8_regression import STUDY,load,save

def run(root,tag):
    out=stage(root);entries=[(p.parent.parent,r) for p in out.glob('*/attempts/*.json') for r in load(p) if r.get('tag')==tag]
    if len(entries)!=1:raise ValueError('Missing unique prospective window')
    folder,entry=entries[0];legacy=entry['registered']['pipeline']=='phase_e';adapt_analyses(legacy)
    clock=load(folder/'timing'/tag/'task_clock.json')
    from round19_prior_check import run as prior_check
    check=prior_check(root,tag,entry['registered'],clock)
    # Preserve original attempt receipt. Only the scorer's hardcoded1227
    # expectation is corrected against the already registered exact cell set.
    reasons=set(entry.get('reason','').split(','))
    if reasons <= {'low_rtf','different_native_locked_prior','wrong_initial_observation_prior'} and check['passed']:
        entry=dict(entry,reason='low_rtf',round19_prior_scoring_correction=check)
    from round18_records import run as retain
    retain(root,tag);augment(root,tag)
    from round18_base_score import score as base
    from round18_ledger import ledger
    os.environ['CARE_DIAGNOSTIC_SCORE_UNRESOLVED']='true'
    target=folder/'metrics'/tag/'metrics.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('_summary.json','_physical.npz'):
        src=out/'floor'/tag/(tag+suffix);dst=target.parent/(tag+suffix)
        if not dst.exists():shutil.copy2(src,dst)
    # Complete physical score can use the independent frozen grid instead of
    # inventing a612 grid-reader that the frozen tracker never had.
    result=load(target) if target.exists() else base(root,folder,entry,allow_diagnostic=True)
    book=ledger(root,folder,entry)
    rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime'
    from compute_fixed_mount_mask import RobotGeometry
    from round16_retained import mount
    from score_hard_floor import physical_streams,nearest_unknown
    g=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
    with np.load(folder/'metrics'/tag/(tag+'_physical.npz')) as z:q=z['q']
    mask=load(root/STUDY/'612_round2/fixed_mount_voxels.json');save(out/'s6'/(tag+'.json'),mount(g,q,mask))
    lo=result['clock']['arm_clock_ns'];hi=lo+round(result['clock']['target_sim_duration_s']*1e9)
    strict='/care_planner/diagnostics/tracking_strict_shadow' if legacy else '/care_planner/confidence_map/tracking_strict_shadow'
    with ZipFile(out/'retained'/tag/'native_original.zip') as z:t,q,dq,grids,ix,stamps,seqs=physical_streams(z,g.joints,lo,hi,strict)
    dist,cells=nearest_unknown(g,result['S2_measured']['moving_links'],q,grids,ix)
    save(out/'strict'/(tag+'.json'),dict(tag=tag,d_min_strict_m=float(dist.min()),below_h_samples=int((dist.min(axis=1)<.005).sum()),samples=len(t)))
    if not legacy:
        import round18_ta,round18_sim_liveness
        round18_ta.stage=stage;round18_sim_liveness.stage=stage
        import round18_qp_boxes
        round18_qp_boxes.stage=stage;round18_qp_boxes.run(root,tag)
        round18_ta.run(root,tag);round18_sim_liveness.run(root,tag)
        from round19_liveness import run as lv
        lv(root,tag)
    from round19_snapshots import run as joins
    joined=joins(root,tag)
    print(tag,'score complete nearstatic',book['near_static_s'],'joins',joined['complete'],'/',joined['signed'],flush=True)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
