"""Test the full radius against each signed material point and its actual later physical poses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from brake_start_trials import MODEL, STUDY, read
from calibrate_tracking_envelope import displacements,save_json,sha
from h2_phase_measurement import (EDGES, LINKS, W, classify_reference_phases, geometry,
                                  native_stop, physics_slice, signed_reference)


def issued_reference_indexes(issued_stamps,physical_stamps,first_brake):
    stamps=np.asarray(issued_stamps,dtype=np.int64)
    if not stamps.size or np.any(np.diff(stamps)<0):
        raise ValueError('Unordered issued reference clock')
    before=np.searchsorted(stamps,np.minimum(physical_stamps,first_brake-1),side='right')-1
    after=np.searchsorted(stamps,physical_stamps,side='right')-1
    if np.any(before<0) or np.any(after<0):raise ValueError('No earlier actual reference for the physical clock')
    return before,after


def excursion(job):
    root,cohort,path,model=job
    rec=read(path);receipt=native_stop(rec);initial=rec['begin_ros_ns'];trigger=receipt['trigger_ns'];end=receipt['settled_ns']
    if sha(path.with_suffix('.npz'))!=rec['raw_npz_sha256']:
        raise ValueError('Changed physical trial')
    phy=physics_slice(cohort/'sessions'/rec['session']/'physics.bin',max(initial,trigger-50_000_000),end)
    t=phy['ns']
    # Classify with the complete signed reference history before cutting back
    # to the physical observations in the brake window.
    full_t=np.arange(initial,end+1,1_000_000,dtype=np.int64)
    sq,sv=signed_reference(rec['reference_knots'],(full_t-initial)*1e-9)
    full_phase=classify_reference_phases((full_t-initial)*1e-9,sv,model['T_settle_s'],model['T_start_s'])
    ids=np.searchsorted(full_t,t);sq,sv=sq[ids],sv[ids]
    phases=np.asarray(full_phase)[ids].copy();phases[t<=initial]='start'
    rt=np.load(path.with_suffix('.npz'))['ref']
    first_brake=receipt['first_brake_ns']
    left,right=issued_reference_indexes(rt[:,0],t,first_brake);prior=rt[left];ref=rt[right]
    before_brake=np.flatnonzero(t<=trigger);brake=np.flatnonzero(t>=receipt['first_brake_ns'])
    executing=[r for r in rec['tracker'] if r[1]==rec['execution_stamp_ns'] and r[2]=='EXECUTING' and r[4]=='active_trajectory']
    first_issue=executing[0][0] if executing else first_brake
    # Exclude earlier owners rather than looking up a negative array index. At
    # the trigger there may be both a real left-limit signed/issued decision and
    # a new zero brake command. They have distinct source states and speed rows.
    before_prior=before_brake[(prior[before_brake,0]>=first_issue)&(prior[before_brake,0]<first_brake)]
    g,solids=geometry(W/MODEL)
    all_poses=g.poses(LINKS,np.vstack((phy['q'],phy['post_q'],sq,prior[:,1:8],ref[:,1:8])))
    certain=[];ambiguous=[];unknown=set();checked=screened=0
    for link in LINKS:
        tab=model['links'][link];lever=np.array(tab['lever_m']);solid=solids[link]
        actual,post,signed,issued_before,issued_after=np.split(all_poses[link],5)
        physical=np.stack((actual,post),axis=1).reshape(-1,4,4)
        delta=displacements(actual,post,solid)[1]
        if len(delta)>1:delta[:-1]+=displacements(post[:-1],actual[1:],solid)[1]
        remaining=np.cumsum(delta[::-1])[::-1]
        for group,anchor,role,vel,ps,anchor_stamps in ((before_brake,signed,'signed',sv,phases,t),
                 (before_prior,issued_before,'issued_before_intervention',prior[:,8:15],phases,prior[:,0]),
                 (brake,issued_after,'issued_brake',ref[:,8:15],np.full(len(t),'brake'),ref[:,0])):
            if not len(group):continue
            loc_e=displacements(anchor[group],actual[group],solid)[1]
            endpoint_lo,endpoint_hi=displacements(anchor[group],np.broadcast_to(post[-1],anchor[group].shape),solid)
            for j,idx in enumerate(group):
                speed=0. if ps[idx]=='hold' else float(np.abs(vel[idx])@lever)
                b=int(np.searchsorted(EDGES,speed));row=tab['phases'][ps[idx]][b] if b<len(EDGES) and speed<=tab['max_calibrated_speed_mps'] else None
                if row is None:
                    unknown.add((link,str(ps[idx]),b,role));continue
                limit=row['r_m']-model['hard_floor_m'];checked+=1
                coarse=float(loc_e[j]+remaining[idx]);low=float(endpoint_lo[j]);high=float(endpoint_hi[j]);at=int(t[-1]);side='post'
                if coarse<=limit+1e-10:
                    screened+=1;continue
                if low<=limit+1e-10:
                    path_future=physical[2*idx:]
                    lower,upper=displacements(np.broadcast_to(anchor[idx],path_future.shape),path_future,solid)
                    k=int(np.argmax(lower));low=float(lower[k]);high=float(min(np.max(upper),coarse));at=int(t[idx+k//2]);side=('pre','post')[k%2]
                if high<=limit+1e-10:continue
                k=int(np.searchsorted(t,at)); physical_target=post[k] if side=='post' else actual[k]
                source_tracking_hi=float(loc_e[j]);source_stop_hi=float(displacements(actual[idx:idx+1],physical_target[None,:,:],solid)[1][0])
                if low>source_tracking_hi+source_stop_hi+1e-10:
                    raise ValueError('Same-material triangle failed at the recorded physical witness')
                if low>limit+1e-10 and not (source_tracking_hi>row['e_m'] or source_stop_hi>row['s_m']):
                    raise ValueError('Combined exceedance cannot be reconciled with the source component bounds')
                evidence=dict(link=link,phase=str(ps[idx]),role=role,ref_stamp_ns=int(t[idx]),
                        execution_stamp_ns=rec['execution_stamp_ns'],actual_reference_stamp_ns=int(anchor_stamps[idx]),
                        trigger_ns=trigger,first_brake_ns=first_brake,source_tracking_upper_m=source_tracking_hi,
                        source_to_physical_witness_upper_m=source_stop_hi,frozen_e_m=row['e_m'],frozen_s_m=row['s_m'],
                        witnessed_ode_stamp_ns=at,witnessed_ode_side=side,velocity_mps=speed,bin=b,
                        material_lower_witness_m=low,certified_sampled_upper_m=coarse if low>limit and at==int(t[-1]) else high,
                        frozen_r_m=row['r_m'],allowable_material_excursion_m=limit,lower_excess_m=low-limit)
                (certain if low>limit+1e-10 else ambiguous).append(evidence)
    return dict(cohort=cohort.name,index=rec['index'],kind=rec['kind'],checked=checked,screened_by_path_bound=screened,
        uncertain_geometry_witnesses=ambiguous,confirmed_geometry_witnesses=certain,
        unsupported_role_bins=sorted(unknown),physical_source_samples_before_enrolled_owner=max(0,51-len(before_brake)),
        prior_owner_issued_sources_excluded=len(before_brake)-len(before_prior),
        map_scope='Known calibration world without task map. Tests h+material excursion against r, without claiming an obstacle collision.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',required=True,type=Path);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();root=a.workspace.resolve();out=root/STUDY/'612_round8/h2';model=read(out/'phase_envelope.json')
    if sha(out/'phase_envelope.json')!=read(out/'freeze.json')['model_sha256']:raise ValueError('Changed frozen phase table')
    jobs=[(root,c,f,model) for c in (out/'independent',out/'independent_long') for f in sorted((c/'trials').glob('*.json'))]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:results=list(ex.map(excursion,jobs,chunksize=1))
    groups={}
    for c in ('independent','independent_long'):
        rows=[r for r in results if r['cohort']==c];confirmed=[r for r in rows if r['confirmed_geometry_witnesses']]
        groups[c]=dict(physical_trials=len(rows),interval_queries=sum(r['checked'] for r in rows),confirmed_exceeding_trials=len(confirmed),
               possible_only_trials=sum(bool(r['uncertain_geometry_witnesses']) and not r['confirmed_geometry_witnesses'] for r in rows),
               trials_requiring_unsupported_lookup=sum(bool(r['unsupported_role_bins']) for r in rows),
               max_positive_lower_excess_m=max([v['lower_excess_m'] for r in confirmed for v in r['confirmed_geometry_witnesses']] or [0.]))
    save_json(out/'independent_combined_radius.json',dict(frozen_phase_model_sha256=sha(out/'phase_envelope.json'),cohorts=groups,trials=results));print(groups)
