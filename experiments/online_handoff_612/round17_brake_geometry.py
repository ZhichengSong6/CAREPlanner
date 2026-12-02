"""Bound stop-sweep departure from the original reference's swept solid union."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from brake_start_envelope import geometry
from brake_start_trials import MODEL,kinematics
from calibrate_tracking_envelope import displacements
from compute_fixed_mount_mask import distance
from round9_physical_sources import Trial,W
from round17_protocol import stage
from run_round8_regression import STUDY,load,save, digest


def one(job):
    path,setting,dest=job;target=dest/setting/path.name
    if target.exists():return load(target)
    cohort=path.parent.parent;x=Trial(cohort,path);design=load(cohort/'design.json');row=design['rows'][x.record['index']]
    link=row['target_link'];g,solids=geometry(W/MODEL);lever=np.array(kinematics(g)[1][link])
    knots=np.array([k['q'] for k in x.record['reference_knots']]);reference=[knots[0]]
    for a,b in zip(knots[:-1],knots[1:]):
        n=max(1,int(np.ceil(lever@abs(b-a)/.001)))
        reference.extend(a+(b-a)*np.arange(1,n+1)[:,None]/n)
    reference=np.array(reference);rp=g.poses([link],reference)[link]
    start=int(np.searchsorted(x.ns,x.native['trigger_ns']));q=np.stack((x.phy['q'][start:],x.phy['post_q'][start:]),axis=1).reshape(-1,7)
    ids=np.unique(np.r_[np.arange(0,len(q),20),len(q)-1]);variation=np.r_[0.,np.cumsum(abs(np.diff(q,axis=0))@lever)]
    remainder=max((variation[b]-variation[a] for a,b in zip(ids[:-1],ids[1:])),default=0.)
    actual=g.poses([link],q[ids])[link];upper=0.;lower=0.
    points=np.concatenate([pts for pts,sag in solids[link]])
    for a in actual:
        repeated=np.broadcast_to(a,rp.shape)
        upper=max(upper,float(displacements(rp,repeated,solids[link])[1].min()))
        world=points@a[:3,:3].T+a[:3,3];ds=np.full((len(rp),len(points)),np.inf)
        for solid in g.geometry_by_link[link]:
            transform=rp@solid['origin'];local=np.einsum('npi,nij->npj',world[None]-transform[:,None,:3,3],transform[:,:3,:3])
            ds=np.minimum(ds,distance(solid,local))
        # Continuous reference sweep contains these poses; its1mm covering
        # error is subtracted before calling a point a lower witness.
        lower=max(lower,float(np.maximum(0.,ds.min(axis=0)-.001).max()))
    record=dict(index=x.record['index'],setting=setting,link=link,target_speed_mps=row['target_speed_mps'],
        source_sha256=digest(path),outside_reference_sweep_lower_m=lower,
        outside_reference_sweep_upper_m=upper+remainder,actual_sample_cover_m=remainder,
        actual_poses=len(actual),reference_poses=len(reference),
        scope='Lower: sampled surface witnesses minus1mm reference cover. Upper: closest reference pose same-material full-solid displacement plus complete recorded joint-variation cover. Bounds on recorded physics, not exact continuous union Hausdorff distance.')
    save(target,record);return record


def run(root):
    dest=stage(root)/'brake_geometry';dest.mkdir(exist_ok=True);base=root/STUDY/'612_round16/sv/speed_stops'
    jobs=[(p,s,dest) for s in ('slow','fast') for p in sorted((base/s/'main/trials').glob('*.json'))]
    with ProcessPoolExecutor(2) as pool:rows=list(pool.map(one,jobs))
    table=[]
    for setting in ('slow','fast'):
        for link in load(base/setting/'main/design.json')['links']:
            for speed in (.05,.1,.2,.3):
                selected=[r for r in rows if r['setting']==setting and r['link']==link and r['target_speed_mps']==speed]
                table.append(dict(setting=setting,link=link,speed_mps=speed,trials=len(selected),
                    maximum_lower_m=max(r['outside_reference_sweep_lower_m'] for r in selected),
                    maximum_upper_m=max(r['outside_reference_sweep_upper_m'] for r in selected)))
    save(dest/'summary.json',dict(table=table,trials=len(rows),braking='Per-joint independent bounded deceleration, not a scalar time-rescaling of the reference',
         sources=['trajectory_execution_manager.cpp stoppingPose/stop_acceleration_', 'sim_brake_transport.hpp']))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
