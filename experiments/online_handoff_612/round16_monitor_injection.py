"""Lattice UNKNOWN injections into retained measured stops; no robot commands."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from compute_fixed_mount_mask import RobotGeometry,distance
from score_hard_floor import radius
from audit_mount_envelope import replay
from brake_start_trials import kinematics
from replay_floor_stops import nominal_stop
from round16_evidence import metric,output
from run_round8_regression import STUDY,load,save

def surface_minima(g,q,grid,tree,mask):
    links=list(g.geometry_by_link.keys()-g.fixed_links);poses=g.poses(links,q);candidates=set()
    for link in links:
        for part in g.geometry_by_link[link]:
            T=poses[link]@part['origin']
            for ids in tree.query_ball_point(T[:,:3,3],radius(part)+.025):candidates.update(ids)
    ids=np.array(sorted(i for i in candidates if grid[i]==1 and not mask[i]),int)
    vals=np.full(len(ids),np.inf)
    for link in links:
        for part in g.geometry_by_link[link]:
            T=poses[link]@part['origin']
            for begin in range(0,len(ids),128):
                sl=slice(begin,begin+128);local=np.einsum('nci,nij->ncj',replay.COORDS[ids[sl]][None]-T[:,None,:3,3],T[:,:3,:3])
                vals[sl]=np.minimum(vals[sl],distance(part,local).min(axis=0))
    return ids,vals

def run(root):
    out=output(root)/'f6';source=load(root/STUDY/'612_round15/mf/summary.json');w=Path(__file__).resolve().parents[2]
    g=RobotGeometry(w/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');links,lever=kinematics(g);tree=cKDTree(replay.COORDS)
    mask=np.zeros(replay.N,bool)
    for row in load(root/STUDY/'612_round2/fixed_mount_voxels.json')['voxels']:mask[np.ravel_multi_index(row['index'],replay.SHAPE)]=True
    rows=[];fallback=[]
    for window in source['windows']:
        tag=window['tag'];_,folder=metric(root,tag);physical=np.load(folder/(tag+'_physical.npz'))
        cache=root/STUDY/'612_round15/cache'/(tag+'_grids.npz')
        events=window['events']
        if not any(e.get('hypothetical_model') for e in events):
            fallback.extend(dict(tag=tag,decision=e['original']['native'].get('decision_ros_ns'),reason='complete measured-state candidate unavailable; keep original result') for e in events);continue
        maps=np.load(cache)
        for e in events:
            model=e.get('hypothetical_model');native=e['original']['native'];when=native.get('decision_ros_ns',native['stamp_ns'])
            if not model:
                fallback.append(dict(tag=tag,decision=when,reason='incomplete measured state; candidate not evaluated'));continue
            dest=out/'injections'/(tag+'_'+str(when)+'.json')
            if dest.exists():rows.append(load(dest));continue
            at=native['joint_stamp_ns'];end=e['original']['end_ns'];chosen=(physical['t_ns']>=at)&(physical['t_ns']<=end)
            q=physical['q'][chosen];i=np.searchsorted(maps['stamps'],native['grid_stamp_ns'],side='right')-1
            if i<0 or maps['stamps'][i]!=native['grid_stamp_ns']:raise ValueError('Exact monitor decision map unavailable: '+tag)
            grid=maps['states'][i];ids,ds=surface_minima(g,q,grid,tree,mask);error=max(x['e_m'] for x in model['per_link'])
            tests={}
            for name,low,high in [('positive',0.,.005),('boundary',.005,.005+error)]:
                choices=np.flatnonzero((ds>=low)&(ds<high))
                if not len(choices):tests[name]=dict(available=False,reason='No unmasked FREE lattice centre in requested distance band');continue
                j=choices[np.argmin(abs(ds[choices]-(low+high)*.5))];cell=int(ids[j]);injected=grid.copy();injected[cell]=0
                curve=nominal_stop(g,links,lever,injected,np.asarray(native['used_q']),np.asarray(native['used_dq']),
                                   np.asarray(model['acceleration_rad_s2']),model['reaction_s'])
                lower=curve['lower_m']-error
                tests[name]=dict(available=True,cell=cell,actual_stop_sampled_min_m=float(ds[j]),predicted_lower_m=lower,
                    triggers=lower<.005,conservative=lower<=float(ds[j]),per_link_error_covered=model['error_covered'],
                    sweep=curve)
            row=dict(tag=tag,decision_ns=when,tests=tests,measured_samples=len(q),decision_map_ns=int(maps['stamps'][i]),
                scope='Original source map plus one currently FREE, unmasked 50mm lattice cell set UNKNOWN. Actual stop is retained measured-source poses; prediction keeps source age, calibrated tau and control delay, continuous interval lower bound, and maximum e.')
            save(dest,row);rows.append(row);print(tag,when,{k:v.get('triggers') for k,v in tests.items()},flush=True)
    positives=[r['tests']['positive'] for r in rows];boundaries=[r['tests']['boundary'] for r in rows]
    save(out/'injection_summary.json',dict(stops=len(rows),positive_available=sum(x['available'] for x in positives),
        positive_triggered=sum(x.get('triggers',False) for x in positives),boundary_available=sum(x['available'] for x in boundaries),
        boundary_triggered=sum(x.get('triggers',False) for x in boundaries),positive_all_conservative=all(x.get('conservative',False) for x in positives),
        incomplete_state_events=fallback,offline_only=True,production_monitor_enabled=False,
        limitation='This validates the retained offline candidate, not an unimplemented production fallback or queue-audit counterfactual. No online F6 permission is inferred.'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
