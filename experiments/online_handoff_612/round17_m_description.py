"""Describe the common finite-roadmap inclusion-minimal diagnostic prior increment."""
import argparse
from pathlib import Path
import numpy as np
from audit_mount_envelope import replay
from compute_fixed_mount_mask import distance
from round17_closure import source_inputs
from round17_protocol import stage
from run_round8_regression import load,save,digest


def describe(root):
    out=stage(root);model,variants,pool=source_inputs(root);a=load(out/'p2/greedy/Pdep/polished.json');b=load(out/'p2/greedy/Palpha0.75/polished.json')
    if set(a['kept'])!=set(b['kept']):raise ValueError('Choose/compare differing increments explicitly')
    cells=sorted(a['kept']);prior=variants['P291'].copy();prior[cells]=True
    xyz=replay.LO+np.column_stack(np.unravel_index(cells,replay.SHAPE))*replay.RES
    geom=model.geom;links=list(geom.geometry_by_link);links=[link for link in links if link not in geom.fixed_links]
    poses=geom.poses(links,model.q0);distances={}
    for link in links:
        ds=[]
        for p in geom.geometry_by_link[link]:
            t=poses[link][0]@p['origin'];ds.append(distance(p,(xyz-t[:3,3])@t[:3,:3]))
        distances[link]=np.min(ds,axis=0)
    known=variants['P291'].copy()
    for _ in range(15):
        f,o,c=model.observe(model.q0,known.astype(np.uint8));new=(known|f)&~o
        if np.array_equal(new,known):break
        known=new
    maximum=np.ones(replay.N,np.uint8);maximum[model.mask]=0;optical_free,occ,_=model.observe(model.q0,maximum)
    visual,heads=model.opt.frames(model.q0);unit=np.column_stack((model.opt.pixels,np.ones(len(model.opt.pixels))));norm=np.linalg.norm(unit,axis=1)
    rows=[]
    for k,cell in enumerate(cells):
        witnesses=[];blind=False;fov=False;self_block=False;environment_block=False
        for sensor,head in enumerate(heads[0]):
            direction=unit@head[:3,:3].T
            with np.errstate(divide='ignore',invalid='ignore'):
                left=(xyz[k]-.025-head[:3,3])/direction;right=(xyz[k]+.025-head[:3,3])/direction
                enter=np.minimum(left,right).max(axis=1);leave=np.maximum(left,right).min(axis=1)
            blind|=bool(np.any((np.minimum(leave,.15)-np.maximum(enter,.02))*norm>=.025))
            fov|=bool(np.any((leave-np.maximum(enter,0.))*norm>=.025))
            choices=np.flatnonzero((np.minimum(leave,.75-.025/norm)-np.maximum(enter,.15))*norm>=.025+1e-9)
            if not len(choices):continue
            depth,obj,cls=model.opt.rays(visual[0],head,model.opt.pixels[choices])
            before=depth<enter[choices]
            self_block|=bool(np.any(before&(obj<model.opt.nbody)&(obj>=0)))
            environment_block|=bool(np.any(before&(obj>=model.opt.nbody)))
            witnesses.append(dict(sensor=sensor,geometric_pixels=len(choices),blocked_by_self=int(np.count_nonzero(before&(obj<model.opt.nbody)&(obj>=0))),
                 blocked_by_environment=int(np.count_nonzero(before&(obj>=model.opt.nbody)))))
        if model.mask[cell]:reason='fixed_mount_mask_sensor_writes_forbidden'
        elif known[cell]:reason='already_observable_at_start_model_fixed_point'
        elif optical_free[cell]:reason='near_point_guard_dependency'
        elif self_block:reason='self_occlusion'
        elif environment_block:reason='environment_occlusion'
        elif blind:reason='software_near_blind_interval'
        elif fov:reason='no_25mm_chord_in_sampled_valid_range'
        else:reason='outside_sampled_field_of_view'
        rows.append(dict(cell=cell,center_m=xyz[k].tolist(),start_link_distance_m={link:float(ds[k]) for link,ds in distances.items()},
            reason=reason,finite_optical_witnesses=witnesses,mask=bool(model.mask[cell]),initially_known_without_M=bool(known[cell])))
    folder=out/'p2/M';folder.mkdir(exist_ok=True)
    save(folder/'prior.json',dict(grid_cells=replay.N,resolution_m=replay.RES,cells=np.flatnonzero(prior).tolist(),
        diagnostic_only=True,mainline_prior_unchanged=291,additional_cells=cells,prior_cells=int(prior.sum())))
    np.savez_compressed(folder/'prior.npz',prior=prior,extra_cells=cells)
    record=load(out/'p2/greedy/Pdep/progress.json');last=next(t for t in reversed(record['trials']) if t['removed']);sources=[]
    for mode in ('h','r0'):
        original=out/'p2/greedy/Pdep/trials'/('%04d_cell%d_%s'%(last['index'],last['cell'],mode));result=load(original/'result.json')
        if not result['arrived']:raise ValueError('Final M closure source is not positive')
        sources.append(dict(mode=mode,result=result,source=str(original),source_sha256=digest(original/'result.json')))
    serial=[]
    for mode in ('h','r0'):
        file=out/'p2/paths'/('M56_'+mode+'_serial_retry')/'result.json'
        if file.exists():
            result=load(file)
            serial.append(dict(mode=mode,arrived=result['arrived'],failed=result['failed'],
                source=str(file),source_sha256=digest(file)))
    save(folder/'description.json',dict(cells=rows,extra_cells=len(cells),prior_cells=int(prior.sum()),
       common_from_two_greedy_orders=True,finite_roadmap_inclusion_minimal=True,global_minimum=False,
       region_min_m=xyz.min(axis=0).tolist(),region_max_m=xyz.max(axis=0).tolist(),
       region='near shoulder/upper-arm and forearm in home pose; numeric bounds and per-link distances authoritative',
       native_geometry_sha256=geom.sha,static_closures=sources,sequential_mission_verification=serial,
       complete_sequential_path_proved=len(serial)==2 and all(x['arrived'] for x in serial),
       source_note='Last successful removal leaves exactly the final prior; later failed deletions change no kept cell, so its native h/r0 closure results are reused exactly, not inferred from a larger prior.'))
    print('M',len(cells),'prior',int(prior.sum()),'bounds',xyz.min(axis=0),xyz.max(axis=0),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);describe(p.parse_args().workspace)
