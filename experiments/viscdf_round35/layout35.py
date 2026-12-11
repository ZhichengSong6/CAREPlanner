"""Recompute routes and comparable layout measurements for twenty development worlds."""
import zipfile
from pathlib import Path

import numpy as np

from common35 import FAMILIES, OUT, R32, R34, read, save, sha
import enroll as previous
from map_resolution import EXACT_LIMIT, FrozenGeometry, SEEDS, prepare_lattice, scenario_paths
from reuse35 import adapted
from window_metrics35 import first_ten


def samples(knots):
    parts=[knots[:1]]
    for a,b in zip(knots[:-1],knots[1:]):
        count=max(1,int(np.ceil(np.abs(a-b).sum()/EXACT_LIMIT)))
        parts.append(a+(b-a)*np.linspace(0,1,count+1)[1:,None])
    return np.ascontiguousarray(np.vstack(parts),float)


def length(knots):
    return float(np.linalg.norm(np.diff(knots,axis=0),axis=1).sum())


def archived_packet(root,tag):
    return next((root/'paper_windows').glob(f'*/{tag}.zip'))


def original_input(packet):
    import io
    import json
    with zipfile.ZipFile(packet) as archive:
        result=json.loads(archive.read('window/result.json'))
        states=np.load(io.BytesIO(archive.read('window/initial_native_state.npy'))).reshape(-1)
        checks=first_ten(archive.read('native/local_planner_summary.csv'),
                         archive.read('native/candidate_vbc_summary.csv'),result['clock']['arm_clock_ns'])
        physics=np.frombuffer(archive.read('window/physics.bin'),dtype=[('ns','<i8'),('states','<f8',28),('contacts','<u4')])
        arm=result['clock']['arm_clock_ns']
        poses=physics[physics['ns']>=arm]
        moving=np.flatnonzero(np.max(abs(poses['states'][:,:7]-poses['states'][0,:7]),axis=1)>=1e-3)
        first=(int(poses['ns'][moving[0]])-arm)*1e-9 if len(moving) else None
    return states,dict(tag=packet.stem,reached=result['reached'],observations=result['observation_count'],
                       first_motion_s=first,first_10_s=checks,core_sha256=sha(packet))


def run():
    from physical_clearance import Geometry
    routes=adapted('map_resolution', [
        ('attempted_edges=len(visited),certified_edges=certified,route_nodes=len(route))',
         'attempted_edges=len(visited),certified_edges=certified,route_nodes=len(route),route_q=nodes[route].tolist())'),
    ])
    geom=FrozenGeometry()
    physical=Geometry()
    _,_,grid,ignored=prepare_lattice(1)
    distances=np.empty(len(grid),np.float32)
    owners=np.empty(len(grid),np.int32)
    refs={r['scene']:r['tag'] for r in read(R32/'P1/reference_facts.json')['rows'] if r['scene'] in FAMILIES}
    baseline=read(R34/'PKG/v7/corridor_results.json')
    for family in FAMILIES:
        original=previous.scene(family)
        descriptions=[original,*[x for x in previous.read_variants() if x['source_scene']==family]]
        initial,prior_run=original_input(archived_packet(R32,refs[family]))
        source,_=scenario_paths(dict(index=family,split='development'))
        with np.load(source) as f:
            witness=np.ascontiguousarray(f['q'],float)
        for item in descriptions:
            index=item['index']
            target=OUT/'LAYOUT/rows'/f'{index}.json'
            if target.exists():
                continue
            matching=[r for r in baseline if r['scene_idx']==index]
            if matching:
                state, _=original_input(archived_packet(R34,matching[0]['tag']))
            else:
                state=initial
            road=routes.Roadmap(geom,item['obstacles'],1)
            candidates=[road.run(witness,seed) for seed in SEEDS]
            good=[r for r in candidates if r['best_lower_m'] is not None]
            if not good:
                raise RuntimeError('Cannot recover the preregistered path for '+str(index))
            top=max(good,key=lambda x:x['best_lower_m'])
            knots=np.asarray(top['route_q'])
            if not np.array_equal(knots[0],witness[0]) or not np.array_equal(knots[-1],witness[-1]):
                raise RuntimeError('Reconstructed path endpoints changed')
            if index>=1000:
                expected=read(R34/'DEVC'/f"{family:02d}_{item['target']}.json")['certificate_best_m']
                if abs(top['best_lower_m']-expected)>1e-7:
                    raise RuntimeError('Historical certificate failed numeric replay')
            densified=samples(knots)
            metrics=[road.metric(q) for q in densified]
            winner=int(np.argmin([r[0] for r in metrics]))
            near=metrics[winner]
            nearest=road.xyz[near[2]]
            objects=[box['name'] for box in item['obstacles'] if
                      (abs(nearest-np.array(box['center_m']))<=np.array(box['size_m'])/2+.025+1e-12).all()]
            if abs(nearest[2])<1e-10:
                objects.append('ground voxel layer')
            swept=np.zeros(len(grid),bool)
            for q in densified:
                if geom.lib.d1_centers(q,np.ascontiguousarray(grid),len(grid),distances,owners):
                    raise RuntimeError('Missing sampled swept-cell clearance')
                swept|=(distances<=road.radius) & ~ignored
            direct=samples(witness[[0,-1]])
            straight=[road.metric(q) for q in direct]
            known_blocked=[m[0]<0 or (m[1] is not None and m[1]<.01) for m in straight]
            actual_boxes=[dict(name=box['name'],center=box['center_m'],size=box['size_m']) for box in item['obstacles']]
            _,real,_=physical.distances(witness[:1],dict(boxes=actual_boxes,ground_plane_z=None))
            immediate=None
            if matching:
                chosen=next((r for r in matching if r['reached']),matching[0])
                _,immediate=original_input(archived_packet(R34,chosen['tag']))
            record=dict(scene_idx=index,source_scene=family,variant=item.get('target'),actual_band=item.get('actual_band'),
                certificate_lower_m=top['best_lower_m'],bottleneck_margin_m=near[0],
                bottleneck_position=length(densified[:winner+1])/length(densified),bottleneck_objects=objects,
                bottleneck_link=geom.lib.d1_link_name(near[3]).decode(),bottleneck_center_m=nearest.tolist(),
                bottleneck_q=densified[winner].tolist(),direct_min_m=min(m[0] for m in straight),
                direct_blocked_fraction=float(np.mean(known_blocked)),direct_pub_samples=len(straight),
                direct_detour_needed=any(known_blocked),path_length_ratio=length(knots)/length(witness[[0,-1]]),
                initial_box_distance_m=float(real.min()),swept_cells=int(swept.sum()),
                initial_unknown_fraction=float(np.mean(state[swept]==0)) if swept.any() else None,
                historical_f0l=matching, original_reference=prior_run, variant_reference=immediate,
                seed=top['seed'],witness_sha256=sha(source),
                method='Frozen 5 cm sampled guards at <=1 degree L1. Swept cells use the same circumsphere support. Bottleneck object/link is sampled; continuous PRM lower bound separately retained.')
            save(target,record)
            print('R35 LAYOUT',family,item.get('target','original'),record['bottleneck_objects'],record['bottleneck_link'],flush=True)


if __name__=='__main__':
    run()
