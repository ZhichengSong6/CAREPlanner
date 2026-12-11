"""Check retained development routes offline and preserve each verification boundary."""
import importlib.util
import os
from types import SimpleNamespace

import numpy as np

from common36 import OUT, ROOT, R34, read, save, sha
from layout35 import samples
from map_resolution import FrozenGeometry, Roadmap, prepare_lattice
from maps36 import historical_windows, snapshots
from routes36 import layouts

NATIVE=ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree/src/egocentric_arm_planner/scripts/occupied_clearance.py'
ETP=ROOT/'.runtime_tmp/viscdf_round34/EtP14/tree/src/care_visibility_cdf/scripts'
ORACLE_LIB=ROOT/'.runtime_tmp/viscdf_round34/EtP14/native_geometry/oracle_cache/care_a1_5adbb19e41f9ddc4d481.so'


def load_native():
    spec=importlib.util.spec_from_file_location('frozen_occupied_clearance36',NATIVE)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.occupied_violations


def slices(poses, steps=20):
    return [poses[i:i+steps+1] for i in range(0,len(poses)-1,steps)]


def partial_audit(road, native, segment):
    geoms=[road.metric(q) for q in segment]
    batch=SimpleNamespace(num_pairs=len(geoms),source_type=[1]*len(geoms),
                          approx_body_clearance_m=[r[0]+road.radius for r in geoms])
    rejected,clearance=native(batch,.05,0.)
    learned=[r[1] for r in geoms if r[1] is not None]
    limits=np.minimum(segment-road.geom.limits[:,0],road.geom.limits[:,1]-segment)
    return dict(samples=len(geoms), occupied_geometry_pass=not rejected, occupied_min_m=clearance,
                occupied_failed_samples=rejected, gcdf_sampled_pass=all(d>=.01 for d in learned),
                gcdf_min_model_units=min(learned, default=None),
                joint_position_pass=bool(np.all(limits>=0)), joint_position_min_rad=float(limits.min()),
                vbc_unknown_status='empty_known_map', clock_status='live_receipt_unavailable',
                final_native_pass=None)


def oracle_model():
    import sys
    expected=ORACLE_LIB.parent/f'care_a1_{sha(ETP/"etp_mesh.cpp")[:20]}.so'
    if expected!=ORACLE_LIB or not expected.is_file():
        raise RuntimeError('Original native O3 library and source no longer match')
    os.environ['CARE_ETP_NATIVE_CACHE']=str(ORACLE_LIB.parent.parent)
    sys.path.insert(0,str(ETP))
    from etp_geometry_oracle import Oracle
    import etp_batch_gain
    return Oracle(),etp_batch_gain.native_bulk_labels


def view_candidates(root,tag):
    import gzip
    import json
    audit=root/'decision_audit'/tag/'published_decision_payloads.json.gz'
    with gzip.open(audit,'rt') as file:
        rows=json.load(file)['selected']
    return [dict(q=r['q'], sensor=r['selected_sensor'], event=r['selection_event'])
            for r in rows if isinstance(r.get('selected_sensor'),int) and len(r.get('q',[]))==7]


def unknown_blockage(geometry, poses, labels, grid, mask, candidates, ray):
    ids=np.flatnonzero((labels==0)&~mask)
    points=np.ascontiguousarray(grid[ids],dtype=float)
    linked=np.zeros(len(points),bool)
    blocked=[]
    if len(points):
        dist=np.empty(len(points),np.float32)
        owner=np.empty(len(points),np.int32)
        for q in poses:
            if geometry.lib.d1_centers(np.ascontiguousarray(q),points,len(points),dist,owner):
                raise RuntimeError('Unknown-cell distance evaluation failed')
            hit=dist<=.020+1e-12
            blocked.append(bool(np.any(hit)))
            linked|=hit
    target=points[linked]
    views=[]
    if len(target) and candidates and ray is not None:
        oracle,batch=ray
        occupied=np.ascontiguousarray(grid[(labels==2)&~mask])
        gain=SimpleNamespace(oracle=oracle,boxes=np.column_stack((occupied-.025,occupied+.025)))
        visible=batch(gain,[c['q'] for c in candidates],target)
        for i,candidate in enumerate(candidates):
            hits=[np.flatnonzero(visible[i,:,sensor]).tolist() for sensor in range(8)]
            views.append(dict(candidate, visible_cell_counts=[len(values) for values in hits],target_indices=hits))
    return dict(sampled_positions=len(poses),sampled_unknown_blocked=sum(blocked),
                sample_fraction=sum(blocked)/len(poses),unknown_cell_ids=ids[linked].tolist(),
                views=views,vbc_scope='Frozen 20 mm UNKNOWN-center spatial support over dense path knots. Native temporal visibility and continuity are separate.',
                O3_scope='Online occupied voxel cubes occlude, UNKNOWN transparent for potential line of sight. Historical selected viewpoints only, optical test without motion authority.')


def run():
    geometry=FrozenGeometry()
    native=load_native()
    _,_,grid,mask=prepare_lattice(1)
    cases=layouts()
    rows=[]
    for item in cases:
        ix=item['index']
        packet=OUT/'H2/routes'/f'{ix}.json'
        route=np.asarray(read(packet)['route']['route_q'])
        road=Roadmap(geometry,item['obstacles'],1)
        modes=[('certificate',route)]
        if ix in (1061,1192):
            modes.append(('direct',route[[0,-1]]))
        for kind,knots in modes:
            q=samples(knots)
            sections=[dict(segment=i+1,**partial_audit(road,native,segment))
                      for i,segment in enumerate(slices(q))]
            rows.append(dict(layout=ix,kind=kind,route_sha256=sha(packet),segments=sections,
                             kmr_native_eligibility=False,
                             unresolved=['same wire-constructed executable trajectory', 'native final-selector batches',
                                         'live state and receipt clock admission'],
                             segment_scope='20 dense spatial steps per segment, no native execution-time retiming claimed'))
        print('H2',ix,len(rows[-1]['segments']),flush=True)
    save(OUT/'H2/known_segment_checks.json',dict(rows=rows,native_function_sha256=sha(NATIVE),
                                               development_only=True,full_native_chain_completed=False))
    online=[]
    ray=oracle_model()
    for ix, root,tag in historical_windows():
        q=samples(np.asarray(read(OUT/'H2/routes'/f'{ix}.json')['route']['route_q']))
        candidates=view_candidates(root,tag)
        for elapsed,labels,receipt in snapshots(root,tag):
            metrics=None if labels is None else unknown_blockage(geometry,q,labels,grid,mask,candidates,ray)
            online.append(dict(layout=ix,elapsed=elapsed,map=receipt,metrics=metrics))
            print('H2 online',ix,elapsed,None if metrics is None else metrics['sample_fraction'],flush=True)
    save(OUT/'H2/online_visibility.json',dict(rows=online,O3_native_library_sha256=sha(ORACLE_LIB),development_only=True))


if __name__=='__main__':
    run()
