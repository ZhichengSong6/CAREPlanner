"""Literal physical penetration into FREE cells, separate from OCC coverage.

The earlier support-union measurement asks whether inflating actual OCC cells
can cover falsely FREE geometry. This table additionally reports the literal
depth inside a single FREE cube, so the two distances are never conflated.
"""
import collections,hashlib,json
from pathlib import Path
import numpy as np
from common32 import OUT,STUDY,sha,save,time
from cube_inputs32 import identities,source_world,load_mask22
from cube_measure32 import intersections,INDEX,CENTERS


def depth_in_cell(center,lo,hi):
    center,lo,hi=map(lambda x:np.asarray(x,float),(center,lo,hi))
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (center,lo,hi)) or np.any(hi<lo):raise ValueError('Invalid intersection')
    if np.any(lo<center-.025-1e-12) or np.any(hi>center+.025+1e-12):raise ValueError('Intersection outside native cube')
    witness=np.maximum(lo,np.minimum(center,hi))
    # Distance to the complement of an axis-aligned closed cube is the
    # smallest distance to its six faces. Coordinatewise clamping maximizes
    # all three face distances simultaneously on an intersection box.
    return max(0.,float(np.min(.025-abs(witness-center)))),witness


def run():
    from scipy.ndimage import maximum_filter
    from map_codec29 import decode
    from snapshot_decoder import native_state
    prerequisite=OUT/'CUBE/CUBE1_native_mask22.json';proof=json.loads(prerequisite.read_text())
    if not proof['native_mask22_applied'] or proof['time_unavailable_payloads']:raise RuntimeError('Exact native maps prerequisite unavailable')
    catalog=json.loads((OUT/'CUBE/retained_snapshot_catalog.json').read_text())
    mask=load_mask22(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json');outputs=[]
    for entry in catalog['rows']:
        target=OUT/'CUBE/cell_depth_windows'/(entry['tag']+'.json')
        if target.exists():outputs.append(json.loads(target.read_text()));continue
        root=STUDY/('viscdf_round'+str(entry['round']));world=source_world(root,entry['tag'])
        candidates=[r for r in intersections(world) if tuple(INDEX[r['cell']]) not in mask]
        for r in candidates:r['depth'],r['depth_point']=depth_in_cell(CENTERS[r['cell']],r['lo'],r['hi'])
        times,_=identities(root,entry['tag']);seen=set();payloads=0;states=0;stats={}
        for source in entry['sources']:
            if sha(source['index'])!=source['index_sha256']:raise RuntimeError('Source index changed')
            rows=json.loads(Path(source['index']).read_text())['rows']
            for raw,row in decode(source['container'],rows):
                h=row['sha256']
                if hashlib.sha256(raw).hexdigest()!=h:raise RuntimeError('Source payload changed')
                if h in seen:continue
                seen.add(h);payloads+=1
                if not times.get(h):raise RuntimeError('No exact native state time')
                for at,kind in sorted(times[h]):
                    grid=native_state(raw,at);states+=1
                    adjacent=maximum_filter((grid==2).reshape(38,38,23),size=3,mode='constant',cval=0).ravel()
                    for r in candidates:
                        if grid[r['cell']]!=1:continue
                        name=('ground' if r['name']=='physical_ground' else 'boxes')+('/adjacent' if adjacent[r['cell']] else '/nonadjacent')
                        s=stats.setdefault(name,dict(maximum_m=0.,intersections=0,witness=None));s['intersections']+=1
                        if r['depth']>s['maximum_m']:
                            s['maximum_m']=r['depth'];i=r['cell']
                            fields={key:float(np.ndarray((33212,),dtype,buffer=raw,offset=57+offset,strides=(135,))[i]) for key,dtype,offset in [('bootstrap_free','<f4',16),('test_free','<f4',20),('occupancy','<f4',28),('last_seen_s','<f8',32)]}
                            s['witness']=dict(payload_sha256=h,at_ns=at,time_kind=kind,cell=INDEX[i].tolist(),object=r['name'],point=r['depth_point'].tolist(),native_fields=fields,source_attribution_scope='Raw state fields only; coexisting bootstrap/sensor evidence is not forced into one causal category.')
        output=dict(tag=entry['tag'],round=entry['round'],payloads=payloads,exact_timed_states=states,statistics=stats,world_source=world,native_mask22_applied=True,wall_ns=time.time_ns())
        save(target,output);outputs.append(output);print('FREE_CELL_DEPTH',entry['tag'],payloads,states,flush=True)
    groups={}
    for w in outputs:
        for name,r in w['statistics'].items():
            g=groups.setdefault(name,dict(maximum_m=0.,intersections=0,witness=None));g['intersections']+=r['intersections']
            if r['maximum_m']>g['maximum_m']:g.update(maximum_m=r['maximum_m'],witness=dict(tag=w['tag'],**r['witness']))
    maximum=max(r['maximum_m'] for r in groups.values())
    import math
    result=dict(windows=len(outputs),payloads=sum(w['payloads'] for w in outputs),exact_timed_states=sum(w['exact_timed_states'] for w in outputs),groups=groups,
        delta_m=math.ceil(maximum*1000)/1000,definition='Maximum distance of a true physical point inside a FREE50mm cube to that cube boundary; exact for retained axis-aligned box/ground intersections.',
        native_mask22_applied=True,distinct_from_OCC_support_union_distance=True,does_not_prove_false_FREE_geometry_is_near_any_OCC=True,
        exact_native_state_prerequisite_sha256=sha(prerequisite),source_sha256=sha(__file__),wall_ns=time.time_ns())
    if (OUT/'CUBE/CUBE1_literal_cell_depth.json').exists():raise RuntimeError('Do not overwrite completed depth measurement')
    save(OUT/'CUBE/CUBE1_literal_cell_depth.json',result)


if __name__=='__main__':run()
