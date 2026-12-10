"""CUBE-1 on retained native maps, with explicit unavailable/unsupported cases."""
import collections
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from common32 import OUT,STUDY,sha,save,time
from cube_inputs32 import identities,source_world,validate_publication,load_mask22
from cube_geometry32 import OccupiedUnion

INDEX=np.indices((38,38,23)).reshape(3,-1).T
CENTERS=np.array([-.95,-.95,0.])+.05*INDEX


def intersections(world):
    result=[]
    objects=list(world['boxes'])
    # Ground is reported separately and receives no invented OCC support.
    if world['ground_plane_z'] is not None:
        objects.append(dict(name='physical_ground',center=[0.,0.,-.5],size=[20.,20.,1.]))
    for obj in objects:
        c=np.asarray(obj['center']);half=np.asarray(obj['size'])/2
        lo=np.maximum(CENTERS-.025,c-half);hi=np.minimum(CENTERS+.025,c+half)
        ids=np.flatnonzero(np.all(hi-lo>1e-12,axis=1))
        result.extend(dict(cell=int(i),name=obj['name'],lo=lo[i],hi=hi[i],
                           overlap_depth_m=float(np.min(hi[i]-lo[i]))) for i in ids)
    return result


def run(native_mask22=False):
    from scipy.ndimage import maximum_filter
    from map_codec29 import decode
    from snapshot_decoder import native_state
    catalog=json.loads((OUT/'CUBE/retained_snapshot_catalog.json').read_text())
    maskfile=STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'
    mask=json.loads(maskfile.read_text())['voxels']
    masked=load_mask22(maskfile) if native_mask22 else {tuple(v) for v in mask}
    results=[]
    for entry in catalog['rows']:
        dest=OUT/'CUBE'/('measurement_native_mask22_windows' if native_mask22 else 'measurement_windows')/(entry['tag']+'.json')
        if dest.exists():results.append(json.loads(dest.read_text()));continue
        root=STUDY/('viscdf_round'+str(entry['round']))
        world=source_world(root,entry['tag'])
        candidates=[r for r in intersections(world) if tuple(INDEX[r['cell']]) not in masked]
        times,pubs=identities(root,entry['tag'])
        stats=collections.defaultdict(lambda:dict(max_lower_m=0.,max_upper_m=0.,
            max_overlap_depth_m=0.,positive_volume_FREE_intersections=0,unsupported=0,witness=None))
        seen=set();cache={};unavailable=[];validated=[];frames=0;states=0;cache_hits=0
        for source in entry['sources']:
            if sha(source['index'])!=source['index_sha256']:raise RuntimeError('Retained index changed')
            rows=json.loads(Path(source['index']).read_text())['rows']
            for raw,row in decode(source['container'],rows):
                h=row['sha256']
                if hashlib.sha256(raw).hexdigest()!=h:raise RuntimeError('Full native payload SHA differs')
                if h in seen:continue
                seen.add(h);frames+=1
                if not times.get(h):unavailable.append(dict(sha256=h,reason='No exact retained time'));continue
                for publication in pubs.get(h,[]):
                    validated.append(validate_publication(raw,publication,native_state))
                for at,label in sorted(times[h]):
                    grid=native_state(raw,at);states+=1
                    occupied=grid==2
                    flags=np.array([grid[r['cell']]==1 for r in candidates],bool)
                    if not flags.any():continue
                    key=(np.packbits(occupied).tobytes(),np.packbits(flags).tobytes())
                    if key in cache:computed=cache[key];cache_hits+=1
                    else:
                        union=OccupiedUnion(CENTERS[occupied]);computed=[]
                        neighbors=maximum_filter(occupied.reshape(38,38,23),size=3,
                                                 mode='constant',cval=0).ravel()
                        for candidate,free in zip(candidates,flags):
                            if not free:continue
                            cell=INDEX[candidate['cell']]
                            group=('ground' if candidate['name']=='physical_ground' else 'boxes')+('/adjacent' if neighbors[candidate['cell']] else '/nonadjacent')
                            bound=union.maximum_over_box(candidate['lo'],candidate['hi'],
                                known_global_lower=stats[group]['max_lower_m'])
                            computed.append((group,candidate,bound))
                        if len(cache)<5000:cache[key]=computed
                    for group,candidate,bound in computed:
                        s=stats[group];s['positive_volume_FREE_intersections']+=1
                        s['max_overlap_depth_m']=max(s['max_overlap_depth_m'],candidate['overlap_depth_m'])
                        if not math.isfinite(bound['upper']):
                            s['unsupported']+=1
                            if s['witness'] is None:s['witness']=dict(sha256=h,at_ns=at,time_kind=label,cell=INDEX[candidate['cell']].tolist(),object=candidate['name'],reason='No actual OCC support; no implicit ground support assumed')
                            continue
                        s['max_lower_m']=max(s['max_lower_m'],bound['lower'])
                        if bound['upper']>s['max_upper_m']:
                            s['max_upper_m']=bound['upper'];s['witness']=dict(sha256=h,at_ns=at,time_kind=label,cell=INDEX[candidate['cell']].tolist(),object=candidate['name'],bound=bound)
        result=dict(tag=entry['tag'],round=entry['round'],world=world,
            native_mask22_applied=native_mask22,maskfile_sha256=sha(maskfile),
            excluded_native_indices=[list(v) for v in sorted(masked)] if native_mask22 else None,
            payloads=frames,exact_timed_states=states,time_unavailable=unavailable,
            native_publication_full_byte_checks=len(validated),native_publication_rows=validated,
            native_publication_validation_scope='All retained exact matches. No published bytes invented for consumed-only windows.',
            statistics=dict(stats),state_cache_hits=cache_hits,
            implicit_floor_layer_added=False,ground_scope='Report against actual OCC only; whether an independent ground predicate covers it is a separate code check, never assumed here.',
            no_online_model_or_parameter_changed=True,wall_ns=time.time_ns())
        save(dest,result);results.append(result)
        print('CUBE1_WINDOW',entry['tag'],frames,states,'publication_SHA_checks',len(validated),flush=True)
    groups=collections.defaultdict(lambda:dict(max_lower_m=0.,max_upper_m=0.,unsupported=0,intersections=0,max_overlap_depth_m=0.))
    for window in results:
        for name,row in window['statistics'].items():
            g=groups[name]
            for k in ['max_lower_m','max_upper_m','max_overlap_depth_m']:g[k]=max(g[k],row[k])
            g['unsupported']+=row['unsupported'];g['intersections']+=row['positive_volume_FREE_intersections']
    unsupported=sum(r['unsupported'] for r in groups.values())
    upper=max((r['max_upper_m'] for r in groups.values()),default=0.)
    unavailable=sum(len(r['time_unavailable']) for r in results)
    save(OUT/'CUBE'/('CUBE1_native_mask22.json' if native_mask22 else 'CUBE1.json'),dict(windows=len(results),payloads=sum(r['payloads'] for r in results),
        native_mask22_applied=native_mask22,maskfile_sha256=sha(maskfile),
        exact_timed_states=sum(r['exact_timed_states'] for r in results),
        native_publication_full_byte_checks=sum(r['native_publication_full_byte_checks'] for r in results),
        time_unavailable_payloads=unavailable,groups=dict(groups),
        delta_m=None if unsupported or unavailable else math.ceil(upper*1000)/1000,
        unsupported=unsupported,rounding='ceil(certified upper/1mm)*1mm',
        finite_historical_measurement_only=True,not_a_universal_sensor_error_bound=True))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--native-mask22',action='store_true')
    args=parser.parse_args();run(native_mask22=args.native_mask22)
