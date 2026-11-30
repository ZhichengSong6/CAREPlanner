"""Re-time exactly the same J2/J3 vertices and map under three isolated envelope lookups."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from calibrate_tracking_envelope import save_json,sha
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/egocentric_arm_planner/scripts'))
from certified_speed_profile import NativeReferenceAudit
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from j2_time_search import TimeSearch
from oracle_exploration import STUDY,read


def open_document(path):
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:return json.load(f)


def isolated_audit(scene,file):
    audit=ProfileAudit(scene,file,'g2')
    # ProfileAudit's standard native handle is pinned to empirical I1. Load an
    # independent handle whose C++ constructor checks *this* file's actual SHA.
    name='CARE_BRAKE_START_ENVELOPE_FILE';previous=os.environ[name];os.environ[name]=str(file)
    try:audit.native=NativeReferenceAudit(scene.collision,sha(file))
    finally:os.environ[name]=previous
    if audit.table.sha256!=sha(file):raise ValueError('Python and native identities differ')
    audit.grid_digest=None;audit.clearance_cache.clear()
    return audit


def sources(root,scene,dataset,source):
    base=root/STUDY;d=base/'612_round10';rows=[];extra={}
    if dataset=='observations':
        q=scene.grid.copy();extra['start_map_source']=scene.map_info
        for target in (20623,16937):
            f=base/'612_round9/i2/production/profiles'/f'c617g5finalclutter1_{target}.json';m=read(f)
            if hashlib.sha256(q.tobytes()).hexdigest()!=m['map_sha256']:raise ValueError('The original observation grid differs')
            rows.append(dict(id=str(target),target=target,vertices=m['vertices'],file_sha256=sha(f),source_file=str(f)))
    elif dataset=='j2':
        q=scene.grid.copy()
        for target in (20623,16937):
            f=d/'j2/observations'/f'{target}.json';m=read(f);vertices=m['vertices']
            rows.append(dict(id=str(target),target=target,vertices=vertices,file_sha256=sha(f),source_file=str(f)))
    else:
        folder=d/'j3'/scene.scene/'B1';map_file=folder/'map.npz';meta=read(folder/'metadata.json');data=open_document(source or folder/'route_candidates.json.gz')
        with np.load(map_file) as z:q=z['state'].copy();start=z['q_start'].copy()
        extra.update(map_file=str(map_file),map_file_sha256=sha(map_file),map_metadata=meta)
        f=source or folder/'route_candidates.json.gz'
        for i,c in enumerate(data['candidates']):
            vs=c['vertices']
            if not np.allclose(vs[0],start,atol=1e-9,rtol=0):raise ValueError('B1 route and physical start disagree')
            rows.append(dict(id=str(c.get('id',i)),target=c.get('target','goal'),vertices=vs,file_sha256=sha(f),source_file=str(f)))
    return np.ascontiguousarray(q,dtype=np.uint8),rows,extra


def rates(before,after):
    if before is None or after is None or before<=0:return None
    return (before-after)/before


def evaluate(root,scene_name,dataset,out,source,certify_budget):
    base=root/STUDY;d=base/'612_round10/j5';scene=Scene(root,scene_name);state,entries,extra=sources(root,scene,dataset,source)
    os.environ['CARE_TIME_OPTIMAL_CERT']='true';rowsets={};cases=[('empirical',base/'612_round9/i1/g2_measured_brake_envelope.json'),
           ('50',d/'hypothetical_50.json'),('80',d/'hypothetical_80.json')];hashes={};map_digest=hashlib.sha256(state.tobytes()).hexdigest()
    for label,file in cases:
        audit=isolated_audit(scene,file);hashes[label]=audit.table.sha256
        if label!='empirical' and read(file).get('research_only') is not True:raise ValueError('Missing offline model designation')
        search=TimeSearch(audit,state,seed=620014,joint_limit=.46);metrics={}
        for row in entries:
            key=row['id'];verts=np.array(row['vertices']);prior=search.stats.copy();duration=search.time_path(verts)
            m=dict(continuous_profile_s=None,native_waypoint_motion_s=None,independent_native_enclosure=False,native_reason=None)
            if not np.isfinite(duration):m['native_reason']=dict(search.stats-prior) or 'rejected_at_cached_edge'
            else:
                m['continuous_profile_s']=float(duration)
                if duration<=certify_budget:
                    try:
                        parts=search.certify(verts,max_evaluated_s=certify_budget)
                        total=sum(float(part['prefix_s']) for part in parts)
                        m.update(native_waypoint_motion_s=total,independent_native_enclosure=True,
                                 independently_checked_segments=len(parts),time_rounding_delta_s=total-duration)
                    except (ValueError,RuntimeError) as exc:m['native_reason']=str(exc)
                else:m['native_reason']='irreducible_numeric_profile_exceeds_native_expansion_budget'
            metrics[key]=m
        rowsets[label]=metrics
    results=[]
    for row in entries:
        key=row['id'];basecase=rowsets['empirical'][key];results.append(dict(**row,map_state_sha256=map_digest,
              estimates={label:rowsets[label][key] for label,_ in cases},reductions={label:{
                 'directed_profile_fraction':rates(basecase['continuous_profile_s'],rowsets[label][key]['continuous_profile_s']),
                 'native_prefix_fraction':rates(basecase['native_waypoint_motion_s'],rowsets[label][key]['native_waypoint_motion_s'])} for label in ('50','80')}))
    save_json(out,dict(scene=scene_name,dataset=dataset,map_state_sha256=map_digest,comparisons='identical vertices, source grid, joint task cap 0.46 rad/s, planned acceleration 0.5 rad/s² and 20ms reference sampling. Only the hypothetical emergency-brake radius changes. Each native verifier loaded the actual recorded model SHA; these are off-line sensitivity checks.',
                  source=extra,model_sha256=hashes,time_search_source_sha256=sha(Path(__file__).with_name('j2_time_search.py')),reference_native_sha256=audit.library_sha,
                  native_expansion_limit_s=certify_budget,selected_routes=results))
    print([(r['id'],[(k,v['continuous_profile_s'],v['native_waypoint_motion_s']) for k,v in r['estimates'].items()]) for r in results],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--scene',choices=['height_clutter','baseline'],default='height_clutter')
    p.add_argument('--dataset',choices=['observations','j2','B1'],required=True);p.add_argument('--source',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--certify-budget',type=float,default=420.);a=p.parse_args();evaluate(a.workspace.resolve(),a.scene,a.dataset,a.output,a.source,a.certify_budget)
