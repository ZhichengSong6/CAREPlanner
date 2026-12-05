"""Finite-path blocker/visibility decomposition when dual-margin PG fails.

This is explicitly restricted to saved path configurations, never a global
blind-spot claim over configuration space or unexamined continuous poses.
"""
import json,sys
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))

def run():
    folder=OUT/'PGb_TB2_all_links';decision=json.loads((folder/'result.json').read_text())
    if decision['PG_star']is not None:return
    from s2_geometry import Geometry
    from a1_oracle import Oracle
    geometry=Geometry();oracle=Oracle();table=json.loads((OUT/'TB2/e_S.json').read_text())
    margin=np.array([.005+table['e_m'][l][0]for l in LINKS])
    trials=json.loads((folder/'trials.json').read_text());good=[t for t in trials if t['modes']['h']['arrived']]
    if not good:raise RuntimeError('No saved weaker-margin witness; export an examined frontier path before classification')
    trial=max(good,key=lambda r:r['cells']);prefix=folder/'p2/uniform_paths'/trial['name']
    with np.load(str(prefix)+'_h/path.npz')as z:q=z['q'].copy()
    with np.load(str(prefix)+'_r0/path.npz')as z:strong_q=z['q'].copy();known=z['known'][-1].astype(bool)
    examined=np.vstack((q,strong_q));unknown=np.flatnonzero(~known)
    unknown=unknown[~np.isin(unknown,list(geometry.mask))];blocking={}
    for start in range(0,len(q),32):
        local=q[start:start+32];near=geometry.candidates(local,float(margin.max()));ids=np.intersect1d(near,unknown)
        if not len(ids):continue
        gaps=geometry.gaps(local,geometry.points[ids]);hit=gaps<margin[None,None,:]
        for _,k,j in np.argwhere(hit):
            cell=int(ids[k]);row=blocking.setdefault(cell,dict(cell=cell,point_m=geometry.points[cell].tolist(),links=set(),first_checked_configuration=start+int(_),minimum_gap_m=float('inf')))
            row['links'].add(LINKS[j]);row['minimum_gap_m']=min(row['minimum_gap_m'],float(gaps[_,k,j]))
        if start%1024==0:print('PG blockers checked',start,'/',len(q),'cells',len(blocking),flush=True)
    visible={c:None for c in blocking};nearest={c:float('inf')for c in blocking};cells=sorted(blocking)
    for start in range(0,len(examined),128):
        part=examined[start:start+128];frames,_=oracle.frames(part)
        for cell in cells:
            point=geometry.points[cell];nearest[cell]=min(nearest[cell],float(np.linalg.norm(frames[:,:,:3,3]-point,axis=2).min()))
            if visible[cell]is not None:continue
            labels=oracle.labels(part,np.repeat(point[None],len(part),axis=0))['O2'];found=np.argwhere(labels)
            if len(found):i,j=found[0];visible[cell]=dict(configuration_index=start+int(i),sensor='S'+str(j),q=part[i].tolist())
        if start%2048==0:print('PG finite-path visibility',start,'/',len(examined),flush=True)
    rows=[]
    for cell in cells:
        row=blocking[cell];row['links']=sorted(row['links']);row.update(nearest_sensor_along_checked_configurations_m=nearest[cell],visibility_witness=visible[cell],category='visible_but_not_observed_in_stronger_closure'if visible[cell]is not None else'not_visible_at_any_checked_configuration');rows.append(row)
    result=dict(PG_star=None,rows=rows,blocking_cells=len(rows),not_visible=sum(r['visibility_witness']is None for r in rows),visible_but_not_observed=sum(r['visibility_witness']is not None for r in rows),
        checked_configurations=len(examined),candidate_path_configurations=len(q),path_source=str(prefix)+'_h/path.npz',path_sha256=sha(str(prefix)+'_h/path.npz'),map_source=str(prefix)+'_r0/path.npz',map_source_sha256=sha(str(prefix)+'_r0/path.npz'),
        definition='Cells UNKNOWN in final stronger-margin closure which violate h+e_S(0) at at least one saved weaker-margin witness node. Whole primitive volumes checked;22fixed cells excluded. Visibility O2 uses exact Gazebo self meshes at every saved weaker/stronger path configuration.',
        scope='Only these finite saved path configurations. No claim of visibility impossibility at unsampled poses or on other paths; does not prove global graph infeasibility. Intermediate continuous visibility has not been certified.',e_S_sha256=sha(OUT/'TB2/e_S.json'))
    save(folder/'blockers.json',result);print('PG finite-path blockers',len(rows),result['not_visible'],result['visible_but_not_observed'],flush=True)

if __name__=='__main__':
    with allocation('offline TB2 finite examined-path blocker decomposition'):run()
