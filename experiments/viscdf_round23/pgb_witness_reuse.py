"""Recheck an existing P2 serial witness after an initial-prior reduction.

Only a fully revalidated positive path is reusable. Every node, material1cm
edge subdivision, native near-guard observation and occupied discovery is
recomputed with the proposed prior. A failure falls back to full P2 search.
"""
import json
from pathlib import Path
import numpy as np
from round23_common import save,sha


def replay(model,pool,prior,mode,donor,destination,name,cache,verify_identical_maps=False):
    from round14_bootstrap import packed,WORDS
    donor=Path(donor);destination=Path(destination)
    record=json.loads((donor/'result.json').read_text())
    if not record['arrived']:return None
    with np.load(donor/'path.npz') as z:
        nodes=z['source_indices'].copy();donor_q=z['q'].copy();old_maps=z['known'].copy() if verify_identical_maps else None
    q=pool['q'];bits=pool['hard' if mode=='h' else 'reserve'];flag=1 if mode=='h' else 2;valid=(pool['valid']&flag)!=0
    if not np.array_equal(q[nodes],donor_q):raise RuntimeError('P2 donor pool identity changed')
    known=prior.copy();occupied=np.zeros(len(known),bool)
    for _ in range(15):
        f,o,_=model.observe(q[0],known.astype(np.uint8));new=(known|f)&~(occupied|o);occupied|=o
        if np.array_equal(new,known):break
        known=new
    maps=[known.copy()];map_ids=[0];views=[];next_view=0;failure=None;edge_checks=0
    def node_ok(index):return bool(valid[index] and not np.any(bits[index]&~packed(known)))
    def edge(a,b):
        nonlocal edge_checks
        edge_checks+=1;key=tuple(sorted((int(a),int(b))))
        if key not in cache:
            n=max(1,int(np.ceil(np.max(model.lever@abs(q[a]-q[b]))/.01)))
            if n==1:cache[key]=(np.zeros(WORDS,np.uint64),True)
            else:
                middle=q[a]+np.arange(1,n)[:,None]/n*(q[b]-q[a]);hard,reserve,okay=model.requirements(middle)
                cache[key]=(np.bitwise_or.reduce(hard if mode=='h' else reserve,axis=0),bool(np.all((okay&flag)!=0)))
        required,okay=cache[key];return okay and not np.any(required&~packed(known))
    for position,index in enumerate(nodes):
        if not node_ok(index):failure=dict(reason='donor_node_not_known_under_reduced_prior',path_position=position,index=int(index));break
        if position:
            if not node_ok(nodes[position-1]) or not edge(nodes[position-1],index):
                failure=dict(reason='donor_edge_not_known_under_reduced_prior',path_position=position);break
            map_ids.append(len(maps)-1)
        while next_view<len(record['viewpoints']) and record['viewpoints'][next_view]['path_end_node']==position:
            view=record['viewpoints'][next_view]
            if int(view['index'])!=int(index):raise RuntimeError('P2 view does not match path endpoint')
            f,o,_=model.observe(q[index],known.astype(np.uint8));added=np.flatnonzero(f&~known);occupied|=o;known=(known|f)&~occupied
            maps.append(known.copy());views.append(dict(index=int(index),path_end_node=position,new_cells=added.tolist(),known=int(known.sum())))
            next_view+=1
        if not node_ok(index):failure=dict(reason='donor_current_pose_invalidated_by_native_observation',path_position=position);break
    if failure is None and next_view!=len(record['viewpoints']):raise RuntimeError('Unreplayed donor observation')
    if failure is None and verify_identical_maps:
        if not np.array_equal(np.stack(maps),old_maps):raise RuntimeError('Same-prior native observation recheck differs')
    evidence=dict(donor=str(donor),donor_path_sha256=sha(donor/'path.npz'),donor_result_sha256=sha(donor/'result.json'),
        passed=failure is None,failure=failure,node_checks=len(nodes) if failure is None else position+1,edge_checks=edge_checks,
        native_observations=len(views),identical_maps_checked=verify_identical_maps)
    save(destination/'witness_recheck.json',evidence)
    if failure is not None:return None
    np.savez_compressed(destination/'path.npz',q=q[nodes],source_indices=nodes,map_ids=map_ids,known=np.stack(maps))
    result=dict(record);result.update(variant=name,mode=mode,viewpoints=views,resumed_from=None,revalidated_donor=str(donor),
        geometry='Same P2 finite graph and material1cm edge checks; every donor path/observation rechecked with the proposed prior',timing_certified=False)
    save(destination/'result.json',result)
    return result
