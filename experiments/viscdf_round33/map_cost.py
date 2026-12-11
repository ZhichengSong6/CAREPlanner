"""Paired CPU cost on retained map states and physical poses under aligned subdivision."""
import gzip
import io
import json
import sys
import time
import zipfile

import numpy as np

from common33 import OUT, R32, ROOT, STUDY, read, save, sha
from cube_inputs32 import identities
from map_codec29 import decode
from map_resolution import FrozenGeometry, prepare_lattice
from snapshot_decoder import native_state

V1=ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
V1_SHA='4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002'


def timed(callback):
    begin=time.perf_counter_ns()
    value=callback()
    return value,(time.perf_counter_ns()-begin)/1e6


def state_rows(tag):
    base=R32/'decision_audit'/tag
    sources=read(base/'consumed_float_maps.index.json')['rows']
    clock,_=identities(R32,tag)
    pick=np.linspace(0,len(sources)-1,min(3,len(sources)),dtype=int)
    packet=R32/'paper_windows/round32'/(tag+'.zip')
    with zipfile.ZipFile(packet) as archive:
        with np.load(io.BytesIO(archive.read('window/physical_distances.npz'))) as data:
            t,q=data['t_ns'].copy(),data['q'].copy()
    for i,(raw,row) in enumerate(decode(base/'consumed_float_maps.sblocks',sources)):
        if i not in pick:
            continue
        samples=sorted(ns for ns,role in clock.get(row['sha256'],[]) if role=='use')
        if not samples:
            continue
        stamp=samples[0]
        at=int(np.searchsorted(t,stamp))
        if at>=len(t) or abs(int(t[at])-stamp)>1_000_000:
            continue
        yield q[at],native_state(raw,stamp),stamp,row['sha256']


def run():
    import torch
    torch.set_num_threads(1)
    code=ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree/src/care_visibility_cdf/scripts'
    sys.path.insert(0,str(code))
    from r1_visibility_model import load_r1_checkpoint
    if sha(V1)!=V1_SHA:
        raise RuntimeError('Frozen VisCDF mismatch')
    model,_=load_r1_checkpoint(V1,'cpu')
    model=model.full_model
    geom=FrozenGeometry()
    states=[]
    for item in read(R32/'P1/reference_facts.json')['rows']:
        tag=item['tag']
        for q,labels,stamp,identity in state_rows(tag):
            if not (labels==2).any() or not (labels==0).any():
                continue
            states.append((tag,q,labels,stamp,identity))
    lattice={}
    for n in (1,2):
        width,ids,xyz,mask=prepare_lattice(n)
        parent=np.ravel_multi_index(tuple((ids//n).T),(38,38,23))
        lattice[n]=width,mask,parent,xyz
    records=[]
    for tag,q,coarse,stamp,identity in states:
        row=dict(tag=tag,time_ns=stamp,map_sha256=identity,rows=[])
        for n,(width,mask,parent,xyz) in lattice.items():
            label=coarse[parent]
            occupied=np.ascontiguousarray(xyz[(label==2)&~mask])
            unknown=np.ascontiguousarray(xyz[(label==0)&~mask])
            if not len(occupied) or not len(unknown):
                continue
            (_,learned,_,_),gcdf_ms=timed(lambda:geom.metric(q,occupied,width*np.sqrt(3)/2))
            test=np.asarray(np.column_stack((unknown,np.broadcast_to(q,(len(unknown),7)))),np.float32)
            with torch.inference_mode():
                _,vis_ms=timed(lambda:sum(float(model(torch.from_numpy(test[k:k+1024])).sum())
                                for k in range(0,len(test),1024)))
            d=np.empty(len(unknown),np.float32)
            owner=np.empty(len(unknown),np.int32)
            if geom.lib.d1_centers(np.ascontiguousarray(q),unknown,len(unknown),d,owner):
                raise RuntimeError(geom.lib.d1_error().decode())
            row['rows'].append(dict(width_m=width,occupied_cells=len(occupied),unknown_cells=len(unknown),
                       gcdf_sweep_ms=gcdf_ms,gcdf_neural_called=learned is not None,
                       viscdf_all_unknown_ms=vis_ms,viscdf_pairs=len(test),min_unknown_mm=float(d.min())*1000))
        if len(row['rows'])==2:
            records.append(row)
    rollup=[]
    for k in (0,1):
        key=('occupied_cells','unknown_cells','gcdf_sweep_ms','viscdf_all_unknown_ms','min_unknown_mm')
        rollup.append(dict(width_m=.05/(k+1),counts={m:np.percentile([r['rows'][k][m] for r in records],
                                     [50,95,100]).tolist() for m in key} if records else {}))
    save(OUT/'MR/retessellated_map_cost.json',dict(states=len(records),rollup=rollup,records=records,
        model_sha256=V1_SHA,num_threads=1,
        scope='Actual consumed archived state and actual pose within 1 ms. Fine labels inherit parent labels, not remapped sensor truth. Full UNKNOWN batch is a load upper-proxy, not the actual online candidate size. GCDF time includes primitive selection and conditional neural invocation. No claim of online speed.'))
    print('MR3_PAIRED_MAP_COST',len(records),flush=True)


if __name__=='__main__':
    run()
