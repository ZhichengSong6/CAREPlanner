"""Classify retained optical witnesses against final dense maps; no global proof claim."""
import argparse,time
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
from round17_closure import source_inputs
from round17_protocol import stage
from round14_bootstrap import packed
from run_round8_regression import load,save
from audit_mount_envelope import replay
from compute_fixed_mount_mask import distance
from oracle_path import LINKS


def components(graph):
    seen=set();order=[]
    def visit(x):
        if x in seen:return
        seen.add(x)
        for y in graph.get(x,()):visit(y)
        order.append(x)
    for x in graph:visit(x)
    reverse={x:set() for x in graph}
    for x,ys in graph.items():
        for y in ys:reverse.setdefault(y,set()).add(x)
    seen.clear();out=[]
    def collect(x,group):
        if x in seen:return
        seen.add(x);group.append(x)
        for y in reverse.get(x,()):collect(y,group)
    for x in reversed(order):
        if x not in seen:
            group=[];collect(x,group)
            if len(group)>1 or x in graph.get(x,()):out.append(sorted(group))
    return out


def run(root):
    out=stage(root)/'p2';folder=out/'dependency_dense'
    result=load(folder/'result.json');targets=result['target_cells'];nt=len(targets);model,_,pool=source_inputs(root)
    maps={};occ={};frontier={}
    for mode in ('h','r0'):
        with np.load(out/'dense'/('P291_dense_complete_'+mode)/'closure.npz') as z:maps[mode]=z['known'].copy();occ[mode]=z['occupied'].copy();frontier[mode]=set(z['boundary_cells'].tolist())
    counts=np.zeros(nt,np.int64);books={m:[Counter() for _ in targets] for m in maps};frequencies={m:[Counter() for _ in targets] for m in maps};witness={m:{} for m in maps};admissible={m:{} for m in maps};global_index=0
    for file in sorted(folder.glob('chunk_*.npz')):
        with np.load(file) as z:
            q=z['q'];vis=z['visible'];valid=z['valid']
            selected=[np.flatnonzero(vis[:,j])[:max(0,100000-int(counts[j]))] for j in range(nt)]
            for j,ix in enumerate(selected):counts[j]+=len(ix)
            for mode,name,flag in [('h','hard',1),('r0','reserve',2)]:
                missing=z[name]&~packed(maps[mode]);unknown_bits=missing&packed(~maps[mode]&~occ[mode]);occupied_bits=missing&packed(occ[mode]);eligible=(valid&flag)!=0
                has_occ=occupied_bits.any(axis=1);has_unknown=unknown_bits.any(axis=1)
                for j,ix in enumerate(selected):
                    if not len(ix):continue
                    books[mode][j].update(native_invalid=int((~eligible[ix]).sum()),occupied_blocked=int((eligible[ix]&has_occ[ix]).sum()),unknown_blocked=int((eligible[ix]&~has_occ[ix]&has_unknown[ix]).sum()),admissible_at_pose=int((eligible[ix]&~has_occ[ix]&~has_unknown[ix]).sum()))
                    free_ix=ix[eligible[ix]&~has_occ[ix]&~has_unknown[ix]]
                    if len(free_ix) and j not in admissible[mode]:admissible[mode][j]=dict(pose_index=global_index+int(free_ix[0]),q=q[free_ix[0]].tolist())
                    ii=ix[eligible[ix]&~has_occ[ix]];words=unknown_bits[ii];cols=np.flatnonzero(words.any(axis=0))
                    if not len(cols):continue
                    flags=np.unpackbits(np.ascontiguousarray(words[:,cols]).view(np.uint8),axis=1,bitorder='little');ids=(cols[:,None]*64+np.arange(64)).ravel();keep=ids<replay.N;ids=ids[keep];flags=flags[:,keep];keep=flags.any(axis=0);ids=ids[keep];flags=flags[:,keep]
                    frequencies[mode][j].update({int(y):int(n) for y,n in zip(ids,flags.sum(axis=0)) if n})
                    for k,y in enumerate(ids):
                        key=(j,int(y))
                        if key not in witness[mode]:
                            first=int(ii[np.flatnonzero(flags[:,k])[0]]);witness[mode][key]=dict(pose_index=global_index+first,q=q[first].tolist())
            global_index+=len(q)
    if not np.array_equal(counts,np.array([v['observational_candidates'] for v in result['cells']])):raise ValueError('Retained witness count differs from original classifier')
    links=LINKS[1:];geom=model.geom
    @lru_cache(maxsize=4096)
    def poses(key):return geom.poses(links,np.frombuffer(key,np.float64))
    rows=[];mismatches=[];graphs={m:{int(x):set() for x in frontier[m]} for m in maps};target_set=set(targets)
    for j,x in enumerate(targets):
        row=dict(cell=x,observational_candidates=int(counts[j]),modes={})
        for mode in maps:
            cells=[]
            for y,n in frequencies[mode][j].most_common():
                w=witness[mode][j,y];p=poses(np.array(w['q'],np.float64).tobytes());center=replay.LO+np.array(np.unravel_index(y,replay.SHAPE))*replay.RES;block=[]
                for link in links:
                    d=[]
                    for primitive in geom.geometry_by_link[link]:
                        t=p[link][0]@primitive['origin'];local=(center-t[:3,3])@t[:3,:3];d.append(float(distance(primitive,local[None,:])[0]))
                    value=min(d);required=.005 if mode=='h' else float(model.r[LINKS.index(link)])
                    if value<=required+1e-6:block.append(dict(link=link,distance_m=value,required_m=required))
                if not block:mismatches.append(dict(cell=x,mode=mode,blocker=y,witness=w))
                cells.append(dict(cell=y,candidates=int(n),first_witness=dict(w,geometry_blockers=block)))
                if x in graphs[mode] and y in frontier[mode]:graphs[mode][x].add(y)
            row['modes'][mode]=dict(exclusive_counts=dict(books[mode][j]),unknown_blockers=cells,first_pose_admissible=admissible[mode].get(j),external_unknown_blockers=sum(y not in target_set for y in frequencies[mode][j]))
        rows.append(row)
    record=dict(cells=rows,distance_consistency_passed=not mismatches,distance_mismatches=mismatches,
       sampled_cycles={m:components(g) for m,g in graphs.items()},structural_dependency_certificate=False,conclusion='still_uncertain',
       reason='Finite optical candidate set and finite roadmap. Observed cyclic dependencies alone do not show that all possible views are blocked; external unknown dependencies and unconnected poses remain.',
       priority='native invalid, occupied blocker, unknown blocker, admissible at pose; UNKNOWN frequencies exclude invalid and occupied-blocked candidates.',
       geometric_pose_admissibility_does_not_certify_roadmap_connection_or_near_cell_evidence=True)
    save(folder/'classified.json',record);print('Boundary cells',nt,'distance consistency',record['distance_consistency_passed'],'cycles',[len(record['sampled_cycles'][m]) for m in maps],flush=True)
    return record

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--wait',action='store_true');a=p.parse_args()
 if a.wait:
  deadline=time.monotonic()+7200;file=stage(a.workspace)/'p2/dependency_dense/result.json'
  while not file.exists():
   if time.monotonic()>deadline:raise RuntimeError('Witness generation incomplete; classifier stops only itself')
   time.sleep(2)
 run(a.workspace)
