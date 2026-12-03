"""Revalidate an existing serial arrival witness under a smaller prior.
Failure is not a negative closure result: the full finite-roadmap search follows.
"""
from pathlib import Path
import numpy as np
from round14_bootstrap import packed,WORDS
from run_round8_regression import load,save,digest

def reuse(model,pool,prior,mode,dest,sources,edge_cache):
 if (dest/'result.json').exists():return True
 q=pool['q'];bits=pool['hard' if mode=='h' else 'reserve'];mask=1 if mode=='h' else 2
 valid=(pool['valid']&mask)!=0
 for source in sources:
  info=load(source/'result.json')
  if not info['arrived']:continue
  with np.load(source/'path.npz') as z:nodes=z['source_indices'].copy();positions=z['q'].copy()
  if not np.array_equal(positions,q[nodes]):raise ValueError('Witness pool identity differs')
  known=prior.copy();occupied=np.zeros(len(prior),bool)
  for _ in range(15):
   f,o,_=model.observe(model.q0,known.astype('u1'));new=(known|f)&~o;occupied|=o;new&=~occupied
   if not model.retain_evidenced_mount:new&=~model.mask
   if np.array_equal(new,known):break
   known=new
  observations={r['path_end_node']:r for r in info['viewpoints']};maps=[known.copy()];map_ids=[0];views=[];okay=True;checked=0
  for i,node in enumerate(nodes):
   kb=packed(known)
   if not valid[node] or np.any(bits[node]&~kb):okay=False;break
   if i:
    a,b=int(nodes[i-1]),int(node);key=tuple(sorted((a,b)))
    if key not in edge_cache:
     n=max(1,int(np.ceil(np.max(model.lever@abs(q[a]-q[b]))/.01)))
     if n==1:edge_cache[key]=(np.zeros(WORDS,np.uint64),True)
     else:
      mid=q[a]+np.arange(1,n)[:,None]/n*(q[b]-q[a]);h,r,v=model.requirements(mid);edge_cache[key]=(np.bitwise_or.reduce(h if mode=='h' else r,axis=0),bool(np.all((v&mask)!=0)))
    req,good=edge_cache[key];checked+=1
    if not good or np.any(req&~kb):okay=False;break
    map_ids.append(len(maps)-1)
   if i in observations:
    f,o,_=model.observe(q[node],known.astype('u1'));added=np.flatnonzero(f&~known);occupied|=o;known=(known|f)&~occupied;maps.append(known.copy());views.append(dict(index=int(node),path_end_node=i,new_cells=added.tolist(),known=int(known.sum())))
  if np.any(bits[nodes[-1]]&~packed(known)):okay=False
  if not okay:continue
  dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'path.npz',q=positions,source_indices=nodes,map_ids=map_ids,known=np.stack(maps))
  save(dest/'result.json',dict(variant=dest.name,mode=mode,arrived=True,failed=None,viewpoints=views,serial_retry=True,configurations=len(nodes),joint_length_rad=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()),certificate_replay=True,source_certificate=str(source/'result.json'),source_sha256=digest(source/'result.json'),edges_rechecked=checked,scope='Exact same50,000-node finite roadmap and complete serial arrival path, with every point/1cm edge and actual guarded observation revalidated under this new prior. No new independent sampling is claimed.',timing_certified=False))
  return True
 return False
