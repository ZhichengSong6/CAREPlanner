"""Recheck the first old serial failure against directed and reversible adjacency, same K."""
import argparse,heapq
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from round17_closure import source_inputs
from round14_bootstrap import packed,WORDS
from round18_protocol import stage
from run_round8_regression import STUDY,load,save

def run(root):
 model,variants,pool=source_inputs(root);q=pool['q'];nw=int(pool['witness_size']);directed=cKDTree(q).query(q,k=33)[1][:,1:];sym=[set(map(int,a)) for a in directed]
 for a,row in enumerate(directed):
  for b in row:sym[int(b)].add(a)
 reports=[]
 for mode in ('h','r0'):
  old=root/STUDY/'612_round17/p2/paths'/('M56_'+mode);r=load(old/'result.json');target=int(r['failed']['index'])
  with np.load(old/'path.npz') as z:known=z['known'][-1].copy();start=int(z['source_indices'][-1])
  kbits=packed(known);bits=pool['hard' if mode=='h' else 'reserve'];valid=(pool['valid']&(1 if mode=='h' else 2))!=0;allowed=valid&~np.any(bits&~kbits,axis=1)
  with np.load(root/STUDY/'612_round17/p2'/('edge_cache_'+mode+'.npz')) as z:cache={tuple(map(int,k)):(b.copy(),bool(v)) for k,b,v in zip(z['keys'],z['bits'],z['valid'])}
  def edge(a,b):
   key=tuple(sorted((int(a),int(b))))
   if key not in cache:
    n=max(1,int(np.ceil(np.max(model.lever@abs(q[a]-q[b]))/.01)))
    if n==1:cache[key]=(np.zeros(WORDS,np.uint64),True)
    else:
     h,r,v=model.requirements(q[a]+np.arange(1,n)[:,None]/n*(q[b]-q[a]));cache[key]=(np.bitwise_or.reduce(h if mode=='h' else r,axis=0),bool(np.all((v&(1 if mode=='h' else 2))!=0)))
   b,v=cache[key];return v and not np.any(b&~kbits)
  def search(adj):
   parent={start:None};queue=[start]
   if not allowed[start]:return dict(reached=False,reason='current invalid')
   for a in queue:
    if a==target:
     path=[]
     while a is not None:path.append(a);a=parent[a]
     return dict(reached=True,path=path[::-1],explored=len(parent))
    ns=list(adj[a]);
    if a<nw:
     if a:ns.append(a-1)
     if a+1<nw:ns.append(a+1)
    for b in ns:
     b=int(b)
     if b in parent or not allowed[b]:continue
     if np.max(model.lever@abs(q[a]-q[b]))>.05 and not(a<nw and abs(a-b)==1):continue
     if edge(a,b):parent[b]=a;queue.append(b)
   return dict(reached=False,explored=len(parent))
  d=search(directed);s=search(sym);report=dict(mode=mode,first_old_failure=r['failed'],current=start,known_cells=int(known.sum()),directed=d,reversible=s,
    missing_reverse_steps=[[a,b] for a,b in zip(s.get('path',[]),s.get('path',[])[1:]) if b not in directed[a] and not(a<nw and abs(a-b)==1)])
  reports.append(report);save(stage(root)/'p2/divergence_exact.json',reports);print(mode,d['reached'],s['reached'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
