"""Recorded blockage observations and reversible-PRM observer reachability."""
import argparse,heapq,copy
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from round21_protocol import stage,enabled
from run_round8_regression import STUDY,load,save
from round21_views import Search
from round14_bootstrap import packed,WORDS
from round20_impact import at
from round18_s0 import current_table
from audit_mount_envelope import replay

class Roadmap:
 def __init__(self,search,mode,table):
  self.model=search.model;_,_,pool=__import__('round17_closure').source_inputs(search.root);self.q=np.vstack([pool['q'],search.q]);self.offset=len(pool['q']);self.nw=int(pool['witness_size']);self.mode=mode
  if mode=='escape':self.model.r=np.array([0.]+[at(table,l,.02)['r_m'] for l in table['links']])
  self.bits=[];self.valid=[]
  for first in range(0,len(self.q),512):
   h,r,v=self.model.requirements(self.q[first:first+512]);self.bits.append(r);self.valid.append((v&2)!=0)
  self.bits=np.vstack(self.bits);self.valid=np.concatenate(self.valid);self.tree=cKDTree(self.q);self.neighbors=[set(map(int,row)) for row in self.tree.query(self.q,k=33)[1][:,1:]]
  for a,row in enumerate(list(self.neighbors)):
   for b in row:self.neighbors[b].add(a)
  # Explicit recorded donor geometry is an admissible witness only after the
  # same <=1cm material-displacement edge certification. No map evidence is
  # donated by these poses merely because they were reached in another run.
  self.witness=set()
  for i in range(self.nw-1):self.witness.add((i,i+1));self.neighbors[i].add(i+1);self.neighbors[i+1].add(i)
  for i in range(self.offset+2000,len(self.q)-1):
   if (i-(self.offset+2000)+1)%600:
    self.witness.add((i,i+1));self.neighbors[i].add(i+1);self.neighbors[i+1].add(i)
  self.cache={}
 def edge(self,a,b,known):
  key=tuple(sorted((a,b)))
  if key not in self.cache:
   delta=self.q[b]-self.q[a];n=max(1,int(np.ceil(np.max(self.model.lever@abs(delta))/.01)))
   if n==1:self.cache[key]=(np.zeros(WORDS,np.uint64),True)
   else:
    qq=self.q[a]+np.arange(1,n)[:,None]/n*delta;h,r,v=self.model.requirements(qq);self.cache[key]=(np.bitwise_or.reduce(r,axis=0),bool(np.all((v&2)!=0)))
  req,valid=self.cache[key];return valid and not np.any(req&~known)
 def component(self,q0,known,goal_sets):
  kb=packed(known);allowed=self.valid&~np.any(self.bits&~kb,axis=1);h,r,v=self.model.requirements(q0[None]);missing=r[0]&~kb
  if not (v[0]&2) or np.any(missing):return dict(reached=np.zeros(len(self.q),bool),length=np.full(len(self.q),np.inf),parents={},start_missing=np.flatnonzero(np.unpackbits(missing.view('u1'),bitorder='little')[:replay.N]).tolist(),edges_checked=0)
  reached=np.zeros(len(self.q),bool);dist=np.full(len(self.q),np.inf);parents={};queue=[];start_tests=[]
  for i in np.atleast_1d(self.tree.query(q0,k=64)[1]):
   if not allowed[i]:continue
   n=max(1,int(np.ceil(np.max(self.model.lever@abs(self.q[i]-q0))/.01)));qq=q0+np.linspace(0,1,n+1)[:,None]*(self.q[i]-q0);_,rr,vv=self.model.requirements(qq)
   if np.all((vv&2)!=0) and not np.any(rr&~kb):dist[i]=float(np.linalg.norm(self.q[i]-q0));parents[int(i)]=None;heapq.heappush(queue,(dist[i],int(i)))
  resolved=set();checks=0
  while queue:
   d,a=heapq.heappop(queue)
   if reached[a] or d>dist[a]+1e-10:continue
   reached[a]=True
   for cell,goals in goal_sets.items():
    if a in goals:resolved.add(cell)
   if len(resolved)==len(goal_sets):break
   for b in self.neighbors[a]:
    if reached[b] or not allowed[b]:continue
    delta=self.q[b]-self.q[a]
    if np.max(self.model.lever@abs(delta))>.05 and tuple(sorted((a,b))) not in self.witness:continue
    nd=d+float(np.linalg.norm(delta))
    if nd>=dist[b]:continue
    checks+=1
    if self.edge(a,b,kb):dist[b]=nd;parents[b]=a;heapq.heappush(queue,(nd,b))
  return dict(reached=reached,length=dist,parents=parents,start_missing=[],edges_checked=checks)

def run(root):
 enabled('CARE_ROUND21_OFFLINE');out=stage(root)/'observers';out.mkdir(exist_ok=True);old=root/STUDY/'612_round20';_,table=current_table(root);search=Search(root)
 cells={21409,21432};top=[]
 for i in (1,2,3):
  f=old/'lv3/online'/('c630soldwlv3014e'+str(i)+'.json')
  if f.exists():
   x=load(f)
   values=x.get('f_cells_by_seconds',[])
   for v in values[:10]:
    if isinstance(v,dict) and 'cell' in v:cells.add(int(v['cell']))
 # Capture all numeric blocker IDs already joined to actual map versions.
 for i in (1,2,3):
  for e in load(old/'xr/ledger'/('c630soldxr014e'+str(i)+'.json'))['stop_events']:
   if e.get('cell') is not None:cells.add(int(e['cell']))
 cells=sorted(cells);samples=[]
 for i in (1,2,3):
  tag='c630soldwlv3014e'+str(i);m=load(next(old.glob('*/metrics/'+tag+'/metrics.json')));arm=m['clock']['arm_clock_ns']
  with np.load(old/'floor'/tag/(tag+'_physical.npz')) as z:physical={k:z[k].copy() for k in ('t_ns','q')}
  with np.load(old/'cache'/(tag+'_grids.npz')) as z:maps={k:z[k].copy() for k in z.files}
  for requested in (20.,40.,120.):
   k=int(np.searchsorted(physical['t_ns'],arm+round(requested*1e9),'right')-1);stamp=int(physical['t_ns'][k]);ix=int(np.searchsorted(maps['stamps'],stamp,'right')-1)
   samples.append(dict(tag=tag,requested_s=requested,state_ns=stamp,q=physical['q'][k],map_ns=int(maps['stamps'][ix]),map_version=int(maps['source_versions'][ix]),known=maps['states'][ix]==1))
 visible_all=search.visible(cells,np.ones(replay.N,bool));library=load(stage(root)/'views/library.json');save(out/'inputs.json',dict(cells=cells,sampling=library,goal='Observation of blocked cells, not task arrival',scope='Finite reversible PRM. A failed search is not a structural wall proof.'))
 for mode in ('r0','escape'):
  graph=Roadmap(search,mode,table)
  for sample in samples:
   dest=out/(sample['tag']+'_'+str(int(sample['requested_s']))+'_'+mode+'.json')
   if dest.exists():continue
   known=sample['known'];goal_sets={cell:set((graph.offset+np.flatnonzero(search.visible([cell],known))).tolist()) for cell in cells};answer=graph.component(sample['q'],known,goal_sets);rows=[]
   for cell,goals in goal_sets.items():
    hit=[i for i in goals if answer['reached'][i]];best=min(hit,key=lambda i:answer['length'][i]) if hit else None
    chain=[];node=best
    while node is not None:chain.append(node);node=answer['parents'][node]
    chain=chain[::-1];direct=search.select(sample['q'],replay.COORDS[[cell]],known,max_trials=16)
    rows.append(dict(cell=cell,visible_pose_count=len(goals),reached=best is not None,path_length_rad=None if best is None else float(answer['length'][best]),observer_q=None if best is None else graph.q[best].tolist(),path_q=[sample['q'].tolist()]+graph.q[chain].tolist() if chain else [],start_blocking_unknown=answer['start_missing'],online_direct_feasible=direct['q'] is not None,online_direct_trials=direct['tested'],online_offline_agreement=(best is not None)==(direct['q'] is not None)))
   record={k:v for k,v in sample.items() if k not in ('q','known')};record.update(start_q=sample['q'].tolist(),mode=mode,rows=rows,reached_nodes=int(answer['reached'].sum()),edges_checked=answer['edges_checked'],finite_roadmap=True,unknown_cells_may_not_be_crossed=True)
   save(dest,record);print('Observer PRM',sample['tag'],sample['requested_s'],mode,'nodes',record['reached_nodes'],'visible/reached',[(r['cell'],r['visible_pose_count'],r['reached']) for r in rows],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
