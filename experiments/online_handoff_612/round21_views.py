"""Full-workspace mesh/ray observer library and conservative direct-path proposals.
The proposal owns no safety or execution authority. Native audits remain required.
"""
import argparse,os,threading
from pathlib import Path
import numpy as np
from round21_protocol import stage,W,enabled
from run_round8_regression import STUDY,load,save,digest
from round17_closure import source_inputs
from audit_mount_envelope import replay
from round14_bootstrap import packed
from brake_start_trials import joint_limits

def prepare(root):
 enabled('CARE_ROUND21_OFFLINE');out=stage(root)/'views';out.mkdir(exist_ok=True)
 if (out/'library.npz').exists():return
 model,_,pool=source_inputs(root);limits=joint_limits(model.geom);rng=np.random.RandomState(63121432)
 q=rng.uniform(limits[:,0]+.01,limits[:,1]-.01,(2000,7));extra=[]
 for i in (1,2,3):
  with np.load(root/STUDY/'612_round19/floor'/('c629exg014e'+str(i))/('c629exg014e'+str(i)+'_physical.npz')) as z:extra.append(z['q'][::10])
 q=np.vstack([q,*extra]);near=[];free=[];occupied=[];offsets=[0];total=0
 for i,pose in enumerate(q):
  nn,ff,oo,_,_=model.static_data(pose);near.extend(nn.tolist());free.extend(ff[1:]);occupied.append(oo);offsets.append(len(near));total+=len(ff)
  if i%100==0:print('Full-workspace observer',i,'/',len(q),flush=True)
 # Conditional free groups are indexed by each near-guard cell; unconditional
 # free is saved separately. This preserves native G1 near-cell dependencies.
 unconditional=np.vstack([model.static_data(pose)[1][0] for pose in q]);h,r,v=model.requirements(q)
 np.savez_compressed(out/'library.npz',q=q,near=np.array(near,np.int32),conditional=np.asarray(free,np.uint64),offsets=np.array(offsets,np.int64),unconditional=unconditional,occupied=np.vstack(occupied),hard=h,reserve=r,valid=v)
 save(out/'library.json',dict(full_workspace_uniform_samples=2000,recorded_donor_poses=len(q)-2000,total=len(q),joint_limits_rad=limits.tolist(),sensor='Actual mesh-based G1 .02 rendering/.15 software minimum, stride8, 25mm samples and near-point guard',sha256=digest(out/'library.npz'),source='Uniform full joint-space plus recorded XG observer poses; no reachability assumed by ray projection'))
 print('Observer library',len(q),flush=True)

class Search:
 def __init__(self,root):
  self.root=Path(root);self.model,_,_=source_inputs(self.root);self.file=stage(self.root)/'views/library.npz'
  if digest(self.file)!=load(self.file.with_suffix('.json'))['sha256']:raise ValueError('Global observer library identity differs')
  with np.load(self.file) as z:self.data={k:z[k].copy() for k in z.files}
  self.q=self.data['q'];self.lock=threading.RLock()
 def visible(self,ids,known):
  d=self.data;result=np.zeros(len(self.q),bool);flat=np.zeros(replay.N,bool);flat[ids]=True;target=packed(flat)
  for i in range(len(self.q)):
   a,b=d['offsets'][i:i+2];accept=known[d['near'][a:b]]==1;bits=d['unconditional'][i].copy()
   if accept.any():bits|=np.bitwise_or.reduce(d['conditional'][a:b][accept],axis=0)
   bits&=~d['occupied'][i];result[i]=bool(np.any(bits&target))
  return result
 def predict(self,q,points,known):
  ids=replay.indices(np.asarray(points));ids=ids[(ids>=0)&(ids<replay.N)];free,_,_=self.model.observe(np.asarray(q),known.astype(np.uint8));return [int(x) for x in ids if free[x]]
 def direct(self,q0,q1,known,margin='r0'):
  n=max(1,int(np.ceil(np.max(self.model.lever@abs(q1-q0))/.01)));qq=q0+np.linspace(0.,1.,n+1)[:,None]*(q1-q0)
  h,r,v=self.model.requirements(qq);req=h if margin=='h' else r;mask=1 if margin=='h' else 2;missing=np.bitwise_or.reduce(req&~packed(known),axis=0);blocked=np.flatnonzero(np.unpackbits(missing.view('u1'),bitorder='little')[:replay.N])
  return bool(np.all((v&mask)!=0) and not len(blocked)),blocked.tolist(),n+1
 def select(self,q0,points,known,allowed=lambda q:True,max_trials=None):
  ids=replay.indices(np.asarray(points));ids=ids[(ids>=0)&(ids<replay.N)];seen=self.visible(ids,known);valid=(self.data['valid']&2)!=0;inside=~np.any(self.data['reserve']&~packed(known),axis=1);candidates=np.flatnonzero(seen&valid&inside)
  candidates=sorted(candidates,key=lambda i:float(np.linalg.norm(self.q[i]-q0)));trials=[]
  for i in candidates:
   if max_trials is not None and len(trials)>=max_trials:break
   q=self.q[i]
   if not allowed(q):continue
   okay,blocked,samples=self.direct(q0,q,known);trials.append(dict(index=int(i),direct_feasible=okay,blocking_cells=blocked,samples=samples,path_length_rad=float(np.linalg.norm(q-q0))))
   if okay:return dict(q=q.tolist(),index=int(i),observable_cells=self.predict(q,points,known),visible_candidates=int(seen.sum()),tested=trials,proposal_reachability='Conservative direct joint-space path at old r0, sampled material displacement <=1cm; full velocity/safety audits still mandatory')
  return dict(q=None,visible_candidates=int(seen.sum()),tested=trials,reason='No directly certified observer in finite full-workspace library; does not prove absence of a PRM detour')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);prepare(p.parse_args().root)
