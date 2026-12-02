"""Uniform surface-distance priors: exact reversible batch plus serial witnesses."""
import argparse
from pathlib import Path
import numpy as np
from round17_closure import source_inputs
from round18_batch_closure import run as batch
from round18_path_export import run as serial
from round18_protocol import stage,enabled
from run_round8_regression import STUDY,load,save

def run(root):
 enabled('CARE_ROUND18_P2');out=stage(root)/'p2';model,variants,pool=source_inputs(root)
 with np.load(out/'uniform_distance.npz') as z:dist=z['distance_m'].copy();points=z['points'].copy()
 base=variants['P291'];_,occupied,_=model.observe(model.q0,np.ones(len(base),np.uint8))
 m=load(root/STUDY/'612_round17/p2/greedy/Pdep/progress.json')['kept']
 model.out=out/'uniform_batch';model.out.mkdir(exist_ok=True)
 caches={}
 for mode in ('h','r0'):
  file=root/STUDY/'612_round17/p2'/('edge_cache_'+mode+'.npz')
  with np.load(file) as z:caches[mode]={tuple(map(int,k)):(b.copy(),bool(v)) for k,b,v in zip(z['keys'],z['bits'],z['valid'])}
 results=[]
 def one(mm):
  name='Pd%03d'%mm;prior=base|((dist<=mm/1000)&(points[:,2]>=0)&~occupied&~model.mask)
  record=dict(name=name,d_mm=mm,prior=int(prior.sum()),added=int((prior&~base).sum()),contains_M=int(prior[m].sum()))
  np.savez_compressed(out/(name+'_prior.npz'),prior=prior)
  for mode in ('h','r0'):batch(model,pool,name,prior,mode,shared_edge_cache=caches[mode])
  serial(root,{name:prior})
  record['modes']={mode:load(out/'uniform_paths'/(name+'_'+mode)/'result.json') for mode in ('h','r0')}
  record['both']=all(r['arrived'] for r in record['modes'].values());results.append(record);save(out/'uniform_summary.json',results)
  print(name,'both',record['both'],flush=True)
 for mm in (50,100,150,200,250,300):one(mm)
 good=[r['d_mm'] for r in results if r['both']]
 if good:
  first=min(good);prev=max([0]+[r['d_mm'] for r in results if r['d_mm']<first and not r['both']])
  for mm in range(prev+25,first,25):one(mm)
  best=min(r['d_mm'] for r in results if r['both']);save(out/'uniform_dstar.json',dict(d_mm=best,resolution_mm=25,scope='Smallest successful tested uniform prior in this finite50000-node roadmap; not global minimum',results=[dict(d_mm=r['d_mm'],prior=r['prior'],both=r['both']) for r in results]))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
