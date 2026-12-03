"""Per-link prior trials on the corrected reversible graph, with serial witnesses."""
import argparse,os
from pathlib import Path
import numpy as np,yaml
from round21_protocol import stage,W,enabled
from run_round8_regression import STUDY,load,save,digest
from round17_closure import source_inputs
from audit_initial_prior import geometric_memberships
from round18_batch_closure import run as batch
import round18_path_export as serial

LINKS=['link1','link2','link3','link4','wrist_link1','wrist_link2','wrist_link3']
def setup(root,table_choice):
 model,variants,pool=source_inputs(root);out=stage(root)/'pg';out.mkdir(exist_ok=True);sourcepool={k:pool[k].copy() for k in pool.files}
 small=yaml.safe_load((root/'outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml').read_text())['current_body_prior']['link_inflation_radius']
 big=yaml.safe_load((root/'.runtime_tmp/c621_sources/phase_e/src/care_confidence_map/config/confidence_map_static_box_ray.yaml').read_text())['current_body_prior']['link_inflation_radius']
 edges={}
 for mode in ('h','r0'):
  path=root/STUDY/'612_round17/p2'/('edge_cache_'+mode+'.npz');edges[mode]={}
  if path.exists() and (mode=='h' or table_choice=='old'):
   with np.load(path) as z:edges[mode]={tuple(map(int,k)):(b.copy(),bool(v)) for k,b,v in zip(z['keys'],z['bits'],z['valid'])}
 if table_choice=='R1':
  table=load(W/'src/care_confidence_map/config/brake_start_envelope_r1.json');model.r=np.array([0.]+[table['links'][l]['r_m'][0] for l in LINKS])
  cache=out/'R1_point_requirements.npz'
  if not cache.exists():
   result=[];valid=[]
   for start in range(0,len(sourcepool['q']),512):
    h,r,v=model.requirements(sourcepool['q'][start:start+512]);result.append(r);valid.append(v)
   np.savez_compressed(cache,reserve=np.vstack(result),valid=np.concatenate(valid),R1_sha256=digest(W/'src/care_confidence_map/config/brake_start_envelope_r1.json'))
  with np.load(cache) as z:sourcepool['reserve']=z['reserve'].copy();sourcepool['valid']=(sourcepool['valid']&1)|(z['valid']&2)
 return model,variants,sourcepool,small,big,edges

def run(root,table_choice='old',only_h=False):
 enabled('CARE_ROUND21_OFFLINE');os.environ['CARE_ROUND18_P2']='true';model,variants,pool,small,big,edges=setup(root,table_choice);out=stage(root)/'pg'/table_choice;out.mkdir(parents=True,exist_ok=True)
 serial.stage=lambda root:out.parent.parent # serial outputs stage/pg? use explicit stage21/p2 then unique names.
 trials=[];modes=('h',) if only_h else ('h','r0')
 def one(name,radii):
  prior=geometric_memberships(model.geom,model.q0,radii)[1];base=variants['P291'];prior|=base
  save(out/'priors'/(name+'.json'),dict(cells=np.flatnonzero(prior).tolist(),radii_m=radii,count=int(prior.sum()),table=table_choice))
  model.out=stage(root)/'p2/uniform_batch';model.out.mkdir(parents=True,exist_ok=True)
  for mode in modes:
   from round21_prior_certificate import reuse
   destination=stage(root)/'p2/uniform_paths'/(name+'_'+mode)
   sources=sorted([p for p in destination.parent.glob('PG_'+table_choice+'_*_'+mode) if p!=destination and (p/'result.json').exists()],key=lambda p:(p/'result.json').stat().st_mtime_ns,reverse=True)
   if reuse(model,pool,prior,mode,destination,sources[:4],edges[mode]):continue
   batch(model,pool,name,prior,mode,shared_edge_cache=edges[mode])
   serial.run(root,{name:prior},modes=(mode,),source_override=(model,dict(variants),pool),edge_cache_override=edges)
  result=dict(name=name,radii_m=radii,cells=int(prior.sum()),modes={m:load(stage(root)/'p2/uniform_paths'/(name+'_'+m)/'result.json') for m in modes})
  result['both']=not only_h and all(v['arrived'] for v in result['modes'].values());trials.append(result);save(out/'trials.json',trials)
  print('PG',name,result['cells'],{m:v['arrived'] for m,v in result['modes'].items()},flush=True);return result
 alpha={a:{l:small.get(l,0.)+a*(big.get(l,0.)-small.get(l,0.)) for l in model.geom.geometry_by_link} for a in (.25,.5,.75)}
 radii_table={name:dict(radii_m=r,count=int(geometric_memberships(model.geom,model.q0,r)[1].sum())) for name,r in [('P291',small),('P1227',big)]+[('alpha'+str(a),r) for a,r in alpha.items()]}
 radii_table['Pd175']=dict(radii_m={l:(.175 if l in LINKS else 0.) for l in model.geom.geometry_by_link},count=1641,construction='Union291 and175mm moving-surface region, excluding new mask cells and occupied; not equivalent to a single fixed-base inflation.')
 save(out/'radii_comparison.json',radii_table)
 choices=[one('PG_'+table_choice+'_alpha'+str(a),alpha[a]) for a in (.25,.5,.75)]
 if only_h:return
 good=[x for x in choices if x['both']]
 if not good:save(out/'stop.json',dict(item='PG',reason='No positive initial alpha prior under selected margin; no minimality conclusion'));return
 initial=min(good,key=lambda r:r['cells']);runs=[]
 for reverse in (False,True):
  radii=dict(initial['radii_m']);steps=[]
  for l in (LINKS[::-1] if reverse else LINKS):
   n=0
   while radii[l]>small[l]+1e-10:
    candidate=dict(radii);candidate[l]=max(small[l],radii[l]-.025);name='PG_'+table_choice+('_reverse_' if reverse else '_forward_')+l+'_'+str(n)
    r=one(name,candidate);steps.append(dict(link=l,proposal_m=candidate[l],both=r['both'],cells=r['cells']))
    if not r['both']:break
    radii=candidate;n+=1
  prior=geometric_memberships(model.geom,model.q0,radii)[1]|variants['P291'];runs.append(dict(reverse=reverse,radii_m=radii,cells=int(prior.sum()),ids=np.flatnonzero(prior).tolist(),steps=steps))
  save(out/'greedy.json',runs)
 best=min(runs,key=lambda r:r['cells']);save(out/'PG_star.json',dict(best,table=table_choice,scope='Coordinate-wise25mm greedy on declared finite reversible PRM; not a global minimum. Base_link radius remains fixed at initial alpha value.'))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--table',choices=['old','R1'],default='R1');p.add_argument('--only-h',action='store_true');a=p.parse_args();run(a.root,a.table,a.only_h)
