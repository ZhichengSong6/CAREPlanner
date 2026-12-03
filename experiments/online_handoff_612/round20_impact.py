"""Compare unchanged default R1, diagnostic R2 and explicit old-table envelopes."""
import argparse,math
from pathlib import Path
import numpy as np
from round20_protocol import stage,W
from round18_s0 import current_table
from round18_time import inverse
from score_hard_floor import nearest_unknown
from brake_start_envelope import geometry
from brake_start_trials import MODEL
from run_round8_regression import STUDY,load,save

def at(model,l,v):
 t=model['links'][l]
 if v>t['max_calibrated_speed_mps']:return dict(supported=False)
 b=int(np.searchsorted(model['speed_upper_mps'],v))
 if b>=len(t['s_m']) or t['s_m'][b] is None:return dict(supported=False)
 return dict(supported=True,node=model['speed_upper_mps'][b],e_m=t['e_m'][b],s_m=t['s_m'][b],r_m=t['r_m'][b])

def run(root):
 out=stage(root);_,old=current_table(root);r1=load(W/'src/care_confidence_map/config/brake_start_envelope_r1.json');r2=load(out/'r2/brake_start_envelope.json');models=dict(old_diagnostic=old,R1=r1,R2_diagnostic=r2)
 nodes=[];allowed=[]
 for l in old['links']:
  for v in (0.,.10,.18,.30):nodes.append(dict(link=l,speed_mps=v,values={k:at(m,l,v) for k,m in models.items()}))
  for d in (.02,.03,.05,.10,.20):allowed.append(dict(link=l,d_m=d,values={k:dict(max_speed_mps=inverse(m,l,d)[0],static_feasible=inverse(m,l,d)[1]) for k,m in models.items()}))
 priors={}
 with np.load(root/STUDY/'612_round16/p2/closure/G1/variants.npz') as z:priors['P291']=np.flatnonzero(z['P291'])
 priors['P1227']=np.array(load(root/STUDY/'612_round14/matched_prior_1227.json')['cells'])
 priors['Pd175']=np.array(load(root/STUDY/'612_round18/p2/uniform_dstar_prior.json')['cells'])
 g,_=geometry(W/MODEL);links=list(old['links']);initial=[]
 for name,ids in priors.items():
  state=np.zeros((1,38*38*23),np.uint8);state[0,ids]=1
  d,c=nearest_unknown(g,links,np.zeros((1,7)),state,np.zeros(1,int))
  initial.append(dict(prior=name,cells=len(ids),links=[dict(link=l,d_m=float(d[0,j]),closest_cell=c[0,j].tolist(),
   R1_r0_m=at(r1,l,0)['r_m'],R2_r0_m=at(r2,l,0)['r_m'],inside_R1=bool(d[0,j]<at(r1,l,0)['r_m']),inside_R2=bool(d[0,j]<at(r2,l,0)['r_m'])) for j,l in enumerate(links)],
   map_scope='Only complete bootstrap prior, before any sensor FREE. Body geometry and fixed-prior mask exceptions unchanged.'))
 fractions=[];terminal=[]
 p=root/STUDY/'612_round19'
 for family in ('c629wlv2014e','c629exg014e'):
  for n in (1,2,3):
   tag=family+str(n)
   with np.load(p/'floor'/tag/(tag+'_physical.npz')) as z:q=z['q'];dq=z['dq'];dist=z['distances_m'];times=z['t_ns'];cells=z['nearest_cells']
   rows=[]
   for j,l in enumerate(links):
    proxy=abs(dq)@np.array(old['links'][l]['lever_m'])
    v={}
    for k,m in [('R1',r1),('R2',r2)]:
     lookup=[at(m,l,x) for x in proxy];supported=np.array([x['supported'] for x in lookup]);reserve=np.array([x.get('r_m',np.nan) for x in lookup]);inside=supported & (dist[:,j]<reserve)
     v[k]=dict(inside_time_fraction=float(np.mean(inside)),inside_supported_fraction=float(np.mean(inside[supported])) if supported.any() else None,unsupported_samples=int((~supported).sum()),unsupported_time_fraction=float(np.mean(~supported)),samples=len(q))
    rows.append(dict(link=l,**v))
   fractions.append(dict(tag=tag,links=rows,scope='Every retained measured10ms task sample; r intrusion and out-of-domain veto are separate. inside_time_fraction denominator is all samples; inside_supported_fraction uses supported samples only.'))
   if family=='c629wlv2014e':
    terminal.append(dict(tag=tag,last_measured_ns=int(times[-1]),links=[dict(link=l,d_m=float(dist[-1,j]),nearest_cell=cells[-1,j].tolist(),material_speed_proxy=float(abs(dq[-1])@np.array(old['links'][l]['lever_m'])),
      old_r_at_current_m=at(old,l,float(abs(dq[-1])@np.array(old['links'][l]['lever_m']))).get('r_m'),old_r0_m=at(old,l,0)['r_m']) for j,l in enumerate(links)]))
 save(out/'rt/impact.json',dict(nodes=nodes,allowed_speeds=allowed,initial_prior_maps=initial,measured_r_intrusion_fractions=fractions,V_terminal_nearest=terminal,
  old_scalar_proxy_is_reference_only=True,R2_replaces_R1=False))
 print('R20 impacts done',len(nodes),'node rows',len(allowed),'distance rows',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
