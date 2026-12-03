"""Historical22cm rest-state witnesses; sampled connectors are not path proofs."""
import argparse
from pathlib import Path
import numpy as np
from round20_protocol import stage
from round18_s0 import current_table
from run_round8_regression import STUDY,load,save
from compute_fixed_mount_mask import RobotGeometry,distance
from audit_mount_envelope import replay
from score_hard_floor import nearest_unknown
from round20_impact import at

def run(root):
 out=stage(root);old=root/STUDY/'612_round19';_,table=current_table(root);links=list(table['links']);rows=[]
 levers=np.array([table['links'][l]['lever_m'] for l in links])
 for repeat in (1,2,3):
  tag='c629wlv2014e'+str(repeat);donor='c629exg014e'+str(repeat)
  rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';g=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
  with np.load(old/'floor'/tag/(tag+'_physical.npz')) as z:q=z['q'][-1];dq=z['dq'][-1];now=int(z['t_ns'][-1])
  with np.load(old/'cache'/(tag+'_grids.npz')) as z:i=np.searchsorted(z['stamps'],now,'right')-1;state=z['states'][i].copy()
  with np.load(old/'cache'/(donor+'_grids.npz')) as z:donort=z['stamps'].copy();donors=z['states'].copy()
  with np.load(old/'floor'/donor/(donor+'_physical.npz')) as z:physicalt=z['t_ns'].copy();physicalq=z['q'].copy()
  dm=load(next(old.glob('*/metrics/'+donor+'/metrics.json')));arm=dm['clock']['arm_clock_ns'];unknown=np.flatnonzero(state==0);xyz=replay.COORDS[unknown];poses=g.poses(links,q[None]);linkrows=[];witnesses=set()
  for j,l in enumerate(links):
   dist=np.full(len(unknown),np.inf)
   for solid in g.geometry_by_link[l]:
    T=(poses[l]@solid['origin'])[0];dist=np.minimum(dist,distance(solid,(xyz-T[:3,3])@T[:3,:3]))
   proxy=float(abs(dq)@levers[j]);requirements={name:at(table,l,v)['r_m'] for name,v in [('actual_v',proxy),('v0',0.),('v005',.05),('v010',.1)]}
   selected={name:unknown[dist<r].tolist() for name,r in requirements.items()};witnesses.update(selected['v005']);witnesses.add(int(unknown[np.argmin(dist)]))
   linkrows.append(dict(link=l,current_proxy_mps=proxy,required_m=requirements,unknown_within=selected,nearest_distance_m=float(dist.min())))
  cells=[]
  for cell in sorted(witnesses):
   seen=np.flatnonzero(donors[:,cell]==1);first=int(donort[seen[0]]) if len(seen) else None
   bootstrap=cell in set(load(root/STUDY/'612_round14/matched_prior_1227.json')['cells'])
   record=dict(cell=cell,center_m=replay.COORDS[cell].tolist(),XG_first_FREE_relative_s=(first-arm)/1e9 if first else None,XG_initial_source='bootstrap_prior' if bootstrap else 'sensor_evidence_or_no_FREE')
   if first is not None and not bootstrap:
    k=int(np.clip(np.searchsorted(physicalt,first,'right')-1,0,len(physicalt)-1));target=physicalq[k];n=max(2,int(np.ceil(np.max(abs(target-q)@levers.T)/.01))+1)
    path=q[None]+np.linspace(0,1,n)[:,None]*(target-q);d,c=nearest_unknown(g,links,path,state[None],np.zeros(n,int));req=np.array([table['links'][l]['r_m'][0] for l in links]);bad=np.argwhere(d<req[None]);record.update(XG_observation_q=target.tolist(),sampled_straight_connector=dict(samples=n,max_lever_step_m=float(np.max(abs(target-q)@levers.T)/(n-1)),violating_samples=len(bad),static_nodes_pass=not len(bad),scope='One straight geometric candidate in fixed V final map, at rest-margin only; no full GCDF/VBC transaction or continuous path proof'))
    if len(bad):k,j=bad[0];record['sampled_straight_connector']['first_blocker']=dict(link=links[j],d_m=float(d[k,j]),r0_m=float(req[j]),cell=c[k,j].tolist(),fraction=float(k/(n-1)))
   cells.append(record)
  rows.append(dict(tag=tag,donor=donor,last_state_ns=now,links=linkrows,cells=cells,
   conclusion='At observed rest, no UNKNOWN inside current r0' if not any(x['unknown_within']['actual_v'] for x in linkrows) else 'Unknown cells intrude current r(actual v)',
   limitations='A failed straight connector does not establish that every route is forbidden. A FREE timestamp does not prove which exact pixel observed the cell. Aging held fixed in this geometric comparison.'))
 save(out/'lv3/terminal_witnesses.json',dict(rows=rows,table='Explicit old-table diagnostic for historical V comparison'));print('R20 terminal witnesses',[(r['tag'],len(r['cells'])) for r in rows],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
