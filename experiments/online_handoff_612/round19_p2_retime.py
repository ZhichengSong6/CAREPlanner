"""Remove singular quintic coordinates from the same certified causal geometry."""
import argparse
from pathlib import Path
import numpy as np
from round19_protocol import stage,W
from round19_calibration import candidate_paths
from round18_s0 import current_table
from round18_time import solve_group
from score_hard_floor import nearest_unknown
from brake_start_envelope import geometry
from brake_start_trials import MODEL
from run_round8_regression import STUDY,load,save

def run(root):
 base=stage(root)/'time/P2';_,old=current_table(root);new=load(candidate_paths(stage(root)/'r1')[0]);g,_=geometry(W/MODEL);reports=[]
 for name,sub in [('M56','paths'),('Pd175','uniform_paths')]:
  for mode in ('h','r0'):
   folder=base/(name+'_'+mode);previous=load(folder/'report.json');dest=folder/'regular_coordinate.json'
   if dest.exists():reports.append(load(dest));continue
   with np.load(folder/'smooth.npz') as z:vertices=z['vertices'];kids=z['vertex_map_ids']
   with np.load(root/STUDY/'612_round18/p2'/sub/(name+'_'+mode)/'path.npz') as z:known=z['known']
   states=np.where(known,1,0).astype(np.uint8);allq=[];ranges=[];ids=[]
   for k,(a,b) in enumerate(zip(vertices[:-1],vertices[1:])):
    n=max(4,int(np.ceil(float(np.max(np.array([old['links'][l]['lever_m'] for l in old['links']])@abs(b-a)))/.003)))
    lo=len(allq);qq=np.linspace(a,b,n+1);allq.extend(qq);ids.extend([int(kids[k])]*len(qq));ranges.append((lo,len(allq)))
   q=np.array(allq);d,cells=nearest_unknown(g,list(old['links']),q,states,np.array(ids));answers=[]
   own_h=np.array([.005]*len(old['links']) if mode=='h' else [old['links'][l]['r_m'][0] for l in old['links']]);bad=d<own_h-1e-10
   own_witness=[dict(point=int(i),link=list(old['links'])[int(j)],cell_center_m=np.asarray(cells[i,j]).tolist(),distance_m=float(d[i,j]),required_m=float(own_h[j])) for i,j in np.argwhere(bad)]
   for group,table in [('T1',old),('T1R',new),('T4',old)]:
    seconds=0.;invalid=0;badlength=0.;length=0.;lowlength=0.;active=np.zeros(3);failures=[]
    for k,(lo,hi) in enumerate(ranges):
     qq=q[lo:hi];L=float(np.linalg.norm(qq[-1]-qq[0]));s=np.linspace(0,L,len(qq));unit=(qq[-1]-qq[0])/L
     data=dict(q=qq,s=s,qs=np.broadcast_to(unit,qq.shape),qss=np.zeros_like(qq),length_weights=np.diff(s),include_zero_speed_caps=True)
     row=solve_group(data,d[lo:hi],table,group,np.full(7,.5),np.full(7,2.))
     invalid+=row['infeasible_points'];badlength+=row['infeasible_length_rad'];length+=L;lowlength+=L*row['allowed_material_below_005_length_fraction'];active+=L*np.array(list(row['active_length_fractions'].values()))
     failures.extend(dict(edge=k,**f) for f in row['numerical_failures']);seconds+=row['computed_piece_partial_s']
    answers.append(dict(group=group,strict_status='path_requirement_failed' if own_witness else 'infeasible' if invalid else 'numerical_failure' if failures else 'feasible',strict_time_s=None if invalid or failures or own_witness else seconds,
      feasible_piece_time_s=None if failures else seconds,infeasible_points=invalid,infeasible_length_rad=badlength,infeasible_length_fraction=badlength/length,active_length_fractions=dict(zip(['acceleration','joint_velocity','margin'],(active/length).tolist())),allowed_material_below_005_length_fraction=lowlength/length,numerical_failures=failures))
   result=dict(variant=name,mode=mode,edges=len(ranges),shortcut_joint_length_rad=previous['shortcut_joint_length_rad'],path_requirement_passed=not own_witness,path_requirement_witnesses=own_witness,results=answers,
     method='Identical straight-edge image to the C2 quintic spline; solve using nonsingular chord coordinate with physical rest at every retained view/corner. Each causal K is unchanged. Motion time omits view dwell and computation. Finite-grid approximation, no global-optimality proof.')
   save(dest,result);reports.append(result);print(name,mode,[(r['group'],r['strict_time_s'],r['strict_status']) for r in answers],flush=True)
 save(base/'regular_summary.json',reports)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
