"""Audit all cells first used inside r0, including outside the initial prior."""
import argparse
from pathlib import Path
import numpy as np
from round20_protocol import stage
from run_round8_regression import load,save,STUDY
from round18_s0 import current_table
from audit_mount_envelope import replay
from compute_fixed_mount_mask import RobotGeometry,distance

def run(root,tag):
 out=stage(root);record=load(out/'xf/dependencies'/tag/'result.json');m=load(next(out.glob('*/metrics/'+tag+'/metrics.json')));arm=m['clock']['arm_clock_ns']
 prior=set(load(Path(m['registered']['matched_prior_file']))['cells']);_,table=current_table(root);links=list(table['links']);origin=replay.COORDS[0];shape=np.array([38,38,23])
 with np.load(out/'xf/dependencies'/tag/'sensor_first_free.npz') as z:first=z['main'].copy()
 with np.load(out/'floor'/tag/(tag+'_physical.npz')) as z:t=z['t_ns'].copy();q=z['q'].copy()
 rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';g=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');poses=g.poses(links,q);used=np.zeros(replay.N,np.int64);owners=np.full(replay.N,-1,int);ds=np.zeros(replay.N)
 for i,at in enumerate(t):
  for j,l in enumerate(links):
   r=table['links'][l]['r_m'][0]
   for solid in g.geometry_by_link[l]:
    T=poses[l][i]@solid['origin'];s=solid['geometry'];half=np.array(s.size)/2 if solid['type']=='box' else np.full(3,s.radius) if solid['type']=='sphere' else np.array([s.radius,s.radius,s.length/2])
    world_half=abs(T[:3,:3])@half+r;lo=np.maximum(0,np.ceil((T[:3,3]-world_half-origin)/.05-1e-8).astype(int));hi=np.minimum(shape-1,np.floor((T[:3,3]+world_half-origin)/.05+1e-8).astype(int))
    if np.any(lo>hi):continue
    coords=np.array(np.meshgrid(*(np.arange(a,b+1) for a,b in zip(lo,hi)),indexing='ij')).reshape(3,-1);ids=np.ravel_multi_index(coords,tuple(shape));ids=ids[used[ids]==0]
    if not len(ids):continue
    d=distance(solid,(replay.COORDS[ids]-T[:3,3])@T[:3,:3]);ok=d<r;ids=ids[ok];used[ids]=at;owners[ids]=j;ds[ids]=d[ok]
 # Independent vectorized prior-only analysis must agree cell by cell.
 for x in record['cells']:
  if int(used[x['cell']])!=x['first_use_ns']:raise ValueError('Broadphase disagrees with full prior distance audit')
 ids=np.flatnonzero((used>0)&((first==0)|(first>used)));outside=[int(k) for k in ids if k not in prior]
 rows=[dict(cell=k,center_m=replay.COORDS[k].tolist(),first_use_s=(int(used[k])-arm)/1e9,link=links[owners[k]],d_m=float(ds[k]),r0_m=table['links'][links[owners[k]]]['r_m'][0],first_sensor_FREE_s=(int(first[k])-arm)/1e9 if first[k] else None) for k in outside]
 from scipy.stats import spearmanr
 serial=load(root/STUDY/'612_round18/p2/uniform_paths/Pd175_r0/result.json');order={}
 for i,view in enumerate(serial['viewpoints']):
  for k in view['new_cells']:order.setdefault(k,i)
 shared=[k for k in order if first[k]>0 and k not in prior];corr=float(spearmanr([order[k] for k in shared],[first[k] for k in shared]).correlation) if len(shared)>2 else None
 end=m.get('first_confirmed_terminal_rest_sim_ns');end_index=np.searchsorted(t,end,'right') if end else len(t);length=float(np.linalg.norm(np.diff(q[:end_index],axis=0),axis=1).sum())
 save(out/'xd/outside_dependencies'/(tag+'.json'),dict(tag=tag,outside_prior_first_use_before_sensor_FREE=len(rows),rows=rows,prior_only_crosscheck_passed=True,
  observation_order_comparison=dict(shared_nonprior_observed_cells=len(shared),Spearman_rank_correlation=corr,online_measured_joint_path_length_rad=length,P2_joint_path_length_rad=serial['joint_length_rad'],P2_viewpoints=len(serial['viewpoints']),scope='Cell first-observation rank only, not correspondence of physical view poses or pixel provenance. P2 static initial observation and sensor timing differ; no identical-route claim.'),
  scope='All grid centers at every retained measured state; old612 r0 threshold for direct historical comparison. Outside-prior use inside r0 is not automatically a frozen-planner safety violation: frozen margins and tracking differ. Source confidence first-write is used, not a claim about current freshness.'))
 print(tag,'outside prior use before sensor FREE',len(rows),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args()
 for t in a.tags:run(a.workspace,t)
