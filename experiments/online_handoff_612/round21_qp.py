"""Remove only identified numerical velocity/position trust boxes in saved QPs."""
import argparse,copy
from pathlib import Path
import numpy as np,yaml
from scipy.optimize import linprog
from round13_qp_conflicts import matrix
from round21_protocol import stage,W,enabled
from run_round8_regression import load,save,digest

def assess(p):
 a=matrix(p['A']);g=matrix(p['G']);n=g.shape[1];nq=a.shape[0];cfg=yaml.safe_load((W/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())['mpc']
 from brake_start_trials import joint_limits
 from compute_fixed_mount_mask import RobotGeometry
 geom=RobotGeometry(W/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');limits=joint_limits(geom);names=geom.joints
 vmax=np.array([cfg['joint_velocity_limits'][j] for j in names]);qlo=limits[:,0];qhi=limits[:,1]
 # All rows, including continuous/executable joint-limit envelopes, stay exact.
 # Keep terminal zero, physical velocity caps and joint hard-limit interiors.
 low=np.array(p['x_l'],float);high=np.array(p['x_u'],float);original_low=low.copy();original_high=high.copy()
 margin=float(cfg.get('joint_position_margin',0.));changes=[]
 for k in range(nq//7):
  for j in range(7):
   qi=k*7+j;ui=nq+qi
   low[qi]=min(low[qi],qlo[j]+margin);high[qi]=max(high[qi],qhi[j]-margin)
   if not (original_low[ui]==original_high[ui]==0 and k==nq//7-1):low[ui]=-vmax[j];high[ui]=vmax[j]
 for i in range(2*nq):
  if low[i]!=original_low[i] or high[i]!=original_high[i]:changes.append(dict(index=i,kind='position_trust_box' if i<nq else 'velocity_algorithmic_box',old=[original_low[i],original_high[i]],new=[low[i],high[i]]))
 from scipy.sparse import vstack
 blocks=[];rhs=[]
 for mat,vals,sign in [(a,p['b'],1),(a,p['b'],-1),(g,p['h_u'],1),(g,p['h_l'],-1)]:
  v=np.array(vals,float);ok=np.isfinite(v)&(abs(v)<1e20);blocks.append(sign*mat[ok]);rhs.extend(sign*v[ok])
 def solve(l,u):
  return linprog(np.zeros(n),A_ub=vstack(blocks).tocsr(),b_ub=np.array(rhs),bounds=[(None if not np.isfinite(x) or x< -1e20 else x,None if not np.isfinite(y) or y>1e20 else y) for x,y in zip(l,u)],method='highs')
 before=solve(original_low,original_high);after=solve(low,high)
 # Restricted repair: hull with the fastest discrete brake, keeping the
 # original symmetric velocity caps and terminal zero. No matrix row changes.
 dt=float(abs(a[0,nq]))*2 if abs(a[0,nq])>.000001 else .1
 # A q_k - q_previous - dt/2*u_k: infer nodal interval directly.
 nodal=bool(np.count_nonzero(abs(a[7,nq:2*nq].toarray())>1e-12)>1)
 if not nodal:dt=float(abs(a[0,nq]))
 q=np.array(p['initial_q'],float);v=np.array(p['initial_velocity'],float)
 restricted_low=original_low.copy();restricted_high=original_high.copy();changes_restricted=[]
 for k in range(nq//7):
  nv=np.sign(v)*np.maximum(0.,abs(v)-.5*dt);q=q+dt*(.5*(v+nv) if nodal else nv);v=nv
  for j in range(7):
   qi=7*k+j;ui=nq+qi
   if qlo[j]+margin<=q[j]<=qhi[j]-margin:
    qr=.5*(original_high[qi]-original_low[qi]);restricted_low[qi]=max(qlo[j]+margin,min(restricted_low[qi],q[j]-qr));restricted_high[qi]=min(qhi[j]-margin,max(restricted_high[qi],q[j]+qr))
   # Probe/retry/ladder caps are nonphysical policy. Include the fastest
   # brake under the hardware cap; terminal zero remains fixed. The saved
   # asymmetric width estimates the old executable neighborhood, so this is
   # a recorded-matrix counterfactual, not reconstructed absent u_bar metadata.
   cap=0. if k==nq//7-1 and original_low[ui]==original_high[ui]==0. else vmax[j]
   if -cap<=v[j]<=cap:
    ur=0. if abs(original_high[ui]+original_low[ui])<1e-12 else .5*(original_high[ui]-original_low[ui]);restricted_low[ui]=max(-cap,min(restricted_low[ui],v[j]-ur));restricted_high[ui]=min(cap,max(restricted_high[ui],v[j]+ur))
 restricted=solve(restricted_low,restricted_high)
 if restricted.status not in (0,2):raise RuntimeError('Restricted feasibility unresolved')
 if before.status not in (0,2) or after.status not in (0,2):raise RuntimeError('Feasibility solver unresolved')
 return dict(original_feasible=before.success,without_nonphysical_boxes_feasible=after.success,artificially_infeasible=not before.success and after.success,changes=changes,
  restricted_method="brake_neighborhood_v3",restricted_brake_hull_feasible=restricted.success,restricted_dt_s=dt,restricted_nodal=nodal,
  rows_unchanged=True,auxiliary_bounds_unchanged=True,terminal_zero_preserved=True,
  scope='Counterfactual removes numerical position and velocity boxes only. All matrix rows and auxiliary bounds preserved. Source code provenance distinguishes executable-radius boxes from probe/ladder caps; this test does not deploy any widened bound.')
def run(root):
 enabled('CARE_ROUND21_OFFLINE');rows=[]
 for i in (1,2,3):
  tag='c630soldwlv3014e'+str(i)
  for f in sorted((root/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime').glob('*/qp_conflict_*.json')):
   dest=stage(root)/'qp/offline'/tag/(f.stem+'.json');r=load(dest) if dest.exists() and load(dest).get('restricted_method')=='brake_neighborhood_v3' else dict(assess(load(f)),tag=tag,source=str(f),sha256=digest(f));save(dest,r);rows.append(r)
 if len(rows)!=118:raise ValueError('Expected118 retained QPs')
 summary=dict(samples=len(rows),restricted_brake_hull_feasible=sum(r['restricted_brake_hull_feasible'] for r in rows),original_infeasible=sum(not r['original_feasible'] for r in rows),artificially_infeasible=sum(r['artificially_infeasible'] for r in rows),remaining_infeasible=sum(not r['without_nonphysical_boxes_feasible'] for r in rows),rows=rows)
 save(stage(root)/'qp/summary.json',summary);print({k:v for k,v in summary.items() if k!='rows'},flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
