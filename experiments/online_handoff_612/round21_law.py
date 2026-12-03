"""Continuously join native-audit speed cuts before using a diagnostic replay law."""
import argparse
from pathlib import Path
import numpy as np,yaml
from scipy.interpolate import PPoly
from round21_protocol import stage,W,enabled
from run_round8_regression import STUDY,load,save,digest
from round21_timing import run as audit
from round20_retime import solve,sample

def run(root,repeat,table_name='old'):
 enabled('CARE_ROUND21_OFFLINE');old=root/STUDY/'612_round20';out=stage(root)/'xa/laws'/table_name/str(repeat);out.mkdir(parents=True,exist_ok=True)
 current=old/'xr/paths'/str(repeat)/'reference.npz';history=[];status=None
 cfg=yaml.safe_load((W/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())['mpc'];velocity=np.array([cfg['joint_velocity_limits'][x] for x in ['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']])
 for iteration in range(5):
  report=audit(root,repeat,table_name,'temporal',reference_file=current,revision='law_'+table_name+'_'+str(iteration))
  if report['infeasible']:
   status='no_allowed_scale_at_recorded_map';history.append(dict(iteration=iteration,status=status,blocked_segments=len(report['infeasible'])));break
  with np.load(current) as z:r={k:z[k].copy() for k in z.files}
  corrections=[x for x in report['records'] if x['accepted']<1.]
  if not corrections:status='all_local_native_prefix_audits_pass';history.append(dict(iteration=iteration,time_s=float(r['t'][-1]),changed_segments=0));break
  curve=PPoly(r['coefficients'],r['knots']);ss=r['path_s'];caps=r['path_speed'].copy()
  for row in corrections:
   a=float(np.interp(row['reference_start_s'],r['t'],r['phase']));b=float(np.interp(row['reference_end_s'],r['t'],r['phase']));left=max(0,np.searchsorted(ss,a,'right')-1);right=min(len(ss),np.searchsorted(ss,b,'left')+1);caps[left:right]=np.minimum(caps[left:right],r['path_speed'][left:right]*row['accepted']*.999)
  caps=np.minimum.reduce([caps,np.r_[caps[0],caps[:-1]],np.r_[caps[1:],caps[-1]]]);timed=solve(curve,ss,caps,np.full(7,.5*(1-1e-4)),velocity*(1-1e-4));t=timed['time'];speed=timed['path_speed'];query=np.unique(np.round(np.r_[np.arange(0,t[-1],.01),np.arange(0,t[-1],.5),t[-1]],10));query[-1]=t[-1]
  analytic,v,a,phase=sample(curve,ss,speed,t,query);q=np.vstack([analytic[0],analytic[0]+np.cumsum(.5*(v[:-1]+v[1:])*np.diff(query)[:,None],axis=0)])
  # Same native quadratic interpolation as the tracker. Cumulative integration
  # error is bounded by the registered material levers before this law is used.
  from round18_s0 import current_table
  _,tab=current_table(root);levers=np.array([tab['links'][l]['lever_m'] for l in tab['links']]);error=float(np.max(abs(q-analytic)@levers.T))
  prior=load(old/'xr/paths'/str(repeat)/'eligibility.json')['C2_sampled_material_deviation_m']
  if error+prior>.001:raise ValueError('Joined law exceeds1mm material geometry error')
  r.update(t=query,q=q,dq=v,ddq=a,phase=phase,path_speed=speed,path_t=t,analytic_q=analytic);current=out/('reference_'+str(iteration+1)+'.npz');np.savez_compressed(current,**r)
  history.append(dict(iteration=iteration,changed_segments=len(corrections),time_s=float(t[-1]),native_material_integration_error_m=error,kinematics=timed['history']));print('Joined T1A',repeat,table_name,history[-1]['time_s'],len(corrections),flush=True)
 eligible=status=='all_local_native_prefix_audits_pass';save(out/'eligibility.json',dict(eligible=eligible,status=status or 'audit_cuts_not_converged',reference_file=str(current),reference_sha256=digest(current),history=history,table=table_name,scope='Joined continuous-kinematic donor-map law with production executable-prefix audit cuts. Finite local audit certificate; actual online native continuity, live map audit and monitor remain mandatory. Not a global optimal-time proof.'))
 return eligible
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--repeat',type=int,required=True);p.add_argument('--table',default='old',choices=['old','R1','R2']);a=p.parse_args();run(a.root,a.repeat,a.table)
