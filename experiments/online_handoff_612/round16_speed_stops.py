"""Prospective, speed-targeted standalone stops; never update a deployed margin table."""
import argparse,fcntl,os
from pathlib import Path
import numpy as np
from brake_start_trials import design,historical_poses,kinematics,joint_limits,pose_floor,MODEL
from compute_fixed_mount_mask import RobotGeometry
from run_round8_regression import STUDY,load,immutable,save,digest
from project_storage_budget import record

SPEEDS=(.05,.1,.2,.3)

def enroll(root,setting):
 w=Path(__file__).resolve().parents[2];out=root/STUDY/'612_round16/sv/speed_stops'/setting;path=out/'main/design.json'
 if path.exists():return out,load(path)
 robot=RobotGeometry(w/MODEL);links,levers=kinematics(robot);poses=historical_poses(root);limits=joint_limits(robot)
 accel=.47 if setting=='slow' else 3.;plateau=.30;rng=np.random.default_rng(6261701 if setting=='slow' else 6261702)
 d=design(root,w,path,per_kind=5,seed=6261701 if setting=='slow' else 6261702);rows=[]
 for repeat in range(12):
  for li,link in enumerate(links):
   for tier,target in enumerate(SPEEDS):
    selected=None
    for attempt in range(500):
     pose_id=(repeat*7+li*13+tier*3+attempt)%len(poses);q=np.array(poses[pose_id]['q'])
     direction=rng.normal(size=7);direction[np.asarray(levers[link])==0]=0.;direction/=max(abs(direction))
     peak=target/(abs(direction)@levers[link])
     if peak>2.:continue
     travel=(peak/accel+plateau)*peak*direction
     start_lower=np.maximum(limits[:,0]+.10,limits[:,0]+.10-travel)
     start_upper=np.minimum(limits[:,1]-.10,limits[:,1]-.10-travel)
     if np.any(start_lower>start_upper):continue
     adjusted=np.clip(q,start_lower,start_upper);adjustment=adjusted-q;q=adjusted
     row=dict(index=len(rows),kind='cruise_stop',pose=pose_id,requested_tier=tier,
       requested_peak_rad_s=float(peak),peak_rad_s=float(peak),direction=direction.tolist(),q_initial=q.tolist(),
       acceleration=accel,plateau_s=plateau,planned_trigger_phase_s=float(peak/accel+.18),
       feasible_direction_limit_rad_s=float(peak),adjusted_to_physical_range=False,split='external',
       target_link=link,target_speed_mps=target,target_repetition=repeat+1,
       ground_direction_attempts=attempt+1,initial_pose_adjustment_rad=adjustment.tolist())
     end=q+(peak/accel+plateau)*peak*direction
     if np.any(end<limits[:,0]+.10) or np.any(end>limits[:,1]-.10):continue
     if pose_floor(robot,row)<=.004:continue
     selected=row;break
    if selected is None:raise RuntimeError('No hardware/range/ground-valid reference for '+link+' speed '+str(target))
    rows.append(selected)
 d.update(rows=rows,cohort='main',poses=poses,control_acceleration_limit_rad_s2=.5 if setting=='slow' else 6.,
      speed_test_setting=setting,diagnostic_only=True,diagnostic_normalize_native_preemption=True,
      target_speed_definition='Same conservative measured joint-velocity lever norm as unified_margin, not endpoint speed',
      reporting_bands='[0.9v,1.1v], 12 planned stops per link/target; censored or off-band trials are reported, never relabelled as covered',
      refit_or_deploy=False)
 if setting=='fast':
  cfg=root/STUDY/'612_round16/r/frozen_tracking.yaml';d.update(diagnostic_tracking_config=str(cfg),diagnostic_tracking_config_sha256=digest(cfg))
 immutable(path,d);return out,d

def collect(root,setting,limit):
 out,d=enroll(root,setting);record(root,reserve=1_000_000_000,label='speed_stops_before_'+setting)
 from calibrate_brake_and_start import private_launch
 todo=[r['index'] for r in d['rows'] if not (out/'main/trials'/('%04d.json'%r['index'])).exists()]
 if limit:todo=todo[:limit]
 if not todo:return
 native=load(root/STUDY/'612_round16/c/native_resume.json');tracker=native['binaries']['devel/lib/egocentric_arm_planner/trajectory_execution_manager_node']['file']
 os.environ.update(CARE_DIAGNOSTIC_RUN='true',CARE_DIAG_FROZEN_ACCEL='true',CARE_CALIBRATION_TRACKER_FILE=tracker)
 with (root/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (root/STUDY/'612_round16/online_stop.json').exists():raise RuntimeError('Global online stop active')
  private_launch(root,out,d,todo,'main',1)
 record(root,label='speed_stops_after_'+setting)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['enroll','collect']);p.add_argument('workspace',type=Path);p.add_argument('--setting',choices=['slow','fast'],required=True);p.add_argument('--limit',type=int);a=p.parse_args()
 if a.action=='enroll':enroll(a.workspace,a.setting)
 else:collect(a.workspace,a.setting,a.limit)
