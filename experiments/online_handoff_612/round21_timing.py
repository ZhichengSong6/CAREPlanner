"""Audit-aligned conservative fixed-path schedule using production executable construction.
Segment times are feasible local choices, not a proof of globally optimal time.
"""
import argparse,json,subprocess,os,copy
from pathlib import Path
from unittest.mock import patch
import numpy as np
import rospy
from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint
from optimized_trajectory_continuity_node import OptimizedTrajectoryContinuityNode as Continuity
from round21_protocol import stage,W,enabled
from run_round8_regression import STUDY,load,save,digest
from round18_s0 import current_table
from round20_fixed_reference import Reference
from brake_start_trials import MODEL

JOINTS=['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']
def executable(t,q,v,scale=1.):
 node=Continuity.__new__(Continuity);now=rospy.Time.from_sec(1.)
 node.repair_acceleration_limits=[.5]*7;node.repair_brake_dt_s=.02;node.repair_brake_max_steps=2000;node.repair_hold_s=.1;node.repair_motion_consistency_enabled=True
 node._latest_measured_stamp_ns=now.to_nsec();node._latest_actuator_stamp_ns=now.to_nsec();node._latest_measured_q_by_name=dict(zip(JOINTS,q[0]));node._latest_measured_velocity_by_name=dict(zip(JOINTS,v[0]*scale));node._latest_actuator_velocity=dict(zip(JOINTS,v[0]*scale))
 candidate=JointTrajectory();candidate.joint_names=JOINTS
 for at,qq,vv in zip(t,q,v):candidate.points.append(JointTrajectoryPoint(positions=qq.tolist(),velocities=(vv*scale).tolist(),time_from_start=rospy.Duration.from_sec(float(at)/scale)))
 with patch.object(rospy.Time,'now',return_value=now):result=node._repair_prefix_with_braking_tail(candidate,float(t[-1])/scale,True,normal_velocity_reference=True)
 if result is None:raise ValueError(node._last_prefix_build_reason)
 return [dict(t=p.time_from_start.to_sec(),q=list(p.positions),v=list(p.velocities)) for p in result.points]

def run(root,repeat,table_name,map_kind,reference_file=None,revision=None):
 enabled('CARE_ROUND21_OFFLINE');oldpath,_=current_table(root);old=root/STUDY/'612_round20';out=stage(root)/'xa/timing'/str(repeat);out.mkdir(parents=True,exist_ok=True);dest=out/(table_name+'_'+map_kind+('' if revision is None else '_'+str(revision))+'.json')
 if dest.exists():return load(dest)
 table_path={'old':oldpath,'R1':W/'src/care_confidence_map/config/brake_start_envelope_r1.json','R2':old/'r2/brake_start_envelope.json'}[table_name]
 donor='c629exg014e'+str(repeat);reference_file=old/'xr/paths'/str(repeat)/'reference.npz' if reference_file is None else Path(reference_file);ref=Reference(reference_file)
 with np.load(reference_file) as z:phase=z['phase'].copy();rt=z['t'].copy()
 with np.load(old/'time'/donor/'smooth.npz') as z:start_ns=int(z['ns'][0])
 with np.load(root/STUDY/'612_round19/cache'/(donor+'_grids.npz')) as z:maps={k:z[k].copy() for k in z.files}
 env=dict(os.environ,CARE_TRACKING_ENVELOPE_FILE=str(root/'.runtime_tmp/c630soldxr014e1/baseline/fixed/runtime/tracking_envelope.json'))
 proc=subprocess.Popen([str(stage(root)/'xa/native/audit'),str(W/'src/arm_description/urdf/Arm.urdf'),str(W/MODEL),str(table_path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
 records=[];total=0.;infeasible=[];grid=out/'active_grid.u8';base_t=0.
 while base_t<ref.end-1e-9:
  t,q,v,end=ref.segment(base_t);end=min(base_t+.5,ref.end);phase_start=float(np.interp(base_t,rt,phase));stamp=start_ns+round(phase_start*1e9);ix=len(maps['stamps'])-1 if map_kind=='terminal' else int(np.searchsorted(maps['stamps'],stamp,'right')-1)
  if ix<0:raise ValueError('No donor snapshot at fixed path phase')
  maps['states'][ix].astype('u1').tofile(grid);trials=[];accepted=None
  for scale in (1.,.8,.6,.4,.3,.2,.1,.05):
   knots=executable(t,q,v,scale);msg=dict(grid=str(grid),knots=knots,measured_check=True,measured_q=q[0].tolist(),measured_v=(v[0]*scale).tolist())
   proc.stdin.write(json.dumps(msg)+'\n');proc.stdin.flush();raw=proc.stdout.readline()
   if not raw:raise RuntimeError('Production auditor stopped')
   answer=json.loads(raw);trials.append(dict(coefficient=scale,**answer))
   if answer['pass']:accepted=scale;break
  row=dict(reference_start_s=base_t,reference_end_s=end,source_map_stamp_ns=int(maps['stamps'][ix]),source_map_version=int(maps['source_versions'][ix]),accepted=accepted,trials=trials)
  if accepted:row['duration_s']=(end-base_t)/accepted;total+=row['duration_s']
  else:infeasible.append(row)
  records.append(row);base_t=end
  if len(records)%20==0:print('T1A',repeat,table_name,map_kind,len(records),'blocked',len(infeasible),flush=True)
 proc.stdin.close();proc.wait()
 result=dict(path=donor,table=table_name,map=map_kind,table_sha256=digest(table_path),strict_status='feasible_at_segment_audits' if not infeasible else 'infeasible',time_s=total if not infeasible else None,feasible_segments_time_s=total,segments=len(records),infeasible=infeasible,records=records,
  reference_file=str(reference_file),reference_sha256=digest(reference_file),production_constructor='OptimizedTrajectoryContinuityNode._repair_prefix_with_braking_tail',production_auditor='auditUnifiedReference and measured stopping test',scope='Independent local executable segment audit; fixed measured path and recorded donor maps. Source speed is scaled local time law. A complete join/ramp-aware global optimum is not claimed; no online authority. The actual replay performs native continuity again with measured state.',aging='Donor map at path phase, not recomputed for longer execution time; timing beyond60s does not include extra aging.')
 save(dest,result);print('T1A done',repeat,table_name,map_kind,result['strict_status'],total,flush=True);return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--repeat',type=int,required=True);p.add_argument('--table',choices=['old','R1','R2'],required=True);p.add_argument('--map',choices=['temporal','terminal'],required=True);a=p.parse_args();run(a.root,a.repeat,a.table,a.map)
