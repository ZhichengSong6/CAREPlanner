"""Prospective near-zero source / accelerating-latency adversarial brake trials."""
import argparse,copy,fcntl,os
from pathlib import Path
import numpy as np
from round20_protocol import W,stage,enroll,enabled,gazebo_gate
from run_round8_regression import STUDY,load,save,immutable
from brake_start_envelope import geometry
from brake_start_trials import MODEL,kinematics,joint_limits,pose_floor

def design(root,cohort="adversarial",seed=6302001,count=70,index_offset=0):
    out=enroll(root)/'rt';dest=out/cohort/'design.json'
    if dest.exists():return load(dest)
    g,solids=geometry(W/MODEL);links,levers=kinematics(g);lim=joint_limits(g);rng=np.random.default_rng(seed)
    template=load(root/STUDY/'612_round19/r1/main/design.json');rows=[]
    for local_index in range(count):
        i=index_offset+local_index
        link=links[i%7];points=np.concatenate([x[0] for x in solids[link]])
        for attempt in range(20000):
            q=rng.uniform(lim[:,0]+.15,lim[:,1]-.15)
            if abs(q).max()>=np.pi-.01:continue
            pose=g.poses([link],q[None])[link][0];world=points@pose[:3,:3].T+pose[:3,3]
            j=int(np.linalg.norm(world,axis=1).argmax());p=points[j];radial=world[j]/max(np.linalg.norm(world[j]),1e-10)
            jac=[]
            for axis in range(7):
                changed=q.copy();changed[axis]+=1e-5;T=g.poses([link],changed[None])[link][0]
                jac.append(float(((T[:3,:3]@p+T[:3,3])-world[j])@radial)/1e-5)
            direction=np.sign(jac);direction[np.array(levers[link])==0]=0
            if not abs(direction).any():continue
            row=dict(index=i,kind='early_stop',pose=i,split='adversarial_not_fit',requested_tier=0,
                requested_peak_rad_s=.25,peak_rad_s=.25,direction=direction.tolist(),q_initial=q.tolist(),
                acceleration=.5,plateau_s=.12,planned_trigger_phase_s=.12,initial_hold_s=.08,
                feasible_direction_limit_rad_s=.25,adjusted_to_physical_range=False,target_link=link,
                source_speed_upper_mps=.01,source_age_window_s=.05,
                outward_definition='Farthest primitive sample from base origin; each ancestor joint sign maximizes instantaneous outward acceleration projection',
                outward_material_point_local_m=p.tolist(),outward_acceleration_projection=.5*float(np.abs(jac).sum()))
            endpoint=q+(.25/.5+.12)*.25*direction
            if np.any(endpoint<lim[:,0]+.1) or np.any(endpoint>lim[:,1]-.1):continue
            if pose_floor(g,row)<.012:continue
            break
        else:raise RuntimeError('No safe outward stimulus')
        rows.append(row)
    d=dict(template,rows=rows,poses=[dict(q=r['q_initial']) for r in rows],seed=seed,cohort=cohort,
        near_zero_source_not_trigger=True,source_phase_selection='Audit all legal source phases within50ms; choose maximum material excursion among source speeds<=.01, and report trigger speed separately',
        use_for_fit=False,diagnostic_only=True,reference_acceleration_rad_s2=.5)
    immutable(dest,d);return d

def collect(root,limit=None):
    enabled('CARE_ROUND20_CALIBRATION');os.environ['CARE_CALIBRATION_SOURCE_ADVERSARY']='true'
    out=enroll(root)/'rt';d=design(root);todo=[r['index'] for r in d['rows'] if not (out/'adversarial/trials'/('%04d.json'%r['index'])).exists()]
    if limit:todo=todo[:limit]
    if not todo:return
    gazebo_gate(root,2_000_000_000,calibration=True)
    os.environ.update(CARE_DIAGNOSTIC_RUN='true',CARE_CALIBRATION_TRACKER_FILE=str(root/'.runtime_tmp/c628_build/F18H/native/trajectory_execution_manager_node'),
        CARE_CALIBRATION_UNWRAP_RESET='true',CARE_CALIBRATION_CONTACT_STOP_FILE=str(stage(root)/'calibration_stop.json'))
    for flag in ('CARE_UNIFIED_MARGIN','CARE_DIAG_FROZEN_ACCEL','CARE_LIVENESS_FIX'):os.environ.pop(flag,None)
    from calibrate_brake_and_start import private_launch
    with (root/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);private_launch(root,out,d,todo,'adversarial',1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['design','collect']);p.add_argument('workspace',type=Path);p.add_argument('--limit',type=int);a=p.parse_args()
    os.environ['CARE_CALIBRATION_SOURCE_ADVERSARY']='true'
    collect(a.workspace,a.limit) if a.action=='collect' else design(a.workspace)
