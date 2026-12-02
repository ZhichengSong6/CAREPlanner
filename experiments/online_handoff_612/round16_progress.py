"""Attribute measured progress to the actual signed owner, including reversals."""
import argparse, os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.spatial.transform import Rotation
from round16_evidence import A, X, Y, archive, metric, runtime, output
from run_round8_regression import load, save
from slow_motion_attribution import messages, rows
from compute_fixed_mount_mask import RobotGeometry
from unknown_distance_tracking import endpoint_transform
from unified_margin import UnifiedMargin, JOINTS
from brake_start_trials import kinematics


def analyze(root,tag):
    m,folder=metric(root,tag);lo=m['clock']['arm_clock_ns'];hi=lo+60_000_000_000
    physical=np.load(folder/(tag+'_physical.npz'))
    timeline=load(folder/'window_scores'/(tag+'.json'))['timeline']
    owners={int(t['exec_ns']):t for t in timeline['trajectories']}
    with ZipFile(archive(root,tag)) as z:
        track=sorted(((int(v.get('sample_ros_ns',at)),v) for at,v in messages(z,'tracker_summary')),key=lambda x:x[0])
        targets=list(rows(z,'ee_target_pose'))
    times=np.arange(lo,hi+1,10_000_000,dtype=np.int64)
    valid=(times>=physical['t_ns'][0])&(times<=physical['t_ns'][-1]);times=times[valid]
    q=np.stack([np.interp(times,physical['t_ns'],physical['q'][:,j]) for j in range(7)],axis=1)
    dq=np.stack([np.interp(times,physical['t_ns'],physical['dq'][:,j]) for j in range(7)],axis=1)
    robot=RobotGeometry(runtime(root,tag)/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
    links,levers=kinematics(robot)
    material_speed=np.abs(dq)@np.array([levers[link] for link in links]).T
    ee,extrinsic,_=endpoint_transform(robot);poses=robot.poses([ee],q)[ee]@extrinsic
    tt=np.array([int(r['field.header.stamp']) for r in targets]);order=np.argsort(tt);tt=tt[order]
    targetq=Rotation.from_quat([[float(targets[i]['field.pose.orientation.'+c]) for c in 'xyzw'] for i in order])
    targetp=np.array([[float(targets[i]['field.pose.position.'+c]) for c in 'xyz'] for i in order])
    ix=np.searchsorted(tt,times,side='right')-1
    if (ix<0).any():
        available=ix>=0
        times,q,dq,poses,ix,material_speed=(x[available] for x in (times,q,dq,poses,ix,material_speed))
    if len(times)<2:raise ValueError('No measured task-goal interval')
    distance=np.linalg.norm(poses[:,:3,3]-targetp[ix],axis=1)
    angle=(targetq[ix].inv()*Rotation.from_matrix(poses[:,:3,:3])).magnitude()
    trt=np.array([t for t,v in track],np.int64);trix=np.searchsorted(trt,times,side='right')-1
    good=(trix>=0)&(times-trt[np.maximum(trix,0)]<=50_000_000)
    keys=[]
    for k in range(len(times)):
        if not good[k]:keys.append((0,'unavailable_tracker','unavailable'));continue
        state=track[trix[k]][1];owner=int(state.get('execution_stamp_ns',0));trajectory=owners.get(owner,{})
        source=trajectory.get('trigger','unowned_or_unrecorded_route')
        # Preserve native trigger strings. A frozen stack cannot supply the
        # newer route object's private provenance; no category is guessed.
        keys.append((owner,source,state.get('source','unavailable')+'/'+state.get('execution_state','unavailable')))
    motion=np.max(abs(dq[:-1]),axis=1)>.01;dt=np.diff(times)/1e9
    grouped=Counter();progress=Counter();away=0.;switches=0;segments=[]
    starts=[0]+[i for i in range(1,len(times)-1) if keys[i]!=keys[i-1]]+[len(times)-1]
    for a,b in zip(starts[:-1],starts[1:]):
        owner,source,state=keys[a];mask=motion[a:b]
        grouped[source]+=float(dt[a:b][mask].sum())
        delta=np.diff(distance[a:b+1])*100
        progress[source]+=float(delta[mask].sum())
        away+=float(dt[a:b][mask & (delta>0)].sum())
        segments.append(dict(owner=owner,route_source=source,tracker=state,
              start_sim_s=(int(times[a])-lo)/1e9,end_sim_s=(int(times[b])-lo)/1e9,
              distance_before_cm=float(distance[a]*100),distance_after_cm=float(distance[b]*100),
              orientation_before_rad=float(angle[a]),orientation_after_rad=float(angle[b]),
              max_joint_speed_rad_s=float(np.abs(dq[a:b+1]).max()),
              max_material_speed_bound_mps=float(material_speed[a:b+1].max()),
              motion_s=float(dt[a:b][mask].sum()),signed_progress_cm=float(delta[mask].sum()),
              brake_or_hold=any(s in state for s in ('STOPPING','HOLD','stopping','hold'))))
        if a and keys[a][1]!=keys[a-1][1]:switches+=1
    result=dict(tag=tag,initial_distance_cm=float(distance[0]*100),final_distance_cm=float(distance[-1]*100),
                total_motion_s=float(dt[motion].sum()),motion_by_route_s=dict(grouped),
                progress_by_route_cm=dict(progress),progress_sign='negative means closer',
                away_motion_s=away,source_switches=switches,segments=segments,
                unobserved_edge_s=(int(times[0])-lo+hi-int(times[-1]))/1e9,
                private_route_provenance='Exact signed planning-request trigger, not the private route-generator provenance; unavailable provenance is not inferred for either stack',
                scope='Measured URDF FK and contemporaneous target at10ms intervals; velocity threshold0.01rad/s; no attribution across missing tracker ownership')
    save(output(root)/'pg'/(tag+'.json'),result)
    print(tag,'motion',result['total_motion_s'],'initial/final',result['initial_distance_cm'],result['final_distance_cm'],flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args()
    if os.environ.get('CARE_PROGRESS_LEDGER')!='true':raise RuntimeError('CARE_PROGRESS_LEDGER defaults off')
    save(output(a.workspace)/'pg/summary.json',dict(windows=[analyze(a.workspace,t) for t in A+Y+X]))
