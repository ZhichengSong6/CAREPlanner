"""Positive-control replay with the donor's actual unguarded optical configuration."""
import argparse,os
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round16_evidence import X,output,runtime,archive,metric,maps
from round14_bootstrap import Model
from round14_prior_inputs import TAGS
from round16_mesh_oracle import MeshOracle
from audit_mount_envelope import replay,open_bag
from score_hard_floor import nearest_unknown
from compute_fixed_mount_mask import RobotGeometry
from brake_start_trials import kinematics,joint_limits
from ray_evidence import array,free_sample_points
from run_round8_regression import STUDY,load,save


def observe(oracle,q,mask):
    bodies,heads=oracle.frames(q);state=np.zeros(replay.N,np.uint8);no=np.zeros(replay.N,np.uint8)
    for head in heads[0]:
        localno=np.zeros(replay.N,np.uint8)
        image,_,_=oracle.map_rays(head,oracle.rays(bodies[0],head),no_return=localno)
        np.maximum(state,image,out=state);no|=localno
    occupied=state==2;free=((state==1)|(no!=0))&~occupied&~mask
    return free,occupied


def resample(t,q,lever):
    times=[int(t[0])];poses=[q[0]]
    for k in range(1,len(q)):
        delta=q[k]-poses[-1]
        span=float(np.max(abs(delta)@lever.T))
        if span<.005 and k<len(q)-1:continue
        count=max(1,int(np.ceil(span/.009)))
        oldq=poses[-1];oldt=times[-1]
        for j in range(1,count+1):
            s=j/count;times.append(round(oldt+s*(int(t[k])-oldt)));poses.append(oldq+s*delta)
    return np.array(times,np.int64),np.array(poses)


def writer_witness(root,tag,target=20646):
    found=[]
    with ZipFile(archive(root,tag)) as z:
        with open_bag(z.read('run/geometry_observations.bag')) as bag:
            for _,msg,_ in bag.read_messages(topics=['/care_planner/perception/valid_interval_tof_rays']):
                rays=array(msg)
                xyz=free_sample_points(rays,all_free=True,near_guard=False)
                ids=replay.indices(xyz)
                if target not in ids:continue
                for i,row in enumerate(rays):
                    if target not in replay.indices(free_sample_points(rays[i:i+1],all_free=True,near_guard=False)):continue
                    found.append(dict(packet_ns=msg.header.stamp.to_nsec(),row=i,sensor=int(row['sensor_id']),
                        evidence_kind=int(row['evidence_kind']) if 'evidence_kind' in rays.dtype.names else None,
                        source_ns=int(row['source_stamp_sec'])*10**9+int(row['source_stamp_nsec']),
                        ray={key:float(row[key]) for key in rays.dtype.names if key in ('x','y','z','origin_x','origin_y','origin_z','hit')}))
                    if len(found)>=3:break
                if found:break
    return found


def run(root):
    out=output(root)/'p2';out.mkdir(exist_ok=True)
    priors=np.load(root/STUDY/'612_round14/p1'/TAGS[0]/'native_priors.npz');reports=[]
    mask=np.zeros(replay.N,bool)
    for v in load(root/STUDY/'612_round2/fixed_mount_voxels.json')['voxels']:mask[np.ravel_multi_index(tuple(v['index']),replay.SHAPE)]=True
    for tag in X:
        m,folder=metric(root,tag);physical=np.load(folder/(tag+'_physical.npz'));rt=runtime(root,tag)
        oracle=MeshOracle(rt/'src/arm_description/urdf/Arm.urdf',rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf',rt/'src/arm_description/worlds/maixsense_empty.world',8)
        robot=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');links,lev=kinematics(robot)
        t,q=resample(physical['t_ns'],physical['q'],np.array([lev[l] for l in links]))
        self_clear=oracle.self_clear(q)
        known=priors['large'].copy();occupied=np.zeros(replay.N,bool)
        free,hit=observe(oracle,q[0],mask);known|=free;occupied|=hit;known&=~occupied
        first=None;checked=0;growth=[];native=maps(root,tag)
        for i,(at,pose) in enumerate(zip(t,q)):
            if not self_clear[i]:
                first=dict(ros_ns=int(at),relative_s=(int(at)-m['clock']['arm_clock_ns'])/1e9,
                    reason='actual_mesh_nonadjacent_self_collision',q=pose.tolist());break
            state=known.astype(np.uint8);state[occupied]=2
            d,cell=nearest_unknown(robot,links,pose[None],state[None],np.zeros(1,int))
            checked+=1;j=int(d.argmin())
            if d[0,j]<.005:
                idx=tuple(cell[0,j]);flat=int(np.ravel_multi_index(idx,replay.SHAPE)) if all(0<=idx[k]<replay.SHAPE[k] for k in range(3)) else None
                k=int(np.searchsorted(native['stamps'],at,side='right')-1)
                first=dict(ros_ns=int(at),relative_s=(int(at)-m['clock']['arm_clock_ns'])/1e9,
                    reason='unknown_center_below_h',link=links[j],cell=flat,grid_index=list(map(int,idx)),
                    distance_m=float(d[0,j]),q=pose.tolist(),
                    online_state=int(native['states'][k,flat]) if k>=0 and flat is not None else None,
                    p2_state=int(state[flat]) if flat is not None else None,
                    optical_target_free=bool(known[20646]));break
            free,hit=observe(oracle,pose,mask);known|=free;occupied|=hit;known&=~occupied
            if i%100==0:growth.append(dict(index=i,known=int(known.sum())))
        record=dict(tag=tag,passed=first is None,sampled_configurations=len(q),checked=checked,
            first_rejection=first,known_growth=growth,known_final=int(known.sum()),target20646_known=bool(known[20646]),
            source20646=writer_witness(root,tag),
            sensor_model=oracle.optics,near_guard=False,prior_cells=int(priors['large'].sum()),
            self_collision_scope='Actual donor visual/collision STL mesh pairs, rigid same/adjacent active-joint owners excluded, FCL BVH. Dedicated audit primitives are used for UNKNOWN distance, not as replacement self-collision meshes. No SRDF/ACM discovered; learned GCDF remains separate.',
            source_scope='Geometric oracle at resampled measured poses; exact native map only used for comparison, never injected into K. At each pose check before its next hypothetical observation.',
            stop='P2 only if any corrected positive replay still fails; no sampled closure or prior-policy conclusion')
        save(out/(tag+'.json'),record);reports.append(record);print(tag,'first',first,'20646 sources',len(record['source20646']),flush=True)
    save(out/'replay_summary.json',dict(windows=reports,passed=all(x['passed'] for x in reports),
         closure_allowed=all(x['passed'] for x in reports)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args()
    if os.environ.get('CARE_P2_DONOR_REPLAY')!='true':raise RuntimeError('CARE_P2_DONOR_REPLAY defaults off')
    run(a.workspace)
