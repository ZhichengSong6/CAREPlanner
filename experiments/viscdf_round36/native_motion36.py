"""Exercise the original prefix/brake and clock parser with ROS messages offline."""
import ast
import copy
import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import rospy
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from common36 import OUT, ROOT, read, save, sha

SOURCE=ROOT/'.runtime_tmp/viscdf_round34/KM/tree/src/egocentric_arm_planner/scripts'
JOINTS=['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']
POSITION=np.array([[-3.14,3.14],[-2.3,2.3],[-3.14,3.14],[-2.65,2.65],[-3.14,3.14],[-3.14,3.14],[-1.2,1.2]])
ACCEL=np.array([3.,3.,4.,4.,6.,6.,6.])
RATIOS=np.array([0.,.5,1.,1.,.5,0.])


def original_methods():
    sys.path.insert(0,str(SOURCE))
    from recovery_motion import has_nodal_motion, interpolate_motion, ramp_step
    filename=SOURCE/'optimized_trajectory_continuity_node.py'
    tree=ast.parse(filename.read_text())
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='OptimizedTrajectoryContinuityNode')
    keep={'_duration','_lerp_array','_interpolate_point','_point_at_time','_position_shift_inf','_repair_prefix_with_braking_tail'}
    cls.body=[node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name in keep]
    if {node.name for node in cls.body}!=keep:
        raise RuntimeError('Original continuity method set changed')
    fake_now=rospy.Time(100)
    clock=SimpleNamespace(Duration=rospy.Duration,Time=SimpleNamespace(now=lambda:fake_now),
                          logwarn=lambda *values:None,logwarn_throttle=lambda *values:None,
                          logerr_throttle=lambda *values:None)
    namespace=dict(copy=copy,json=json,math=math,rospy=clock,has_nodal_motion=has_nodal_motion,
                   interpolate_motion=interpolate_motion,ramp_step=ramp_step,
                   JointTrajectory=JointTrajectory,JointTrajectoryPoint=JointTrajectoryPoint)
    code=ast.Module(body=[cls],type_ignores=[])
    exec(compile(code,str(filename),'exec'),namespace)
    return namespace['OptimizedTrajectoryContinuityNode'],fake_now,sha(filename)


def trajectory(start,end,stamp):
    q=start.copy()
    velocity=RATIOS[:,None]*(end-start)/(.05*RATIOS.sum())
    result=JointTrajectory(joint_names=JOINTS)
    result.header.frame_id='base_link'
    result.header.stamp=stamp
    for i,v in enumerate(velocity):
        if i:
            q=q+.025*(velocity[i-1]+v)
        result.points.append(JointTrajectoryPoint(positions=q.tolist(),velocities=v.tolist(),
                             time_from_start=rospy.Duration(0,i*50_000_000)))
    return result


def chunk(route):
    split=[]
    for a,b in zip(route[:-1],route[1:]):
        count=max(1,int(np.ceil(np.max(abs(b-a))/.03)))
        knots=np.linspace(a,b,count+1)
        split.extend(zip(knots[:-1],knots[1:]))
    return split


def run():
    node,now,native_sha=original_methods()
    os.environ['CARE_SIM_CLOCK_DEADLINES']='true'
    import candidate_admission
    from task_deadlines import simulation_deadlines
    if not simulation_deadlines():
        raise RuntimeError('Native simulated clock lease was not enabled')
    records=[]
    checker=node()
    checker.repair_motion_consistency_enabled=True
    checker.repair_execution_prefix_s=.25
    checker.repair_brake_dt_s=.05
    checker.repair_hold_s=.10
    checker.repair_brake_max_steps=20
    checker.repair_acceleration_limits=ACCEL.tolist()
    checker.recovery_velocity_limits=dict(zip(JOINTS,[1.5,1.5,1.5,1.5,2.5,2.5,2.5]))
    checker.recovery_position_limits={n:dict(lower=a,upper=b) for n,(a,b) in zip(JOINTS,POSITION)}
    checker.joint_position_margin=.01
    for file in sorted((OUT/'H2/routes').glob('*.json')):
        data=read(file)
        q=np.asarray(data['route']['route_q'])
        shapes=[('certificate',q)]
        if data['index'] in (1061,1192):
            shapes.append(('direct',q[[0,-1]]))
        for shape,path in shapes:
            segments=[]
            for i,(start,end) in enumerate(chunk(path),1):
                checker._latest_measured_stamp_ns=now.to_nsec()-1_000_000
                checker._latest_actuator_stamp_ns=checker._latest_measured_stamp_ns
                checker._latest_measured_q_by_name=dict(zip(JOINTS,start.tolist()))
                checker._latest_measured_velocity_by_name=dict.fromkeys(JOINTS,0.)
                checker._latest_actuator_velocity=dict.fromkeys(JOINTS,0.)
                raw=trajectory(start,end,now)
                output=checker._repair_prefix_with_braking_tail(raw,normal_velocity_reference=True)
                context=candidate_admission.lease_context('', 'offline36', i, 'offline36', now.to_nsec()-1,
                                                          now.to_nsec()+750_000_000)
                digest=candidate_admission.payload_sha256(raw,context)
                offer=candidate_admission.transfer_message('offer','offline36',i,'offline36',raw,
                                                           digest,.75,context)
                _,issued,deadline=candidate_admission.read_candidate_lease(offer)
                clock_ok=(issued<=now.to_nsec()<deadline)
                end_error=(float(max(abs(np.asarray(output.points[-1].positions)-end)))
                           if output is not None else None)
                endpoint_margin=np.minimum(np.minimum(start,end)-POSITION[:,0],
                                           POSITION[:,1]-np.maximum(start,end))-.01
                minimum_joint=int(endpoint_margin.argmin())
                segments.append(dict(segment=i, retiming_ok=output is not None,
                                     reason=checker._last_prefix_build_reason,
                                     exact_serialized_start_ns=now.to_nsec(), constructed_end_error_rad=end_error,
                                     native_position_margin_joint=JOINTS[minimum_joint],
                                     native_position_margin_rad=float(endpoint_margin[minimum_joint]),
                                     nodal_motion=bool(checker._last_normal_nodal_motion),
                                     generated_lease_format_pass=clock_ok,
                                     live_clock_receipt=None))
            records.append(dict(layout=data['index'],kind=shape,segments=segments,path_sha256=sha(file)))
    save(OUT/'H2/native_motion_fixture.json',dict(rows=records,continuity_source_sha256=native_sha,
          scope='Original prefix/brake/hold method with real ROS messages and synthetic zero-velocity state. Native serialized lease parser and controlled-clock ordering. Live selector/VBC RPC and actual transport are outside this fixture.'))
    print('H2_NATIVE_FIXTURE',sum(len(r['segments']) for r in records),flush=True)


if __name__=='__main__':
    run()
