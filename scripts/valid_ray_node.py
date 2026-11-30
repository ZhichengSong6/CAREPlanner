#!/usr/bin/env python3
"""Convert post-arm ToF packets to source-stamped mapping intervals."""
import copy
import hashlib
import json
import os
import threading
import time
import numpy as np
import rospy
import tf2_ros
from sensor_msgs.msg import PointCloud2, PointField
from ray_evidence import array, simulated_no_returns

FRAMES=['link2_sensor1_tof_link','link2_sensor2_tof_link',
        'link3_sensor1_tof_link','link3_sensor2_tof_link',
        'link4_sensor1_tof_link','link4_sensor2_tof_link',
        'EE_sensor1_tof_link','EE_sensor2_tof_link']

def forward_axis(q):
    return np.array([2*(q.x*q.z+q.w*q.y),2*(q.y*q.z-q.w*q.x),1-2*(q.x*q.x+q.y*q.y)])

def convert(msg, axes, *, no_return_free=False, far=.75):
    a=array(msg)
    origin=np.column_stack([a['origin_'+s] for s in 'xyz'])
    endpoint=np.column_stack([a[s] for s in 'xyz'])
    # axes are resolved for each individual source timestamp, not fused time.
    delta=endpoint-origin;length=np.linalg.norm(delta,axis=1)
    depth=np.einsum('ij,ij->i',delta,axes)
    valid=((a['hit']==1)|(a['hit']==2))&(a['sensor_id']>=0)&(a['sensor_id']<8)
    no_return = simulated_no_returns(a['sensor_id'], a['hit'], depth, far) if no_return_free else None
    if no_return_free:
        valid |= no_return
    valid &= np.isfinite(origin).all(axis=1)&np.isfinite(endpoint).all(axis=1)
    in_range = (depth>=.15)&(depth<=.75)
    if no_return_free:
        in_range |= no_return
    valid &= in_range & (length>0)
    result=a[valid].copy();shifted=origin[valid]+delta[valid]*(.15/depth[valid])[:,None]
    clipped_free=result['hit']==2
    if no_return_free:
        # Capture provenance before rewriting the self-hit flag.
        evidence = np.select((clipped_free, result['hit'] == 0), (1, 2)).astype('u1')
        clipped_free = clipped_free | (evidence == 2)
    clipped=endpoint[valid]-delta[valid]/length[valid,None]*.025
    for j,s in enumerate('xyz'):result[s][clipped_free]=clipped[clipped_free,j]
    result['hit'][clipped_free]=0
    keep=np.linalg.norm(np.column_stack([result[s] for s in 'xyz'])-shifted,axis=1)>=.05
    # Reject segments where the clipping guard crossed the near plane.
    keep &= length[valid]-.025 > .15*length[valid]/depth[valid]
    result=result[keep];shifted=shifted[keep]
    for j,s in enumerate('xyz'):result['origin_'+s]=shifted[:,j]
    output=copy.deepcopy(msg);output.height=1;output.width=len(result)
    if no_return_free:
        # Preserve every existing field offset, including unaligned source fields.
        payload = np.empty((len(result), msg.point_step + 1), dtype='u1')
        payload[:, :-1] = np.frombuffer(result.tobytes(), dtype='u1').reshape(len(result), msg.point_step)
        payload[:, -1] = evidence[keep]
        output.fields.append(PointField('evidence_kind', msg.point_step, PointField.UINT8, 1))
        output.point_step += 1
        output.data = payload.tobytes()
    else:
        output.data = result.tobytes()
    output.row_step=output.width*output.point_step
    return output

def main():
    rospy.init_node('valid_interval_ray_adapter')
    enabled = os.getenv('CARE_NO_RETURN_FREE') == 'true'
    pipeline_trace = os.getenv('CARE_MAP_PIPELINE_DIAGNOSTICS') == 'true'
    fusion = rospy.get_param('~fusion_node', '/tof_fusion_self_filter')
    far = float(rospy.get_param(fusion + '/no_return_free_max_depth', .75))
    if enabled and (not rospy.get_param('/use_sim_time', False)
                    or rospy.get_param(fusion + '/ray_no_return_intrinsics', 'legacy') != 'gazebo_square'
                    or not np.isfinite(far) or far <= .15 or far > .75):
        raise RuntimeError('No-return mapping requires the checked Gazebo fusion configuration')
    rospy.loginfo('[NO_RETURN_FREE] adapter=%s max_axial_m=%s', enabled, far)
    trace=open(rospy.get_param('~trace'),'x',buffering=1); lock=threading.Lock()
    buffer=tf2_ros.Buffer(cache_time=rospy.Duration(5)); listener=tf2_ros.TransformListener(buffer)
    pub=rospy.Publisher('/care_planner/perception/valid_interval_tof_rays',PointCloud2,queue_size=1)
    last_published_ns = 0

    def callback(msg):
        nonlocal last_published_ns
        with lock:
            stamp = msg.header.stamp.to_nsec()
            entry = dict(input_stamp_ns=stamp, input_sha256=hashlib.sha256(msg.data).hexdigest())
            if pipeline_trace:
                entry.update(received_wall_ns=time.time_ns(),received_ros_ns=rospy.Time.now().to_nsec(),
                             input_sequence=msg.header.seq)
            if not last_published_ns <= stamp <= rospy.Time.now().to_nsec() or not stamp:
                entry.update(status='rejected', reason='nonmonotone_or_invalid_ray_stamp',
                             previous_published_ray_stamp_ns=last_published_ns)
                trace.write(json.dumps(entry)+'\n')
                rospy.logwarn('[TOF_RAY_TIME] drop packet stamp=%d previous=%d', stamp, last_published_ns)
                return
            try:
                a=array(msg);axes=np.zeros((len(a),3));cache={}
                assert msg.header.frame_id=='base_link'
                assert {'source_stamp_sec','source_stamp_nsec'}<=set(a.dtype.names)
                calibrated = enabled and rospy.get_param_cached(fusion + '/no_return_ready', False)
                selected = (a['hit'] != 0) | (calibrated & (a['sensor_id'] >= 0) & (a['sensor_id'] < 8))
                # A fused packet contains only one source stamp per sensor.
                # Resolve each actual pair just once, even for all-NaN frames.
                indices = np.flatnonzero(selected)
                for i in (() if calibrated else indices):
                    sensor=int(a['sensor_id'][i]);sec=int(a['source_stamp_sec'][i]);nsec=int(a['source_stamp_nsec'][i])
                    assert 0<=sensor<8 and 0<=nsec<1000000000 and (sec or nsec)
                    key=(sensor,sec,nsec)
                    if key not in cache:
                        transform=buffer.lookup_transform('base_link',FRAMES[sensor],rospy.Time(sec,nsec),rospy.Duration(.03))
                        cache[key]=forward_axis(transform.transform.rotation)
                    axes[i]=cache[key]
                if calibrated:
                    keys = np.column_stack([a[field][indices] for field in
                                            ('sensor_id', 'source_stamp_sec', 'source_stamp_nsec')])
                    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
                    vectors = np.zeros((len(unique), 3))
                    for j, (sensor, sec, nsec) in enumerate(unique.tolist()):
                        assert 0 <= sensor < 8 and 0 <= nsec < 1000000000 and (sec or nsec)
                        transform = buffer.lookup_transform('base_link', FRAMES[sensor], rospy.Time(sec, nsec), rospy.Duration(.03))
                        vectors[j] = cache[sensor, sec, nsec] = forward_axis(transform.transform.rotation)
                    axes[indices] = vectors[inverse]
                output=convert(msg,axes,no_return_free=enabled,far=far)
                entry.update(status='published',input_points=len(a),output_points=output.width,
                    source_transforms=[dict(sensor=k[0],sec=k[1],nsec=k[2],forward_axis=v.tolist()) for k,v in cache.items()],
                    finite_self_returns=int(np.sum(a['hit']==2)), output_sha256=hashlib.sha256(output.data).hexdigest())
                pub.publish(output)
                if pipeline_trace:
                    entry.update(output_wall_ns=time.time_ns(),output_ros_ns=rospy.Time.now().to_nsec())
                last_published_ns = stamp
            except Exception as e:
                entry.update(status='rejected',reason=type(e).__name__+': '+str(e))
            trace.write(json.dumps(entry)+'\n')
    rospy.Subscriber('/care_planner/perception/task_tof_ray_observations',PointCloud2,callback,queue_size=1,buff_size=2**23)
    try:rospy.spin()
    finally:trace.close()

if __name__=='__main__':main()
