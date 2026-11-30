"""Compare route hint cells with actual native free writes for recorded packets."""
import argparse,fcntl,os,time,xmlrpc.client
from pathlib import Path
import numpy as np
import yaml
from round11_layer_probe import Processes,default_runtime,setup_env
from round12_sensor_preflight import wait_for
from round11_host import save,sha
from run_round8_regression import STUDY
from ray_evidence import array,free_sample_points
from monitor_grid_replay import states_from_grid


def cells(points):
    points=np.asarray(points)
    if not len(points):return set()
    xyz=(points-[-.95,-.95,0.])/.05
    # C++ llround rounds halfway away from zero.
    xyz=(np.sign(xyz)*np.floor(np.abs(xyz)+.5)).astype(int)
    xyz=xyz[((xyz>=0)&(xyz<[38,38,23])).all(axis=1)]
    return set(((xyz[:,0]*38+xyz[:,1])*23+xyz[:,2]).tolist())


def run(root,out,native,bags):
    rt=default_runtime(root);env=setup_env(rt,out,'hardware',13379)
    env.update(CARE_NO_RETURN_FREE='true',CARE_TOF_NEAR_GUARD='false',
        CARE_TRACKING_SAFETY_MARGIN='true',CARE_SIM_CLOCK_DEADLINES='true',
        CARE_ANALYTIC_GROUND_APPLY='false')
    os.environ.update(env);save(out/'inputs.json',dict(native=str(native),bags=[str(p) for p in bags]));mgr=Processes(out,env,rt)
    try:
        mgr.add('core',['roscore','-p','13379'])
        def online():
            try:return xmlrpc.client.ServerProxy(env['ROS_MASTER_URI']).getPid('/hint_replay')[0]==1
            except OSError:return False
        wait_for(online,15,'No isolated replay master')
        import rospy,rosbag,tf2_ros
        from sensor_msgs.msg import PointCloud2
        from rosgraph_msgs.msg import Clock
        from geometry_msgs.msg import TransformStamped
        rospy.set_param('/use_sim_time',True)
        rospy.init_node('round13_native_hint_replay',disable_signals=True)
        from round11_layer_probe import NAMES
        broadcaster=tf2_ros.StaticTransformBroadcaster();transforms=[]
        for name in NAMES:
            transform=TransformStamped();transform.header.frame_id='base_link';transform.child_frame_id=name+'_tof_link'
            transform.transform.rotation.w=1.;transforms.append(transform)
        broadcaster.sendTransform(transforms)
        config=yaml.safe_load((root/'outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml').read_text())
        config['confidence_map']['ray_observation_topic']='/probe/valid'
        config['current_body_prior']['enabled']=False
        config['current_body_prior'].update(geometry_backend='primitive',primitive_urdf_file=str(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'))
        rospy.set_param('/hint_map',config)
        grids=[]
        sub=rospy.Subscriber('/probe/grid',PointCloud2,lambda msg:grids.append((msg.header.stamp.to_nsec(),states_from_grid(msg))),queue_size=10,buff_size=2**23)
        mgr.add('map',[str(native),'__name:=hint_map','/care_planner/confidence_map/tracking_evidence:=/probe/grid'])
        clock=rospy.Publisher('/clock',Clock,queue_size=2,latch=True)
        packet=rospy.Publisher('/probe/valid',PointCloud2,queue_size=1)
        wait_for(lambda:packet.get_num_connections()>0,15,'Native mapper not subscribed')
        predicted_free=set();occupied=set();result=[]
        for bag in bags:
            with rosbag.Bag(str(bag)) as recording:
                msg=next(recording.read_messages(topics=['/validated'])).message
            values=array(msg)
            points=free_sample_points(values,all_free=True)
            predicted_free.update(cells(points))
            hits=values['hit']!=0
            occupied.update(cells(np.column_stack([values[s][hits] for s in 'xyz'])))
            expected=predicted_free-occupied
            t=msg.header.stamp+rospy.Duration(.1)
            clock.publish(Clock(clock=t));time.sleep(.12)
            packet.publish(msg);time.sleep(.15)
            t=t+rospy.Duration(.06);clock.publish(Clock(clock=t))
            wait_for(lambda:grids and grids[-1][0]>=t.to_nsec(),6,'Native mapper grid unavailable')
            actual=set(np.flatnonzero(grids[-1][1]==1).tolist())
            result.append(dict(bag=str(bag),sha256=sha(bag),rays=msg.width,
                expected_free=len(expected),native_free=len(actual),
                missing_hint_count=len(actual-expected),excess_hint_count=len(expected-actual),
                missing_hint_ids=sorted(actual-expected)[:100],excess_hint_ids=sorted(expected-actual)[:100],matched=actual==expected))
        save(out/'hint_native_replay.json',dict(binary_sha256=sha(native),results=result,
            all_matched=bool(result) and all(r['matched'] for r in result),
            scope='C sampling before G; native occupied precedence; no bootstrap prior'))
    finally:
        mgr.close();save(out/'cleanup.json',dict(children={name:p.returncode for name,p in mgr.children}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('workspace',type=Path);p.add_argument('output',type=Path);p.add_argument('native',type=Path);p.add_argument('bags',nargs='+',type=Path)
    a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);run(a.workspace,a.output,a.native,a.bags)
