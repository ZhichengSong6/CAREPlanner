"""Native per-packet replay of historical ToF evidence, with bootstrap disabled."""
import argparse,fcntl,json,os,re,time,xmlrpc.client
from pathlib import Path
import numpy as np,yaml
from round11_layer_probe import Processes,default_runtime,setup_env,NAMES
from round12_sensor_preflight import wait_for
from run_round8_regression import STUDY,load,save
from round11_host import sha


def run(root,directory,binary,port):
    load(directory/'inputs.json')
    rt=default_runtime(root);env=setup_env(rt,directory,'hardware',port)
    env.update(CARE_NO_RETURN_FREE='true',CARE_TOF_NEAR_GUARD='false',CARE_PRIOR_DEPENDENCY_TRACE='true',
        CARE_MAP_PIPELINE_DIAGNOSTICS='true',CARE_SIM_CLOCK_DEADLINES='true',CARE_ANALYTIC_GROUND_APPLY='false')
    os.environ.update(env);mgr=Processes(directory,env,rt)
    try:
        mgr.add('core',['roscore','-p',str(port)])
        def online():
            try:return xmlrpc.client.ServerProxy(env['ROS_MASTER_URI']).getPid('/prior_replay')[0]==1
            except OSError:return False
        wait_for(online,15,'Missing private replay master')
        import rospy,rosbag,tf2_ros
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import PointCloud2
        from geometry_msgs.msg import TransformStamped
        rospy.set_param('/use_sim_time',True);rospy.init_node('round14_prior_replay',disable_signals=True)
        broadcaster=tf2_ros.StaticTransformBroadcaster();transforms=[]
        for name in NAMES:
            t=TransformStamped();t.header.frame_id='base_link';t.child_frame_id=name+'_tof_link';t.transform.rotation.w=1.;transforms.append(t)
        broadcaster.sendTransform(transforms)
        config=yaml.safe_load((root/'outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml').read_text())
        config['confidence_map']['ray_observation_topic']='/replay/valid';config['current_body_prior']['enabled']=False
        config['current_body_prior'].update(geometry_backend='primitive',primitive_urdf_file=str(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'))
        rospy.set_param('/confidence_map_node',config)
        mgr.add('map',['stdbuf','-oL','-eL',str(binary)])
        clock=rospy.Publisher('/clock',Clock,queue_size=2,latch=True);pub=rospy.Publisher('/replay/valid',PointCloud2,queue_size=1)
        wait_for(lambda:pub.get_num_connections()>0 and clock.get_num_connections()>0,20,'No native replay connections')
        count=0
        with (directory/'map.log').open() as log,rosbag.Bag(str(directory/'validated.bag')) as bag:
            for _,packet,_ in bag.read_messages(topics=['/care_planner/perception/valid_interval_tof_rays']):
                clock.publish(Clock(clock=packet.header.stamp+rospy.Duration(.002)))
                time.sleep(.008);pub.publish(packet)
                until=time.monotonic()+5.
                while True:
                    line=log.readline()
                    if '[MAP_PIPELINE] stage=ray_write ' in line and ('source_ns='+str(packet.header.stamp.to_nsec())+' ') in line:break
                    if time.monotonic()>until:raise RuntimeError('Native packet ack missing at '+str(count))
                    if not line:time.sleep(.001)
                count+=1
                if count%200==0:print(directory.name,count,flush=True)
        save(directory/'replay_receipt.json',dict(packets=count,binary_sha256=sha(binary),bootstrap_enabled=False,
            original_near_guard=False,all_packets_acknowledged=True))
    finally:
        mgr.close();save(directory/'replay_cleanup.json',dict(children={name:p.returncode for name,p in mgr.children}))
    first_main=np.zeros(33212,dtype=np.int64);first_strict=first_main.copy();events=0
    for line in (directory/'map.log').read_text().splitlines():
        if '[PRIOR_FIRST_FREE]' not in line:continue
        fields=dict(re.findall(r'(source_ns|main|strict)=([^ ]*)',line.split('[PRIOR_FIRST_FREE]',1)[1].strip()));stamp=int(fields['source_ns'])
        for name,values in [('main',first_main),('strict',first_strict)]:
            ids=[int(x) for x in fields.get(name,'').split(',') if x];values[ids]=stamp
        events+=1
    np.savez_compressed(directory/'sensor_first_write.npz',main_ns=first_main,strict_ns=first_strict)
    receipt=load(directory/'replay_receipt.json');receipt.update(trace_packets=events,main_written=int((first_main>0).sum()),strict_written=int((first_strict>0).sum()))
    save(directory/'replay_receipt.json',receipt);print(receipt,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('tag');p.add_argument('--port',type=int,default=13441);args=p.parse_args()
    directory=args.workspace/STUDY/'612_round14/p1'/args.tag
    with (args.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        run(args.workspace,directory,args.workspace/'.runtime_tmp/c624_build/native_source/native/confidence_map_node',args.port)
