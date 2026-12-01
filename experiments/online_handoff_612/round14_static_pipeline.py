"""Matched stationary sensor/map measurements; no task planner or motion commands."""
import argparse,fcntl,json,os,re,threading,time,xmlrpc.client
from pathlib import Path
import numpy as np,yaml
from round11_layer_probe import Processes,default_runtime,setup_env,NAMES,JOINTS
from round11_host import snapshot,sha
from round11_depth_equivalence import image_depth
from round12_sensor_preflight import wait_for
from run_round8_regression import STUDY,load,save


def run(root,out,mode,port):
    out.mkdir(exist_ok=True,parents=True);rt=default_runtime(root);w=Path(__file__).resolve().parents[2]
    corrected=mode!='strict_guard';guard=mode!='corrected_unguarded';near=.02 if guard else .15
    env=setup_env(rt,out,'hardware',port)
    env.update(CARE_NO_RETURN_FREE=str(corrected).lower(),CARE_TOF_NEAR_GUARD=str(guard).lower(),
        CARE_MAP_PIPELINE_DIAGNOSTICS='true',CARE_TRACKING_SAFETY_MARGIN='true',CARE_ANALYTIC_GROUND_APPLY='false')
    receipt=root/STUDY/('612_round14/g/near_fixture/optics_receipt.json' if guard else '612_round12/a/preflight_clutter/optics_receipt.json')
    env['CARE_NO_RETURN_OPTICS_RECEIPT']=str(receipt);os.environ.update(env)
    before=snapshot(out/'before.json',env,'hardware')
    if before['competing_simulators']:raise RuntimeError('Host is occupied')
    from render_sensor_urdf import render
    robot=out/'render.urdf';robot.write_bytes(render((rt/'src/arm_description/urdf/Arm.urdf').read_bytes(),enable_rgb=False,tof_render_near=near))
    if sha(robot)!=load(receipt)['robot_sha256']:raise RuntimeError('Measured optical receipt differs from exact loaded URDF')
    mapper=root/'.runtime_tmp/c624_build/map_guard_trace/native/confidence_map_node';fusion=root/'.runtime_tmp/c624_build/fusion_trace/native/tof_fusion_self_filter_node'
    save(out/'inputs.json',dict(mode=mode,robot_sha256=sha(robot),mapper_sha256=sha(mapper),fusion_sha256=sha(fusion),near_m=near,prior_cells=291))
    mgr=Processes(out,env,rt)
    try:
        mgr.add('core',['roscore','-p',str(port)])
        def online():
            try:return xmlrpc.client.ServerProxy(env['ROS_MASTER_URI']).getPid('/static_pipeline')[0]==1
            except OSError:return False
        wait_for(online,15,'No private ROS master')
        mgr.add('world',['roslaunch','arm_description','gazebo_velocity_control.launch','gazebo_gui:=false','use_rviz:=false','use_command_watchdog:=true',
            'apply_initial_joint_overrides:=false','robot_urdf:='+str(robot),'world_file:='+str(rt/'src/arm_description/worlds/maixsense_empty.world')])
        wait_for(lambda:xmlrpc.client.ServerProxy(env['ROS_MASTER_URI']).getParam('/static_pipeline','/use_sim_time')[2] is True,25,'No simulation time')
        import rospy,psutil
        from sensor_msgs.msg import PointCloud2,Image
        from std_srvs.srv import Trigger
        from monitor_grid_replay import states_from_grid
        rospy.init_node('round14_static_pipeline',disable_signals=True)
        config=yaml.safe_load((w/'src/care_confidence_map/config/tof_fusion_self_filter.yaml').read_text());node='/tof_fusion_self_filter'
        rospy.set_param(node,config);rospy.set_param(node+'/self_filter_urdf_file',str(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'))
        rospy.set_param(node+'/ray_no_return_intrinsics','gazebo_square')
        mgr.add('fusion',[str(fusion)])
        cfg=yaml.safe_load((root/'outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml').read_text())
        cfg['confidence_map'].update(ray_observation_topic='/care_planner/perception/valid_interval_tof_rays',
            ray_free_start_range=0.,ray_endpoint_guard_distance=.025,ray_step=.025)
        cfg['current_body_prior'].update(geometry_backend='primitive',primitive_urdf_file=str(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'))
        rospy.set_param('/confidence_map_node',cfg);mgr.add('map',['stdbuf','-oL','-eL',str(mapper)])
        rospy.set_param('/valid_interval_ray_adapter/trace',str(out/'adapter.jsonl'))
        mgr.add('adapter',['/usr/bin/python3','-B',str(w/'scripts/valid_ray_node.py')])
        grid=[];raw_count=0;forwarded=0;validated=0;arm=[None];counts={name:np.zeros(3,np.int64) for name in NAMES}
        pub=rospy.Publisher('/care_planner/perception/task_tof_ray_observations',PointCloud2,queue_size=1)
        def gate(msg):
            nonlocal raw_count,forwarded
            raw_count+=1
            if arm[0] is not None and msg.header.stamp.to_nsec()>=arm[0]:pub.publish(msg);forwarded+=1
        def valid(msg):
            nonlocal validated
            validated+=1
        def depth(msg,head):
            d=image_depth(msg);ok=np.isfinite(d);counts[head]+=np.array([d.size,int((ok&(np.nan_to_num(d,nan=1.)<.15)).sum()),int(ok.sum())])
        subs=[rospy.Subscriber('/care_planner/perception/tof_ray_observations',PointCloud2,gate,queue_size=1,buff_size=2**23),
            rospy.Subscriber('/care_planner/perception/valid_interval_tof_rays',PointCloud2,valid,queue_size=1,buff_size=2**23),
            rospy.Subscriber('/care_planner/confidence_map/tracking_evidence',PointCloud2,lambda m:grid.append((m.header.stamp.to_nsec(),states_from_grid(m))),queue_size=1,buff_size=2**23)]
        subs.extend(rospy.Subscriber('/'+head+'/tof/depth_raw',Image,depth,callback_args=head,queue_size=1,buff_size=2**23) for head in NAMES)
        rospy.wait_for_service('/care_planner/confidence_map/refresh_body_prior',timeout=45);refresh=rospy.ServiceProxy('/care_planner/confidence_map/refresh_body_prior',Trigger)
        def bootstrap():
            r=refresh();return r if r.success and 'skipped_samples=0' in r.message else None
        prior=wait_for(bootstrap,10,'Bootstrap TF incomplete');wait_for(lambda:grid and int((grid[-1][1]==1).sum())==291 and pub.get_num_connections()>0,15,'Expected exact 291 cells before arming')
        arm[0]=rospy.Time.now().to_nsec();wall_start=time.monotonic_ns();capture=[];cpu=[];prev={};next_sample=time.monotonic()
        while (rospy.Time.now().to_nsec()-arm[0])/1e9<12.:
            elapsed=(rospy.Time.now().to_nsec()-arm[0])/1e9
            for target in [.5,1.,5.]:
                if elapsed>=target and not any(x['target_s']==target for x in capture):
                    capture.append(dict(target_s=target,actual_sim_s=elapsed,grid_stamp_ns=grid[-1][0],free_cells=int((grid[-1][1]==1).sum())))
            if time.monotonic()>=next_sample:
                for name,process in mgr.children:
                    try:
                        owner=psutil.Process(process.pid);children=[owner]+owner.children(recursive=True)
                        for item in children:
                            if item.pid not in prev:prev[item.pid]=item;item.cpu_percent();continue
                            cpu.append(dict(role=name,pid=item.pid,command=item.name(),wall_ns=time.time_ns(),cpu_percent=prev[item.pid].cpu_percent()))
                    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                next_sample=time.monotonic()+1.
            time.sleep(.02)
        elapsed=(rospy.Time.now().to_nsec()-arm[0])/1e9;wall=(time.monotonic_ns()-wall_start)/1e9
        save(out/'measurement.json',dict(mode=mode,arm_ns=arm[0],elapsed_sim_s=elapsed,elapsed_wall_s=wall,rtf=elapsed/wall,
            bootstrap=prior.message,raw_callbacks=raw_count,forwarded_packets=forwarded,validated_callbacks=validated,
            free_snapshots=capture,heads={k:dict(pixels=int(v[0]),too_close_pixels=int(v[1]),finite_pixels=int(v[2])) for k,v in counts.items()},
            cpu=cpu,note='Stationary perception-only load; does not measure full planning-stack RTF.'))
    finally:
        mgr.close();save(out/'cleanup.json',dict(children={name:p.returncode for name,p in mgr.children}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--mode',required=True,choices=['corrected_unguarded','corrected_guard','strict_guard']);a=p.parse_args();out=a.workspace/STUDY/'612_round14/d/static'/a.mode
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);run(a.workspace,out,a.mode,13501)
