"""Measure eight real Gazebo depth images at matched poses for both render clips."""
import argparse,fcntl,json,os,threading,time,xmlrpc.client
from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET
from round11_layer_probe import Processes,default_runtime,setup_env,NAMES,JOINTS
from round11_host import snapshot,sha
from round11_depth_equivalence import image_depth
from round12_sensor_preflight import wait_for
from run_round8_regression import STUDY,load,save


def capture(root,out,near,port,world_override=None):
    rt=default_runtime(root);out.mkdir(exist_ok=True,parents=True);env=setup_env(rt,out,'hardware',port);os.environ.update(env)
    before=snapshot(out/'before.json',env,'hardware')
    if before['competing_simulators']:raise RuntimeError('Gazebo host is occupied')
    from render_sensor_urdf import render
    source=rt/'src/arm_description/urdf/Arm.urdf';robot=out/'render.urdf'
    robot.write_bytes(render(source.read_bytes(),enable_rgb=False,tof_render_near=near))
    sensors=ET.fromstring(robot.read_bytes()).findall('.//sensor[@type="depth"]')
    clip=[dict(name=s.get('name'),near_m=float(s.findtext('camera/clip/near')),cutoff_m=float(s.findtext('plugin/pointCloudCutoff')),far_m=float(s.findtext('camera/clip/far'))) for s in sensors]
    if len(clip)!=8 or any(s['near_m']!=near or s['cutoff_m']!=near or s['far_m']!=.75 for s in clip):raise RuntimeError('Eight clip settings differ')
    world=world_override or rt/'src/arm_description/worlds/maixsense_empty.world'
    save(out/'inputs.json',dict(robot_sha256=sha(robot),world_sha256=sha(world),render_near_m=near,
        private_ros_home=env['ROS_HOME']))
    mgr=Processes(out,env,rt)
    try:
        mgr.add('core',['roscore','-p',str(port)])
        def online():
            try:return xmlrpc.client.ServerProxy(env['ROS_MASTER_URI']).getPid('/depth_clip_probe')[0]==1
            except OSError:return False
        wait_for(online,15,'No private ROS master')
        mgr.add('world',['roslaunch','arm_description','gazebo_velocity_control.launch','gazebo_gui:=false','use_rviz:=false',
            'use_command_watchdog:=true','apply_initial_joint_overrides:=false','robot_urdf:='+str(robot),'world_file:='+str(world)])
        wait_for(lambda:xmlrpc.client.ServerProxy(env['ROS_MASTER_URI']).getParam('/depth_clip_probe','/use_sim_time')[2] is True,25,'No simulation clock setting')
        import rospy
        from sensor_msgs.msg import Image,JointState
        from gazebo_msgs.srv import SetModelConfiguration
        rospy.init_node('round14_depth_clip',disable_signals=True)
        images={};state=[];lock=threading.Lock()
        def image(msg,head):
            with lock:images[head]=msg
        def joints(msg):
            if tuple(msg.name)==JOINTS:
                with lock:state[:]=[msg.header.stamp.to_nsec(),np.asarray(msg.position),np.asarray(msg.velocity)]
        subscriptions=[rospy.Subscriber('/'+name+'/tof/depth_raw',Image,image,callback_args=name,queue_size=1,buff_size=2**23) for name in NAMES]
        subscriptions.append(rospy.Subscriber('/care_arm/joint_states',JointState,joints,queue_size=2))
        rospy.wait_for_service('/gazebo/set_model_configuration',timeout=50);set_q=rospy.ServiceProxy('/gazebo/set_model_configuration',SetModelConfiguration)
        wait_for(lambda:state and len(images)==8,45,'Robot and all eight depth cameras must exist before setting a pose')
        wrist=load(root/STUDY/'612_round11/a/equivalence/wrist_supplement/hardware_depth/pose_00.json')['pose']['q']
        q0=np.zeros(7);targets=[q0,np.asarray(wrist)]
        records=[]
        for number,target in enumerate(targets):
            reply=set_q('care_arm','robot_description',list(JOINTS),target.tolist())
            if not reply.success:raise RuntimeError('Gazebo configuration failed '+reply.status_message)
            wait_for(lambda:state and np.max(abs(state[1]-target))<.001,15,'Joint state did not settle at requested pose')
            time.sleep(.8);after=rospy.Time.now().to_nsec()
            wait_for(lambda:len(images)==8 and all(m.header.stamp.to_nsec()>after for m in images.values()),15,'Missing one of eight post-settle depth images')
            with lock:
                measured=state[1].copy();data=[images[n] for n in NAMES]
            depths=np.stack([image_depth(m) for m in data]);np.savez_compressed(out/f'pose{number}.npz',depth=depths,q=measured,
                stamps=np.array([m.header.stamp.to_nsec() for m in data]),target=target)
            records.append(dict(pose=number,q=measured.tolist(),target=target.tolist(),max_joint_error_rad=float(max(abs(measured-target))),
                source_stamps_ns=[m.header.stamp.to_nsec() for m in data],valid_pixels_by_head=[int(np.isfinite(d).sum()) for d in depths]))
        save(out/'capture.json',dict(render_near_m=near,software_min_m=.15,urdf_sha256=sha(robot),world_sha256=sha(world),sensors=clip,poses=records))
    finally:
        mgr.close();save(out/'cleanup.json',dict(children={name:p.returncode for name,p in mgr.children}))


def compare(out):
    report=[]
    for pose in (0,1):
        a=np.load(out/'clip015'/f'pose{pose}.npz');b=np.load(out/'clip002'/f'pose{pose}.npz')
        for head,name in enumerate(NAMES):
            x,y=a['depth'][head],b['depth'][head];fx=np.isfinite(x);fy=np.isfinite(y);both=fx&fy
            difference=np.abs(x[both]-y[both]);changed=fx^fy
            explained=changed&fy&(y<.15)
            report.append(dict(pose=pose,head=name,both_finite=int(both.sum()),fraction_le_1mm=float(np.mean(difference<=.001)) if both.any() else None,
                maximum_difference_mm=float(difference.max()*1000) if both.any() else None,changed_class_pixels=int(changed.sum()),
                changed_explained_by_new_sub15cm=int(explained.sum()),unexplained_changed_pixels=int((changed&~explained).sum()),
                measured_pose_difference_rad=float(max(abs(a['q']-b['q'])))))
    save(out/'comparison.json',dict(rows=report,passed=all((r['fraction_le_1mm'] is None or r['fraction_le_1mm']>=.999) and r['unexplained_changed_pixels']==0 for r in report)))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--near',type=float,choices=[.15,.02]);p.add_argument('--compare',action='store_true');a=p.parse_args();out=a.workspace/STUDY/'612_round14/g/depth'
    if a.compare:compare(out)
    else:
        with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX);capture(a.workspace,out/('clip015' if a.near==.15 else 'clip002'),a.near,13481)
