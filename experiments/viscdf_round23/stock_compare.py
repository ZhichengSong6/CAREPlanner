"""Matched B3 stimulus on stock controller, section2.5 evidence ONLY.

These direct-tracker trials are deliberately NOT B4 calibration. No archived
612 policy or helper is imported. Actual stock plugin/params are checked live.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from xmlrpc.client import ServerProxy
import numpy as np
from common import ROOT, WORKTREE, F0_SOURCE, OLD, OUT, TMP, JOINTS, SWITCHES, sha, save
from exclusive_compute import allocation
from start_gate import check

PHYSICS=np.dtype([('ns','<i8'),('state','<f8',(28,)),('contacts','<u4')],align=False)
assert PHYSICS.itemsize==236

def port():
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));return sock.getsockname()[1]

def prepare(folder):
    import yaml
    if folder.exists():raise RuntimeError('Fresh comparison enrollment required')
    folder.mkdir(parents=True)
    design=json.loads((OLD/'B3/validation2/design.json').read_text())
    # Three observed stimulus scales, selected before new physical exposure.
    rows=design['rows'];chosen=[]
    for target in (.05,.5,2.15):
        eligible=[r for r in rows if r['target_link']=='wrist_link3' and (OLD/'B3/validation2/trials'/('%04d.json'%r['index'])).exists()]
        r=min(eligible,key=lambda r:abs(r['target_speed_mps']-target));chosen.append(r)
    if len({r['index'] for r in chosen})!=3:raise RuntimeError('Duplicate selected comparison')
    stimuli=[]
    for r in chosen:
        path=OLD/'B3/validation2/trials'/('%04d.json'%r['index']);record=json.loads(path.read_text())
        feature=OLD/'B3/features/B3_validation2'/('%04d.json'%r['index'])
        stimuli.append(dict(design=r,old_record=record,old_record_sha256=sha(path),
            old_feature=json.loads(feature.read_text()),old_feature_sha256=sha(feature)))
    save(folder/'stimuli.json',dict(purpose='B3 binding evidence only; NOT B4 calibration',
        cohort='validation2',rows=stimuli))
    tree=ET.parse(F0_SOURCE/'src/arm_description/urdf/Arm.urdf');removed=[]
    for parent in tree.iter():
        for child in list(parent):
            if child.tag=='sensor':removed.append(child.get('name'));parent.remove(child)
    # Removing rendering sensors changes no joints, inertial or collision data.
    source=WORKTREE/'experiments/viscdf_round22/brake_start_physics.cpp'
    import shlex
    library=TMP/'libstock_compare_physics.so'
    if not library.exists():
        options=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','gazebo'],text=True))
        subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC',str(source),'-o',str(library),*options],check=True)
    gazebo=ET.SubElement(tree.getroot(),'gazebo');plugin=ET.SubElement(gazebo,'plugin',dict(name='round23_readonly_trace',filename=str(library)))
    ET.SubElement(plugin,'trace_file').text=str(folder/'physics.bin')
    tree.write(folder/'physics.urdf')
    package=F0_SOURCE/'src/arm_description'
    launch=(package/'launch/gazebo_velocity_control.launch').read_text().replace('$(find arm_description)',str(package))
    child=(package/'launch/load_robot_description.launch').read_text().replace('$(find arm_description)',str(package))
    (folder/'load_robot_description.launch').write_text(child)
    launch=launch.replace(str(package/'launch/load_robot_description.launch'),str(folder/'load_robot_description.launch'))
    (folder/'gazebo.launch').write_text(launch)
    cfg=yaml.safe_load((F0_SOURCE/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())
    cfg['execution'].update(input_trajectory='/care_planner/execution/committed_trajectory',
        output_velocity_command='/care_planner/execution/tracker_velocity_desired',
        limiter_output_command='/care_arm/arm_group_velocity_controller/command',
        hold_initial_zero_pose=False,primitive_tracking_guard=True,
        primitive_urdf_file=str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'))
    save(folder/'configuration.json',dict(tracker=cfg,limiter=dict(rate=100.,joint_names=JOINTS,mpc=cfg['mpc'],
        input_topic='/care_planner/execution/tracker_velocity_desired',
        output_topic='/care_arm/arm_group_velocity_controller/command',
        stamped_output_topic='/care_arm/arm_group_velocity_controller/command_stamped',
        summary_topic='/care_planner/execution/rate_limiter_summary',input_timeout=.1),
        removed_render_sensors=removed,physics_source_sha256=sha(source),physics_library_sha256=sha(library)))

class Samples:
    def __init__(self,folder):
        import rospy
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String,Float64MultiArray
        self.folder=folder;self.lock=threading.RLock();self.latest={};self.rows={};self.tracker={}
        self.collect=False
        def state(msg):
            row=[msg.header.stamp.to_nsec(),*msg.position,*msg.velocity]
            with self.lock:
                self.latest['joint']=row
                if self.collect:self.rows.setdefault('joint',[]).append(row)
        def summary(msg):
            fields=dict(part.split('=',1) for part in msg.data.split() if '=' in part)
            with self.lock:self.tracker=fields
        def command(msg):
            row=[rospy.Time.now().to_nsec(),*msg.data]
            with self.lock:
                self.latest['command']=row
                if self.collect:self.rows.setdefault('command',[]).append(row)
        self.subs=[rospy.Subscriber('/care_arm/joint_states',JointState,state,queue_size=100),
            rospy.Subscriber('/care_planner/execution/tracker_summary',String,summary,queue_size=100),
            rospy.Subscriber('/care_arm/arm_group_velocity_controller/command',Float64MultiArray,command,queue_size=100)]
    def contact_check(self):
        path=self.folder/'physics.bin'
        if path.exists() and path.stat().st_size>=PHYSICS.itemsize:
            n=path.stat().st_size//PHYSICS.itemsize
            data=np.memmap(path,dtype=PHYSICS,mode='r',shape=(n,))
            bad=np.flatnonzero(data['contacts'])
            if len(bad):
                save(self.folder/'contact_stop.json',dict(first_ns=int(data['ns'][bad[0]]),calibration_only=True))
                raise RuntimeError('Calibration contact; stop comparison')
    def wait(self,predicate,timeout,reason):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            self.contact_check()
            with self.lock:
                if predicate():return
            time.sleep(.003)
        raise RuntimeError('Timed out: '+reason+' tracker='+str(self.tracker))

def run(folder,activation_only=False):
    gate=check('calibration',first=not (OUT/'disk/first_gazebo_gate.json').exists())
    if not gate['allowed']:raise RuntimeError(str(gate['reasons']))
    save(folder/'startup_disk.json',gate)
    if not (OUT/'disk/first_gazebo_gate.json').exists():save(OUT/'disk/first_gazebo_gate.json',dict(
        purpose='B3 binding comparison, section2.5; does not count as B4 calibration',
        project_upper_bytes=gate['disk']['project_upper_bytes'],wall_ns=time.time_ns()))
    uri='http://127.0.0.1:'+str(port());children=[];logs=[]
    env=dict(os.environ,ROS_MASTER_URI=uri,ROS_IP='127.0.0.1',GAZEBO_MASTER_URI='http://127.0.0.1:'+str(port()),
        ROS_HOME=str(folder/'ros'),ROS_LOG_DIR=str(folder/'roslog'),GAZEBO_MODEL_DATABASE_URI='',
        ROS_PACKAGE_PATH=str(F0_SOURCE/'src')+':'+str(ROOT/'src')+':/opt/ros/noetic/share',
        CARE_POSITION_LIMIT_ENVELOPE='true',TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP),CARE_COMMAND_AUDIT_LOG='false')
    env.pop('ROS_HOSTNAME',None);env.pop('DISPLAY',None);env.pop('LD_PRELOAD',None)
    for flag in SWITCHES:env[flag]='false'
    if activation_only:
        audit=folder/'producer_audit';audit.mkdir(exist_ok=True)
        env.update(CARE_COMMAND_AUDIT_LOG='true',CARE_COMMAND_AUDIT_DIR=str(audit))
    prefix=json.loads((OLD/'B3/validation2/design.json').read_text())['frozen_catkin_prefix']
    env['LD_LIBRARY_PATH']=prefix+'/lib:/opt/ros/noetic/lib:'+env.get('LD_LIBRARY_PATH','')
    env['CMAKE_PREFIX_PATH']=prefix+':/opt/ros/noetic:'+env.get('CMAKE_PREFIX_PATH','')
    os.environ.update(env)
    def spawn(name,args):
        log=(folder/(name+'.log')).open('wb');logs.append(log)
        child_env=env
        if activation_only and name=='gazebo':child_env=dict(env,LD_PRELOAD=str(TMP/'libstock_output_gate.so'))
        p=subprocess.Popen(args,env=child_env,stdout=log,stderr=log,start_new_session=True);children.append(p)
        save(folder/'children.json',dict(pids=[p.pid for p in children],master_uri=uri))
        return p
    try:
        spawn('master',['roscore','-p',uri.rsplit(':',1)[1]])
        deadline=time.monotonic()+20
        while True:
            try:ServerProxy(uri).getPid('/stock_compare');break
            except (OSError,ConnectionError):
                if time.monotonic()>deadline:raise
                time.sleep(.05)
        config=json.loads((folder/'configuration.json').read_text())
        params={'/use_sim_time':True,'/trajectory_execution_manager_node':config['tracker'],
                '/joint_velocity_rate_limiter':config['limiter']}
        for key,value in params.items():
            result=ServerProxy(uri).setParam('/stock_compare',key,value)
            if result[0]!=1:raise RuntimeError('Parameter installation failed')
        spawn('gazebo',['roslaunch',str(folder/'gazebo.launch'),'use_command_watchdog:=false',
            'world_file:='+str(F0_SOURCE/'src/arm_description/worlds/maixsense_empty.world'),
            'robot_urdf:='+str(folder/'physics.urdf'),'gazebo_gui:=false','use_rviz:=false','apply_initial_joint_overrides:=false'])
        tracker=ROOT/'.runtime_tmp/c629_build/frozen_recovered/trajectory_execution_manager_node'
        if sha(tracker)!='b62ee84a108d990374892f171737f5ee66abe248f42b5a5ee9dbf51e89faa28c':raise RuntimeError('Frozen tracker changed')
        spawn('tracker',[str(tracker),'__name:=trajectory_execution_manager_node'])
        spawn('limiter',['/usr/bin/python3',str(F0_SOURCE/'src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py'),'__name:=joint_velocity_rate_limiter'])
        # Separate identity process does not initialize this trial recorder's ROS node.
        subprocess.run(['/usr/bin/python3',str(Path(__file__).with_name('controller_binding.py')),'--live-output',str(folder/'controller_fingerprint.json')],env=env,check=True,timeout=60)
        import rospy
        from gazebo_msgs.srv import SetModelConfiguration
        from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint
        from std_msgs.msg import String
        rospy.init_node('round23_binding_comparison',disable_signals=True)
        samples=Samples(folder);pub=rospy.Publisher('/care_planner/execution/committed_trajectory',JointTrajectory,queue_size=1)
        stop=rospy.Publisher('/care_planner/execution/vbc_stop_request',String,queue_size=1)
        rospy.wait_for_service('/gazebo/set_model_configuration',20)
        reset=rospy.ServiceProxy('/gazebo/set_model_configuration',SetModelConfiguration)
        samples.wait(lambda:'joint' in samples.latest and pub.get_num_connections()>0,20,'control readiness')
        if activation_only:
            rospy.sleep(.2);samples.contact_check()
            save(folder/'activation.json',dict(passed=True,qualified=False,trajectory_publications=0,
                controller_fingerprint=json.loads((folder/'controller_fingerprint.json').read_text()),
                scope='Zero-hold endpoint activation on real stock Gazebo, no trial trajectory or B4 calibration'))
            print('real stock callback/update/hardware-write hooks active; no trajectory sent',flush=True)
            return
        for number,stimulus in enumerate(json.loads((folder/'stimuli.json').read_text())['rows']):
            record=stimulus['old_record'];q=record['reference_knots'][0]['q']
            # Gazebo keeps an unwrapped joint coordinate across position-only
            # resets. Go through canonical zero between independent stimuli;
            # otherwise a >pi reset can return the equivalent q+2pi branch.
            if not reset('care_arm','robot_description',JOINTS,[0.]*7).success:raise RuntimeError('Canonical pose setup refused')
            samples.wait(lambda:max(abs(np.asarray(samples.latest['joint'][1:8])))<.00035 and max(abs(np.asarray(samples.latest['joint'][8:15])))<.0005,12,'canonical zero before independent stimulus')
            if not reset('care_arm','robot_description',JOINTS,q).success:raise RuntimeError('Pose setup refused')
            samples.wait(lambda:max(abs(np.asarray(samples.latest['joint'][1:8])-q))<.00035 and max(abs(np.asarray(samples.latest['joint'][8:15])))<.0005,12,'settled start pose')
            trajectory=JointTrajectory();trajectory.joint_names=JOINTS;trajectory.header.stamp=rospy.Time.now();token=trajectory.header.stamp.to_nsec()
            for k in record['reference_knots']:
                point=JointTrajectoryPoint();point.positions=k['q'];point.velocities=k['v'];point.time_from_start=rospy.Duration.from_sec(k['t_s']);trajectory.points.append(point)
            with samples.lock:samples.rows={};samples.collect=True
            pub.publish(trajectory)
            samples.wait(lambda:int(samples.tracker.get('execution_stamp_ns','0'))==token and samples.tracker.get('execution_state')=='EXECUTING',5,'native acceptance')
            with samples.lock:
                begin=int(samples.tracker['sample_ros_ns'])-round(float(samples.tracker['phase_s'])*1e9)
            target=begin+round(record['trigger_phase_s']*1e9)
            samples.wait(lambda:rospy.Time.now().to_nsec()>=target,10,'matched trigger phase')
            triggered=rospy.Time.now().to_nsec();stop.publish('execution_stamp_ns='+str(token))
            samples.wait(lambda:samples.tracker.get('execution_state')=='STOPPED_HOLD',10,'native stopped hold')
            samples.wait(lambda:max(abs(np.asarray(samples.latest['joint'][8:15])))<.0005,10,'physical rest')
            rospy.sleep(.1)
            with samples.lock:samples.collect=False;rows=copy.deepcopy(samples.rows)
            raw=folder/('%02d.npz'%number);np.savez_compressed(raw,**{k:np.asarray(v,float) for k,v in rows.items()})
            save(folder/('%02d.json'%number),dict(old_trial=record['index'],execution_stamp_ns=token,
                begin_ros_ns=begin,trigger_ros_ns=triggered,end_ros_ns=rospy.Time.now().to_nsec(),raw_sha256=sha(raw),
                controller_fingerprint=json.loads((folder/'controller_fingerprint.json').read_text()),
                scope='Matched reference direct tracker comparison only, not B4 calibration'))
            print('stock binding comparison',number,record['index'],'complete',flush=True)
    finally:
        for child in reversed(children):
            if child.poll() is None:
                try:os.killpg(child.pid,signal.SIGINT);child.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                except ProcessLookupError:pass
        # roslaunch children may live in separate process groups. Reap only
        # processes bearing BOTH exact private-session ownership markers.
        def owned():
            result=[]
            marker=('ROS_LOG_DIR='+str(folder/'roslog')).encode()
            master=('ROS_MASTER_URI='+uri).encode()
            for proc in Path('/proc').glob('[0-9]*'):
                try:
                    env_values=(proc/'environ').read_bytes().split(b'\0')
                    if marker in env_values and master in env_values and int(proc.name)!=os.getpid():result.append(int(proc.name))
                except (OSError,PermissionError):pass
            return result
        before=owned()
        for pid in before:
            try:os.kill(pid,signal.SIGTERM)
            except ProcessLookupError:pass
        if before:time.sleep(2)
        for pid in owned():
            try:os.kill(pid,signal.SIGKILL)
            except ProcessLookupError:pass
        if before:time.sleep(.2)
        save(folder/'cleanup.json',dict(before=before,remaining=owned(),
            proof='Exact private ROS_MASTER_URI and ROS_LOG_DIR match',wall_ns=time.time_ns()))
        for log in logs:log.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--cohort',default='binding_compare_v1');p.add_argument('--activation-only',action='store_true');a=p.parse_args()
    folder=OUT/'B3_binding'/a.cohort
    if a.action=='prepare':prepare(folder)
    else:
        with allocation('Gazebo'):run(folder,a.activation_only)
