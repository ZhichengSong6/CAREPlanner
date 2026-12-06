"""Actual stock Gazebo, tracker input injection and production latch stop path.

No MPC, expiring controller, fake controller or alternative motion output.
Each trial owns a fresh immutable latch; only its tracker/limiter processes
restart between trials. The stock controller stays loaded and is re-attested.
"""
import copy
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from xmlrpc.client import ServerProxy
import numpy as np
from round24_common import ROOT,WORKTREE,F0_SOURCE,OUT,TMP,JOINTS,SWITCHES,ACCELERATION,sha,save
from exclusive_compute import allocation
from disk_accounting import watch,wait_ready
from start_gate import check

PHYSICS=np.dtype([('ns','<i8'),('state','<f8',(28,)),('contacts','<u4')])

def port():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]

def prepare(folder):
    import yaml
    folder.mkdir(parents=True,exist_ok=False)
    tree=ET.parse(F0_SOURCE/'src/arm_description/urdf/Arm.urdf');removed=[]
    for parent in tree.iter():
        for child in list(parent):
            if child.tag=='sensor':removed.append(child.get('name'));parent.remove(child)
    library=TMP/'libstock_compare_physics.so'
    if not library.exists():raise RuntimeError('Build read-only physical recorder before enrollment')
    gazebo=ET.SubElement(tree.getroot(),'gazebo');plugin=ET.SubElement(gazebo,'plugin',dict(name='tb1_readonly_physics',filename=str(library)))
    ET.SubElement(plugin,'trace_file').text=str(folder/'physics.bin');tree.write(folder/'physics.urdf')
    package=F0_SOURCE/'src/arm_description'
    launch=(package/'launch/gazebo_velocity_control.launch').read_text().replace('$(find arm_description)',str(package))
    child=(package/'launch/load_robot_description.launch').read_text().replace('$(find arm_description)',str(package))
    (folder/'load_robot_description.launch').write_text(child)
    launch=launch.replace(str(package/'launch/load_robot_description.launch'),str(folder/'load_robot_description.launch'))
    (folder/'gazebo.launch').write_text(launch)
    cfg=yaml.safe_load((F0_SOURCE/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())
    if [cfg['mpc']['joint_acceleration_limits'][j] for j in JOINTS]!=ACCELERATION:raise RuntimeError('Calibration acceleration differs from frozen actual chain')
    if [cfg['mpc']['joint_velocity_limits'][j] for j in JOINTS]!=[2.]*7:raise RuntimeError('Calibration velocity domain differs from frozen chain')
    cfg['execution'].update(input_trajectory='/care_planner/execution/committed_trajectory',
        output_velocity_command='/care_planner/execution/tracker_velocity_desired',
        limiter_output_command='/care_arm/arm_group_velocity_controller/command',hold_initial_zero_pose=False,
        primitive_tracking_guard=True,primitive_urdf_file=str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'))
    config=dict(tracker=cfg,limiter=dict(rate=100.,joint_names=JOINTS,mpc=cfg['mpc'],
        input_topic='/care_planner/execution/tracker_velocity_desired',output_topic='/care_arm/arm_group_velocity_controller/command',
        stamped_output_topic='/care_arm/arm_group_velocity_controller/command_stamped',
        summary_topic='/care_planner/execution/rate_limiter_summary',input_timeout=.1),
        removed_render_sensors=removed,recorder_sha256=sha(library),
        actual_chain='tracker ->100Hz limiter -> original stock JointGroupVelocityController -> writeSim')
    save(folder/'configuration.json',config);return config

class Samples:
    def __init__(self,folder):
        import rospy
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        self.folder=folder;self.lock=threading.RLock();self.latest={};self.tracker={};self.collect=False;self.rows={};self.checked=0
        def state(msg,key):
            byname={name:i for i,name in enumerate(msg.name)}
            if any(j not in byname for j in JOINTS):raise RuntimeError('Joint-state names incomplete')
            order=[byname[j] for j in JOINTS]
            if len(msg.position)<=max(order) or len(msg.velocity)<=max(order):return
            row=[msg.header.stamp.to_nsec(),*[msg.position[i] for i in order],*[msg.velocity[i] for i in order]]
            with self.lock:
                self.latest[key]=row
                if self.collect:self.rows.setdefault(key,[]).append(row)
        def tracker(msg):
            with self.lock:self.tracker=dict(t.split('=',1) for t in msg.data.split() if '=' in t)
        self.subs=[rospy.Subscriber('/care_arm/joint_states',JointState,lambda m:state(m,'joint'),queue_size=1000),
            rospy.Subscriber('/care_planner/execution/reference_state',JointState,lambda m:state(m,'reference'),queue_size=1000),
            rospy.Subscriber('/care_planner/execution/tracker_summary',String,tracker,queue_size=1000)]

    def contact_check(self):
        file=self.folder/'physics.bin'
        if not file.exists():return
        n=file.stat().st_size//PHYSICS.itemsize
        if n<=self.checked:return
        raw=np.memmap(file,dtype=PHYSICS,mode='r',shape=(n,));bad=np.flatnonzero(raw['contacts'][self.checked:n])
        if len(bad):
            save(OUT/'TB2/contact_stop.json',dict(calibration_only=True,session=str(self.folder),first_ns=int(raw['ns'][self.checked+bad[0]])))
            raise RuntimeError('Physical contact stops calibration')
        self.checked=n

    def wait(self,predicate,timeout,reason):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            self.contact_check()
            with self.lock:
                if predicate():return
            time.sleep(.004)
        raise RuntimeError('TB1 timeout '+reason+' tracker='+str(self.tracker))

def terminate(child):
    if child.poll() is not None:return
    try:os.killpg(child.pid,signal.SIGINT);child.wait(timeout=8)
    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
    except ProcessLookupError:pass

def run(cohort,limit=None):
    design_file=OUT/'TB2'/cohort/'design.json';design=json.loads(design_file.read_text())
    reference_guard=json.loads((OUT/'TB2'/cohort/'reference_guard.json').read_text())
    if not reference_guard['passed'] or reference_guard['design_sha256']!=sha(design_file):raise RuntimeError('Actual native motion guard has not qualified these exact references')
    build=json.loads((OUT/'TB2/actuation_candidate_build.json').read_text())
    for key in ('stock_gate','limiter'):
        if sha(build[key])!=build[key+'_sha256']:raise RuntimeError('Actuation candidate changed')
    for path,wanted in build['files'].items():
        if sha(path)!=wanted:raise RuntimeError('Actuation source/header changed since build')
    if (OUT/'TB2/contact_stop.json').exists():raise RuntimeError('Calibration contact stop retained')
    if cohort not in ('V3','V4'):raise RuntimeError('Only fresh TB2 validation cohorts are allowed')
    freeze=json.loads((OUT/'TB2'/('freeze_'+cohort+'.json')).read_text())
    for role in ('M','S'):
        if sha(OUT/'TB2'/('e_'+role+'.json'))!=freeze['role_sha256'][role]:raise RuntimeError('Split model changed after freeze')
    if freeze['actuation_sha256']!=sha(OUT/'TB2/actuation_candidate_build.json'):raise RuntimeError('Different validation actuation')
    save(OUT/'TB2'/cohort/'pre_exposure.json',dict(freeze=freeze,design_sha256=sha(design_file),fresh_physical_trials=True,independent_seed=design['seed']))
    pending=[r for r in design['rows'] if not (OUT/'TB2'/cohort/'trials'/('%04d.json'%r['index'])).exists()]
    if limit is not None:pending=pending[:limit]
    if not pending:return
    folder=OUT/'TB2'/cohort/'sessions'/('%d'%time.time_ns());config=prepare(folder)
    # Include per-trial arrays/summaries as well as the live session traces.
    watch('TB1_'+cohort,OUT/'TB2'/cohort);wait_ready();gate=check('calibration')
    if not gate['allowed']:raise RuntimeError(str(gate['reasons']))
    save(folder/'startup_gate.json',gate)
    uri='http://127.0.0.1:'+str(port());children=[];logs=[]
    env=dict(os.environ,ROS_MASTER_URI=uri,ROS_IP='127.0.0.1',GAZEBO_MASTER_URI='http://127.0.0.1:'+str(port()),
        ROS_HOME=str(folder/'ros'),ROS_LOG_DIR=str(folder/'roslog'),GAZEBO_MODEL_DATABASE_URI='',
        ROS_PACKAGE_PATH=str(F0_SOURCE/'src')+':'+str(ROOT/'src')+':/opt/ros/noetic/share',
        CARE_POSITION_LIMIT_ENVELOPE='false'if cohort=='V4'else'true',TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP))
    env.pop('ROS_HOSTNAME',None);env.pop('DISPLAY',None);env.pop('LD_PRELOAD',None)
    for flag in SWITCHES:env[flag]='false'
    audit=folder/'command_audit';audit.mkdir()
    env.update(CARE_COMMAND_AUDIT_LOG='true',CARE_COMMAND_AUDIT_DIR=str(audit),CARE_STOP_OUTPUT_LATCH='true',
        CARE_TB1_BENCH_ROOT=str(folder),CARE_TB1_BENCH_ENROLLMENT=str(folder/'active_enrollment.txt'))
    prefix=str(TMP.parent/'viscdf_round22/F0_prefix')
    env['LD_LIBRARY_PATH']=prefix+'/lib:/opt/ros/noetic/lib:'+env.get('LD_LIBRARY_PATH','')
    env['CMAKE_PREFIX_PATH']=prefix+':/opt/ros/noetic:'+env.get('CMAKE_PREFIX_PATH','')
    env['PYTHONPATH']=str(WORKTREE/'experiments/viscdf_round23')+':'+str(WORKTREE/'src/egocentric_arm_planner/scripts')+':'+env.get('PYTHONPATH','')
    os.environ.update(env)
    sys.path.insert(0,str(WORKTREE/'src/egocentric_arm_planner/scripts'))
    from shared_stop_latch import create,SharedStopLatch
    from tb1_brake_channel import BrakeChannel
    def enroll(index):
        path=folder/'trials'/('%04d.latch'%index);path.parent.mkdir(exist_ok=True);create(path)
        channel=BrakeChannel(path);initial=SharedStopLatch(str(path),force=True)
        with initial.guard() as guard:channel.publish(guard,0,[0.]*7)
        channel.close();initial.close()
        pointer=folder/'active_enrollment.txt';temporary=pointer.with_suffix('.new')
        with temporary.open('w') as f:f.write(str(path)+'\n');f.flush();os.fsync(f.fileno())
        os.replace(temporary,pointer);env['CARE_STOP_LATCH_FILE']=str(path);os.environ['CARE_STOP_LATCH_FILE']=str(path)
        return path
    active=enroll(pending[0]['index'])
    def spawn(name,args,extra=None):
        log=(folder/(name+'.log')).open('wb');logs.append(log)
        child_env=dict(env);child_env.update(extra or {})
        p=subprocess.Popen(args,env=child_env,stdout=log,stderr=log,start_new_session=True);children.append(p)
        save(folder/'children.json',dict(pids=[c.pid for c in children],master_uri=uri));return p
    try:
        spawn('master',['roscore','-p',uri.rsplit(':',1)[1]])
        deadline=time.monotonic()+20
        while True:
            try:ServerProxy(uri).getPid('/tb1_bench');break
            except (OSError,ConnectionError):
                if time.monotonic()>deadline:raise
                time.sleep(.05)
        for key,value in {'/use_sim_time':True,'/trajectory_execution_manager_node':config['tracker'],'/joint_velocity_rate_limiter':config['limiter']}.items():
            if ServerProxy(uri).setParam('/tb1_bench',key,value)[0]!=1:raise RuntimeError('Parameters refused')
        spawn('gazebo',['roslaunch',str(folder/'gazebo.launch'),'use_command_watchdog:=false',
            'world_file:='+str(F0_SOURCE/'src/arm_description/worlds/maixsense_empty.world'),
            'robot_urdf:='+str(folder/'physics.urdf'),'gazebo_gui:=false','use_rviz:=false','apply_initial_joint_overrides:=false'],
            dict(LD_PRELOAD=build['stock_gate']))
        import rospy
        from gazebo_msgs.srv import SetModelConfiguration
        from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint
        from std_msgs.msg import String
        rospy.init_node('round23_tb1_physical',disable_signals=True)
        samples=Samples(folder);pub=rospy.Publisher('/care_planner/execution/committed_trajectory',JointTrajectory,queue_size=1)
        negative=rospy.Publisher('/care_planner/execution/vbc_stop_request',String,queue_size=1)
        rospy.wait_for_service('/gazebo/set_model_configuration',30)
        reset=rospy.ServiceProxy('/gazebo/set_model_configuration',SetModelConfiguration)
        samples.wait(lambda:'joint' in samples.latest and Path(str(active)+'.stock_enrolled').exists(),30,'physical stock enrollment')
        tracker_binary=TMP/'production_build/native/trajectory_execution_manager_node'
        for number,row in enumerate(pending):
            index=row['index'];trialdir=OUT/'TB2'/cohort/'trials';trialdir.mkdir(exist_ok=True)
            if number:active=enroll(index)
            samples.wait(lambda:Path(str(active)+'.stock_enrolled').exists(),10,'fresh stock binding at rest')
            if not reset('care_arm','robot_description',JOINTS,[0.]*7).success:raise RuntimeError('Canonical setup refused')
            samples.wait(lambda:max(abs(np.asarray(samples.latest['joint'][1:8])))<.00035 and max(abs(np.asarray(samples.latest['joint'][8:15])))<.0005,12,'canonical rest')
            if not reset('care_arm','robot_description',JOINTS,row['q0']).success:raise RuntimeError('Stimulus pose refused')
            samples.wait(lambda:max(abs(np.asarray(samples.latest['joint'][1:8])-row['q0']))<.00035 and max(abs(np.asarray(samples.latest['joint'][8:15])))<.0005,12,'stimulus rest')
            samples.tracker={}
            tracker=spawn('%04d_tracker'%index,[str(tracker_binary),'__name:=trajectory_execution_manager_node'])
            limiter=spawn('%04d_limiter'%index,['/usr/bin/python3',build['limiter'],'__name:=joint_velocity_rate_limiter'])
            try:
                samples.wait(lambda:pub.get_num_connections()>0 and samples.tracker.get('execution_state') in ('IDLE','HOLD','STOPPED_HOLD','HOLDING','WAITING'),15,'tracker subscription')
                identity=folder/'trials'/('%04d.controller.json'%index)
                # Identity subprocess suppresses only its own audit: physical
                # processes remain recorded. Candidate output gate has its own
                # independent mapped-inode attestation below.
                identity_env=dict(env,CARE_COMMAND_AUDIT_LOG='false')
                subprocess.run(['/usr/bin/python3',str(Path(__file__).with_name('controller_binding.py')),'--live-output',str(identity)],env=identity_env,check=True,timeout=30)
                binding=json.loads(identity.read_text());maps=Path('/proc/%d/maps'%binding['gazebo_pid']).read_text()
                limiter_environment=(Path('/proc')/str(limiter.pid)/'environ').read_bytes()
                expected_position_flag=b'CARE_POSITION_LIMIT_ENVELOPE='+env['CARE_POSITION_LIMIT_ENVELOPE'].encode()
                if expected_position_flag not in limiter_environment.split(b'\0'):raise RuntimeError('Actual limiter position-envelope setting differs')
                state_graph=ServerProxy(uri).getSystemState('/tb1_chain_attestation')
                if state_graph[0]!=1:raise RuntimeError('Cannot attest active command chain')
                actual_nodes=sorted({node for group in state_graph[2] for topic,nodes in group for node in nodes})
                if any('mpc' in node.lower() for node in actual_nodes):raise RuntimeError('Forbidden MPC node in frozen production chain')
                mapped=[line for line in maps.splitlines() if build['stock_gate'] in line]
                if not mapped or any('(deleted)' in line or int(line.split()[4])!=Path(build['stock_gate']).stat().st_ino for line in mapped):raise RuntimeError('Candidate gate is not mapped from attested inode')
                if sha(build['stock_gate'])!=build['stock_gate_sha256']:raise RuntimeError('Candidate gate changed')
                trajectory=JointTrajectory();trajectory.joint_names=JOINTS;trajectory.header.stamp=rospy.Time.now();token=trajectory.header.stamp.to_nsec()
                for knot in row['knots']:
                    ns=knot['t_ns'];point=JointTrajectoryPoint();point.positions=knot['q'];point.velocities=knot['v'];point.time_from_start=rospy.Duration(ns//1_000_000_000,ns%1_000_000_000);trajectory.points.append(point)
                with samples.lock:samples.rows={};samples.collect=True
                start_ns=rospy.Time.now().to_nsec();pub.publish(trajectory)
                samples.wait(lambda:int(samples.tracker.get('execution_stamp_ns','0'))==token and samples.tracker.get('execution_state')=='EXECUTING',6,'production tracker acceptance')
                with samples.lock:begin=int(samples.tracker['sample_ros_ns'])-round(float(samples.tracker['phase_s'])*1e9)
                target=begin+row['trigger_phase_ns']
                samples.wait(lambda:rospy.Time.now().to_nsec()>=target,10,'planned trigger phase')
                latch=SharedStopLatch(str(active),force=True)
                deadline=time.monotonic()+2
                while True:
                    with samples.lock:
                        state=copy.deepcopy(samples.latest['joint']);decision_ns=rospy.Time.now().to_nsec()
                        if decision_ns>=int(state[0]):
                            with latch.guard() as guard:
                                decision_ns=rospy.Time.now().to_nsec();guard.trip_if_below(.004,.005,decision_ns,index+1);words=guard.words.copy()
                            break
                    if time.monotonic()>deadline:raise RuntimeError('Measured-state clock never caught up')
                    time.sleep(.001)
                negative.publish('execution_stamp_ns='+str(token))
                samples.wait(lambda:samples.tracker.get('execution_state')=='STOPPED_HOLD',12,'production stopped hold')
                samples.wait(lambda:max(abs(np.asarray(samples.latest['joint'][8:15])))<.0005,12,'actual rest')
                dwell_until=rospy.Time.now().to_nsec()+140_000_000
                samples.wait(lambda:rospy.Time.now().to_nsec()>=dwell_until,10,'physical rest dwell');samples.contact_check()
                with samples.lock:samples.collect=False;values=copy.deepcopy(samples.rows)
                end_ns=rospy.Time.now().to_nsec()
                raw=trialdir/('%04d.npz'%index);np.savez_compressed(raw,**{k:np.asarray(v,float) for k,v in values.items()})
                with latch.guard() as guard:final_words=guard.words.copy()
                latch.close()
                if final_words[24]:raise RuntimeError('Original output after injected decision')
                save(trialdir/('%04d.json'%index),dict(index=index,cohort=cohort,session=str(folder),start_ns=start_ns,end_ns=end_ns,
                    tracker_pid=tracker.pid,limiter_pid=limiter.pid,actual_ROS_nodes=actual_nodes,
                    begin_ros_ns=begin,execution_stamp_ns=token,decision_ns=decision_ns,decision_words=words,final_words=final_words,
                    state_at_decision=state,raw=str(raw),raw_sha256=sha(raw),latch=str(active),latch_sha256=sha(active),
                    latch_events_sha256=sha(str(active)+'.events.bin'),controller_identity=str(identity),controller_fingerprint=binding['actual_fingerprint'],
                    position_limit_envelope=env['CARE_POSITION_LIMIT_ENVELOPE']=='true',limiter_process_environment_sha256=__import__('hashlib').sha256(limiter_environment).hexdigest(),
                    actuation_build_sha256=sha(OUT/'TB2/actuation_candidate_build.json'),tracker_sha256=sha(tracker_binary),
                    reference_knots=row['knots'],design_kind=row['kind'],original_after_latch=final_words[24],
                    reference_samples=len(values.get('reference',[])),physical_coverage_not_yet_scored=True))
                print('TB2 fresh physical',cohort,index,'/',len(design['rows']),'state_age_ms',(decision_ns-int(state[0]))/1e6,flush=True)
            finally:
                terminate(tracker);terminate(limiter)
        save(folder/'session_complete.json',dict(trials=len(pending),controller_fingerprint='eb5c9ab81f15e46b4464e00e53ab278527ca4ac928937d2fb01bf8ba11df6edd',qualified=False))
    finally:
        for child in reversed(children):terminate(child)
        marker=('ROS_LOG_DIR='+str(folder/'roslog')).encode();master=('ROS_MASTER_URI='+uri).encode()
        def owned():
            result=[]
            for proc in Path('/proc').glob('[0-9]*'):
                try:
                    environment=(proc/'environ').read_bytes().split(b'\0')
                    if marker in environment and master in environment and int(proc.name)!=os.getpid():result.append(int(proc.name))
                except (OSError,PermissionError):pass
            return result
        before=owned()
        for pid in before:
            try:os.kill(pid,signal.SIGTERM)
            except ProcessLookupError:pass
        if before:time.sleep(1)
        for pid in owned():
            try:os.kill(pid,signal.SIGKILL)
            except ProcessLookupError:pass
        save(folder/'cleanup.json',dict(before=before,remaining=owned(),ownership='Exact private ROS_MASTER_URI AND ROS_LOG_DIR'))
        for log in logs:log.close()

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('cohort');p.add_argument('--limit',type=int);a=p.parse_args()
    with allocation('Gazebo'):run(a.cohort,a.limit)
