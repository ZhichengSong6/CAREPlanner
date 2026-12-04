"""Deliberately skip ONE native controller stop, verify live S4, delete build."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from xmlrpc.client import ServerProxy
import numpy as np
from common import ROOT,WORKTREE,F0_SOURCE,OUT,STUDY,JOINTS,ACCELERATION,sha,save
sys.path.insert(0,str(WORKTREE/'src/egocentric_arm_planner/scripts'))
from shared_stop_latch import create,SharedStopLatch
from round22_start_gate import assert_no_global_stop


def build(folder):
    source=WORKTREE/'src/care_velocity_controller/src/expiring_velocity_controller.cpp'
    text=source.read_text();needle='if(shared_stop)core_.externalStop(time.toSec());'
    if text.count(needle)!=1:raise RuntimeError('Stop injection anchor changed')
    text=text.replace(needle,'static bool injected=false; const bool skip_once=shared_stop&&!injected&&core_.mode==ExpiringVelocityCore::TRACKING; if(skip_once)injected=true; if(shared_stop&&!skip_once)core_.externalStop(time.toSec());')
    text=text.replace(' private:\n  void command(', ' public:\n  bool selftest_tracking()const{return core_.mode==ExpiringVelocityCore::TRACKING&&std::abs(core_.output[0])>1e-6;}\n private:\n  void command(')
    bad=folder/'deliberately_bad_controller.cpp';bad.write_text(text)
    driver=folder/'deliberately_bad_driver.cpp';driver.write_text(Path(__file__).resolve().with_name('s4_bad_controller.cpp').read_text().replace('__BAD_CONTROLLER_SOURCE__',str(bad)))
    binary=folder/'deliberately_bad_controller'
    args=['c++','-std=c++14','-O2','-I'+str(WORKTREE/'src/care_velocity_controller/include'),
        '-I'+str(ROOT/'devel/.private/care_velocity_controller/include'),'-I/opt/ros/noetic/include','-I/usr/include/eigen3',
        str(driver),'-L/opt/ros/noetic/lib','-Wl,-rpath,/opt/ros/noetic/lib','-lroscpp','-lrosconsole','-lrostime','-lcpp_common',
        '-lroscpp_serialization','-lxmlrpcpp','-lboost_system','-lclass_loader','-lconsole_bridge','-pthread','-o',str(binary)]
    subprocess.run(args,check=True);save(folder/'bad_build.json',dict(binary_sha256=sha(binary),source_sha256=sha(bad),
        production_source_sha256=sha(source),deliberate_mutation='Skip externalStop exactly once while TRACKING after latch',never_task_binary=True))
    return binary,[binary,bad,driver]


def run(cohort='selftest_v2'):
    folder=OUT/'S4'/cohort;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'stop.latch').exists():raise RuntimeError('Retained selftest latch exists; never reset it')
    binary,temporary=build(folder);create(folder/'stop.latch')
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    uri='http://127.0.0.1:'+str(port);os.environ.update(ROS_MASTER_URI=uri,ROS_IP='127.0.0.1',ROS_HOSTNAME='127.0.0.1',
        ROS_LOG_DIR=str(folder/'roslog'),CARE_STOP_OUTPUT_LATCH='true',CARE_STOP_LATCH_FILE=str(folder/'stop.latch'),
        CARE_REALTIME_GLOBAL_STOP='true',CARE_BRAKE_AWARE_MONITOR='false',CARE_GLOBAL_STOP_FILE=str(folder/'global_stop.json'),
        CARE_PHYSICS_TRACE_FILE=str(folder/'physics.bin'),CARE_B3_TABLE=str(OUT/'B3/brake_table_B3.json'),
        CARE_B3_SHA256=sha(OUT/'B3/brake_table_B3.json'),CARE_B3_FIXED_MASK=str(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'),
        CARE_B3_FK_URDF=str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
        CARE_B3_PRIMITIVE_URDF=str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'))
    (folder/'roslog').mkdir(exist_ok=True);(folder/'physics.bin').touch()
    logs=[];children=[];stop=threading.Event();worker=None
    def process(args,name):
        log=(folder/name).open('wb');logs.append(log);p=subprocess.Popen(args,stdout=log,stderr=log,start_new_session=True);children.append(p);return p
    try:
        master=process(['roscore','-p',str(port)],'master.log');deadline=time.monotonic()+15
        while True:
            try:ServerProxy(uri).getPid('/s4_selftest');break
            except (OSError,ConnectionError):
                if time.monotonic()>deadline:raise
                time.sleep(.05)
        import rospy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import JointState,PointCloud2,PointField
        from std_msgs.msg import String
        rospy.set_param('/use_sim_time',True);rospy.init_node('s4_fixture',disable_signals=True)
        rospy.set_param('/s4_controller',dict(joints=JOINTS,velocity_limits=[2.]*7,acceleration_limits=ACCELERATION,
            command_timeout=.1,max_braking_step=.02,stopped_velocity_tolerance=.001))
        clock=rospy.Publisher('/clock',Clock,queue_size=1);states=rospy.Publisher('/care_arm/joint_states',JointState,queue_size=1)
        grids=rospy.Publisher('/care_planner/diagnostics/tracking_evidence',PointCloud2,queue_size=1)
        ready=threading.Event()
        subscriber=rospy.Subscriber('/care_planner/execution/b3_monitor_summary',String,lambda msg:ready.set() if 'ready=1' in msg.data else None)
        cloud=PointCloud2();cloud.height=38;cloud.width=38;cloud.point_step=55;cloud.row_step=38*55
        cloud.fields=[PointField(name=n,offset=j*8,datatype=PointField.FLOAT64 if j<4 else PointField.UINT8,count=1 if j<4 else 23)
                      for j,n in enumerate(('x','y','z','resolution','state'))]
        raw=np.zeros((38,38,55),np.uint8)
        for x in range(38):
            for y in range(38):raw[x,y,:32]=np.array([-.95+x*.05,-.95+y*.05,0.,.05],'<f8').view(np.uint8);raw[x,y,32:]=1
        cloud.data=raw.tobytes();physics_dtype=np.dtype([('ns','<i8'),('states','<f8',28),('contacts','<u4')])
        sim=[10_000_000_000]
        def feed():
            with (folder/'physics.bin').open('ab',buffering=0) as stream:
                while not stop.is_set():
                    sim[0]+=1_000_000;stamp=rospy.Time(sim[0]//1_000_000_000,sim[0]%1_000_000_000)
                    clock.publish(Clock(clock=stamp));frame=np.zeros(1,dtype=physics_dtype);frame['ns']=sim[0];stream.write(frame.tobytes())
                    if sim[0]%10_000_000==0:
                        msg=JointState();msg.header.stamp=stamp;msg.name=JOINTS;msg.position=[0.]*7;msg.velocity=[0.]*7;states.publish(msg)
                        cloud.header.stamp=stamp;grids.publish(cloud)
                    stop.wait(.001)
        worker=threading.Thread(target=feed);worker.start()
        monitor=process([str(ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/brake_safety_monitor_b3_node')],'monitor.log')
        bad=process([str(binary),str(folder/'controller_ready'),str(folder/'bad_command.json')],'bad.log')
        deadline=time.monotonic()+10
        while not ready.is_set() or not (folder/'controller_ready').exists():
            if monitor.poll() is not None or bad.poll() is not None or time.monotonic()>deadline:raise RuntimeError('S4 fixture did not become ready')
            time.sleep(.005)
        latch=SharedStopLatch(str(folder/'stop.latch'),force=True)
        with latch.guard() as gate:gate.trip_if_below(-.001,.005,sim[0],1)
        deadline=time.monotonic()+3
        while not (folder/'global_stop.json').exists():
            if time.monotonic()>deadline:raise RuntimeError('S4 failed to detect deliberately original command')
            time.sleep(.001)
        event=json.loads((folder/'global_stop.json').read_text());bad.wait(timeout=5)
        command=json.loads((folder/'bad_command.json').read_text())
        rejected=False
        try:assert_no_global_stop(folder/'global_stop.json')
        except RuntimeError:rejected=True
        passed=event['reason']=='nominal_output_after_predicted_h' and 0<=event['latency_sim_s']<=.2 and rejected and any(abs(v)>0 for v in command['actual_joint_command'])
        save(folder/'assessment.json',dict(passed=passed,event=event,actual_bad_command=command,next_start_refused=rejected,
            native_safety_timers_disabled=False,bad_build_never_task_binary=True,production_monitor_sha256=sha(ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/brake_safety_monitor_b3_node')))
        print('S4 selftest',passed,'latency_sim_s',event['latency_sim_s'],flush=True)
        latch.close()
    finally:
        stop.set()
        if worker is not None:worker.join(timeout=2)
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=5)
                except subprocess.TimeoutExpired:child.kill();child.wait()
        for log in logs:log.close()
        deleted=[]
        for file in temporary:
            if file.exists():deleted.append(dict(file=str(file),sha256=sha(file)));file.unlink()
        save(folder/'bad_build_deleted.json',dict(deleted=deleted,all_absent=all(not p.exists() for p in temporary)))


if __name__=='__main__':run()
