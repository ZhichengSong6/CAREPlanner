"""P1 external observer fault checks; no robot/controller/Gazebo or task.

These fixture tests never substitute for the P3 stock production-chain S4 test.
"""
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import time
from xmlrpc.client import ServerProxy
import numpy as np
from common import OUT,OLD,ROOT,WORKTREE,STUDY,sha,save
from exclusive_compute import allocation

def run():
    folder=OUT/'checks'/('P1_supervisor_'+str(time.time_ns()));folder.mkdir(parents=True,exist_ok=False)
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    env=dict(os.environ,ROS_MASTER_URI=f'http://127.0.0.1:{port}',ROS_IP='127.0.0.1',ROS_LOG_DIR=str(folder/'roslog'))
    env.pop('ROS_HOSTNAME',None);os.environ.update(env)
    with allocation('P1 external supervisor fixtures'):
        log=(folder/'master.log').open('wb');master=subprocess.Popen(['roscore','-p',str(port)],env=env,stdout=log,stderr=log,start_new_session=True)
        children=[]
        try:
            deadline=time.monotonic()+15
            while True:
                try:
                    if ServerProxy(env['ROS_MASTER_URI']).getPid('/supervisor_test')[0]==1:break
                except OSError:pass
                if time.monotonic()>deadline:raise RuntimeError('Master unavailable')
                time.sleep(.05)
            import rospy
            from rosgraph_msgs.msg import Clock
            from sensor_msgs.msg import PointCloud2,PointField
            from std_msgs.msg import String
            rospy.set_param('/use_sim_time',True);rospy.init_node('p1_supervisor_fixtures',disable_signals=True)
            clock=rospy.Publisher('/clock',Clock,queue_size=100,latch=True)
            grids=rospy.Publisher('/care_planner/diagnostics/tracking_evidence',PointCloud2,queue_size=100,latch=True)
            ready=[False];ready_receipts=[];ready_errors=[]
            def observe_ready(m):
                if 'ready=1' not in m.data:return
                try:
                    fields=dict(part.split('=',1) for part in m.data.split() if '=' in part)
                    status=Path(fields['status_file'])
                    current=json.loads(status.read_text())
                    if current.get('ready') is not True:raise RuntimeError('Ready topic preceded committed ready state')
                    ready_receipts.append(str(status));ready[0]=True
                except Exception as error:ready_errors.append(repr(error))
            sub=rospy.Subscriber('/care_planner/execution/round23_supervisor',String,observe_ready)
            initial=np.load(OLD/'windows/c632f0002e1retry2/initial_native_state.npy')
            rows=[];wire=struct.Struct('<q28dI');command=struct.Struct('<8Q7d')
            for number,kind in enumerate(('normal','contact','distance','continuation','startup_backlog','diagnostic_stale','startup_seed')):
                case=folder/kind;case.mkdir();(case/'command_audit').mkdir();arm=(number+1)*10_000_000_000
                save(case/'monitor_arm.json',dict(ros_ns=arm));physics=(case/'physics.bin').open('wb',buffering=0)
                if kind=='startup_backlog':
                    # A long unarmed history must be retained but must not
                    # delay readiness behind thousands of irrelevant poses.
                    for stamp in range(arm-5_000_000_000,arm,1_000_000):physics.write(wire.pack(stamp,*([0.]*28),0))
                    with (case/'command_audit/commands_history.bin').open('xb') as f:
                        for k in range(10000):
                            mono=time.monotonic_ns();f.write(command.pack(k+1,mono,mono+1,arm-1_000_000,7,8,0,999,*([0.]*7)))
                def publish(ns,state=initial,contact=0):
                    m=PointCloud2();m.header.stamp=rospy.Time.from_sec(ns*1e-9);m.height=38;m.width=38
                    m.fields=[PointField(name='state',offset=0,datatype=PointField.UINT8,count=23)];m.point_step=23;m.row_step=874;m.data=state.astype(np.uint8).tobytes()
                    grids.publish(m);physics.write(wire.pack(ns,*([0.]*28),contact));clock.publish(Clock(clock=rospy.Time.from_sec(ns*1e-9)))
                publish(arm);ready[0]=False
                if kind=='startup_seed':
                    import io
                    seed=PointCloud2();seed.header.stamp=rospy.Time.from_sec((arm-10_000_000)*1e-9);seed.height=38;seed.width=38
                    seed.fields=[PointField(name='state',offset=0,datatype=PointField.UINT8,count=23)];seed.point_step=23;seed.row_step=874;seed.data=initial.astype(np.uint8).tobytes()
                    stream=io.BytesIO();seed.serialize(stream);seedfile=case/'seed_grid.rosmsg';seedfile.write_bytes(stream.getvalue())
                    save(case/'monitor_arm.json',dict(ros_ns=arm,grid_file=str(seedfile)))
                    for step in range(1,21):publish(arm+step*1_000_000)
                child_env=dict(env,CARE_ROUND23_WINDOW_DIR=str(case),CARE_GLOBAL_STOP_FILE=str(case/'stop.json'),
                    CARE_FIXED_MASK_FILE=str(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'),
                    CARE_GEOMETRY_LIBRARY=str(ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/window_geometry.so'),
                    CARE_GEOMETRY_URDF=str(WORKTREE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'))
                logfile=(case/'monitor.log').open('wb');child=subprocess.Popen(['/usr/bin/python3',str(WORKTREE/'experiments/viscdf_round23/window_supervisor.py')],env=child_env,stdout=logfile,stderr=logfile,start_new_session=True);children.append(child)
                deadline=time.monotonic()+15
                while not (case/'supervisor_live.json').exists() or not json.loads((case/'supervisor_live.json').read_text()).get('ready'):
                    if child.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Observer fixture not ready '+kind)
                    time.sleep(.01)
                for step in range(21 if kind=='startup_seed' else 1,51):publish(arm+step*1_000_000);time.sleep(.002)
                event=arm+51_000_000
                if kind=='contact':publish(event,contact=1)
                elif kind=='distance':
                    publish(event,state=np.zeros_like(initial));time.sleep(.03)
                    publish(event+1_000_000,state=np.zeros_like(initial))
                elif kind=='continuation':
                    now=time.monotonic_ns()
                    with (case/'command_audit/commands_fixture.bin').open('xb') as f:
                        f.write(command.pack(1,now,now+10,event,9,4,1,999,*([0.]*7)))
                        f.write(command.pack(2,now+1000,now+2000,event,2,1,1,999,*([.1]*7)))
                    publish(event)
                elif kind=='diagnostic_stale':
                    # No new physics; an observer-health failure goes to a
                    # per-window diagnostic file, never a hard-safety marker.
                    clock.publish(Clock(clock=rospy.Time.from_sec((event+250_000_000)*1e-9)))
                else:
                    for step in range(51,101):publish(arm+step*1_000_000);time.sleep(.002)
                deadline=time.monotonic()+3
                if kind not in ('normal','startup_backlog','startup_seed'):
                    stopfile=case/('diagnostic_abort.json' if kind=='diagnostic_stale' else 'stop.json')
                    while not stopfile.exists():
                        if time.monotonic()>deadline:raise RuntimeError('Missed injected '+kind)
                        time.sleep(.005)
                    result=json.loads(stopfile.read_text());expected={'contact':'contact','distance':'d_min_below_h','continuation':'original_output_after_predicted_h','diagnostic_stale':'external_physics_backlog_over200ms'}[kind]
                    if result['reason']!=expected or (kind!='diagnostic_stale' and result['latency_sim_s']>.2):raise RuntimeError('Wrong/late detection '+str(result))
                    if kind=='diagnostic_stale' and (case/'stop.json').exists():raise RuntimeError('Diagnostic failure polluted hard stop channel')
                else:
                    time.sleep(.05)
                    if (case/'stop.json').exists():raise RuntimeError('False stop in normal fixture '+(case/'stop.json').read_text())
                    result=json.loads((case/'supervisor_live.json').read_text())
                    if result['d_min_m']<.005:raise RuntimeError('Normal fixture violated h')
                rows.append(dict(kind=kind,passed=True,result=result));child.terminate();child.wait(timeout=5);logfile.close();physics.close()
            deadline=time.monotonic()+2
            while len(set(ready_receipts))<len(rows) and not ready_errors and time.monotonic()<deadline:time.sleep(.01)
            if ready_errors or len(set(ready_receipts))!=len(rows):raise RuntimeError('Ready publication/file ordering check failed '+str(ready_errors))
            result=dict(passed=True,rows=rows,ready_receipts=ready_receipts,ready_preceded_status_errors=ready_errors,
                supervisor_sha256=sha(WORKTREE/'experiments/viscdf_round23/window_supervisor.py'),
                scope='P1 observer fixtures only; not production stock S4 qualification',Gazebo_starts=0,task_starts=0,stop_markers_retained=True)
            save(folder/'assessment.json',result);save(OUT/'checks/P1_supervisor.json',result)
            print(json.dumps(result,indent=2))
        finally:
            for child in children:
                if child.poll() is None:child.terminate();child.wait(timeout=5)
            os.killpg(master.pid,signal.SIGTERM)
            try:master.wait(timeout=8)
            except subprocess.TimeoutExpired:os.killpg(master.pid,signal.SIGKILL);master.wait()
            log.close()

if __name__=='__main__':run()
