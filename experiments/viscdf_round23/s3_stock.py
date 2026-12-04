"""Private ROS S3 bench: real output methods, real limiter, unchanged stock controller plugin via real virtual dispatch."""
import argparse
import copy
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
import yaml
from common import ROOT,WORKTREE,F0_SOURCE,OUT,JOINTS,ACCELERATION,sha,save
sys.path.insert(0,str(WORKTREE/'src/egocentric_arm_planner/scripts'))
from shared_stop_latch import create,SharedStopLatch,EVENT,NOMINAL,BRAKE,HOLD,SUPPRESSED


def run(limit,cohort):
    folder=OUT/'S3'/cohort;folder.mkdir(parents=True,exist_ok=True)
    meta=json.loads((OUT/'build/s3_actual_outputs.json').read_text());binary=Path(meta['file'])
    if sha(binary)!=meta['sha256']:raise RuntimeError('S3 bench binary changed')
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    uri='http://127.0.0.1:'+str(port);os.environ.update(ROS_MASTER_URI=uri,ROS_IP='127.0.0.1',ROS_HOSTNAME='127.0.0.1',
        ROS_LOG_DIR=str(folder/'roslog'),CARE_STOP_OUTPUT_LATCH='true',CARE_BEHAVIOR_SIM_CLOCK='true')
    (folder/'roslog').mkdir(exist_ok=True)
    masterlog=(folder/'master.log').open('ab');master=subprocess.Popen(['roscore','-p',str(port)],stdout=masterlog,stderr=masterlog,start_new_session=True)
    children=[];save(folder/'session.json',dict(pid=os.getpid(),master_pid=master.pid,master_uri=uri,scope='Private bench; no Gazebo/task window'))
    try:
        deadline=time.monotonic()+15
        while True:
            try:ServerProxy(uri).getPid('/s3_bench');break
            except (ConnectionError,OSError):
                if time.monotonic()>deadline:raise
                time.sleep(.05)
        import rospy
        from std_msgs.msg import String
        from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint
        from joint_velocity_rate_limiter_node import JointVelocityRateLimiter
        from optimized_trajectory_continuity_node import OptimizedTrajectoryContinuityNode
        rospy.init_node('s3_python',disable_signals=True)
        config=yaml.safe_load((F0_SOURCE/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())
        native=copy.deepcopy(config);native['execution'].update(input_trajectory='/s3_committed',
            output_velocity_command='/s3_desired',primitive_tracking_guard=True,
            primitive_urdf_file=str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
            enforce_motion_limits=True)
        native['mpc']['output_velocity_command']='/s3_mpc_out'
        rospy.set_param('/s3_native_config',native)
        rospy.set_param('/robot_description',(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf').read_text())
        rospy.set_param('/s3_controller',dict(joints=JOINTS))
        limiter_config=dict(rate=100.,joint_names=JOINTS,mpc=config['mpc'],input_topic='/s3_desired',
            output_topic='/s3_controller/command',stamped_output_topic='/s3_controller/command_stamped',
            summary_topic='/s3_limiter_summary')
        for k,v in limiter_config.items():rospy.set_param('~'+k,v)
        committed=rospy.Publisher('/s3_committed',JointTrajectory,queue_size=1)
        auditpub=rospy.Publisher('/s3_execution_audit',JointTrajectory,queue_size=1)
        identitypub=rospy.Publisher('/s3_execution_audit_identity',String,queue_size=1)
        rows=[]
        for index in range(limit):
            recordfile=folder/('%04d.json'%index)
            if recordfile.exists():
                row=json.loads(recordfile.read_text())
                if row['native_sha256']!=meta['sha256']:raise RuntimeError('Retain evidence from previous binary separately')
                rows.append(row);continue
            latchfile=folder/('%04d.latch'%index)
            if latchfile.exists():raise RuntimeError('Incomplete retained latch; never reset/reuse it. Use a new cohort after inspection.')
            create(latchfile);os.environ['CARE_STOP_LATCH_FILE']=str(latchfile)
            limiter=JointVelocityRateLimiter()
            continuity=object.__new__(OptimizedTrajectoryContinuityNode)
            continuity._lock=threading.RLock();continuity._output_latch=SharedStopLatch()
            continuity._replacement_fence=None;continuity._replacement_raw_floor_ns=0
            continuity.committed_pub=committed;continuity.execution_audit_enabled=True
            continuity.execution_audit_pub=auditpub;continuity.execution_audit_identity_pub=identitypub
            continuity._committed_publish_count=continuity._continuation_count=continuity._execution_audit_publish_count=0
            # Summary formatting has no transport/control authority. All
            # actual commit/audit publications use the production method.
            continuity._publish_summary_locked=lambda:None
            stopped=threading.Event();errors=[]
            def successors():
                try:
                    while not stopped.is_set():
                        msg=JointTrajectory();msg.header.stamp=rospy.Time.now();msg.joint_names=JOINTS
                        a=JointTrajectoryPoint();a.positions=[0.]*7;a.velocities=[0.]*7;a.time_from_start=rospy.Duration(0.)
                        b=copy.deepcopy(a);b.time_from_start=rospy.Duration(.1);msg.points=[a,b]
                        continuity._publish_committed(msg,'s3_queued_successor',0.)
                        stopped.wait(.01)
                except Exception as exc:errors.append(repr(exc))
            worker=threading.Thread(target=successors);worker.start()
            nativefile=folder/('%04d.native.json'%index);begin=folder/('%04d.begin'%index)
            log=(folder/('%04d.log'%index)).open('wb')
            native_env=dict(os.environ,LD_PRELOAD=str(ROOT/'.runtime_tmp/viscdf_round23/libstock_output_gate.so'),
                CARE_COMMAND_AUDIT_LOG=os.environ.get('CARE_COMMAND_AUDIT_LOG','false'))
            child=subprocess.Popen([str(binary),str(index),str(nativefile),str(begin)],env=native_env,stdout=log,stderr=log,start_new_session=True);children.append(child)
            try:
                code=child.wait(timeout=20)
                if code:raise RuntimeError('S3 native bench failed '+str(index)+'; inspect '+str(log.name))
                time.sleep(.025)
            finally:
                stopped.set();worker.join(timeout=2)
                limiter._on_shutdown()
                for name in ('sub','vbc_hold_sub','gcdf_hold_sub','pub','stamped_pub','summary_pub'):
                    p=getattr(limiter,name,None)
                    if p is not None:p.unregister()
                # Stop timers and callbacks before closing this trial's file.
                with limiter._lock:pass
                continuity._output_latch.close();limiter._output_latch.close();log.close()
                if child.poll() is None:child.terminate();child.wait(timeout=5)
            if errors:raise RuntimeError('S3 Python output thread '+str(errors))
            native_row=json.loads(nativefile.read_text());latch=SharedStopLatch(str(latchfile),force=True)
            with latch.guard() as gate:words=gate.words.copy()
            latch.close();data=latchfile.with_name(latchfile.name+'.events.bin').read_bytes()
            if len(data)%EVENT.size:raise RuntimeError('Partial S3 event')
            events=[EVENT.unpack_from(data,i) for i in range(0,len(data),EVENT.size)]
            old=[e for e in events if e[4]==NOMINAL and e[1]>=words[4]]
            before={str(stage):sum(e[3]==stage and e[4]==NOMINAL and e[1]<words[4] for e in events) for stage in range(1,6)}
            if old or words[24] or any(not n for n in before.values()):raise RuntimeError('S3 nonzero original after decision or vacuous stage: '+str(before))
            phase=(words[4]-native_row['began_mono_ns'])%10_000_000;phase=min(phase,10_000_000-phase)
            row=dict(index=index,native_sha256=meta['sha256'],passed=True,original_after_decision=0,
                before_nominal_outputs=before,smoothing=native_row['smoothing'],queued=native_row['queued'],
                boundary_within_05ms=phase<=500_000,decision_to_latch_us=(words[5]-words[4])/1000.,
                latch_to_first_brake_us={str(stage):(words[8+stage]-words[5])/1000. for stage in range(1,5)},
                stage5_suppressed=sum(e[3]==5 and e[4]==SUPPRESSED for e in events),
                native_safety_timers_disabled=False,event_count=len(events))
            if any(words[8+s]==0 for s in range(1,5)) or not row['stage5_suppressed']:raise RuntimeError('Missing actual stage stop evidence')
            save(recordfile,row);rows.append(row)
            if len(rows)%25==0:print('S3 actual ROS outputs',len(rows),'/',limit,flush=True)
        def stats(v):return dict(p50_us=float(np.percentile(v,50)),p99_us=float(np.percentile(v,99)),max_us=max(v))
        save(folder/'assessment.json',dict(qualified=False,qualification_limit='Development bench on fake hardware, no Gazebo/controller_manager fingerprint; does not replace required actual-controller qualification.',passed=len(rows)>=1000 and sum(r['boundary_within_05ms'] for r in rows)>=100,
            injections=len(rows),boundary_injections=sum(r['boundary_within_05ms'] for r in rows),
            smoothing_injections=sum(r['smoothing'] for r in rows),queued_injections=sum(r['queued'] for r in rows),
            original_after_decision=0,decision_to_latch=stats([r['decision_to_latch_us'] for r in rows]),
            latch_to_first_brake={str(s):stats([r['latch_to_first_brake_us'][str(s)] for r in rows]) for s in range(1,5)},
            native_sha256=meta['sha256'],native_safety_timers_disabled=False,
            scope='Real ROS production MPC/tracker output methods with native safety timers active, production Python limiter timer, actual unchanged stock controller on fake VelocityJointInterface; production continuity final commit/audit method with queued successors. No Gazebo/planner/visibility decision simulation.'))
        print('S3 actual ROS bench complete',len(rows),flush=True)
    finally:
        for child in children:
            if child.poll() is None:child.terminate()
        master.terminate()
        try:master.wait(timeout=8)
        except subprocess.TimeoutExpired:master.kill();master.wait()
        masterlog.close()
        # rosout may outlive a roslaunch parent. Clean only exact private
        # session markers, never a user or another experiment's ROS process.
        def owned():
            found=[];marker=('ROS_LOG_DIR='+str(folder/'roslog')).encode();master_uri=('ROS_MASTER_URI='+uri).encode()
            for proc in Path('/proc').glob('[0-9]*'):
                try:
                    values=(proc/'environ').read_bytes().split(b'\0')
                    if marker in values and master_uri in values and int(proc.name)!=os.getpid():found.append(int(proc.name))
                except (OSError,PermissionError):pass
            return found
        import signal
        before=owned()
        for pid in before:
            try:os.kill(pid,signal.SIGTERM)
            except ProcessLookupError:pass
        if before:time.sleep(1)
        for pid in owned():
            try:os.kill(pid,signal.SIGKILL)
            except ProcessLookupError:pass
        save(folder/'owned_cleanup.json',dict(before=before,remaining=owned()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=1000);p.add_argument('--cohort',default='actual_v1');a=p.parse_args();run(a.limit,a.cohort)
