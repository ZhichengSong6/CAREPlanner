"""TB2 P3 candidate physical bench; qualification requires saved actual trials.

This module is not qualification evidence until executed and independently scored.

Only the upstream post-signoff JointTrajectory input is supplied by the bench.
The native tracker timers,100Hz limiter,stock controller and writeSim run.
Each trial enrolls a NEW immutable latch after the previous physical rest.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from xmlrpc.client import ServerProxy
import numpy as np
from round24_common import ROOT,WORKTREE,F0_SOURCE,OUT,TMP,STUDY,JOINTS,SWITCHES,sha,save
from collect_validation import prepare,port,terminate,Samples
from disk_accounting import watch,wait_ready
from start_gate import check

class StockBench:
    def __init__(self,cohort):
        self.folder=OUT/'P3/physical'/cohort/str(time.time_ns());self.children=[];self.logs=[];self.actors=[];self.sequence=0;self.cell=None;self.cell_lock=threading.Lock();self.publish_lock=threading.Lock()
    def spawn(self,name,args,extra=None):
        log=(self.folder/(name+'.log')).open('wb');self.logs.append(log)
        child=subprocess.Popen(args,env=dict(self.env,**(extra or {})),stdout=log,stderr=log,start_new_session=True);self.children.append(child)
        save(self.folder/'children.json',dict(pids=[p.pid for p in self.children],master_uri=self.uri))
        save(self.folder/(name+'_environment.json'),{k:v for k,v in dict(self.env,**(extra or {})).items() if k.startswith('CARE_') or k in ('ROS_MASTER_URI','ROS_NAMESPACE','ROS_LOG_DIR')});return child
    def __enter__(self):
        if (OUT/'TB2/contact_stop.json').exists():raise RuntimeError('A physical calibration/bench contact stop is retained')
        qualification=json.loads((OUT/'qualification/TB2_M.json').read_text())
        if not qualification.get('qualified') or qualification['role_sha256']['M']!=sha(OUT/'TB2/e_M.json'):raise RuntimeError('P2 must pass before a P3 physical bench')
        self.build=json.loads((OUT/'P3/actuation.json').read_text())
        if self.build['final_build_sha256']!=sha(OUT/'P3/final_build.json'):raise RuntimeError('Different frozen candidate actuation')
        self.final=json.loads((OUT/'P3/final_build.json').read_text());self.final_sha=sha(OUT/'P3/final_build.json')
        for role in('M','S'):
            if self.final['role_sha256'][role]!=sha(OUT/'TB2'/('e_'+role+'.json')):raise RuntimeError('Never pool physical trials across TB2 parameter tables')
        reader=json.loads((OUT/'qualification/TB2_M_reader.json').read_text())
        if reader.get('qualified')is not True or reader.get('online_library_sha256')!=self.final['actors']['online']['sha256']or reader.get('e_M_sha256')!=sha(OUT/'TB2/e_M.json'):
            raise RuntimeError('Physical bench must use the independently qualified final M reader')
        pending=json.loads((OUT/'qualification/TB2_M_pending21.json').read_text())
        if pending.get('qualified')is not True or pending.get('online_library_sha256')!=self.final['actors']['online']['sha256']or pending.get('full_pending21_history')is not True or pending.get('e_M_sha256')!=sha(OUT/'TB2/e_M.json'):
            raise RuntimeError('Actual full pending21ms M reader window not qualified')
        for name,record in self.final['actors'].items():
            if sha(record['file'])!=record['sha256']:raise RuntimeError('Frozen bench actor changed '+name)
        self.config=prepare(self.folder);watch('P3_'+self.folder.parent.name,self.folder);wait_ready()
        gate=check('calibration')
        if not gate['allowed']:raise RuntimeError(str(gate['reasons']))
        save(self.folder/'startup_gate.json',gate)
        self.uri='http://127.0.0.1:'+str(port())
        self.env=dict(os.environ,ROS_MASTER_URI=self.uri,ROS_IP='127.0.0.1',GAZEBO_MASTER_URI='http://127.0.0.1:'+str(port()),
            ROS_HOME=str(self.folder/'ros'),ROS_LOG_DIR=str(self.folder/'roslog'),GAZEBO_MODEL_DATABASE_URI='',
            ROS_PACKAGE_PATH=str(F0_SOURCE/'src')+':'+str(ROOT/'src')+':/opt/ros/noetic/share',
            CARE_POSITION_LIMIT_ENVELOPE='false',TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP))
        for key in ('ROS_HOSTNAME','DISPLAY','LD_PRELOAD'):self.env.pop(key,None)
        for flag in SWITCHES:self.env[flag]='false'
        (self.folder/'command_audit').mkdir()
        self.env.update(CARE_COMMAND_AUDIT_LOG='true',CARE_COMMAND_AUDIT_DIR=str(self.folder/'command_audit'),CARE_STOP_OUTPUT_LATCH='true',
            CARE_TB1_BENCH_ROOT=str(self.folder),CARE_TB1_BENCH_ENROLLMENT=str(self.folder/'active_enrollment.txt'),CARE_TB2_INLINE_MONITOR='true',CARE_TB2_INPUT_AUDIT_LOG='true',CARE_TB2_MONITOR_RENEWAL='true',CARE_TB2_LOCAL_RECOVERY='true')
        prefix=str(TMP.parent/'viscdf_round22/F0_prefix')
        self.env['LD_LIBRARY_PATH']=prefix+'/lib:/opt/ros/noetic/lib:'+self.env.get('LD_LIBRARY_PATH','')
        self.env['CMAKE_PREFIX_PATH']=prefix+':/opt/ros/noetic:'+self.env.get('CMAKE_PREFIX_PATH','')
        self.env['PYTHONPATH']=str(Path(self.final['actors']['limiter']['file']).parent)+':'+str(WORKTREE/'experiments/viscdf_round24')+':'+str(WORKTREE/'experiments/viscdf_round23')+':'+str(WORKTREE/'src/egocentric_arm_planner/scripts')+':'+self.env.get('PYTHONPATH','')
        os.environ.update(self.env);sys.path.insert(0,str(Path(self.final['actors']['limiter']['file']).parent))
        self.active=self.enroll(0)
        try:
            self.spawn('master',['roscore','-p',self.uri.rsplit(':',1)[1]])
            deadline=time.monotonic()+20
            while True:
                try:ServerProxy(self.uri).getPid('/tb1_p3');break
                except (OSError,ConnectionError):
                    if time.monotonic()>deadline:raise
                    time.sleep(.05)
            params={'/use_sim_time':True,'/trajectory_execution_manager_node':self.config['tracker'],'/joint_velocity_rate_limiter':self.config['limiter']}
            for key,value in params.items():
                if ServerProxy(self.uri).setParam('/tb1_p3',key,value)[0]!=1:raise RuntimeError('P3 parameter setup refused')
            self.spawn('gazebo',['roslaunch',str(self.folder/'gazebo.launch'),'use_command_watchdog:=false',
                'world_file:='+str(F0_SOURCE/'src/arm_description/worlds/maixsense_empty.world'),
                'robot_urdf:='+str(self.folder/'physics.urdf'),'gazebo_gui:=false','use_rviz:=false','apply_initial_joint_overrides:=false'],dict(LD_PRELOAD=self.build['stock_gate']))
            import rospy
            from gazebo_msgs.srv import SetModelConfiguration
            from trajectory_msgs.msg import JointTrajectory
            from sensor_msgs.msg import PointCloud2
            from std_msgs.msg import String
            rospy.init_node('round23_tb1_p3',disable_signals=True)
            self.samples=Samples(self.folder);self.committed=rospy.Publisher('/care_planner/execution/committed_trajectory',JointTrajectory,queue_size=1)
            self.negative=rospy.Publisher('/care_planner/execution/vbc_stop_request',String,queue_size=1)
            self.grid_pub=rospy.Publisher('/care_planner/diagnostics/tracking_evidence',PointCloud2,queue_size=1,latch=True)
            rospy.wait_for_service('/gazebo/set_model_configuration',30);self.reset=rospy.ServiceProxy('/gazebo/set_model_configuration',SetModelConfiguration)
            self.samples.wait(lambda:'joint' in self.samples.latest and Path(str(self.active)+'.stock_enrolled').exists(),30,'P3 physical stock enrollment')
            self.make_grid_template();self.grid_log=(self.folder/'grid_events.jsonl').open('x');self.grid_timer=rospy.Timer(rospy.Duration(.01),self.publish_grid)
            return self
        except BaseException:self.close();raise
    def enroll(self,index):
        from shared_stop_latch import create,SharedStopLatch
        from tb1_brake_channel import BrakeChannel
        latch=self.folder/'trials'/('%04d.latch'%index);latch.parent.mkdir(parents=True,exist_ok=True);create(latch)
        import tb2_epoch
        tb2_epoch.initialize(latch)
        channel=BrakeChannel(latch);stop=SharedStopLatch(str(latch),force=True)
        with stop.guard() as guard:channel.publish(guard,0,[0.]*7)
        channel.close();stop.close()
        pointer=self.folder/'active_enrollment.txt';temporary=pointer.with_suffix('.new')
        with temporary.open('w') as f:f.write(str(latch)+'\n');f.flush();os.fsync(f.fileno())
        os.replace(temporary,pointer);self.env['CARE_STOP_LATCH_FILE']=str(latch);os.environ['CARE_STOP_LATCH_FILE']=str(latch)
        self.env['CARE_TB1_ARM_FILE']=str(latch)+'.authority.json';os.environ['CARE_TB1_ARM_FILE']=self.env['CARE_TB1_ARM_FILE']
        return latch
    def make_grid_template(self):
        from sensor_msgs.msg import PointCloud2,PointField
        grid=PointCloud2();grid.height=38;grid.width=38;grid.point_step=63;grid.row_step=38*63;grid.is_dense=True
        grid.header.frame_id='base_link';grid.fields=[PointField(name,8*j,PointField.FLOAT64,1) for j,name in enumerate(('x','y','z','resolution'))]
        grid.fields.extend([PointField('state',32,PointField.UINT8,23),PointField('care_snapshot_version',55,PointField.UINT32,2)])
        self.grid_template=grid;data=bytearray(38*grid.row_step)
        import struct
        for x in range(38):
            for y in range(38):
                offset=x*grid.row_step+y*63;struct.pack_into('<4d',data,offset,-.95+.05*x,-.95+.05*y,0.,.05);data[offset+32:offset+55]=bytes([1]*23)
        self.grid_base=bytes(data)
    def publish_grid(self,event=None):
        with self.publish_lock:return self._publish_grid_locked()
    def _publish_grid_locked(self):
        import copy,struct,rospy
        if not hasattr(self,'grid_base'):return
        began=time.monotonic_ns()
        with self.cell_lock:cell=self.cell
        grid=copy.copy(self.grid_template);grid.header=copy.copy(self.grid_template.header);grid.header.stamp=rospy.Time.now();self.sequence+=1
        data=bytearray(self.grid_base)
        if cell is not None:
            x,y,z=np.unravel_index(cell,(38,38,23));data[x*grid.row_step+y*63+32+z]=0
        for x in range(38):
            for y in range(38):struct.pack_into('<II',data,x*grid.row_step+y*63+55,self.sequence&0xffffffff,self.sequence>>32)
        grid.data=bytes(data);self.grid_pub.publish(grid)
        record=dict(version=self.sequence,stamp_ns=grid.header.stamp.to_nsec(),unknown_cell=cell,
            publication_begin_mono_ns=began,publication_end_mono_ns=time.monotonic_ns())
        self.grid_log.write(json.dumps(record)+'\n');self.grid_log.flush();return record
    def inject(self,cell):
        # Keep stimulus assignment and its first map version atomic with the
        # background publisher, so the recorded injection is the first one.
        with self.publish_lock:
            with self.cell_lock:self.cell=cell
            return self._publish_grid_locked()
    def start_trial(self,index,q0,s2=True,s4=True):
        import rospy
        self.end_actors();self.inject(None)
        if index and hasattr(self,'active_index'):self.active=self.enroll(index)
        self.samples.wait(lambda:Path(str(self.active)+'.stock_enrolled').exists(),10,'P3 fresh stock latch at rest')
        if not self.reset('care_arm','robot_description',JOINTS,[0.]*7).success:raise RuntimeError('P3 canonical reset refused')
        self.samples.wait(lambda:max(abs(np.asarray(self.samples.latest['joint'][1:8])))<.00035 and max(abs(np.asarray(self.samples.latest['joint'][8:15])))<.0005,12,'P3 canonical rest')
        if not self.reset('care_arm','robot_description',JOINTS,q0).success:raise RuntimeError('P3 stimulus reset refused')
        self.samples.wait(lambda:max(abs(np.asarray(self.samples.latest['joint'][1:8])-q0))<.00035 and max(abs(np.asarray(self.samples.latest['joint'][8:15])))<.0005,12,'P3 stimulus rest')
        folder=self.folder/'trials'/('%04d'%index);folder.mkdir()
        (folder/'audit/snapshots').mkdir(parents=True);self.trial=folder
        self.samples.tracker={}
        primitive=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
        extra=dict(CARE_BRAKE_AWARE_MONITOR=str(s2).lower(),CARE_REALTIME_GLOBAL_STOP=str(s4).lower(),
            CARE_TB2_INLINE_MONITOR=str(s2).lower(),CARE_TB2_INPUT_AUDIT_LOG='true',CARE_TB2_MONITOR_RENEWAL=str(s2).lower(),CARE_TB2_LOCAL_RECOVERY='true',
            CARE_TB1_FK_URDF=str(primitive),CARE_TB1_PRIMITIVE_URDF=str(primitive),
            CARE_TB1_FIXED_MASK=str(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'),
            CARE_TB1_AUDIT_DIR=str(folder/'audit'),CARE_TB1_ARM_FILE=str(self.active)+'.authority.json',CARE_TB1_READY_FILE=str(folder/'ready.json'),
            CARE_PHYSICS_TRACE_FILE=str(self.folder/'physics.bin'),CARE_GLOBAL_STOP_FILE=str(folder/'bench_global_stop.json'),
            CARE_TB2_ONLINE_LIBRARY=self.final['actors']['online']['file'])
        for role in ('M','S'):
            p=OUT/'TB2'/('e_'+role+'.json');extra['CARE_TB2_'+role+'_PARAMETERS']=str(p);extra['CARE_TB2_'+role+'_SHA256']=sha(p)
        self.env.update(extra);os.environ.update(extra)
        tracker=self.spawn('%04d_tracker'%index,[self.final['actors']['tracker']['file'],'__name:=trajectory_execution_manager_node'])
        limiter=self.spawn('%04d_limiter'%index,['/usr/bin/python3',self.build['limiter'],'__name:=joint_velocity_rate_limiter'])
        self.actors=[tracker,limiter];self.tracker_pid=tracker.pid;self.limiter_pid=limiter.pid
        self.samples.wait(lambda:self.committed.get_num_connections()>0 and self.samples.tracker.get('execution_state') in ('IDLE','HOLD','STOPPED_HOLD','HOLDING','WAITING'),15,'P3 tracker subscription')
        identity=folder/'controller.json'
        # Reuse this already initialized ROS client, not a cached fingerprint.
        # Every trial still freshly reads ListControllers, all parameters,
        # physics settings, mapped stock/plugin libraries and their hashes.
        # The current P3 output gate is attested independently immediately below.
        if not hasattr(self,'controller_client'):
            import importlib.util
            spec=importlib.util.spec_from_file_location('_round24_live_controller_client',Path(__file__).with_name('controller_binding.py'))
            self.controller_client=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.controller_client)
        self.controller_client.live(identity,initialize_node=False,attest_output_gate=False)
        if not getattr(self,'binding_client_parity',False):
            legacy=folder/'controller.legacy_process.json'
            subprocess.run(['/usr/bin/python3',str(WORKTREE/'experiments/viscdf_round23/controller_binding.py'),'--live-output',str(legacy)],
                env=dict(self.env,CARE_COMMAND_AUDIT_LOG='false'),check=True,timeout=30)
            old=json.loads(legacy.read_text());new=json.loads(identity.read_text())
            if old['actual']!=new['actual']or old['actual_fingerprint']!=new['actual_fingerprint']:raise RuntimeError('Fresh controller binding clients disagree')
            save(folder/'controller_client_parity.json',dict(qualified=True,legacy_sha256=sha(legacy),existing_node_sha256=sha(identity),fingerprint=new['actual_fingerprint'],both_fresh_live_reads=True))
            self.binding_client_parity=True
        self.identity=json.loads(identity.read_text());maps=Path('/proc/%d/maps'%self.identity['gazebo_pid']).read_text()
        loaded=[line for line in maps.splitlines() if self.build['stock_gate'] in line]
        if not loaded or any('(deleted)' in line or int(line.split()[4])!=Path(self.build['stock_gate']).stat().st_ino for line in loaded):raise RuntimeError('P3 actual output gate inode differs')
        graph=ServerProxy(self.uri).getSystemState('/tb1_p3_chain')
        nodes=sorted({node for group in graph[2] for topic,names in group for node in names})
        if any('mpc' in node.lower() or 'b3' in node.lower() for node in nodes):raise RuntimeError('Forbidden node in actual P3 output chain')
        save(folder/'binding.json',dict(controller=self.identity['actual_fingerprint'],final_build_sha256=self.final_sha,nodes=nodes,actuation_build_sha256=sha(OUT/'P3/actuation.json')))
        if s4:
            subscribed=folder/'subscribed.json'
            self.env['CARE_TB2_SUBSCRIBED_FILE']=str(subscribed)
            self.env['CARE_TB2_WAIT_DIAGNOSTICS']='true'
            monitor=self.spawn('%04d_monitor'%index,[self.final['actors']['monitor']['file'],'__name:=tb2_monitor']);self.actors.append(monitor)
            self.samples.wait(lambda:subscribed.exists() or monitor.poll() is not None,20,'P3 monitor subscriptions installed')
            if monitor.poll() is not None:raise RuntimeError('P3 monitor exited during warm initialization')
        if s2:
            certificate=Path(str(self.active)+'.tb2_certificate.json')
            def warm():
                try:
                    row=json.loads(certificate.read_text());return row.get('safe')is True and 0<=rospy.Time.now().to_nsec()-row['decision_ns']<=5_000_000
                except (OSError,ValueError):return False
            self.samples.wait(warm,30,'Actual warm measured-state M forecast')
        authority=Path(str(self.active)+'.authority.json')
        from shared_stop_latch import SharedStopLatch
        enrollment=SharedStopLatch(str(self.active),force=True)
        try:
            with enrollment.guard()as guard:
                if guard.latched:raise RuntimeError('Cannot enroll a pre-latched bench trial')
                save(authority,dict(bench_only=True,sim_ns=rospy.Time.now().to_nsec(),final_build_sha256=self.final_sha))
        finally:enrollment.close()
        if s4:
            self.samples.wait(lambda:(folder/'ready.json').exists() or monitor.poll() is not None,20,'P3 monitor ready')
            if monitor.poll() is not None:raise RuntimeError('P3 monitor exited before readiness')
        self.active_index=index;self.actor_trial=folder;self.actor_audit=folder/'audit';return folder
    def continue_trial(self,index,q0):
        """Reuse actors only while latched at rest; production recovery stays mandatory.

        Pose setup is outside the injected trajectory and remains locked. Wait
        beyond the maximum50ms state age after setup before accepting a fresh
        measured-rest certificate. No stop marker or epoch is reset here.
        """
        import rospy
        from shared_stop_latch import SharedStopLatch
        if Path(self.env['CARE_GLOBAL_STOP_FILE']).exists():raise RuntimeError('Never reuse an actor episode with a global stop')
        latch=SharedStopLatch(str(self.active),force=True)
        try:
            with latch.guard()as stop:
                if not stop.latched or stop.words[24]:raise RuntimeError('Hot bench setup requires an intact latched output chain')
        finally:latch.close()
        self.samples.wait(lambda:max(abs(np.asarray(self.samples.latest['joint'][8:15])))<.0005,15,'Actual rest before reused-actor setup')
        self.inject(None)
        if not self.reset('care_arm','robot_description',JOINTS,q0).success:raise RuntimeError('Locked bench pose setup refused')
        begin=rospy.Time.now().to_nsec()
        self.samples.wait(lambda:rospy.Time.now().to_nsec()>=begin+60_000_000 and max(abs(np.asarray(self.samples.latest['joint'][1:8])-q0))<.00035 and max(abs(np.asarray(self.samples.latest['joint'][8:15])))<.0005,15,'Fresh measured rest beyond setup state-age horizon')
        folder=self.folder/'trials'/('%04d'%index);folder.mkdir();(folder/'audit').symlink_to(self.actor_audit,target_is_directory=True)
        save(folder/'actor_reuse.json',dict(final_build_sha256=self.final_sha,source_actor_trial=str(self.actor_trial),audit_stream=str(self.actor_audit),setup_completed_sim_ns=rospy.Time.now().to_nsec(),maximum_state_age_wait_ns=60_000_000,
            controller_fingerprint=self.identity['actual_fingerprint'],tracker_pid=self.tracker_pid,limiter_pid=self.limiter_pid,global_stop_file=self.env['CARE_GLOBAL_STOP_FILE'],local_stop_not_reset=True,production_recovery_required=True))
        self.trial=folder;self.active_index=index;return folder
    def end_actors(self):
        for actor in reversed(self.actors):terminate(actor)
        self.actors=[]
    def close(self):
        if hasattr(self,'grid_timer'):self.grid_timer.shutdown()
        if hasattr(self,'grid_log'):
            with self.publish_lock:self.grid_log.close()
        for child in reversed(self.children):terminate(child)
        marker=('ROS_LOG_DIR='+str(self.folder/'roslog')).encode();master=('ROS_MASTER_URI='+getattr(self,'uri','')).encode()
        def owned():
            rows=[]
            for proc in Path('/proc').glob('[0-9]*'):
                try:
                    env=(proc/'environ').read_bytes().split(b'\0')
                    if marker in env and master in env and int(proc.name)!=os.getpid():rows.append(int(proc.name))
                except (OSError,PermissionError):pass
            return rows
        before=owned()
        for sig in (signal.SIGTERM,signal.SIGKILL):
            for pid in owned():
                try:os.kill(pid,sig)
                except ProcessLookupError:pass
            if sig==signal.SIGTERM and before:time.sleep(1)
        save(self.folder/'cleanup.json',dict(before=before,remaining=owned(),ownership='Exact private ROS master AND log directory'))
        for log in self.logs:log.close()
    def __exit__(self,*args):self.close()
