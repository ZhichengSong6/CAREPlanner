"""Read-only attestation and emergency window supervisor, outside F0 policy."""
import atexit
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from xmlrpc.client import ServerProxy

import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2, JointState
from std_msgs.msg import Bool, String
from shared_stop_latch import SharedStopLatch
from round22_start_gate import assert_no_global_stop

_monitor=None
_state=None
_grid=None
_ready=False
_hold=None
_stop=None
_subs=[]
_token=0
_stop_start=None
_stationary=None
_native_negative_ns=None


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def folder():return Path(os.environ['CARE_ROUND22_WINDOW_DIR'])
def save(name,d):
    p=folder()/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,indent=2)+'\n');os.replace(t,p)
def state(m):
    global _state
    _state=m
def grid(m):
    global _grid
    _grid=m
def summary(m):
    global _ready
    if 'ready=1' in m.data:_ready=True
    with (folder()/'monitor_summary.jsonl').open('a') as f:
        f.write(json.dumps(dict(ros_ns=rospy.Time.now().to_nsec(),wall_ns=time.time_ns(),summary=m.data))+'\n')
def tracker(m):
    global _token
    match=re.search(r'\bexecution_stamp_ns=(\d+)',m.data)
    if match:_token=int(match.group(1))
    if os.environ.get('CARE_ROUND22_STACK')=='F0' and _native_negative_ns is not None:
        fields=dict(x.split('=',1) for x in m.data.split() if '=' in x)
        stamp=int(fields.get('sample_ros_ns','0'))
        if stamp>=_native_negative_ns and fields.get('execution_state')=='EXECUTING' and fields.get('source')=='active_trajectory':
            latch=SharedStopLatch(force=True)
            with latch.guard() as gate:gate.record(2,1,stamp)
            latch.close()
            with (folder()/'f0_after_negative.jsonl').open('a') as f:
                f.write(json.dumps(dict(native_emitter_sample_ns=stamp,negative_receipt_sim_ns=_native_negative_ns,summary=m.data))+'\n')
def native_prediction(m):
    global _native_negative_ns
    if os.environ.get('CARE_ROUND22_STACK')!='F0':return
    fields=dict(x.split('=',1) for x in m.data.split() if '=' in x)
    # Only an execution prediction, never an uncommitted proposal, has stop authority.
    if fields.get('trajectory_source')!='predicted' or fields.get('has_violation')!='1':return
    try:negative=float(fields['primitive_signed_distance_m'])<.005
    except (KeyError,ValueError):return
    if not negative:return
    now=rospy.Time.now().to_nsec()
    if _native_negative_ns is None:_native_negative_ns=now
    latch=SharedStopLatch(force=True)
    with latch.guard() as gate:gate.trip_if_below(-1.,.005,now,0)
    latch.close()
    with (folder()/'f0_native_negative.jsonl').open('a') as f:
        f.write(json.dumps(dict(receipt_sim_ns=now,wall_ns=time.time_ns(),summary=m.data,
            timing_scope='Native message has no decision-emission timestamp; receiver time is retained explicitly.'))+'\n')
def cleanup():
    if _monitor is not None and _monitor.poll() is None:
        _monitor.terminate()
        try:_monitor.wait(timeout=3)
        except subprocess.TimeoutExpired:_monitor.kill();_monitor.wait()


def attest():
    manifest=json.loads(Path(os.environ['CARE_ROUND22_NATIVE_MANIFEST']).read_text())
    master=ServerProxy(os.environ['ROS_MASTER_URI']);records={}
    nodes={'/local_sparse_scp_planner_node':'local_sparse_scp_planner_node',
           '/trajectory_vbc_selector_node':'trajectory_vbc_selector_temporal_cluster_node',
           '/execution_vbc_audit/trajectory_vbc_selector_node':'trajectory_vbc_selector_temporal_cluster_node',
           '/confidence_map_node':'confidence_map_node','/gazebo':'libcare_velocity_controller.so',
           '/trajectory_execution_manager_node':'trajectory_execution_manager_node'}
    expected={Path(k).name:v['sha256'] for k,v in manifest['binaries'].items()}
    if os.environ['CARE_ROUND22_STACK']=='F0':
        nodes['/gazebo']='libvelocity_controllers.so'
        expected['libvelocity_controllers.so']='2ea5870637e13d4ae7f17bfea992be95f9f91e577f45ea08b33c0e2c4e7fe7c6'
    for name,binary in nodes.items():
        answer=master.lookupNode('/round22_attestation',name)
        if answer[0]!=1:raise RuntimeError('Required live node absent '+name)
        pid=ServerProxy(answer[2]).getPid('/round22_attestation')[2]
        if name=='/gazebo':
            paths={line.split()[-1] for line in Path('/proc/'+str(pid)+'/maps').read_text().splitlines()
                   if line.split() and line.split()[-1].endswith('/'+binary)}
            if len(paths)!=1:raise RuntimeError('Controller library attribution ambiguous')
            path=Path(paths.pop())
        else:path=Path('/proc/'+str(pid)+'/exe').resolve()
        observed=digest(path)
        if observed!=expected[binary]:raise RuntimeError('Live native fingerprint mismatch '+name)
        records[name]=dict(pid=pid,file=str(path),sha256=observed)
    # Check the actual ROS parameter values rather than a launch-file promise.
    params=rospy.get_param('/')
    accelerations={}
    def walk(obj,path=''):
        if isinstance(obj,dict):
            names=['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']
            if 'accel' in path and all(j in obj for j in names):accelerations[path]=[obj[j] for j in names]
            for k,v in obj.items():walk(v,path+'/'+k)
        elif isinstance(obj,list) and len(obj)==7 and 'accel' in path:
            accelerations[path]=obj
    walk(params)
    required=[3.,3.,4.,4.,6.,6.,6.]
    if not accelerations or any(list(v)!=required for v in accelerations.values()):
        raise RuntimeError('Frozen acceleration mismatch '+repr(accelerations))
    save('live_attestation.json',dict(nodes=records,acceleration_parameters=accelerations,
         native_manifest_sha256=digest(os.environ['CARE_ROUND22_NATIVE_MANIFEST']),
         scientific_flags={n:os.environ.get(n,'false') for n in ('CARE_BRAKE_AWARE_SIGNOFF','CARE_BRAKE_AWARE_MONITOR',
             'CARE_STOP_OUTPUT_LATCH','CARE_REALTIME_GLOBAL_STOP','CARE_VISCDF_AUDIT_LOG','CARE_VISCDF_ONLY_VIEW_SEARCH')}))


def prearm():
    global _monitor,_hold,_stop,_subs
    assert_no_global_stop(os.environ['CARE_GLOBAL_STOP_FILE'])
    live=folder().parents[1]/'disk/live.json';d=json.loads(live.read_text())
    if time.time_ns()-d['wall_ns']>15e9 or d['project_upper_bytes']+11e9>100e9 or d['project_upper_bytes']>92e9:
        raise RuntimeError('Fresh disk budget missing before task arm')
    _hold=rospy.Publisher('/care_planner/execution_gcdf/hard_hold',Bool,queue_size=1,latch=True)
    _stop=rospy.Publisher('/care_planner/execution/vbc_stop_request',String,queue_size=10)
    _subs=[rospy.Subscriber('/care_arm/joint_states',JointState,state,queue_size=1),
        rospy.Subscriber('/care_planner/diagnostics/tracking_evidence',PointCloud2,grid,queue_size=1),
        rospy.Subscriber('/care_planner/execution/b3_monitor_summary',String,summary,queue_size=100),
        rospy.Subscriber('/care_planner/execution/tracker_summary',String,tracker,queue_size=100),
        rospy.Subscriber('/care_planner/execution_vbc/summary',String,native_prediction,queue_size=100)]
    deadline=time.monotonic()+40
    while _state is None or _grid is None:
        if time.monotonic()>deadline:raise RuntimeError('Native bootstrap state/grid unavailable')
        time.sleep(.01)
    wire=_grid
    fields={f.name:f for f in wire.fields}
    if 'state' not in fields or fields['state'].count!=23 or wire.width!=38 or wire.height!=38:
        raise RuntimeError('Native grid schema mismatch')
    raw=np.frombuffer(wire.data,np.uint8).reshape(wire.height,wire.row_step)
    cells=np.ndarray((38,38,23),np.uint8,buffer=raw,offset=fields['state'].offset,
                     strides=(wire.row_step,wire.point_step,1)).copy()
    np.save(folder()/'initial_native_state.npy',cells)
    q=dict(zip(_state.name,_state.position));joints=['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']
    if max(abs(q[j]) for j in joints)>1e-4:raise RuntimeError('Nonzero task start needs a reconstructed native prior')
    # Fixed mount mask is a distinct rule, not extra start-free volume.
    count=int(np.sum(cells==1))
    if count!=1227:raise RuntimeError('Diagnostic prior is not exactly1227 cells: '+str(count))
    save('bootstrap.json',dict(q=[q[j] for j in joints],free_cells=count,grid_stamp_ns=wire.header.stamp.to_nsec()))
    attest()
    # Enroll the external supervisor after native bootstrap and before task arm.
    arm=Path(os.environ['CARE_B3_ARM_FILE'])
    with arm.open('x') as f:json.dump(dict(ros_ns=rospy.Time.now().to_nsec(),wall_ns=time.time_ns()),f)
    env=dict(os.environ)
    if env['CARE_ROUND22_STACK']=='F0':
        env.update(CARE_STOP_OUTPUT_LATCH='true',CARE_REALTIME_GLOBAL_STOP='true',CARE_BRAKE_AWARE_MONITOR='false')
    log=(folder()/'live_monitor.log').open('wb')
    _monitor=subprocess.Popen([env['CARE_ROUND22_MONITOR_BINARY']],env=env,stdout=log,stderr=log,start_new_session=True)
    atexit.register(cleanup);rospy.on_shutdown(cleanup)
    deadline=time.monotonic()+20
    while not _ready:
        if _monitor.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Live safety monitor not ready')
        time.sleep(.005)
    latch=SharedStopLatch(force=True)
    with latch.guard() as gate:
        if gate.latched:raise RuntimeError('Safety latch is already set before task arm; no reset')
    latch.close();assert_no_global_stop(os.environ['CARE_GLOBAL_STOP_FILE'])
    save('prearm_complete.json',dict(ros_ns=rospy.Time.now().to_nsec(),wall_ns=time.time_ns(),monitor_pid=_monitor.pid))


def poll_stop():
    global _stop_start,_stationary
    if _monitor is None:return False
    marker=Path(os.environ['CARE_GLOBAL_STOP_FILE'])
    failed=_monitor.poll() is not None
    if failed and not marker.exists():
        # Loss of the supervisor ends this window and forbids further starts.
        # This is a diagnostic abort, kept distinct from a measured safety violation.
        try:
            with marker.open('x') as f:json.dump(dict(reason='safety_supervisor_exited',wall_ns=time.time_ns()),f)
        except FileExistsError:pass
    if not marker.exists():return False
    now=rospy.Time.now().to_sec()
    if _stop_start is None:
        _stop_start=now
        latch=SharedStopLatch(force=True)
        with latch.guard() as gate:gate.trip_if_below(float('nan'),.005,rospy.Time.now().to_nsec(),0)
        latch.close()
        # Revoke only task producers. Native tracker/controller safety timers stay alive.
        import rosnode
        rosnode.kill_nodes(['/local_sparse_scp_planner_node','/optimized_trajectory_continuity'])
    _hold.publish(Bool(data=True))
    if _token:_stop.publish(String(data='execution_stamp_ns='+str(_token)))
    if _state is not None and len(_state.velocity)==7 and max(abs(v) for v in _state.velocity)<.001:
        if _stationary is None:_stationary=now
    else:_stationary=None
    return bool((_stationary is not None and now-_stationary>=.05) or now-_stop_start>=2.)
