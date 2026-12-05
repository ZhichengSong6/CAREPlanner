"""Round24 external prearm/stop observer, native safety nodes remain active."""
import atexit
import json
import os
from pathlib import Path
import subprocess
import time
from xmlrpc.client import ServerProxy
import numpy as np
import rospy
from sensor_msgs.msg import JointState,PointCloud2
from std_msgs.msg import Bool,String
from round22_common import OUT,WORKTREE,ROOT,DISK,sha,save

_state=None;_grid=None;_token=0;_ready=False;_monitor=None;_subs=[];_hold=None;_stop=None;_stationary=None;_stop_start=None
def folder():return Path(os.environ['CARE_ROUND24_WINDOW_DIR'])
def state(m):
    global _state
    _state=m
def grid(m):
    global _grid
    _grid=m
def tracker(m):
    global _token
    fields=dict(x.split('=',1) for x in m.data.split() if '=' in x)
    if 'execution_stamp_ns' in fields:_token=int(fields['execution_stamp_ns'])
def ready(m):
    global _ready
    _ready='ready=1' in m.data
def cleanup():
    if _monitor is not None and _monitor.poll() is None:
        _monitor.terminate()
        try:_monitor.wait(timeout=4)
        except subprocess.TimeoutExpired:_monitor.kill();_monitor.wait()

def assert_can_arm():
    if (OUT/'online_stop.json').exists() or (folder()/'diagnostic_abort.json').exists():
        raise RuntimeError('Stop/diagnostic abort retained before actual task arm')
    if not _ready or _monitor is None or _monitor.poll() is not None:
        raise RuntimeError('External supervisor not ready/alive at task arm')
    live=json.loads((folder()/'supervisor_live.json').read_text())
    age=rospy.Time.now().to_nsec()-live['checked_physics_ns']
    if not live.get('ready') or not 0<=age<=200_000_000:
        raise RuntimeError('External physics evidence not current at task arm')

def arm_record(event,**extra):
    row=dict(event=event,sim_ns=rospy.Time.now().to_nsec(),monotonic_ns=time.monotonic_ns(),wall_ns=time.time_ns(),**extra)
    with (folder()/'arm_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())

def before_arm():
    arm_record('before_arm')
    if os.environ.get('CARE_REHEARSAL_KIND')=='R-A':
        target=folder()/'diagnostic_abort.json'
        with target.open('x') as f:
            json.dump(dict(reason='rehearsal_abort_before_arm',diagnostic_abort=True,sim_ns=rospy.Time.now().to_nsec(),wall_ns=time.time_ns()),f)
            f.flush();os.fsync(f.fileno())
        _hold.publish(Bool(data=True));arm_record('diagnostic_injected')
    assert_can_arm()

def arm_emitted():
    arm_record('arm_emitted')

def attest():
    subprocess.run(['/usr/bin/python3',str(WORKTREE/'experiments/viscdf_round24/controller_binding.py'),
        '--live-output',str(folder()/'controller_fingerprint.json')],check=True,timeout=65)
    build=json.loads(Path(os.environ['CARE_ROUND11_NATIVE_BUILD']).read_text())
    expected={Path(k).name:v['sha256'] for k,v in build['binaries'].items()}
    master=ServerProxy(os.environ['ROS_MASTER_URI']);nodes={}
    for name,binary in [('/local_sparse_scp_planner_node','local_sparse_scp_planner_node'),
        ('/trajectory_execution_manager_node','trajectory_execution_manager_node'),
        ('/trajectory_vbc_selector_node','trajectory_vbc_selector_temporal_cluster_node'),
        ('/execution_vbc_audit/trajectory_vbc_selector_node','trajectory_vbc_selector_temporal_cluster_node'),
        ('/confidence_map_node','confidence_map_node')]:
        answer=master.lookupNode('/round24_prearm',name)
        if answer[0]!=1:raise RuntimeError('Missing native node '+name)
        pid=ServerProxy(answer[2]).getPid('/round24_prearm')[2];p=Path('/proc')/str(pid)/'exe'
        observed=sha(p)
        if observed!=expected[binary]:raise RuntimeError('Live binary mismatch '+name)
        nodes[name]=dict(pid=pid,sha256=observed,file=str(p.resolve()))
    params=rospy.get_param('/');accel={}
    def walk(obj,path=''):
        if isinstance(obj,dict):
            joints=['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']
            if 'accel' in path and all(j in obj for j in joints):accel[path]=[obj[j] for j in joints]
            for k,v in obj.items():walk(v,path+'/'+k)
        elif isinstance(obj,list) and len(obj)==7 and 'accel' in path:accel[path]=obj
    walk(params)
    if not accel or any(v!=[3.,3.,4.,4.,6.,6.,6.] for v in accel.values()):raise RuntimeError('Frozen acceleration mismatch')
    save(folder()/'live_attestation.json',dict(nodes=nodes,acceleration_parameters=accel,native_manifest_sha256=sha(os.environ['CARE_ROUND11_NATIVE_BUILD'])))

def prearm():
    global _monitor,_hold,_stop,_subs
    if (OUT/'online_stop.json').exists():raise RuntimeError('Round24 global stop retained')
    deadline=time.monotonic()+180;disk_wait_began=None
    while True:
        from disk_accounting import reasons
        d=json.loads((DISK/'live.json').read_text());healthy=not reasons(d) and d.get('watch_tag')==folder().name
        budget=d['project_upper_bytes'] is not None and d['project_upper_bytes']+11.3e9<=100e9 and d['project_upper_bytes']<=92e9
        if healthy and budget:break
        if disk_wait_began is None:disk_wait_began=time.time_ns()
        if time.monotonic()>deadline:raise RuntimeError('Disk monitoring/start gate did not recover before deadline')
        time.sleep(.05)
    save(folder()/'prearm_disk.json',dict(disk=d,wait_began_wall_ns=disk_wait_began,qualified_wall_ns=time.time_ns()))
    _hold=rospy.Publisher('/care_planner/execution_gcdf/hard_hold',Bool,queue_size=1,latch=True)
    _stop=rospy.Publisher('/care_planner/execution/vbc_stop_request',String,queue_size=10)
    _subs=[rospy.Subscriber('/care_arm/joint_states',JointState,state,queue_size=1),
        rospy.Subscriber('/care_planner/diagnostics/tracking_evidence',PointCloud2,grid,queue_size=1),
        rospy.Subscriber('/care_planner/execution/tracker_summary',String,tracker,queue_size=100),
        rospy.Subscriber('/care_planner/execution/round24_supervisor',String,ready,queue_size=10)]
    deadline=time.monotonic()+40
    while _state is None or _grid is None:
        if time.monotonic()>deadline:raise RuntimeError('Native bootstrap state/grid unavailable')
        time.sleep(.01)
    q=dict(zip(_state.name,_state.position));joints=['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']
    if max(abs(q[j]) for j in joints)>1e-4:raise RuntimeError('Nonzero start requires rebuilt prior')
    f={v.name:v for v in _grid.fields};field=f['state']
    if (_grid.height,_grid.width,field.count)!=(38,38,23):raise RuntimeError('Unexpected prior grid')
    cells=np.ndarray((38,38,23),np.uint8,buffer=_grid.data,offset=field.offset,strides=(_grid.row_step,_grid.point_step,1)).copy()
    count=int(np.count_nonzero(cells==1))
    if count!=1227:raise RuntimeError('Diagnostic prior not exactly1227: '+str(count))
    np.save(folder()/'initial_native_state.npy',cells)
    save(folder()/'bootstrap.json',dict(q=[q[j] for j in joints],free_cells=count,grid_stamp_ns=_grid.header.stamp.to_nsec()))
    attest()
    # The child subscribes after this point. Retain the parent's last actual
    # published map to cover the physical interval preceding its first callback.
    import io
    seed=_grid;stream=io.BytesIO();seed.serialize(stream)
    stamp=rospy.Time.now().to_nsec()
    if seed.header.stamp.to_nsec()>stamp:raise RuntimeError('Supervisor seed map is future-dated')
    seedfile=folder()/'supervisor_initial_grid.rosmsg'
    with seedfile.open('xb') as f:f.write(stream.getvalue());f.flush();os.fsync(f.fileno())
    with (folder()/'monitor_arm.json').open('x') as f:
        json.dump(dict(ros_ns=stamp,wall_ns=time.time_ns(),grid_file=str(seedfile),grid_stamp_ns=seed.header.stamp.to_nsec(),grid_sha256=sha(seedfile)),f)
        f.flush();os.fsync(f.fileno())
    log=(folder()/'external_supervisor.log').open('wb')
    _monitor=subprocess.Popen(['/usr/bin/python3',str(WORKTREE/'experiments/viscdf_round24/window_supervisor.py')],stdout=log,stderr=log,start_new_session=True)
    atexit.register(cleanup);rospy.on_shutdown(cleanup)
    deadline=time.monotonic()+20
    while not _ready:
        if _monitor.poll() is not None or time.monotonic()>deadline or (folder()/'diagnostic_abort.json').exists():raise RuntimeError('External safety supervisor not ready')
        time.sleep(.005)
    assert_can_arm()
    save(folder()/'prearm_complete.json',dict(ros_ns=rospy.Time.now().to_nsec(),wall_ns=time.time_ns(),monitor_pid=_monitor.pid))

def poll_stop():
    global _stationary,_stop_start
    if _monitor is None:return False
    marker=OUT/'online_stop.json'
    if _monitor.poll() is not None and not marker.exists():
        # Loss of a diagnostic observer aborts this window. Only measured hard
        # safety events belong in the round-wide safety-stop channel.
        diagnostic=folder()/'diagnostic_abort.json'
        try:
            with diagnostic.open('x') as f:
                json.dump(dict(reason='external_supervisor_exited',wall_ns=time.time_ns(),diagnostic_abort=True),f)
                f.flush();os.fsync(f.fileno())
        except FileExistsError:pass
    if not marker.exists() and not (folder()/'diagnostic_abort.json').exists():return False
    now=rospy.Time.now().to_sec()
    if _stop_start is None:
        _stop_start=now
        import rosnode
        rosnode.kill_nodes(['/local_sparse_scp_planner_node','/optimized_trajectory_continuity'])
    _hold.publish(Bool(data=True))
    if _token:_stop.publish(String(data='execution_stamp_ns='+str(_token)))
    if _state is not None and len(_state.velocity)==7 and max(abs(v) for v in _state.velocity)<.001:
        if _stationary is None:_stationary=now
    else:_stationary=None
    return bool((_stationary is not None and now-_stationary>=.05) or now-_stop_start>=2.)
