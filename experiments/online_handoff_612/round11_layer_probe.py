"""Measure the real Gazebo ODE /clock on a fixed original case014 scene and stack prefix."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import xmlrpc.client

from round11_host import egl_probe,ogre_receipt,render_env,save,sha,snapshot

W=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(W/"src/arm_description/scripts"))
from render_sensor_urdf import render

ROOT=Path("/home/zhicheng/Project/CAREPlanner")
STUDY=Path("outputs/r1_unknown_task_lookahead_20261117")
REL=STUDY/"task_sweep_handoff/612_round11/a"
NAMES=("link2_sensor1","link2_sensor2","link3_sensor1","link3_sensor2","link4_sensor1","link4_sensor2","EE_sensor1","EE_sensor2")
JOINTS=("joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3")


def default_runtime(root):
    return root/".runtime_tmp/c620agclutter3/baseline/fixed/runtime"


def setup_env(rt,dest,mode,port):
    tmp=dest/"tmp";tmp.mkdir(parents=True,exist_ok=True)
    env=render_env(os.environ,mode)
    env.update(ROS_MASTER_URI="http://127.0.0.1:"+str(port),ROS_IP="127.0.0.1",ROS_HOSTNAME="127.0.0.1",
        GAZEBO_MASTER_URI="http://127.0.0.1:"+str(port+1),GAZEBO_MODEL_DATABASE_URI="",
        ROS_HOME=str(dest/"ros_home"),ROS_LOG_DIR=str(dest/"ros_log"),TMPDIR=str(tmp),
        ROS_PACKAGE_PATH=str(rt/"src")+":/opt/ros/noetic/share",CMAKE_PREFIX_PATH=str(rt/"devel")+":/opt/ros/noetic",
        PYTHONPATH=str(rt/"devel/lib/python3/dist-packages")+":/opt/ros/noetic/lib/python3/dist-packages",
        LD_LIBRARY_PATH=str(rt/"devel/lib")+":/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu",
        GAZEBO_PLUGIN_PATH=str(rt/"devel/lib")+":/opt/ros/noetic/lib:/usr/lib/x86_64-linux-gnu/gazebo-11/plugins",
        GAZEBO_MODEL_PATH="/usr/share/gazebo-11/models",
        CARE_SIM_SEED="2026112620",PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    return env


class Processes:
    def __init__(self,dest,env,cwd):
        self.dest=dest;self.env=env;self.cwd=cwd;self.children=[]

    def add(self,name,args,stdout=None):
        with (self.dest/(name+".log")).open("a") as log:
            proc=subprocess.Popen(args,env=self.env,cwd=self.cwd,stdout=log if stdout is None else stdout,
                                  stderr=log,start_new_session=True)
        self.children.append((name,proc));return proc

    def close(self):
        # External processes in the host slot never share these process groups.
        for _,proc in reversed(self.children):
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGINT)
                except ProcessLookupError:pass
        for _,proc in reversed(self.children):
            try:proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for _,proc in reversed(self.children):
            try:proc.wait(timeout=3)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        close_private_descendants(self.dest)


def close_private_descendants(folder):
    import psutil
    ros_home=str((folder/"ros_home").resolve())
    if not (folder/"inputs.json").is_file():raise ValueError("Unknown private simulation")
    traced=[]
    for p in psutil.process_iter(["pid","name","username"]):
        try:
            if p.pid==os.getpid() or p.environ().get("ROS_HOME")!=ros_home:continue
            traced.append(p)
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    pids={p.pid:p.name() for p in traced if p.is_running()}
    for p in traced:
        try:p.terminate()
        except psutil.NoSuchProcess:pass
    _,alive=psutil.wait_procs(traced,timeout=5.)
    for p in alive:
        try:
            if p.is_running() and p.environ().get("ROS_HOME")==ros_home:p.kill()
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    psutil.wait_procs(alive,timeout=2.)
    save(folder/"descendant_cleanup.json",dict(private_ros_home=ros_home,owned=pids,remaining=[
         p.pid for p in alive if p.is_running() and p.status()!=psutil.STATUS_ZOMBIE]))


def system_state():
    state=xmlrpc.client.ServerProxy(os.environ["ROS_MASTER_URI"]).getSystemState("/round11_window_probe")[2]
    return {kind:dict(group) for kind,group in zip(("publishers","subscribers","services"),state)}


def clock_measure(dest,layer,duration):
    import rospy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    rospy.init_node("round11_window_probe",anonymous=False,disable_signals=True)
    stamps=[];joint=[];frames=Counter();map_events=[]
    def onclock(msg):stamps.append((msg.clock.to_nsec(),time.monotonic_ns(),time.time_ns()))
    def onjoint(msg):joint.append((msg.header.stamp.to_nsec(),list(msg.position)))
    rospy.Subscriber("/clock",Clock,onclock,queue_size=16,tcp_nodelay=True)
    rospy.Subscriber("/care_arm/joint_states",JointState,onjoint,queue_size=1,tcp_nodelay=True)
    rospy.Subscriber("/care_planner/confidence_map/e3_summary",String,lambda m:map_events.append(m.data),queue_size=1)
    if layer in (1,2):
        # Match the eight real cloud consumers of fusion in the next layer.
        # AnyMsg avoids an artificial Python PointCloud2 deserialization workload.
        for name in NAMES:
            topic="/"+name+"/tof/cloud"
            rospy.Subscriber(topic,rospy.AnyMsg,lambda m,n=name:frames.update([n]),queue_size=1,buff_size=4*1024*1024,tcp_nodelay=True)
    if layer>=3:
        rospy.Subscriber("/care_planner/perception/valid_interval_tof_rays",rospy.AnyMsg,
                         lambda m:frames.update(["map_input"]),queue_size=1,buff_size=2**21,tcp_nodelay=True)
    deadline=time.monotonic()+65
    while not (len(joint)>=10 and stamps and (layer==0 or (layer in (1,2) and len(frames)==8) or
                                               (layer>=3 and frames["map_input"]>0 and map_events))):
        if time.monotonic()>deadline:
            save(dest/"readiness_error.json",dict(joint_frames=len(joint),frames=dict(frames),clock_frames=len(stamps),system=system_state()))
            raise RuntimeError("No live sensor, joint, map-input or physics clock")
        time.sleep(.05)
    start=stamps[-1][0];stable=start+2_000_000_000
    while stamps[-1][0]<stable:time.sleep(.02)
    graph=system_state();frames.clear();first=len(stamps)-1;s0,m0,u0=stamps[first]
    if layer in (1,2):required=set(NAMES)
    else:required=set()
    while stamps[-1][0]-s0<round(duration*1e9):
        if time.monotonic_ns()-stamps[-1][1]>10_000_000_000:raise RuntimeError("ODE /clock stopped")
        time.sleep(.04)
    samples=stamps[first:]
    idx=next(i for i,x in enumerate(samples) if x[0]-s0>=round(duration*1e9))
    samples=samples[:idx+1];s1,m1,u1=samples[-1]
    graph_after=system_state()
    def rgb(g):
        return {"/"+n+"/rgb/image_raw":g["subscribers"].get("/"+n+"/rgb/image_raw",[]) for n in NAMES[:6]}
    by_second=[]
    j=0
    for k in range(1,int(duration)+1):
        while j<len(samples)-1 and samples[j][0]<s0+k*1e9:j+=1
        by_second.append(dict(ros_ns=samples[j][0],monotonic_ns=samples[j][1],wall_ns=samples[j][2]))
    result=dict(duration_ros_s=(s1-s0)*1e-9,duration_wall_s=(m1-m0)*1e-9,rtf=(s1-s0)/(m1-m0),
                start=dict(ros_ns=s0,monotonic_ns=m0,wall_ns=u0),end=dict(ros_ns=s1,monotonic_ns=m1,wall_ns=u1),
                seconds=by_second,clock_samples=len(samples),physics_joint_samples=sum(s0<=s<=s1 for s,q in joint),
                rgb_subscribers_before=rgb(graph),rgb_subscribers_after=rgb(graph_after),
                graph_before=graph,graph_after=graph_after,subscribed_frames=dict(frames),all_depth_streams_observed=required.issubset(frames),
                map_summary_tail=map_events[-1:] if map_events else [])
    save(dest/"window.json",result)
    print("measured",layer,result["rtf"],flush=True)


def run(root,rt,mode,layer,duration,port,tag):
    dest=root/REL/"layers"/tag
    if (dest/"window.json").exists():return
    dest.mkdir(parents=True,exist_ok=True)
    env=setup_env(rt,dest,mode,port)
    if (dest/"before.json").exists():
        previous=dest/"before.json";previous.rename(dest/("before_incomplete_"+str(previous.stat().st_mtime_ns)+".json"))
    graphics=snapshot(dest/"before.json",env,mode)
    if graphics["competing_simulators"]:raise RuntimeError("Gazebo slot occupied")
    gz=Path.home()/".gazebo/ogre.log";old=gz.stat().st_mtime_ns if gz.exists() else 0
    robot=rt/"src/arm_description/urdf/Arm.urdf";filtered=dest/"spawn.urdf"
    filtered.write_bytes(render(robot.read_bytes(),enable_rgb=layer>=2,enable_depth=layer>=1))
    scene=root/STUDY/"baseline/fixed/scenes/height_clutter.world";mgr=Processes(dest,env,rt)
    cfg=root/STUDY/"graduated_initial_prior_100mm_map.yaml"
    save(dest/"inputs.json",dict(renderer=mode,layer=layer,world=str(scene),world_sha256=sha(scene),original_robot_sha256=sha(robot),
         spawned_robot_sha256=sha(filtered),depth_heads=8 if layer else 0,rgb_heads=6 if layer>=2 else 0,
         gpu_egl=json.loads(subprocess.check_output([sys.executable,"-B",str(Path(__file__).resolve()),"egl"],env=env,cwd=rt,text=True)),
         map_config_sha256=sha(cfg),sim_seed=env["CARE_SIM_SEED"],nominal_physics_step_s=.001))
    try:
        mgr.add("core",["roscore","-p",str(port)])
        for _ in range(150):
            try:
                if xmlrpc.client.ServerProxy(env["ROS_MASTER_URI"]).getPid("/round11_probe")[0]==1:break
            except OSError:pass
            time.sleep(.08)
        else:raise RuntimeError("Private ROS master did not start")
        mgr.add("world",["roslaunch","arm_description","gazebo_velocity_control.launch","gazebo_gui:=false","use_rviz:=false",
                       "use_command_watchdog:=true","apply_initial_joint_overrides:=false","robot_urdf:="+str(filtered),"world_file:="+str(scene)])
        if layer>=3:
            mgr.add("fusion",["roslaunch","care_confidence_map","tof_fusion_self_filter.launch"])
            mgr.add("map",["roslaunch","care_confidence_map","confidence_map.launch","config_file:="+str(cfg),
                          "body_prior_geometry_backend:=primitive"])
            mgr.add("rays",["/usr/bin/python3","-B",str(rt/"scripts/valid_ray_node.py"),"_trace:="+str(dest/"validated_rays.jsonl"),
                            "/care_planner/perception/task_tof_ray_observations:=/care_planner/perception/tof_ray_observations"])
        child=mgr.add("measure",[sys.executable,"-B",str(Path(__file__).resolve()),"measure",str(dest),str(layer),str(duration)])
        if child.wait()!=0:raise RuntimeError("See "+str(dest/"measure.log"))
        receipt=ogre_receipt(dest/"ogre.json",old,mode,layer>0)
        if layer and not receipt["mode_matches"]:raise RuntimeError("Missing actual OGRE renderer declaration")
        print(tag,json.loads((dest/"window.json").read_text())["rtf"],flush=True)
    finally:
        mgr.close();save(dest/"cleanup.json",dict(children={name:p.returncode for name,p in mgr.children},wall_ns=time.time_ns()))


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="egl":print(json.dumps(egl_probe()));sys.exit()
    if len(sys.argv)>1 and sys.argv[1]=="cleanup":close_private_descendants(Path(sys.argv[2]).resolve());sys.exit()
    if len(sys.argv)>1 and sys.argv[1]=="measure":
        clock_measure(Path(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]));sys.exit()
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",type=Path,default=ROOT)
    p.add_argument("--runtime",type=Path);p.add_argument("--renderers",nargs="+",default=["hardware","software"])
    p.add_argument("--layers",nargs="+",type=int,default=[0,1,2,3],choices=range(4))
    p.add_argument("--port",type=int,default=12961);p.add_argument("--seconds",type=float,default=60)
    p.add_argument("--suffix",default="");a=p.parse_args();base=a.workspace.resolve()
    for layer in a.layers:
        for mode in a.renderers:
            run(base,a.runtime or default_runtime(base),mode,layer,a.seconds,a.port,"layer"+str(layer)+"_"+mode+a.suffix)
