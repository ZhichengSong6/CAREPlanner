#!/usr/bin/env python3
# Round22 calibration instrumentation, derived from the retained physical bench.
# Pins F0 tracker/limiter sources and an explicitly selected expiring actuator.
# Live inventory later showed XG/F0 uses the stock ROS velocity controller.
# These trials alone therefore do NOT qualify actual F0 tracking/stopping.
# B3/live_binding_audit.json records that failed requirement. No task imports.
"""Collect physical start/stop trials on a private, empty Gazebo, or score their measured streams."""

import argparse
from contextlib import ExitStack
import fcntl
import shlex
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from xml.etree import ElementTree as ET
from xmlrpc.client import ServerProxy

import numpy as np

from common import F0_SOURCE, WORKTREE
W = F0_SOURCE
ARCHIVE = Path("/home/zhicheng/Project/CAREPlanner/.worktrees/online-planner-612")
sys.path.insert(0, str(ARCHIVE / "scripts"))
sys.path.insert(0, str(ARCHIVE / "experiments/online_handoff_612"))
from brake_start_trials import (
    MODEL,
    STUDY,
    RobotGeometry,
    design,
    profile,
    read,
    screen_design,
)

from calibrate_tracking_envelope import save_json, sha

DESIRED = "/care_planner/execution/tracker_velocity_desired"
PREFIX = "/care_arm/arm_group_velocity_controller/"
STAMPED = PREFIX + "command_stamped"
INPUT = "/care_planner/execution/committed_trajectory"
STOP = "/care_planner/execution/vbc_stop_request"
SUMMARY = "/care_planner/execution/tracker_summary"
REF = "/care_planner/execution/reference_state"
ACT = "/care_arm/joint_states"
CONTROLLER = "care_velocity_controller/ExpiringJointVelocityController"
FORBIDDEN = (
    "local_sparse_scp_planner",
    "final_executable_gcdf",
    "projector_node",
    "confidence_map_node",
    "trajectory_vbc_selector",
    "vbc_blocker_aware",
    "predicted_vbc_auditor",
    "safety_supervisor",
    "online_planner",
    "obstacle_mpc",
    "waypoint_generator",
)
PLANNER_EXES = {
    "local_sparse_scp_planner_node",
    "local_sparse_scp_planner",
    "phase1_planner_node",
    "trajectory_vbc_selector_temporal_cluster_node",
    "confidence_map_node",
}


def require_no_task(nodes):
    bad = [
        n
        for n in nodes
        if (
            any(key in n.lower() for key in FORBIDDEN)
            or n.lower().split("/")[-1] == "planner"
            or n.lower().split("/")[-1].endswith(("_planner", "planner_node"))
        )
    ]
    if bad:
        raise RuntimeError("Task/planning/map nodes present: " + repr(bad))


def host_tasks():
    for name in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = name.read_bytes().split(b"\0")
        except (OSError, PermissionError):
            continue
        parts = [p.decode(errors="replace") for p in args]
        if (
            len(parts) > 2
            and any(Path(p).name == "rosmaster" for p in parts[:2])
            and "-p" in parts
        ):
            port_index = parts.index("-p") + 1
            if port_index < len(parts) and parts[port_index].isdigit():
                require_no_task(master_nodes("http://127.0.0.1:" + parts[port_index]))
        if args and any(
            os.path.basename(a.decode(errors="replace")) in PLANNER_EXES
            for a in args[:2]
        ):
            raise RuntimeError(
                "A physical task/planner process is already running: " + str(name)
            )


def master_nodes(uri):
    old = socket.getdefaulttimeout()
    try:
        socket.setdefaulttimeout(1.0)
        api = ServerProxy(uri)
        _, _, graph = api.getSystemState("/brake_start_calibration_preflight")
        return sorted(
            {n for resources in graph for _, owners in resources for n in owners}
        )
    except (ConnectionRefusedError, ConnectionResetError):
        return []
    finally:
        socket.setdefaulttimeout(old)


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def kill_own(p):
    if p.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, 4), (signal.SIGTERM, 2), (signal.SIGKILL, 1)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            pass


def private_process(proc, expected):
    try:
        pid = int(proc.name)
        if pid == os.getpid() or proc.stat().st_uid != os.getuid():
            return None
        if not expected.issubset((proc / "environ").read_bytes().split(b"\0")):
            return None
        # The executable name in /proc/PID/stat may contain parentheses.
        raw = (proc / "stat").read_text()
        fields = raw.rsplit(") ", 1)[1].split()
        if fields[0] in ("Z", "X"):
            return None
        return dict(pid=pid, pgrp=int(fields[2]), start_ticks=int(fields[19]),
                    comm=(proc / "comm").read_text().strip())
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def cleanup_private_session(session, uri):
    log_dir = str(session / "roslog")
    expected = {os.fsencode("ROS_LOG_DIR=" + log_dir), os.fsencode("ROS_MASTER_URI=" + uri)}

    def matching():
        matches = (private_process(p, expected) for p in Path("/proc").glob("[0-9]*"))
        return [p for p in matches if p is not None]

    signalled = []
    live = matching()
    for sig, delay in ((signal.SIGINT, 3), (signal.SIGTERM, 2), (signal.SIGKILL, 1)):
        deadline = time.monotonic() + delay
        sent = set()
        while live:
            for row in live:
                key = (row["pid"], row["start_ticks"])
                if key in sent:
                    continue
                # A roslaunch grandchild may create a separate group. Signal only
                # the same live PID + creation time with both private ROS markers.
                path = Path("/proc") / str(row["pid"])
                if private_process(path, expected) == row:
                    try:
                        os.kill(row["pid"], sig)
                    except ProcessLookupError:
                        continue
                    sent.add(key)
                    signalled.append(dict(row, signal=sig.name))
            time.sleep(0.05)
            live = matching()
            if time.monotonic() >= deadline:
                break
        if not live:
            break
    result = dict(ros_log_dir=log_dir, private_ros_uri=uri, signalled=signalled,
                  remaining=live)
    save_json(session / "process_cleanup.json", result)
    if live:
        raise RuntimeError("Private calibration processes survived cleanup: " + str(live))
    return result


def exit_on_termination(signum, frame):
    signal.signal(signum, signal.SIG_IGN)
    raise SystemExit(128 + signum)


def private_launch(root, out, design_data, ids, cohort, attempt):
    if os.environ.get("G1_PRIVATE_SIM") == "1":
        raise RuntimeError("Nested private Gazebo is not permitted")
    previous = os.environ.get("ROS_MASTER_URI", "http://127.0.0.1:11311")
    host_tasks()
    require_no_task(master_nodes(previous))
    session = (
        out
        / cohort
        / "sessions"
        / (time.strftime("%Y%m%dT%H%M%S") + "_" + str(os.getpid()))
    )
    session.mkdir(parents=True)
    # Remove rendering/sensor observers alone. All rigid bodies, collisions,
    # friction, inertias, joints, transmissions and the Gazebo ros_control plugin persist.
    robot = W / "src/arm_description/urdf/Arm.urdf"
    tree = ET.parse(robot)
    removed = []
    for node in tree.getroot().iter("gazebo"):
        for sub in list(node):
            if sub.tag == "sensor" or (
                sub.tag == "plugin" and sub.get("name") == "research_body_observer"
            ):
                removed.append([node.get("reference"), sub.get("name")])
                node.remove(sub)
    source = WORKTREE / "experiments/viscdf_round22/brake_start_physics.cpp"
    library = session / "libbrake_start_physics_trace.so"
    options = shlex.split(
        subprocess.check_output(
            ["pkg-config", "--cflags", "--libs", "gazebo"], text=True
        )
    )
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            str(source),
            "-o",
            str(library),
            *options,
        ],
        check=True,
    )
    slot = ET.SubElement(tree.getroot(), "gazebo")
    sensor = ET.SubElement(
        slot,
        "plugin",
        {"name": "brake_start_physical_recorder", "filename": str(library)},
    )
    ET.SubElement(sensor, "trace_file").text = str(session / "physics.bin")
    physics = session / "arm_physics.urdf"
    tree.write(physics, encoding="utf-8", xml_declaration=True)
    world = W / "src/arm_description/worlds/maixsense_empty.world"
    tracker = root / ".runtime_tmp/c616_f3_native/trajectory_execution_manager_node"
    diagnostic_tracker=os.environ.get('CARE_CALIBRATION_TRACKER_FILE')
    if diagnostic_tracker:
        if os.environ.get('CARE_DIAGNOSTIC_RUN')!='true':
            raise RuntimeError('A rebuilt calibration tracker is diagnostic only')
        tracker=Path(diagnostic_tracker)
    limiter = (
        W / "src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py"
    )
    config = W / "src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml"
    diagnostic_config = design_data.get("diagnostic_tracking_config")
    if diagnostic_config:
        if (os.environ.get("CARE_DIAG_FROZEN_ACCEL") != "true" or
                os.environ.get("CARE_DIAGNOSTIC_RUN") != "true"):
            raise RuntimeError("Frozen acceleration calibration is diagnostic and defaults off")
        config = Path(diagnostic_config)
        if sha(config) != design_data.get("diagnostic_tracking_config_sha256"):
            raise ValueError("Frozen calibration configuration changed after enrollment")
        import yaml
        from common import JOINTS
        actual = yaml.safe_load(config.read_text())["mpc"]["joint_acceleration_limits"]
        if [actual[j] for j in JOINTS] != [3., 3., 4., 4., 6., 6., 6.]:
            raise ValueError("Unexpected frozen acceleration vector")
    lib = Path(design_data["frozen_controller_file"])
    hard_plant = None
    if design_data.get("schema") == "care_j5_gazebo_hard_brake_v1":
        from j5_gazebo_calibration import check_collect
        hard_plant = check_collect(root, out, cohort)
        tracker = hard_plant / "lib/trajectory_execution_manager_node"
        lib = hard_plant / "lib/libcare_velocity_controller.so"
    if not all(p.is_file() for p in (world, tracker, limiter, config, lib)):
        raise RuntimeError(
            "Missing actual task controller, native tracker, Gazebo or calibration configuration"
        )
    rport, gport = port(), port()
    uri = "http://127.0.0.1:" + str(rport)
    env = dict(
        os.environ,
        ROS_MASTER_URI=uri,
        ROS_IP="127.0.0.1",
        GAZEBO_MASTER_URI="http://127.0.0.1:" + str(gport),
        GAZEBO_MODEL_DATABASE_URI="",
        ROS_HOME=str(session / "ros"),
        ROS_LOG_DIR=str(session / "roslog"),
        OPENBLAS_NUM_THREADS="1",
        CARE_POSITION_LIMIT_ENVELOPE="true",
        G1_PRIVATE_SIM="1",
        ROS_PACKAGE_PATH=str(W / "src")
        + ":"
        + str(root / "src")
        + ":"
        + os.getenv("ROS_PACKAGE_PATH", "/opt/ros/noetic/share"),
    )
    if hard_plant:
        env.update(CARE_HARD_BRAKE="true", CARE_HARD_BRAKE_FRACTION="0.5",
                   CMAKE_PREFIX_PATH=str(hard_plant)+":"+env.get("CMAKE_PREFIX_PATH",""),
                   LD_LIBRARY_PATH=str(hard_plant/"lib")+":"+env.get("LD_LIBRARY_PATH",""),
                   ROS_PACKAGE_PATH=str(hard_plant/"share")+":"+env["ROS_PACKAGE_PATH"])
    else:
        env.pop("CARE_HARD_BRAKE",None)
    if diagnostic_config or diagnostic_tracker:
        # Resolve the declared task actuator through its actual catkin prefix,
        # independently of whichever shell originally invoked calibration.
        env['CMAKE_PREFIX_PATH']=str(root/'devel')+':'+env.get('CMAKE_PREFIX_PATH','')
        env['LD_LIBRARY_PATH']=str(root/'devel/lib')+':'+env.get('LD_LIBRARY_PATH','')
    # F0 controller plugin and dependencies precede every mutable workspace build.
    prefix = design_data["frozen_catkin_prefix"]
    env['CMAKE_PREFIX_PATH'] = prefix + ':' + env.get('CMAKE_PREFIX_PATH', '')
    env['LD_LIBRARY_PATH'] = prefix + '/lib:' + env.get('LD_LIBRARY_PATH', '')
    env.pop("ROS_HOSTNAME", None)
    # This plant removes all rendering observers. Gazebo can run ODE headless
    # even if a shared desktop GLX drawable expires before the trial starts.
    env.pop("DISPLAY", None)
    session_ids = session / "trial_indexes.json"
    save_json(session_ids, ids)
    launch_cfg = ET.Element("launch")
    for name in ("trajectory_execution_manager_node", "joint_velocity_rate_limiter"):
        ET.SubElement(
            launch_cfg,
            "rosparam",
            {"command": "load", "file": str(config), "ns": "/" + name},
        )

    def param(name, value):
        ET.SubElement(launch_cfg, "param", {"name": name, "value": str(value)})

    for k, v in {
        "input_trajectory": INPUT,
        "output_velocity_command": DESIRED,
        "limiter_output_command": PREFIX + "requested_command",
        "hold_initial_zero_pose": "false",
        "primitive_tracking_guard": "true",
        "primitive_urdf_file": str(W / MODEL),
    }.items():
        param("/trajectory_execution_manager_node/execution/" + k, v)
    for k, v in {
        "rate": 100.0,
        "input_topic": DESIRED,
        "output_topic": PREFIX + "requested_command",
        "stamped_output_topic": STAMPED,
        "summary_topic": "/care_planner/execution/rate_limiter_summary",
        "input_timeout": 0.10,
    }.items():
        param("/joint_velocity_rate_limiter/" + k, v)
    paramfile = session / "params.launch"
    ET.ElementTree(launch_cfg).write(paramfile)
    parents = session / "children.json"
    stamp = dict(
        cohort=cohort,
        session=str(session),
        private_ros_uri=uri,
        private_gazebo_uri=env["GAZEBO_MASTER_URI"],
        previous_master=previous,
        host_planner_absent=True,
        physics_urdf_source_sha256=sha(robot),
        physics_without_sensors_sha256=sha(physics),
        removed=removed,
        world_sha256=sha(world),
        collision_urdf_sha256=sha(W / MODEL),
        tracker_sha256=sha(tracker),
        limiter_sha256=sha(limiter),
        controller_so_sha256=sha(lib),
        controller_config_sha256=sha(
            W / "src/arm_description/config/controllers_watchdog.yaml"
        ),
        tracking_config_sha256=sha(config),
        physics_reader_source_sha256=sha(source),
        physics_reader_so_sha256=sha(library),
        simulation_rate=1.0,
        rendering_display=env.get("DISPLAY"),
        physics_step_s=0.001,
        ground="ground_plane",
        native_control_path=[INPUT, DESIRED, STAMPED, "Gazebo ros_control"],
        stop_topic=STOP,
        disabled_map_planner=True,
        between_trial_only_position_setup="gazebo/set_model_configuration",
    )
    if hard_plant:
        stamp.update(sim_hard_brake=True, hard_brake_fraction=.5, ramp_s=.05,
                     build_sha256=sha(hard_plant/"build.json"),
                     simulator_profile_topic=PREFIX+"hard_brake_reference")
    save_json(session / "provenance.json", stamp)
    with ExitStack() as stack:
        lock = stack.enter_context(open(root / ".runtime_tmp/g1_gazebo.lock", "a+"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous_term = signal.signal(signal.SIGTERM, exit_on_termination)
        stack.callback(signal.signal, signal.SIGTERM, previous_term)
        # Execute after the directly owned groups have shut down and before the
        # private simulator lock is released, including startup error paths.
        stack.callback(cleanup_private_session, session, uri)
        children = {}

        def spawn(name, args):
            f = stack.enter_context((session / (name + ".log")).open("w"))
            p = subprocess.Popen(
                args,
                env=env,
                cwd=W,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            stack.callback(kill_own, p)
            children[name] = p.pid
            save_json(parents, children)
            return p

        spawn("roscore", ["roscore", "-p", str(rport)])
        for _ in range(100):
            if "/rosout" in master_nodes(uri):
                break
            time.sleep(0.08)
        else:
            raise RuntimeError("Private master did not initialize")
        # Load private parameters before starting binaries; no task planner is launched.
        import yaml

        dump = subprocess.check_output(
            ["roslaunch", "--dump-params", str(paramfile)], env=env
        )
        params = yaml.safe_load(dump)
        params["/use_sim_time"] = True
        server = ServerProxy(uri)
        for k, v in params.items():
            c, _, _ = server.setParam("/brake_start_setup", k, v)
            if c != 1:
                raise RuntimeError("ROS refused calibration parameters")
        inside = W / "src/arm_description/launch/gazebo_velocity_control.launch"
        if diagnostic_config or diagnostic_tracker:
            # A source checkout and its actuator catkin prefix can coexist.
            # Pin launch includes to the declared checkout, not rospack's older
            # root-workspace arm_description package with different arguments.
            private_inside=session/'gazebo_velocity_control.launch'
            child=session/'load_robot_description.launch'
            child.write_text((W/'src/arm_description/launch/load_robot_description.launch').read_text().replace(
                '$(find arm_description)',str(W/'src/arm_description')))
            private_inside.write_text(inside.read_text().replace(
                '$(find arm_description)',str(W/'src/arm_description')).replace(
                str(W/'src/arm_description/launch/load_robot_description.launch'),str(child)))
            stamp['private_launch_sha256']=sha(private_inside)
            save_json(session/'provenance.json',stamp)
            inside=private_inside
        spawn(
            "gazebo",
            [
                "roslaunch",
                str(inside),
                "use_command_watchdog:=true",
                "world_file:=" + str(world),
                "robot_urdf:=" + str(physics),
                "gazebo_gui:=false",
                "use_rviz:=false",
                "apply_initial_joint_overrides:=false",
            ],
        )
        spawn("tracker", [str(tracker), "__name:=trajectory_execution_manager_node"])
        spawn(
            "limiter",
            [
                "/usr/bin/python3",
                "-B",
                str(limiter),
                "__name:=joint_velocity_rate_limiter",
            ],
        )
        worker = spawn(
            "trials",
            [
                "/usr/bin/python3",
                "-B",
                str(Path(__file__).resolve()),
                "worker",
                "--workspace",
                str(root),
                "--cohort",
                cohort,
                "--output",
                str(out),
                "--session",
                str(session),
                "--attempt",
                str(attempt),
            ],
        )
        stopfile=os.environ.get('CARE_CALIBRATION_CONTACT_STOP_FILE')
        if stopfile:
            from brake_start_envelope import PHYSICS
            checked=0
            while worker.poll() is None:
                trace=session/'physics.bin'
                if trace.exists():
                    count=trace.stat().st_size//PHYSICS.itemsize
                    if count>checked:
                        raw=np.memmap(trace,dtype=PHYSICS,mode='r',shape=(count,))
                        bad=np.flatnonzero(raw['contacts'][checked:])
                        if len(bad):
                            j=checked+int(bad[0]);save_json(Path(stopfile),dict(
                                session=str(session),first_contact_ros_ns=int(raw['ns'][j]),
                                moving_contact_records=int(np.count_nonzero(raw['contacts'])),
                                scope='Whole calibration session, including setup/reset; pause calibration immediately',
                                calibration_only=True,source_physics_sha256=sha(trace)))
                            raise RuntimeError('Calibration contact: paused; '+stopfile)
                        checked=count
                time.sleep(.02)
        code = worker.wait()
        if code:
            raise RuntimeError(
                "Gazebo worker returned "
                + str(code)
                + "; see "
                + str(session / "trials.log")
            )
    return session


def ratesafe_nodes():
    import rosnode

    require_no_task(rosnode.get_node_names())


class Live:
    def __init__(self, session, design_data):
        import rospy
        from controller_manager_msgs.srv import ListControllers
        from gazebo_msgs.srv import SetModelConfiguration, GetWorldProperties
        from std_srvs.srv import Trigger
        from rosgraph_msgs.msg import Log
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray, String
        from trajectory_msgs.msg import JointTrajectory
        from genpy.dynamic import generate_dynamic

        identity = read(session / "provenance.json")
        if (
            not rospy.get_param("/use_sim_time", False)
            or os.environ.get("G1_PRIVATE_SIM") != "1"
            or identity["private_ros_uri"] != os.getenv("ROS_MASTER_URI")
            or identity["private_gazebo_uri"] != os.getenv("GAZEBO_MASTER_URI")
        ):
            raise RuntimeError("Only a verified private Gazebo may be commanded")
        self.joints = design_data["joints"]
        self.session = session
        self.rospy = rospy
        self.condition = threading.Condition()
        self.rows = {
            k: []
            for k in (
                "joint",
                "ref",
                "desired",
                "limited",
                "plugin",
                "tracker",
                "rosout",
            )
        }
        self.latest = {}
        self.current = False
        ratesafe_nodes()

        def cb(k, fun):
            def push(m):
                row = fun(m)
                if row is None:
                    return
                with self.condition:
                    self.latest[k] = row
                    if self.current:
                        self.rows[k].append(row)
                    self.condition.notify_all()

            return push

        def body(m):
            ids = [m.name.index(j) for j in self.joints]
            return (
                m.header.stamp.to_nsec(),
                *[m.position[j] for j in ids],
                *[m.velocity[j] for j in ids],
            )

        def ref(m):
            ids = [m.name.index(j) for j in self.joints]
            return (
                m.header.stamp.to_nsec(),
                *[m.position[j] for j in ids],
                *[m.velocity[j] for j in ids],
            )

        def tracking(m):
            a = dict(p.split("=", 1) for p in m.data.split() if "=" in p)
            return (
                int(a["sample_ros_ns"]),
                int(a["execution_stamp_ns"]),
                a["execution_state"],
                float(a["phase_s"]),
                a.get("source", "none"),
            )

        def log(m):
            if m.name != "/trajectory_execution_manager_node":
                return None
            return (m.header.stamp.to_nsec(), m.msg)

        self.hard_curves = {}
        self.current_hard_owner = 0
        def hard_curve(msg):
            if getattr(msg,"_connection_header",{}).get("callerid")!="/gazebo": return
            fields=msg.header.frame_id.split("/")
            if (msg.joint_names!=self.joints or len(fields)!=3 or fields[0]!="care_sim_hard_curve_v1" or
                    not fields[1].isdigit() or not fields[2].isdigit()): return
            owner,applied_ns=int(fields[1]),int(fields[2])
            with self.condition:
                if not self.current or owner!=self.current_hard_owner or owner in self.hard_curves: return
                self.hard_curves[owner]=dict(owner=owner, start_ns=msg.header.stamp.to_nsec(),applied_ns=applied_ns,
                    source="/gazebo", knots=[dict(offset_ns=p.time_from_start.to_nsec(),q=list(p.positions),
                        dq=list(p.velocities),ddq=list(p.accelerations)) for p in msg.points])
        self.hard_sub = (rospy.Subscriber(PREFIX+"hard_brake_reference",JointTrajectory,
                         hard_curve,queue_size=4,tcp_nodelay=True)
                         if identity.get("sim_hard_brake") else None)
        self.status_type = None

        def status(raw):
            if self.status_type is None:
                hdr = raw._connection_header
                self.status_type = generate_dynamic(
                    hdr["type"], hdr["message_definition"]
                )[hdr["type"]]
                save_json(
                    session / "actuator_wire.json",
                    {
                        k: hdr.get(k)
                        for k in ("type", "md5sum", "message_definition", "callerid")
                    },
                )
            m = self.status_type().deserialize(raw._buff)
            return (
                m.header.stamp.to_nsec(),
                m.mode,
                m.command_stamp.to_nsec(),
                m.command_sequence,
                *m.applied_velocity,
                *m.measured_velocity,
                *getattr(m, "measured_position", []),
            )

        self.subs = [
            rospy.Subscriber(t, cls, cb(k, fun), queue_size=2000, tcp_nodelay=True)
            for t, cls, k, fun in [
                (ACT, JointState, "joint", body),
                (REF, JointState, "ref", ref),
                (
                    DESIRED,
                    Float64MultiArray,
                    "desired",
                    lambda m: (rospy.Time.now().to_nsec(), *m.data),
                ),
                (
                    STAMPED,
                    JointState,
                    "limited",
                    lambda m: (m.header.stamp.to_nsec(), *m.velocity),
                ),
                (PREFIX + "state", rospy.AnyMsg, "plugin", status),
                (SUMMARY, String, "tracker", tracking),
                ("/rosout", Log, "rosout", log),
            ]
        ]
        self.pub = rospy.Publisher(
            INPUT, JointTrajectory, queue_size=1, tcp_nodelay=True
        )
        self.stop = rospy.Publisher(STOP, String, queue_size=8, tcp_nodelay=True)
        rospy.wait_for_service("/gazebo/set_model_configuration", 35.0)
        rospy.wait_for_service("/care_arm/controller_manager/list_controllers", 35.0)
        controller_service = rospy.ServiceProxy(
            "/care_arm/controller_manager/list_controllers", ListControllers
        )
        for _ in range(150):
            controllers = controller_service().controller
            if any(
                c.name == "arm_group_velocity_controller"
                and c.state == "running"
                and c.type == CONTROLLER
                for c in controllers
            ):
                break
            time.sleep(0.08)
        world = rospy.ServiceProxy("/gazebo/get_world_properties", GetWorldProperties)()
        if (
            set(world.model_names) - {"ground_plane", "care_arm", "sun"}
            or "care_arm" not in world.model_names
        ):
            raise RuntimeError("Unexpected Gazebo world " + repr(world.model_names))
        self.teleport = rospy.ServiceProxy(
            "/gazebo/set_model_configuration", SetModelConfiguration
        )
        controllers = rospy.ServiceProxy(
            "/care_arm/controller_manager/list_controllers", ListControllers
        )().controller
        if not any(
            c.name == "arm_group_velocity_controller"
            and c.state == "running"
            and c.type == CONTROLLER
            for c in controllers
        ):
            raise RuntimeError("Watchdog controller not active")
        self.rearm = rospy.ServiceProxy(PREFIX + "rearm", Trigger)
        self.wait(
            lambda: all(
                k in self.latest
                for k in ("joint", "plugin", "ref", "tracker", "limited")
            )
            and self.pub.get_num_connections() == 1
            and self.stop.get_num_connections() == 1,
            18,
            "live native streams",
        )
        if self.latest["plugin"][1] == 3:
            self.rearm()
        self.wait(
            lambda: self.latest["plugin"][1] == 1,
            3,
            "physical actuator accepts fresh commands",
        )
        if (
            not (session / "physics.bin").is_file()
            or (session / "physics.bin").stat().st_size < 236
        ):
            raise RuntimeError("No independent real ODE state trace")
        plugin_library = None
        for process in Path("/proc").glob("[0-9]*/comm"):
            try:
                if process.read_text().strip() != "gzserver":
                    continue
                maps = (process.parent / "maps").read_text().splitlines()
                if not any(
                    str(session / "libbrake_start_physics_trace.so") in v for v in maps
                ):
                    continue
                paths = {
                    Path(v.split()[-1])
                    for v in maps
                    if "libcare_velocity_controller.so" in v
                }
                if len(paths) == 1:
                    plugin_library = paths.pop()
            except (FileNotFoundError, PermissionError):
                pass
        if (
            plugin_library is None
            or sha(plugin_library)
            != read(session / "provenance.json")["controller_so_sha256"]
        ):
            raise RuntimeError(
                "Cannot attest the actual Gazebo velocity-controller library"
            )
        live = dict(
            controller_loaded_so=str(plugin_library),
            controller_loaded_so_sha256=sha(plugin_library),
            world_models=world.model_names,
            controllers=[(c.name, c.type, c.state) for c in controllers],
            ros_nodes=__import__("rosnode").get_node_names(),
            ros_time_ns=rospy.Time.now().to_nsec(),
            simulation=True,
        )
        save_json(session / "live_components.json", live)

    def wait(self, pred, seconds, what):
        until = time.monotonic() + seconds
        with self.condition:
            while not pred():
                rem = until - time.monotonic()
                if rem < 0 or self.rospy.is_shutdown():
                    raise RuntimeError("timeout " + what)
                self.condition.wait(min(rem, 0.05))

    def run(self, row, path, session, attempt):
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        rospy = self.rospy
        ratesafe_nodes()
        if self.latest["plugin"][1] != 1:
            raise RuntimeError("actuator watchdog fault")
        q = np.asarray(row["q_initial"])
        start = self.latest["joint"][0]
        if os.environ.get('CARE_CALIBRATION_UNWRAP_RESET')=='true':
            # Gazebo ros_control unwraps readings from its previous sample.
            # Direct jumps between two valid configurations can exceed pi.
            # Reset through the validated zero pose, never interpolate reset
            # poses: an interpolated setup pose can intersect the floor.
            if np.max(abs(q))>=np.pi-.01:
                raise RuntimeError('Full-workspace reset needs a canonical pose inside pi')
            previous=self.latest['joint'][0]
            result=self.teleport('care_arm','robot_description',self.joints,[0.]*7)
            if not result.success:raise RuntimeError(result.status_message)
            self.wait(lambda:self.latest['joint'][0]>=previous+30_000_000 and
                max(abs(v) for v in self.latest['joint'][1:8])<.00035 and
                max(abs(v) for v in self.latest['joint'][8:15])<.0005,2.,'canonical zero reset')
        result = self.teleport("care_arm", "robot_description", self.joints, q.tolist())
        if not result.success:
            raise RuntimeError(result.status_message)

        def ready():
            m = self.latest["joint"]
            return (
                m[0] >= start + 70_000_000
                and np.max(np.abs(m[1:8] - q)) < 0.00035
                and np.max(np.abs(m[8:15])) < 0.0005
                and max(abs(v) for v in self.latest["limited"][1:]) < 0.0005
            )

        self.wait(ready, 2, "historical measured start pose and rest")
        with self.condition:
            self.current = True
            for k in self.rows:
                self.rows[k] = [self.latest[k]] if k in self.latest else []
        m = JointTrajectory()
        m.joint_names = self.joints
        m.header.stamp = rospy.Time.now()
        tok = m.header.stamp.to_nsec()
        self.current_hard_owner = tok
        qlive = np.array(self.latest["joint"][1:8])
        path_knots = profile(row, qlive)
        if "endpoint_hold_s" in row:
            terminal_t, terminal_q, terminal_v = path_knots[-1]
            if not np.all(terminal_v == 0) or not row["endpoint_hold_s"] > 0:
                raise ValueError("The H2 planned-stop trial requires an actual zero terminal velocity")
            path_knots.append((terminal_t + row["endpoint_hold_s"], terminal_q, terminal_v))
        for t, p, v in path_knots:
            knot = JointTrajectoryPoint()
            knot.time_from_start = rospy.Duration.from_sec(t)
            knot.positions = p.tolist()
            knot.velocities = v.tolist()
            m.points.append(knot)
        trigger = None
        try:
            self.pub.publish(m)
            self.wait(
                lambda: self.latest["tracker"][1] == tok
                and self.latest["tracker"][2] == "EXECUTING",
                1.2,
                "physical execution token",
            )
            tick = self.latest["tracker"]
            begin = int(round(tick[0] - tick[3] * 1e9))
            self.wait(
                lambda: rospy.Time.now().to_nsec()
                >= begin + round(row["planned_trigger_phase_s"] * 1e9),
                row["planned_trigger_phase_s"] * 3 + 2,
                "physical trigger phase",
            )
            trigger = rospy.Time.now().to_nsec()
            self.stop.publish("execution_stamp_ns=" + str(tok))
            self.wait(
                lambda: self.latest["tracker"][1] == tok
                and self.latest["tracker"][2] == "STOPPED_HOLD",
                2 * row["peak_rad_s"] / row["acceleration"] + 4,
                "confirmed native STOPPED_HOLD",
            )
            settled = self.latest["tracker"][0]
            self.wait(
                lambda: self.latest["joint"][0] >= settled + int(row.get("post_stop_hold_s", .03)*1e9),
                2 + row["post_stop_hold_s"] if "post_stop_hold_s" in row else 1,
                "post-settle measured state",
            )
        finally:
            if (
                self.latest["tracker"][1] == tok
                and self.latest["tracker"][2] == "EXECUTING"
            ):
                self.stop.publish("execution_stamp_ns=" + str(tok))
            with self.condition:
                self.current = False
                rows = {k: list(v) for k, v in self.rows.items()}
        archive = path.with_suffix(".npz")
        arrays = {
            k: np.array(v, dtype=np.float64)
            for k, v in rows.items()
            if k not in ("tracker", "rosout")
        }
        archive.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(archive, **arrays)
        record = dict(
            schema="care_physical_brake_trial_v1",
            index=row["index"],
            kind=row["kind"],
            split=row["split"],
            attempt=attempt,
            session=session.name,
            execution_stamp_ns=tok,
            begin_ros_ns=begin,
            trigger_ros_ns=trigger,
            settled_native_ros_ns=settled,
            trigger_phase_s=(trigger - begin) * 1e-9,
            trigger_path=STOP,
            raw_npz_sha256=sha(archive),
            tracker=rows["tracker"],
            native_log=rows["rosout"],
            trace_session_provenance_sha256=sha(session / "provenance.json"),
            pose=row["pose"],
            reference_knots=[
                dict(t_s=k.time_from_start.to_sec(), q=k.positions, v=k.velocities)
                for k in m.points
            ],
        )
        if self.hard_sub is not None:
            with self.condition:
                record["actuator_hard_brake_curve"]=self.hard_curves.pop(tok,None)
        save_json(path, record)
        return record


def worker(out, cohort, session, attempt):
    import rospy

    d = read(out / cohort / "design.json")
    byid = {x["index"]: x for x in d["rows"]}
    rospy.init_node("brake_start_calibration", disable_signals=True)
    live = Live(session, d)
    done = 0
    for i in read(session / "trial_indexes.json"):
        path = out / cohort / "trials" / ("%04d.json" % i)
        if path.exists():
            continue
        rec = live.run(byid[i], path, session, attempt)
        done += 1
        if done % 10 == 0 or done == 1:
            print("physical", done, i, rec["kind"], rec["trigger_phase_s"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("design", "collect", "worker", "score", "surface")
    )
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, help="Separate enrolled experiment directory")
    p.add_argument("--cohort", default="main")
    p.add_argument("--per-kind", type=int, default=200)
    p.add_argument("--seed", type=int, default=6170029)
    p.add_argument("--limit", type=int)
    p.add_argument("--session", type=Path)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--trial-index", type=int)
    p.add_argument("--link")
    p.add_argument("--stamp-ns", type=int)
    p.add_argument("--cylinder-vertices", type=int, default=32)
    args = p.parse_args()
    root = args.workspace.resolve()
    out = args.output.resolve() if args.output else root / STUDY / "612_round7/g1"
    path = out / args.cohort / "design.json"
    if args.action == "design":
        if path.exists():
            previous = read(path)
            if (
                previous["seed"] != args.seed
                or len(previous["rows"]) != 3 * args.per_kind
            ):
                raise ValueError(
                    "Existing immutable experiment design has different seed or trial count"
                )
            return
        d = design(root, W, path, args.per_kind, args.seed, args.cohort)
        screen_design(d, RobotGeometry(W / MODEL))
        save_json(path, d)
    elif args.action == "collect":
        d = read(path)
        if d.get("schema") == "care_j1_prospective_braking_v1":
            if os.environ.get("CARE_J1_PROSPECTIVE_BRAKES") != "true":
                raise ValueError("Independent J1 collection requires CARE_J1_PROSPECTIVE_BRAKES=true")
            from j1_brake_holdout import check_collect

            check_collect(out, args.cohort)
        if d.get("schema") == "care_i5_prospective_plan_hold_v1":
            if os.environ.get("CARE_I5_PAIRED_ENVELOPE") != "true":
                raise ValueError("Prospective two-speed physics collection requires CARE_I5_PAIRED_ENVELOPE=true")
            from freeze_i5_split import verify_prospective_collection
            verify_prospective_collection(out, args.cohort)
        if d.get("schema") == "care_h2_physical_design_v1" and args.cohort.startswith("independent"):
            freeze = read(out / "freeze.json")
            if (freeze["model_sha256"] != sha(out / "phase_envelope.json") or
                    freeze["registered_sha256"][args.cohort] != sha(path)):
                raise ValueError("The independent trial set requires the original frozen model and enrollment")
            split = read(out / "physical_training_split.json")
            if split["prospective"][args.cohort]["design_sha256"] != sha(path):
                raise ValueError("Independent enrollment differs from the sealed pre-exposure split")
            receipt = out / (args.cohort + "_pre_exposure.json")
            identities = dict(training_split_sha256=sha(out / "physical_training_split.json"),
                              freeze_sha256=sha(out / "freeze.json"), model_sha256=freeze["model_sha256"],
                              holdout_design_sha256=sha(path), seed=d["seed"])
            if receipt.exists():
                if read(receipt)["inputs"]!=identities:
                    raise ValueError("Independent restart would change its original evidence contract")
            else:
                if any((out / args.cohort / "trials").glob("*.json")):
                    raise ValueError("Missing original holdout pre-exposure evidence")
                save_json(receipt,dict(inputs=identities,utc_ns=time.time_ns(),prior_live_trials=0))
        ids = [
            r["index"]
            for r in d["rows"]
            if not (out / args.cohort / "trials" / ("%04d.json" % r["index"])).exists()
        ]
        if args.limit is not None:
            ids = ids[: args.limit]
        if ids:
            private_launch(root, out, d, ids, args.cohort, args.attempt)
    elif args.action == "worker":
        worker(out, args.cohort, args.session, args.attempt)
    elif args.action == "surface":
        from brake_start_surface import export

        if args.trial_index is None:
            p.error("surface requires --trial-index")
        result = export(
            W,
            out,
            args.cohort,
            args.trial_index,
            args.link,
            args.stamp_ns,
            args.cylinder_vertices,
        )
        print(result["archive"], result["controls"], result["material_points"])
    else:
        from brake_start_envelope import score

        score(root, W, out, args.cohort)


if __name__ == "__main__":
    main()
