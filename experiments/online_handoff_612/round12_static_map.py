"""Measure the strict shadow and corrected map on the same post-arm static ToF stream."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import uuid
import xmlrpc.client

import numpy as np
import yaml

from audit_mount_envelope import replay
from monitor_grid_replay import states_from_grid
from round11_host import save, snapshot
from round11_layer_probe import NAMES, Processes, STUDY, W, default_runtime, render, setup_env
from round12_sensor_preflight import wait_for


MAIN = "/care_planner/confidence_map/tracking_evidence"
SHADOW = "/care_planner/confidence_map/tracking_strict_shadow"


def run(root, out, binary, receipt, port, no_return=True):
    rt = default_runtime(root)
    stage = root / STUDY / "task_sweep_handoff"
    env = setup_env(rt, out, "hardware", port)
    token = uuid.uuid4().hex
    cfg = root / STUDY / "graduated_initial_prior_100mm_map.yaml"
    original = yaml.safe_load(cfg.read_text())
    env.update(CARE_NO_RETURN_FREE=str(no_return).lower(), CARE_NO_RETURN_INTRINSICS="gazebo_square",
               CARE_NO_RETURN_OPTICS_RECEIPT=str(receipt), CARE_SENSOR_ONLY="true",
               CARE_SELF_VOLUME_ONLY="true", CARE_ANALYTIC_GROUND_APPLY="false",
               CARE_KNOWN_GROUND_ENABLED="false", CARE_TRACKING_SAFETY_MARGIN="true",
               CARE_SIM_CLOCK_DEADLINES="true", CARE_BENCHMARK_ARM_TOKEN=token,
               CARE_SENSOR_GATE_TRACE=str(out / "arm.jsonl"),
               CARE_INITIAL_LINK_CLEARANCE_M=json.dumps(original["current_body_prior"]["link_inflation_radius"]))
    os.environ.update(env)
    host = snapshot(out/"before.json",env,"hardware")
    if host["competing_simulators"]:
        raise RuntimeError("Gazebo host is occupied")
    robot = out / "spawn.urdf"
    robot.write_bytes(render((rt/"src/arm_description/urdf/Arm.urdf").read_bytes(), enable_rgb=False, enable_depth=True))
    world = root / STUDY / "baseline/fixed/scenes/baseline.world"
    save(out/"inputs.json",dict(robot=str(robot),world=str(world),optics=str(receipt),seed=env["CARE_SIM_SEED"]))
    mgr = Processes(out,env,rt)
    try:
        mgr.add("core",["roscore","-p",str(port)])
        def available():
            try:
                return xmlrpc.client.ServerProxy(env["ROS_MASTER_URI"]).getPid("/care_static_probe")[0]==1
            except OSError:
                return False
        wait_for(available,15,"Private master unavailable")
        mgr.add("world",["roslaunch","arm_description","gazebo_velocity_control.launch",
                         "gazebo_gui:=false","use_rviz:=false","use_command_watchdog:=true",
                         "apply_initial_joint_overrides:=false","robot_urdf:="+str(robot),"world_file:="+str(world)])
        import rospy
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import Bool, String
        from care_confidence_map.srv import QueryConfidenceSnapshot
        rospy.init_node("care_static_probe",disable_signals=True)
        wait_for(lambda: rospy.has_param("/robot_description") and rospy.get_param("/use_sim_time", False),
                 40,"No loaded Gazebo robot")
        fusion="/tof_fusion_self_filter"
        map_node="/confidence_map_node"
        collision=rt/"src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        rospy.set_param(fusion,yaml.safe_load((W/"src/care_confidence_map/config/tof_fusion_self_filter.yaml").read_text()))
        rospy.set_param(fusion+"/self_filter_urdf_file",str(collision))
        rospy.set_param(fusion+"/ray_no_return_intrinsics","gazebo_square")
        original["confidence_map"]["ray_observation_topic"]="/care_planner/perception/valid_interval_tof_rays"
        original["current_body_prior"].update(geometry_backend="primitive",primitive_urdf_file=str(collision))
        rospy.set_param(map_node,original)
        mgr.add("fusion",[str(binary/"tof_fusion_self_filter_node")])
        mgr.add("map",[str(binary/"confidence_map_node")])
        mgr.add("prior",["/usr/bin/python3","-B",str(rt/"src/care_confidence_map/scripts/initialize_body_prior_once.py")])
        mgr.add("gate",["/usr/bin/python3","-B",str(W/"scripts/sensor_only_map_gate.py")])
        mgr.add("adapter",["/usr/bin/python3","-B",str(W/"scripts/valid_ray_node.py"),"_trace:="+str(out/"adapter.jsonl")])

        records = {MAIN: {}, SHADOW: {}}
        def receive(msg, topic):
            records[topic][msg.header.stamp.to_nsec()] = states_from_grid(msg)
            if not no_return and topic==MAIN:
                records[SHADOW][msg.header.stamp.to_nsec()] = records[MAIN][msg.header.stamp.to_nsec()]
        subs = [rospy.Subscriber(topic,PointCloud2,receive,callback_args=topic,queue_size=25)
                for topic in (records if no_return else (MAIN,))]
        pub = rospy.Publisher("/care_planner/benchmark/arm",String,queue_size=1,latch=True)
        rospy.wait_for_message("/care_planner/confidence_map/initial_prior_ready",Bool,timeout=45)
        wait_for(lambda: rospy.get_param(fusion+"/no_return_ready",False),20,"No finite-pixel preflight identity")
        wait_for(lambda: records[MAIN] and records[SHADOW] and pub.get_num_connections()
                 and (records[MAIN][max(records[MAIN])] == 1).sum() == 291,
                 10,"Missing post-bootstrap native map or arm gate")
        rospy.sleep(.75)
        pub.publish(String(data=token))
        def armed():
            if not (out/"arm.jsonl").is_file():
                return None
            for line in (out/"arm.jsonl").read_text().splitlines():
                try: rec = json.loads(line)
                except ValueError: continue
                if rec["event"] == "armed_bounded_initial_prior":
                    return rec["state"]
                if rec["event"] == "invalid_initial_map":
                    raise ValueError("Unexpected pre-arm state "+str(rec))
            return None
        arm = wait_for(armed,8,"The unchanged post-arm gate did not accept the token")
        if arm["prearm_free_cells"] != 291:
            raise ValueError("Static replay did not start with the registered 291-cell prior")
        begin = arm["arm_ros_ns"]
        wait_for(lambda: min(map(max,records.values())) >= begin+5_100_000_000,15,"Static map clock did not reach 5 seconds")
        historical = json.loads((stage/"612_round11/b/starting_map_comparison/phase_e_nov10.json").read_text())
        mapped = np.zeros(replay.N,dtype=bool)
        mapped[historical["maps"][0]["residual_free_ids"]] = True
        centers = []
        import tf2_ros
        tf = tf2_ros.Buffer()
        listener = tf2_ros.TransformListener(tf)
        for name in NAMES:
            p = tf.lookup_transform("base_link",name+"_tof_link",rospy.Time(0),rospy.Duration(2.)).transform.translation
            centers.append([p.x,p.y,p.z])
        nearest = np.linalg.norm(replay.COORDS[:,None,:]-np.array(centers)[None,:,:],axis=2).min(axis=1)
        shared = sorted(set(records[MAIN]) & set(records[SHADOW]))
        result = dict(prearm=arm,snapshots=[],no_return_free=no_return,
                      reference_is_physical_shadow=no_return)
        for when in (.5,1.,5.):
            stamp = next(s for s in shared if s >= begin+round(when*1e9))
            main, shadow = records[MAIN][stamp], records[SHADOW][stamp]
            if np.any((shadow==1)&(main!=1)) or not np.array_equal(main==2,shadow==2):
                raise ValueError("Strict shadow violated native state subsets")
            missing = mapped & (main!=1)
            extra = ~mapped & (main==1)
            def quantiles(mask):
                return np.quantile(nearest[mask],[0,.5,.9,1]).tolist() if mask.any() else []
            result["snapshots"].append(dict(sim_s=(stamp-begin)/1e9,main_free=int((main==1).sum()),
                strict_free=int((shadow==1).sum()),no_return_only=int(((main==1)&(shadow==0)).sum()),
                historical_intersection=int((mapped&(main==1)).sum()),historical_missing=int(missing.sum()),
                new_extra=int(extra.sum()),historical_missing_sensor_distance_m=quantiles(missing),
                new_extra_sensor_distance_m=quantiles(extra)))
            np.savez_compressed(out/f"map_{when}.npz",main=main,strict=shadow,historical_free=mapped)
        save(out/"static_comparison.json",result)
    finally:
        mgr.close()
        save(out/"cleanup.json",dict(children={name:p.returncode for name,p in mgr.children}))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workspace",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("binary",type=Path)
    cli.add_argument("receipt",type=Path)
    args=cli.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    lock=args.workspace/STUDY/"task_sweep_handoff/612_round11/gazebo_series.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.workspace,args.output,args.binary,args.receipt,13267)
