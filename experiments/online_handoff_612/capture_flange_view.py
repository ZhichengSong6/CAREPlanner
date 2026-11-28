"""Record the original eight simulated ToF cameras at one prescribed stationary configuration."""

import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import rosbag
import rosgraph
import rospy
from gazebo_msgs.srv import GetLinkState
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import String
from tf.transformations import quaternion_matrix


def capture(root, definition, index, parent):
    rt = root / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
    os.environ.update(
        CARE_ROLLING_STUDY=str(rt.parents[2]), CARE_REPLAY_SOURCE="baseline"
    )
    sys.path[:0] = [str(rt / "scripts"), str(root / "scripts")]
    import path_seed_geometry as grid
    import valid_ray_node as adapter
    from phase_e_owned_processes import identity, remember_descendants, reap_owned

    cfg = json.loads(definition.read_text())
    poses = cfg["selected"] + cfg.get("alternatives", [])
    q = poses[index]["q"]
    targets = np.asarray(cfg["targets"])
    ids = grid.indices(targets)
    scene = json.loads((rt.parent / "scenes.json").read_text())["configurations"][
        cfg["scene"]
    ]
    folder = parent / f"view_{index:02d}"
    folder.mkdir(parents=True)
    os.environ["ROS_LOG_DIR"] = str(folder / "ros_logs")
    names = grid.DEFAULT_JOINT_NAMES
    robot = grid.URDF.from_xml_file(str(rt / "src/arm_description/urdf/Arm.urdf"))
    chains = [
        grid.find_chain_joints(
            robot, "base_link", name.replace("_tof_link", "_tof_gz_link")
        )
        for name in adapter.FRAMES
    ]
    options = [f"initial_{n}:={x:.12f}" for n, x in zip(names, q)]
    children = []
    owned = {}

    def start(label, command):
        with (folder / (label + ".log")).open("x") as logfile:
            child = subprocess.Popen(
                command,
                stdout=logfile,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        children.append(child)
        owned[child.pid] = identity(child.pid)

    report = dict(
        mode="separate_stationary_sensor_measurement",
        world=scene["world"],
        world_sha256=scene["world_sha256"],
        prescribed_q_rad=q,
        seed=os.environ.get("CARE_SIM_SEED"),
        targets_m=cfg["targets"],
        samples=[],
        sensor_frames=adapter.FRAMES,
        task_window=False,
    )
    try:
        start(
            "gazebo",
            [
                "roslaunch",
                "arm_description",
                "gazebo_velocity_control.launch",
                "gazebo_gui:=false",
                "use_rviz:=false",
                "apply_initial_joint_overrides:=true",
                "world_file:=" + scene["world"],
                *options,
            ],
        )
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            try:
                if rosgraph.Master("/flange_measurement_wait").hasParam(
                    "/use_sim_time"
                ):
                    break
            except (OSError, KeyError):
                pass
            time.sleep(0.1)
        start(
            "fusion",
            ["roslaunch", "care_confidence_map", "tof_fusion_self_filter.launch"],
        )
        rospy.init_node("stationary_flange_measurement")

        def measured():
            state = rospy.wait_for_message(
                "/care_arm/joint_states", JointState, timeout=10
            )
            return state, np.asarray(
                [state.position[state.name.index(j)] for j in names]
            )

        for _ in range(45):
            state, joints = measured()
            if max(abs(joints - q)) < 0.002:
                break
            time.sleep(0.1)
        err = float(max(abs(joints - q)))
        report["initial_max_joint_error_rad"] = err
        if err >= 0.002:
            raise ValueError(f"Pose did not settle: {err}")
        rospy.wait_for_service("/gazebo/get_link_state", timeout=6)
        get = rospy.ServiceProxy("/gazebo/get_link_state", GetLinkState)
        discrepancies = []
        for name, chain in zip(adapter.FRAMES, chains):
            expected = grid.fk_transform(chain, dict(zip(names, joints)))
            reply = get(
                "care_arm::" + name.replace("_tof_link", "_tof_gz_link"), "world"
            )
            if not reply.success:
                raise ValueError(reply.status_message)
            pos = reply.link_state.pose.position
            ori = reply.link_state.pose.orientation
            rotation = quaternion_matrix([ori.x, ori.y, ori.z, ori.w])[:3, :3]
            discrepancies.append(
                [
                    float(np.linalg.norm(expected[:3, 3] - [pos.x, pos.y, pos.z])),
                    float(
                        np.arccos(
                            np.clip(
                                (np.trace(rotation.T @ expected[:3, :3]) - 1.0) / 2.0,
                                -1.0,
                                1.0,
                            )
                        )
                    ),
                ]
            )
        report["camera_pose_errors_m_rad"] = discrepancies
        if (
            max(x[0] for x in discrepancies) >= 0.005
            or max(x[1] for x in discrepancies) >= 0.01
        ):
            raise ValueError(
                "Rendered sensors disagree with calibrated robot transforms"
            )
        cv = threading.Condition()
        clouds = deque(maxlen=24)
        sources = {}

        def on_cloud(msg):
            with cv:
                clouds.append(msg)
                cv.notify_all()

        def on_source(msg):
            item = json.loads(msg.data)
            stamp = int(item["fused_stamp_sec"]) * 10**9 + int(item["fused_stamp_nsec"])
            with cv:
                sources[stamp] = (item, msg)
                if len(sources) > 100:
                    del sources[next(iter(sources))]
                cv.notify_all()

        raw_topic = "/care_planner/perception/tof_ray_observations"
        subs = [
            rospy.Subscriber(
                raw_topic, PointCloud2, on_cloud, queue_size=4, buff_size=4 << 20
            ),
            rospy.Subscriber(
                raw_topic + "/source_provenance", String, on_source, queue_size=15
            ),
        ]
        touches = np.zeros(4, int)
        hit_packets = np.zeros(4, int)
        observed = np.zeros((8, 4), int)
        forever_occupied = np.zeros(4, bool)
        seen_tags = set()
        deadline = time.monotonic() + 26
        with rosbag.Bag(
            str(folder / "stationary_rays.bag"), "w", compression=rosbag.Compression.BZ2
        ) as bag:
            bag.write("/care_arm/joint_states", state, state.header.stamp)
            while len(report["samples"]) < 12:
                with cv:
                    msg = next(
                        (
                            v
                            for v in clouds
                            if v.header.stamp.to_nsec() in sources
                            and v.header.stamp.to_nsec() not in seen_tags
                        ),
                        None,
                    )
                    if msg is None:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                "Missing matching source-stamped ToF packets"
                            )
                        cv.wait(0.12)
                        continue
                    stamp = msg.header.stamp.to_nsec()
                    provenance, source_msg = sources[stamp]
                sha = hashlib.sha256(msg.data).hexdigest()
                if sha != provenance["ray_data_sha256"]:
                    raise ValueError("Fused bytes differ from their receipt")
                seen_tags.add(stamp)
                arr = adapter.array(msg)
                axes = np.zeros((len(arr), 3))
                for head in provenance["sources"]:
                    sid = int(head["sensor_id"])
                    if head["source_frame"] != adapter.FRAMES[sid]:
                        raise ValueError("Unregistered sensor frame")
                    source_id = arr["sensor_id"] == sid
                    if source_id.any() and (
                        not np.all(
                            arr["source_stamp_sec"][source_id]
                            == int(head["source_stamp_sec"])
                        )
                        or not np.all(
                            arr["source_stamp_nsec"][source_id]
                            == int(head["source_stamp_nsec"])
                        )
                    ):
                        raise ValueError(
                            "A beam time differs from its source transform"
                        )
                    axes[source_id] = quaternion_matrix(
                        np.asarray(head["tf_quaternion_base_xyzw"], float)
                    )[:3, 2]
                valid = adapter.convert(msg, axes)
                a = adapter.array(valid)
                free, hits = grid.integrate(a)
                hit = np.isin(ids, hits)
                forever_occupied |= hit
                touches += free[ids]
                hit_packets += hit
                for sid in range(8):
                    subset = a[a["sensor_id"] == sid]
                    if len(subset):
                        observed[sid] += grid.integrate(subset)[0][ids]
                report["samples"].append(
                    dict(
                        stamp_ns=stamp,
                        raw_sha256=sha,
                        valid_sha256=hashlib.sha256(valid.data).hexdigest(),
                        raw=len(arr),
                        valid=len(a),
                        free=free[ids].tolist(),
                        hit=hit.tolist(),
                    )
                )
                bag.write(raw_topic, msg, msg.header.stamp)
                bag.write(
                    raw_topic + "/source_provenance", source_msg, msg.header.stamp
                )
                bag.write("/parked/valid_interval_fused_rays", valid, msg.header.stamp)
                remember_descendants([c.pid for c in children], owned)
            state, joints = measured()
            bag.write("/care_arm/joint_states", state, state.header.stamp)
        for sub in subs:
            sub.unregister()
        report.update(
            free_packets=touches.tolist(),
            occupied_packets=hit_packets.tolist(),
            free_packets_by_head=observed.tolist(),
            measured_free_without_hit=((touches > 0) & ~forever_occupied).tolist(),
            final_max_joint_error_rad=float(max(abs(joints - q))),
        )
        if report["final_max_joint_error_rad"] >= 0.002:
            raise ValueError("Pose moved during collection")
        report["completed"] = True
    finally:
        remember_descendants([c.pid for c in children], owned)
        report["cleanup"] = reap_owned(owned)
        (folder / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    print(folder, report["free_packets"], report["occupied_packets"], flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--definition", required=True, type=Path)
    ap.add_argument("--index", required=True, type=int)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    capture(
        args.workspace.resolve(),
        args.definition.resolve(),
        args.index,
        args.output.resolve(),
    )
