#!/usr/bin/env python3
"""Q1 3-Trial All-7-Joint Speed Cap Bench (Before & After planner_c5_5_vbc_gcdf_regime.yaml Fix).

Uses the exact same obstacle-free Gazebo + trajectory_execution_manager_node + joint_velocity_rate_limiter_node
launcher as step1_splice_bench.py, sends 3 high-speed (1.5 rad/s requested) all-7-joint trajectories,
and measures EVERY joint's actual peak speed and contiguous duration > 0.55 rad/s.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
F4M_TMP = ROOT / ".runtime_tmp/f4m_dev"
F4M_TREE = F4M_TMP / "tree"
FROZEN_LIB = ROOT / ".runtime_tmp/c629_build/frozen_recovered"
F4M_TRACKER_BIN = F4M_TMP / "native/trajectory_execution_manager_node"
LIMITER_PY = F4M_TREE / "src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_f4m1"
BJT = timezone(timedelta(hours=8))
JOINTS = ["joint1", "joint2", "joint3", "joint4", "wrist_joint1", "wrist_joint2", "wrist_joint3"]


def run_bench(config_yaml: Path, label: str, port_ros: int, port_gz: int) -> dict:
    log_dir = STUDY / "q1_bench" / label
    log_dir.mkdir(parents=True, exist_ok=True)

    prefix_root = F4M_TMP / f"q1_prefix_{label}"
    if prefix_root.exists():
        shutil.rmtree(prefix_root, ignore_errors=True)
    prefix_lib = prefix_root / "lib"
    prefix_lib.mkdir(parents=True, exist_ok=True)
    for so in sorted(FROZEN_LIB.glob("*.so*")):
        (prefix_lib / so.name).symlink_to(so)

    env = dict(os.environ)
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port_ros}"
    env["GAZEBO_MASTER_URI"] = f"http://127.0.0.1:{port_gz}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["DISPLAY"] = os.environ.get("DISPLAY", ":1")
    env["XAUTHORITY"] = os.environ.get("XAUTHORITY", str(Path.home() / ".Xauthority"))
    env["LD_LIBRARY_PATH"] = f"{FROZEN_LIB}:{prefix_lib}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["CMAKE_PREFIX_PATH"] = f"{prefix_root}:/opt/ros/noetic"
    env["ROS_PACKAGE_PATH"] = f"{F4M_TREE / 'src'}:/opt/ros/noetic/share"
    env["PYTHONPATH"] = f"{ROOT / 'devel/lib/python3/dist-packages'}:/opt/ros/noetic/lib/python3/dist-packages"
    env["GAZEBO_PLUGIN_PATH"] = f"{FROZEN_LIB}:{env.get('GAZEBO_PLUGIN_PATH', '')}".rstrip(":")

    procs: List[subprocess.Popen] = []

    def spawn_bash(cmd: str, log_name: str, cpus: str = "0-15") -> subprocess.Popen:
        lf = open(log_dir / log_name, "w")
        full_cmd = (
            f"source /opt/ros/noetic/setup.bash && "
            f"export CMAKE_PREFIX_PATH='{prefix_root}:/opt/ros/noetic' && "
            f"export ROS_PACKAGE_PATH='{F4M_TREE}/src:/opt/ros/noetic/share' && "
            f"export LD_LIBRARY_PATH='{FROZEN_LIB}:{prefix_lib}':\"${{LD_LIBRARY_PATH:-}}\" && "
            f"export PYTHONPATH='{ROOT}/devel/lib/python3/dist-packages:/opt/ros/noetic/lib/python3/dist-packages' && "
            f"exec taskset -c {cpus} {cmd}"
        )
        p = subprocess.Popen(["/bin/bash", "-lc", full_cmd], env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(p)
        return p

    try:
        spawn_bash(f"rosmaster --core -p {port_ros}", "rosmaster.log", cpus="0-15")
        time.sleep(2.0)
        gz_launch = F4M_TREE / "src/arm_description/launch/gazebo_velocity_control.launch"
        spawn_bash(
            f"roslaunch '{gz_launch}' use_command_watchdog:=false gazebo_gui:=false use_rviz:=false "
            "initial_joint2:=0.25 initial_joint4:=0.35 initial_wrist_joint2:=0.35",
            "gazebo.log",
            cpus="10-15",
        )
        time.sleep(11.0)

        subprocess.run(
            ["/bin/bash", "-lc", f"source /opt/ros/noetic/setup.bash && rosparam load '{config_yaml}' /trajectory_execution_manager_node && rosparam load '{config_yaml}' /joint_velocity_rate_limiter"],
            env=env, check=True,
        )
        spawn_bash(
            f"'{F4M_TRACKER_BIN}' __name:=trajectory_execution_manager_node "
            f"_base_frame:=base_link _ee_frame:=EE_link "
            f"_execution/input_trajectory:=/care_planner/committed_trajectory "
            f"_execution/primitive_tracking_guard:=false "
            f"_execution/enforce_motion_limits:=false "
            f"_execution/output_velocity_command:=/care_planner/execution/tracker_velocity_desired "
            f"_execution/limiter_output_command:=/care_arm/arm_group_velocity_controller/command "
            f"_execution/external_safety_hold_topic:=/care_planner/execution_gcdf/hard_hold "
            f"_execution/vbc_safety_hold_topic:=/care_planner/execution/predicted_vbc_verification_hold",
            "tracker.log",
            cpus="0-15",
        )
        spawn_bash(
            f"/usr/bin/python3 -u '{LIMITER_PY}' __name:=joint_velocity_rate_limiter "
            f"_rate:=100.0 _input_timeout:=0.10 "
            f"_input_topic:=/care_planner/execution/tracker_velocity_desired "
            f"_output_topic:=/care_arm/arm_group_velocity_controller/command "
            f"_stamped_output_topic:=/care_arm/arm_group_velocity_controller/command_stamped "
            f"_summary_topic:=/care_planner/execution/rate_limiter_summary "
            f"_external_safety_hold_topic:=/care_planner/execution_gcdf/hard_hold "
            f"_vbc_safety_hold_topic:=/care_planner/execution/predicted_vbc_verification_hold",
            "limiter.log",
            cpus="0-15",
        )
        time.sleep(3.0)

        probe_py = f"""
import json, numpy as np, rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

JOINTS = {JOINTS!r}
rospy.init_node('q1_speed_probe', anonymous=True)
js_samples = []
cmd_samples = []
latest_q = [None]

def js_cb(m):
    if len(m.name) >= 7:
        idx = {{n: i for i, n in enumerate(m.name)}}
        q = [m.position[idx[n]] for n in JOINTS]
        dq = [m.velocity[idx[n]] for n in JOINTS]
        latest_q[0] = np.array(q, dtype=np.float64)
        js_samples.append((rospy.Time.now().to_sec(), q, dq))

def cmd_cb(m):
    if len(m.data) >= 7:
        cmd_samples.append((rospy.Time.now().to_sec(), list(m.data[:7])))

sub_js = rospy.Subscriber('/care_arm/joint_states', JointState, js_cb, queue_size=500)
sub_cmd = rospy.Subscriber('/care_arm/arm_group_velocity_controller/command', Float64MultiArray, cmd_cb, queue_size=500)
pub = rospy.Publisher('/care_planner/committed_trajectory', JointTrajectory, queue_size=5)
for _ in range(100):
    if latest_q[0] is not None:
        break
    rospy.sleep(0.05)
assert latest_q[0] is not None, 'No joint_states received'
q_home = latest_q[0].copy()

dirs = [
    np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]),
    np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]),
]
trial_results = []
for ti, d in enumerate(dirs):
    q0 = latest_q[0].copy()
    js_samples.clear()
    cmd_samples.clear()
    traj = JointTrajectory()
    traj.header.stamp = rospy.Time.now()
    traj.joint_names = JOINTS
    dt = 0.05
    a_lim = np.array([3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 6.0])
    v_target = 1.2 * d
    q_cur = q0.copy()
    v_cur = np.zeros(7)
    for k in range(25):
        t_k = k * dt
        pt = JointTrajectoryPoint()
        pt.positions = q_cur.tolist()
        pt.velocities = v_cur.tolist()
        pt.accelerations = [0.0] * 7
        pt.time_from_start = rospy.Duration.from_sec(t_k)
        traj.points.append(pt)
        vt = v_target if t_k < 0.55 else np.zeros(7)
        vn = v_cur + np.clip(vt - v_cur, -a_lim * dt, a_lim * dt)
        q_cur = q_cur + 0.5 * (v_cur + vn) * dt
        v_cur = vn
    pub.publish(traj)
    rospy.sleep(1.3)
    ts = np.array([s[0] for s in js_samples], dtype=np.float64)
    dqs = np.abs(np.array([s[2] for s in js_samples], dtype=np.float64)) if js_samples else np.zeros((1, 7))
    cmds = np.abs(np.array([s[1] for s in cmd_samples], dtype=np.float64)) if cmd_samples else np.zeros((1, 7))
    max_meas = [round(float(x), 4) for x in np.max(dqs, axis=0)]
    max_cmd = [round(float(x), 4) for x in np.max(cmds, axis=0)]
    dur_gt_055_ms = []
    for j in range(7):
        best_s = cur_s = 0.0
        for i in range(1, len(ts)):
            dt_i = max(0.0, min(0.05, ts[i] - ts[i-1]))
            if dqs[i, j] > 0.55:
                cur_s += dt_i
                best_s = max(best_s, cur_s)
            else:
                cur_s = 0.0
        dur_gt_055_ms.append(round(best_s * 1000.0, 1))
    trial_results.append({{
        'trial': ti + 1,
        'n_js': len(js_samples),
        'n_cmd': len(cmd_samples),
        'max_meas_per_joint': dict(zip(JOINTS, max_meas)),
        'max_cmd_per_joint': dict(zip(JOINTS, max_cmd)),
        'max_dur_gt_055_ms': dict(zip(JOINTS, dur_gt_055_ms)),
        'exceeds_055_for_gt_50ms': any(x > 50.0 for x in dur_gt_055_ms),
    }})
    # Return to q_home gently
    q_now = latest_q[0].copy()
    traj_r = JointTrajectory()
    traj_r.header.stamp = rospy.Time.now()
    traj_r.joint_names = JOINTS
    for k in range(21):
        u = k / 20.0
        pt = JointTrajectoryPoint()
        pt.positions = ((1.0 - u) * q_now + u * q_home).tolist()
        pt.velocities = ((q_home - q_now) if k < 20 else np.zeros(7)).tolist()
        pt.time_from_start = rospy.Duration.from_sec(k * 0.05)
        traj_r.points.append(pt)
    pub.publish(traj_r)
    rospy.sleep(1.3)

print('Q1_PROBE_JSON:' + json.dumps(trial_results))
"""
        probe_file = log_dir / "q1_probe.py"
        probe_file.write_text(probe_py)
        r_probe = subprocess.run(
            ["/bin/bash", "-lc", f"source /opt/ros/noetic/setup.bash && /usr/bin/python3 '{probe_file}'"],
            env=env, capture_output=True, text=True, timeout=60,
        )
        if r_probe.returncode != 0:
            raise RuntimeError(f"Probe failed: {r_probe.stderr[-500:]}")
        trials = None
        for line in r_probe.stdout.splitlines():
            if line.startswith("Q1_PROBE_JSON:"):
                trials = json.loads(line[len("Q1_PROBE_JSON:"):])
                break
        if trials is None:
            raise RuntimeError(f"No Q1_PROBE_JSON in stdout: {r_probe.stdout[-300:]}")

        overall_meas = {j: round(max(t["max_meas_per_joint"][j] for t in trials), 4) for j in JOINTS}
        overall_cmd = {j: round(max(t["max_cmd_per_joint"][j] for t in trials), 4) for j in JOINTS}
        overall_dur = {j: round(max(t["max_dur_gt_055_ms"][j] for t in trials), 1) for j in JOINTS}
        return {
            "label": label,
            "config_yaml": str(config_yaml),
            "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
            "trials": trials,
            "overall_max_meas_rad_s": overall_meas,
            "overall_max_cmd_rad_s": overall_cmd,
            "overall_max_dur_gt_055_ms": overall_dur,
            "any_exceeds_055_for_gt_50ms": any(v > 50.0 for v in overall_dur.values()),
        }
    finally:
        for p in reversed(procs):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except Exception:
                pass
        time.sleep(2.0)
        for p in reversed(procs):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                pass
        subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
        shutil.rmtree(prefix_root, ignore_errors=True)
        time.sleep(1.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--ros-port", type=int, default=12951)
    ap.add_argument("--gz-port", type=int, default=12952)
    args = ap.parse_args()
    res = run_bench(Path(args.config), args.label, args.ros_port, args.gz_port)
    out_p = STUDY / "q1_bench" / f"q1_bench_{args.label}.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
