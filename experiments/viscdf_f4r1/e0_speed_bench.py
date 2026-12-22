#!/usr/bin/env python3
"""E0 Bench: Verify F4-R REPAIR-only 0.50 rad/s cap (3 trials) & NORMAL unaffected (3 trials).

Runs the compiled F4-R trajectory_execution_manager_node + frozen joint_velocity_rate_limiter_node
against obstacle-free Gazebo with F4-R planner_c5_5_vbc_gcdf_regime.yaml:
  - Phase A (REPAIR mode: /care_planner/execution/predicted_vbc_recovery_triggered = True):
      3 trials sending 1.2 rad/s all-7-joint ramp trajectories -> verify every joint max <= 0.505 rad/s.
  - Phase B (NORMAL mode: /care_planner/execution/predicted_vbc_recovery_triggered = False):
      3 trials sending the exact same 1.2 rad/s all-7-joint ramp trajectories -> verify NORMAL reaches ~1.2 rad/s (unaffected).
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT_F4M = ROOT / ".worktrees/viscdf-f4m-dev"
F4M_TMP = ROOT / ".runtime_tmp/f4m_dev"
F4M_TREE = F4M_TMP / "tree"
FROZEN_LIB = ROOT / ".runtime_tmp/c629_build/frozen_recovered"
F4M_TRACKER_BIN = F4M_TMP / "native/trajectory_execution_manager_node"
LIMITER_PY = F4M_TREE / "src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py"
CONFIG_YAML = WT_F4M / "experiments/viscdf_f4m1/f4m_src/planner_c5_5_vbc_gcdf_regime.yaml"
OUT_DIR = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_f4r1/e0_bench"
BJT = timezone(timedelta(hours=8))
JOINTS = ["joint1", "joint2", "joint3", "joint4", "wrist_joint1", "wrist_joint2", "wrist_joint3"]


def run_e0_bench(port_ros: int = 12961, port_gz: int = 12962) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prefix_root = F4M_TMP / "e0_bench_prefix"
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
        lf = open(OUT_DIR / log_name, "w")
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
            ["/bin/bash", "-lc",
             f"source /opt/ros/noetic/setup.bash && "
             f"rosparam load '{CONFIG_YAML}' /trajectory_execution_manager_node && "
             f"rosparam load '{CONFIG_YAML}' /joint_velocity_rate_limiter"],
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
from std_msgs.msg import Bool, Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

JOINTS = {JOINTS!r}
rospy.init_node('e0_f4r_speed_probe', anonymous=True)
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
pub_traj = rospy.Publisher('/care_planner/committed_trajectory', JointTrajectory, queue_size=5)
pub_repair = rospy.Publisher('/care_planner/execution/predicted_vbc_recovery_triggered', Bool, queue_size=5, latch=True)
pub_probe = rospy.Publisher('/care_planner/c4_4/probe_active', Bool, queue_size=5, latch=True)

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

def run_phase(mode_name, repair_flag):
    pub_repair.publish(Bool(data=repair_flag))
    pub_probe.publish(Bool(data=False))
    rospy.sleep(0.2)
    results = []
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
        pub_traj.publish(traj)
        rospy.sleep(1.3)
        dqs = np.abs(np.array([s[2] for s in js_samples], dtype=np.float64)) if js_samples else np.zeros((1, 7))
        cmds = np.abs(np.array([s[1] for s in cmd_samples], dtype=np.float64)) if cmd_samples else np.zeros((1, 7))
        results.append({{
            'mode': mode_name,
            'trial': ti + 1,
            'max_meas_per_joint': dict(zip(JOINTS, [round(float(x), 4) for x in np.max(dqs, axis=0)])),
            'max_cmd_per_joint': dict(zip(JOINTS, [round(float(x), 4) for x in np.max(cmds, axis=0)])),
        }})
        # Return gently to q_home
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
        pub_traj.publish(traj_r)
        rospy.sleep(1.3)
    return results

rep_res = run_phase('REPAIR', True)
nor_res = run_phase('NORMAL', False)
print('E0_BENCH_JSON:' + json.dumps({{'repair': rep_res, 'normal': nor_res}}))
"""
        probe_file = OUT_DIR / "e0_probe.py"
        probe_file.write_text(probe_py)
        r_probe = subprocess.run(
            ["/bin/bash", "-lc", f"source /opt/ros/noetic/setup.bash && /usr/bin/python3 '{probe_file}'"],
            env=env, capture_output=True, text=True, timeout=90,
        )
        if r_probe.returncode != 0:
            raise RuntimeError(f"E0 probe failed: {r_probe.stderr[-500:]}")
        data = None
        for line in r_probe.stdout.splitlines():
            if line.startswith("E0_BENCH_JSON:"):
                data = json.loads(line[len("E0_BENCH_JSON:"):])
                break
        if data is None:
            raise RuntimeError(f"No E0_BENCH_JSON in stdout: {r_probe.stdout[-300:]}")

        rep_max = {j: round(max(t["max_meas_per_joint"][j] for t in data["repair"]), 4) for j in JOINTS}
        rep_cmd = {j: round(max(t["max_cmd_per_joint"][j] for t in data["repair"]), 4) for j in JOINTS}
        nor_max = {j: round(max(t["max_meas_per_joint"][j] for t in data["normal"]), 4) for j in JOINTS}
        nor_cmd = {j: round(max(t["max_cmd_per_joint"][j] for t in data["normal"]), 4) for j in JOINTS}
        res = {
            "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
            "config_yaml": str(CONFIG_YAML),
            "repair_trials": data["repair"],
            "normal_trials": data["normal"],
            "repair_overall_max_meas": rep_max,
            "repair_overall_max_cmd": rep_cmd,
            "repair_max_all_joints": max(rep_max.values()),
            "repair_pass_le_0505": max(rep_max.values()) <= 0.505,
            "normal_overall_max_meas": nor_max,
            "normal_overall_max_cmd": nor_cmd,
            "normal_max_all_joints": max(nor_max.values()),
            "normal_unaffected_ge_100": min(nor_max.values()) >= 1.0,
        }
        (OUT_DIR / "e0_bench_summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        return res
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


if __name__ == "__main__":
    out = run_e0_bench()
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    if not (out["repair_pass_le_0505"] and out["normal_unaffected_ge_100"]):
        raise SystemExit(1)
