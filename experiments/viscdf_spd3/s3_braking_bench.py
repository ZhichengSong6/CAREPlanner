#!/usr/bin/env python3
"""SPD-3 S3: Obstacle-Free High-Speed Braking Accuracy Bench (Uncounted, No Mapping).

Launches the EXACT frozen Gazebo + ExpiringJointVelocityController + trajectory_execution_manager_node
+ joint_velocity_rate_limiter_node.py in the obstacle-free maixsense_empty.world (ZERO edits to frozen
code/controller/limiter; ZERO mapping; ZERO obstacles).

Tests 3 speed tiers: 0.3, 0.6, 1.0 rad/s, with 32 trials per tier (96 trials total) spanning
single-joint and multi-joint combinations (both +/- directions).
For every trial:
  1. Smoothly returns arm to safe center pose q_start and waits until settled.
  2. Publishes a single planned trajectory onto /care_planner/committed_trajectory:
       ramp-up @ a_lim -> cruise at v0 * dir (0.25 s) -> exact frozen braking curve
       (dt=0.05 s, a_lim=[3,3,4,4,6,6,6] until v=0) -> 0.45 s hold at q_plan_stop.
  3. Measures exact per-link 3D Euclidean deviation (mm) between actual stop pose and
     planned braking stop pose q_plan_stop for all 7 moving links (link1..link4,
     wrist_link1..wrist_link3) at:
       - brake_end (exact instant planned braking reaches v=0, before hold pullback)
       - peak_after_brake_end (worst overshoot in [t_brake_end, t_brake_end + 0.35s])
       - settled (t_brake_end + 0.35s)
  4. Reports p50/p95/max (mm) per link and counts exceeding 10 mm and 20 mm.
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
ARM_URDF = FROZEN_TREE / "src/arm_description/urdf/Arm.urdf"
OUT_S3 = STUDY / "viscdf_spd3/S3"
BJT = timezone(timedelta(hours=8))

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "wrist_joint1", "wrist_joint2", "wrist_joint3"]
WATCH_LINKS = ["link1", "link2", "link3", "link4", "wrist_link1", "wrist_link2", "wrist_link3"]
A_LIM = np.array([3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 6.0], dtype=np.float64)
V_LIM = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float64)
Q_BASE = np.array([0.0, 0.25, 0.0, 0.35, 0.0, 0.35, 0.0], dtype=np.float64)
BRAKE_DT = 0.05

# 32 diverse single-joint & multi-joint directions (unit L_inf norm) -> 32 trials/speed = 96 trials total!
TRIAL_DIRS: List[Tuple[str, List[float]]] = [
    # 14 single-joint (+/- for all 7 joints)
    ("j1+", [1, 0, 0, 0, 0, 0, 0]),
    ("j1-", [-1, 0, 0, 0, 0, 0, 0]),
    ("j2+", [0, 1, 0, 0, 0, 0, 0]),
    ("j2-", [0, -1, 0, 0, 0, 0, 0]),
    ("j3+", [0, 0, 1, 0, 0, 0, 0]),
    ("j3-", [0, 0, -1, 0, 0, 0, 0]),
    ("j4+", [0, 0, 0, 1, 0, 0, 0]),
    ("j4-", [0, 0, 0, -1, 0, 0, 0]),
    ("w1+", [0, 0, 0, 0, 1, 0, 0]),
    ("w1-", [0, 0, 0, 0, -1, 0, 0]),
    ("w2+", [0, 0, 0, 0, 0, 1, 0]),
    ("w2-", [0, 0, 0, 0, 0, -1, 0]),
    ("w3+", [0, 0, 0, 0, 0, 0, 1]),
    ("w3-", [0, 0, 0, 0, 0, 0, -1]),
    # 18 multi-joint combinations (2, 3, 4, 6, 7 joints simultaneously)
    ("j12++", [1, 1, 0, 0, 0, 0, 0]),
    ("j12+-", [1, -1, 0, 0, 0, 0, 0]),
    ("j24++", [0, 1, 0, 1, 0, 0, 0]),
    ("j24--", [0, -1, 0, -1, 0, 0, 0]),
    ("j13++", [1, 0, 1, 0, 0, 0, 0]),
    ("j34+-", [0, 0, 1, -1, 0, 0, 0]),
    ("j24w2+++", [0, 1, 0, 1, 0, 1, 0]),
    ("j24w2---", [0, -1, 0, -1, 0, -1, 0]),
    ("j123+++", [1, 1, 1, 0, 0, 0, 0]),
    ("j123---", [-1, -1, -1, 0, 0, 0, 0]),
    ("j124+-+", [1, -0.8, 0, 1, 0, 0, 0]),
    ("j124-+-", [-1, 0.8, 0, -1, 0, 0, 0]),
    ("w123+++", [0, 0, 0, 0, 1, 1, 1]),
    ("w123---", [0, 0, 0, 0, -1, -1, -1]),
    ("arm4_all+", [1, 0.8, 0.8, 1, 0, 0, 0]),
    ("arm4_all-", [-1, -0.8, -0.8, -1, 0, 0, 0]),
    ("all7_a", [1, 0.7, -0.8, 1, 0.8, -0.7, 0.6]),
    ("all7_b", [-1, -0.7, 0.8, -1, -0.8, 0.7, -0.6]),
]

SPEED_TIERS = [0.3, 0.6, 1.0]


def build_ramp_cruise_brake_traj(q_start: np.ndarray, v_target: np.ndarray, cruise_s: float = 0.25, hold_s: float = 0.45):
    """Build exact ramp-up -> cruise -> frozen braking curve -> hold trajectory."""
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    import rospy

    msg = JointTrajectory()
    msg.joint_names = list(JOINT_NAMES)
    q = q_start.copy()
    v = np.zeros(7, dtype=np.float64)
    t_ns = 0

    def add_pt(tns: int, qv: np.ndarray, vv: np.ndarray, av: np.ndarray):
        pt = JointTrajectoryPoint()
        pt.positions = qv.tolist()
        pt.velocities = vv.tolist()
        pt.accelerations = av.tolist()
        pt.time_from_start = rospy.Duration(0, tns)
        msg.points.append(pt)

    add_pt(0, q, v, np.zeros(7))
    dt = BRAKE_DT
    dt_ns = int(round(dt * 1e9))

    # 1. Ramp up from 0 to v_target @ A_LIM
    for _ in range(30):
        dv = np.clip(v_target - v, -A_LIM * dt, A_LIM * dt)
        vn = v + dv
        q = q + 0.5 * (v + vn) * dt
        t_ns += dt_ns
        add_pt(t_ns, q, vn, (vn - v) / dt)
        v = vn
        if float(np.max(np.abs(v_target - v))) <= 1e-6:
            break

    # 2. Cruise at v_target for cruise_s
    n_cruise = max(1, int(round(cruise_s / dt)))
    for _ in range(n_cruise):
        q = q + v * dt
        t_ns += dt_ns
        add_pt(t_ns, q, v, np.zeros(7))

    t_brake_start_s = t_ns * 1e-9
    q_brake_start = q.copy()

    # 3. Exact frozen braking tail (optimized_trajectory_continuity_node.py:1738-1767)
    for _ in range(40):
        if float(np.max(np.abs(v))) <= 1e-6:
            break
        max_dv = A_LIM * dt
        vn = np.where(v > max_dv, v - max_dv, np.where(v < -max_dv, v + max_dv, 0.0))
        q = q + 0.5 * (v + vn) * dt
        t_ns += dt_ns
        add_pt(t_ns, q, vn, (vn - v) / dt)
        v = vn

    t_brake_end_s = t_ns * 1e-9
    q_plan_stop = q.copy()

    # 4. Hold tail at q_plan_stop
    t_ns += int(round(hold_s * 1e9))
    add_pt(t_ns, q_plan_stop, np.zeros(7), np.zeros(7))

    return msg, t_brake_start_s, t_brake_end_s, q_brake_start, q_plan_stop


def build_return_traj(q_from: np.ndarray, q_to: np.ndarray, dur_s: float = 0.8):
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    import rospy

    msg = JointTrajectory()
    msg.joint_names = list(JOINT_NAMES)
    steps = max(4, int(round(dur_s / 0.05)))
    for k in range(steps + 1):
        u = k / float(steps)
        # Smooth quintic blend
        s = 10 * u**3 - 15 * u**4 + 6 * u**5
        ds = (30 * u**2 - 60 * u**3 + 30 * u**4) / dur_s
        pt = JointTrajectoryPoint()
        pt.positions = ((1.0 - s) * q_from + s * q_to).tolist()
        pt.velocities = (ds * (q_to - q_from)).tolist()
        pt.accelerations = [0.0] * 7
        pt.time_from_start = rospy.Duration(u * dur_s)
        msg.points.append(pt)
    # Extra 0.2s hold
    pt = JointTrajectoryPoint()
    pt.positions = q_to.tolist()
    pt.velocities = [0.0] * 7
    pt.accelerations = [0.0] * 7
    pt.time_from_start = rospy.Duration(dur_s + 0.2)
    msg.points.append(pt)
    return msg


def run_driver() -> None:
    import rospy
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory

    sys.path.insert(0, str(WT / "experiments/viscdf_spd3"))
    import s2_s4_offline_analysis as s2
    fk = s2.UrdfKinematics(ARM_URDF)

    rospy.init_node("spd3_s3_braking_bench", anonymous=False, disable_signals=True)
    lock = threading.Lock()
    js_buf: List[Tuple[float, np.ndarray, np.ndarray]] = []
    latest_js = {"t": 0.0, "q": None, "dq": None}

    def js_cb(msg: JointState):
        idx = {n: i for i, n in enumerate(msg.name)}
        if not all(n in idx for n in JOINT_NAMES):
            return
        t = rospy.Time.now().to_sec()
        q = np.array([msg.position[idx[n]] for n in JOINT_NAMES], dtype=np.float64)
        dq = np.array([msg.velocity[idx[n]] for n in JOINT_NAMES], dtype=np.float64)
        with lock:
            latest_js["t"] = t
            latest_js["q"] = q
            latest_js["dq"] = dq
            js_buf.append((t, q, dq))
            if len(js_buf) > 5000:
                del js_buf[:2000]

    rospy.Subscriber("/care_arm/joint_states", JointState, js_cb, queue_size=50)
    pub = rospy.Publisher("/care_planner/committed_trajectory", JointTrajectory, queue_size=5)

    # Wait for live joint_states & tracker subscriber
    t_wait0 = time.monotonic()
    while time.monotonic() - t_wait0 < 30.0:
        with lock:
            ok_js = latest_js["q"] is not None
        if ok_js and pub.get_num_connections() >= 1:
            break
        time.sleep(0.1)
    assert latest_js["q"] is not None and pub.get_num_connections() >= 1, (
        f"Bench not ready: js={latest_js['q'] is not None}, subs={pub.get_num_connections()}"
    )
    print(f"[S3 BENCH READY] tracker connected ({pub.get_num_connections()} subs), starting 96 trials...", flush=True)

    def sim_sleep(dur_s: float):
        t0 = rospy.Time.now().to_sec()
        while rospy.Time.now().to_sec() - t0 < dur_s:
            time.sleep(0.01)

    def move_to_base():
        with lock:
            q_cur = latest_js["q"].copy()
        dist = float(np.max(np.abs(q_cur - Q_BASE)))
        if dist > 0.015:
            dur = max(0.6, dist / 0.8)
            rtraj = build_return_traj(q_cur, Q_BASE, dur_s=dur)
            rtraj.header.stamp = rospy.Time.now()
            pub.publish(rtraj)
            sim_sleep(dur + 0.35)
        # Wait until settled
        for _ in range(40):
            with lock:
                dq_cur = latest_js["dq"].copy()
            if float(np.max(np.abs(dq_cur))) < 0.008:
                break
            sim_sleep(0.05)

    all_tiers: Dict[str, Any] = {}
    for v0 in SPEED_TIERS:
        tier_rows = []
        print(f"\n=== S3 Speed Tier v0 = {v0:.1f} rad/s ({len(TRIAL_DIRS)} trials) ===", flush=True)
        for ti, (dname, dvec) in enumerate(TRIAL_DIRS):
            move_to_base()
            with lock:
                q_start = latest_js["q"].copy()
                js_buf.clear()

            u = np.asarray(dvec, dtype=np.float64)
            u = u / max(1e-9, float(np.max(np.abs(u))))
            v_target = v0 * u
            traj, t_bs, t_be, q_bs, q_plan_stop = build_ramp_cruise_brake_traj(q_start, v_target, cruise_s=0.25, hold_s=0.45)
            t_pub = rospy.Time.now()
            traj.header.stamp = t_pub
            t_pub_s = t_pub.to_sec()
            pub.publish(traj)

            # Wait until brake_end + 0.40 s
            sim_sleep(t_be + 0.42)
            with lock:
                samples = list(js_buf)

            # Analyze samples
            ts_arr = np.array([s[0] for s in samples], dtype=np.float64)
            qs_arr = np.array([s[1] for s in samples], dtype=np.float64)
            dqs_arr = np.array([s[2] for s in samples], dtype=np.float64)
            t_abs_bs = t_pub_s + t_bs
            t_abs_be = t_pub_s + t_be
            t_abs_set = t_abs_be + 0.35

            k_bs = int(np.clip(np.searchsorted(ts_arr, t_abs_bs, "left"), 0, len(ts_arr) - 1))
            k_be = int(np.clip(np.searchsorted(ts_arr, t_abs_be, "left"), 0, len(ts_arr) - 1))
            k_set = int(np.clip(np.searchsorted(ts_arr, t_abs_set, "left"), 0, len(ts_arr) - 1))

            v_meas_at_bs = float(np.max(np.abs(dqs_arr[k_bs])))
            q_at_be = qs_arr[k_be]
            q_at_set = qs_arr[k_set]

            # Exact planned stop link positions
            plan_pos = {lk: fk.link_pose(lk, q_plan_stop)[:3, 3] for lk in WATCH_LINKS}
            # 1) Deviation at exact brake_end (before hold pullback)
            dev_be_mm = {}
            # 2) Peak deviation during [brake_end, brake_end + 0.35s] (captures any post-brake overshoot!)
            dev_peak_post_mm = {}
            # 3) Settled deviation at brake_end + 0.35s
            dev_set_mm = {}

            post_qs = qs_arr[k_be:k_set + 1]
            if len(post_qs) == 0:
                post_qs = qs_arr[k_be:k_be + 1]
            # Also compute deviation along braking stop: first sample where |dq| < 0.02 after t_abs_bs
            post_bs_idx = np.flatnonzero((ts_arr >= t_abs_bs) & (np.max(np.abs(dqs_arr), axis=1) < 0.02))
            q_first_stop = qs_arr[int(post_bs_idx[0])] if len(post_bs_idx) else q_at_set
            dev_first_stop_mm = {}

            for lk in WATCH_LINKS:
                p_plan = plan_pos[lk]
                dev_be_mm[lk] = round(float(np.linalg.norm(fk.link_pose(lk, q_at_be)[:3, 3] - p_plan)) * 1000.0, 3)
                dev_set_mm[lk] = round(float(np.linalg.norm(fk.link_pose(lk, q_at_set)[:3, 3] - p_plan)) * 1000.0, 3)
                dev_first_stop_mm[lk] = round(float(np.linalg.norm(fk.link_pose(lk, q_first_stop)[:3, 3] - p_plan)) * 1000.0, 3)
                pk = max(float(np.linalg.norm(fk.link_pose(lk, qx)[:3, 3] - p_plan)) * 1000.0 for qx in post_qs)
                dev_peak_post_mm[lk] = round(pk, 3)

            max_be = max(dev_be_mm.values())
            max_fstop = max(dev_first_stop_mm.values())
            max_set = max(dev_set_mm.values())
            tier_rows.append({
                "trial": ti,
                "dir": dname,
                "v0_target": v0,
                "v_meas_at_brake_start": round(v_meas_at_bs, 3),
                "brake_dur_s": round(t_be - t_bs, 3),
                "q_err_inf_at_be_rad": round(float(np.max(np.abs(q_at_be - q_plan_stop))), 4),
                "q_err_inf_first_stop_rad": round(float(np.max(np.abs(q_first_stop - q_plan_stop))), 4),
                "dev_at_brake_end_mm": dev_be_mm,
                "dev_first_stop_mm": dev_first_stop_mm,
                "dev_peak_post_mm": dev_peak_post_mm,
                "dev_settled_mm": dev_set_mm,
                "max_link_be_mm": max_be,
                "max_link_fstop_mm": max_fstop,
                "max_link_set_mm": max_set,
            })
            if (ti + 1) % 8 == 0 or ti == len(TRIAL_DIRS) - 1:
                print(
                    f"  v={v0:.1f} [{ti+1:02d}/{len(TRIAL_DIRS)}] {dname:10s} v_bs={v_meas_at_bs:.2f} "
                    f"max_be={max_be:.2f}mm max_fstop={max_fstop:.2f}mm max_set={max_set:.2f}mm",
                    flush=True,
                )

        # Summarize per link (primary = dev_at_brake_end_mm AND dev_first_stop_mm, plus settled)
        per_link_be = {}
        per_link_fstop = {}
        per_link_set = {}
        for lk in WATCH_LINKS:
            v_be = np.array([r["dev_at_brake_end_mm"][lk] for r in tier_rows])
            v_fs = np.array([r["dev_first_stop_mm"][lk] for r in tier_rows])
            v_st = np.array([r["dev_settled_mm"][lk] for r in tier_rows])
            per_link_be[lk] = {
                "p50": round(float(np.percentile(v_be, 50)), 2),
                "p95": round(float(np.percentile(v_be, 95)), 2),
                "max": round(float(np.max(v_be)), 2),
                "gt_10mm": int(np.sum(v_be > 10.0)),
                "gt_20mm": int(np.sum(v_be > 20.0)),
            }
            per_link_fstop[lk] = {
                "p50": round(float(np.percentile(v_fs, 50)), 2),
                "p95": round(float(np.percentile(v_fs, 95)), 2),
                "max": round(float(np.max(v_fs)), 2),
                "gt_10mm": int(np.sum(v_fs > 10.0)),
                "gt_20mm": int(np.sum(v_fs > 20.0)),
            }
            per_link_set[lk] = {
                "p50": round(float(np.percentile(v_st, 50)), 2),
                "p95": round(float(np.percentile(v_st, 95)), 2),
                "max": round(float(np.max(v_st)), 2),
            }

        all_tiers[f"{v0:.1f}"] = {
            "n_trials": len(tier_rows),
            "v_meas_at_brake_start_p50": round(float(np.median([r["v_meas_at_brake_start"] for r in tier_rows])), 3),
            "trials_any_link_gt_10mm_at_brake_end": int(sum(1 for r in tier_rows if r["max_link_be_mm"] > 10.0)),
            "trials_any_link_gt_20mm_at_brake_end": int(sum(1 for r in tier_rows if r["max_link_be_mm"] > 20.0)),
            "trials_any_link_gt_10mm_first_stop": int(sum(1 for r in tier_rows if r["max_link_fstop_mm"] > 10.0)),
            "trials_any_link_gt_20mm_first_stop": int(sum(1 for r in tier_rows if r["max_link_fstop_mm"] > 20.0)),
            "trials_any_link_gt_10mm_settled": int(sum(1 for r in tier_rows if r["max_link_set_mm"] > 10.0)),
            "per_link_brake_end_mm": per_link_be,
            "per_link_first_stop_mm": per_link_fstop,
            "per_link_settled_mm": per_link_set,
            "trials": tier_rows,
        }

    OUT_S3.mkdir(parents=True, exist_ok=True)
    summary = {
        "round": "SPD-3",
        "stage": "S3_braking_bench",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "world": "maixsense_empty.world (obstacle-free, no mapping, uncounted)",
        "controller": "frozen ExpiringJointVelocityController + trajectory_execution_manager_node + joint_velocity_rate_limiter_node.py",
        "tiers": all_tiers,
    }
    (OUT_S3 / "S3_braking_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SPD-3 S3 BRAKING BENCH COMPLETE ===", flush=True)
    for k, d in all_tiers.items():
        w3 = d["per_link_brake_end_mm"]["wrist_link3"]
        w3f = d["per_link_first_stop_mm"]["wrist_link3"]
        print(
            f"  v={k} rad/s (n={d['n_trials']}, v_bs_p50={d['v_meas_at_brake_start_p50']}): "
            f"wrist3_be={w3['p50']}/{w3['p95']}/{w3['max']}mm (>10:{d['trials_any_link_gt_10mm_at_brake_end']}, >20:{d['trials_any_link_gt_20mm_at_brake_end']}) | "
            f"wrist3_fstop={w3f['p50']}/{w3f['p95']}/{w3f['max']}mm (>10:{d['trials_any_link_gt_10mm_first_stop']}, >20:{d['trials_any_link_gt_20mm_first_stop']})",
            flush=True,
        )


def run_bench_orchestrator() -> None:
    OUT_S3.mkdir(parents=True, exist_ok=True)
    log_dir = OUT_S3 / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    port = 12945
    env = dict(os.environ)
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
    env["ROS_HOSTNAME"] = "127.0.0.1"
    env["GAZEBO_MASTER_URI"] = "http://127.0.0.1:11945"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    FROZEN_LIB = ROOT / ".runtime_tmp/c629_build/frozen_recovered"
    FROZEN_TRACKER_BIN = ROOT / ".runtime_tmp/viscdf_round23/production_build/native/trajectory_execution_manager_node"
    FROZEN_LIMITER_PY = FROZEN_TREE / "src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py"

    # Ephemeral prefix dir so pluginlib finds frozen lib/libcare_velocity_controller.so while rospack resolves FROZEN_TREE/src
    prefix_lib = Path("/tmp/spd3_s3_prefix/lib")
    prefix_lib.mkdir(parents=True, exist_ok=True)
    for so in FROZEN_LIB.glob("*.so"):
        dst = prefix_lib / so.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(so)

    env["LD_LIBRARY_PATH"] = f"{FROZEN_LIB}:{prefix_lib}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["CMAKE_PREFIX_PATH"] = f"/tmp/spd3_s3_prefix:/opt/ros/noetic"
    env["ROS_PACKAGE_PATH"] = f"{FROZEN_TREE / 'src'}:/opt/ros/noetic/share"
    env["PYTHONPATH"] = f"{ROOT / 'devel/lib/python3/dist-packages'}:/opt/ros/noetic/lib/python3/dist-packages"
    env["GAZEBO_PLUGIN_PATH"] = f"{FROZEN_LIB}:{env.get('GAZEBO_PLUGIN_PATH', '')}".rstrip(":")

    procs: List[subprocess.Popen] = []

    def spawn_bash(cmd: str, log_name: str, cpus: str = "0-15") -> subprocess.Popen:
        lf = open(log_dir / log_name, "w")
        full_cmd = (
            f"source /opt/ros/noetic/setup.bash && "
            f"export CMAKE_PREFIX_PATH='/tmp/spd3_s3_prefix:/opt/ros/noetic' && "
            f"export ROS_PACKAGE_PATH='{FROZEN_TREE}/src:/opt/ros/noetic/share' && "
            f"export LD_LIBRARY_PATH='{FROZEN_LIB}:{prefix_lib}':\"${{LD_LIBRARY_PATH:-}}\" && "
            f"export PYTHONPATH='{ROOT}/devel/lib/python3/dist-packages:/opt/ros/noetic/lib/python3/dist-packages' && "
            f"exec taskset -c {cpus} {cmd}"
        )
        p = subprocess.Popen(["/bin/bash", "-lc", full_cmd], env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(p)
        return p

    try:
        spawn_bash(f"rosmaster --core -p {port}", "rosmaster.log", cpus="0-15")
        time.sleep(2.0)

        gz_launch = FROZEN_TREE / "src/arm_description/launch/gazebo_velocity_control.launch"
        spawn_bash(
            f"roslaunch '{gz_launch}' "
            "use_command_watchdog:=true gazebo_gui:=false use_rviz:=false "
            "initial_joint2:=0.25 initial_joint4:=0.35 initial_wrist_joint2:=0.35",
            "gazebo.log",
            cpus="10-15",
        )
        time.sleep(12.0)

        cfg = FROZEN_TREE / "src/egocentric_arm_planner/config/planner_phase1_c4_3_planner.yaml"
        load_cmd = (
            f"source /opt/ros/noetic/setup.bash && "
            f"rosparam load '{cfg}' /trajectory_execution_manager_node && "
            f"rosparam load '{cfg}' /joint_velocity_rate_limiter"
        )
        subprocess.run(["/bin/bash", "-lc", load_cmd], env=env, check=True)

        spawn_bash(
            f"'{FROZEN_TRACKER_BIN}' __name:=trajectory_execution_manager_node "
            f"_base_frame:=base_link _ee_frame:=EE_link "
            f"_execution/input_trajectory:=/care_planner/committed_trajectory "
            f"_execution/primitive_tracking_guard:=false "
            f"_execution/output_velocity_command:=/care_planner/execution/tracker_velocity_desired "
            f"_execution/limiter_output_command:=/care_arm/arm_group_velocity_controller/requested_command "
            f"_execution/external_safety_hold_topic:=/care_planner/execution_gcdf/hard_hold "
            f"_execution/vbc_safety_hold_topic:=/care_planner/execution/predicted_vbc_verification_hold",
            "tracker.log",
            cpus="0-9",
        )
        spawn_bash(
            f"/usr/bin/python3 -u '{FROZEN_LIMITER_PY}' __name:=joint_velocity_rate_limiter "
            f"_rate:=100.0 _input_timeout:=0.10 "
            f"_input_topic:=/care_planner/execution/tracker_velocity_desired "
            f"_output_topic:=/care_arm/arm_group_velocity_controller/requested_command "
            f"_stamped_output_topic:=/care_arm/arm_group_velocity_controller/command_stamped "
            f"_summary_topic:=/care_planner/execution/rate_limiter_summary "
            f"_external_safety_hold_topic:=/care_planner/execution_gcdf/hard_hold "
            f"_vbc_safety_hold_topic:=/care_planner/execution/predicted_vbc_verification_hold",
            "limiter.log",
            cpus="0-9",
        )
        time.sleep(3.0)

        drv_cmd = (
            f"source /opt/ros/noetic/setup.bash && "
            f"export PYTHONPATH='{ROOT}/devel/lib/python3/dist-packages:/opt/ros/noetic/lib/python3/dist-packages' && "
            f"exec /usr/bin/python3 -Bu '{Path(__file__).resolve()}' --driver"
        )
        subprocess.run(["/bin/bash", "-lc", drv_cmd], env=env, check=True)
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


if __name__ == "__main__":
    if "--driver" in sys.argv:
        run_driver()
    else:
        run_bench_orchestrator()
