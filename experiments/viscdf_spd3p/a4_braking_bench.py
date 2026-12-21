#!/usr/bin/env python3
"""SPD-3' A4: Realistic-Path Braking Bench (0.4, 0.5, 0.6 rad/s, 64 trials/tier = 192 trials, Uncounted).

Uses the EXACT frozen Gazebo + ExpiringJointVelocityController + trajectory_execution_manager_node
+ joint_velocity_rate_limiter_node.py in maixsense_empty.world (ZERO edits to frozen code).
Each trial runs the exact realistic contingency path:
  ramp-up -> committed segment (0.15 s @ v0*u) -> contingency v/a braking tail -> hold,
intentionally NOT sending a next segment at t_commit_end so the tracker naturally transitions into
the pre-certified braking tail.

Measures:
  - Braking onset delay from t_commit_end ("next segment expected") to actual command & measured decel onset (ms).
  - Exact per-link 3D Euclidean deviation (actual stop vs planned stop q_plan_stop, mm):
    brake_end, first_stop, peak_post [t_brake_end, t_brake_end+0.30s] (worst of lag + overshoot), and settled.
  - Counts > 10 mm and > 8 mm, and selects speed cap = highest tier with max_dev < 8.0 mm (else NONE).
"""
from __future__ import annotations

import json
import os
import shutil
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
OUT_A4 = STUDY / "viscdf_spd3p/A4"
BJT = timezone(timedelta(hours=8))

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "wrist_joint1", "wrist_joint2", "wrist_joint3"]
WATCH_LINKS = ["link1", "link2", "link3", "link4", "wrist_link1", "wrist_link2", "wrist_link3"]
A_LIM = np.array([3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 6.0], dtype=np.float64)
BRAKE_DT = 0.05
COMMIT_S = 0.15

# Two well-separated safe arm configurations -> 2 x 32 = 64 trials per speed tier (>= 60 required!)
Q_BASES: List[Tuple[str, np.ndarray]] = [
    ("cfgA", np.array([0.0, 0.25, 0.0, 0.35, 0.0, 0.35, 0.0], dtype=np.float64)),
    ("cfgB", np.array([0.20, 0.45, -0.20, 0.50, 0.20, 0.45, -0.20], dtype=np.float64)),
]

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

SPEED_TIERS = [0.4, 0.5, 0.6]


def build_committed_plus_brake_traj(q_start: np.ndarray, v_target: np.ndarray, commit_s: float = COMMIT_S, hold_s: float = 0.35):
    """Build ramp-up -> committed segment (commit_s @ v_target) -> contingency v/a brake -> hold."""
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    import rospy

    msg = JointTrajectory()
    msg.joint_names = list(JOINT_NAMES)
    q = q_start.copy()
    v = np.zeros(7, dtype=np.float64)
    t_ns = 0
    dt = BRAKE_DT
    dt_ns = int(round(dt * 1e9))

    def add_pt(tns: int, qv: np.ndarray, vv: np.ndarray, av: np.ndarray):
        pt = JointTrajectoryPoint()
        pt.positions = qv.tolist()
        pt.velocities = vv.tolist()
        pt.accelerations = av.tolist()
        pt.time_from_start = rospy.Duration(0, tns)
        msg.points.append(pt)

    add_pt(0, q, v, np.zeros(7))

    # 1. Ramp up from 0 to v_target @ A_LIM + 0.10 s settle cruise
    for _ in range(30):
        dv = np.clip(v_target - v, -A_LIM * dt, A_LIM * dt)
        vn = v + dv
        q = q + 0.5 * (v + vn) * dt
        t_ns += dt_ns
        add_pt(t_ns, q, vn, (vn - v) / dt)
        v = vn
        if float(np.max(np.abs(v_target - v))) <= 1e-6:
            break

    # Extra 0.10 s steady cruise before committed segment so arm is truly at steady v_target
    for _ in range(2):
        q = q + v * dt
        t_ns += dt_ns
        add_pt(t_ns, q, v, np.zeros(7))

    # 2. Committed segment of length commit_s (0.15 s = 3 steps @ 0.05 s)
    n_commit = max(1, int(round(commit_s / dt)))
    for _ in range(n_commit):
        q = q + v * dt
        t_ns += dt_ns
        add_pt(t_ns, q, v, np.zeros(7))

    # t_commit_end = exact moment "next segment was supposed to arrive" -> tracker enters contingency brake
    t_commit_end_s = t_ns * 1e-9

    # 3. Exact frozen contingency braking tail @ A_LIM until v == 0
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

    return msg, t_commit_end_s, t_brake_end_s, q_plan_stop


def build_return_traj(q_from: np.ndarray, q_to: np.ndarray, dur_s: float = 0.45):
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    import rospy

    msg = JointTrajectory()
    msg.joint_names = list(JOINT_NAMES)
    steps = max(4, int(round(dur_s / 0.05)))
    for k in range(steps + 1):
        u = k / float(steps)
        s = 10 * u**3 - 15 * u**4 + 6 * u**5
        ds = (30 * u**2 - 60 * u**3 + 30 * u**4) / dur_s
        pt = JointTrajectoryPoint()
        pt.positions = ((1.0 - s) * q_from + s * q_to).tolist()
        pt.velocities = (ds * (q_to - q_from)).tolist()
        pt.accelerations = [0.0] * 7
        pt.time_from_start = rospy.Duration(u * dur_s)
        msg.points.append(pt)
    pt = JointTrajectoryPoint()
    pt.positions = q_to.tolist()
    pt.velocities = [0.0] * 7
    pt.accelerations = [0.0] * 7
    pt.time_from_start = rospy.Duration(dur_s + 0.10)
    msg.points.append(pt)
    return msg


def run_driver() -> None:
    import rospy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray
    from trajectory_msgs.msg import JointTrajectory

    sys.path.insert(0, str(WT / "experiments/viscdf_spd3"))
    import s2_s4_offline_analysis as s2
    fk = s2.UrdfKinematics(ARM_URDF)

    rospy.init_node("spd3p_a4_braking_bench", anonymous=False, disable_signals=True)
    lock = threading.Lock()
    js_buf: List[Tuple[float, np.ndarray, np.ndarray]] = []
    cmd_buf: List[Tuple[float, np.ndarray]] = []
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

    def cmd_cb(msg: Float64MultiArray):
        if len(msg.data) >= 7:
            t = rospy.Time.now().to_sec()
            v = np.array(msg.data[:7], dtype=np.float64)
            with lock:
                cmd_buf.append((t, v))
                if len(cmd_buf) > 5000:
                    del cmd_buf[:2000]

    rospy.Subscriber("/care_arm/joint_states", JointState, js_cb, queue_size=50)
    rospy.Subscriber("/care_arm/arm_group_velocity_controller/requested_command", Float64MultiArray, cmd_cb, queue_size=50)
    pub = rospy.Publisher("/care_planner/committed_trajectory", JointTrajectory, queue_size=5)

    t_wait0 = time.monotonic()
    while time.monotonic() - t_wait0 < 30.0:
        with lock:
            ok_js = latest_js["q"] is not None
        if ok_js and pub.get_num_connections() >= 1:
            break
        time.sleep(0.1)
    assert latest_js["q"] is not None and pub.get_num_connections() >= 1, "A4 bench not ready"
    total_trials = len(SPEED_TIERS) * len(Q_BASES) * len(TRIAL_DIRS)
    print(f"[A4 BENCH READY] tracker connected, starting {total_trials} trials (64/tier)...", flush=True)

    def sim_sleep(dur_s: float):
        t0 = rospy.Time.now().to_sec()
        while rospy.Time.now().to_sec() - t0 < dur_s:
            time.sleep(0.008)

    def move_to_pose(q_target: np.ndarray):
        with lock:
            q_cur = latest_js["q"].copy()
        dist = float(np.max(np.abs(q_cur - q_target)))
        if dist > 0.015:
            dur = max(0.35, dist / 1.0)
            rtraj = build_return_traj(q_cur, q_target, dur_s=dur)
            rtraj.header.stamp = rospy.Time.now()
            pub.publish(rtraj)
            sim_sleep(dur + 0.16)
        for _ in range(25):
            with lock:
                dq_cur = latest_js["dq"].copy()
            if float(np.max(np.abs(dq_cur))) < 0.010:
                break
            sim_sleep(0.03)

    all_tiers: Dict[str, Any] = {}
    for v0 in SPEED_TIERS:
        tier_rows = []
        n_tier = len(Q_BASES) * len(TRIAL_DIRS)
        print(f"\n=== A4 Speed Tier v0 = {v0:.1f} rad/s ({n_tier} trials) ===", flush=True)
        ti = 0
        for cfg_name, q_base in Q_BASES:
            for dname, dvec in TRIAL_DIRS:
                move_to_pose(q_base)
                with lock:
                    q_start = latest_js["q"].copy()
                    js_buf.clear()
                    cmd_buf.clear()

                u = np.asarray(dvec, dtype=np.float64)
                u_inf = u / max(1e-9, float(np.max(np.abs(u))))
                u_l2 = u / max(1e-9, float(np.linalg.norm(u)))
                v_target = v0 * u_inf

                traj, t_ce, t_be, q_plan_stop = build_committed_plus_brake_traj(q_start, v_target, commit_s=COMMIT_S, hold_s=0.35)
                t_pub = rospy.Time.now()
                traj.header.stamp = t_pub
                t_pub_s = t_pub.to_sec()
                pub.publish(traj)

                sim_sleep(t_be + 0.30)
                with lock:
                    samples = list(js_buf)
                    cmds = list(cmd_buf)

                ts_arr = np.array([s[0] for s in samples], dtype=np.float64)
                qs_arr = np.array([s[1] for s in samples], dtype=np.float64)
                dqs_arr = np.array([s[2] for s in samples], dtype=np.float64)

                t_abs_ce = t_pub_s + t_ce
                t_abs_be = t_pub_s + t_be
                t_abs_set = t_abs_be + 0.25

                k_ce = int(np.clip(np.searchsorted(ts_arr, t_abs_ce, "left"), 0, len(ts_arr) - 1))
                k_be = int(np.clip(np.searchsorted(ts_arr, t_abs_be, "left"), 0, len(ts_arr) - 1))
                k_set = int(np.clip(np.searchsorted(ts_arr, t_abs_set, "left"), 0, len(ts_arr) - 1))

                # Measure braking onset delay from t_abs_ce ("next segment expected") to actual decel onset
                v_proj = dqs_arr @ u_l2
                v_proj_ce = float(v_proj[k_ce])
                thresh_meas = v_proj_ce - max(0.025, 0.08 * abs(v_proj_ce))
                post_ce_decel = np.flatnonzero((ts_arr >= t_abs_ce) & (v_proj <= thresh_meas))
                meas_decel_delay_ms = round(float(ts_arr[int(post_ce_decel[0])] - t_abs_ce) * 1000.0, 2) if len(post_ce_decel) else 0.0

                cmd_decel_delay_ms = 0.0
                if cmds:
                    cts = np.array([c[0] for c in cmds], dtype=np.float64)
                    cvs = np.array([c[1] for c in cmds], dtype=np.float64) @ u_l2
                    k_cce = int(np.clip(np.searchsorted(cts, t_abs_ce, "left"), 0, len(cts) - 1))
                    cv_ce = float(cvs[k_cce])
                    c_idx = np.flatnonzero((cts >= t_abs_ce) & (cvs <= cv_ce - max(0.02, 0.08 * abs(cv_ce))))
                    if len(c_idx):
                        cmd_decel_delay_ms = round(float(cts[int(c_idx[0])] - t_abs_ce) * 1000.0, 2)

                v_meas_at_ce = float(np.max(np.abs(dqs_arr[k_ce])))
                q_at_be = qs_arr[k_be]
                q_at_set = qs_arr[k_set]
                post_qs = qs_arr[k_be:k_set + 1]
                if len(post_qs) == 0:
                    post_qs = qs_arr[k_be:k_be + 1]
                post_ce_stop = np.flatnonzero((ts_arr >= t_abs_ce) & (np.max(np.abs(dqs_arr), axis=1) < 0.02))
                q_first_stop = qs_arr[int(post_ce_stop[0])] if len(post_ce_stop) else q_at_set

                plan_pos = {lk: fk.link_pose(lk, q_plan_stop)[:3, 3] for lk in WATCH_LINKS}
                dev_be_mm, dev_fstop_mm, dev_peak_mm, dev_set_mm = {}, {}, {}, {}
                for lk in WATCH_LINKS:
                    p_plan = plan_pos[lk]
                    dev_be_mm[lk] = round(float(np.linalg.norm(fk.link_pose(lk, q_at_be)[:3, 3] - p_plan)) * 1000.0, 3)
                    dev_fstop_mm[lk] = round(float(np.linalg.norm(fk.link_pose(lk, q_first_stop)[:3, 3] - p_plan)) * 1000.0, 3)
                    dev_set_mm[lk] = round(float(np.linalg.norm(fk.link_pose(lk, q_at_set)[:3, 3] - p_plan)) * 1000.0, 3)
                    pk = max(float(np.linalg.norm(fk.link_pose(lk, qx)[:3, 3] - p_plan)) * 1000.0 for qx in post_qs)
                    dev_peak_mm[lk] = round(max(pk, dev_fstop_mm[lk]), 3)

                tier_rows.append({
                    "trial": ti,
                    "cfg": cfg_name,
                    "dir": dname,
                    "v0_target": v0,
                    "v_meas_at_commit_end": round(v_meas_at_ce, 3),
                    "meas_decel_delay_ms": meas_decel_delay_ms,
                    "cmd_decel_delay_ms": cmd_decel_delay_ms,
                    "dev_at_brake_end_mm": dev_be_mm,
                    "dev_first_stop_mm": dev_fstop_mm,
                    "dev_peak_post_mm": dev_peak_mm,
                    "dev_settled_mm": dev_set_mm,
                    "max_link_be_mm": max(dev_be_mm.values()),
                    "max_link_fstop_mm": max(dev_fstop_mm.values()),
                    "max_link_peak_mm": max(dev_peak_mm.values()),
                })
                ti += 1
                if ti % 16 == 0 or ti == n_tier:
                    print(
                        f"  v={v0:.1f} [{ti:02d}/{n_tier}] {cfg_name}/{dname:9s} v_ce={v_meas_at_ce:.2f} "
                        f"dly={meas_decel_delay_ms:.1f}ms max_be={max(dev_be_mm.values()):.2f}mm max_pk={max(dev_peak_mm.values()):.2f}mm",
                        flush=True,
                    )

        per_link_pk, per_link_be, per_link_fs = {}, {}, {}
        for lk in WATCH_LINKS:
            v_pk = np.array([r["dev_peak_post_mm"][lk] for r in tier_rows])
            v_be = np.array([r["dev_at_brake_end_mm"][lk] for r in tier_rows])
            v_fs = np.array([r["dev_first_stop_mm"][lk] for r in tier_rows])
            per_link_pk[lk] = {
                "p50": round(float(np.percentile(v_pk, 50)), 2),
                "p95": round(float(np.percentile(v_pk, 95)), 2),
                "max": round(float(np.max(v_pk)), 2),
                "gt_8mm": int(np.sum(v_pk > 8.0)),
                "gt_10mm": int(np.sum(v_pk > 10.0)),
            }
            per_link_be[lk] = {
                "p50": round(float(np.percentile(v_be, 50)), 2),
                "p95": round(float(np.percentile(v_be, 95)), 2),
                "max": round(float(np.max(v_be)), 2),
                "gt_8mm": int(np.sum(v_be > 8.0)),
                "gt_10mm": int(np.sum(v_be > 10.0)),
            }
            per_link_fs[lk] = {
                "p50": round(float(np.percentile(v_fs, 50)), 2),
                "p95": round(float(np.percentile(v_fs, 95)), 2),
                "max": round(float(np.max(v_fs)), 2),
                "gt_10mm": int(np.sum(v_fs > 10.0)),
            }

        mdlys = np.array([r["meas_decel_delay_ms"] for r in tier_rows])
        cdlys = np.array([r["cmd_decel_delay_ms"] for r in tier_rows])
        max_any_pk = round(float(max(r["max_link_peak_mm"] for r in tier_rows)), 2)
        max_any_be = round(float(max(r["max_link_be_mm"] for r in tier_rows)), 2)

        all_tiers[f"{v0:.1f}"] = {
            "n_trials": len(tier_rows),
            "v_meas_at_commit_end_p50": round(float(np.median([r["v_meas_at_commit_end"] for r in tier_rows])), 3),
            "meas_decel_delay_ms_p50": round(float(np.percentile(mdlys, 50)), 2),
            "meas_decel_delay_ms_max": round(float(np.max(mdlys)), 2),
            "cmd_decel_delay_ms_p50": round(float(np.percentile(cdlys, 50)), 2),
            "cmd_decel_delay_ms_max": round(float(np.max(cdlys)), 2),
            "max_any_link_peak_mm": max_any_pk,
            "max_any_link_brake_end_mm": max_any_be,
            "trials_any_link_gt_8mm_peak": int(sum(1 for r in tier_rows if r["max_link_peak_mm"] > 8.0)),
            "trials_any_link_gt_10mm_peak": int(sum(1 for r in tier_rows if r["max_link_peak_mm"] > 10.0)),
            "trials_any_link_gt_10mm_be": int(sum(1 for r in tier_rows if r["max_link_be_mm"] > 10.0)),
            "per_link_peak_mm": per_link_pk,
            "per_link_brake_end_mm": per_link_be,
            "per_link_first_stop_mm": per_link_fs,
            "trials": tier_rows,
        }

    # Speed cap selection: highest tier with max_any_link_peak_mm < 8.0 mm
    selected_cap = None
    for v0 in SPEED_TIERS:
        if all_tiers[f"{v0:.1f}"]["max_any_link_peak_mm"] < 8.0:
            selected_cap = v0

    OUT_A4.mkdir(parents=True, exist_ok=True)
    summary = {
        "round": "SPD-3p",
        "stage": "A4_braking_bench",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "selected_speed_cap_rad_s": selected_cap,
        "tiers": all_tiers,
    }
    (OUT_A4 / "A4_braking_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SPD-3' A4 BRAKING BENCH COMPLETE ===", flush=True)
    for k, d in all_tiers.items():
        w3 = d["per_link_peak_mm"]["wrist_link3"]
        print(
            f"  v={k} rad/s (n={d['n_trials']}): max_any_pk={d['max_any_link_peak_mm']}mm "
            f"(>8:{d['trials_any_link_gt_8mm_peak']}, >10:{d['trials_any_link_gt_10mm_peak']}) "
            f"wrist3={w3['p50']}/{w3['p95']}/{w3['max']}mm | delay p50/max={d['meas_decel_delay_ms_p50']}/{d['meas_decel_delay_ms_max']}ms",
            flush=True,
        )
    print(f"  ==> SELECTED SPEED CAP = {selected_cap} rad/s", flush=True)


def run_bench_orchestrator() -> None:
    OUT_A4.mkdir(parents=True, exist_ok=True)
    log_dir = OUT_A4 / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    port = 12955
    env = dict(os.environ)
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
    env["ROS_HOSTNAME"] = "127.0.0.1"
    env["GAZEBO_MASTER_URI"] = "http://127.0.0.1:11955"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    FROZEN_LIB = ROOT / ".runtime_tmp/c629_build/frozen_recovered"
    FROZEN_TRACKER_BIN = ROOT / ".runtime_tmp/viscdf_round23/production_build/native/trajectory_execution_manager_node"
    FROZEN_LIMITER_PY = FROZEN_TREE / "src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py"

    prefix_root = Path("/tmp/spd3p_a4_prefix")
    prefix_lib = prefix_root / "lib"
    prefix_lib.mkdir(parents=True, exist_ok=True)
    for so in FROZEN_LIB.glob("*.so"):
        dst = prefix_lib / so.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(so)

    env["LD_LIBRARY_PATH"] = f"{FROZEN_LIB}:{prefix_lib}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["CMAKE_PREFIX_PATH"] = f"{prefix_root}:/opt/ros/noetic"
    env["ROS_PACKAGE_PATH"] = f"{FROZEN_TREE / 'src'}:/opt/ros/noetic/share"
    env["PYTHONPATH"] = f"{ROOT / 'devel/lib/python3/dist-packages'}:/opt/ros/noetic/lib/python3/dist-packages"
    env["GAZEBO_PLUGIN_PATH"] = f"{FROZEN_LIB}:{env.get('GAZEBO_PLUGIN_PATH', '')}".rstrip(":")

    procs: List[subprocess.Popen] = []

    def spawn_bash(cmd: str, log_name: str, cpus: str = "0-15") -> subprocess.Popen:
        lf = open(log_dir / log_name, "w")
        full_cmd = (
            f"source /opt/ros/noetic/setup.bash && "
            f"export CMAKE_PREFIX_PATH='{prefix_root}:/opt/ros/noetic' && "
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
            cpus="0-15",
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
            cpus="0-15",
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
        shutil.rmtree(prefix_root, ignore_errors=True)


if __name__ == "__main__":
    if "--driver" in sys.argv:
        run_driver()
    else:
        run_bench_orchestrator()
