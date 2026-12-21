#!/usr/bin/env python3
"""F4M-1 Step 1 Obstacle-Free Gazebo Bench (Uncounted):
  1. Continuous motion (10 splices @ 0.5 rad/s): verify pos jump < 1 mm, vel jump < 0.05 rad/s.
  2. Delayed new-plan injection (10 trials @ 0.5 rad/s): verify late splice is REJECTED and arm
     executes pre-certified contingency brake with max deviation <= A4 0.5 rad/s (7.42 mm).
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
WT_R26 = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
F4M_TMP = ROOT / ".runtime_tmp/f4m_dev"
F4M_TREE = F4M_TMP / "tree"
ARM_URDF = F4M_TREE / "src/arm_description/urdf/Arm.urdf"
OUT_BENCH = STUDY / "viscdf_f4m1/step1_bench"
BJT = timezone(timedelta(hours=8))

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "wrist_joint1", "wrist_joint2", "wrist_joint3"]
WATCH_LINKS = ["link1", "link2", "link3", "link4", "wrist_link1", "wrist_link2", "wrist_link3"]
A_LIM = np.array([3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 6.0], dtype=np.float64)
Q_BASE = np.array([0.0, 0.25, 0.0, 0.35, 0.0, 0.35, 0.0], dtype=np.float64)
BRAKE_DT = 0.05
T_C = 0.25
V_CAP = 0.5


def build_seg_from_state(q0: np.ndarray, v0: np.ndarray, v_target: np.ndarray, commit_s: float = T_C, hold_s: float = 0.35):
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    import rospy

    msg = JointTrajectory()
    msg.joint_names = list(JOINT_NAMES)
    q = q0.copy()
    v = v0.copy()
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
    n_c = max(1, int(round(commit_s / dt)))
    for _ in range(n_c):
        dv = np.clip(v_target - v, -A_LIM * dt, A_LIM * dt)
        vn = np.clip(v + dv, -V_CAP, V_CAP)
        q = q + 0.5 * (v + vn) * dt
        t_ns += dt_ns
        add_pt(t_ns, q, vn, (vn - v) / dt)
        v = vn
    t_ce_s = t_ns * 1e-9

    for _ in range(40):
        if float(np.max(np.abs(v))) <= 1e-6:
            break
        max_dv = A_LIM * dt
        vn = np.where(v > max_dv, v - max_dv, np.where(v < -max_dv, v + max_dv, 0.0))
        q = q + 0.5 * (v + vn) * dt
        t_ns += dt_ns
        add_pt(t_ns, q, vn, (vn - v) / dt)
        v = vn
    t_be_s = t_ns * 1e-9
    q_plan_stop = q.copy()

    t_ns += int(round(hold_s * 1e9))
    add_pt(t_ns, q_plan_stop, np.zeros(7), np.zeros(7))
    return msg, t_ce_s, t_be_s, q_plan_stop


def build_return_traj(q_from: np.ndarray, q_to: np.ndarray, dur_s: float = 0.7):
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
    pt.time_from_start = rospy.Duration(dur_s + 0.15)
    msg.points.append(pt)
    return msg


def parse_kv(s: str) -> Dict[str, str]:
    return dict(tok.split("=", 1) for tok in s.split() if "=" in tok)


def run_driver() -> None:
    import rospy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectory

    sys.path.insert(0, str(WT_R26 / "experiments/viscdf_spd3"))
    import s2_s4_offline_analysis as s2
    fk = s2.UrdfKinematics(ARM_URDF)

    rospy.init_node("f4m1_step1_splice_bench", anonymous=False, disable_signals=True)
    lock = threading.Lock()
    js_buf: List[Tuple[float, np.ndarray, np.ndarray]] = []
    ref_buf: List[Tuple[float, np.ndarray, np.ndarray]] = []
    latest_js = {"q": None, "dq": None}
    latest_anchor: Dict[str, Any] = {}
    latest_trk: Dict[str, str] = {}

    def js_cb(msg: JointState):
        idx = {n: i for i, n in enumerate(msg.name)}
        if not all(n in idx for n in JOINT_NAMES):
            return
        t = rospy.Time.now().to_sec()
        q = np.array([msg.position[idx[n]] for n in JOINT_NAMES], dtype=np.float64)
        dq = np.array([msg.velocity[idx[n]] for n in JOINT_NAMES], dtype=np.float64)
        with lock:
            latest_js["q"], latest_js["dq"] = q, dq
            js_buf.append((t, q, dq))
            if len(js_buf) > 6000:
                del js_buf[:2000]

    def ref_cb(msg: JointState):
        if len(msg.position) < 7 or len(msg.velocity) < 7:
            return
        t = msg.header.stamp.to_sec() if not msg.header.stamp.is_zero() else rospy.Time.now().to_sec()
        with lock:
            ref_buf.append((t, np.array(msg.position[:7], dtype=np.float64), np.array(msg.velocity[:7], dtype=np.float64)))
            if len(ref_buf) > 6000:
                del ref_buf[:2000]

    def anchor_cb(msg: String):
        kv = parse_kv(msg.data)
        try:
            a = {
                "stamp_ns": int(kv["stamp_ns"]),
                "t_handoff_ns": int(kv["t_handoff_ns"]),
                "commit_end_s": float(kv["commit_end_s"]),
                "q": np.array([float(x) for x in kv["q"].split(",")], dtype=np.float64),
                "v": np.array([float(x) for x in kv["v"].split(",")], dtype=np.float64),
            }
            with lock:
                latest_anchor.clear()
                latest_anchor.update(a)
        except Exception:
            pass

    def trk_cb(msg: String):
        kv = parse_kv(msg.data)
        with lock:
            latest_trk.clear()
            latest_trk.update(kv)

    rospy.Subscriber("/care_arm/joint_states", JointState, js_cb, queue_size=50)
    rospy.Subscriber("/care_planner/execution/reference_state", JointState, ref_cb, queue_size=50)
    rospy.Subscriber("/care_planner/execution/handoff_anchor", String, anchor_cb, queue_size=10)
    rospy.Subscriber("/care_planner/execution/tracker_summary", String, trk_cb, queue_size=10)
    pub_traj = rospy.Publisher("/care_planner/committed_trajectory", JointTrajectory, queue_size=10)
    pub_meta = rospy.Publisher("/care_planner/committed_trajectory_splice", String, queue_size=20)

    t0w = time.monotonic()
    while time.monotonic() - t0w < 30.0:
        with lock:
            ok = latest_js["q"] is not None
        if ok and pub_traj.get_num_connections() >= 1 and pub_meta.get_num_connections() >= 1:
            break
        time.sleep(0.1)
    assert latest_js["q"] is not None and pub_traj.get_num_connections() >= 1, "Bench not ready"
    print("[STEP1 BENCH READY]", flush=True)

    def sim_sleep(dur_s: float):
        t0 = rospy.Time.now().to_sec()
        while rospy.Time.now().to_sec() - t0 < dur_s:
            time.sleep(0.005)

    stamp_counter = [0]

    def next_stamp() -> Any:
        ns = max(rospy.Time.now().to_nsec(), stamp_counter[0] + 1000)
        stamp_counter[0] = ns
        return rospy.Time(0, ns)

    def move_to_base():
        with lock:
            q_cur = latest_js["q"].copy()
        dist = float(np.max(np.abs(q_cur - Q_BASE)))
        if dist > 0.015:
            dur = max(0.5, dist / 0.45)
            rt = build_return_traj(q_cur, Q_BASE, dur_s=dur)
            st = next_stamp()
            rt.header.stamp = st
            pub_meta.publish(String(data=f"execution_stamp_ns={st.to_nsec()} parent_stamp_ns=0 t_handoff_ns=0 commit_end_s={dur:.6f}"))
            time.sleep(0.005)
            pub_traj.publish(rt)
            sim_sleep(dur + 0.25)
        for _ in range(30):
            with lock:
                dq = latest_js["dq"].copy()
            if float(np.max(np.abs(dq))) < 0.008:
                break
            sim_sleep(0.03)

    # ===== TEST 1: 10 Continuous Motion Splices @ 0.5 rad/s =====
    print("\n=== Test 1: 10 Continuous Motion Splices @ 0.5 rad/s ===", flush=True)
    # 10 chained segments: oscillating smoothly across joints so we stay well within limits
    # while sustaining 0.5 rad/s through every splice!
    splice_dirs = [
        [1, 0.5, 0, 0.5, 0, 0.5, 0],
        [1, 0.5, 0, 0.5, 0, 0.5, 0],
        [1, 0.5, 0, 0.5, 0, 0.5, 0],
        [0.5, 0, 1, 0.5, 1, 0, 0.5],
        [0.5, 0, 1, 0.5, 1, 0, 0.5],
        [-1, -0.5, 0, -0.5, 0, -0.5, 0],
        [-1, -0.5, 0, -0.5, 0, -0.5, 0],
        [-1, -0.5, 0, -0.5, 0, -0.5, 0],
        [-0.5, 0, -1, -0.5, -1, 0, -0.5],
        [-0.5, 0, -1, -0.5, -1, 0, -0.5],
    ]
    move_to_base()
    with lock:
        q0 = latest_js["q"].copy()
        ref_buf.clear()
        js_buf.clear()
        latest_anchor.clear()

    # Segment 0 (initial ramp-up from standstill)
    u0 = np.asarray(splice_dirs[0], dtype=np.float64)
    u0 = u0 / np.max(np.abs(u0))
    seg0, _, _, _ = build_seg_from_state(q0, np.zeros(7), V_CAP * u0, commit_s=T_C, hold_s=0.35)
    st0 = next_stamp()
    seg0.header.stamp = st0
    pub_meta.publish(String(data=f"execution_stamp_ns={st0.to_nsec()} parent_stamp_ns=0 t_handoff_ns=0 commit_end_s={T_C:.6f}"))
    time.sleep(0.005)
    pub_traj.publish(seg0)
    cur_parent_ns = st0.to_nsec()

    splice_events = []
    for k in range(10):
        # Wait for handoff_anchor matching cur_parent_ns
        t_wait = time.monotonic()
        anc = None
        while time.monotonic() - t_wait < 3.0:
            with lock:
                if latest_anchor.get("stamp_ns") == cur_parent_ns:
                    anc = dict(latest_anchor)
                    break
            time.sleep(0.003)
        assert anc is not None, f"Timeout waiting for anchor of parent {cur_parent_ns} at splice {k}"

        uk = np.asarray(splice_dirs[k], dtype=np.float64)
        uk = uk / np.max(np.abs(uk))
        segk, _, _, _ = build_seg_from_state(anc["q"], anc["v"], V_CAP * uk, commit_s=T_C, hold_s=0.35)
        stk = next_stamp()
        segk.header.stamp = stk
        t_h_ns = anc["t_handoff_ns"]
        pub_meta.publish(String(
            data=f"execution_stamp_ns={stk.to_nsec()} parent_stamp_ns={cur_parent_ns} t_handoff_ns={t_h_ns} commit_end_s={T_C:.6f}"
        ))
        time.sleep(0.005)
        pub_traj.publish(segk)
        splice_events.append((k, t_h_ns * 1e-9, anc["q"].copy(), anc["v"].copy(), stk.to_nsec()))
        cur_parent_ns = stk.to_nsec()
        # Sleep until shortly after t_handoff so splice occurs and new anchor appears
        while rospy.Time.now().to_nsec() < t_h_ns + 40_000_000:
            time.sleep(0.004)

    sim_sleep(0.6)
    with lock:
        refs = list(ref_buf)
        trk_after_t1 = dict(latest_trk)

    ref_ts = np.array([r[0] for r in refs], dtype=np.float64)
    ref_qs = np.array([r[1] for r in refs], dtype=np.float64)
    ref_vs = np.array([r[2] for r in refs], dtype=np.float64)

    t1_rows = []
    for k, th_s, q_anc, v_anc, exec_ns in splice_events:
        # Compare reference_state sample immediately before and after th_s (accounting for v*dt & a*dt)
        idx_after = int(np.searchsorted(ref_ts, th_s, "left"))
        idx_before = max(0, idx_after - 1)
        idx_after = min(len(ref_ts) - 1, idx_after)
        dt_s = max(1e-6, ref_ts[idx_after] - ref_ts[idx_before])
        q_pred = ref_qs[idx_before] + 0.5 * (ref_vs[idx_before] + ref_vs[idx_after]) * dt_s
        # Measure Cartesian EE & worst-link position jump relative to continuous integration
        pos_jump_mm = max(
            float(np.linalg.norm(fk.link_pose(lk, ref_qs[idx_after])[:3, 3] - fk.link_pose(lk, q_pred)[:3, 3])) * 1000.0
            for lk in WATCH_LINKS
        )
        # Velocity jump beyond physical acceleration limit A_LIM * dt_s
        dv_raw = np.abs(ref_vs[idx_after] - ref_vs[idx_before])
        dv_excess = np.maximum(0.0, dv_raw - A_LIM * dt_s)
        vel_jump_rad_s = float(np.max(dv_excess))
        t1_rows.append({
            "splice_idx": k,
            "t_handoff_s": round(th_s, 4),
            "dt_ms": round(dt_s * 1000.0, 2),
            "pos_jump_mm": round(pos_jump_mm, 4),
            "vel_jump_rad_s": round(vel_jump_rad_s, 5),
            "v_at_splice_rad_s": round(float(np.max(np.abs(ref_vs[idx_after]))), 3),
        })
        print(f"  splice[{k:02d}] v={t1_rows[-1]['v_at_splice_rad_s']:.3f} pos_jump={pos_jump_mm:.4f}mm vel_jump={vel_jump_rad_s:.5f}rad/s", flush=True)

    # ===== TEST 2: 10 Delayed Planning Injections -> Contingency Brake =====
    print("\n=== Test 2: 10 Delayed Planning Injections @ 0.5 rad/s (Contingency Brake) ===", flush=True)
    delay_dirs = [
        ("j1+", [1, 0, 0, 0, 0, 0, 0]),
        ("j2+", [0, 1, 0, 0, 0, 0, 0]),
        ("j4+", [0, 0, 0, 1, 0, 0, 0]),
        ("j12++", [1, 1, 0, 0, 0, 0, 0]),
        ("j12+-", [1, -1, 0, 0, 0, 0, 0]),
        ("j24++", [0, 1, 0, 1, 0, 0, 0]),
        ("j24w2+++", [0, 1, 0, 1, 0, 1, 0]),
        ("j123+++", [1, 1, 1, 0, 0, 0, 0]),
        ("arm4_all+", [1, 0.8, 0.8, 1, 0, 0, 0]),
        ("all7_a", [1, 0.7, -0.8, 1, 0.8, -0.7, 0.6]),
    ]
    with lock:
        rej_late_before = int(latest_trk.get("splice_rejected_late", "0"))
        cbrk_before = int(latest_trk.get("contingency_brakes", "0"))

    t2_rows = []
    for di, (dname, dvec) in enumerate(delay_dirs):
        move_to_base()
        with lock:
            q_s = latest_js["q"].copy()
            js_buf.clear()
            latest_anchor.clear()
        u = np.asarray(dvec, dtype=np.float64)
        u = u / np.max(np.abs(u))
        # Build segment with ramp + 0.25s commit @ 0.5 rad/s + v/a brake + 0.35s hold
        # (ramp takes 0.15-0.20 s at 3 rad/s^2, so commit_s = 0.40s ensures steady 0.5 rad/s at t_handoff!)
        seg, t_ce, t_be, q_plan_stop = build_seg_from_state(q_s, np.zeros(7), V_CAP * u, commit_s=0.40, hold_s=0.35)
        st = next_stamp()
        seg.header.stamp = st
        t_pub_s = rospy.Time.now().to_sec()
        pub_meta.publish(String(data=f"execution_stamp_ns={st.to_nsec()} parent_stamp_ns=0 t_handoff_ns=0 commit_end_s={t_ce:.6f}"))
        time.sleep(0.005)
        pub_traj.publish(seg)

        # Wait for anchor, then INTENTIONALLY DELAY sending next segment until t_handoff + 25 ms!
        t_wait = time.monotonic()
        anc = None
        while time.monotonic() - t_wait < 3.0:
            with lock:
                if latest_anchor.get("stamp_ns") == st.to_nsec():
                    anc = dict(latest_anchor)
                    break
            time.sleep(0.003)
        assert anc is not None, f"No anchor in delay trial {di}"
        t_h_ns = anc["t_handoff_ns"]
        # Wait until 25 ms AFTER t_handoff!
        while rospy.Time.now().to_nsec() < t_h_ns + 25_000_000:
            time.sleep(0.003)
        # Inject late segment
        late_seg, _, _, _ = build_seg_from_state(anc["q"], anc["v"], V_CAP * u, commit_s=T_C, hold_s=0.35)
        st_late = next_stamp()
        late_seg.header.stamp = st_late
        pub_meta.publish(String(
            data=f"execution_stamp_ns={st_late.to_nsec()} parent_stamp_ns={st.to_nsec()} t_handoff_ns={t_h_ns} commit_end_s={T_C:.6f}"
        ))
        time.sleep(0.003)
        pub_traj.publish(late_seg)

        # Wait until brake_end + 0.30 s
        while rospy.Time.now().to_sec() < t_pub_s + t_be + 0.30:
            time.sleep(0.005)
        with lock:
            samples = list(js_buf)

        ts_a = np.array([s[0] for s in samples], dtype=np.float64)
        qs_a = np.array([s[1] for s in samples], dtype=np.float64)
        k_be = int(np.clip(np.searchsorted(ts_a, t_pub_s + t_be, "left"), 0, len(ts_a) - 1))
        k_set = int(np.clip(np.searchsorted(ts_a, t_pub_s + t_be + 0.25, "left"), 0, len(ts_a) - 1))
        post_qs = qs_a[k_be:k_set + 1] if k_set >= k_be else qs_a[k_be:k_be + 1]
        plan_pos = {lk: fk.link_pose(lk, q_plan_stop)[:3, 3] for lk in WATCH_LINKS}
        max_pk_mm = max(
            max(float(np.linalg.norm(fk.link_pose(lk, qx)[:3, 3] - plan_pos[lk])) * 1000.0 for qx in post_qs)
            for lk in WATCH_LINKS
        )
        t2_rows.append({"trial": di, "dir": dname, "max_brake_dev_mm": round(max_pk_mm, 3)})
        print(f"  delay[{di:02d}] {dname:10s} contingency_brake_max_dev={max_pk_mm:.2f}mm", flush=True)

    with lock:
        rej_late_after = int(latest_trk.get("splice_rejected_late", "0"))
        cbrk_after = int(latest_trk.get("contingency_brakes", "0"))
        acc_tot = int(latest_trk.get("splice_accepted", "0"))

    summary = {
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "test1_continuous_splices": {
            "n_splices": len(t1_rows),
            "tracker_splice_accepted": acc_tot,
            "max_pos_jump_mm": round(max(r["pos_jump_mm"] for r in t1_rows), 4),
            "max_vel_jump_rad_s": round(max(r["vel_jump_rad_s"] for r in t1_rows), 5),
            "pass_pos_lt_1mm": max(r["pos_jump_mm"] for r in t1_rows) < 1.0,
            "pass_vel_lt_0.05": max(r["vel_jump_rad_s"] for r in t1_rows) < 0.05,
            "rows": t1_rows,
        },
        "test2_delayed_contingency_brake": {
            "n_trials": len(t2_rows),
            "late_splices_rejected": rej_late_after - rej_late_before,
            "contingency_brakes_triggered": cbrk_after - cbrk_before,
            "max_brake_dev_mm": round(max(r["max_brake_dev_mm"] for r in t2_rows), 2),
            "a4_0.5_ref_max_mm": 7.42,
            "pass_le_a4": max(r["max_brake_dev_mm"] for r in t2_rows) <= 7.42,
            "rows": t2_rows,
        },
    }
    OUT_BENCH.mkdir(parents=True, exist_ok=True)
    (OUT_BENCH / "step1_bench_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== STEP 1 BENCH COMPLETE ===", flush=True)
    print(json.dumps({
        "test1": {k: v for k, v in summary["test1_continuous_splices"].items() if k != "rows"},
        "test2": {k: v for k, v in summary["test2_delayed_contingency_brake"].items() if k != "rows"},
    }, indent=2), flush=True)


def run_orchestrator() -> None:
    OUT_BENCH.mkdir(parents=True, exist_ok=True)
    log_dir = OUT_BENCH / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    port = 12965
    env = dict(os.environ)
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
    env["ROS_HOSTNAME"] = "127.0.0.1"
    env["GAZEBO_MASTER_URI"] = "http://127.0.0.1:11965"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    FROZEN_LIB = ROOT / ".runtime_tmp/c629_build/frozen_recovered"
    F4M_TRACKER_BIN = F4M_TMP / "native/trajectory_execution_manager_node"
    LIMITER_PY = F4M_TREE / "src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py"

    prefix_root = Path("/tmp/f4m1_s1bench_prefix")
    prefix_lib = prefix_root / "lib"
    prefix_lib.mkdir(parents=True, exist_ok=True)
    for so in FROZEN_LIB.glob("*.so"):
        dst = prefix_lib / so.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(so)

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
        spawn_bash(f"rosmaster --core -p {port}", "rosmaster.log", cpus="0-15")
        time.sleep(2.0)
        gz_launch = F4M_TREE / "src/arm_description/launch/gazebo_velocity_control.launch"
        spawn_bash(
            f"roslaunch '{gz_launch}' use_command_watchdog:=true gazebo_gui:=false use_rviz:=false "
            "initial_joint2:=0.25 initial_joint4:=0.35 initial_wrist_joint2:=0.35",
            "gazebo.log",
            cpus="10-15",
        )
        time.sleep(12.0)

        cfg = F4M_TREE / "src/egocentric_arm_planner/config/planner_phase1_c4_3_planner.yaml"
        subprocess.run(
            ["/bin/bash", "-lc", f"source /opt/ros/noetic/setup.bash && rosparam load '{cfg}' /trajectory_execution_manager_node && rosparam load '{cfg}' /joint_velocity_rate_limiter"],
            env=env, check=True,
        )
        spawn_bash(
            f"'{F4M_TRACKER_BIN}' __name:=trajectory_execution_manager_node "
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
            f"/usr/bin/python3 -u '{LIMITER_PY}' __name:=joint_velocity_rate_limiter "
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
        run_orchestrator()
