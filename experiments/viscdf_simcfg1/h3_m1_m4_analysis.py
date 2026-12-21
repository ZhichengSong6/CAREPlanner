#!/usr/bin/env python3
"""SPD-2 Offline Analysis: H3 (Clock Freshness & Tracker Arrival) + M1 (Why Slow) +
M2 (Why Long Obs Motion) + M3 (REPAIR Lookahead & Unrelated Map Updates) + M4 (2 Failed Windows)
+ Speedup Mechanism Upper Bounds.

Strictly read-only offline analysis across:
  - H1: 6 dev windows (L1P, with /clock, clock_pairs.csv, obs_research_trace.jsonl, ros_logs)
  - S2: 10 dev windows (L1, 5 Easy + 5 Hard, with sim1_diag.bag & viscdf_audit)
  - Round 44 Borelli Easy: 28 windows (js_trace.npz + window_summary.json)
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rosbag

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_S2 = STUDY / "viscdf_sim1/S2"
OUT_H1 = STUDY / "viscdf_simcfg1/H1"
OUT_R44 = STUDY / "viscdf_round44"
OUT_DIAG = STUDY / "viscdf_simcfg1/DIAG"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
P4_DEV_VAL = STUDY / "viscdf_round38/P4/p4_dev_validation.json"
BJT = timezone(timedelta(hours=8))

V_LIM_HW = np.array([2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5], dtype=np.float64)
V_LIM_EXEC = np.minimum(V_LIM_HW, 2.0)  # execution.max_command_velocity = 2.0
A_LIM_HW = np.array([3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 6.0], dtype=np.float64)
STILL_VEL = 0.01
TOK_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s,]+)")


def parse_kv(s: str) -> Dict[str, str]:
    return dict(TOK_RE.findall(s))


def pstats(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "p50": None, "p95": None, "max": None, "mean": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": len(vals),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "max": round(float(np.max(a)), 3),
        "mean": round(float(np.mean(a)), 3),
    }


def load_goal_map() -> Dict[int, np.ndarray]:
    out: Dict[int, np.ndarray] = {}
    for r in json.loads(P4_DEV_VAL.read_text())["layouts"]:
        out[int(r["layout"])] = np.asarray(r["q_goal_eval"], dtype=np.float64)
    for w in json.loads(DEV_CATALOG.read_text())["windows"]:
        lay = int(w["layout"])
        if lay not in out:
            out[lay] = np.asarray(w["q_goal"], dtype=np.float64)
    return out


def dist_point_to_segment(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """Return (L2, Linf) distance from q to line segment [a, b] in joint space."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    t = 0.0 if denom < 1e-12 else float(np.clip(np.dot(q - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    diff = q - proj
    return float(np.linalg.norm(diff)), float(np.max(np.abs(diff)))


def collect_window_specs() -> List[Dict[str, Any]]:
    specs = []
    # S2 10 windows
    for slot_p in sorted(OUT_S2.glob("slot_*_L1_*.json")):
        sd = json.loads(slot_p.read_text())
        bag_p = OUT_S2 / "bags" / f"{slot_p.stem}.bag"
        va_dir = OUT_S2 / "viscdf_audit" / slot_p.stem
        specs.append({
            "cohort": "S2",
            "id": slot_p.stem,
            "scene": sd["scene"],
            "layout": int(sd["layout"]),
            "stratum": sd["stratum"],
            "reached": bool(sd["reached"]),
            "arrival_sim_s": sd.get("arrival_sim_s"),
            "total_s": float(sd["total_s"]),
            "bag_path": bag_p,
            "viscdf_audit_dir": va_dir if va_dir.is_dir() else None,
            "obs_trace_path": None,
            "clock_pairs_path": None,
            "ros_logs_dir": None,
            "slot_doc": sd,
        })
    # H1 6 windows
    for slot_p in sorted(OUT_H1.glob("slot_*_L1P_*.json")):
        sd = json.loads(slot_p.read_text())
        art = Path(sd["artifacts_dir"])
        specs.append({
            "cohort": "H1",
            "id": slot_p.stem,
            "scene": sd["scene"],
            "layout": int(sd["layout"]),
            "stratum": sd["stratum"],
            "reached": bool(sd["reached"]),
            "arrival_sim_s": sd.get("arrival_sim_s"),
            "total_s": float(sd["arrival_sim_s"]) if (sd["reached"] and sd.get("arrival_sim_s") is not None) else 60.0,
            "bag_path": art / "sim1_diag.bag",
            "viscdf_audit_dir": art / "viscdf_audit",
            "obs_trace_path": art / "obs_research_trace.jsonl",
            "clock_pairs_path": art / "clock_pairs.csv",
            "ros_logs_dir": art / "ros_logs",
            "slot_doc": sd,
        })
    return specs


def analyze_single_window(w: Dict[str, Any], q_goal: np.ndarray) -> Dict[str, Any]:
    bag_p: Path = w["bag_path"]
    # Extract needed topics in one pass
    js_t, js_q, js_dq = [], [], []
    cmd_t, cmd_dq = [], []
    rl_t, rl_lim, rl_acc_r, rl_pos_lim = [], [], [], []
    reg_rows = []
    tr_rows = []
    lp_rows = []
    vo_rows = []
    ots_rows = []
    va_rows = []
    bs_rows = []
    cvbc_rows = []
    vf_rows = []
    e3_rows = []
    committed_trajs = []
    cand_trajs = []
    opt_trajs = []
    clock_bag_diff_ms = []

    WANT = {
        "/care_arm/joint_states",
        "/care_arm/arm_group_velocity_controller/command",
        "/care_planner/execution/rate_limiter_summary",
        "/care_planner/c4_4/regime_summary",
        "/care_planner/execution/tracker_summary",
        "/care_planner/local_planner/summary",
        "/care_planner/verification_outcome",
        "/care_planner/optimized_trajectory_summary",
        "/care_planner/active_sensing/visibility_acquisition_summary",
        "/care_planner/active_sensing/blocker_stack_summary",
        "/care_planner/candidate_vbc/summary",
        "/care_planner/active_sensing/visibility_frontier_summary",
        "/care_planner/confidence_map/e3_summary",
        "/care_planner/committed_trajectory",
        "/care_planner/local_planner/candidate_trajectory",
        "/care_planner/optimized_trajectory",
        "/clock",
    }

    with rosbag.Bag(str(bag_p), "r") as bag:
        for topic, msg, t in bag.read_messages(topics=list(WANT)):
            ts = t.to_sec()
            if topic == "/clock":
                clock_bag_diff_ms.append((ts - msg.clock.to_sec()) * 1000.0)
            elif topic == "/care_arm/joint_states":
                if len(msg.position) >= 7 and len(msg.velocity) >= 7:
                    js_t.append(ts)
                    js_q.append(msg.position[:7])
                    js_dq.append(msg.velocity[:7])
            elif topic == "/care_arm/arm_group_velocity_controller/command":
                if len(msg.data) >= 7:
                    cmd_t.append(ts)
                    cmd_dq.append(msg.data[:7])
            elif topic == "/care_planner/execution/rate_limiter_summary":
                kv = parse_kv(msg.data)
                rl_t.append(ts)
                rl_lim.append(int(kv.get("limited_cycle_count", "0") or 0))
                rl_acc_r.append(float(kv.get("max_accel_ratio", "0") or 0.0))
                rl_pos_lim.append(int(kv.get("position_limited_cycles", "0") or 0))
            elif topic == "/care_planner/c4_4/regime_summary":
                reg_rows.append((ts, parse_kv(msg.data)))
            elif topic == "/care_planner/execution/tracker_summary":
                tr_rows.append((ts, parse_kv(msg.data)))
            elif topic == "/care_planner/local_planner/summary":
                lp_rows.append((ts, parse_kv(msg.data)))
            elif topic == "/care_planner/verification_outcome":
                vo_rows.append((ts, parse_kv(msg.data)))
            elif topic == "/care_planner/optimized_trajectory_summary":
                ots_rows.append((ts, parse_kv(msg.data)))
            elif topic == "/care_planner/active_sensing/visibility_acquisition_summary":
                va_rows.append((ts, parse_kv(msg.data)))
            elif topic == "/care_planner/active_sensing/blocker_stack_summary":
                bs_rows.append((ts, parse_kv(msg.data)))
            elif topic == "/care_planner/candidate_vbc/summary":
                cvbc_rows.append((ts, parse_kv(msg.data)))
            elif topic == "/care_planner/active_sensing/visibility_frontier_summary":
                vf_rows.append((ts, parse_kv(msg.data)))
            elif topic == "/care_planner/confidence_map/e3_summary":
                e3_rows.append((ts, parse_kv(msg.data)))
            elif topic == "/care_planner/committed_trajectory":
                if msg.points:
                    pts_t = [p.time_from_start.to_sec() for p in msg.points]
                    pts_q = np.array([p.positions[:7] for p in msg.points], dtype=np.float64)
                    pts_v = np.array([p.velocities[:7] if len(p.velocities) >= 7 else [0.0]*7 for p in msg.points], dtype=np.float64)
                    committed_trajs.append({
                        "bag_t": ts,
                        "stamp_s": msg.header.stamp.to_sec(),
                        "stamp_ns": int(msg.header.stamp.to_nsec()),
                        "dur_s": float(pts_t[-1]),
                        "n_pts": len(msg.points),
                        "q_start": pts_q[0],
                        "q_end": pts_q[-1],
                        "disp_inf": float(np.max(np.abs(pts_q[-1] - pts_q[0]))),
                        "peak_v_inf": float(np.max(np.abs(pts_v))) if len(pts_v) else 0.0,
                        "peak_v_util": float(np.max(np.abs(pts_v) / V_LIM_EXEC.reshape(1, 7))) if len(pts_v) else 0.0,
                        "end_v_inf": float(np.max(np.abs(pts_v[-1]))) if len(pts_v) else 0.0,
                        "pts_t": pts_t,
                        "pts_v": pts_v,
                    })
            elif topic == "/care_planner/local_planner/candidate_trajectory":
                if msg.points:
                    cand_trajs.append({
                        "bag_t": ts,
                        "stamp_s": msg.header.stamp.to_sec(),
                        "dur_s": float(msg.points[-1].time_from_start.to_sec()),
                    })
            elif topic == "/care_planner/optimized_trajectory":
                if msg.points:
                    opt_trajs.append({
                        "bag_t": ts,
                        "stamp_s": msg.header.stamp.to_sec(),
                        "dur_s": float(msg.points[-1].time_from_start.to_sec()),
                    })

    # Determine arm_s and end_s
    # Use task_clock.json if H1, or first execution_ready=1 / first committed_trajectory - 0.5s
    arm_s = None
    if w["cohort"] == "H1":
        tc_p = w["bag_path"].parent / "task_clock.json"
        if tc_p.is_file():
            tc = json.loads(tc_p.read_text())
            arm_s = int(tc.get("arm_clock_ns") or 0) * 1e-9
    if not arm_s:
        ready_ts = [ts for ts, kv in reg_rows if kv.get("execution_ready") == "1"]
        arm_s = ready_ts[0] if ready_ts else (js_t[0] if js_t else 0.0)
    end_s = arm_s + float(w["total_s"])

    # ================= H3: Clock Freshness & Tracker Arrival =================
    # 1. Planner internal sim timestamp lag vs wall-aligned /clock
    # Method A (H1): obs_research_trace (monotonic_s, ros_s) vs clock_pairs.csv (clock_ns, monotonic_ns, wall_unix_ns)
    h3_wall_clock_lag_ms = []
    if w["clock_pairs_path"] and w["clock_pairs_path"].is_file() and w["obs_trace_path"] and w["obs_trace_path"].is_file():
        cp_rows = []
        for ln in w["clock_pairs_path"].read_text().splitlines()[1:]:
            parts = ln.strip().split(",")
            if len(parts) >= 2:
                try:
                    cp_rows.append((float(parts[0]) * 1e-9, float(parts[1]) * 1e-9))
                except Exception:
                    pass
        if len(cp_rows) >= 10:
            cp_arr = np.asarray(cp_rows, dtype=np.float64)
            ros_cp, mono_cp = cp_arr[:, 0], cp_arr[:, 1]
            order = np.argsort(mono_cp)
            mono_cp, ros_cp = mono_cp[order], ros_cp[order]
            for ln in w["obs_trace_path"].read_text(errors="replace").splitlines():
                if not ln.strip():
                    continue
                ev = json.loads(ln)
                ms = ev.get("monotonic_s")
                rs = ev.get("ros_s")
                if ms is not None and rs is not None and mono_cp[0] <= ms <= mono_cp[-1]:
                    clk_s = float(np.interp(ms, mono_cp, ros_cp))
                    h3_wall_clock_lag_ms.append((clk_s - float(rs)) * 1000.0)

    # Method B (all 16 windows): candidate_trajectory bag_t(/clock) - msg.header.stamp
    cand_stamp_lag_ms = [
        (c["bag_t"] - c["stamp_s"]) * 1000.0
        for c in cand_trajs
        if arm_s <= c["bag_t"] <= end_s and -1.0 <= (c["bag_t"] - c["stamp_s"]) <= 5.0
    ]
    # Also solve the S2 "8ms sim vs 93ms wall" puzzle: compare plan_started->cand_pub sim_ms vs query_stamp->cand_pub sim_ms!
    plan_start_to_pub_sim_ms = []
    qstamp_to_pub_sim_ms = []
    cand_pub_wall_ms = []
    last_ps = None
    for ts, kv in lp_rows:
        if ts < arm_s or ts > end_s:
            continue
        ev = kv.get("event", "")
        if ev == "plan_started":
            last_ps = ts
        elif ev == "candidate_published":
            qs_s = kv.get("query_stamp_ns")
            tp_s = kv.get("total_plan_ms")
            if qs_s and qs_s.isdigit():
                qstamp_to_pub_sim_ms.append((ts - int(qs_s) * 1e-9) * 1000.0)
            if last_ps is not None and 0.0 <= ts - last_ps <= 5.0:
                plan_start_to_pub_sim_ms.append((ts - last_ps) * 1000.0)
            if tp_s:
                try:
                    cand_pub_wall_ms.append(float(tp_s))
                except Exception:
                    pass
            last_ps = None

    # Tracker arrival staleness & handling
    tr_exec_stamps_first: Dict[int, Tuple[float, float]] = {}  # stamp_ns -> (first_bag_t, first_phase_s)
    for ts, kv in tr_rows:
        st_ns = int(kv.get("execution_stamp_ns", "0") or 0)
        if st_ns > 0 and kv.get("execution_state") == "EXECUTING":
            if st_ns not in tr_exec_stamps_first:
                tr_exec_stamps_first[st_ns] = (ts, float(kv.get("phase_s", "0") or 0.0))

    traj_past_ms = []
    traj_past_count = 0
    traj_total_in_win = 0
    tracker_run_as_is = 0
    tracker_truncate = 0
    tracker_reject = 0
    for ct in committed_trajs:
        if not (arm_s <= ct["bag_t"] <= end_s):
            continue
        traj_total_in_win += 1
        lag_ms = (ct["bag_t"] - ct["stamp_s"]) * 1000.0
        traj_past_ms.append(lag_ms)
        if lag_ms > 0.0:
            traj_past_count += 1
        st_ns = ct["stamp_ns"]
        if st_ns in tr_exec_stamps_first:
            _, first_phase = tr_exec_stamps_first[st_ns]
            # Tracker ALWAYS sets active_trajectory_start_time_ = now -> starts at phase ~0.0 (run as-is)
            if first_phase > max(0.04, (lag_ms * 1e-3) * 0.5) and lag_ms > 50.0:
                tracker_truncate += 1
            else:
                tracker_run_as_is += 1
        else:
            tracker_reject += 1

    # Also cross-check ros_logs for explicit Reject lines in H1
    log_reject_counts = Counter()
    if w["ros_logs_dir"] and w["ros_logs_dir"].is_dir():
        for lf in w["ros_logs_dir"].glob("*trajectory_execution*"):
            txt = lf.read_text(errors="replace")
            for ln in txt.splitlines():
                if "Reject" in ln:
                    if "start error" in ln:
                        log_reject_counts["start_error"] += 1
                    elif "external safety hold" in ln:
                        log_reject_counts["external_safety_hold"] += 1
                    elif "stopping token" in ln:
                        log_reject_counts["stopping_token"] += 1
                    elif "aborted" in ln:
                        log_reject_counts["aborted_dup"] += 1
                    else:
                        log_reject_counts["other_reject"] += 1

    # ================= M1: Motion Speed-Limiting Attribution =================
    js_t_arr = np.asarray(js_t, dtype=np.float64)
    js_q_arr = np.asarray(js_q, dtype=np.float64)
    js_dq_arr = np.asarray(js_dq, dtype=np.float64)
    cmd_t_arr = np.asarray(cmd_t, dtype=np.float64)
    cmd_dq_arr = np.asarray(cmd_dq, dtype=np.float64)
    rl_t_arr = np.asarray(rl_t, dtype=np.float64)
    rl_lim_arr = np.asarray(rl_lim, dtype=np.int64)
    rl_acc_arr = np.asarray(rl_acc_r, dtype=np.float64)

    reg_t_arr = np.asarray([r[0] for r in reg_rows], dtype=np.float64)
    reg_st_list = [r[1].get("state", "NORMAL") for r in reg_rows]

    ots_t_arr = np.asarray([r[0] for r in ots_rows], dtype=np.float64)
    ots_scale_arr = np.asarray([float(r[1].get("probe_time_scale", "1.0") or 1.0) for r in ots_rows], dtype=np.float64)

    tr_t_arr = np.asarray([r[0] for r in tr_rows], dtype=np.float64)
    tr_stamp_arr = np.asarray([int(r[1].get("execution_stamp_ns", "0") or 0) for r in tr_rows], dtype=np.int64)
    ct_by_stamp = {ct["stamp_ns"]: ct for ct in committed_trajs}

    # Build 10 ms uniform grid over [arm_s, end_s]
    dt = 0.01
    n_ticks = max(1, int(math.floor((end_s - arm_s) / dt)))
    grid_t = arm_s + (np.arange(n_ticks, dtype=np.float64) + 0.5) * dt

    # Interpolate actual q, dq, cmd dq
    m_in_js = len(js_t_arr) >= 5
    m1_causes = Counter()
    seg_durs_planned = []
    seg_durs_executed = []
    accel_decel_ticks = 0
    moving_ticks = 0
    cmd_speed_list = []
    act_speed_list = []
    speed_ratio_list = []

    # Executed duration of each segment from tracker_summary
    if len(tr_t_arr):
        m_trw = (tr_t_arr >= arm_s) & (tr_t_arr <= end_s) & (tr_stamp_arr > 0)
        st_spans: Dict[int, List[float]] = defaultdict(list)
        for ti, stn in zip(tr_t_arr[m_trw], tr_stamp_arr[m_trw]):
            st_spans[int(stn)].append(float(ti))
        for stn, ts_list in st_spans.items():
            if len(ts_list) >= 2:
                seg_durs_executed.append(ts_list[-1] - ts_list[0])
            if stn in ct_by_stamp:
                seg_durs_planned.append(ct_by_stamp[stn]["dur_s"])

    if m_in_js and len(cmd_t_arr) >= 5:
        ji = np.clip(np.searchsorted(js_t_arr, grid_t, "right") - 1, 0, len(js_t_arr) - 1)
        ci = np.clip(np.searchsorted(cmd_t_arr, grid_t, "right") - 1, 0, len(cmd_t_arr) - 1)
        q_g = js_q_arr[ji]
        dq_g = js_dq_arr[ji]
        cmd_g = cmd_dq_arr[ci]
        # Numerical acceleration ddq_act & ddq_cmd via central diff over 20 ms
        ddq_act = np.zeros_like(dq_g)
        ddq_cmd = np.zeros_like(cmd_g)
        if n_ticks >= 3:
            ddq_act[1:-1] = (dq_g[2:] - dq_g[:-2]) / (2.0 * dt)
            ddq_cmd[1:-1] = (cmd_g[2:] - cmd_g[:-2]) / (2.0 * dt)
        rli = np.clip(np.searchsorted(rl_t_arr, grid_t, "right") - 1, 0, max(0, len(rl_t_arr) - 1)) if len(rl_t_arr) else None
        ri = np.clip(np.searchsorted(reg_t_arr, grid_t, "right") - 1, 0, max(0, len(reg_t_arr) - 1)) if len(reg_t_arr) else None
        oi = np.clip(np.searchsorted(ots_t_arr, grid_t, "right") - 1, 0, max(0, len(ots_t_arr) - 1)) if len(ots_t_arr) else None
        tri = np.clip(np.searchsorted(tr_t_arr, grid_t, "right") - 1, 0, max(0, len(tr_t_arr) - 1)) if len(tr_t_arr) else None

        for i in range(n_ticks):
            v_act = float(np.max(np.abs(dq_g[i])))
            v_cmd = float(np.max(np.abs(cmd_g[i])))
            if v_act < STILL_VEL and v_cmd < STILL_VEL:
                continue
            moving_ticks += 1
            cmd_speed_list.append(v_cmd)
            act_speed_list.append(v_act)
            if v_cmd >= 0.05:
                speed_ratio_list.append(min(2.0, v_act / v_cmd))

            a_act_util = float(np.max(np.abs(ddq_act[i]) / A_LIM_HW))
            a_cmd_util = float(np.max(np.abs(ddq_cmd[i]) / A_LIM_HW))
            if a_act_util >= 0.10 or a_cmd_util >= 0.10:
                accel_decel_ticks += 1

            v_cmd_util = float(np.max(np.abs(cmd_g[i]) / V_LIM_EXEC))
            rl_clamped = False
            if rli is not None and len(rl_lim_arr):
                k_rl = int(rli[i])
                if k_rl > 0 and rl_lim_arr[k_rl] > rl_lim_arr[k_rl - 1]:
                    rl_clamped = True

            mode_now = reg_st_list[int(ri[i])] if (ri is not None and len(reg_st_list)) else "NORMAL"
            pscale = float(ots_scale_arr[int(oi[i])]) if (oi is not None and len(ots_scale_arr)) else 1.0
            stn = int(tr_stamp_arr[int(tri[i])]) if (tri is not None and len(tr_stamp_arr)) else 0
            ct = ct_by_stamp.get(stn)
            dur_seg = ct["dur_s"] if ct else 0.5
            disp_seg = ct["disp_inf"] if ct else 0.3

            # Check mutually exclusive speed-limiting attribution
            # Priority:
            #  1. Hardware/exec velocity limit (>= 85% of V_LIM_EXEC)
            #  2. Acceleration limit (rate limiter active OR |ddq_cmd|/a_lim >= 0.75)
            #  3. r(v) safety distance (0% in frozen code: fixed 20mm/10mm swept margin, no r(v))
            #  4. Tracking lag (cmd noticeably > actual while cmd moving)
            #  5. Short segment / mandatory terminal braking tail (dur < 0.70s cannot ramp to v_max and brake to 0)
            #  6. SCP time scaling / probe cap / trust region (probe_time_scale > 1.01, PROBE_NORMAL cap 0.5, or disp <= 0.22 rad over >=0.7s)
            #  7. Other (near-goal deceleration / smooth weight damping)
            if v_cmd_util >= 0.85:
                m1_causes["vel_limit"] += 1
            elif rl_clamped or a_cmd_util >= 0.75:
                m1_causes["acc_limit"] += 1
            elif v_cmd >= 0.15 and (v_cmd - v_act) > 0.15 * v_cmd and (v_cmd - v_act) >= 0.05:
                m1_causes["tracking_lag"] += 1
            elif pscale > 1.01 or mode_now == "PROBE_NORMAL":
                m1_causes["scp_scale_trust"] += 1
            elif dur_seg < 0.70:
                m1_causes["short_seg"] += 1
            elif disp_seg <= 0.22:
                m1_causes["scp_scale_trust"] += 1
            else:
                m1_causes["other"] += 1

    # ================= M2: Observation Motion Analysis =================
    # Build mode_grid and moving_grid on 10 ms grid
    mode_grid = np.zeros(n_ticks, dtype=np.int8)  # 0=NORMAL, 1=REPAIR, 2=PROBE
    if len(reg_t_arr):
        m_map = {"NORMAL": 0, "REPAIR": 1, "PROBE_NORMAL": 2}
        reg_m = np.array([m_map.get(s, 0) for s in reg_st_list], dtype=np.int8)
        ri2 = np.searchsorted(reg_t_arr, grid_t, "right") - 1
        mode_grid[ri2 >= 0] = reg_m[ri2[ri2 >= 0]]

    q_init = js_q_arr[np.clip(np.searchsorted(js_t_arr, arm_s, "left"), 0, max(0, len(js_q_arr) - 1))] if m_in_js else np.zeros(7)

    va_t = np.array([r[0] for r in va_rows], dtype=np.float64)
    va_rem = np.array([int(r[1].get("remaining_obligation_count", "0") or 0) for r in va_rows], dtype=np.int32)
    va_comp = np.array([int(r[1].get("complete", "0") or 0) for r in va_rows], dtype=np.int8)
    va_ids = [r[1].get("remaining_ids", "none") for r in va_rows]

    # Load branch info from H1 obs_research_trace if available
    h1_hyb_branches = []
    if w["obs_trace_path"] and w["obs_trace_path"].is_file():
        for ln in w["obs_trace_path"].read_text(errors="replace").splitlines():
            if not ln.strip():
                continue
            ev = json.loads(ln)
            if ev.get("stage") == "hybrid_call":
                hyb = ev["fields"]["hybrid"]
                tr = hyb.get("task_rejoin") or {}
                h1_hyb_branches.append((float(ev["ros_s"]), tr.get("selected_by", "unknown"), hyb.get("selected_q_vis")))

    # Contiguous REPAIR episodes
    is_rep = (mode_grid == 1)
    ch = np.r_[0, np.flatnonzero(np.diff(is_rep.astype(np.int8))) + 1, n_ticks]
    rep_spans = [(int(a), int(b)) for a, b in zip(ch[:-1], ch[1:]) if is_rep[a]]

    obs_motions = []
    for ep_i, (a_i, b_i) in enumerate(rep_spans):
        t0_ep = arm_s + a_i * dt
        t1_ep = arm_s + b_i * dt
        if not m_in_js:
            continue
        ji_ep = np.clip(np.searchsorted(js_t_arr, grid_t[a_i:b_i], "right") - 1, 0, len(js_t_arr) - 1)
        q_ep = js_q_arr[ji_ep]
        dq_ep = js_dq_arr[ji_ep]
        mov_ep = np.max(np.abs(dq_ep), axis=1) >= STILL_VEL
        dur_mov = float(np.sum(mov_ep)) * dt
        if dur_mov < 0.05:
            continue  # pure stall REPAIR with no observation motion
        # Path length in joint space
        dq_step = np.diff(q_ep, axis=0)
        path_l2 = float(np.sum(np.linalg.norm(dq_step, axis=1)))
        path_linf = float(np.sum(np.max(np.abs(dq_step), axis=1)))
        # Max deviation from nominal task segment [q_init, q_goal] and from [q_ep[0], q_goal]
        dev_nom_l2 = max(dist_point_to_segment(q, q_init, q_goal)[0] for q in q_ep[::5])
        dev_cur_l2 = max(dist_point_to_segment(q, q_ep[0], q_goal)[0] for q in q_ep[::5])
        dev_cur_linf = max(dist_point_to_segment(q, q_ep[0], q_goal)[1] for q in q_ep[::5])

        # Backtrack / return leg check:
        # Did observation move AWAY from q_goal, or did post-REPAIR NORMAL motion reverse direction (cos < -0.1)?
        d_goal_start = float(np.linalg.norm(q_ep[0] - q_goal))
        d_goal_end = float(np.linalg.norm(q_ep[-1] - q_goal))
        moved_away_from_goal = (d_goal_end > d_goal_start + 0.05)
        delta_obs = q_ep[-1] - q_ep[0]
        # Check next 2.0 s after REPAIR
        post_end_i = min(n_ticks, b_i + 200)
        has_return_leg = moved_away_from_goal
        if post_end_i > b_i + 10:
            ji_post = np.clip(np.searchsorted(js_t_arr, grid_t[b_i:post_end_i], "right") - 1, 0, len(js_t_arr) - 1)
            delta_post = js_q_arr[ji_post[-1]] - js_q_arr[ji_post[0]]
            n1, n2 = float(np.linalg.norm(delta_obs)), float(np.linalg.norm(delta_post))
            if n1 > 0.05 and n2 > 0.05:
                cos_ang = float(np.dot(delta_obs, delta_post) / (n1 * n2))
                if cos_ang < -0.15:
                    has_return_leg = True

        # Did it clear the blockage? Check visibility_acquisition_summary over [t0_ep, t1_ep + 0.5s]
        cleared_ratio = None
        acq_complete = False
        if len(va_t):
            m_va = (va_t >= t0_ep - 0.1) & (va_t <= t1_ep + 0.5)
            if np.any(m_va):
                rems = va_rem[m_va]
                comps = va_comp[m_va]
                max_rem = int(np.max(rems))
                end_rem = int(rems[-1])
                acq_complete = bool(np.any(comps == 1) or (max_rem > 0 and end_rem == 0))
                if max_rem > 0:
                    cleared_ratio = float(max(0, max_rem - end_rem)) / float(max_rem)
                elif acq_complete:
                    cleared_ratio = 1.0

        # Did task path immediately unblock after REPAIR?
        # Check whether after b_i the robot exits to PROBE_NORMAL -> NORMAL (without re-entering REPAIR within 2.0 s or before moving >= 0.05 rad in NORMAL)
        immediate_unblock = False
        if b_i < n_ticks - 5:
            # Look ahead up to next REPAIR or end of window
            nx_rep_i = rep_spans[ep_i + 1][0] if (ep_i + 1 < len(rep_spans)) else n_ticks
            post_modes = mode_grid[b_i:nx_rep_i]
            if np.any(post_modes == 0):  # reached NORMAL!
                # Check if NORMAL actually moved or reached goal
                norm_ticks = np.flatnonzero(post_modes == 0)
                if len(norm_ticks) >= 10 or (ep_i + 1 == len(rep_spans) and w["reached"]):
                    immediate_unblock = True

        # Match branch from H1 obs_research_trace
        branch = None
        if h1_hyb_branches:
            cand_b = [b for ts_b, b, _ in h1_hyb_branches if t0_ep - 1.5 <= ts_b <= t1_ep]
            if cand_b:
                branch = cand_b[-1]

        useful = bool(acq_complete and immediate_unblock)
        obs_motions.append({
            "ep_idx": ep_i,
            "dur_mov_s": round(dur_mov, 3),
            "dur_ep_s": round(t1_ep - t0_ep, 3),
            "path_l2_rad": round(path_l2, 3),
            "path_linf_rad": round(path_linf, 3),
            "dev_cur_l2_rad": round(dev_cur_l2, 3),
            "dev_cur_linf_rad": round(dev_cur_linf, 3),
            "dev_nom_l2_rad": round(dev_nom_l2, 3),
            "has_return_leg": has_return_leg,
            "moved_away_from_goal": moved_away_from_goal,
            "acq_complete": acq_complete,
            "cleared_ratio": round(cleared_ratio, 3) if cleared_ratio is not None else None,
            "immediate_unblock": immediate_unblock,
            "useful": useful,
            "branch": branch,
        })

    # ================= M3: First Blockage -> REPAIR Entry & Unrelated Map Updates =================
    # Collect all lookahead blockage signals
    blk_signals = []
    for ts, kv in cvbc_rows:
        if kv.get("has_violation") == "1":
            blk_signals.append((ts, "candidate_vbc"))
    for ts, kv in bs_rows:
        if int(kv.get("stack_depth", "0") or 0) > 0:
            blk_signals.append((ts, "blocker_stack"))
    for ts, kv in vf_rows:
        if kv.get("active") == "1":
            blk_signals.append((ts, "visibility_frontier"))
    for ts, kv in vo_rows:
        if kv.get("result") != "safe":
            blk_signals.append((ts, "verify_unsafe"))
    # Also H1 rolling_native_task_hints / blocker_route from obs_research_trace
    if w["obs_trace_path"] and w["obs_trace_path"].is_file():
        for ln in w["obs_trace_path"].read_text(errors="replace").splitlines():
            if not ln.strip():
                continue
            ev = json.loads(ln)
            if ev.get("stage") in ("blocker_route", "near_prefix_partition"):
                blk_signals.append((float(ev["ros_s"]), ev.get("stage")))
    blk_signals.sort(key=lambda x: x[0])

    first_blk_to_repair_s = []
    for ep_i, (a_i, b_i) in enumerate(rep_spans):
        t_rep = arm_s + a_i * dt
        prev_end = (arm_s + rep_spans[ep_i - 1][1] * dt) if ep_i > 0 else arm_s
        # Earliest blockage signal after prev_end (and within 15s before t_rep)
        cands = [ts for ts, _ in blk_signals if max(prev_end + 0.05, t_rep - 15.0) <= ts <= t_rep]
        if cands:
            first_blk_to_repair_s.append(round(t_rep - cands[0], 3))

    # M3 Part 2: Unused viewpoints caused by map_updated -> how many had UNRELATED map updates?
    # Check using S2 viewpoint_records (or H1 obs_research_trace + viscdf_audit) + va_rows & e3_rows!
    e3_t = np.array([r[0] for r in e3_rows], dtype=np.float64)
    e3_free = np.array([int(r[1].get("known_free", "0") or 0) for r in e3_rows], dtype=np.int64)
    e3_occ = np.array([int(r[1].get("known_occupied", "0") or 0) for r in e3_rows], dtype=np.int64)

    map_upd_total = 0
    map_upd_unrelated_ob = 0
    map_upd_unrelated_strict = 0
    if w["cohort"] == "S2":
        vps = w["slot_doc"].get("viewpoint_records", [])
        for k_v, v in enumerate(vps):
            if v.get("cause") != "map_updated":
                continue
            map_upd_total += 1
            t_sel = arm_s + float(v["t_sel_rel_s"])
            t_next = (arm_s + float(vps[k_v + 1]["t_sel_rel_s"])) if (k_v + 1 < len(vps)) else min(end_s, t_sel + 1.0)
            # Check whether active obligation remaining_ids / remaining_obligation_count changed in [t_sel - 0.3, min(t_next, t_sel + 0.3)]
            changed_ob = False
            if len(va_t):
                j0 = max(0, int(np.searchsorted(va_t, t_sel - 0.3, "right")) - 1)
                j1 = max(0, int(np.searchsorted(va_t, min(t_next, t_sel + 0.3), "right")) - 1)
                if va_ids[j1] != va_ids[j0] or int(va_rem[j1]) != int(va_rem[j0]) or int(va_comp[j1]) == 1:
                    changed_ob = True
            new_occ = 0
            if len(e3_t):
                k0 = max(0, int(np.searchsorted(e3_t, t_sel - 0.3, "right")) - 1)
                k1 = max(0, int(np.searchsorted(e3_t, min(t_next, t_sel + 0.3), "right")) - 1)
                new_occ = int(max(0, e3_occ[k1] - e3_occ[k0]))
            if not changed_ob:
                map_upd_unrelated_ob += 1
                if new_occ == 0:
                    map_upd_unrelated_strict += 1

    # ================= M4: Non-arrived Window Forensics =================
    m4_info = None
    if not w["reached"]:
        # Find longest stall / state in last 45s
        st_counts = Counter(reg_st_list[i] for i in range(len(reg_t_arr)) if arm_s <= reg_t_arr[i] <= end_s)
        # Last moving time
        last_mov_rel = 0.0
        if m_in_js:
            dq_max_g = np.max(np.abs(dq_g), axis=1)
            mov_idx = np.flatnonzero(dq_max_g >= STILL_VEL)
            if len(mov_idx):
                last_mov_rel = round(float(mov_idx[-1]) * dt, 2)
        # Final regime reason, tracker state, local_planner event, vo outcomes, blocker_stack
        reg_tail = [kv for ts, kv in reg_rows if ts >= end_s - 5.0]
        tr_tail = [kv for ts, kv in tr_rows if ts >= end_s - 5.0]
        lp_tail = [kv.get("event", "") for ts, kv in lp_rows if ts >= end_s - 10.0]
        vo_res = Counter(kv.get("result", "") for ts, kv in vo_rows if arm_s <= ts <= end_s)
        vo_gate = Counter(kv.get("safety_gate", "") for ts, kv in vo_rows if arm_s <= ts <= end_s and kv.get("result") != "safe")
        # Distance to goal at end
        d_goal_end = round(float(np.linalg.norm(q_g[-1] - q_goal)), 3) if m_in_js else None
        m4_info = {
            "id": w["id"],
            "cohort": w["cohort"],
            "scene": w["scene"],
            "stratum": w["stratum"],
            "last_moving_s": last_mov_rel,
            "stuck_dur_s": round(60.0 - last_mov_rel, 2),
            "regime_counts": dict(st_counts),
            "tail_regime_state": reg_tail[-1].get("state") if reg_tail else None,
            "tail_regime_reason": reg_tail[-1].get("reason") if reg_tail else None,
            "tail_tracker_state": tr_tail[-1].get("execution_state") if tr_tail else None,
            "tail_tracker_source": tr_tail[-1].get("source") if tr_tail else None,
            "tail_lp_events_top3": Counter(lp_tail).most_common(3),
            "vo_results": dict(vo_res),
            "vo_unsafe_gates": dict(vo_gate),
            "final_q_goal_l2_rad": d_goal_end,
            "n_committed": traj_total_in_win,
        }

    return {
        "id": w["id"],
        "cohort": w["cohort"],
        "scene": w["scene"],
        "stratum": w["stratum"],
        "reached": w["reached"],
        "total_s": w["total_s"],
        "h3": {
            "wall_clock_lag_ms": h3_wall_clock_lag_ms,
            "cand_stamp_lag_ms": cand_stamp_lag_ms,
            "clock_bag_diff_ms": clock_bag_diff_ms[:5000],
            "plan_start_to_pub_sim_ms": plan_start_to_pub_sim_ms,
            "qstamp_to_pub_sim_ms": qstamp_to_pub_sim_ms,
            "cand_pub_wall_ms": cand_pub_wall_ms,
            "traj_total": traj_total_in_win,
            "traj_past_count": traj_past_count,
            "traj_past_ms": traj_past_ms,
            "tracker_run_as_is": tracker_run_as_is,
            "tracker_truncate": tracker_truncate,
            "tracker_reject": tracker_reject,
            "log_reject_counts": dict(log_reject_counts),
        },
        "m1": {
            "moving_ticks": moving_ticks,
            "accel_decel_ticks": accel_decel_ticks,
            "causes": dict(m1_causes),
            "seg_durs_planned": seg_durs_planned,
            "seg_durs_executed": seg_durs_executed,
            "cmd_speeds": cmd_speed_list,
            "act_speeds": act_speed_list,
            "speed_ratios": speed_ratio_list,
        },
        "m2": {
            "n_obs_motions": len(obs_motions),
            "obs_motions": obs_motions,
        },
        "m3": {
            "first_blk_to_repair_s": first_blk_to_repair_s,
            "map_upd_total": map_upd_total,
            "map_upd_unrelated_ob": map_upd_unrelated_ob,
            "map_upd_unrelated_strict": map_upd_unrelated_strict,
        },
        "m4": m4_info,
    }


def analyze_borelli_m1() -> Dict[str, Any]:
    """Same M1 speed-limiting & accel/decel口径 on Round 44 Borelli Easy (28 windows)."""
    b_dirs = sorted((OUT_R44 / "windows").glob("r44_formal_5arm_290_borelli_2a3a_*"))
    causes = Counter()
    moving_ticks = 0
    accel_decel_ticks = 0
    act_speeds = []
    seg_durs = []
    V_BORELLI_CAP = 0.6

    for d in b_dirs:
        ws_p, js_p = d / "window_summary.json", d / "js_trace.npz"
        if not ws_p.is_file() or not js_p.is_file():
            continue
        ws = json.loads(ws_p.read_text())
        if ws.get("difficulty_stratum") != "Easy":
            continue
        arr_s = ws.get("outcome", {}).get("arrival_sim_s")
        with np.load(js_p) as npz:
            t_ns = np.array(npz["t_ns"], dtype=np.int64)
            dq = np.array(npz["dq"], dtype=np.float64)
        t_rel = (t_ns - t_ns[0]) * 1e-9
        if arr_s is not None:
            m = t_rel <= float(arr_s) + 1e-6
            t_rel, dq = t_rel[m], dq[m]
        if len(t_rel) < 5:
            continue
        dt_b = float(np.median(np.diff(t_rel)))
        ddq = np.zeros_like(dq)
        ddq[1:-1] = (dq[2:] - dq[:-2]) / (2.0 * max(1e-4, dt_b))
        dq_max = np.max(np.abs(dq), axis=1)
        mov = dq_max >= STILL_VEL
        if np.any(mov):
            i0 = int(np.argmax(mov))
            i1 = len(mov) - 1 - int(np.argmax(mov[::-1]))
            seg_durs.append(float(t_rel[i1] - t_rel[i0]))

        for i in range(len(t_rel)):
            if not mov[i]:
                continue
            moving_ticks += 1
            v_a = float(dq_max[i])
            act_speeds.append(v_a)
            a_util = float(np.max(np.abs(ddq[i]) / A_LIM_HW))
            if a_util >= 0.10:
                accel_decel_ticks += 1
            # Borelli caps command velocity at 0.6 rad/s (30% of hw 2.0 rad/s)
            if v_a >= 0.85 * V_BORELLI_CAP:
                causes["borelli_06_vel_cap"] += 1
            elif a_util >= 0.75:
                causes["acc_limit"] += 1
            else:
                causes["proportional_decel_or_repulsion"] += 1

    return {
        "n_windows": len(seg_durs),
        "moving_ticks": moving_ticks,
        "causes_pct": {k: round(100.0 * v / max(1, moving_ticks), 1) for k, v in causes.items()},
        "seg_dur_s": pstats(seg_durs),
        "accel_decel_pct": round(100.0 * accel_decel_ticks / max(1, moving_ticks), 1),
        "act_speed_rad_s": pstats(act_speeds),
        "note": "Borelli uses a single continuous stream capped at 0.6 rad/s (no short stop-and-go segments, no terminal braking tail).",
    }


def main() -> None:
    OUT_DIAG.mkdir(parents=True, exist_ok=True)
    goal_map = load_goal_map()
    specs = collect_window_specs()
    print(f"Analyzing {len(specs)} windows (10 S2 + 6 H1) + Borelli Easy 28w...", flush=True)

    results = []
    for w in specs:
        r = analyze_single_window(w, goal_map[w["layout"]])
        results.append(r)
        print(
            f"  {w['cohort']} {w['id']:22s} | H3 past={r['h3']['traj_past_count']}/{r['h3']['traj_total']} "
            f"M1 mov={r['m1']['moving_ticks']} M2 obs={r['m2']['n_obs_motions']} M3 blk={len(r['m3']['first_blk_to_repair_s'])}",
            flush=True,
        )

    # ---- Aggregate H3 ----
    wall_clk_lags = [x for r in results for x in r["h3"]["wall_clock_lag_ms"]]
    cand_lags = [x for r in results for x in r["h3"]["cand_stamp_lag_ms"]]
    ps_pub_sim = [x for r in results for x in r["h3"]["plan_start_to_pub_sim_ms"]]
    qs_pub_sim = [x for r in results for x in r["h3"]["qstamp_to_pub_sim_ms"]]
    cp_wall = [x for r in results for x in r["h3"]["cand_pub_wall_ms"]]
    traj_tot = sum(r["h3"]["traj_total"] for r in results)
    traj_past = sum(r["h3"]["traj_past_count"] for r in results)
    traj_past_ms = [x for r in results for x in r["h3"]["traj_past_ms"]]
    tr_asis = sum(r["h3"]["tracker_run_as_is"] for r in results)
    tr_trunc = sum(r["h3"]["tracker_truncate"] for r in results)
    tr_rej = sum(r["h3"]["tracker_reject"] for r in results)
    log_rej_tot = Counter()
    for r in results:
        log_rej_tot.update(r["h3"]["log_reject_counts"])

    h3_agg = {
        "planner_clock_lag_vs_wall_clock_H1_ms": pstats(wall_clk_lags),
        "candidate_traj_stamp_lag_all16_ms": pstats(cand_lags),
        "s2_8ms_vs_93ms_explanation": {
            "plan_start_to_pub_sim_ms": pstats(ps_pub_sim),
            "last_query_stamp_to_pub_sim_ms": pstats(qs_pub_sim),
            "total_plan_wall_ms": pstats(cp_wall),
            "root_cause": "SCP updates query_stamp_ns on every iteration; S2 computed (cand_pub - last_query_stamp_ns) which only timed the final QP iteration (~6-9ms sim), whereas full plan_started->cand_pub sim time is much larger and aligns with total_plan_ms * RTF.",
        },
        "committed_traj_total": traj_tot,
        "committed_traj_past_count": traj_past,
        "committed_traj_past_pct": round(100.0 * traj_past / max(1, traj_tot), 1),
        "committed_traj_past_ms": pstats([x for x in traj_past_ms if x > 0]),
        "committed_traj_all_lag_ms": pstats(traj_past_ms),
        "tracker_handling": {
            "truncate_front": tr_trunc,
            "reject": tr_rej,
            "run_as_is": tr_asis,
            "h1_log_reject_reasons": dict(log_rej_tot),
            "code_verified": "trajectory_execution_manager.cpp:435-451 always sets active_trajectory_start_time_ = now (run as-is from t=0), never truncates by header.stamp; rejects only if ||q_start-q_meas||_inf > 0.3 rad or safety/stopping hold.",
        },
    }

    # ---- Aggregate M1 ----
    m1_tot_mov = sum(r["m1"]["moving_ticks"] for r in results)
    m1_tot_acc = sum(r["m1"]["accel_decel_ticks"] for r in results)
    m1_causes_tot = Counter()
    for r in results:
        m1_causes_tot.update(r["m1"]["causes"])
    m1_causes_pct = {
        k: round(100.0 * m1_causes_tot.get(k, 0) / max(1, m1_tot_mov), 1)
        for k in ("vel_limit", "acc_limit", "r_v_safety", "scp_scale_trust", "short_seg", "tracking_lag", "other")
    }
    seg_plan = [x for r in results for x in r["m1"]["seg_durs_planned"]]
    seg_exec = [x for r in results for x in r["m1"]["seg_durs_executed"]]
    cmd_v_all = [x for r in results for x in r["m1"]["cmd_speeds"]]
    act_v_all = [x for r in results for x in r["m1"]["act_speeds"]]
    rat_v_all = [x for r in results for x in r["m1"]["speed_ratios"]]
    borelli_m1 = analyze_borelli_m1()

    m1_agg = {
        "n_windows": len(results),
        "total_moving_ticks_10ms": m1_tot_mov,
        "causes_pct": m1_causes_pct,
        "r_v_note": "0.0%: frozen VBC uses constant swept margins (20mm candidate / 10mm execution), no velocity-dependent r(v).",
        "seg_dur_planned_s": pstats(seg_plan),
        "seg_dur_executed_s": pstats(seg_exec),
        "accel_decel_pct": round(100.0 * m1_tot_acc / max(1, m1_tot_mov), 1),
        "cmd_speed_rad_s": pstats(cmd_v_all),
        "act_speed_rad_s": pstats(act_v_all),
        "act_over_cmd_ratio": pstats(rat_v_all),
        "borelli_easy28": borelli_m1,
    }

    # ---- Aggregate M2 ----
    all_obs = [om for r in results for om in r["m2"]["obs_motions"]]
    h1_obs = [om for r in results if r["cohort"] == "H1" for om in r["m2"]["obs_motions"]]
    branch_cnt = Counter(om["branch"] for om in h1_obs if om["branch"])
    # Also count all 32 H1 hybrid_calls' selected_by from H2_summary
    h2_doc = json.loads((STUDY / "viscdf_simcfg1/H2/H2_summary.json").read_text())
    h1_selby_cnt = Counter(
        c.get("selected_by", "unknown") for c in h2_doc.get("per_call_rows", [])
    )
    # Use actual online selected_by from H1 obs_research_trace directly
    h1_on_selby = Counter()
    for d in sorted((OUT_H1 / "artifacts").glob("slot_*")):
        for ln in (d / "obs_research_trace.jsonl").read_text().splitlines():
            if not ln.strip(): continue
            ev = json.loads(ln)
            if ev.get("stage") == "hybrid_call":
                sb = (ev["fields"]["hybrid"].get("task_rejoin") or {}).get("selected_by") or "none"
                h1_on_selby[sb] += 1

    tot_obs_time = sum(om["dur_mov_s"] for om in all_obs)
    useless_obs_time = sum(om["dur_mov_s"] for om in all_obs if not om["useful"])
    cleared_vals = [om["cleared_ratio"] for om in all_obs if om["cleared_ratio"] is not None]

    m2_agg = {
        "n_windows": len(results),
        "n_obs_motions_total": len(all_obs),
        "obs_motions_per_window": round(len(all_obs) / len(results), 2),
        "dur_mov_s": pstats([om["dur_mov_s"] for om in all_obs]),
        "path_l2_rad": pstats([om["path_l2_rad"] for om in all_obs]),
        "path_linf_rad": pstats([om["path_linf_rad"] for om in all_obs]),
        "dev_from_task_l2_rad": pstats([om["dev_cur_l2_rad"] for om in all_obs]),
        "dev_from_task_linf_rad": pstats([om["dev_cur_linf_rad"] for om in all_obs]),
        "branch_online_H1_counts": dict(h1_on_selby),
        "branch_obs_motion_H1_counts": dict(branch_cnt),
        "return_leg_pct": round(100.0 * sum(1 for om in all_obs if om["has_return_leg"]) / max(1, len(all_obs)), 1),
        "moved_away_from_goal_pct": round(100.0 * sum(1 for om in all_obs if om["moved_away_from_goal"]) / max(1, len(all_obs)), 1),
        "cleared_blockage_complete_pct": round(100.0 * sum(1 for om in all_obs if om["acq_complete"]) / max(1, len(all_obs)), 1),
        "cleared_voxel_ratio_mean_pct": round(100.0 * float(np.mean(cleared_vals)), 1) if cleared_vals else None,
        "immediate_unblock_pct": round(100.0 * sum(1 for om in all_obs if om["immediate_unblock"]) / max(1, len(all_obs)), 1),
        "useless_obs_time_pct": round(100.0 * useless_obs_time / max(1e-6, tot_obs_time), 1),
        "useless_obs_count": f"{sum(1 for om in all_obs if not om['useful'])}/{len(all_obs)}",
    }

    # ---- Aggregate M3 ----
    all_blk_rep = [x for r in results for x in r["m3"]["first_blk_to_repair_s"]]
    mu_tot = sum(r["m3"]["map_upd_total"] for r in results)
    mu_unrel = sum(r["m3"]["map_upd_unrelated_ob"] for r in results)
    mu_strict = sum(r["m3"]["map_upd_unrelated_strict"] for r in results)
    m3_agg = {
        "first_blockage_to_repair_s": pstats(all_blk_rep),
        "map_updated_unused_total_S2": mu_tot,
        "map_updated_unrelated_ob_count": mu_unrel,
        "map_updated_unrelated_pct": round(100.0 * mu_unrel / max(1, mu_tot), 1),
        "map_updated_unrelated_strict_no_new_occ_count": mu_strict,
        "map_updated_unrelated_strict_pct": round(100.0 * mu_strict / max(1, mu_tot), 1),
    }

    # ---- Aggregate M4 ----
    m4_list = [r["m4"] for r in results if r["m4"] is not None]

    # ---- Upper Bounds by Mechanism (on S2 5 Hard + 5 Easy from S2_summary.json) ----
    s2_sum = json.loads((OUT_S2 / "S2_summary.json").read_text())
    s2_slots = [json.loads(p.read_text()) for p in sorted(OUT_S2.glob("slot_*_L1_*.json"))]
    s2_hard = [d for d in s2_slots if d["stratum"] == "Hard"]
    s2_easy = [d for d in s2_slots if d["stratum"] == "Easy"]

    def calc_bounds(sub: List[dict]) -> Dict[str, Any]:
        tot_arr = np.array([d["total_s"] for d in sub], dtype=np.float64)
        base_med = float(np.median(tot_arr))
        base_mean = float(np.mean(tot_arr))
        m_goal = np.array([d["window_breakdown_s"]["motion_goal"] for d in sub])
        m_obs = np.array([d["window_breakdown_s"]["motion_obs"] for d in sub])
        st_vis = np.array([d["window_breakdown_s"]["stall_viscdf"] for d in sub])
        st_scp = np.array([d["window_breakdown_s"]["stall_scp_verify"] for d in sub])
        st_bh = np.array([d["window_breakdown_s"]["stall_brake_hold"] for d in sub])
        st_sw = np.array([d["window_breakdown_s"]["stall_sensor_wait"] for d in sub])
        st_ho = np.array([d["window_breakdown_s"]["stall_handoff"] for d in sub])
        st_all = st_vis + st_scp + st_bh + st_sw + st_ho

        # Mechanisms grounded in M1-M3:
        # 1. Eliminate short-segment braking/boost speed to 2x (from 16% -> 32% vel util, halving motion time)
        sav_motion_2x = 0.5 * (m_goal + m_obs)
        # 2. Eliminate useless/redundant obs motions (useless_obs_time_pct fraction of m_obs)
        u_frac = m2_agg["useless_obs_time_pct"] / 100.0
        sav_useless_obs = u_frac * m_obs
        # 3. Eliminate all observation detours (theoretical upper bound of obs motion)
        sav_all_obs = m_obs
        # 4. Early lookahead + compute-while-moving (hides VisCDF + SCP + handoff + brake_hold stalls)
        sav_overlap = st_vis + st_scp + st_ho
        # 5. Unrelated map-update caching (avoids unrelated_pct * unused_pct of VisCDF stall)
        sav_cache = (m3_agg["map_updated_unrelated_pct"] / 100.0) * 0.548 * st_vis
        # 6. All stalls zeroed
        sav_all_stalls = st_all

        out_b = {"base_med_s": round(base_med, 2), "base_mean_s": round(base_mean, 2)}
        for name, sav in [
            ("M1_speed_2x_longer_seg", sav_motion_2x),
            ("M2_remove_useless_obs", sav_useless_obs),
            ("M2_zero_all_obs_motion", sav_all_obs),
            ("M3_lookahead_overlap_compute", sav_overlap),
            ("M3_skip_unrelated_map_recompute", sav_cache),
            ("ALL_stalls_zero", sav_all_stalls),
        ]:
            new_med = float(np.median(np.maximum(0.0, tot_arr - sav)))
            red_med = base_med - new_med
            red_mean = float(np.mean(sav))
            out_b[name] = {
                "med_save_s": round(red_med, 2),
                "med_save_pct": round(100.0 * red_med / max(1e-6, base_med), 1),
                "mean_save_s": round(red_mean, 2),
                "mean_save_pct": round(100.0 * red_mean / max(1e-6, base_mean), 1),
            }
        return out_b

    upper_bounds = {
        "Hard5": calc_bounds(s2_hard),
        "Easy5": calc_bounds(s2_easy),
        "Easy4_arrived": calc_bounds([d for d in s2_easy if d["reached"]]),
    }

    out_doc = {
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "H3": h3_agg,
        "M1": m1_agg,
        "M2": m2_agg,
        "M3": m3_agg,
        "M4": m4_list,
        "upper_bounds": upper_bounds,
    }
    (OUT_DIAG / "SPD2_H3_M1_M4_summary.json").write_text(json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SPD-2 H3 + M1-M4 COMPLETE ===", flush=True)
    print(json.dumps(out_doc, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
