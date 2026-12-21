#!/usr/bin/env python3
"""SPD-3' Stage A Offline Analysis: A1 (handoff continuity), A2 (Hard d=0 & 10mm margin), A3 (new-mode shadow replay).

Strictly read-only offline analysis — ZERO edits to planner, controller, models, frozen builds, or test set.
Uses:
  - A1 logs: 6 identical-scene (sc06/sc19/sc04 x 2) frozen F3a'-F bags from H1 (S1 cleaned up raw bags per disk policy)
             + cross-check across all 16 bags (H1 6w + S2 10w).
  - A2 & A3: all 16 bags (S2 10w + H1 6w) with exact frozen C++ window_geometry.so & 8-ToF incremental voxel map.
"""
from __future__ import annotations

import ctypes as ct
import json
import math
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rosbag

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_SPD3P = STUDY / "viscdf_spd3p"
OUT_S2_SIM1 = STUDY / "viscdf_sim1/S2"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(WT / "experiments/viscdf_spd3"))
import s2_s4_offline_analysis as s2mod

A_LIM = s2mod.A_LIM
Q_MIN = s2mod.Q_MIN
Q_MAX = s2mod.Q_MAX
V_LIM_EXEC = s2mod.V_LIM_EXEC
STILL_VEL = s2mod.STILL_VEL
BRAKE_DT = 0.05
HOLD_S = 0.10


def pstats(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "p10": None, "p50": None, "p90": None, "p95": None, "max": None, "mean": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "p10": round(float(np.percentile(a, 10)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p90": round(float(np.percentile(a, 90)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "max": round(float(np.max(a)), 4),
        "mean": round(float(np.mean(a)), 4),
    }


def parse_kv(text: str) -> Dict[str, str]:
    out = {}
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def classify_traj_segments(pts_t: np.ndarray, pts_v: np.ndarray) -> Tuple[float, float, float]:
    """Return (t_brake_start, t_hold_start, dur) for a committed trajectory.

    Every frozen committed trajectory has structure:
      [0, t_brake_start]: prefix (motion)
      [t_brake_start, t_hold_start]: dynamic v/a braking tail down to v=0
      [t_hold_start, dur]: 0.10 s zero-velocity hold tail
    """
    dur = float(pts_t[-1])
    if len(pts_t) < 2:
        return 0.0, 0.0, dur
    v_inf = np.max(np.abs(pts_v), axis=1)
    # Find hold start: walk back from end while v_inf <= 1e-4
    hold_idx = len(pts_t) - 1
    while hold_idx > 0 and v_inf[hold_idx] <= 1e-4 and v_inf[hold_idx - 1] <= 1e-4:
        hold_idx -= 1
    # If the last point has v==0 and previous point also had v==0, hold starts at hold_idx.
    # Otherwise (rare 0-hold traj), hold starts at end.
    if len(pts_t) >= 2 and v_inf[-1] <= 1e-4 and v_inf[-2] <= 1e-4:
        t_hold_start = float(pts_t[hold_idx])
    else:
        t_hold_start = dur

    # Brake start: walk back from hold_idx while speed is strictly decreasing toward 0
    # (every joint moves monotonically toward 0 in braking tail)
    k = hold_idx
    while k > 0:
        v_prev = pts_v[k - 1]
        v_curr = pts_v[k]
        # In pure braking step: for every joint j, |v_curr[j]| <= |v_prev[j]| + 1e-5
        # and sign doesn't flip, and at least one joint strictly decreases
        monotone_dec = bool(
            np.all(np.abs(v_curr) <= np.abs(v_prev) + 1e-4)
            and np.all(v_curr * v_prev >= -1e-6)
            and np.any(np.abs(v_prev) - np.abs(v_curr) > 1e-4)
        )
        if monotone_dec:
            k -= 1
        else:
            break
    t_brake_start = float(pts_t[k])
    return t_brake_start, t_hold_start, dur


def analyze_a1_window(w: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze every committed-trajectory handoff in one bag."""
    js_t, js_dq = [], []
    ref_t, ref_dq = [], []
    comm_list = []   # (bag_t, stamp_ns, pts_t, pts_q, pts_v)
    trk_list = []    # (bag_t, stamp_ns, phase_s, rem_s, source, active)
    reg_rows = []

    with rosbag.Bag(str(w["bag_path"]), "r") as bag:
        for topic, msg, t in bag.read_messages(topics=[
            "/care_arm/joint_states",
            "/care_planner/execution/reference_state",
            "/care_planner/committed_trajectory",
            "/care_planner/execution/tracker_summary",
            "/care_planner/c4_4/regime_summary",
        ]):
            ts = t.to_sec()
            if topic == "/care_arm/joint_states":
                if len(msg.velocity) >= 7:
                    js_t.append(ts)
                    js_dq.append(list(msg.velocity[:7]))
            elif topic == "/care_planner/execution/reference_state":
                if len(msg.velocity) >= 7:
                    ref_t.append(ts)
                    ref_dq.append(list(msg.velocity[:7]))
            elif topic == "/care_planner/committed_trajectory":
                if len(msg.points) >= 1:
                    pts_t = np.array([p.time_from_start.to_sec() for p in msg.points], dtype=np.float64)
                    pts_q = np.array([p.positions[:7] for p in msg.points], dtype=np.float64)
                    pts_v = np.array([p.velocities[:7] if len(p.velocities) >= 7 else [0.0]*7 for p in msg.points], dtype=np.float64)
                    comm_list.append((ts, int(msg.header.stamp.to_nsec()), pts_t, pts_q, pts_v))
            elif topic == "/care_planner/execution/tracker_summary":
                kv = parse_kv(msg.data)
                try:
                    trk_list.append((
                        ts,
                        int(kv.get("execution_stamp_ns", "0")),
                        float(kv.get("phase_s", "0")),
                        float(kv.get("remaining_s", "0")),
                        kv.get("source", ""),
                        int(kv.get("active", "0")),
                    ))
                except ValueError:
                    pass
            elif topic == "/care_planner/c4_4/regime_summary":
                reg_rows.append((ts, parse_kv(msg.data)))

    js_t_arr = np.asarray(js_t, dtype=np.float64)
    js_v_inf = np.max(np.abs(np.asarray(js_dq, dtype=np.float64)), axis=1) if js_dq else np.zeros(0)
    ref_t_arr = np.asarray(ref_t, dtype=np.float64)
    ref_v_inf = np.max(np.abs(np.asarray(ref_dq, dtype=np.float64)), axis=1) if ref_dq else np.zeros(0)

    arm_s = None
    if w["task_clock_path"] and w["task_clock_path"].is_file():
        tc = json.loads(w["task_clock_path"].read_text())
        arm_s = int(tc.get("arm_clock_ns") or 0) * 1e-9
    if not arm_s:
        ready = [ts for ts, kv in reg_rows if kv.get("execution_ready") == "1"]
        arm_s = ready[0] if ready else js_t_arr[0]
    end_s = arm_s + w["total_s"]

    def js_speed_at(t_q: float) -> float:
        idx = int(np.searchsorted(js_t_arr, t_q, "right")) - 1
        idx = max(0, min(len(js_v_inf) - 1, idx))
        return float(js_v_inf[idx])

    def ref_speed_at(t_q: float) -> float:
        if len(ref_t_arr) == 0:
            return 0.0
        idx = int(np.searchsorted(ref_t_arr, t_q, "right")) - 1
        idx = max(0, min(len(ref_v_inf) - 1, idx))
        return float(ref_v_inf[idx])

    reg_t_arr = np.asarray([r[0] for r in reg_rows], dtype=np.float64) if reg_rows else np.zeros(0)
    reg_st = [r[1].get("state", "NORMAL") for r in reg_rows]

    def regime_at(t_q: float) -> str:
        if len(reg_t_arr) == 0:
            return "UNKNOWN"
        idx = int(np.searchsorted(reg_t_arr, t_q, "right")) - 1
        return reg_st[idx] if idx >= 0 else "UNKNOWN"

    # Filter committed trajs in [arm_s, end_s]
    comm_win = [c for c in comm_list if arm_s - 0.5 <= c[0] <= end_s]
    trk_ts_arr = np.asarray([x[0] for x in trk_list], dtype=np.float64) if trk_list else np.zeros(0)

    handoffs = []
    for i in range(1, len(comm_win)):
        t_prev, st_prev, pt_prev, pq_prev, pv_prev = comm_win[i - 1]
        t_cur, st_cur, pt_cur, pq_cur, pv_cur = comm_win[i]
        if t_cur < arm_s:
            continue

        # Classify where old trajectory was at t_cur
        t_bs, t_hs, dur_prev = classify_traj_segments(pt_prev, pv_prev)
        # Prefer actual tracker phase_s right before t_cur if same stamp
        idx_trk = int(np.searchsorted(trk_ts_arr, t_cur, "left")) - 1 if len(trk_ts_arr) else -1
        phase_prev = t_cur - t_prev
        trk_src_before = "unknown"
        if idx_trk >= 0 and trk_list[idx_trk][1] == st_prev:
            phase_prev = trk_list[idx_trk][2]
            trk_src_before = trk_list[idx_trk][4]
        elif idx_trk >= 0:
            trk_src_before = trk_list[idx_trk][4]

        if phase_prev >= dur_prev - 1e-4 or trk_src_before in ("trajectory_complete_hold", "last_reference_hold"):
            prev_part = "hold_or_done"
            prev_sub = "done_expired" if phase_prev >= dur_prev - 1e-4 else "hold"
        elif phase_prev >= t_hs - 1e-4:
            prev_part = "hold_or_done"
            prev_sub = "hold"
        elif phase_prev >= t_bs - 1e-4:
            prev_part = "brake"
            prev_sub = "brake"
        else:
            prev_part = "prefix"
            prev_sub = "prefix"

        v_before = js_speed_at(t_cur - 0.005)
        v_ref_before = ref_speed_at(t_cur - 0.005)
        v_plan0 = float(np.max(np.abs(pv_cur[0])))
        v_plan_max = float(np.max(np.abs(pv_cur)))
        v_after50 = js_speed_at(t_cur + 0.050)
        dt_gap = t_cur - t_prev

        handoffs.append({
            "t_rel": round(t_cur - arm_s, 3),
            "regime": regime_at(t_cur),
            "dt_gap_s": round(dt_gap, 4),
            "phase_prev_s": round(phase_prev, 4),
            "prev_t_brake": round(t_bs, 3),
            "prev_t_hold": round(t_hs, 3),
            "prev_dur": round(dur_prev, 3),
            "prev_part": prev_part,
            "prev_sub": prev_sub,
            "v_before": round(v_before, 4),
            "v_ref_before": round(v_ref_before, 4),
            "v_plan0": round(v_plan0, 4),
            "v_plan_max": round(v_plan_max, 4),
            "v_after50": round(v_after50, 4),
            "ratio_plan0_before": round(v_plan0 / v_before, 4) if v_before >= STILL_VEL else None,
            "drop_lt_half": bool(v_plan0 < 0.5 * v_before) if v_before >= STILL_VEL else None,
            "v_before_lt_half_prev_peak": bool(v_before < 0.5 * float(np.max(np.abs(pv_prev)))) if float(np.max(np.abs(pv_prev))) >= STILL_VEL else None,
        })

    # Extract a crisp typical curve trace (0.05 s grid) for slot_00_L1P_sc06_r1 or slot_02_L1P_sc04_r1
    curve_trace = []
    if w["id"] in ("slot_00_L1P_sc06_r1", "slot_02_L1P_sc04_r1"):
        for t_rel in np.arange(0.0, min(w["total_s"], 16.0), 0.05):
            tq = arm_s + float(t_rel)
            curve_trace.append({
                "t": round(float(t_rel), 2),
                "v_act": round(js_speed_at(tq), 3),
                "v_ref": round(ref_speed_at(tq), 3),
            })

    return {"id": w["id"], "cohort": w["cohort"], "stratum": w["stratum"], "handoffs": handoffs, "curve_trace": curve_trace}


def build_rolling_segment(
    q0: np.ndarray,
    v0: np.ndarray,
    target_dir: np.ndarray,
    v_cap: float,
    commit_s: float = 0.15,
    brake_dt: float = BRAKE_DT,
    hold_s: float = HOLD_S,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build new-mode rolling segment:
      - committed segment of length commit_s (dt=0.05s) accelerating/cruising along target_dir capped at v_cap
      - contingency braking tail from commit end down to v=0 at A_LIM
      - 0.10 s hold tail
    Returns (t_arr, q_arr, v_arr, idx_commit_end).
    """
    v_des_vec = target_dir * v_cap
    # Clip per-joint desired velocity by V_LIM_EXEC and v_cap
    v_lim_eff = np.minimum(V_LIM_EXEC, v_cap)
    v_des_vec = np.clip(v_des_vec, -v_lim_eff, v_lim_eff)

    out_t = [0.0]
    out_q = [q0.copy()]
    out_v = [v0.copy()]
    t_cur = 0.0
    q_cur = q0.copy()
    v_cur = v0.copy()

    n_commit = max(1, int(round(commit_s / brake_dt)))
    for _ in range(n_commit):
        dt = brake_dt
        dv = np.clip(v_des_vec - v_cur, -A_LIM * dt, A_LIM * dt)
        v_nx = np.clip(v_cur + dv, -v_lim_eff, v_lim_eff)
        q_nx = q_cur + 0.5 * (v_cur + v_nx) * dt
        t_cur += dt
        out_t.append(t_cur)
        out_q.append(q_nx)
        out_v.append(v_nx)
        q_cur, v_cur = q_nx, v_nx

    idx_commit_end = len(out_t) - 1

    # Contingency braking tail @ A_LIM until v == 0
    for _ in range(60):
        if float(np.max(np.abs(v_cur))) <= 1e-6:
            break
        dt = brake_dt
        max_dv = A_LIM * dt
        v_nx = np.where(v_cur > max_dv, v_cur - max_dv, np.where(v_cur < -max_dv, v_cur + max_dv, 0.0))
        q_nx = q_cur + 0.5 * (v_cur + v_nx) * dt
        t_cur += dt
        out_t.append(t_cur)
        out_q.append(q_nx)
        out_v.append(v_nx)
        q_cur, v_cur = q_nx, v_nx

    if hold_s > 1e-9:
        t_cur += hold_s
        out_t.append(t_cur)
        out_q.append(q_cur.copy())
        out_v.append(np.zeros(7, dtype=np.float64))

    return np.asarray(out_t), np.asarray(out_q), np.asarray(out_v), idx_commit_end


def main() -> None:
    OUT_SPD3P.mkdir(parents=True, exist_ok=True)
    # Preload frozen C++ window_geometry.so
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)
    wg_lib = s2mod.sf._get_wg_lib()
    mask_ids = s2mod.load_mask_ids()
    fk = s2mod.UrdfKinematics(s2mod.ARM_TOF_URDF)

    windows = s2mod.collect_16_windows()
    print(f"Loaded {len(windows)} windows (H1=6, S2=10)", flush=True)

    # ======================== A1 ========================
    print("\n--- Running A1 (Handoff Continuity Logs) ---", flush=True)
    a1_h1_ho: List[Dict[str, Any]] = []
    a1_all_ho: List[Dict[str, Any]] = []
    a1_curves: Dict[str, Any] = {}
    for w in windows:
        res = analyze_a1_window(w)
        a1_all_ho.extend(res["handoffs"])
        if w["cohort"] == "H1":
            a1_h1_ho.extend(res["handoffs"])
        if res["curve_trace"]:
            a1_curves[w["id"]] = {
                "trace": res["curve_trace"],
                "handoffs": res["handoffs"][:30],
            }

    def summarize_a1(ho_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        n_tot = len(ho_list)
        mov = [h for h in ho_list if h["ratio_plan0_before"] is not None]
        ratios = [h["ratio_plan0_before"] for h in mov]
        lt_half_mov = sum(1 for h in mov if h["drop_lt_half"])
        # Also compute v_plan0 < 0.5 * v_before over ALL handoffs where either v_before>=0.02 or prev was moving
        # And compute how often v_plan0 < 0.5 * v_before among v_before >= 0.05 (clearly moving)
        mov05 = [h for h in ho_list if h["v_before"] >= 0.05]
        lt_half_05 = sum(1 for h in mov05 if h["v_plan0"] < 0.5 * h["v_before"])
        # Also compute v_plan0 vs prev_peak (captures deceleration that already happened during brake/hold!)
        prev_mov = [h for h in ho_list if h["v_before_lt_half_prev_peak"] is not None]
        v0_lt_half_prev_peak = sum(1 for h in prev_mov if h["v_plan0"] < 0.5 * max(h["v_before"], 1e-6) or h["v_before_lt_half_prev_peak"])
        parts = Counter(h["prev_part"] for h in ho_list)
        subs = Counter(h["prev_sub"] for h in ho_list)
        return {
            "n_handoffs": n_tot,
            "n_moving_v_ge_0.02": len(mov),
            "ratio_v_plan0_over_v_before": pstats(ratios),
            "lt_half_among_moving_0.02": {
                "count": lt_half_mov, "total": len(mov),
                "pct": round(100.0 * lt_half_mov / max(1, len(mov)), 1),
            },
            "lt_half_among_moving_0.05": {
                "count": lt_half_05, "total": len(mov05),
                "pct": round(100.0 * lt_half_05 / max(1, len(mov05)), 1),
            },
            "v_before_lt_half_prev_peak": {
                "count": sum(1 for h in prev_mov if h["v_before_lt_half_prev_peak"]),
                "total": len(prev_mov),
                "pct": round(100.0 * sum(1 for h in prev_mov if h["v_before_lt_half_prev_peak"]) / max(1, len(prev_mov)), 1),
            },
            "v_before_stats": pstats([h["v_before"] for h in ho_list]),
            "v_plan0_stats": pstats([h["v_plan0"] for h in ho_list]),
            "v_after50_stats": pstats([h["v_after50"] for h in ho_list]),
            "dt_gap_s_stats": pstats([h["dt_gap_s"] for h in ho_list]),
            "prev_part_pct": {
                "prefix": round(100.0 * parts["prefix"] / max(1, n_tot), 1),
                "brake": round(100.0 * parts["brake"] / max(1, n_tot), 1),
                "hold_or_done": round(100.0 * parts["hold_or_done"] / max(1, n_tot), 1),
            },
            "prev_sub_pct": {k: round(100.0 * subs[k] / max(1, n_tot), 1) for k in ("prefix", "brake", "hold", "done_expired")},
        }

    a1_summary = {
        "H1_6w": summarize_a1(a1_h1_ho),
        "ALL_16w": summarize_a1(a1_all_ho),
    }
    print("A1 H1 (6w):", json.dumps(a1_summary["H1_6w"], indent=2), flush=True)
    print("A1 ALL (16w):", json.dumps(a1_summary["ALL_16w"], indent=2), flush=True)

    # ======================== A2 & A3 ========================
    print("\n--- Running A2 (Hard d=0 & 10mm margin) + A3 (New-mode shadow replay) ---", flush=True)
    a2_d0_hard = {
        "n_d20_zero": 0,
        "q_now_fail20_pass10": 0,
        "q_now_fail20_fail10": 0,
        "q_now_pass20_step0_fail20_pass10": 0,
        "q_now_occ_fail": 0,
        "step0_occ_fail": 0,
        "step0_lim_fail": 0,
        "exec_vbc_pass_at_d0": 0,
        "cand_vbc_pass_at_d0": 0,
    }
    a2_10mm = {
        st: {"ge_2x": 0, "1.2_to_2x": 0, "lt_1.2x": 0, "d_rad": [], "d_mm": [], "ratio": []}
        for st in ("Hard", "Easy")
    }

    caps = [0.4, 0.5, 0.6]
    a3_res = {
        c: {
            "n_cycles": 0, "n_pass": 0,
            "by_strat": {"Hard": [0, 0], "Easy": [0, 0]},
            "v_exec_all": [], "v_exec_by_strat": {"Hard": [], "Easy": []},
            "brake_triggers_per_win": {"Hard": [], "Easy": []},
            "brake_triggers_total": 0,
            "n_windows": 0,
        }
        for c in caps
    }
    # Baseline actual moving speeds per stratum (for apples-to-apples A3 savings estimate)
    base_v_act_by_strat = {"Hard": [], "Easy": []}

    for w in windows:
        box_occ_mask, aabbs = s2mod.build_box_voxels_and_aabbs(w["world_path"])
        js_t, js_q, js_dq = [], [], []
        reg_rows = []
        cand_trajs = []   # (ts, pts_t, pts_q, pts_v)
        exec_vbc_rows = []  # (ts, has_viol)
        cand_vbc_rows = []  # (ts, has_viol)

        with rosbag.Bag(str(w["bag_path"]), "r") as bag:
            for topic, msg, t in bag.read_messages(topics=[
                "/care_arm/joint_states",
                "/care_planner/c4_4/regime_summary",
                "/care_planner/local_planner/candidate_trajectory",
                "/care_planner/execution_vbc/summary",
                "/care_planner/candidate_vbc/summary",
            ]):
                ts = t.to_sec()
                if topic == "/care_arm/joint_states":
                    if len(msg.position) >= 7 and len(msg.velocity) >= 7:
                        js_t.append(ts)
                        js_q.append(list(msg.position[:7]))
                        js_dq.append(list(msg.velocity[:7]))
                elif topic == "/care_planner/c4_4/regime_summary":
                    reg_rows.append((ts, parse_kv(msg.data)))
                elif topic == "/care_planner/local_planner/candidate_trajectory":
                    if len(msg.points) >= 2:
                        pts_t = np.array([p.time_from_start.to_sec() for p in msg.points], dtype=np.float64)
                        pts_q = np.array([p.positions[:7] for p in msg.points], dtype=np.float64)
                        pts_v = np.array([p.velocities[:7] if len(p.velocities) >= 7 else [0.0]*7 for p in msg.points], dtype=np.float64)
                        cand_trajs.append((ts, pts_t, pts_q, pts_v))
                elif topic == "/care_planner/execution_vbc/summary":
                    kv = parse_kv(msg.data)
                    if "has_violation" in kv:
                        exec_vbc_rows.append((ts, kv["has_violation"] in ("1", "true", "True")))
                elif topic == "/care_planner/candidate_vbc/summary":
                    kv = parse_kv(msg.data)
                    if "has_violation" in kv:
                        cand_vbc_rows.append((ts, kv["has_violation"] in ("1", "true", "True")))

        js_t_arr = np.asarray(js_t, dtype=np.float64)
        js_q_arr = np.asarray(js_q, dtype=np.float64)
        js_dq_arr = np.asarray(js_dq, dtype=np.float64)
        evbc_t = np.asarray([x[0] for x in exec_vbc_rows], dtype=np.float64) if exec_vbc_rows else np.zeros(0)
        cvbc_t = np.asarray([x[0] for x in cand_vbc_rows], dtype=np.float64) if cand_vbc_rows else np.zeros(0)

        arm_s = None
        if w["task_clock_path"] and w["task_clock_path"].is_file():
            tc = json.loads(w["task_clock_path"].read_text())
            arm_s = int(tc.get("arm_clock_ns") or 0) * 1e-9
        if not arm_s:
            ready = [ts for ts, kv in reg_rows if kv.get("execution_ready") == "1"]
            arm_s = ready[0] if ready else js_t_arr[0]
        end_s = arm_s + w["total_s"]
        strat = w["stratum"]

        def vbc_pass_at(t_arr: np.ndarray, rows: List[Tuple[float, bool]], t_q: float) -> bool:
            if len(t_arr) == 0:
                return True
            idx = int(np.searchsorted(t_arr, t_q, "right")) - 1
            if idx < 0:
                return True
            return not rows[idx][1]

        # Initialize incremental map
        vmap = s2mod.IncrementalVoxelMap(fk, box_occ_mask, aabbs, js_q_arr[0])
        t_scan_next = js_t_arr[0]
        for k_js in range(len(js_t_arr)):
            if js_t_arr[k_js] >= arm_s:
                break
            if js_t_arr[k_js] >= t_scan_next:
                vmap.update_pose(js_q_arr[k_js])
                t_scan_next = js_t_arr[k_js] + 0.20

        # Per-window stateful A3 carry velocity for each cap
        v_carry = {c: np.zeros(7, dtype=np.float64) for c in caps}
        prev_was_moving = {c: False for c in caps}
        win_brakes = {c: 0 for c in caps}

        cand_idx = 0
        while cand_idx < len(cand_trajs) and cand_trajs[cand_idx][0] < arm_s:
            cand_idx += 1

        sample_ts = np.arange(arm_s, end_s, 0.10)
        js_cursor = int(np.searchsorted(js_t_arr, arm_s, "left"))
        s_grid = np.arange(0.02, 2.02, 0.02, dtype=np.float64)

        for t_s in sample_ts:
            while js_cursor < len(js_t_arr) and js_t_arr[js_cursor] <= t_s:
                js_cursor += 1
            k_now = max(0, js_cursor - 1)
            q_now = js_q_arr[k_now]
            dq_now = js_dq_arr[k_now]
            vmap.update_pose(q_now)

            # ---- A3: replay every recorded candidate_trajectory arriving in (t_s-0.10, t_s] ----
            while cand_idx < len(cand_trajs) and cand_trajs[cand_idx][0] <= t_s:
                tc_s, pts_t, pts_q, pts_v = cand_trajs[cand_idx]
                cand_idx += 1
                # Determine planned motion direction from candidate trajectory (q at 0.15s - q at 0)
                dq_cand = pts_q[min(3, len(pts_q) - 1)] - pts_q[0]
                if float(np.max(np.abs(dq_cand))) < 1e-4:
                    # Fallback to max displacement over full candidate horizon
                    dq_cand = pts_q[-1] - pts_q[0]
                norm_inf = float(np.max(np.abs(dq_cand)))
                if norm_inf < 1e-4:
                    # Hold candidate — no forward motion direction
                    continue
                target_dir = dq_cand / norm_inf

                for c in caps:
                    # Build committed segment (0.15s) + v/a contingency brake + 0.10s hold
                    # starting from (pts_q[0], v_carry[c]) — continuous handoff velocity!
                    tt, tq, tv, idx_ce = build_rolling_segment(pts_q[0], v_carry[c], target_dir, c, commit_s=0.15)
                    in_lim = bool(np.all(tq >= Q_MIN[None, :] - 1e-4) and np.all(tq <= Q_MAX[None, :] + 1e-4))
                    if in_lim:
                        d_unk, d_occ = vmap.eval_clearances(wg_lib, mask_ids, tq)
                        # Existing VBC (20 mm candidate / 10 mm exec) + GCDF (0 mm)
                        passed = bool(np.min(d_unk) >= 0.020 and np.min(d_occ) >= 0.0)
                    else:
                        passed = False

                    a3_res[c]["n_cycles"] += 1
                    a3_res[c]["by_strat"][strat][1] += 1
                    if passed:
                        a3_res[c]["n_pass"] += 1
                        a3_res[c]["by_strat"][strat][0] += 1
                        # Execution speed over the committed segment [0 .. idx_ce]
                        v_seg = np.max(np.abs(tv[:idx_ce + 1]), axis=1)
                        v_mean_seg = float(np.mean(v_seg[1:]))  # mean over the 3 committed steps
                        a3_res[c]["v_exec_all"].append(v_mean_seg)
                        a3_res[c]["v_exec_by_strat"][strat].append(v_mean_seg)
                        v_carry[c] = tv[idx_ce].copy()
                        prev_was_moving[c] = True
                    else:
                        # Certification rejected -> execute previously certified contingency brake!
                        if prev_was_moving[c] and float(np.max(np.abs(v_carry[c]))) >= STILL_VEL:
                            win_brakes[c] += 1
                            a3_res[c]["brake_triggers_total"] += 1
                            # During contingency brake, average speed is ~0.5 * v_carry
                            a3_res[c]["v_exec_all"].append(0.5 * float(np.max(np.abs(v_carry[c]))))
                            a3_res[c]["v_exec_by_strat"][strat].append(0.5 * float(np.max(np.abs(v_carry[c]))))
                        v_carry[c] = np.zeros(7, dtype=np.float64)
                        prev_was_moving[c] = False

            # ---- A2: moving instant audit ----
            v_act = float(np.max(np.abs(dq_now)))
            if v_act < STILL_VEL:
                continue
            base_v_act_by_strat[strat].append(v_act)
            u_dir = dq_now / v_act
            # Evaluate q_now + q_ray in ONE batch!
            q_batch = np.vstack([q_now[None, :], q_now[None, :] + s_grid[:, None] * u_dir[None, :]])
            d_unk_all, d_occ_all = vmap.eval_clearances(wg_lib, mask_ids, q_batch)
            d_unk_0, d_occ_0 = float(d_unk_all[0]), float(d_occ_all[0])
            d_unk_r, d_occ_r = d_unk_all[1:], d_occ_all[1:]
            in_lim_r = np.all((q_batch[1:] >= Q_MIN[None, :]) & (q_batch[1:] <= Q_MAX[None, :]), axis=1)

            ok20 = in_lim_r & (d_unk_r >= 0.020) & (d_occ_r >= 0.0)
            ok10 = in_lim_r & (d_unk_r >= 0.010) & (d_occ_r >= 0.0)

            # Check Hard d_20 == 0 audit
            if strat == "Hard" and (not ok20[0]):
                a2_d0_hard["n_d20_zero"] += 1
                if d_occ_0 < 0.0:
                    a2_d0_hard["q_now_occ_fail"] += 1
                elif d_unk_0 < 0.020:
                    if d_unk_0 >= 0.010:
                        a2_d0_hard["q_now_fail20_pass10"] += 1
                    else:
                        a2_d0_hard["q_now_fail20_fail10"] += 1
                else:
                    # q_now itself >= 20mm & d_occ >= 0, so step 0 (0.02 rad) failed
                    if not in_lim_r[0]:
                        a2_d0_hard["step0_lim_fail"] += 1
                    elif d_occ_r[0] < 0.0:
                        a2_d0_hard["step0_occ_fail"] += 1
                    elif d_unk_r[0] >= 0.010:
                        a2_d0_hard["q_now_pass20_step0_fail20_pass10"] += 1

                if vbc_pass_at(evbc_t, exec_vbc_rows, t_s):
                    a2_d0_hard["exec_vbc_pass_at_d0"] += 1
                if vbc_pass_at(cvbc_t, cand_vbc_rows, t_s):
                    a2_d0_hard["cand_vbc_pass_at_d0"] += 1

            # 10 mm certified distance d & 3-bucket shares
            if not np.any(ok10):
                d10 = 0.0
                q_end10 = q_now
            elif np.all(ok10):
                d10 = float(s_grid[-1])
                q_end10 = q_batch[-1]
            else:
                fb = int(np.argmax(~ok10))
                d10 = float(s_grid[fb - 1]) if fb > 0 else 0.0
                q_end10 = q_batch[1 + fb - 1] if fb > 0 else q_now

            p0_ee = fk.link_pose("wrist_link3", q_now)[:3, 3]
            p1_ee = fk.link_pose("wrist_link3", q_end10)[:3, 3]
            d10_mm = float(np.linalg.norm(p1_ee - p0_ee)) * 1000.0

            active_j = np.abs(u_dir) > 0.05
            v_cap_dir = float(np.min(V_LIM_EXEC[active_j] / np.abs(u_dir[active_j])))
            if d10 <= 1e-6:
                v_allow = 0.0
            else:
                v_brake_cap = float(np.min(np.sqrt(2.0 * A_LIM[active_j] * d10 / np.abs(u_dir[active_j]))))
                v_allow = min(v_cap_dir, v_brake_cap)
            ratio = v_allow / max(STILL_VEL, v_act)
            a2_10mm[strat]["d_rad"].append(d10)
            a2_10mm[strat]["d_mm"].append(d10_mm)
            a2_10mm[strat]["ratio"].append(ratio)
            if ratio >= 2.0:
                a2_10mm[strat]["ge_2x"] += 1
            elif ratio >= 1.2:
                a2_10mm[strat]["1.2_to_2x"] += 1
            else:
                a2_10mm[strat]["lt_1.2x"] += 1

        for c in caps:
            a3_res[c]["brake_triggers_per_win"][strat].append(win_brakes[c])
            a3_res[c]["n_windows"] += 1

    # Summarize A2
    n0 = max(1, a2_d0_hard["n_d20_zero"])
    a2_summary = {
        "S2_2_original_margin": "规划/签发 VBC 20 mm (d_unk >= 0.020 m) + GCDF OCCUPIED 0 mm + 关节限位",
        "hard_d20_zero_audit": {
            **a2_d0_hard,
            "q_now_fail20_pass10_pct": round(100.0 * a2_d0_hard["q_now_fail20_pass10"] / n0, 1),
            "q_now_fail20_fail10_pct": round(100.0 * a2_d0_hard["q_now_fail20_fail10"] / n0, 1),
            "q_now_occ_fail_pct": round(100.0 * a2_d0_hard["q_now_occ_fail"] / n0, 1),
            "step0_occ_fail_pct": round(100.0 * a2_d0_hard["step0_occ_fail"] / n0, 1),
            "q_now_pass20_step0_fail20_pass10_pct": round(100.0 * a2_d0_hard["q_now_pass20_step0_fail20_pass10"] / n0, 1),
            "exec_vbc_pass_at_d0_pct": round(100.0 * a2_d0_hard["exec_vbc_pass_at_d0"] / n0, 1),
            "cand_vbc_pass_at_d0_pct": round(100.0 * a2_d0_hard["cand_vbc_pass_at_d0"] / n0, 1),
        },
        "recomputed_10mm": {},
    }
    for st in ("Hard", "Easy"):
        b = a2_10mm[st]
        tot = b["ge_2x"] + b["1.2_to_2x"] + b["lt_1.2x"]
        a2_summary["recomputed_10mm"][st] = {
            "n_moving": tot,
            "ge_2x_pct": round(100.0 * b["ge_2x"] / max(1, tot), 1),
            "1.2_to_2x_pct": round(100.0 * b["1.2_to_2x"] / max(1, tot), 1),
            "lt_1.2x_pct": round(100.0 * b["lt_1.2x"] / max(1, tot), 1),
            "d_rad": pstats(b["d_rad"]),
            "d_mm": pstats(b["d_mm"]),
        }

    # Summarize A3
    s2_orig = json.loads((OUT_S2_SIM1 / "S2_summary.json").read_text())
    hard_med_base = float(s2_orig["full_window"]["Hard"]["total_s_median"])   # 16.04 s
    easy_med_base = float(s2_orig["full_window"]["Easy"]["total_s_median"])   # 10.82 s
    hard_mot_frac = (
        float(s2_orig["full_window"]["Hard"]["mean_s"]["motion_goal"])
        + float(s2_orig["full_window"]["Hard"]["mean_s"]["motion_obs"])
    ) / float(s2_orig["full_window"]["Hard"]["total_s_mean"])
    easy_mot_frac = (
        float(s2_orig["full_window"]["Easy"]["mean_s"]["motion_goal"])
        + float(s2_orig["full_window"]["Easy"]["mean_s"]["motion_obs"])
    ) / float(s2_orig["full_window"]["Easy"]["total_s_mean"])
    v_base_hard = float(np.median(base_v_act_by_strat["Hard"]))
    v_base_easy = float(np.median(base_v_act_by_strat["Easy"]))

    a3_summary = {
        "baseline_ref": {
            "hard_total_med_s": round(hard_med_base, 2),
            "easy_total_med_s": round(easy_med_base, 2),
            "hard_motion_frac": round(hard_mot_frac, 3),
            "easy_motion_frac": round(easy_mot_frac, 3),
            "v_act_med_hard": round(v_base_hard, 3),
            "v_act_med_easy": round(v_base_easy, 3),
        },
        "tiers": {},
    }
    for c in caps:
        r = a3_res[c]
        pr_all = 100.0 * r["n_pass"] / max(1, r["n_cycles"])
        pr_h = 100.0 * r["by_strat"]["Hard"][0] / max(1, r["by_strat"]["Hard"][1])
        pr_e = 100.0 * r["by_strat"]["Easy"][0] / max(1, r["by_strat"]["Easy"][1])
        v_med_all = float(np.median(r["v_exec_all"])) if r["v_exec_all"] else 0.0
        v_med_h = float(np.median(r["v_exec_by_strat"]["Hard"])) if r["v_exec_by_strat"]["Hard"] else v_base_hard
        v_med_e = float(np.median(r["v_exec_by_strat"]["Easy"])) if r["v_exec_by_strat"]["Easy"] else v_base_easy
        brk_per_win = r["brake_triggers_total"] / max(1, r["n_windows"])
        brk_h = float(np.mean(r["brake_triggers_per_win"]["Hard"]))
        brk_e = float(np.mean(r["brake_triggers_per_win"]["Easy"]))

        # Effective speed ratio = weighted blend of certified continuous motion (v_med_new) and uncertified fallback (v_base)
        # plus ~0.15 s penalty per extra contingency brake trigger
        sp_h = max(1.0, v_med_h / max(1e-6, v_base_hard))
        sp_e = max(1.0, v_med_e / max(1e-6, v_base_easy))
        # Only the pass_rate fraction of motion achieves continuous speedup; rejected cycles incur braking
        mot_h_base = hard_med_base * hard_mot_frac
        mot_e_base = easy_med_base * easy_mot_frac
        mot_h_new = mot_h_base * ((pr_h / 100.0) / sp_h + (1.0 - pr_h / 100.0)) + 0.10 * brk_h
        mot_e_new = mot_e_base * ((pr_e / 100.0) / sp_e + (1.0 - pr_e / 100.0)) + 0.10 * brk_e
        est_h = max(hard_med_base * (1.0 - hard_mot_frac) + 0.5, hard_med_base - (mot_h_base - mot_h_new))
        est_e = max(easy_med_base * (1.0 - easy_mot_frac) + 0.5, easy_med_base - (mot_e_base - mot_e_new))
        save_h_pct = 100.0 * (hard_med_base - est_h) / hard_med_base
        save_e_pct = 100.0 * (easy_med_base - est_e) / easy_med_base

        a3_summary["tiers"][f"{c:.1f}"] = {
            "v_cap": c,
            "n_cycles": r["n_cycles"],
            "pass_rate_pct": round(pr_all, 1),
            "pass_rate_hard_pct": round(pr_h, 1),
            "pass_rate_easy_pct": round(pr_e, 1),
            "v_exec_med_rad_s": round(v_med_all, 3),
            "v_exec_med_hard_rad_s": round(v_med_h, 3),
            "v_exec_med_easy_rad_s": round(v_med_e, 3),
            "brake_triggers_per_win": round(brk_per_win, 2),
            "brake_triggers_per_win_hard": round(brk_h, 2),
            "brake_triggers_per_win_easy": round(brk_e, 2),
            "est_window_hard_s": round(est_h, 2),
            "est_window_easy_s": round(est_e, 2),
            "save_hard_pct": round(save_h_pct, 1),
            "save_easy_pct": round(save_e_pct, 1),
        }

    out = {
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "A1_handoff_logs": a1_summary,
        "A2_hard_d0_and_10mm": a2_summary,
        "A3_new_mode_shadow": a3_summary,
    }
    (OUT_SPD3P / "A1_A2_A3_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    (OUT_SPD3P / "A1_curve_traces.json").write_text(json.dumps(a1_curves, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SPD-3' A1/A2/A3 COMPLETE ===", flush=True)
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
