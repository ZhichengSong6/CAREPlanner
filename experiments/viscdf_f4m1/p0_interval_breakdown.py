#!/usr/bin/env python3
"""F4M-1 P0: Decompose NORMAL & REPAIR handoff intervals into 4 stages, determine T_c & lead_time,
and recompute A3 shadow time-savings prediction at (T_c, 0.5 rad/s).

4 exact stages for every committed trajectory handoff C_{i-1} -> C_i:
  1. wait_trigger: t_tracker_start(C_{i-1}) -> t_plan_start (local_planner/summary event=plan_started)
  2. scp:          t_plan_start -> t_cand_pub (candidate_trajectory published)
  3. certify:      t_cand_pub -> t_comm_pub (committed_trajectory published after ground+GCDF+VBC)
  4. dispatch:     t_comm_pub -> t_tracker_start(C_i) (first tracker_summary with execution_stamp_ns == C_i)

Also measures exact "trigger_to_dispatch" = t_tracker_start(C_i) - t_plan_start (= SCP + certify + dispatch)
for T_c = max(0.15, p95(trigger_to_dispatch) + 0.030) and lead_time!
Strictly offline read-only across all 16 recorded frozen F3a'-F bags (H1 6w + S2 10w).
"""
from __future__ import annotations

import ctypes as ct
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import rosbag

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_F4M1 = STUDY / "viscdf_f4m1"
OUT_S2_SIM1 = STUDY / "viscdf_sim1/S2"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(WT / "experiments/viscdf_spd3"))
import s2_s4_offline_analysis as s2mod
sys.path.insert(0, str(WT / "experiments/viscdf_spd3p"))
import a1_a2_a3_offline as a3mod


def parse_kv(text: str) -> Dict[str, str]:
    out = {}
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def p50_p95(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "mean_ms": None}
    a = np.asarray(vals, dtype=np.float64) * 1000.0
    return {
        "n": int(len(a)),
        "p50_ms": round(float(np.percentile(a, 50)), 1),
        "p95_ms": round(float(np.percentile(a, 95)), 1),
        "mean_ms": round(float(np.mean(a)), 1),
    }


def decompose_intervals(windows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_reg = {
        r: {"wait": [], "scp": [], "cert": [], "disp": [], "trig2disp": [], "total_gap": []}
        for r in ("NORMAL", "REPAIR")
    }
    by_reg_h1 = {
        r: {"wait": [], "scp": [], "cert": [], "disp": [], "trig2disp": [], "total_gap": []}
        for r in ("NORMAL", "REPAIR")
    }

    for w in windows:
        reg_rows = []
        plan_starts: List[float] = []
        cand_pubs: List[Tuple[float, int]] = []
        comm_pubs: List[Tuple[float, int]] = []
        trk_first_by_stamp: Dict[int, float] = {}
        verif_raw_by_exec: Dict[int, Tuple[int, float, float]] = {}  # exec_stamp_ns -> (raw_stamp_ns, verif_age, raw_age)

        with rosbag.Bag(str(w["bag_path"]), "r") as bag:
            for topic, msg, t in bag.read_messages(topics=[
                "/care_planner/c4_4/regime_summary",
                "/care_planner/local_planner/summary",
                "/care_planner/local_planner/candidate_trajectory",
                "/care_planner/committed_trajectory",
                "/care_planner/execution/tracker_summary",
                "/care_planner/verification_outcome",
            ]):
                ts = t.to_sec()
                if topic == "/care_planner/c4_4/regime_summary":
                    reg_rows.append((ts, parse_kv(msg.data)))
                elif topic == "/care_planner/local_planner/summary":
                    if "event=plan_started" in msg.data:
                        plan_starts.append(ts)
                elif topic == "/care_planner/local_planner/candidate_trajectory":
                    cand_pubs.append((ts, int(msg.header.stamp.to_nsec())))
                elif topic == "/care_planner/committed_trajectory":
                    comm_pubs.append((ts, int(msg.header.stamp.to_nsec())))
                elif topic == "/care_planner/execution/tracker_summary":
                    kv = parse_kv(msg.data)
                    try:
                        es = int(kv.get("execution_stamp_ns", "0"))
                        if es > 0 and es not in trk_first_by_stamp:
                            trk_first_by_stamp[es] = ts
                    except ValueError:
                        pass
                elif topic == "/care_planner/verification_outcome":
                    kv = parse_kv(msg.data)
                    if kv.get("committed") == "1":
                        try:
                            es = int(kv.get("execution_stamp_ns", "0"))
                            rs = int(kv.get("raw_candidate_stamp_ns", "0"))
                            va = float(kv.get("verification_age_s", "0"))
                            ra = float(kv.get("raw_candidate_age_s", "0"))
                            if es > 0:
                                verif_raw_by_exec[es] = (rs, va, ra)
                        except ValueError:
                            pass

        if not comm_pubs:
            continue
        reg_t = np.asarray([r[0] for r in reg_rows], dtype=np.float64) if reg_rows else np.zeros(0)
        reg_s = [r[1].get("state", "NORMAL") for r in reg_rows]
        arm_s = None
        if w["task_clock_path"] and w["task_clock_path"].is_file():
            tc = json.loads(w["task_clock_path"].read_text())
            arm_s = int(tc.get("arm_clock_ns") or 0) * 1e-9
        if not arm_s:
            ready = [ts for ts, kv in reg_rows if kv.get("execution_ready") == "1"]
            arm_s = ready[0] if ready else comm_pubs[0][0]
        end_s = arm_s + w["total_s"]

        def reg_at(tq: float) -> str:
            if len(reg_t) == 0:
                return "NORMAL"
            j = int(np.searchsorted(reg_t, tq, "right")) - 1
            return reg_s[j] if j >= 0 else "NORMAL"

        ps_arr = np.asarray(plan_starts, dtype=np.float64)
        cand_by_stamp = {st: ts for ts, st in cand_pubs}
        cand_ts_arr = np.asarray([x[0] for x in cand_pubs], dtype=np.float64)

        comm_win = [(ts, es) for ts, es in comm_pubs if arm_s - 0.5 <= ts <= end_s]
        for i in range(1, len(comm_win)):
            t_prev_pub, es_prev = comm_win[i - 1]
            t_comm, es_cur = comm_win[i]
            if t_comm < arm_s:
                continue
            r_cur = reg_at(t_comm)
            r_prev = reg_at(t_prev_pub)
            if r_cur not in ("NORMAL", "REPAIR") or r_cur != r_prev:
                continue
            t_prev_trk = trk_first_by_stamp.get(es_prev, t_prev_pub)
            t_cur_trk = trk_first_by_stamp.get(es_cur, t_comm)
            total_gap = t_cur_trk - t_prev_trk
            # Exclude long multi-second VisCDF/REPAIR pauses (> 1.5 s) from continuous handoff breakdown?
            # Wait: let's check both continuous (gap <= 1.0 s) and all same-regime gaps!
            # Actually let's filter only truly idle pauses > 1.0 s (e.g. VisCDF wait) OR track both!
            # Match exact candidate_trajectory that produced C_i
            t_cand = None
            if es_cur in verif_raw_by_exec:
                rs, _, _ = verif_raw_by_exec[es_cur]
                if rs in cand_by_stamp:
                    t_cand = cand_by_stamp[rs]
            if t_cand is None and len(cand_ts_arr):
                idx_c = int(np.searchsorted(cand_ts_arr, t_comm, "right")) - 1
                if idx_c >= 0 and cand_ts_arr[idx_c] >= t_prev_pub - 0.05:
                    t_cand = float(cand_ts_arr[idx_c])
            if t_cand is None:
                continue
            # Match plan_started immediately preceding t_cand
            idx_p = int(np.searchsorted(ps_arr, t_cand, "right")) - 1 if len(ps_arr) else -1
            if idx_p < 0:
                continue
            t_pstart = float(ps_arr[idx_p])

            # 4 exact durations (non-negative)
            d_scp = max(0.0, t_cand - t_pstart)
            d_cert = max(0.0, t_comm - t_cand)
            d_disp = max(0.0, t_cur_trk - t_comm)
            d_trig2disp = max(0.0, t_cur_trk - t_pstart)
            # Wait for trigger: from previous segment start to THIS plan_started
            # (if multiple failed attempts occurred between C_{i-1} and C_i, wait = t_pstart_first - t_prev_trk,
            #  or t_pstart - t_prev_trk includes retry time! Let's record exact t_pstart - t_prev_trk for wait.)
            d_wait = max(0.0, t_pstart - t_prev_trk)

            # Exclude > 1.0 s REPAIR VisCDF-waiting pauses when computing continuous handoff cycle latency
            # Wait: check if NORMAL ever has > 1.0 s; keep <= 1.0 s for clean cycle breakdown (also count excluded).
            if total_gap > 1.0:
                continue

            for bucket in ([by_reg[r_cur], by_reg_h1[r_cur]] if w["cohort"] == "H1" else [by_reg[r_cur]]):
                bucket["wait"].append(d_wait)
                bucket["scp"].append(d_scp)
                bucket["cert"].append(d_cert)
                bucket["disp"].append(d_disp)
                bucket["trig2disp"].append(d_trig2disp)
                bucket["total_gap"].append(total_gap)

    res = {}
    for label, d in (("ALL_16w", by_reg), ("H1_6w", by_reg_h1)):
        res[label] = {
            r: {k: p50_p95(v) for k, v in d[r].items()}
            for r in ("NORMAL", "REPAIR")
        }
    return res


def recompute_a3_at_tc(windows: List[Dict[str, Any]], tc_s: float, v_cap: float = 0.5) -> Dict[str, Any]:
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)
    wg_lib = s2mod.sf._get_wg_lib()
    mask_ids = s2mod.load_mask_ids()
    fk = s2mod.UrdfKinematics(s2mod.ARM_TOF_URDF)

    n_cycles = 0
    n_pass = 0
    by_strat = {"Hard": [0, 0], "Easy": [0, 0]}
    v_exec_all: List[float] = []
    v_exec_strat = {"Hard": [], "Easy": []}
    brk_per_win = {"Hard": [], "Easy": []}
    brk_tot = 0
    base_v_strat = {"Hard": [], "Easy": []}

    for w in windows:
        box_occ_mask, aabbs = s2mod.build_box_voxels_and_aabbs(w["world_path"])
        js_t, js_q, js_dq = [], [], []
        reg_rows = []
        cand_trajs = []

        with rosbag.Bag(str(w["bag_path"]), "r") as bag:
            for topic, msg, t in bag.read_messages(topics=[
                "/care_arm/joint_states",
                "/care_planner/c4_4/regime_summary",
                "/care_planner/local_planner/candidate_trajectory",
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

        js_t_arr = np.asarray(js_t, dtype=np.float64)
        js_q_arr = np.asarray(js_q, dtype=np.float64)
        js_dq_arr = np.asarray(js_dq, dtype=np.float64)
        arm_s = None
        if w["task_clock_path"] and w["task_clock_path"].is_file():
            tc = json.loads(w["task_clock_path"].read_text())
            arm_s = int(tc.get("arm_clock_ns") or 0) * 1e-9
        if not arm_s:
            ready = [ts for ts, kv in reg_rows if kv.get("execution_ready") == "1"]
            arm_s = ready[0] if ready else js_t_arr[0]
        end_s = arm_s + w["total_s"]
        strat = w["stratum"]

        vmap = s2mod.IncrementalVoxelMap(fk, box_occ_mask, aabbs, js_q_arr[0])
        t_scan_next = js_t_arr[0]
        for k_js in range(len(js_t_arr)):
            if js_t_arr[k_js] >= arm_s:
                break
            if js_t_arr[k_js] >= t_scan_next:
                vmap.update_pose(js_q_arr[k_js])
                t_scan_next = js_t_arr[k_js] + 0.20

        v_carry = np.zeros(7, dtype=np.float64)
        prev_mov = False
        win_brk = 0
        cand_idx = 0
        while cand_idx < len(cand_trajs) and cand_trajs[cand_idx][0] < arm_s:
            cand_idx += 1

        sample_ts = np.arange(arm_s, end_s, 0.10)
        js_cursor = int(np.searchsorted(js_t_arr, arm_s, "left"))
        for t_s in sample_ts:
            while js_cursor < len(js_t_arr) and js_t_arr[js_cursor] <= t_s:
                js_cursor += 1
            k_now = max(0, js_cursor - 1)
            q_now = js_q_arr[k_now]
            dq_now = js_dq_arr[k_now]
            vmap.update_pose(q_now)
            v_act = float(np.max(np.abs(dq_now)))
            if v_act >= s2mod.STILL_VEL:
                base_v_strat[strat].append(v_act)

            while cand_idx < len(cand_trajs) and cand_trajs[cand_idx][0] <= t_s:
                _, pts_t, pts_q, pts_v = cand_trajs[cand_idx]
                cand_idx += 1
                dq_cand = pts_q[min(3, len(pts_q) - 1)] - pts_q[0]
                if float(np.max(np.abs(dq_cand))) < 1e-4:
                    dq_cand = pts_q[-1] - pts_q[0]
                norm_inf = float(np.max(np.abs(dq_cand)))
                if norm_inf < 1e-4:
                    continue
                target_dir = dq_cand / norm_inf

                tt, tq, tv, idx_ce = a3mod.build_rolling_segment(pts_q[0], v_carry, target_dir, v_cap, commit_s=tc_s)
                in_lim = bool(np.all(tq >= s2mod.Q_MIN[None, :] - 1e-4) and np.all(tq <= s2mod.Q_MAX[None, :] + 1e-4))
                if in_lim:
                    d_unk, d_occ = vmap.eval_clearances(wg_lib, mask_ids, tq)
                    passed = bool(np.min(d_unk) >= 0.020 and np.min(d_occ) >= 0.0)
                else:
                    passed = False

                n_cycles += 1
                by_strat[strat][1] += 1
                if passed:
                    n_pass += 1
                    by_strat[strat][0] += 1
                    v_seg = np.max(np.abs(tv[:idx_ce + 1]), axis=1)
                    vm = float(np.mean(v_seg[1:]))
                    v_exec_all.append(vm)
                    v_exec_strat[strat].append(vm)
                    v_carry = tv[idx_ce].copy()
                    prev_mov = True
                else:
                    if prev_mov and float(np.max(np.abs(v_carry))) >= s2mod.STILL_VEL:
                        win_brk += 1
                        brk_tot += 1
                        v_exec_all.append(0.5 * float(np.max(np.abs(v_carry))))
                        v_exec_strat[strat].append(0.5 * float(np.max(np.abs(v_carry))))
                    v_carry = np.zeros(7, dtype=np.float64)
                    prev_mov = False

        brk_per_win[strat].append(win_brk)

    s2_orig = json.loads((OUT_S2_SIM1 / "S2_summary.json").read_text())
    hard_med_base = float(s2_orig["full_window"]["Hard"]["total_s_median"])
    easy_med_base = float(s2_orig["full_window"]["Easy"]["total_s_median"])
    hard_mot_frac = (
        float(s2_orig["full_window"]["Hard"]["mean_s"]["motion_goal"])
        + float(s2_orig["full_window"]["Hard"]["mean_s"]["motion_obs"])
    ) / float(s2_orig["full_window"]["Hard"]["total_s_mean"])
    easy_mot_frac = (
        float(s2_orig["full_window"]["Easy"]["mean_s"]["motion_goal"])
        + float(s2_orig["full_window"]["Easy"]["mean_s"]["motion_obs"])
    ) / float(s2_orig["full_window"]["Easy"]["total_s_mean"])
    v_base_h = float(np.median(base_v_strat["Hard"]))
    v_base_e = float(np.median(base_v_strat["Easy"]))

    pr_all = 100.0 * n_pass / max(1, n_cycles)
    pr_h = 100.0 * by_strat["Hard"][0] / max(1, by_strat["Hard"][1])
    pr_e = 100.0 * by_strat["Easy"][0] / max(1, by_strat["Easy"][1])
    vm_all = float(np.median(v_exec_all)) if v_exec_all else 0.0
    vm_h = float(np.median(v_exec_strat["Hard"])) if v_exec_strat["Hard"] else v_base_h
    vm_e = float(np.median(v_exec_strat["Easy"])) if v_exec_strat["Easy"] else v_base_e
    brk_h = float(np.mean(brk_per_win["Hard"]))
    brk_e = float(np.mean(brk_per_win["Easy"]))
    sp_h = max(1.0, vm_h / max(1e-6, v_base_h))
    sp_e = max(1.0, vm_e / max(1e-6, v_base_e))
    mot_h_base = hard_med_base * hard_mot_frac
    mot_e_base = easy_med_base * easy_mot_frac
    mot_h_new = mot_h_base * ((pr_h / 100.0) / sp_h + (1.0 - pr_h / 100.0)) + 0.10 * brk_h
    mot_e_new = mot_e_base * ((pr_e / 100.0) / sp_e + (1.0 - pr_e / 100.0)) + 0.10 * brk_e
    est_h = max(hard_med_base * (1.0 - hard_mot_frac) + 0.5, hard_med_base - (mot_h_base - mot_h_new))
    est_e = max(easy_med_base * (1.0 - easy_mot_frac) + 0.5, easy_med_base - (mot_e_base - mot_e_new))

    return {
        "T_c_s": tc_s,
        "v_cap_rad_s": v_cap,
        "n_cycles": n_cycles,
        "pass_rate_pct": round(pr_all, 1),
        "pass_rate_hard_pct": round(pr_h, 1),
        "pass_rate_easy_pct": round(pr_e, 1),
        "v_exec_med_rad_s": round(vm_all, 3),
        "brake_triggers_per_win": round(brk_tot / max(1, len(windows)), 2),
        "est_window_hard_s": round(est_h, 2),
        "est_window_easy_s": round(est_e, 2),
        "save_hard_pct": round(100.0 * (hard_med_base - est_h) / hard_med_base, 1),
        "save_easy_pct": round(100.0 * (easy_med_base - est_e) / easy_med_base, 1),
    }


def main() -> None:
    OUT_F4M1.mkdir(parents=True, exist_ok=True)
    windows = s2mod.collect_16_windows()
    print(f"P0 decomposing handoff intervals across {len(windows)} windows...", flush=True)
    decomp = decompose_intervals(windows)
    print(json.dumps(decomp, indent=2), flush=True)

    # Compute T_c = max(0.15, p95(trigger_to_dispatch) + 0.030), rounded up to 0.05 s grid (dt=0.05 s)
    p95_norm_ms = decomp["ALL_16w"]["NORMAL"]["trig2disp"]["p95_ms"] or 100.0
    p95_rep_ms = decomp["ALL_16w"]["REPAIR"]["trig2disp"]["p95_ms"] or 100.0
    p95_max_ms = max(p95_norm_ms, p95_rep_ms)
    tc_raw_s = max(0.15, (p95_max_ms + 30.0) / 1000.0)
    # Snap up to multiple of dt = 0.05 s so T_c aligns cleanly with trajectory knot dt=0.05s
    tc_s = round(math.ceil(tc_raw_s / 0.05 - 1e-9) * 0.05, 2)
    # lead_time: trigger replanning lead_time before end of committed segment = p95(trig2disp) + 20ms, capped at T_c - 0.02s
    # Note: in trajectory_execution_manager, remaining_s includes brake + hold tail!
    # So we'll clearly report BOTH the physical lead_time before t_commit_end AND how it maps to tracker phase!
    lead_raw_s = min(tc_s - 0.02, (p95_max_ms + 20.0) / 1000.0)
    lead_s = round(max(0.10, lead_raw_s), 3)

    print(f"\n==> p95(trig2disp): NORMAL={p95_norm_ms}ms, REPAIR={p95_rep_ms}ms -> T_c_raw={tc_raw_s:.3f}s -> T_c={tc_s:.2f}s, lead_time={lead_s:.3f}s", flush=True)
    print("Recomputing A3 shadow prediction at (T_c, 0.5 rad/s)...", flush=True)
    a3_recomp = recompute_a3_at_tc(windows, tc_s, v_cap=0.5)

    out = {
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "interval_decomposition": decomp,
        "T_c_raw_s": round(tc_raw_s, 3),
        "T_c_s": tc_s,
        "lead_time_s": lead_s,
        "A3_recomputed": a3_recomp,
    }
    (OUT_F4M1 / "P0_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print("\n=== F4M-1 P0 COMPLETE ===", flush=True)
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
