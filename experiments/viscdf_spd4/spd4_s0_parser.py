#!/usr/bin/env python3
"""SPD-4 S0 Parser: Parses compiled spd4_proc_sampler TSV + timestamped nvidia-smi dmon +
viscdf_audit queries/calls into exact 3-way schedstat split (run / runqueue-wait / blocked),
OpenMP worker run/wait, P-core vs E-core run time, procs_running, GPU SM%, and G1/G2 metrics.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def pct(vals: List[float], p: float) -> float:
    return float(np.percentile(np.asarray(vals, dtype=float), p)) if vals else 0.0


def interp_series(ts: np.ndarray, ys: np.ndarray, t_query: float) -> float:
    if len(ts) == 0:
        return 0.0
    if t_query <= ts[0]:
        return float(ys[0])
    if t_query >= ts[-1]:
        return float(ys[-1])
    i = int(np.searchsorted(ts, t_query, side="right")) - 1
    i = max(0, min(i, len(ts) - 2))
    t0, t1 = float(ts[i]), float(ts[i + 1])
    if t1 <= t0:
        return float(ys[i])
    alpha = (t_query - t0) / (t1 - t0)
    return float(ys[i] + alpha * (ys[i + 1] - ys[i]))


def parse_s0_trace(
    tsv_path: Path,
    gpu_path: Optional[Path],
    calls: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    arm_mono_ns: Optional[int] = None,
    end_mono_ns: Optional[int] = None,
    force_main_tid: Optional[int] = None,
) -> Dict[str, Any]:
    """Parse spd4_proc_sampler output and align against exact call intervals [start_mono_ns, end_mono_ns]."""
    target_pid: Optional[int] = None
    # tid -> list of (mono_ns, cpu, run_ns, wait_ns, v_sw, nv_sw, state)
    by_tid: Dict[int, List[Tuple[int, int, int, int, int, int, str]]] = collections.defaultdict(list)
    tid_comm: Dict[int, str] = {}
    sys_pr: List[Tuple[int, int, int]] = []  # (mono_ns, procs_running, procs_blocked)
    sampler_meta = {"wall_s": 0.0, "cpu_s": 0.0, "cores": 0.0}

    with tsv_path.open("r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            if not ln:
                continue
            ch = ln[0]
            if ch == "T":
                ps = ln.split()
                if len(ps) < 10:
                    continue
                t_ns = int(ps[1])
                tid = int(ps[2])
                state = ps[3]
                cpu = int(ps[4])
                run_ns = int(ps[5])
                wait_ns = int(ps[6])
                v_sw = int(ps[7])
                nv_sw = int(ps[8])
                comm = ps[9]
                by_tid[tid].append((t_ns, cpu, run_ns, wait_ns, v_sw, nv_sw, state))
                tid_comm[tid] = comm
            elif ch == "S":
                ps = ln.split()
                if len(ps) >= 4:
                    sys_pr.append((int(ps[1]), int(ps[2]), int(ps[3])))
            elif ch == "P":
                ps = ln.split()
                if len(ps) >= 3:
                    target_pid = int(ps[2])
            elif ch == "M":
                ps = ln.split()
                if len(ps) >= 4:
                    sampler_meta = {
                        "wall_s": float(ps[1]),
                        "cpu_s": float(ps[2]),
                        "cores": float(ps[3]),
                    }

    # Parse GPU dmon lines: "<mono_ns> <sm_pct> <mem_pct>"
    gpu_pts: List[Tuple[int, float, float]] = []
    gpu_cpu_cores = 0.0
    if gpu_path is not None and gpu_path.is_file():
        for ln in gpu_path.read_text(encoding="utf-8", errors="replace").splitlines():
            ps = ln.split()
            if not ps:
                continue
            if ps[0] == "GPU_CPU" and len(ps) >= 2:
                gpu_cpu_cores = float(ps[1])
            elif len(ps) >= 3 and ps[0].isdigit():
                try:
                    gpu_pts.append((int(ps[0]), float(ps[1]), float(ps[2])))
                except ValueError:
                    pass

    # Pre-convert per-tid numpy arrays for fast exact interpolation
    tid_arr: Dict[int, Dict[str, np.ndarray]] = {}
    for tid, rows in by_tid.items():
        rows.sort(key=lambda r: r[0])
        tid_arr[tid] = {
            "t": np.asarray([r[0] for r in rows], dtype=np.float64),
            "cpu": np.asarray([r[1] for r in rows], dtype=np.int32),
            "run": np.asarray([r[2] for r in rows], dtype=np.float64),
            "wait": np.asarray([r[3] for r in rows], dtype=np.float64),
            "v_sw": np.asarray([r[4] for r in rows], dtype=np.float64),
            "nv_sw": np.asarray([r[5] for r in rows], dtype=np.float64),
        }

    call_wins = [(int(c["start_mono_ns"]), int(c["end_mono_ns"])) for c in calls]

    # Identify main call-executing thread:
    # For online ROS node (force_main_tid is None), MainThread (tid==target_pid) sleeps in rospy.spin();
    # the viewpoint-generating thread is the persistent thread with max total Δrun_ns across all call windows!
    tid_in_call_run: Dict[int, float] = {}
    tid_total_run: Dict[int, float] = {}
    tid_span_s: Dict[int, float] = {}
    for tid, a in tid_arr.items():
        ts = a["t"]
        tid_span_s[tid] = (ts[-1] - ts[0]) / 1e9 if len(ts) >= 2 else 0.0
        tid_total_run[tid] = (a["run"][-1] - a["run"][0]) / 1e9 if len(ts) >= 2 else 0.0
        inc = 0.0
        for c0, c1 in call_wins:
            if ts[0] <= c1 and ts[-1] >= c0:
                inc += max(0.0, interp_series(ts, a["run"], c1) - interp_series(ts, a["run"], c0)) / 1e9
        tid_in_call_run[tid] = inc

    if force_main_tid is not None and force_main_tid in tid_arr:
        main_tid = force_main_tid
    else:
        # Pick persistent thread (alive across >=80% of call span) with maximum in-call run_ns
        if call_wins:
            c_min, c_max = min(a for a, _ in call_wins), max(b for _, b in call_wins)
            cands = [
                tid for tid, a in tid_arr.items()
                if a["t"][0] <= c_min + 2e9 and a["t"][-1] >= c_max - 2e9
                and not tid_comm.get(tid, "").startswith("pt_autograd")
            ]
        else:
            cands = list(tid_arr.keys())
        if not cands:
            cands = list(tid_arr.keys())
        main_tid = max(cands, key=lambda t: tid_in_call_run.get(t, 0.0)) if cands else -1

    # Identify OpenMP / Torch worker threads via persistence + tick-wise co-activity/correlation with main_tid
    omp_tids: List[int] = []
    tid_corr: Dict[int, float] = {}
    tid_coact: Dict[int, float] = {}
    tid_delay: Dict[int, float] = {}
    if call_wins and main_tid >= 0 and main_tid in tid_arr:
        c_min, c_max = min(a for a, _ in call_wins), max(b for _, b in call_wins)
        m_ts = tid_arr[main_tid]["t"]
        m_run = tid_arr[main_tid]["run"]
        m_dr = np.maximum(0.0, np.diff(m_run))
        m_active = (m_dr > 2e5)  # >0.2 ms in 50 ms tick
        if len(m_active) >= 3:
            m_active_pad = m_active.copy()
            m_active_pad[1:] |= m_active[:-1]
            m_active_pad[:-1] |= m_active[1:]
        else:
            m_active_pad = m_active

        for tid, a in tid_arr.items():
            if tid == main_tid or tid == target_pid:
                continue
            comm = tid_comm.get(tid, "")
            ts = a["t"]
            tid_delay[tid] = float((ts[0] - m_ts[0]) / 1e9) if len(ts) and len(m_ts) else 0.0
            # Tick-wise Δrun aligned to main_tid grid over overlap where tid is alive
            alive = (m_ts[:-1] >= ts[0]) & (m_ts[1:] <= ts[-1]) if len(m_ts) >= 2 and len(ts) >= 2 else np.zeros(0, dtype=bool)
            corr = 0.0
            coact = 0.0
            if np.sum(alive) >= 10:
                t_interp = np.interp(m_ts, ts, a["run"])
                t_dr = np.maximum(0.0, np.diff(t_interp))
                t_sub = t_dr[alive]
                m_sub = m_dr[alive]
                s_t = float(np.sum(t_sub))
                if s_t > 1e5:
                    coact = float(np.sum(t_sub[m_active_pad[alive]]) / s_t)
                    if np.std(t_sub) > 0 and np.std(m_sub) > 0:
                        corr = float(np.corrcoef(t_sub, m_sub)[0, 1])
            tid_corr[tid] = corr
            tid_coact[tid] = coact

            persistent = (ts[-1] >= c_max - 1e9 and len(ts) >= 10)
            if not persistent:
                continue
            inc_r = tid_in_call_run.get(tid, 0.0)
            tot_r = tid_total_run.get(tid, 0.0)
            if comm.startswith(("pt_autograd", "gomp", "omp")):
                omp_tids.append(tid)
            elif force_main_tid is not None:
                # Standalone S2 process: no ROS subscriber threads; any active sibling python thread is OMP worker
                if comm in ("python", "python3") and tot_r >= 0.001:
                    omp_tids.append(tid)
            else:
                # Online ROS node: libgomp worker is lazily spawned after main_tid, persists to end,
                # and runs in lockstep with main_tid (high co-activity & positive correlation)
                if (
                    comm in ("python", "python3")
                    and tid_delay[tid] >= 0.2
                    and coact >= 0.85
                    and corr >= 0.35
                    and inc_r >= 0.01
                ):
                    omp_tids.append(tid)

    # Per-call 3-way split + P/E-core split + OMP worker + MLP forward ms
    per_call = []
    all_fwd_ms: List[float] = []
    for ci, c in enumerate(calls):
        c0, c1 = float(c["start_mono_ns"]), float(c["end_mono_ns"])
        wall_s = (c1 - c0) / 1e9
        if main_tid not in tid_arr or wall_s <= 0:
            continue
        a = tid_arr[main_tid]
        ts = a["t"]
        covered = bool(ts[0] <= c0 + 1e8 and ts[-1] >= c1 - 1e8)
        run_s = max(0.0, (interp_series(ts, a["run"], c1) - interp_series(ts, a["run"], c0)) / 1e9)
        wait_s = max(0.0, (interp_series(ts, a["wait"], c1) - interp_series(ts, a["wait"], c0)) / 1e9)
        raw_blk = wall_s - run_s - wait_s
        blocked_s = max(0.0, raw_blk)
        sum_err_pct = (100.0 * abs(raw_blk) / wall_s) if raw_blk < 0 else 0.0
        v_sw = max(0.0, interp_series(ts, a["v_sw"], c1) - interp_series(ts, a["v_sw"], c0))
        nv_sw = max(0.0, interp_series(ts, a["nv_sw"], c1) - interp_series(ts, a["nv_sw"], c0))

        # P-core (0-15) vs E-core (16-19) run time by summing per-step Δrun_ns weighted by overlap
        p_run_s = 0.0
        e_run_s = 0.0
        i0 = max(0, int(np.searchsorted(ts, c0, side="left")) - 1)
        i1 = min(len(ts) - 1, int(np.searchsorted(ts, c1, side="right")))
        for k in range(i0, i1):
            t_a, t_b = float(ts[k]), float(ts[k + 1])
            if t_b <= t_a:
                continue
            ov = max(0.0, min(t_b, c1) - max(t_a, c0))
            if ov <= 0:
                continue
            frac = ov / (t_b - t_a)
            dr = max(0.0, float(a["run"][k + 1] - a["run"][k])) * frac / 1e9
            cpu_id = int(a["cpu"][k + 1])
            if 16 <= cpu_id <= 19:
                e_run_s += dr
            else:
                p_run_s += dr

        # OMP worker threads run & wait
        omp_run_s = 0.0
        omp_wait_s = 0.0
        for ot in omp_tids:
            oa = tid_arr[ot]
            ots = oa["t"]
            if ots[0] <= c1 and ots[-1] >= c0:
                omp_run_s += max(0.0, (interp_series(ots, oa["run"], c1) - interp_series(ots, oa["run"], c0)) / 1e9)
                omp_wait_s += max(0.0, (interp_series(ots, oa["wait"], c1) - interp_series(ots, oa["wait"], c0)) / 1e9)

        # MLP forward counts & ms from viscdf_audit queries
        cqs = [q for q in queries if c0 <= float(q["monotonic_ns"]) <= c1]
        fwd_ms = [float(q.get("model_ns", 0)) / 1e6 for q in cqs]
        all_fwd_ms.extend(fwd_ms)

        per_call.append({
            "call_idx": ci,
            "wall_s": round(wall_s, 4),
            "covered": covered,
            "run_s": round(run_s, 4),
            "wait_s": round(wait_s, 4),
            "blocked_s": round(blocked_s, 4),
            "sum_err_pct": round(sum_err_pct, 2),
            "v_sw": round(v_sw, 1),
            "nv_sw": round(nv_sw, 1),
            "p_run_s": round(p_run_s, 4),
            "e_run_s": round(e_run_s, 4),
            "omp_run_s": round(omp_run_s, 4),
            "omp_wait_s": round(omp_wait_s, 4),
            "n_fwd": len(fwd_ms),
            "fwd_p50_ms": round(pct(fwd_ms, 50), 2) if fwd_ms else None,
            "fwd_max_ms": round(max(fwd_ms), 2) if fwd_ms else None,
        })

    # procs_running & GPU SM% inside vs outside calls (within [arm_mono_ns, end_mono_ns] if provided)
    def in_any_call(t_ns: int) -> bool:
        return any(a <= t_ns <= b for a, b in call_wins)

    pr_in, pr_out = [], []
    for t_ns, pr, _pb in sys_pr:
        if arm_mono_ns is not None and t_ns < arm_mono_ns:
            continue
        if end_mono_ns is not None and t_ns > end_mono_ns:
            continue
        if in_any_call(t_ns):
            pr_in.append(pr)
        else:
            pr_out.append(pr)

    gpu_in, gpu_out = [], []
    for t_ns, sm, _mem in gpu_pts:
        if arm_mono_ns is not None and t_ns < arm_mono_ns:
            continue
        if end_mono_ns is not None and t_ns > end_mono_ns:
            continue
        if in_any_call(t_ns):
            gpu_in.append(sm)
        else:
            gpu_out.append(sm)

    tot_run = sum(x["run_s"] for x in per_call)
    tot_wait = sum(x["wait_s"] for x in per_call)
    tot_blk = sum(x["blocked_s"] for x in per_call)
    tot_omp_run = sum(x["omp_run_s"] for x in per_call)
    tot_omp_wait = sum(x["omp_wait_s"] for x in per_call)
    tot_p = sum(x["p_run_s"] for x in per_call)
    tot_e = sum(x["e_run_s"] for x in per_call)
    n_cov = sum(1 for x in per_call if x["covered"])
    max_err = max((x["sum_err_pct"] for x in per_call), default=0.0)
    med_err = pct([x["sum_err_pct"] for x in per_call], 50) if per_call else 0.0

    top_tids = sorted(tid_in_call_run.keys(), key=lambda t: tid_in_call_run[t], reverse=True)[:8]
    top_tids_debug = [
        {
            "tid": int(t),
            "comm": tid_comm.get(t, ""),
            "in_call_run_s": round(tid_in_call_run.get(t, 0.0), 4),
            "total_run_s": round(tid_total_run.get(t, 0.0), 4),
            "span_s": round(tid_span_s.get(t, 0.0), 2),
            "spawn_delay_s": round(tid_delay.get(t, 0.0), 2),
            "coact": round(tid_coact.get(t, 0.0), 3),
            "corr": round(tid_corr.get(t, 0.0), 3),
            "is_main": (t == main_tid),
            "is_omp": (t in omp_tids),
        }
        for t in top_tids
    ]

    return {
        "target_pid": target_pid,
        "main_call_tid": main_tid,
        "omp_worker_tids": omp_tids,
        "top_tids_debug": top_tids_debug,
        "sampler_cores": round(sampler_meta["cores"] + gpu_cpu_cores, 4),
        "sampler_c_cores": round(sampler_meta["cores"], 4),
        "gpu_dmon_cores": round(gpu_cpu_cores, 4),
        "n_calls": len(per_call),
        "n_covered": n_cov,
        "coverage_pct": round(100.0 * n_cov / max(1, len(per_call)), 1),
        "sum_err_p50_pct": round(med_err, 2),
        "sum_err_max_pct": round(max_err, 2),
        "main_run_sum_s": round(tot_run, 3),
        "main_wait_sum_s": round(tot_wait, 3),
        "main_blocked_sum_s": round(tot_blk, 3),
        "main_run_med_s": round(pct([x["run_s"] for x in per_call], 50), 3),
        "main_wait_med_s": round(pct([x["wait_s"] for x in per_call], 50), 3),
        "main_blocked_med_s": round(pct([x["blocked_s"] for x in per_call], 3), 3),
        "omp_run_sum_s": round(tot_omp_run, 3),
        "omp_wait_sum_s": round(tot_omp_wait, 3),
        "p_core_run_s": round(tot_p, 3),
        "e_core_run_s": round(tot_e, 3),
        "e_core_pct": round(100.0 * tot_e / max(1e-9, tot_p + tot_e), 1),
        "n_fwd_total": len(all_fwd_ms),
        "fwd_p50_ms": round(pct(all_fwd_ms, 50), 2) if all_fwd_ms else None,
        "fwd_max_ms": round(max(all_fwd_ms), 2) if all_fwd_ms else None,
        "procs_running_in_mean": round(float(np.mean(pr_in)), 2) if pr_in else None,
        "procs_running_out_mean": round(float(np.mean(pr_out)), 2) if pr_out else None,
        "gpu_sm_in_mean": round(float(np.mean(gpu_in)), 1) if gpu_in else None,
        "gpu_sm_out_mean": round(float(np.mean(gpu_out)), 1) if gpu_out else None,
        "per_call": per_call,
    }
