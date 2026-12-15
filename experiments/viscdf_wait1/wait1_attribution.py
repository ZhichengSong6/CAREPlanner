#!/usr/bin/env python3
"""WAIT-1: Offline REPAIR & stationary-wait attribution across VIS-1 video windows (W0/W1)
and all 174 Round 39 formal windows of F3a', F0L, and Cand-AV-R (W2/W4).

All outputs are strictly read-only on frozen builds / Round 39 data and labeled
"揭盲后探索性 (post_unblinding_exploratory)".
"""
import concurrent.futures
import csv
import io
import json
import math
import re
import time
import zipfile
from pathlib import Path
import numpy as np

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT39 = STUDY / 'viscdf_round39'
OUT_VIS1 = STUDY / 'viscdf_vis1'
OUT_WAIT1 = STUDY / 'viscdf_wait1'

ARMS = ('F3ap', 'F0L', 'Cand-AV-R')
DT = 0.01  # 10 ms grid
STILL_VEL_RAD_S = 0.01
STILL_MIN_DUR_S = 0.30

# Mode codes
M_NORMAL = 0
M_REPAIR = 1
M_PROBE = 2
MODE_NAMES = {M_NORMAL: 'NORMAL', M_REPAIR: 'REPAIR', M_PROBE: 'PROBE_NORMAL'}

# Category codes (strictly mutually exclusive -> sum == exact segment duration)
# a = a_viscdf + a_scp
C_A_VIS = 0
C_A_SCP = 1
C_B = 2
C_C = 3
C_D = 4
C_E = 5
C_F = 6
C_G = 7
CAT_KEYS = ('a_viscdf', 'a_scp', 'b', 'c', 'd', 'e', 'f', 'g')


def _read_native_member(zf_pw, zf_noz, name: str):
    if zf_pw is not None:
        m = f'native/{name}'
        if m in zf_pw.namelist():
            return zf_pw.read(m).decode('utf-8', errors='replace').splitlines()
    if zf_noz is not None:
        m = f'run/{name}'
        if m in zf_noz.namelist():
            return zf_noz.read(m).decode('utf-8', errors='replace').splitlines()
    return []


def _parse_raw_candidate_endpoints(lines):
    """Parse raw_candidate_trajectory.csv -> list of (stamp_ns, q_end[7])."""
    if len(lines) < 2:
        return []
    reader = csv.reader(io.StringIO('\n'.join(lines)))
    hdr = next(reader, None)
    if not hdr:
        return []
    pt_cols = {}
    for idx, col in enumerate(hdr):
        m = re.match(r'^field\.points(\d+)\.positions(\d+)$', col)
        if m:
            pt_cols.setdefault(int(m.group(1)), {})[int(m.group(2))] = idx
    ks = sorted(k for k, d in pt_cols.items() if len(d) == 7)
    if not ks:
        return []
    out = []
    for row in reader:
        if not row:
            continue
        try:
            tns = int(row[0])
        except Exception:
            continue
        q_last = None
        for k in reversed(ks):
            cols = pt_cols[k]
            if all(cols[j] < len(row) and row[cols[j]] != '' for j in range(7)):
                q_last = np.array([float(row[cols[j]]) for j in range(7)], dtype=np.float64)
                break
        if q_last is not None:
            out.append((tns, q_last))
    return out


def analyze_single_window(item):
    tag, arm, sc, rep, stratum = item
    wdir = OUT39 / 'windows' / tag
    res = json.loads((wdir / 'result.json').read_text())
    arm_ns = int(res['clock']['arm_clock_ns'])
    reached = bool(res.get('reached', False))
    arr_s = res.get('arrival_sim_s')
    contacts = int(res.get('moving_contact_frames', 0) or 0)

    zpath = OUT39 / 'paper_windows/round39' / f'{tag}.zip'
    noz = wdir / 'native_original.zip'
    zf_pw = zipfile.ZipFile(zpath) if zpath.is_file() else None
    zf_noz = zipfile.ZipFile(noz) if (zf_pw is None and noz.is_file()) else None

    try:
        # 1. Load physical_distances.npz
        if zf_pw is not None and 'window/physical_distances.npz' in zf_pw.namelist():
            with np.load(io.BytesIO(zf_pw.read('window/physical_distances.npz'))) as npz:
                t_pd = np.array(npz['t_ns'], dtype=np.int64)
                dq_pd = np.array(npz['dq'], dtype=np.float64)
        else:
            with np.load(wdir / 'physical_distances.npz') as npz:
                t_pd = np.array(npz['t_ns'], dtype=np.int64)
                dq_pd = np.array(npz['dq'], dtype=np.float64)

        # Active window horizon: [arm_ns, arrival] if reached else [arm_ns, end_of_window]
        if reached and arr_s is not None:
            end_ns = min(int(t_pd[-1]), arm_ns + int(round(float(arr_s) * 1e9)))
        else:
            end_ns = min(int(t_pd[-1]), arm_ns + 60_000_000_000)
        dur_s = max(DT, (end_ns - arm_ns) / 1e9)
        n_ticks = int(math.floor(dur_s / DT))
        if n_ticks < 1:
            n_ticks = 1
        grid_t = np.arange(n_ticks, dtype=np.float64) * DT  # tick i covers [i*DT, (i+1)*DT)
        grid_ns = arm_ns + np.round((grid_t + 0.5 * DT) * 1e9).astype(np.int64)

        # Exact max|dq| per 10 ms tick (use max over bin so brief motions aren't mislabeled still)
        idx_l = np.searchsorted(t_pd, arm_ns + np.round(grid_t * 1e9).astype(np.int64), 'left')
        idx_r = np.searchsorted(t_pd, arm_ns + np.round((grid_t + DT) * 1e9).astype(np.int64), 'right')
        dq_abs_max_pd = np.max(np.abs(dq_pd), axis=1)
        dq_grid = np.empty(n_ticks, dtype=np.float64)
        for i in range(n_ticks):
            lo, hi = int(idx_l[i]), int(idx_r[i])
            if hi > lo:
                dq_grid[i] = float(dq_abs_max_pd[lo:hi].max())
            else:
                k = min(max(lo - 1, 0), len(dq_abs_max_pd) - 1)
                dq_grid[i] = float(dq_abs_max_pd[k])

        # Identify stationary segments: max|dq| < 0.01 rad/s sustained >= 0.30 s (30 ticks)
        still_raw = dq_grid < STILL_VEL_RAD_S
        ch = np.r_[0, np.flatnonzero(np.diff(still_raw)) + 1, n_ticks]
        still_mask = np.zeros(n_ticks, dtype=bool)
        still_segs = []
        min_ticks = int(round(STILL_MIN_DUR_S / DT))
        for a_i, b_i in zip(ch[:-1], ch[1:]):
            if still_raw[a_i] and (b_i - a_i) >= min_ticks:
                still_mask[a_i:b_i] = True
                still_segs.append((int(a_i), int(b_i)))

        # 2. Parse regime_summary.csv -> mode & reason per tick
        reg_lines = _read_native_member(zf_pw, zf_noz, 'regime_summary.csv')
        reg_t, reg_m, reg_r = [], [], []
        for ln in reg_lines[1:]:
            if ',' not in ln:
                continue
            ts_s, rest = ln.split(',', 1)
            try:
                ts = int(ts_s)
            except Exception:
                continue
            ms = re.search(r'state=([^\s,]+)', rest)
            mr = re.search(r'reason=([^\s,]+)', rest)
            st = ms.group(1) if ms else 'NORMAL'
            mcode = M_REPAIR if st == 'REPAIR' else (M_PROBE if st == 'PROBE_NORMAL' else M_NORMAL)
            reg_t.append(ts)
            reg_m.append(mcode)
            reg_r.append(mr.group(1) if mr else '')
        reg_t = np.array(reg_t, dtype=np.int64)
        reg_m = np.array(reg_m, dtype=np.int8)
        mode_grid = np.zeros(n_ticks, dtype=np.int8)
        reason_idx_grid = np.full(n_ticks, -1, dtype=np.int32)
        if len(reg_t) > 0:
            ri = np.searchsorted(reg_t, grid_ns, 'right') - 1
            valid_r = ri >= 0
            mode_grid[valid_r] = reg_m[ri[valid_r]]
            reason_idx_grid[valid_r] = ri[valid_r]

        # 3. Parse local_planner_summary.csv -> SCP solve intervals & events
        lp_lines = _read_native_member(zf_pw, zf_noz, 'local_planner_summary.csv')
        lp_events = []  # (ts_ns, event)
        for ln in lp_lines[1:]:
            if ',' not in ln:
                continue
            ts_s, rest = ln.split(',', 1)
            try:
                ts = int(ts_s)
            except Exception:
                continue
            me = re.search(r'event=([^\s,]+)', rest)
            if me:
                ev = me.group(1)
                if ev != 'goal_stop_heartbeat':
                    lp_events.append((ts, ev))

        # Build SCP active solve intervals [start_ns, end_ns]
        scp_intervals = []
        plan_start_ns_list = []
        cand_pub_ns_list = []
        cur_start = None
        last_active_ev = None
        for ts, ev in lp_events:
            if ev == 'plan_started':
                plan_start_ns_list.append(ts)
                if cur_start is not None and last_active_ev is not None:
                    scp_intervals.append((cur_start, min(ts, last_active_ev + 50_000_000)))
                cur_start = ts
                last_active_ev = ts
            elif ev in ('cdf_query_armed', 'cdf_batch_accepted', 'sparse_qp_started', 'scp_solved', 'p2_occ_nonlinear_recheck_requery'):
                if cur_start is None:
                    cur_start = ts
                last_active_ev = ts
            elif ev in ('candidate_published', 'scp_failed', 'p2_occ_nonlinear_recheck_exhausted_hold'):
                if ev == 'candidate_published':
                    cand_pub_ns_list.append(ts)
                if cur_start is not None:
                    scp_intervals.append((cur_start, max(ts, cur_start + 10_000_000)))
                    cur_start = None
                    last_active_ev = None
        if cur_start is not None and last_active_ev is not None:
            scp_intervals.append((cur_start, last_active_ev + 50_000_000))

        # 4. Parse viscdf_audit (queries, filters, selected) -> VisCDF viewpoint generation intervals
        q_ns = []
        sel_ns = []
        if zf_pw is not None:
            for nm in zf_pw.namelist():
                if 'viscdf_audit/queries_' in nm and nm.endswith('.jsonl'):
                    for ln in zf_pw.read(nm).decode('utf-8', errors='replace').splitlines():
                        if ln.strip():
                            q_ns.append(int(json.loads(ln)['ros_ns']))
                elif 'viscdf_audit/selected_' in nm and nm.endswith('.jsonl'):
                    for ln in zf_pw.read(nm).decode('utf-8', errors='replace').splitlines():
                        if ln.strip():
                            sel_ns.append(int(json.loads(ln)['ros_ns']))
        else:
            vdir = wdir / 'viscdf_audit'
            if vdir.is_dir():
                for fp in sorted(vdir.glob('queries_*.jsonl')):
                    for ln in fp.read_text().splitlines():
                        if ln.strip():
                            q_ns.append(int(json.loads(ln)['ros_ns']))
                for fp in sorted(vdir.glob('selected_*.jsonl')):
                    for ln in fp.read_text().splitlines():
                        if ln.strip():
                            sel_ns.append(int(json.loads(ln)['ros_ns']))
        q_ns.sort()
        sel_ns.sort()
        q_ns_arr = np.array(q_ns, dtype=np.int64)
        sel_ns_arr = np.array(sel_ns, dtype=np.int64)

        # 5. Parse waypoint_summary.csv -> active / ready state
        wp_lines = _read_native_member(zf_pw, zf_noz, 'waypoint_summary.csv')
        wp_t, wp_active, wp_ready = [], [], []
        for ln in wp_lines[1:]:
            if ',' not in ln:
                continue
            ts_s, rest = ln.split(',', 1)
            try:
                ts = int(ts_s)
            except Exception:
                continue
            ma = re.search(r'\bactive=(\d)', rest)
            mr = re.search(r'\bready=(\d)', rest)
            wp_t.append(ts)
            wp_active.append(int(ma.group(1)) if ma else 0)
            wp_ready.append(int(mr.group(1)) if mr else 0)
        wp_t = np.array(wp_t, dtype=np.int64)
        wp_active = np.array(wp_active, dtype=np.int8)
        wp_ready = np.array(wp_ready, dtype=np.int8)

        # 6. Parse visibility_acquisition_summary.csv & complete
        va_lines = _read_native_member(zf_pw, zf_noz, 'visibility_acquisition_summary.csv')
        va_t, va_started, va_comp, va_rem, va_qdist = [], [], [], [], []
        for ln in va_lines[1:]:
            if ',' not in ln:
                continue
            ts_s, rest = ln.split(',', 1)
            try:
                ts = int(ts_s)
            except Exception:
                continue
            ms = re.search(r'\bstarted=(\d)', rest)
            mc = re.search(r'\bcomplete=(\d)', rest)
            mr = re.search(r'\bremaining_obligation_count=(\d+)', rest)
            mq = re.search(r'\bactive_q_distance_inf=([^\s,]+)', rest)
            try:
                qd = float(mq.group(1)) if mq else float('nan')
            except Exception:
                qd = float('nan')
            va_t.append(ts)
            va_started.append(int(ms.group(1)) if ms else 0)
            va_comp.append(int(mc.group(1)) if mc else 0)
            va_rem.append(int(mr.group(1)) if mr else 0)
            va_qdist.append(qd)
        va_t = np.array(va_t, dtype=np.int64)
        va_started = np.array(va_started, dtype=np.int8)
        va_comp = np.array(va_comp, dtype=np.int8)
        va_rem = np.array(va_rem, dtype=np.int32)
        va_qdist = np.array(va_qdist, dtype=np.float64)

        # 7. Parse verification_outcome.csv & raw_candidate_trajectory.csv
        vo_lines = _read_native_member(zf_pw, zf_noz, 'verification_outcome.csv')
        vo_events = []  # (ts_ns, result, committed, view, gate)
        for ln in vo_lines[1:]:
            if ',' not in ln:
                continue
            ts_s, rest = ln.split(',', 1)
            try:
                ts = int(ts_s)
            except Exception:
                continue
            mr = re.search(r'\bresult=([^\s,]+)', rest)
            mc = re.search(r'\bcommitted=(\d)', rest)
            mv = re.search(r'\bverification_view=([^\s,]+)', rest)
            mg = re.search(r'\bsafety_gate=([^\s,]+)', rest)
            vo_events.append((
                ts,
                mr.group(1) if mr else '',
                int(mc.group(1)) if mc else 0,
                mv.group(1) if mv else '',
                mg.group(1) if mg else '',
            ))

        raw_cands = _parse_raw_candidate_endpoints(_read_native_member(zf_pw, zf_noz, 'raw_candidate_trajectory.csv'))
        raw_t = np.array([x[0] for x in raw_cands], dtype=np.int64) if raw_cands else np.zeros(0, dtype=np.int64)

        # 8. Parse commit_summary.csv & tracker_summary.csv & e3_summary.csv
        cm_lines = _read_native_member(zf_pw, zf_noz, 'commit_summary.csv')
        cm_t, cm_src = [], []
        for ln in cm_lines[1:]:
            if ',' not in ln:
                continue
            ts_s, rest = ln.split(',', 1)
            try:
                ts = int(ts_s)
            except Exception:
                continue
            ms = re.search(r'\bsource=([^\s,]+)', rest)
            cm_t.append(ts)
            cm_src.append(ms.group(1) if ms else '')
        cm_t = np.array(cm_t, dtype=np.int64)

        tr_lines = _read_native_member(zf_pw, zf_noz, 'tracker_summary.csv')
        tr_t, tr_st = [], []
        for ln in tr_lines[1:]:
            if ',' not in ln:
                continue
            ts_s, rest = ln.split(',', 1)
            try:
                ts = int(ts_s)
            except Exception:
                continue
            ms = re.search(r'\bexecution_state=([^\s,]+)', rest)
            tr_t.append(ts)
            tr_st.append(ms.group(1) if ms else '')
        tr_t = np.array(tr_t, dtype=np.int64)

        e3_lines = _read_native_member(zf_pw, zf_noz, 'e3_summary.csv')
        e3_t, e3_pkt, e3_free = [], [], []
        for ln in e3_lines[1:]:
            if ',' not in ln:
                continue
            ts_s, rest = ln.split(',', 1)
            try:
                ts = int(ts_s)
            except Exception:
                continue
            mp = re.search(r'\bray_packet_count=(\d+)', rest)
            mf = re.search(r'\bknown_free=(\d+)', rest)
            e3_t.append(ts)
            e3_pkt.append(int(mp.group(1)) if mp else 0)
            e3_free.append(int(mf.group(1)) if mf else 0)
        e3_t = np.array(e3_t, dtype=np.int64)
        e3_pkt = np.array(e3_pkt, dtype=np.int64)
        e3_free = np.array(e3_free, dtype=np.int64)

        # ---- Build boolean interval masks on the 10 ms grid ----
        # Mask: a_scp (active SCP/QP solve)
        m_scp = np.zeros(n_ticks, dtype=bool)
        for s_ns, e_ns in scp_intervals:
            i0 = max(0, int(np.searchsorted(grid_ns, s_ns, 'left')))
            i1 = min(n_ticks, int(np.searchsorted(grid_ns, e_ns, 'right')))
            if i1 > i0:
                m_scp[i0:i1] = True

        # Mask: b (candidate rejected -> retry cycle)
        # For each unsafe/timeout VO event, mark from its matching plan_started (within 1.5s before)
        # until next plan_started or safe commit (capped at 1.0s after rejection)
        m_rej = np.zeros(n_ticks, dtype=bool)
        plan_starts_arr = np.array(plan_start_ns_list, dtype=np.int64)
        unsafe_vos = [v for v in vo_events if v[1] != 'safe']
        for ts_vo, _, _, _, _ in unsafe_vos:
            # Find preceding plan_started within 1.5s
            j_ps = int(np.searchsorted(plan_starts_arr, ts_vo, 'right')) - 1
            s_ns = int(plan_starts_arr[j_ps]) if (j_ps >= 0 and ts_vo - int(plan_starts_arr[j_ps]) <= 1_500_000_000) else (ts_vo - 150_000_000)
            # Find next plan_started after ts_vo (within 1.0s)
            j_nx = int(np.searchsorted(plan_starts_arr, ts_vo, 'right'))
            e_ns = int(plan_starts_arr[j_nx]) if (j_nx < len(plan_starts_arr) and int(plan_starts_arr[j_nx]) - ts_vo <= 1_000_000_000) else (ts_vo + 250_000_000)
            i0 = max(0, int(np.searchsorted(grid_ns, s_ns, 'left')))
            i1 = min(n_ticks, int(np.searchsorted(grid_ns, e_ns, 'right')))
            if i1 > i0:
                m_rej[i0:i1] = True

        # Mask: a_viscdf (waiting for VisCDF viewpoint generation / filtering)
        # Specifically when in REPAIR and waypoint is NOT yet active/ready (wp_active==0 or wp_ready==0)
        # OR within an active VisCDF query burst (queries separated by <= 2.5s before selection/ready)
        m_viscdf = np.zeros(n_ticks, dtype=bool)
        if len(q_ns_arr) > 0:
            # Group queries with gap <= 2.5s into active search episodes
            q_in = q_ns_arr[(q_ns_arr >= arm_ns - 2_000_000_000) & (q_ns_arr <= end_ns + 500_000_000)]
            if len(q_in) > 0:
                ep_s = int(q_in[0])
                ep_e = int(q_in[0])
                vis_eps = []
                for x in q_in[1:]:
                    if int(x) - ep_e <= 2_500_000_000:
                        ep_e = int(x)
                    else:
                        vis_eps.append((ep_s, ep_e + 100_000_000))
                        ep_s = int(x)
                        ep_e = int(x)
                vis_eps.append((ep_s, ep_e + 100_000_000))
                for s_ns, e_ns in vis_eps:
                    i0 = max(0, int(np.searchsorted(grid_ns, s_ns, 'left')))
                    i1 = min(n_ticks, int(np.searchsorted(grid_ns, e_ns, 'right')))
                    if i1 > i0:
                        m_viscdf[i0:i1] = True

        # Also check wp_active / wp_ready, va_rem / va_comp / va_qdist, tracker_state, commit_source per tick
        wp_act_g = np.zeros(n_ticks, dtype=np.int8)
        wp_rdy_g = np.zeros(n_ticks, dtype=np.int8)
        if len(wp_t) > 0:
            wi = np.searchsorted(wp_t, grid_ns, 'right') - 1
            vw = wi >= 0
            wp_act_g[vw] = wp_active[wi[vw]]
            wp_rdy_g[vw] = wp_ready[wi[vw]]

        va_comp_g = np.zeros(n_ticks, dtype=np.int8)
        va_rem_g = np.zeros(n_ticks, dtype=np.int32)
        va_qd_g = np.full(n_ticks, np.nan, dtype=np.float64)
        if len(va_t) > 0:
            vi = np.searchsorted(va_t, grid_ns, 'right') - 1
            vv = vi >= 0
            va_comp_g[vv] = va_comp[vi[vv]]
            va_rem_g[vv] = va_rem[vi[vv]]
            va_qd_g[vv] = va_qdist[vi[vv]]

        tr_idx_g = np.full(n_ticks, -1, dtype=np.int32)
        if len(tr_t) > 0:
            ti = np.searchsorted(tr_t, grid_ns, 'right') - 1
            tr_idx_g[ti >= 0] = ti[ti >= 0]

        cm_idx_g = np.full(n_ticks, -1, dtype=np.int32)
        if len(cm_t) > 0:
            ci = np.searchsorted(cm_t, grid_ns, 'right') - 1
            cm_idx_g[ci >= 0] = ci[ci >= 0]

        # Track last safe commit & last EXECUTING timestamp for brake/hold tail (e)
        safe_commit_ns = np.array([v[0] for v in vo_events if v[1] == 'safe' and v[2] == 1], dtype=np.int64)
        last_exec_t = -1e9
        exec_mask = np.zeros(n_ticks, dtype=bool)
        stop_mask = np.zeros(n_ticks, dtype=bool)
        stopped_hold_mask = np.zeros(n_ticks, dtype=bool)
        for i in range(n_ticks):
            ti = int(tr_idx_g[i])
            if ti >= 0:
                st = tr_st[ti]
                if st == 'EXECUTING':
                    exec_mask[i] = True
                elif st in ('STOPPING', 'BRAKING'):
                    stop_mask[i] = True
                elif st == 'STOPPED_HOLD':
                    stopped_hold_mask[i] = True

        # Find visibility_acquisition completion transition times (0 -> 1)
        acq_comp_ts = []
        for k in range(1, len(va_comp)):
            if va_comp[k - 1] == 0 and va_comp[k] == 1:
                acq_comp_ts.append(int(va_t[k]))
        acq_comp_arr = np.array(acq_comp_ts, dtype=np.int64)

        # Find waiting_visibility_obligation & waiting_fresh_normal_task_reference timestamps
        wait_vis_ob_ts = np.array([ts for ts, ev in lp_events if ev == 'waiting_visibility_obligation'], dtype=np.int64)
        wait_fresh_ts = np.array([ts for ts, ev in lp_events if ev == 'waiting_fresh_normal_task_reference'], dtype=np.int64)
        recheck_exh_ts = np.array([ts for ts, ev in lp_events if ev in ('p2_occ_nonlinear_recheck_exhausted_hold', 'scp_failed')], dtype=np.int64)

        # ---- Classify EVERY stationary tick into a_viscdf / a_scp / b / c / d / e / f / g ----
        cat_grid = np.full(n_ticks, -1, dtype=np.int8)
        for a_i, b_i in still_segs:
            # Check if we just exited motion (EXECUTING) right before a_i
            just_moved_i = a_i
            had_repair_move_before = False
            for i in range(a_i, b_i):
                tns = int(grid_ns[i])
                mc = int(mode_grid[i])
                r_str = reg_r[int(reason_idx_grid[i])] if reason_idx_grid[i] >= 0 else ''
                c_str = cm_src[int(cm_idx_g[i])] if cm_idx_g[i] >= 0 else ''
                t_since_seg_start = (i - a_i) * DT

                # Has there been a recent safe commit in REPAIR before this tick?
                if mc == M_REPAIR and len(safe_commit_ns) > 0:
                    j_sc = int(np.searchsorted(safe_commit_ns, tns, 'right')) - 1
                    if j_sc >= 0 and (tns - int(safe_commit_ns[j_sc])) <= 2_500_000_000:
                        had_repair_move_before = True

                # Check if recently saw waiting_visibility_obligation (within 2.0s)
                near_wait_ob = False
                if len(wait_vis_ob_ts) > 0:
                    jw = int(np.searchsorted(wait_vis_ob_ts, tns, 'right')) - 1
                    if jw >= 0 and (tns - int(wait_vis_ob_ts[jw])) <= 2_000_000_000:
                        near_wait_ob = True
                    elif jw + 1 < len(wait_vis_ob_ts) and (int(wait_vis_ob_ts[jw + 1]) - tns) <= 2_000_000_000:
                        near_wait_ob = True

                # Check if recently saw acquisition completion (within 1.5s)
                post_acq_handshake = False
                if len(acq_comp_arr) > 0:
                    ja = int(np.searchsorted(acq_comp_arr, tns, 'right')) - 1
                    if ja >= 0 and (tns - int(acq_comp_arr[ja])) <= 1_500_000_000:
                        # Until next safe commit after acq_comp
                        j_sc2 = int(np.searchsorted(safe_commit_ns, int(acq_comp_arr[ja]), 'right'))
                        next_c = int(safe_commit_ns[j_sc2]) if j_sc2 < len(safe_commit_ns) else (int(acq_comp_arr[ja]) + 1_500_000_000)
                        if tns <= next_c + 100_000_000:
                            post_acq_handshake = True

                # Check if in brake+hold tail right at start of still segment (<=0.35s) or STOPPING
                in_brake_tail = bool(stop_mask[i]) or (
                    t_since_seg_start <= 0.30 and a_i > 0 and (exec_mask[a_i - 1] or dq_grid[a_i - 1] >= STILL_VEL_RAD_S)
                    and not m_scp[i] and not m_rej[i]
                )

                # Mutually exclusive priority assignment:
                # 1. Active VisCDF viewpoint search/generation when waiting for viewpoint (a_viscdf)
                if mc == M_REPAIR and (wp_act_g[i] == 0 or wp_rdy_g[i] == 0) and (m_viscdf[i] or near_wait_ob):
                    cat_grid[i] = C_A_VIS
                # 2. Candidate rejection & retry cycle (b)
                elif m_rej[i]:
                    cat_grid[i] = C_B
                # 3. Active SCP / QP solve (a_scp)
                elif m_scp[i]:
                    cat_grid[i] = C_A_SCP
                # 4. At viewpoint waiting for visibility acquisition completion (c)
                elif mc == M_REPAIR and va_rem_g[i] > 0 and va_comp_g[i] == 0 and wp_act_g[i] == 1 and (
                    (np.isfinite(va_qd_g[i]) and va_qd_g[i] <= 0.25) or had_repair_move_before
                ):
                    cat_grid[i] = C_C
                # 5. Handshake: post-acquisition -> PROBE_NORMAL -> commit, or commit/preflight/mismatch/pulse (d)
                elif (
                    mc == M_PROBE
                    or post_acq_handshake
                    or 'probe' in r_str.lower()
                    or 'pending' in r_str.lower()
                    or 'mismatch' in c_str.lower()
                    or 'preflight' in c_str.lower()
                    or 'immediate_safety_dispatch' in c_str.lower()
                    or 'sent_to_exact_vbc' in c_str.lower()
                    or (mc == M_REPAIR and wp_act_g[i] == 0 and len(sel_ns_arr) > 0 and
                        any(0 <= (tns - int(s)) <= 1_500_000_000 for s in sel_ns_arr))
                ):
                    cat_grid[i] = C_D
                # 6. Braking + hold tail (e)
                elif in_brake_tail:
                    cat_grid[i] = C_E
                # 7. Active VisCDF query outside REPAIR/ready (still a_viscdf)
                elif m_viscdf[i]:
                    cat_grid[i] = C_A_VIS
                # 8. No-progress hold / exhausted / stopped_hold / idle wait in NORMAL or REPAIR (f)
                elif (
                    stopped_hold_mask[i]
                    or 'unsafe' in r_str.lower()
                    or 'occupied' in r_str.lower()
                    or 'not_ready' in r_str.lower()
                    or 'rejected' in c_str.lower()
                    or (mc == M_REPAIR and (wp_act_g[i] == 0 or va_rem_g[i] > 0))
                    or (len(recheck_exh_ts) > 0 and np.any((tns >= recheck_exh_ts) & (tns - recheck_exh_ts <= 5_000_000_000)))
                    or (len(wait_fresh_ts) > 0 and np.any((tns >= wait_fresh_ts) & (tns - wait_fresh_ts <= 1_000_000_000)))
                ):
                    cat_grid[i] = C_F
                # 9. Unattributed residual (g)
                else:
                    cat_grid[i] = C_G

        # ---- Build per-segment detailed table (needed for W1) ----
        seg_details = []
        for a_i, b_i in still_segs:
            t0_s = round(a_i * DT, 2)
            t1_s = round(b_i * DT, 2)
            slen = round((b_i - a_i) * DT, 2)
            ns0 = arm_ns + int(round(a_i * DT * 1e9))
            ns1 = arm_ns + int(round(b_i * DT * 1e9))

            # Dominant mode(s)
            m_counts = {MODE_NAMES[m]: int(np.sum(mode_grid[a_i:b_i] == m)) for m in (M_NORMAL, M_REPAIR, M_PROBE)}
            modes_present = [k for k, v in m_counts.items() if v > 0]
            dom_mode = max(m_counts.items(), key=lambda x: x[1])[0]

            # Exact category durations summing to slen
            cats = {CAT_KEYS[c]: round(int(np.sum(cat_grid[a_i:b_i] == c)) * DT, 3) for c in range(8)}
            cats['a'] = round(cats['a_viscdf'] + cats['a_scp'], 3)
            assert abs(sum(cats[k] for k in ('a', 'b', 'c', 'd', 'e', 'f', 'g')) - slen) < 1e-3

            # Rejections & duplicates inside segment
            seg_unsafe = [v for v in unsafe_vos if ns0 <= v[0] <= ns1]
            dup_cnt = 0
            prev_q = None
            for v in seg_unsafe:
                if len(raw_t) > 0:
                    j_rc = int(np.searchsorted(raw_t, v[0], 'right')) - 1
                    if j_rc >= 0 and (v[0] - int(raw_t[j_rc])) <= 1_000_000_000:
                        q_end = raw_cands[j_rc][1]
                        if prev_q is not None and float(np.max(np.abs(q_end - prev_q))) <= 0.01:
                            dup_cnt += 1
                        prev_q = q_end

            # Map updates & FREE delta during c ticks inside segment
            c_ticks = np.flatnonzero(cat_grid[a_i:b_i] == C_C)
            c_map_updates = 0
            c_free_delta = 0
            if len(c_ticks) > 0 and len(e3_t) > 0:
                c_ns0 = int(grid_ns[a_i + int(c_ticks[0])])
                c_ns1 = int(grid_ns[a_i + int(c_ticks[-1])])
                j0 = max(0, int(np.searchsorted(e3_t, c_ns0, 'right')) - 1)
                j1 = max(0, int(np.searchsorted(e3_t, c_ns1, 'right')) - 1)
                c_map_updates = int(max(0, e3_pkt[j1] - e3_pkt[j0]))
                c_free_delta = int(max(0, e3_free[j1] - e3_free[j0]))

            # Ending event around b_i
            end_ev = 'window_end'
            if b_i < n_ticks:
                # Look for safe commit or motion resume within +/- 0.25s of ns1
                near_sc = [v for v in vo_events if v[1] == 'safe' and v[2] == 1 and abs(v[0] - ns1) <= 300_000_000]
                if near_sc:
                    end_ev = f'commit({near_sc[-1][3]})'
                elif len(acq_comp_arr) > 0 and np.any(np.abs(acq_comp_arr - ns1) <= 300_000_000):
                    end_ev = 'vis_acq_complete'
                else:
                    end_ev = 'motion_resume'
            elif reached:
                end_ev = 'goal_reached'
            elif contacts > 0 and stopped_hold_mask[b_i - 1]:
                end_ev = 'contact_stop_end'

            seg_details.append(dict(
                t0_s=t0_s, t1_s=t1_s, dur_s=slen,
                sim_t0_s=round((arm_ns / 1e9) + t0_s, 2),
                sim_t1_s=round((arm_ns / 1e9) + t1_s, 2),
                dom_mode=dom_mode,
                modes=modes_present,
                end_event=end_ev,
                cats=cats,
                reject_count=len(seg_unsafe),
                duplicate_reject_count=dup_cnt,
                c_map_updates=c_map_updates,
                c_free_delta=c_free_delta,
            ))

        # ---- Window-level totals ----
        total_s = round(n_ticks * DT, 3)
        still_s = round(int(np.sum(still_mask)) * DT, 3)
        motion_s = round(total_s - still_s, 3)

        by_mode = {}
        for m, mname in MODE_NAMES.items():
            mm = (mode_grid == m)
            tot_m = round(int(np.sum(mm)) * DT, 3)
            st_m = round(int(np.sum(mm & still_mask)) * DT, 3)
            mo_m = round(tot_m - st_m, 3)
            by_mode[mname] = dict(total_s=tot_m, motion_s=mo_m, still_s=st_m)

        cat_totals = {CAT_KEYS[c]: round(int(np.sum(cat_grid == c)) * DT, 3) for c in range(8)}
        cat_totals['a'] = round(cat_totals['a_viscdf'] + cat_totals['a_scp'], 3)

        # ---- REPAIR episodes (contiguous mode == REPAIR segments) ----
        is_rep = (mode_grid == M_REPAIR)
        rch = np.r_[0, np.flatnonzero(np.diff(is_rep)) + 1, n_ticks]
        repair_episodes = []
        cand_pub_arr = np.array(cand_pub_ns_list, dtype=np.int64)
        for a_i, b_i in zip(rch[:-1], rch[1:]):
            if is_rep[a_i]:
                ns0 = arm_ns + int(round(a_i * DT * 1e9))
                ns1 = arm_ns + int(round(b_i * DT * 1e9))
                ep_dur = round((b_i - a_i) * DT, 3)
                ep_plans = int(np.sum((plan_starts_arr >= ns0) & (plan_starts_arr <= ns1)))
                ep_cands = int(np.sum((cand_pub_arr >= ns0) & (cand_pub_arr <= ns1)))
                ep_still = round(int(np.sum(still_mask[a_i:b_i])) * DT, 3)
                repair_episodes.append(dict(dur_s=ep_dur, still_s=ep_still, candidates=ep_cands, plans=ep_plans))

        return dict(
            tag=tag, arm=arm, scene=sc, repeat=rep, stratum=stratum,
            reached=reached, arrival_sim_s=arr_s, contacts=contacts,
            rtf_median=res.get('RTF_median'), rtf_min=res.get('RTF_min'),
            total_s=total_s, motion_s=motion_s, still_s=still_s,
            by_mode=by_mode,
            still_cats=cat_totals,
            n_still_segs=len(seg_details),
            still_segs=seg_details,
            repair_episodes=repair_episodes,
        )
    finally:
        if zf_pw is not None:
            zf_pw.close()
        if zf_noz is not None:
            zf_noz.close()


def _stats(vals):
    if not vals:
        return dict(n=0, median=0.0, mean=0.0, p95=0.0, max=0.0)
    a = np.asarray(vals, dtype=np.float64)
    return dict(
        n=len(vals),
        median=round(float(np.median(a)), 3),
        mean=round(float(np.mean(a)), 3),
        p95=round(float(np.percentile(a, 95)), 3),
        max=round(float(np.max(a)), 3),
    )


def summarize_group(wins):
    tot_still = sum(w['still_s'] for w in wins)
    cat_sum = {k: round(sum(w['still_cats'][k] for w in wins), 3) for k in ('a', 'a_viscdf', 'a_scp', 'b', 'c', 'd', 'e', 'f', 'g')}
    cat_pct = {k: round(100.0 * cat_sum[k] / tot_still, 2) if tot_still > 0 else 0.0 for k in cat_sum}
    reps = [ep for w in wins for ep in w['repair_episodes']]
    return dict(
        n_windows=len(wins),
        total_s=_stats([w['total_s'] for w in wins]),
        motion_s=_stats([w['motion_s'] for w in wins]),
        still_s=_stats([w['still_s'] for w in wins]),
        mode_still_s={m: _stats([w['by_mode'][m]['still_s'] for w in wins]) for m in ('NORMAL', 'REPAIR', 'PROBE_NORMAL')},
        mode_motion_s={m: _stats([w['by_mode'][m]['motion_s'] for w in wins]) for m in ('NORMAL', 'REPAIR', 'PROBE_NORMAL')},
        still_cat_sum_s=cat_sum,
        still_cat_pct=cat_pct,
        repair_episodes_total=len(reps),
        repair_ep_dur_s=_stats([e['dur_s'] for e in reps]),
        repair_ep_cands=_stats([e['candidates'] for e in reps]),
        repair_ep_plans=_stats([e['plans'] for e in reps]),
    )


def _demo_still_summary(bundle_key: str):
    """Extract stationary segments directly from a VIS-1 demo bundle (.npz) for W1 video-time reference."""
    bdir = OUT_VIS1 / 'V1/bundles'
    meta = json.loads((bdir / f'{bundle_key}.json').read_text())
    with np.load(bdir / f'{bundle_key}.npz') as npz:
        t_s = np.array(npz['t_rel_s'], dtype=np.float64)
        dq = np.array(npz['dq_max_30'], dtype=np.float64)
        st = np.array(npz['states_30'], dtype=np.int32)
    still = dq < STILL_VEL_RAD_S
    ch = np.r_[0, np.flatnonzero(np.diff(still)) + 1, len(still)]
    segs = []
    st_map = {0: 'MOTION', 1: 'WAIT', 2: 'VIEW', 3: 'REPAIR', 4: 'REACHED'}
    for a, b in zip(ch[:-1], ch[1:]):
        if still[a] and (t_s[b - 1] - t_s[a]) >= STILL_MIN_DUR_S:
            # Skip post-arrival hold
            if meta.get('reached') and meta.get('arrival_sim_s') is not None and t_s[a] >= float(meta['arrival_sim_s']):
                continue
            dom = st_map.get(int(np.bincount(st[a:b]).argmax()), '?')
            segs.append(dict(t0_s=round(float(t_s[a]), 2), t1_s=round(float(t_s[b - 1]), 2),
                             dur_s=round(float(t_s[b - 1] - t_s[a]), 2), dom_state=dom))
    return dict(key=bundle_key, tag=meta['tag'], arm=meta['arm'], scene=meta['scene'],
                reached=meta['reached'], arrival_sim_s=meta['arrival_sim_s'],
                n_segs=len(segs), total_still_s=round(sum(s['dur_s'] for s in segs), 2), segs=segs)


def main():
    t0 = time.time()
    OUT_WAIT1.mkdir(parents=True, exist_ok=True)
    OUT_WAIT1.joinpath('DR').mkdir(exist_ok=True)

    # Collect all 174 Round 39 formal windows for F3ap, F0L, Cand-AV-R
    items = []
    for rep in (1, 2):
        reg = json.loads((OUT39 / f'windows/preregistration_TEST_R{rep}.json').read_text())
        for r in reg['rows']:
            if r['user_stack'] in ARMS:
                tag = f"c642{r['group']}{r['case']}e{r['repeat']}"
                items.append((tag, r['user_stack'], int(r['generated_scene_index']), rep, r['difficulty_stratum']))
    assert len(items) == 174, len(items)

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(analyze_single_window, items))
    by_tag = {w['tag']: w for w in results}

    # ---- W0: Video table, timebase, RTF, log inventory ----
    vis1_sum = json.loads((OUT_VIS1 / 'V2/all_videos_summary.json').read_text())
    # Compute RTF for demo reruns from host_census / supervisor_heartbeat if result.json had None
    def get_demo_rtf(tag):
        res = json.loads((OUT_VIS1 / 'V1/sim_out/windows' / tag / 'result.json').read_text())
        if res.get('RTF_median') is not None:
            return dict(p50=round(float(res['RTF_median']), 3), min=round(float(res['RTF_min']), 3), source='result.json')
        hb = OUT_VIS1 / 'V1/sim_out/windows' / tag / 'supervisor_heartbeat.jsonl'
        if hb.is_file():
            rows = [json.loads(l) for l in hb.read_text().splitlines() if l.strip()]
            arm_ns = int(res['clock']['arm_clock_ns'])
            pts = [(int(r['ros_ns']), int(r['monotonic_ns'])) for r in rows if 'ros_ns' in r and 'monotonic_ns' in r and int(r['ros_ns']) >= arm_ns]
            rtfs = []
            for (r0, m0), (r1, m1) in zip(pts[:-1], pts[1:]):
                dm = (m1 - m0) / 1e9
                if dm >= 0.5:
                    rtfs.append(((r1 - r0) / 1e9) / dm)
            if rtfs:
                return dict(p50=round(float(np.median(rtfs)), 3), min=round(float(np.min(rtfs)), 3), source='supervisor_heartbeat')
        return dict(p50=None, min=None, source='unavailable')

    w0 = dict(
        analysis_status='揭盲后探索性 (post_unblinding_exploratory)',
        timebase='仿真时间 (simulation time: t_rel_s = (t_ns - arm_clock_ns)/1e9, 精确 30 fps 逐帧采样, 与墙钟 RTF 无关)',
        videos=[
            dict(video='Video 1', panels=[
                dict(side='Left', arm="F3a'", scene=27, rep='demo', tag='c642vis1f3ap27023e1', scored=False,
                     scored_counterpart='c642r39t1f3ap27023e1', rtf=get_demo_rtf('c642vis1f3ap27023e1'),
                     scored_rtf=dict(p50=round(by_tag['c642r39t1f3ap27023e1']['rtf_median'], 3), min=round(by_tag['c642r39t1f3ap27023e1']['rtf_min'], 3))),
                dict(side='Right', arm='F0L', scene=27, rep='demo', tag='c642vis1f0l27023e1', scored=False,
                     scored_counterpart='c642r39t1f0l27023e1', rtf=get_demo_rtf('c642vis1f0l27023e1'),
                     scored_rtf=dict(p50=round(by_tag['c642r39t1f0l27023e1']['rtf_median'], 3), min=round(by_tag['c642r39t1f0l27023e1']['rtf_min'], 3))),
            ]),
            dict(video='Video 2', panels=[
                dict(side='Left', arm="F3a'", scene=27, rep='demo', tag='c642vis1f3ap27023e1', scored=False,
                     scored_counterpart='c642r39t1f3ap27023e1', rtf=get_demo_rtf('c642vis1f3ap27023e1')),
                dict(side='Right', arm='Cand-AV-R', scene=27, rep=1, tag='c642r39t1cavr27023e1', scored=True,
                     rtf=dict(p50=round(by_tag['c642r39t1cavr27023e1']['rtf_median'], 3), min=round(by_tag['c642r39t1cavr27023e1']['rtf_min'], 3))),
            ]),
            dict(video='Video 3', panels=[
                dict(side='Single', arm="F3a'", scene=29, rep='demo', tag='c642vis1f3ap29028e1', scored=False,
                     scored_counterpart='c642r39t1f3ap29028e1', rtf=get_demo_rtf('c642vis1f3ap29028e1'),
                     scored_rtf=dict(p50=round(by_tag['c642r39t1f3ap29028e1']['rtf_median'], 3), min=round(by_tag['c642r39t1f3ap29028e1']['rtf_min'], 3))),
            ]),
            dict(video='Video 4', panels=[
                dict(side='Single', arm="F3a'", scene=34, rep=1, tag='c642r39t1f3ap34021e1', scored=True,
                     rtf=dict(p50=round(by_tag['c642r39t1f3ap34021e1']['rtf_median'], 3), min=round(by_tag['c642r39t1f3ap34021e1']['rtf_min'], 3))),
            ]),
        ],
        r39_log_availability=dict(
            mode_transitions='有 (native/regime_summary.csv)',
            plan_requests_and_returns='有 (native/local_planner_summary.csv + window/viscdf_audit/{queries,filters,selected}_*.jsonl)',
            candidate_rejections='有 (native/verification_outcome.csv + candidate_vbc_summary.csv + raw_candidate_trajectory.csv)',
            visibility_acquisition='有 (native/visibility_acquisition_summary.csv + visibility_acquisition_complete.csv)',
            commit_and_execution='有 (native/commit_summary.csv + committed_trajectory.csv + tracker_summary.csv + probe_single_flight_summary.csv)',
            joint_velocity='有 (window/physical_distances.npz dq, ~2000 Hz)',
            missing_items='第 39 轮计分窗 6 项均齐全（缺项: 无）；注：3 个 VIS-1 演示重跑窗在提取精简回放包后已按磁盘规则清理临时 native CSV，故 W1 对该 3 窗同时给出计分原窗全量 a–g 归因与演示窗静止段对照。',
        ),
    )

    # ---- W1: 4 video windows (5 distinct scored windows + 3 demo bundle cross-checks) ----
    w1_scored_tags = [
        'c642r39t1f3ap27023e1',
        'c642r39t1f0l27023e1',
        'c642r39t1cavr27023e1',
        'c642r39t1f3ap29028e1',
        'c642r39t1f3ap34021e1',
    ]
    w1 = dict(
        analysis_status='揭盲后探索性 (post_unblinding_exploratory)',
        scored_video_windows={t: by_tag[t] for t in w1_scored_tags},
        demo_bundle_still_crosscheck={
            k: _demo_still_summary(k) for k in ('sc27_f3ap_demo', 'sc27_f0l_demo', 'sc29_f3ap_demo')
        },
    )

    # ---- W2: Full 174-window summary ----
    w2 = dict(analysis_status='揭盲后探索性 (post_unblinding_exploratory)', by_arm={}, paired_F3ap_vs_F0L={})
    for arm in ARMS:
        aw = [w for w in results if w['arm'] == arm]
        aw_ok = [w for w in aw if w['reached']]
        aw_no = [w for w in aw if not w['reached']]
        w2['by_arm'][arm] = dict(
            all_58=summarize_group(aw),
            reached=summarize_group(aw_ok),
            failed=summarize_group(aw_no),
        )

    # Paired F3a' vs F0L across all 58 (scene, repeat) pairs + jointly-reached pairs
    f3_map = {(w['scene'], w['repeat']): w for w in results if w['arm'] == 'F3ap'}
    f0_map = {(w['scene'], w['repeat']): w for w in results if w['arm'] == 'F0L'}
    all_pairs = sorted(set(f3_map) & set(f0_map))
    both_ok = [p for p in all_pairs if f3_map[p]['reached'] and f0_map[p]['reached']]
    f3_win = [p for p in all_pairs if f3_map[p]['reached'] and not f0_map[p]['reached']]
    w2['paired_F3ap_vs_F0L'] = dict(
        all_58_pairs=dict(
            n=len(all_pairs),
            diff_still_s_F3ap_minus_F0L=_stats([f3_map[p]['still_s'] - f0_map[p]['still_s'] for p in all_pairs]),
            diff_repair_still_s=_stats([f3_map[p]['by_mode']['REPAIR']['still_s'] - f0_map[p]['by_mode']['REPAIR']['still_s'] for p in all_pairs]),
            F3ap_summary=summarize_group([f3_map[p] for p in all_pairs]),
            F0L_summary=summarize_group([f0_map[p] for p in all_pairs]),
        ),
        jointly_reached_pairs=dict(
            n=len(both_ok),
            diff_still_s_F3ap_minus_F0L=_stats([f3_map[p]['still_s'] - f0_map[p]['still_s'] for p in both_ok]),
            diff_motion_s_F3ap_minus_F0L=_stats([f3_map[p]['motion_s'] - f0_map[p]['motion_s'] for p in both_ok]),
            diff_repair_still_s=_stats([f3_map[p]['by_mode']['REPAIR']['still_s'] - f0_map[p]['by_mode']['REPAIR']['still_s'] for p in both_ok]),
            F3ap_summary=summarize_group([f3_map[p] for p in both_ok]),
            F0L_summary=summarize_group([f0_map[p] for p in both_ok]),
        ),
        F3ap_only_reached_pairs=dict(
            n=len(f3_win),
            F3ap_summary=summarize_group([f3_map[p] for p in f3_win]),
            F0L_summary=summarize_group([f0_map[p] for p in f3_win]),
        ),
    )

    # ---- W4: Counterfactual upper bounds on F3a' median window (pure arithmetic) ----
    f3_all = [w for w in results if w['arm'] == 'F3ap']
    f3_ok = [w for w in f3_all if w['reached']]

    def cf_calc(ws, label):
        ts = np.array([w['total_s'] for w in ws], dtype=np.float64)
        base_med = float(np.median(ts))
        out_c = dict(label=label, n=len(ws), baseline_median_s=round(base_med, 3), scenarios={})
        for name, fn in [
            ('d_plus_f_eq_0', lambda w: w['still_cats']['d'] + w['still_cats']['f']),
            ('a_eq_0', lambda w: w['still_cats']['a']),
            ('a_viscdf_eq_0', lambda w: w['still_cats']['a_viscdf']),
            ('a_scp_eq_0', lambda w: w['still_cats']['a_scp']),
            ('c_eq_0', lambda w: w['still_cats']['c']),
        ]:
            saved = np.array([fn(w) for w in ws], dtype=np.float64)
            new_ts = np.maximum(0.0, ts - saved)
            new_med = float(np.median(new_ts))
            delta_med = base_med - new_med
            out_c['scenarios'][name] = dict(
                counterfactual_median_s=round(new_med, 3),
                median_window_reduction_s=round(delta_med, 3),
                median_window_reduction_pct=round(100.0 * delta_med / base_med, 2) if base_med > 0 else 0.0,
                per_window_saved_median_s=round(float(np.median(saved)), 3),
                per_window_saved_mean_s=round(float(np.mean(saved)), 3),
                per_window_saved_p95_s=round(float(np.percentile(saved, 95)), 3),
            )
        return out_c

    w4 = dict(
        analysis_status='揭盲后探索性 (post_unblinding_exploratory)',
        F3ap_all_58=cf_calc(f3_all, "F3a' all 58 windows"),
        F3ap_reached_52=cf_calc(f3_ok, "F3a' reached 52 windows"),
    )

    # Save outputs
    (OUT_WAIT1 / 'W0_alignment.json').write_text(json.dumps(w0, indent=2, ensure_ascii=False) + '\n')
    (OUT_WAIT1 / 'W1_video_segments.json').write_text(json.dumps(w1, indent=2, ensure_ascii=False) + '\n')
    (OUT_WAIT1 / 'W2_full_174_summary.json').write_text(json.dumps(w2, indent=2, ensure_ascii=False) + '\n')
    (OUT_WAIT1 / 'W4_counterfactuals.json').write_text(json.dumps(w4, indent=2, ensure_ascii=False) + '\n')
    (OUT_WAIT1 / 'per_window_174.json').write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n')

    print(f'WAIT1_DONE elapsed={time.time() - t0:.2f}s windows={len(results)}')
    print('\n=== W2 QUICK SUMMARY ===')
    for arm in ARMS:
        s = w2['by_arm'][arm]['all_58']
        print(f"  {arm:10s} (all 58): mot med={s['motion_s']['median']:5.2f} mean={s['motion_s']['mean']:5.2f} | "
              f"still med={s['still_s']['median']:5.2f} mean={s['still_s']['mean']:5.2f} | "
              f"REPAIR_still med={s['mode_still_s']['REPAIR']['median']:5.2f} mean={s['mode_still_s']['REPAIR']['mean']:5.2f}")
        print(f"     still_pct: {s['still_cat_pct']}")
        print(f"     REPAIR eps={s['repair_episodes_total']}: dur p50/p95/max={s['repair_ep_dur_s']['median']}/{s['repair_ep_dur_s']['p95']}/{s['repair_ep_dur_s']['max']}s | "
              f"cands={s['repair_ep_cands']['median']}/{s['repair_ep_cands']['p95']}/{s['repair_ep_cands']['max']} | "
              f"plans={s['repair_ep_plans']['median']}/{s['repair_ep_plans']['p95']}/{s['repair_ep_plans']['max']}")
    print('\n=== W4 COUNTERFACTUALS ===')
    for k in ('F3ap_all_58', 'F3ap_reached_52'):
        c = w4[k]
        print(f"  {c['label']} (base med={c['baseline_median_s']}s):")
        for sn, sv in c['scenarios'].items():
            print(f"    {sn:15s}: new_med={sv['counterfactual_median_s']:5.2f}s (Δ=-{sv['median_window_reduction_s']:5.2f}s / -{sv['median_window_reduction_pct']:4.1f}%, per-win med={sv['per_window_saved_median_s']:5.2f}s mean={sv['per_window_saved_mean_s']:5.2f}s)")


if __name__ == '__main__':
    main()
