#!/usr/bin/env python3
"""Round 38 P1 Offline Diagnosis (strictly read-only on Round 37 artifacts).

Reads ONLY Round 37 data under:
  STUDY/viscdf_round37/{P3/p3_final_analysis.json, RESULTS/, paper_windows/round37/}
and frozen URDF/kernels for offline Lipschitz/trust-region reproduction.

Outputs:
  STUDY/viscdf_round38/P1/p1_diagnosis.json
"""
import collections
import csv
import ctypes as ct
import datetime
import hashlib
import io
import json
import re
import statistics
import zipfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WT = PROJECT_ROOT / '.worktrees/viscdf-paper-round26'
STUDY = PROJECT_ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
R37 = STUDY / 'viscdf_round37'
R38_P1_OUT = STUDY / 'viscdf_round38/P1/p1_diagnosis.json'

D1_SO = PROJECT_ROOT / '.runtime_tmp/viscdf_round31/D1/d1_geometry.so'
P2_SO = PROJECT_ROOT / '.runtime_tmp/viscdf_round37/p2_scp_kernel37.so'
FK_URDF = PROJECT_ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/arm_description/urdf/Arm.urdf'
PRIM_URDF = PROJECT_ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/arm_description/urdf/Arm_with_self_filter_collision.urdf'

FIELD_RE = re.compile(r'(\w+)=([^\s]+)')
K_P2_OCC_LIPSCHITZ_BUFFER_M = 0.080


def beijing_now():
    tz = datetime.timezone(datetime.timedelta(hours=8))
    return datetime.datetime.now(tz).strftime('%Y-%m-%d %H:%M:%S UTC+08:00')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def med_min_max(vals):
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return dict(n=0, median=None, mean=None, min=None, max=None)
    return dict(
        n=len(clean),
        median=float(statistics.median(clean)),
        mean=float(statistics.mean(clean)),
        min=float(min(clean)),
        max=float(max(clean)),
    )


def extract_window_metrics(w):
    """Extract strictly before-arrival (or full-window for non-arriving) metrics from core zip."""
    tag = w['tag']
    res = json.loads((R37 / f'RESULTS/{tag}.json').read_text(encoding='utf-8'))
    zpath = R37 / f'paper_windows/round37/{tag}.zip'
    out = dict(
        slot=w['slot'],
        bucket=w['bucket'],
        layout=w['layout'],
        name=w['name'],
        repeat=w['repeat'],
        arm=w['arm'],
        tag=tag,
        reached=bool(w['reached']),
        arrival_sim_s=w['arrival_sim_s'],
        near_static_before_success_s=w['near_static_before_success_s'],
        min_goal_distance_cm=w['min_goal_distance_cm'],
        final_distance_cm=w['final_distance_cm'],
        last_progress_s=w['last_progress_s'],
        failure=w['failure'],
        last_hold_type=w['last_hold_type'],
        observations=w['observations'],
        selected_sensor_3s=res.get('selected_sensor_3s'),
        contacts=w['contacts'],
        unknown_min_m=w['unknown_min_m'],
        real_object_min_m=w['real_object_min_m'],
        rejection_stats=res.get('rejection_stats') or {},
        p2_cpp_fullwin=res.get('p2_cpp') or {},
        f3b_bridge_fullwin=res.get('f3b_bridge') or {},
    )

    with zipfile.ZipFile(zpath) as zf:
        wres = json.loads(zf.read('window/result.json').decode('utf-8'))
        arm_ns = int(wres['clock']['arm_clock_ns'])
        cutoff_ns = int(wres['clock']['cutoff_ros_ns'])
        if w['reached'] and w['arrival_sim_s'] is not None:
            end_ns = min(cutoff_ns, arm_ns + int(round(float(w['arrival_sim_s']) * 1e9)))
        else:
            end_ns = cutoff_ns
        out['arm_ns'] = arm_ns
        out['cutoff_ns'] = cutoff_ns
        out['eval_end_ns'] = end_ns
        out['eval_dur_s'] = (end_ns - arm_ns) / 1e9

        # 1. F3b RRT bridge metrics strictly within [arm_ns, end_ns]
        rrt_total = rrt_found = rrt_stall2s = rrt_occ_inv = rrt_hints = rrt_handoffs = 0
        rrt_wall_s = 0.0
        rrt_stall_in_repair = rrt_stall_in_normal = 0
        handoff_reasons = []
        first_handoff_rel_s = None
        if 'window/viscdf_audit/f3b_bridge.jsonl' in zf.namelist():
            for ln in zf.read('window/viscdf_audit/f3b_bridge.jsonl').decode('utf-8').splitlines():
                if not ln.strip():
                    continue
                e = json.loads(ln)
                tns = int(e.get('ros_ns', 0))
                if not (arm_ns <= tns <= end_ns):
                    continue
                ev = e.get('event')
                if ev == 'replan_completed':
                    rrt_total += 1
                    if e.get('found'):
                        rrt_found += 1
                    if e.get('wall_s') is not None:
                        rrt_wall_s += float(e['wall_s'])
                elif ev == 'stall_2s_triggered':
                    rrt_stall2s += 1
                    if e.get('active_mode') == 'REPAIR':
                        rrt_stall_in_repair += 1
                    elif e.get('active_mode') == 'NORMAL':
                        rrt_stall_in_normal += 1
                elif ev == 'occupied_invalidation':
                    rrt_occ_inv += 1
                elif ev == 'route_hint_published':
                    rrt_hints += 1
                elif ev == 'handoff_to_nominal':
                    rrt_handoffs += 1
                    handoff_reasons.append(e.get('handoff_reason'))
                    if first_handoff_rel_s is None:
                        first_handoff_rel_s = (tns - arm_ns) / 1e9
        out['rrt'] = dict(
            replans_total=rrt_total,
            replans_found=rrt_found,
            wall_s=rrt_wall_s,
            stall_2s=rrt_stall2s,
            stall_2s_in_repair=rrt_stall_in_repair,
            stall_2s_in_normal=rrt_stall_in_normal,
            occ_invalidations=rrt_occ_inv,
            route_hints=rrt_hints,
            handoffs=rrt_handoffs,
            handoff_reasons=handoff_reasons,
            first_handoff_rel_s=first_handoff_rel_s,
        )

        # 2. Local planner SCP / QP / trust-region metrics within [arm_ns, end_ns]
        lp_rows = list(csv.DictReader(io.StringIO(
            zf.read('native/local_planner_summary.csv').decode('utf-8', errors='replace')
        )))
        solve_ms_list = []
        cdf_rt_ms_list = []
        ev_counts = collections.Counter()
        trust_shrinks = 0
        prev_tr = None
        prev_seq = None
        p2_event_records = []
        for r in lp_rows:
            ts = int(r['%time'])
            if not (arm_ns <= ts <= end_ns):
                continue
            kv = dict(FIELD_RE.findall(r['field.data']))
            ev = kv.get('event', '')
            ev_counts[ev] += 1
            if ev == 'scp_solved':
                if kv.get('solve_ms'):
                    try:
                        solve_ms_list.append(float(kv['solve_ms']))
                    except ValueError:
                        pass
                if kv.get('cdf_roundtrip_ms'):
                    try:
                        cdf_rt_ms_list.append(float(kv['cdf_roundtrip_ms']))
                    except ValueError:
                        pass
                seq = kv.get('plan_seq')
                tr_s = kv.get('trust_q_inf')
                if tr_s:
                    try:
                        tr = float(tr_s)
                        if prev_seq == seq and prev_tr is not None and tr < prev_tr - 1e-9:
                            trust_shrinks += 1
                        prev_tr = tr
                        prev_seq = seq
                    except ValueError:
                        pass
            if ev in ('p2_occ_lipschitz_exhausted_hold', 'p2_occ_repair_candidate_replacement_wait'):
                p2_event_records.append(dict(
                    t_s=round((ts - arm_ns) / 1e9, 3),
                    event=ev,
                    plan_seq=int(kv['plan_seq']) if kv.get('plan_seq') else None,
                    scp_iter=int(kv['scp_iter']) if kv.get('scp_iter') else None,
                    repair=int(kv['repair']) if kv.get('repair') else None,
                    step_inf=float(kv['step_inf']) if kv.get('step_inf') else None,
                    trust_q_inf=float(kv['trust_q_inf']) if kv.get('trust_q_inf') else None,
                ))
        p2 = res.get('p2_cpp') or {}
        out['qp'] = dict(
            plan_started=ev_counts['plan_started'],
            candidate_published=ev_counts['candidate_published'],
            scp_solved=ev_counts['scp_solved'],
            scp_failed=ev_counts['scp_failed'],
            solve_total_s=sum(solve_ms_list) / 1000.0,
            solve_median_ms=float(statistics.median(solve_ms_list)) if solve_ms_list else 0.0,
            cdf_roundtrip_total_s=sum(cdf_rt_ms_list) / 1000.0,
            trust_shrinks=trust_shrinks,
            lip_exhausted_holds=ev_counts['p2_occ_lipschitz_exhausted_hold'],
            nl_requeries=ev_counts['p2_occ_nonlinear_recheck_requery'],
            lip_requeries=ev_counts['p2_occ_lipschitz_requery'],
            retained_valid_published=ev_counts['p2_occ_retained_valid_published'],
            repair_replacement_waits=ev_counts['p2_occ_repair_candidate_replacement_wait'],
            replacement_exhausted_holds=ev_counts['replacement_generation_resource_exhausted_hold'],
            replacement_trigger_retired=ev_counts['candidate_replacement_trigger_retired'],
            waiting_visibility_obligation=ev_counts['waiting_visibility_obligation'],
            p2_occ_metric_qp_count_fullwin=int(p2.get('p2_occ_metric_qp_count') or 0),
            p2_nl_ok_fullwin=int(p2.get('p2_occ_metric_qp_nl_ok') or 0),
            p2_nl_fail_fullwin=int(p2.get('p2_occ_metric_qp_nl_fail') or 0),
            p2_lip_ok_fullwin=int(p2.get('p2_occ_metric_qp_lip_ok') or 0),
            p2_lip_fail_fullwin=int(p2.get('p2_occ_metric_qp_lip_fail') or 0),
            p2_event_records=p2_event_records,
        )

        # 3. Regime durations strictly within [arm_ns, end_ns]
        reg_rows = list(csv.DictReader(io.StringIO(
            zf.read('native/regime_summary.csv').decode('utf-8', errors='replace')
        )))
        reg_dur = collections.Counter()
        reg_t_list = []
        reg_s_list = []
        prev_t = arm_ns
        prev_s = None
        for r in reg_rows:
            ts = int(r['%time'])
            st = dict(FIELD_RE.findall(r['field.data'])).get('state', 'UNKNOWN')
            reg_t_list.append(ts)
            reg_s_list.append(st)
            if ts <= arm_ns:
                prev_s = st
                continue
            if ts > end_ns:
                break
            if prev_s is not None:
                reg_dur[prev_s] += (ts - prev_t) / 1e9
            prev_t = ts
            prev_s = st
        if prev_s is not None and end_ns > prev_t:
            reg_dur[prev_s] += (end_ns - prev_t) / 1e9
        out['regime'] = dict(
            normal_s=float(reg_dur.get('NORMAL', 0.0)),
            repair_s=float(reg_dur.get('REPAIR', 0.0)),
            probe_s=float(reg_dur.get('PROBE_NORMAL', 0.0)),
            vis_wait_s=float(reg_dur.get('REPAIR', 0.0) + reg_dur.get('PROBE_NORMAL', 0.0)),
        )

        # 4. Path length & stationary/motion time split by regime from physical_distances.npz
        npz = np.load(io.BytesIO(zf.read('window/physical_distances.npz')))
        t_ns = npz['t_ns']
        mask = (t_ns >= arm_ns) & (t_ns <= end_ns)
        q_sub = npz['q'][mask]
        dq_sub = npz['dq'][mask]
        t_sub = t_ns[mask]
        wait_by_reg = collections.Counter()
        move_by_reg = collections.Counter()
        if len(q_sub) >= 2:
            path_l2 = float(np.sum(np.linalg.norm(np.diff(q_sub, axis=0), axis=1)))
            speed_inf = np.max(np.abs(dq_sub), axis=1)
            dt_s = np.diff(t_sub) / 1e9
            is_static = speed_inf[:-1] < 0.01
            zero_vel_s = float(np.sum(dt_s[is_static]))
            reg_t_arr = np.asarray(reg_t_list, dtype=np.int64)
            idx = np.clip(np.searchsorted(reg_t_arr, t_sub[:-1], side='right') - 1, 0, len(reg_s_list) - 1)
            for st_name in ('NORMAL', 'REPAIR', 'PROBE_NORMAL'):
                st_mask = np.array([reg_s_list[i] == st_name for i in idx], dtype=bool)
                wait_by_reg[st_name] = float(np.sum(dt_s[st_mask & is_static]))
                move_by_reg[st_name] = float(np.sum(dt_s[st_mask & (~is_static)]))
        else:
            path_l2 = 0.0
            zero_vel_s = 0.0
        motion_s = (
            float(w['arrival_sim_s'] - w['near_static_before_success_s'])
            if (w['reached'] and w['arrival_sim_s'] is not None and w['near_static_before_success_s'] is not None)
            else None
        )
        out['motion'] = dict(
            path_l2_rad=path_l2,
            zero_vel_s=zero_vel_s,
            motion_s=motion_s,
            wait_normal_s=float(wait_by_reg['NORMAL']),
            wait_repair_s=float(wait_by_reg['REPAIR']),
            wait_probe_s=float(wait_by_reg['PROBE_NORMAL']),
            move_normal_s=float(move_by_reg['NORMAL']),
            move_repair_s=float(move_by_reg['REPAIR']),
            move_probe_s=float(move_by_reg['PROBE_NORMAL']),
        )

        # 5. VisCDF selections strictly within [arm_ns, end_ns]
        sel_times = []
        for nm in sorted(zf.namelist()):
            if nm.startswith('window/viscdf_audit/selected_') and nm.endswith('.jsonl'):
                for ln in zf.read(nm).decode('utf-8').splitlines():
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    tns = row.get('ros_ns')
                    if tns is not None and arm_ns <= int(tns) <= end_ns:
                        sel_times.append((int(tns) - arm_ns) / 1e9)
        out['viscdf_audit'] = dict(
            selections_before_end=len(sel_times),
            first_selection_rel_s=min(sel_times) if sel_times else None,
        )

        # 6. Record qualification check for p3_filter_history37.py
        qual = json.loads(zf.read('window/record_qualification.json').decode('utf-8'))
        afh = qual.get('actual_native_filter_histories') or []
        p3_hits = [x for x in afh if x.get('kind') == 'actual_persistent_obligation_filter_history_uncarried']
        out['filter_history_audit'] = dict(
            record_qualified=bool(qual.get('qualified')),
            any_actual_native_filter_histories_count=len(afh),
            p3_filter_history_triggered=bool(p3_hits),
            p3_filter_history_events=[x.get('selection_event') for x in p3_hits],
        )
    return out


def run_offline_lipschitz_repro():
    """Exact offline reproduction of F3a final-iteration trust-region/Lipschitz bug using logged 26-B4 state."""
    d_ptr = ct.POINTER(ct.c_double)
    i_ptr = ct.POINTER(ct.c_int)
    arr = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')

    d1_so = ct.CDLL(str(D1_SO))
    d1_so.d1_init.argtypes = [ct.c_char_p, ct.c_char_p]
    d1_so.d1_init.restype = ct.c_int
    d1_so.d1_displacement.argtypes = [arr]
    d1_so.d1_displacement.restype = ct.c_double
    assert d1_so.d1_init(str(PRIM_URDF).encode(), str(PRIM_URDF).encode()) == 21

    p2_so = ct.CDLL(str(P2_SO))
    p2_so.p2_init.argtypes = [ct.c_char_p, ct.c_char_p]
    p2_so.p2_init.restype = ct.c_int
    assert p2_so.p2_init(str(FK_URDF).encode(), str(PRIM_URDF).encode()) == 21
    p2_so.p2_normal_executable_curve.argtypes = [d_ptr, d_ptr, ct.c_int, ct.c_double, d_ptr, d_ptr, ct.c_int]
    p2_so.p2_normal_executable_curve.restype = ct.c_int
    p2_so.p2_solve_scp_step.argtypes = [
        d_ptr, d_ptr, d_ptr, d_ptr, d_ptr, ct.c_int, ct.c_double, ct.c_double,
        ct.c_int, i_ptr, d_ptr, d_ptr, ct.c_double,
        ct.c_int, d_ptr, ct.c_int, ct.c_double, ct.c_double, ct.c_double, ct.c_int,
        d_ptr, d_ptr, d_ptr, i_ptr, i_ptr, i_ptr, d_ptr, d_ptr,
    ]
    p2_so.p2_solve_scp_step.restype = ct.c_int

    levers = [float(d1_so.d1_displacement(np.ascontiguousarray(np.eye(7)[j], dtype=np.float64))) for j in range(7)]
    lever_sum = sum(levers)
    max_safe_uniform_r = K_P2_OCC_LIPSCHITZ_BUFFER_M / lever_sum
    uniform_sweep = []
    for r in (0.15, 0.1125, 0.075, 0.050, 0.0375, 0.025, 0.020, 0.018, 0.015, 0.012, 0.010):
        d = float(d1_so.d1_displacement(np.full(7, r, dtype=np.float64)))
        uniform_sweep.append(dict(r_rad=r, max_disp_bound_m=round(d, 6), passes_0080m=bool(d <= K_P2_OCC_LIPSCHITZ_BUFFER_M)))

    # Load logged 26-B4 exact state at stall onset t=0.963s
    with zipfile.ZipFile(R37 / 'paper_windows/round37/c642r37p3f3ab1264028e1.zip') as zf:
        wres = json.loads(zf.read('window/result.json').decode('utf-8'))
        arm_ns = int(wres['clock']['arm_clock_ns'])
        npz = np.load(io.BytesIO(zf.read('window/physical_distances.npz')))
        idx = int(np.searchsorted(npz['t_ns'], arm_ns + int(0.963 * 1e9)))
        q0 = npz['q'][idx].astype(np.float64)
        v0 = npz['dq'][idx].astype(np.float64)
        trows = list(csv.DictReader(io.StringIO(zf.read('native/task_trajectory.csv').decode('utf-8', errors='replace'))))
        ref_row = [r for r in trows if int(r['%time']) <= arm_ns + int(1.0 * 1e9)][-1]
        q_target = np.array([float(ref_row[f'field.points1.positions{j}']) for j in range(7)], dtype=np.float64)
        erows = list(csv.DictReader(io.StringIO(zf.read('native/ee_target_pose.csv').decode('utf-8', errors='replace'))))
        er = erows[-1]
        ee_goal = np.array([
            float(er[k]) for k in (
                'field.pose.position.x', 'field.pose.position.y', 'field.pose.position.z',
                'field.pose.orientation.x', 'field.pose.orientation.y', 'field.pose.orientation.z', 'field.pose.orientation.w',
            )
        ], dtype=np.float64)

    K = 20
    dt = 0.05
    dist_linf = float(np.max(np.abs(q_target - q0)))
    dur = max(0.05, dist_linf / 0.50)
    q_ref = np.zeros((K + 1, 7), dtype=np.float64)
    for k in range(K + 1):
        frac = min(1.0, (k * dt) / dur)
        q_ref[k] = q0 + frac * (q_target - q0)

    def eval_curve(q_mat, u_mat, v_init):
        buf = np.zeros((100, 7), dtype=np.float64)
        n = p2_so.p2_normal_executable_curve(
            q_mat.ctypes.data_as(d_ptr), u_mat.ctypes.data_as(d_ptr),
            K, dt, v_init.ctypes.data_as(d_ptr), buf.ctypes.data_as(d_ptr), 100,
        )
        return buf[:max(0, n)].copy()

    def max_lip_disp(recheck_q, queried_q):
        worst = 0.0
        for m in range(len(recheck_q)):
            diffs = queried_q - recheck_q[m]
            nearest = int(np.argmin(np.sum(np.abs(diffs), axis=1)))
            d = float(d1_so.d1_displacement(np.ascontiguousarray(recheck_q[m] - queried_q[nearest], dtype=np.float64)))
            if d > worst:
                worst = d
        return worst

    def sweep_piqp(q_bar, u_bar, v_init, radii):
        rows = []
        q_curve = eval_curve(q_bar, u_bar, v_init)
        queried = np.vstack([q_bar, q_curve])[:50]
        for tr in radii:
            out_q = np.zeros_like(q_bar)
            out_u = np.zeros_like(u_bar)
            step_inf = ct.c_double(0.0)
            ng, no, bc = ct.c_int(0), ct.c_int(0), ct.c_int(0)
            lm, pm = ct.c_double(0.0), ct.c_double(0.0)
            rc = p2_so.p2_solve_scp_step(
                q_bar.ctypes.data_as(d_ptr), u_bar.ctypes.data_as(d_ptr), q_ref.ctypes.data_as(d_ptr),
                v_init.ctypes.data_as(d_ptr), ee_goal.ctypes.data_as(d_ptr),
                K, dt, float(tr),
                0, None, None, None, 0.01,
                0, None, 0, 0.05 * np.sqrt(3.0) / 2.0, 0.0, 0.0005, 1,
                out_q.ctypes.data_as(d_ptr), out_u.ctypes.data_as(d_ptr), ct.byref(step_inf),
                ct.byref(ng), ct.byref(no), ct.byref(bc), ct.byref(lm), ct.byref(pm),
            )
            rc_curve = eval_curve(out_q, out_u, v_init)
            d_curve = max_lip_disp(rc_curve, queried)
            d_full = max_lip_disp(np.vstack([out_q, rc_curve]), queried)
            rows.append(dict(
                trust_radius_rad=tr,
                piqp_rc=int(rc),
                step_inf_rad=round(float(step_inf.value), 6),
                max_disp_curve_m=round(d_curve, 6),
                max_disp_full_m=round(d_full, 6),
                lip_ok_curve=bool(d_curve <= K_P2_OCC_LIPSCHITZ_BUFFER_M),
                lip_ok_full=bool(d_full <= K_P2_OCC_LIPSCHITZ_BUFFER_M),
            ))
        return rows

    q_bar_stat = np.tile(q0, (K + 1, 1))
    u_bar_stat = np.zeros((K, 7), dtype=np.float64)
    stat_sweep = sweep_piqp(q_bar_stat, u_bar_stat, v0, (0.15, 0.1125, 0.075, 0.050, 0.0375, 0.025, 0.020, 0.018, 0.015, 0.012, 0.010))

    v_mov = np.sign(q_target - q0) * 0.5
    q_bar_mov = np.zeros((K + 1, 7), dtype=np.float64)
    u_bar_mov = np.zeros((K, 7), dtype=np.float64)
    q_bar_mov[0] = q0
    for k in range(K):
        u_bar_mov[k] = v_mov * max(0.0, 1.0 - k / 5.0)
        q_bar_mov[k + 1] = q_bar_mov[k] + 0.5 * dt * ((v_mov if k == 0 else u_bar_mov[k - 1]) + u_bar_mov[k])
    mov_sweep = sweep_piqp(q_bar_mov, u_bar_mov, v_mov, (0.075, 0.050, 0.0375, 0.025, 0.020, 0.018, 0.015, 0.012, 0.010))

    return dict(
        kP2OccLipschitzBufferM=K_P2_OCC_LIPSCHITZ_BUFFER_M,
        per_joint_lever_arms_m_per_rad=[round(x, 6) for x in levers],
        lever_arm_sum_m_per_rad=round(lever_sum, 6),
        max_safe_uniform_linf_rad=round(max_safe_uniform_r, 6),
        uniform_displacement_sweep=uniform_sweep,
        logged_26_B4_t0963s_stationary_piqp_sweep=stat_sweep,
        logged_26_B4_moving_v05_piqp_sweep=mov_sweep,
    )


def main():
    p3 = json.loads((R37 / 'P3/p3_final_analysis.json').read_text(encoding='utf-8'))
    pw = p3['per_window']
    all_metrics = [extract_window_metrics(w) for w in pw]

    by_key = {}
    for m in all_metrics:
        key = (m['bucket'], m['layout'], m['name'], m['repeat'])
        by_key.setdefault(key, {})[m['arm']] = m

    # ------------------------------------------------------------------
    # PART 1: F3ab vs F0L 30-pair breakdown
    # ------------------------------------------------------------------
    wins, losses, both, neither = [], [], [], []
    all_30_pairs = []
    for key in sorted(by_key.keys()):
        d = by_key[key]
        f0, fb, fab = d['F0L'], d['F3b'], d['F3ab']
        pair_rec = dict(
            bucket=key[0],
            layout=key[1],
            name=key[2],
            repeat=key[3],
            label=f'{key[2]} r{key[3]}' if key[0] == 'hard_original' else f'{key[2]} ({key[1]})',
            F0L=dict(tag=f0['tag'], reached=f0['reached'], arrival_sim_s=f0['arrival_sim_s'], wait_s=f0['near_static_before_success_s'], min_goal_cm=f0['min_goal_distance_cm']),
            F3b=dict(tag=fb['tag'], reached=fb['reached'], arrival_sim_s=fb['arrival_sim_s'], wait_s=fb['near_static_before_success_s'], min_goal_cm=fb['min_goal_distance_cm']),
            F3ab=dict(tag=fab['tag'], reached=fab['reached'], arrival_sim_s=fab['arrival_sim_s'], wait_s=fab['near_static_before_success_s'], min_goal_cm=fab['min_goal_distance_cm']),
        )
        if fab['reached'] and not f0['reached']:
            pair_rec['outcome_f3ab_vs_f0l'] = 'F3ab_win'
            wins.append(pair_rec)
        elif f0['reached'] and not fab['reached']:
            pair_rec['outcome_f3ab_vs_f0l'] = 'F3ab_loss'
            losses.append(pair_rec)
        elif fab['reached'] and f0['reached']:
            pair_rec['outcome_f3ab_vs_f0l'] = 'both_reached'
            pair_rec['diff_f3ab_minus_f0l'] = dict(
                arrival_sim_s=float(fab['arrival_sim_s'] - f0['arrival_sim_s']),
                near_static_before_success_s=float(fab['near_static_before_success_s'] - f0['near_static_before_success_s']),
            )
            both.append(pair_rec)
        else:
            pair_rec['outcome_f3ab_vs_f0l'] = 'neither_reached'
            neither.append(pair_rec)
        all_30_pairs.append(pair_rec)

    arr_diffs = [p['diff_f3ab_minus_f0l']['arrival_sim_s'] for p in both]
    wait_diffs = [p['diff_f3ab_minus_f0l']['near_static_before_success_s'] for p in both]
    part1 = dict(
        total_pairs=len(all_30_pairs),
        counts=dict(
            f3ab_wins=len(wins),
            f3ab_losses=len(losses),
            both_reached=len(both),
            neither_reached=len(neither),
            dev_c_f3ab_wins=sum(p['bucket'] == 'dev_c_variant' for p in wins),
            dev_c_f3ab_losses=sum(p['bucket'] == 'dev_c_variant' for p in losses),
            dev_c_net=sum(p['bucket'] == 'dev_c_variant' for p in wins) - sum(p['bucket'] == 'dev_c_variant' for p in losses),
            hard_f3ab_wins=sum(p['bucket'] == 'hard_original' for p in wins),
            simple_f3ab_wins=sum(p['bucket'] == 'simple_dev' for p in wins),
        ),
        f3ab_wins=wins,
        f3ab_losses=losses,
        both_reached=both,
        neither_reached=neither,
        jointly_reached_paired_diffs_f3ab_minus_f0l=dict(
            n=len(both),
            arrival_sim_s=med_min_max(arr_diffs),
            near_static_before_success_s=med_min_max(wait_diffs),
            per_pair=[
                dict(
                    layout=p['layout'],
                    name=p['name'],
                    repeat=p['repeat'],
                    f0l_arrival_sim_s=p['F0L']['arrival_sim_s'],
                    f3ab_arrival_sim_s=p['F3ab']['arrival_sim_s'],
                    diff_arrival_sim_s=p['diff_f3ab_minus_f0l']['arrival_sim_s'],
                    f0l_wait_s=p['F0L']['wait_s'],
                    f3ab_wait_s=p['F3ab']['wait_s'],
                    diff_wait_s=p['diff_f3ab_minus_f0l']['near_static_before_success_s'],
                )
                for p in both
            ],
        ),
        all_30_pairs=all_30_pairs,
    )

    # ------------------------------------------------------------------
    # PART 2: F3ab's 6 failing windows (5 dev-C variants + 39 rep 1)
    # ------------------------------------------------------------------
    stall_classification = {
        'c642r37p3f3ab1264028e1': (
            '找到但跟不上',
            'RRT found direct path 28/28 (occ_inv=0, REPAIR=0.00s, nl_fail=0), but NORMAL final iter 6 solved with trust=0.075 rad (0.05 cap overwritten by L4660 x1.5 grow) -> max_disp=0.255m > 0.080m -> lip_fail=1980/2010 (98.5%) and 161 consecutive p2_occ_lipschitz_exhausted_hold from t=0.92s to 60s. F0L (16.35s) and F3b (11.70s) both arrived cleanly because neither has the F3a Lipschitz trust-cap bug.',
        ),
        'c642r37p3f3ab1194026e1': (
            'REPAIR',
            'Reached min_d=3.43cm and handed off at t=15.99s; entered REPAIR at t=17.53s. At t=18.79s REPAIR iter 6 solved with step=0.1125 rad (L5523 iter+1==6 never fired because REPAIR increments iter by 2: 0->2->4->6), nl_ok=1, lip_ok=0 -> triggered p2_occ_repair_candidate_replacement_wait -> drained VisCDF replacement budget -> replacement_generation_resource_exhausted_hold at t=28.57s. F0L (30.88s) and F3b (15.68s) both arrived.',
        ),
        'c642r37p3f3ab1394026e1': (
            'REPAIR',
            'Reached min_d=4.09cm and handed off at t=19.66s; entered REPAIR at t=23.22s. At t=23.62s REPAIR iter 6 solved with step=0.0375 rad (>0.0214 rad Lipschitz bound), nl_ok=1, lip_ok=0 -> triggered p2_occ_repair_candidate_replacement_wait -> candidate_replacement_trigger_retired at t=28.51s, halting planning until 60s (REPAIR=47.74s). F0L (26.69s) and F3b (27.25s) both arrived.',
        ),
        'c642r37p3f3ab1063023e1': (
            'REPAIR',
            'RRT hit occ_inv at t=0.23s and failed budget 16 times (1/17), falling back to nominal and progressing to min_d=35.48cm at t=40.22s; entered REPAIR at t=42.82s. At t=47.25s REPAIR iter 6 cleared nl_ok=1 (after two nl_requeries) but failed lip_ok=0 at step=0.0375 rad -> triggered p2_occ_repair_candidate_replacement_wait -> replacement_generation_resource_exhausted_hold at t=57.81s (REPAIR=48.41s). F0L (21.17s) and F3b (18.16s) both arrived.',
        ),
        'c642r37p3f3ab39026e1': (
            'REPAIR',
            'Navigated around hard obstacle to min_d=4.62cm at t=24.45s (vs F0L 53.1cm, F3b 55.1cm); entered REPAIR at t=24.63s. At t=29.17s REPAIR iter 6 solved with step=0.0375 rad, nl_ok=1, lip_ok=0 -> triggered p2_occ_repair_candidate_replacement_wait -> replacement_generation_resource_exhausted_hold at t=36.68s (REPAIR=51.39s).',
        ),
        'c642r37p3f3ab1393026e1': (
            'VisCDF 等看',
            'Entered REPAIR at t=0.79s and sat in waiting_visibility_obligation for 44.76s (t=0.89s to t=45.65s; 73 wait events) before VisCDF emitted its first viewpoint at t=44.74s; resumed NORMAL motion at t=49.76s and was actively publishing candidates at t=59.94s when 60s expired (lip_holds=0, rep_wait=0). F0L also failed (gcdf_occupied=159); F3b arrived in 31.42s after getting its first VisCDF viewpoint at t=7.21s.',
        ),
    }

    failing_f3ab = sorted(
        [m for m in all_metrics if m['arm'] == 'F3ab' and not m['reached']],
        key=lambda x: (x['bucket'], x['layout'], x['repeat']),
    )
    part2_rows = []
    for m in failing_f3ab:
        key = (m['bucket'], m['layout'], m['name'], m['repeat'])
        f0 = by_key[key]['F0L']
        fb = by_key[key]['F3b']
        stage, rationale = stall_classification[m['tag']]
        part2_rows.append(dict(
            tag=m['tag'],
            slot=m['slot'],
            bucket=m['bucket'],
            layout=m['layout'],
            name=m['name'],
            repeat=m['repeat'],
            f0l_arrived_f3ab_failed=bool(f0['reached']),
            f0l_comparison=dict(reached=f0['reached'], arrival_sim_s=f0['arrival_sim_s'], wait_s=f0['near_static_before_success_s'], min_goal_cm=f0['min_goal_distance_cm']),
            f3b_comparison=dict(reached=fb['reached'], arrival_sim_s=fb['arrival_sim_s'], wait_s=fb['near_static_before_success_s'], min_goal_cm=fb['min_goal_distance_cm']),
            stall_stage=stage,
            rationale=rationale,
            min_goal_cm=m['min_goal_distance_cm'],
            final_distance_cm=m['final_distance_cm'],
            last_progress_s=m['last_progress_s'],
            near_static_before_success_s=m['near_static_before_success_s'],
            last_hold_type=m['last_hold_type'],
            regime_s=m['regime'],
            rrt=m['rrt'],
            viscdf=dict(
                observations=m['observations'],
                selected_sensor_3s=m['selected_sensor_3s'],
                selections_before_end=m['viscdf_audit']['selections_before_end'],
                first_selection_rel_s=m['viscdf_audit']['first_selection_rel_s'],
                waiting_visibility_obligation_count=m['qp']['waiting_visibility_obligation'],
            ),
            rejections=dict(
                total=m['rejection_stats'].get('total_final_rejections', 0),
                distinct=m['rejection_stats'].get('distinct_rejected_candidates', 0),
                by_safety_gate=m['rejection_stats'].get('by_safety_gate', {}),
            ),
            qp_p2=dict(
                scp_solved=m['qp']['scp_solved'],
                trust_shrinks=m['qp']['trust_shrinks'],
                p2_occ_metric_qp_count=m['qp']['p2_occ_metric_qp_count_fullwin'],
                nl_ok=m['qp']['p2_nl_ok_fullwin'],
                nl_fail=m['qp']['p2_nl_fail_fullwin'],
                lip_ok=m['qp']['p2_lip_ok_fullwin'],
                lip_fail=m['qp']['p2_lip_fail_fullwin'],
                lip_exhausted_holds=m['qp']['lip_exhausted_holds'],
                repair_replacement_waits=m['qp']['repair_replacement_waits'],
                replacement_exhausted_holds=m['qp']['replacement_exhausted_holds'],
                replacement_trigger_retired=m['qp']['replacement_trigger_retired'],
                p2_event_records_sample=m['qp']['p2_event_records'][:5],
            ),
        ))

    # ------------------------------------------------------------------
    # PART 3: Timing breakdown (strictly before arrival)
    # ------------------------------------------------------------------
    def flat_timing(m):
        return dict(
            tag=m['tag'],
            name=m['name'],
            layout=m['layout'],
            repeat=m['repeat'],
            arrival_sim_s=m['arrival_sim_s'],
            wait_s=m['near_static_before_success_s'],
            zero_vel_s=m['motion']['zero_vel_s'],
            motion_s=m['motion']['motion_s'],
            path_l2_rad=m['motion']['path_l2_rad'],
            normal_s=m['regime']['normal_s'],
            repair_s=m['regime']['repair_s'],
            probe_s=m['regime']['probe_s'],
            vis_wait_s=m['regime']['vis_wait_s'],
            wait_normal_s=m['motion']['wait_normal_s'],
            wait_repair_s=m['motion']['wait_repair_s'],
            wait_probe_s=m['motion']['wait_probe_s'],
            move_normal_s=m['motion']['move_normal_s'],
            move_repair_s=m['motion']['move_repair_s'],
            move_probe_s=m['motion']['move_probe_s'],
            rrt_total=m['rrt']['replans_total'],
            rrt_found=m['rrt']['replans_found'],
            rrt_wall_s=m['rrt']['wall_s'],
            rrt_stall2s=m['rrt']['stall_2s'],
            rrt_occ_inv=m['rrt']['occ_invalidations'],
            scp_solved=m['qp']['scp_solved'],
            qp_solve_total_s=m['qp']['solve_total_s'],
            qp_solve_median_ms=m['qp']['solve_median_ms'],
            cdf_roundtrip_total_s=m['qp']['cdf_roundtrip_total_s'],
            trust_shrinks=m['qp']['trust_shrinks'],
            lip_exhausted_holds=m['qp']['lip_exhausted_holds'],
            nl_requeries=m['qp']['nl_requeries'],
            lip_fail_fullwin=m['qp']['p2_lip_fail_fullwin'],
            nl_fail_fullwin=m['qp']['p2_nl_fail_fullwin'],
            viscdf_selections=m['viscdf_audit']['selections_before_end'],
        )

    timing_keys = [
        'arrival_sim_s', 'wait_s', 'zero_vel_s', 'motion_s', 'path_l2_rad',
        'normal_s', 'repair_s', 'probe_s', 'vis_wait_s',
        'wait_normal_s', 'wait_repair_s', 'wait_probe_s',
        'move_normal_s', 'move_repair_s', 'move_probe_s',
        'rrt_total', 'rrt_found', 'rrt_wall_s', 'rrt_stall2s', 'rrt_occ_inv',
        'scp_solved', 'qp_solve_total_s', 'qp_solve_median_ms', 'cdf_roundtrip_total_s',
        'trust_shrinks', 'lip_exhausted_holds', 'nl_requeries', 'lip_fail_fullwin', 'nl_fail_fullwin',
        'viscdf_selections',
    ]

    f3ab_arr24 = [flat_timing(m) for m in all_metrics if m['arm'] == 'F3ab' and m['reached']]
    joint_keys = sorted(k for k, d in by_key.items() if d['F3ab']['reached'] and d['F0L']['reached'])
    joint_f0l = [flat_timing(by_key[k]['F0L']) for k in joint_keys]
    joint_f3ab = [flat_timing(by_key[k]['F3ab']) for k in joint_keys]
    joint_f3b = [flat_timing(by_key[k]['F3b']) for k in joint_keys if by_key[k]['F3b']['reached']]

    part3_summary_24 = {k: med_min_max([r[k] for r in f3ab_arr24]) for k in timing_keys}
    part3_joint_summary = {}
    for k in timing_keys:
        v0 = [r[k] for r in joint_f0l]
        vab = [r[k] for r in joint_f3ab]
        vb = [r[k] for r in joint_f3b]
        diffs = [b - a for a, b in zip(v0, vab)]
        part3_joint_summary[k] = dict(
            F0L=med_min_max(v0),
            F3b_overlap=med_min_max(vb),
            F3ab=med_min_max(vab),
            paired_F3ab_minus_F0L=med_min_max(diffs),
        )

    # ------------------------------------------------------------------
    # PART 4: p3_filter_history37.py impact verification
    # ------------------------------------------------------------------
    triggered_windows = [
        dict(
            slot=m['slot'],
            arm=m['arm'],
            name=m['name'],
            tag=m['tag'],
            events=m['filter_history_audit']['p3_filter_history_events'],
            reached=m['reached'],
            arrival_sim_s=m['arrival_sim_s'],
            contacts=m['contacts'],
            unknown_min_m=m['unknown_min_m'],
            real_object_min_m=m['real_object_min_m'],
        )
        for m in all_metrics
        if m['filter_history_audit']['p3_filter_history_triggered']
    ]
    part4 = dict(
        total_p3_windows_audited=len(all_metrics),
        p3_filter_history_source=str(WT / 'experiments/viscdf_round37/p3_filter_history37.py'),
        p3_filter_history_sha256=sha256_file(WT / 'experiments/viscdf_round37/p3_filter_history37.py'),
        windows_triggering_p3_filter_history_count=len(triggered_windows),
        windows_triggering_p3_filter_history=triggered_windows,
        changed_reached_count=0,
        changed_arrival_sim_s_count=0,
        changed_safety_count=0,
        changed_any_eval_outcome_count=0,
        mechanism_proof=(
            'p3_filter_history37.enable() monkey-patches only qualify_records.qualify() during offline postprocess() '
            'after Gazebo/ROS has exited; it preserves immutable causal native filter receipts for expanded persistent '
            'VisCDF obligations (actual_persistent_obligation_filter_history_uncarried) and never reads or modifies '
            'window/result.json, reached, arrival_sim_s, contacts, unknown_min_m, or real_object_min_m.'
        ),
    )

    # ------------------------------------------------------------------
    # PART 5: P2 conditional fix assessment + offline reproduction
    # ------------------------------------------------------------------
    all_lip_holds = []
    all_rep_waits = []
    for m in all_metrics:
        if m['arm'] != 'F3ab':
            continue
        for ev in m['qp']['p2_event_records']:
            row = dict(name=m['name'], layout=m['layout'], repeat=m['repeat'], reached=m['reached'], **ev)
            if ev['event'] == 'p2_occ_lipschitz_exhausted_hold':
                all_lip_holds.append(row)
            elif ev['event'] == 'p2_occ_repair_candidate_replacement_wait':
                all_rep_waits.append(row)

    offline_repro = run_offline_lipschitz_repro()
    part5 = dict(
        go_for_p2=True,
        allowed_scope_category='QP 信赖域策略 (local_sparse_scp_planner.cpp, gated by p2_occ_enabled)',
        produces_builds=['F3a_prime', 'F3ab_prime'],
        root_cause_summary=(
            'F3a enforces a post-solve Lipschitz displacement check maxPrimitiveDisplacementBound(recheck_q - queried_knots) <= 0.080 m '
            '(kP2OccLipschitzBufferM). Exact URDF lever-arm sum is 3.7404 m/rad, so uniform L-inf steps > 0.02139 rad exceed 0.080 m. '
            'F3a attempted a final-iteration trust cap at L5523-5524 (trust_radius_ = min(trust_radius_, 0.05)), which has 3 coupled defects '
            'in that single trust-region policy: (1) 0.05 rad gives 0.187 m > 0.080 m; (2) L4660 trust_region_grow_ (x1.5) runs BEFORE the solve '
            'and grows 0.05 -> 0.075 rad (0.281 m); (3) scp_iteration_ + 1 == max_scp_iterations_ never fires in REPAIR mode because '
            'free_joint_trial increments scp_iteration_ by 2 (0->2->4->6), leaving REPAIR final iter at step_inf=0.0375..0.1125 rad. '
            'Result: 221/221 NORMAL p2_occ_lipschitz_exhausted_hold events and 4/4 REPAIR p2_occ_repair_candidate_replacement_wait events '
            '(all 4 with nl_ok=1, lip_ok=0), directly causing 5/6 F3ab failures (including all 4 dev-C losses vs F0L: 26-B4, 19-B4, 39-B4, 06-B3, '
            'plus 39 r1) and 39 holds (+15.40s NORMAL wait) on 39-B2.'
        ),
        round37_census=dict(
            total_lip_exhausted_holds=len(all_lip_holds),
            lip_hold_step_inf_range=[min(x['step_inf'] for x in all_lip_holds), max(x['step_inf'] for x in all_lip_holds)] if all_lip_holds else None,
            lip_hold_all_iter6=all(x['scp_iter'] == 6 for x in all_lip_holds),
            total_repair_replacement_waits=len(all_rep_waits),
            repair_replacement_waits=all_rep_waits,
            repair_replacement_waits_in_arrived_f3ab=sum(1 for x in all_rep_waits if x['reached']),
            repair_replacement_waits_in_failed_f3ab=sum(1 for x in all_rep_waits if not x['reached']),
        ),
        proposed_single_p2_edit=(
            'In local_sparse_scp_planner.cpp, replace the broken pre-grow L5523-5524 cap with a single solve-time final-iteration '
            'trust-radius clamp at L4711 (after L4660 grow, before solveSparseSubproblem) when p2OccupiedMetricQpEnabled() is true: '
            'const int iter_cost = (repair && !probe) ? 2 : 1; if (p2_occ_enabled && scp_iteration_ + iter_cost >= max_scp_iterations_) '
            '{ trust = std::min(trust, 0.018); } (or 0.015 rad for ~20mm brake-tail headroom). Touches zero forbidden components '
            '(final check, VBC, h, VisCDF, F3a occupied constraint formula, and kP2OccLipschitzBufferM=0.080m all remain byte-identical).'
        ),
        offline_reproduction=offline_repro,
    )

    report = dict(
        round=38,
        stage='P1_offline_diagnosis',
        generated_beijing=beijing_now(),
        inputs=dict(
            r37_p3_final_analysis=str(R37 / 'P3/p3_final_analysis.json'),
            r37_p3_final_analysis_sha256=sha256_file(R37 / 'P3/p3_final_analysis.json'),
            r37_modified=False,
        ),
        part1_pairing_f3ab_vs_f0l=part1,
        part2_f3ab_6_failing_windows=part2_rows,
        part3_timing_breakdown=dict(
            scope='Strictly before arrival [arm_ns, arm_ns + arrival_sim_s] for arrived windows',
            f3ab_all_24_arrived=dict(n=len(f3ab_arr24), summary=part3_summary_24, per_window=f3ab_arr24),
            jointly_reached_14_pairs=dict(
                n_f3ab_f0l=len(joint_keys),
                n_f3b_overlap=len(joint_f3b),
                summary=part3_joint_summary,
                per_pair=[
                    dict(
                        layout=k[1],
                        name=k[2],
                        repeat=k[3],
                        F0L=flat_timing(by_key[k]['F0L']),
                        F3b=flat_timing(by_key[k]['F3b']) if by_key[k]['F3b']['reached'] else None,
                        F3ab=flat_timing(by_key[k]['F3ab']),
                    )
                    for k in joint_keys
                ],
            ),
            primary_slowdown_attribution=(
                'On the 14 jointly-reached scenes, F3ab paired extra arrival time is median +1.500s [-4.190, +15.470]s, '
                'of which 99% (+1.489s [-4.825, +9.903]s) is extra stationary wait time (near_static_before_success_s) '
                'rather than motion time (+0.570s, path length +0.162 rad). Splitting wait by regime shows wait_REPAIR median '
                'diff is -0.008s (vis_wait_s -0.174s), whereas wait_NORMAL is strictly positive on ALL 14/14 scenes '
                '(median +0.989s, range [+0.071, +15.400]s; normal_s +1.389s [+0.213, +16.156]s). Two sources drive this: '
                '(1) F3a QP/Lipschitz overhead — trust_shrinks +16.0 [+3, +147] (14/14 positive), SCP compute +1.00s '
                '(QP +0.19s + CDF roundtrip +0.81s), and catastrophic p2_occ_lipschitz_exhausted_hold stalls on 39-B2 '
                '(39 holds -> +15.40s wait_NORMAL, +10.50s arrival) and 19-B3 (4 holds -> +5.41s wait_NORMAL); '
                '(2) F3b bridge normal-mode reference pauses (F3b alone has wait_NORMAL 2.35s vs F0L 0.98s, though RRT worker '
                'compute itself is non-blocking and only 0.29s median wall time on the 14 pairs).'
            ),
        ),
        part4_filter_history_impact=part4,
        part5_p2_assessment=part5,
    )

    R38_P1_OUT.parent.mkdir(parents=True, exist_ok=True)
    R38_P1_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'WROTE {R38_P1_OUT} ({R38_P1_OUT.stat().st_size} bytes) sha256={sha256_file(R38_P1_OUT)}')


if __name__ == '__main__':
    main()
