#!/usr/bin/env python3
"""Round 40 P2: Post-Unblinding Exploratory Tracking Error Forensics (Contact vs Non-Contact, Top-15 >10mm Segments).

ALL ANALYSES IN THIS SCRIPT ARE POST-UNBLINDING EXPLORATORY (解盲后探索性).
"""
import collections
import concurrent.futures
import csv
import io
import json
import math
import os
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

CODE40 = Path(__file__).resolve().parent
ROOT = Path('/home/zhicheng/Project/CAREPlanner')
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT39 = STUDY / 'viscdf_round39'
OUT40 = STUDY / 'viscdf_round40'
BEIJING = timezone(timedelta(hours=8))

for _p in reversed((
    CODE40.parent / 'viscdf_round39',
    CODE40.parent / 'viscdf_round38',
    CODE40.parent / 'viscdf_round37',
    CODE40.parent / 'viscdf_round36',
    CODE40.parent / 'viscdf_round35',
    CODE40.parent / 'viscdf_round34',
    CODE40.parent / 'viscdf_round33',
    CODE40.parent / 'viscdf_round32',
)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import a1_safety_forensics39 as sf
import p5_amendment_safety_metrics39 as sm

TEST_ARMS = ('F3ap', 'F0L', 'Cand-AV-R', 'Cand-AV-O3S', 'Cand-AV-G')

_W_FK = None
_W_STL = None
_W_GEOM = None
_W_WORLDS = {}


def beijing_now():
    return datetime.now(BEIJING).strftime('%Y-%m-%d %H:%M:%S UTC+08:00')


def read_json(p: Path):
    return json.loads(p.read_text(encoding='utf-8'))


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _init_worker():
    global _W_FK, _W_STL, _W_GEOM
    _W_FK = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    _W_STL = sm.load_stl_link_points(0.001)
    _W_GEOM = sf._get_fcl_geometry()


def _get_world(wpath_str):
    if wpath_str not in _W_WORLDS:
        _W_WORLDS[wpath_str] = sf.parse_world_file(Path(wpath_str))
    return _W_WORLDS[wpath_str]


def _parse_csv_events(csv_bytes):
    rows = []
    if not csv_bytes:
        return rows
    for r in csv.DictReader(io.StringIO(csv_bytes.decode('utf-8', errors='replace'))):
        ts = r.get('%time')
        if ts:
            rows.append((int(ts), r.get('field.data', '')))
    return rows


def _scan_one(args):
    tag, arm, scene, has_contact = args
    fk = _W_FK
    zpath = OUT39 / 'paper_windows/round39' / f'{tag}.zip'
    if zpath.is_file():
        with zipfile.ZipFile(zpath) as zf:
            clock = json.loads(zf.read('timing/task_clock.json').decode('utf-8'))
            wo = json.loads(zf.read('window/world_observer.json').decode('utf-8'))
            with np.load(io.BytesIO(zf.read('window/physical_distances.npz'))) as npz:
                t_ns = np.array(npz['t_ns'], dtype=np.int64)
                q_arr = np.array(npz['q'], dtype=np.float64)
                dq_arr = np.array(npz['dq'], dtype=np.float64)
                d_unk = np.array(npz['distance_signed_m'], dtype=np.float64)
            ref_stamps, ref_qs = sm._parse_ref_csv(zf.read('native/low_level_reference_state.csv'))
            exec_vbc = _parse_csv_events(zf.read('native/execution_vbc_summary.csv')) if 'native/execution_vbc_summary.csv' in zf.namelist() else []
            exec_stop = _parse_csv_events(zf.read('native/execution_vbc_stop_request.csv')) if 'native/execution_vbc_stop_request.csv' in zf.namelist() else []
            tracker = _parse_csv_events(zf.read('native/tracker_summary.csv')) if 'native/tracker_summary.csv' in zf.namelist() else []
    else:
        wdir = OUT39 / 'windows' / tag
        clock = read_json(OUT39 / 'windows/timing' / tag / 'task_clock.json')
        wo = read_json(wdir / 'world_observer.json')
        with np.load(wdir / 'physical_distances.npz') as npz:
            t_ns = np.array(npz['t_ns'], dtype=np.int64)
            q_arr = np.array(npz['q'], dtype=np.float64)
            dq_arr = np.array(npz['dq'], dtype=np.float64)
            d_unk = np.array(npz['distance_signed_m'], dtype=np.float64)
        with zipfile.ZipFile(wdir / 'native_original.zip') as zf:
            names = set(zf.namelist())
            ref_stamps, ref_qs = sm._parse_ref_csv(zf.read('run/low_level_reference_state.csv'))
            exec_vbc = _parse_csv_events(zf.read('run/execution_vbc_summary.csv')) if 'run/execution_vbc_summary.csv' in names else []
            exec_stop = _parse_csv_events(zf.read('run/execution_vbc_stop_request.csv')) if 'run/execution_vbc_stop_request.csv' in names else []
            tracker = _parse_csv_events(zf.read('run/tracker_summary.csv')) if 'run/tracker_summary.csv' in names else []

    arm_ns = int(clock['arm_clock_ns'])
    cutoff_ns = int(clock.get('cutoff_ros_ns') or (arm_ns + 60_000_000_000))
    m_ref = (ref_stamps >= arm_ns) & (ref_stamps <= cutoff_ns)
    rs = ref_stamps[m_ref]
    rq = ref_qs[m_ref]
    if len(rs) == 0 or len(t_ns) == 0:
        return dict(tag=tag, arm=arm, scene=scene, has_contact=has_contact, errs=[], max_mm=0.0, segments=[])

    pos = np.clip(np.searchsorted(t_ns, rs), 0, len(t_ns) - 1)
    prev_pos = np.clip(pos - 1, 0, len(t_ns) - 1)
    idx_m = np.where(np.abs(t_ns[prev_pos] - rs) < np.abs(t_ns[pos] - rs), prev_pos, pos)
    dt_ok = np.abs(t_ns[idx_m] - rs) <= 2_500_000
    rs = rs[dt_ok]; rq = rq[dt_ok]; idx_m = idx_m[dt_ok]
    qa = q_arr[idx_m]

    # Distribution sample at 20 Hz (stride 5) + full 100 Hz on ALL frames with L1(dq) >= 0.009 rad (guaranteed superset of >10mm)
    sub_errs = []
    for si in range(0, len(rs), 5):
        em, _, _ = fk.max_link_displacement_upper(sf.MOVING_LINKS, rq[si], qa[si])
        sub_errs.append(round(em * 1000.0, 3))

    # Full-100Hz exact detection of >10 mm frames
    l1 = np.sum(np.abs(rq - qa), axis=1)
    cand_hi = np.flatnonzero(l1 >= 0.008)
    over10 = []  # (i_ref, rs_ns, err_mm, worst_link, idx_phy)
    max_mm = max(sub_errs) if sub_errs else 0.0
    for i in cand_hi:
        em, elk, _ = fk.max_link_displacement_upper(sf.MOVING_LINKS, rq[i], qa[i])
        emm = em * 1000.0
        if emm > max_mm:
            max_mm = emm
        if (not has_contact) and emm > 10.0:
            over10.append((int(i), int(rs[i]), float(emm), elk, int(idx_m[i])))

    # Group contiguous >10 mm samples (gap <= 150 ms) into segments
    segments = []
    if over10:
        groups = [[over10[0]]]
        for item in over10[1:]:
            if (item[1] - groups[-1][-1][1]) <= 150_000_000:
                groups[-1].append(item)
            else:
                groups.append([item])

        world = _get_world(wo['source_world'])
        exec_viol_ns = [ts for ts, txt in exec_vbc if 'has_violation=1' in txt]
        exec_stop_ns = [ts for ts, _ in exec_stop]
        trk_abort_ns = [ts for ts, txt in tracker if 'execution_aborted=1' in txt]

        for grp in groups:
            t0_ns = grp[0][1]
            t1_ns = grp[-1][1]
            peak = max(grp, key=lambda x: x[2])
            i_pk, t_pk, pk_mm, pk_lk, k_pk = peak

            # Max joint speed in [t0 - 100ms, t1 + 100ms]
            m_sp = (t_ns >= t0_ns - 100_000_000) & (t_ns <= t1_ns + 100_000_000)
            max_qd = float(np.max(np.abs(dq_arr[m_sp]))) if np.any(m_sp) else float(np.max(np.abs(dq_arr[k_pk])))

            # Velocity before vs during vs after segment to classify 匀速 / 减速 / 刹车
            m_pre = (t_ns >= t0_ns - 200_000_000) & (t_ns < t0_ns)
            m_post = (t_ns > t1_ns) & (t_ns <= t1_ns + 250_000_000)
            v_pre = float(np.max(np.abs(dq_arr[m_pre]))) if np.any(m_pre) else max_qd
            v_pk = float(np.max(np.abs(dq_arr[k_pk])))
            v_post = float(np.min(np.max(np.abs(dq_arr[m_post]), axis=1))) if np.any(m_post) else v_pk

            # Check reference velocity (is reference stopping or holding constant?)
            ref_speed_pk = 0.0
            if 0 < i_pk < len(rs) - 1:
                dt_r = (rs[i_pk + 1] - rs[i_pk - 1]) / 1e9
                if dt_r > 1e-4:
                    ref_speed_pk = float(np.max(np.abs(rq[i_pk + 1] - rq[i_pk - 1])) / dt_r)
            ref_speed_post = 0.0
            i_end = min(len(rs) - 1, grp[-1][0] + 3)
            if i_end > grp[-1][0]:
                dt_e = (rs[i_end] - rs[grp[-1][0]]) / 1e9
                if dt_e > 1e-4:
                    ref_speed_post = float(np.max(np.abs(rq[i_end] - rq[grp[-1][0]])) / dt_e)

            # Check if execution check (VBC / stop_request / tracker abort) triggered around segment
            vbc_viol = any((t0_ns - 150_000_000) <= ts <= (t1_ns + 150_000_000) for ts in exec_viol_ns)
            vbc_stop = any((t0_ns - 150_000_000) <= ts <= (t1_ns + 150_000_000) for ts in exec_stop_ns)
            trk_ab = any((t0_ns - 150_000_000) <= ts <= (t1_ns + 150_000_000) for ts in trk_abort_ns)
            exec_triggered = bool(vbc_viol or vbc_stop)

            # Determine phase: 刹车 / 减速 / 匀速
            if exec_triggered or trk_ab or (ref_speed_pk < 0.02 and max_qd >= 0.30):
                phase = '刹车'
            elif (v_post < 0.65 * max_qd) or (ref_speed_post < 0.50 * max(ref_speed_pk, 0.1)) or (ref_speed_pk < 0.60 * v_pk):
                phase = '减速'
            else:
                phase = '匀速'

            # Unknown & real-object clearances at peak_s
            unk_mm = round(max(0.0, float(d_unk[k_pk]) * 1000.0), 2)
            q_pk = np.ascontiguousarray(q_arr[k_pk:k_pk + 1], dtype=np.float64)
            objs, vals, _ = _W_GEOM.distances(q_pk, world)
            j_min = int(np.argmin(vals[0]))
            real_prim_mm = round(float(vals[0, j_min]) * 1000.0, 2)
            real_obj = objs[j_min]
            stl_m, _, _ = sm._stl_min_dist(fk, _W_STL, q_arr[k_pk], world, include_ground=True)
            real_stl_mm = round(stl_m * 1000.0, 2)

            segments.append(dict(
                tag=tag,
                arm=arm,
                scene=scene,
                start_sim_s=round(t0_ns / 1e9, 3),
                end_sim_s=round(t1_ns / 1e9, 3),
                peak_sim_s=round(t_pk / 1e9, 3),
                duration_s=round((t1_ns - t0_ns) / 1e9, 3),
                peak_tracking_mm=round(pk_mm, 3),
                worst_link=pk_lk,
                phase=phase,
                max_joint_speed_rad_s=round(max_qd, 3),
                ref_speed_at_peak_rad_s=round(ref_speed_pk, 3),
                v_post_rad_s=round(v_post, 3),
                unk_center_min_mm=unk_mm,
                real_prim_min_mm=real_prim_mm,
                real_stl_min_mm=real_stl_mm,
                real_obj=real_obj,
                exec_check_triggered=exec_triggered,
                exec_vbc_violation=vbc_viol,
                exec_vbc_stop_request=vbc_stop,
                tracker_aborted=trk_ab,
            ))

    return dict(tag=tag, arm=arm, scene=scene, has_contact=has_contact, errs=sub_errs, max_mm=round(max_mm, 3), segments=segments)


def main():
    jobs = []
    for rep in (1, 2):
        reg = read_json(OUT39 / 'windows' / f'preregistration_TEST_R{rep}.json')
        for r in reg['rows']:
            found = None
            for att in range(1, 7):
                sc_code = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd', 'nonblocking_box': 'n'}[r['scene']]
                stem = f"c6{10 + r['round']}{r['group'].lower()}{r['case']}{sc_code}{r['repeat']}"
                t = stem + (f'retry{att - 1}' if att > 1 else '')
                if (OUT39 / 'RESULTS' / f'{t}.json').is_file() and (OUT39 / 'DK/window_retention' / f'{t}.json').is_file():
                    found = t
            d = read_json(OUT39 / 'RESULTS' / f'{found}.json')
            has_c = int((d.get('physical_safety') or {}).get('contacts') or 0) > 0
            jobs.append((found, d['arm'], int(d['layout']), has_c))

    n_workers = min(12, os.cpu_count() or 4)
    print(f'P2: scanning tracking error across {len(jobs)} windows on {n_workers} workers...', flush=True)

    dist_buckets = {arm: {'contact': [], 'non_contact': []} for arm in TEST_ARMS}
    max_buckets = {arm: {'contact': 0.0, 'non_contact': 0.0} for arm in TEST_ARMS}
    win_counts = {arm: {'contact': 0, 'non_contact': 0} for arm in TEST_ARMS}
    all_segments = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for res in ex.map(_scan_one, jobs, chunksize=4):
            arm = res['arm']
            grp = 'contact' if res['has_contact'] else 'non_contact'
            win_counts[arm][grp] += 1
            dist_buckets[arm][grp].extend(res['errs'])
            if res['max_mm'] > max_buckets[arm][grp]:
                max_buckets[arm][grp] = res['max_mm']
            all_segments.extend(res['segments'])

    all_segments.sort(key=lambda s: s['peak_tracking_mm'], reverse=True)

    def summarize(arr, exact_max, n_win):
        if n_win == 0 or not arr:
            return dict(windows=n_win, samples=0, p50_mm=None, p90_mm=None, p95_mm=None, p99_mm=None, max_mm=None, pct_gt_10mm=None)
        a = np.asarray(arr, dtype=np.float64)
        return dict(
            windows=n_win,
            samples=int(len(a)),
            p50_mm=round(float(np.percentile(a, 50)), 3),
            p90_mm=round(float(np.percentile(a, 90)), 3),
            p95_mm=round(float(np.percentile(a, 95)), 3),
            p99_mm=round(float(np.percentile(a, 99)), 3),
            max_mm=round(float(exact_max), 3),
            pct_gt_10mm=round(100.0 * float(np.mean(a > 10.0)), 4),
        )

    per_arm = {}
    for arm in TEST_ARMS:
        per_arm[arm] = dict(
            non_contact=summarize(dist_buckets[arm]['non_contact'], max_buckets[arm]['non_contact'], win_counts[arm]['non_contact']),
            contact=summarize(dist_buckets[arm]['contact'], max_buckets[arm]['contact'], win_counts[arm]['contact']),
            non_contact_gt10mm_segments=sum(1 for s in all_segments if s['arm'] == arm),
        )

    phase_counts = dict(collections.Counter(s['phase'] for s in all_segments))
    exec_trig_counts = sum(1 for s in all_segments if s['exec_check_triggered'])
    p2 = dict(
        round=40,
        stage='P2_tracking_error_forensics',
        analysis_status='解盲后探索性 (post_unblinding_exploratory)',
        generated_beijing=beijing_now(),
        per_arm=per_arm,
        total_non_contact_gt10mm_segments=len(all_segments),
        segment_phase_breakdown=phase_counts,
        segments_with_exec_check_triggered=exec_trig_counts,
        top15_segments=all_segments[:15],
        all_segments=all_segments,
    )
    save_json(OUT40 / 'P2/tracking_error_forensics.json', p2)
    print(f'R40_P2_DONE total_gt10_segments={len(all_segments)} phases={phase_counts} exec_trig={exec_trig_counts}', flush=True)


if __name__ == '__main__':
    main()
