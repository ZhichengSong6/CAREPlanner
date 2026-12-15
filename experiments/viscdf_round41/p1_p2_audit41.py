#!/usr/bin/env python3
"""Round 41 P1 (54.5/62.0mm origin, box-only top-15 distances, Table 2 audit) & P2 (UNKNOWN boundary exposure + Fig 6).

ALL ANALYSES IN THIS SCRIPT ARE POST-UNBLINDING EXPLORATORY (解盲后探索性).
"""
import collections
import concurrent.futures
import csv
import io
import json
import os
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CODE41 = Path(__file__).resolve().parent
ROOT = Path('/home/zhicheng/Project/CAREPlanner')
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT39 = STUDY / 'viscdf_round39'
OUT40 = STUDY / 'viscdf_round40'
OUT41 = STUDY / 'viscdf_round41'
BEIJING = timezone(timedelta(hours=8))
TEST_ARMS = ('F3ap', 'F0L', 'Cand-AV-R', 'Cand-AV-O3S', 'Cand-AV-G')

for _p in reversed((
    CODE41.parent / 'viscdf_round40',
    CODE41.parent / 'viscdf_round39',
    CODE41.parent / 'viscdf_round38',
    CODE41.parent / 'viscdf_round37',
    CODE41.parent / 'viscdf_round36',
    CODE41.parent / 'viscdf_round35',
    CODE41.parent / 'viscdf_round34',
    CODE41.parent / 'viscdf_round33',
    CODE41.parent / 'viscdf_round32',
)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import a1_safety_forensics39 as sf
import p5_amendment_safety_metrics39 as sm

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


def _load_npz_and_ref(tag):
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
            names = set(zf.namelist())
            exec_vbc = zf.read('native/execution_vbc_summary.csv') if 'native/execution_vbc_summary.csv' in names else b''
            exec_stop = zf.read('native/execution_vbc_stop_request.csv') if 'native/execution_vbc_stop_request.csv' in names else b''
            tracker = zf.read('native/tracker_summary.csv') if 'native/tracker_summary.csv' in names else b''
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
            exec_vbc = zf.read('run/execution_vbc_summary.csv') if 'run/execution_vbc_summary.csv' in names else b''
            exec_stop = zf.read('run/execution_vbc_stop_request.csv') if 'run/execution_vbc_stop_request.csv' in names else b''
            tracker = zf.read('run/tracker_summary.csv') if 'run/tracker_summary.csv' in names else b''
    return clock, wo, t_ns, q_arr, dq_arr, d_unk, ref_stamps, ref_qs, exec_vbc, exec_stop, tracker


def _parse_ev(b):
    out = []
    if not b:
        return out
    for r in csv.DictReader(io.StringIO(b.decode('utf-8', errors='replace'))):
        ts = r.get('%time')
        if ts:
            out.append((int(ts), r.get('field.data', '')))
    return out


def run_p1():
    fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    stl_pts = sm.load_stl_link_points(0.001)
    geom = sf._get_fcl_geometry()

    # 1. Verify exact origin of 54.5 mm / 62.0 mm at q = 0
    q0 = np.zeros((1, 7), dtype=np.float64)
    objs_g, vals_g, w_g = geom.distances(q0, dict(boxes=[], ground_plane_z=0.0))
    prim_link = geom.links[int(w_g[0, 0])]
    prim_ground_mm = round(float(vals_g[0, 0]) * 1000.0, 4)
    # Check link1 STL min z at q=0
    T_l1 = fk.link_pose('link1', q0[0])
    pw_l1 = stl_pts['link1'] @ T_l1[:3, :3].T + T_l1[:3, 3]
    stl_ground_mm = round(float(np.min(pw_l1[:, 2])) * 1000.0, 4)

    origin_545_620 = dict(
        pair=f'{prim_link} vs physical_ground (z=0.0 m)',
        urdf_primitive_dist_mm=prim_ground_mm,
        stl_mesh_dist_mm=stl_ground_mm,
        explanation=(
            f'54.5 mm is the fixed vertical clearance between {prim_link} URDF collision cylinder bottom and the z=0 ground plane '
            f'(physical_ground); 62.0 mm is the corresponding clearance of {prim_link}.STL mesh bottom to z=0. '
            'Because link1 only rotates around the vertical z-axis, both clearances are constant across all joint angles.'
        ),
    )

    # 2. Recompute Top-15 non-contact >10 mm segments with BOXES ONLY (include_ground=False)
    p2_r40 = read_json(OUT40 / 'P2/tracking_error_forensics.json')
    top15 = p2_r40['top15_segments']
    top15_fixed = []
    changed_count = 0
    for rank, seg in enumerate(top15, 1):
        tag = seg['tag']
        clock, wo, t_ns, q_arr, _, _, _, _, _, _, _ = _load_npz_and_ref(tag)
        world = _get_world(wo['source_world'])
        world_box_only = dict(boxes=world['boxes'], ground_plane_z=None)
        t_pk_ns = int(round(seg['peak_sim_s'] * 1e9))
        k_pk = int(np.argmin(np.abs(t_ns - t_pk_ns)))
        q_pk = np.ascontiguousarray(q_arr[k_pk:k_pk + 1], dtype=np.float64)
        objs_b, vals_b, w_b = geom.distances(q_pk, world_box_only)
        j_b = int(np.argmin(vals_b[0]))
        box_prim_mm = round(float(vals_b[0, j_b]) * 1000.0, 2)
        box_prim_link = geom.links[int(w_b[0, j_b])]
        box_prim_obj = objs_b[j_b]
        stl_m, stl_lk, stl_obj = sm._stl_min_dist(fk, stl_pts, q_arr[k_pk], world_box_only, include_ground=False)
        box_stl_mm = round(stl_m * 1000.0, 2)
        changed = (abs(box_prim_mm - seg['real_prim_min_mm']) > 0.05) or (abs(box_stl_mm - seg['real_stl_min_mm']) > 0.05)
        if changed:
            changed_count += 1
        top15_fixed.append(dict(
            rank=rank,
            tag=tag,
            arm=seg['arm'],
            scene=seg['scene'],
            peak_sim_s=seg['peak_sim_s'],
            peak_tracking_mm=seg['peak_tracking_mm'],
            old_prim_mm=seg['real_prim_min_mm'],
            old_stl_mm=seg['real_stl_min_mm'],
            old_obj=seg['real_obj'],
            box_only_prim_mm=box_prim_mm,
            box_only_prim_link=box_prim_link,
            box_only_prim_obj=box_prim_obj,
            box_only_stl_mm=box_stl_mm,
            box_only_stl_link=stl_lk,
            box_only_stl_obj=stl_obj,
            changed=changed,
        ))

    # 3. Audit Table 2 "Min Real Distance (Prim / STL)" across ALL 290 windows
    r39_safety = read_json(OUT39 / 'P5/amendment_safety_metrics.json')
    t2_audit = {}
    t2_any_changed = False
    for arm in TEST_ARMS:
        pa = r39_safety['per_arm'][arm]
        # Check every window of this arm in RESULTS for primitive minimum witness object
        arm_res = []
        for rp in sorted((OUT39 / 'RESULTS').glob('*.json')):
            d = read_json(rp)
            if d.get('arm') == arm and (OUT39 / 'DK/window_retention' / rp.name).is_file():
                ps = d['physical_safety']
                arm_res.append((float(ps['minimum_m']) * 1000.0, ps.get('object'), ps.get('link'), d['tag']))
        arm_res.sort(key=lambda x: x[0])
        min_prim_mm, min_prim_obj, min_prim_link, min_prim_tag = arm_res[0]
        stl_det = pa['min_real_stl_detail']
        stl_nc_det = pa['min_real_stl_noncontact_detail']
        prim_is_box = (min_prim_obj != 'physical_ground')
        stl_is_box = (stl_det.get('obj') != 'physical_ground')
        stl_nc_is_box = (stl_nc_det.get('obj') != 'physical_ground')
        if not (prim_is_box and stl_is_box and stl_nc_is_box):
            t2_any_changed = True
        t2_audit[arm] = dict(
            windows_checked=len(arm_res),
            min_prim_mm=round(min_prim_mm, 3),
            min_prim_obj=min_prim_obj,
            min_prim_link=min_prim_link,
            min_prim_tag=min_prim_tag,
            min_prim_is_box_only=prim_is_box,
            min_stl_mm=pa['min_real_stl_mm'],
            min_stl_obj=stl_det.get('obj'),
            min_stl_is_box_only=stl_is_box,
            min_stl_noncontact_mm=pa['min_real_stl_noncontact_mm'],
            min_stl_noncontact_obj=stl_nc_det.get('obj'),
            min_stl_noncontact_is_box_only=stl_nc_is_box,
            windows_where_ground_was_closest=sum(1 for x in arm_res if x[1] == 'physical_ground'),
        )

    p1_doc = dict(
        round=41,
        stage='P1_data_audit',
        analysis_status='解盲后探索性 (post_unblinding_exploratory)',
        generated_beijing=beijing_now(),
        origin_545_620=origin_545_620,
        top15_changed_count=changed_count,
        top15_box_only=top15_fixed,
        table2_audit_per_arm=t2_audit,
        table2_changed=t2_any_changed,
    )
    save_json(OUT41 / 'P1/p1_box_only_verification.json', p1_doc)
    print(f'R41_P1_DONE origin={prim_ground_mm}/{stl_ground_mm}mm({prim_link}->ground) top15_changed={changed_count}/15 table2_changed={t2_any_changed}', flush=True)
    return p1_doc


def _p2_scan_one(args):
    tag, arm, scene, has_contact = args
    fk = _W_FK
    clock, wo, t_ns, q_arr, dq_arr, d_unk, ref_stamps, ref_qs, exec_vbc_b, exec_stop_b, tracker_b = _load_npz_and_ref(tag)
    arm_ns = int(clock['arm_clock_ns'])
    cutoff_ns = int(clock.get('cutoff_ros_ns') or (arm_ns + 60_000_000_000))
    m_ref = (ref_stamps >= arm_ns) & (ref_stamps <= cutoff_ns)
    rs = ref_stamps[m_ref]
    rq = ref_qs[m_ref]
    if len(rs) == 0 or len(t_ns) == 0:
        return []

    pos = np.clip(np.searchsorted(t_ns, rs), 0, len(t_ns) - 1)
    prev_pos = np.clip(pos - 1, 0, len(t_ns) - 1)
    idx_m = np.where(np.abs(t_ns[prev_pos] - rs) < np.abs(t_ns[pos] - rs), prev_pos, pos)
    dt_ok = np.abs(t_ns[idx_m] - rs) <= 2_500_000
    rs = rs[dt_ok]; rq = rq[dt_ok]; idx_m = idx_m[dt_ok]
    qa = q_arr[idx_m]

    l1 = np.sum(np.abs(rq - qa), axis=1)
    cand_hi = np.flatnonzero(l1 >= 0.008)
    over10 = []
    for i in cand_hi:
        em, elk, _ = fk.max_link_displacement_upper(sf.MOVING_LINKS, rq[i], qa[i])
        emm = em * 1000.0
        if emm > 10.0:
            over10.append((int(i), int(rs[i]), float(emm), elk, int(idx_m[i])))

    if not over10:
        return []

    groups = [[over10[0]]]
    for item in over10[1:]:
        if (item[1] - groups[-1][-1][1]) <= 150_000_000:
            groups[-1].append(item)
        else:
            groups.append([item])

    exec_vbc = _parse_ev(exec_vbc_b)
    exec_stop = _parse_ev(exec_stop_b)
    tracker = _parse_ev(tracker_b)
    exec_viol_ns = [ts for ts, txt in exec_vbc if 'has_violation=1' in txt]
    exec_stop_ns = [ts for ts, _ in exec_stop]
    trk_abort_ns = [ts for ts, txt in tracker if 'execution_aborted=1' in txt]

    segs = []
    for grp in groups:
        t0_ns = grp[0][1]
        t1_ns = grp[-1][1]
        peak = max(grp, key=lambda x: x[2])
        i_pk, t_pk, pk_mm, pk_lk, k_pk = peak

        # Full-segment [t0_ns, t1_ns] minimum unknown-center distance!
        m_seg = (t_ns >= t0_ns) & (t_ns <= t1_ns)
        seg_min_unk_mm = float(np.min(np.maximum(0.0, d_unk[m_seg])) * 1000.0) if np.any(m_seg) else float(max(0.0, d_unk[k_pk]) * 1000.0)
        unk_at_pk_mm = float(max(0.0, d_unk[k_pk]) * 1000.0)

        # Also check instantaneous crossing at any point in grp: err(t) > d_unk(t) - 5 mm
        any_inst_cross = any(item[2] > (max(0.0, float(d_unk[item[4]]) * 1000.0) - 5.0) for item in grp)

        # Speed & phase (identical rule to Round 40 P2)
        m_sp = (t_ns >= t0_ns - 100_000_000) & (t_ns <= t1_ns + 100_000_000)
        max_qd = float(np.max(np.abs(dq_arr[m_sp]))) if np.any(m_sp) else float(np.max(np.abs(dq_arr[k_pk])))
        m_post = (t_ns > t1_ns) & (t_ns <= t1_ns + 250_000_000)
        v_pk = float(np.max(np.abs(dq_arr[k_pk])))
        v_post = float(np.min(np.max(np.abs(dq_arr[m_post]), axis=1))) if np.any(m_post) else v_pk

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

        vbc_viol = any((t0_ns - 150_000_000) <= ts <= (t1_ns + 150_000_000) for ts in exec_viol_ns)
        vbc_stop = any((t0_ns - 150_000_000) <= ts <= (t1_ns + 150_000_000) for ts in exec_stop_ns)
        trk_ab = any((t0_ns - 150_000_000) <= ts <= (t1_ns + 150_000_000) for ts in trk_abort_ns)
        exec_trig = bool(vbc_viol or vbc_stop)

        if exec_trig or trk_ab or (ref_speed_pk < 0.02 and max_qd >= 0.30):
            phase = '刹车'
        elif (v_post < 0.65 * max_qd) or (ref_speed_post < 0.50 * max(ref_speed_pk, 0.1)) or (ref_speed_pk < 0.60 * v_pk):
            phase = '减速'
        else:
            phase = '匀速'

        segs.append(dict(
            tag=tag, arm=arm, scene=scene, has_contact_window=has_contact,
            start_sim_s=round(t0_ns / 1e9, 3), end_sim_s=round(t1_ns / 1e9, 3), peak_sim_s=round(t_pk / 1e9, 3),
            peak_tracking_mm=round(pk_mm, 3), max_joint_speed_rad_s=round(max_qd, 3), phase=phase,
            seg_min_unk_center_mm=round(seg_min_unk_mm, 2), unk_at_peak_mm=round(unk_at_pk_mm, 2),
            seg_min_unk_lt_30mm=bool(seg_min_unk_mm < 30.0),
            peak_gt_seg_min_unk_minus_5mm=bool(pk_mm > (seg_min_unk_mm - 5.0)),
            peak_gt_peak_unk_minus_5mm=bool(pk_mm > (unk_at_pk_mm - 5.0)),
            any_t_err_gt_unk_minus_5mm=bool(any_inst_cross),
            exec_check_triggered=exec_trig,
        ))
    return segs


def run_p2():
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
    print(f'R41 P2: scanning all {len(jobs)} windows on {n_workers} workers...', flush=True)
    all_segs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for res in ex.map(_p2_scan_one, jobs, chunksize=4):
            all_segs.extend(res)

    per_arm = {}
    for arm in TEST_ARMS:
        sa = [s for s in all_segs if s['arm'] == arm]
        snc = [s for s in sa if not s['has_contact_window']]
        per_arm[arm] = dict(
            all_windows=dict(
                gt10_segments=len(sa),
                seg_min_unk_lt_30mm=sum(1 for s in sa if s['seg_min_unk_lt_30mm']),
                peak_gt_seg_min_unk_minus_5mm=sum(1 for s in sa if s['peak_gt_seg_min_unk_minus_5mm']),
                peak_gt_peak_unk_minus_5mm=sum(1 for s in sa if s['peak_gt_peak_unk_minus_5mm']),
                any_t_err_gt_unk_minus_5mm=sum(1 for s in sa if s['any_t_err_gt_unk_minus_5mm']),
            ),
            non_contact_only=dict(
                gt10_segments=len(snc),
                seg_min_unk_lt_30mm=sum(1 for s in snc if s['seg_min_unk_lt_30mm']),
                peak_gt_seg_min_unk_minus_5mm=sum(1 for s in snc if s['peak_gt_seg_min_unk_minus_5mm']),
                peak_gt_peak_unk_minus_5mm=sum(1 for s in snc if s['peak_gt_peak_unk_minus_5mm']),
                any_t_err_gt_unk_minus_5mm=sum(1 for s in snc if s['any_t_err_gt_unk_minus_5mm']),
            ),
            contact_window_segments=len(sa) - len(snc),
        )

    p2_dir = OUT41 / 'P2'
    p2_dir.mkdir(parents=True, exist_ok=True)

    # Save CSV & Fig 6 (Peak Tracking Error vs Max Joint Speed, colored by motion phase)
    csv_p = p2_dir / 'fig6_tracking_error_vs_speed.csv'
    phase_en = {'减速': 'Deceleration', '刹车': 'Braking', '匀速': 'Cruise'}
    with csv_p.open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['tag', 'arm', 'scene', 'has_contact_window', 'start_sim_s', 'end_sim_s', 'peak_sim_s',
                     'peak_tracking_mm', 'max_joint_speed_rad_s', 'phase_cn', 'phase_en',
                     'seg_min_unk_center_mm', 'unk_at_peak_mm', 'seg_min_unk_lt_30mm',
                     'peak_gt_seg_min_unk_minus_5mm', 'peak_gt_peak_unk_minus_5mm', 'exec_check_triggered'])
        for s in sorted(all_segs, key=lambda x: x['peak_tracking_mm'], reverse=True):
            w.writerow([
                s['tag'], s['arm'], s['scene'], s['has_contact_window'], s['start_sim_s'], s['end_sim_s'], s['peak_sim_s'],
                s['peak_tracking_mm'], s['max_joint_speed_rad_s'], s['phase'], phase_en[s['phase']],
                s['seg_min_unk_center_mm'], s['unk_at_peak_mm'], s['seg_min_unk_lt_30mm'],
                s['peak_gt_seg_min_unk_minus_5mm'], s['peak_gt_peak_unk_minus_5mm'], s['exec_check_triggered'],
            ])

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    colors = {'减速': '#0072B2', '刹车': '#D55E00', '匀速': '#009E73'}
    markers = {'减速': 'o', '刹车': '^', '匀速': 's'}
    for ph in ('减速', '刹车', '匀速'):
        sub = [s for s in all_segs if s['phase'] == ph]
        xs = [s['max_joint_speed_rad_s'] for s in sub]
        ys = [s['peak_tracking_mm'] for s in sub]
        ax.scatter(xs, ys, c=colors[ph], marker=markers[ph], s=22, alpha=0.68, edgecolors='none', label=f"{phase_en[ph]} (n={len(sub)})", zorder=3)
    # Highlight segments where peak_tracking_mm > seg_min_unk_center_mm - 5.0
    risky = [s for s in all_segs if s['peak_gt_seg_min_unk_minus_5mm']]
    if risky:
        ax.scatter([s['max_joint_speed_rad_s'] for s in risky], [s['peak_tracking_mm'] for s in risky],
                   facecolors='none', edgecolors='black', linewidths=1.1, s=55,
                   label=f"Peak err > d_unk_min - 5 mm (n={len(risky)})", zorder=5)
    ax.axhline(10.0, color='#666666', linestyle='--', linewidth=0.9, label='10 mm Exec-VBC margin')
    ax.set_xlabel('Segment Max Joint Speed (rad/s)')
    ax.set_ylabel('Segment Peak Tracking Error (mm, FK upper bound)')
    ax.set_title(f'Fig 6. Tracking Error (>10 mm Segments, n={len(all_segs)}) vs Max Joint Speed by Motion Phase [Post-Unblinding Exploratory]', fontsize=8.8, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=7.6, loc='upper left')
    fig.tight_layout()
    pdf_p = p2_dir / 'fig6_tracking_error_vs_speed.pdf'
    fig.savefig(pdf_p, bbox_inches='tight')
    plt.close(fig)

    p2_doc = dict(
        round=41,
        stage='P2_tracking_unknown_boundary_exposure',
        analysis_status='解盲后探索性 (post_unblinding_exploratory)',
        generated_beijing=beijing_now(),
        total_segments_all_290=len(all_segs),
        total_segments_non_contact_286=sum(1 for s in all_segs if not s['has_contact_window']),
        per_arm=per_arm,
        fig6_pdf=str(pdf_p),
        fig6_csv=str(csv_p),
        risky_segments_top20=sorted(risky, key=lambda x: x['peak_tracking_mm'] - (x['seg_min_unk_center_mm'] - 5.0), reverse=True)[:20],
    )
    save_json(p2_dir / 'tracking_unknown_boundary_exposure.json', p2_doc)
    print(f'R41_P2_DONE all_segs={len(all_segs)} risky={len(risky)} pdf={pdf_p}', flush=True)


def main():
    run_p1()
    run_p2()
    print('R41_P1_P2_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
