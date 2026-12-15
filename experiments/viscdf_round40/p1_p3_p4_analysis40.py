#!/usr/bin/env python3
"""Round 40 P1 (Paired Time/Wait/RMST), P3 (Near-Miss Exposure & Permutation), and P4 (Map-Rule Quantization).

ALL ANALYSES IN THIS SCRIPT ARE POST-UNBLINDING EXPLORATORY (解盲后探索性).
Primary outcomes are read strictly from frozen Round 39 P5 outputs (unmodified).
"""
import collections
import concurrent.futures
import csv
import io
import json
import math
import os
import random
import statistics
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

CODE40 = Path(__file__).resolve().parent
ROOT = Path('/home/zhicheng/Project/CAREPlanner')
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT39 = STUDY / 'viscdf_round39'
OUT40 = STUDY / 'viscdf_round40'
SEED = 2026112620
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
from cube_measure32 import CENTERS, intersections

TEST_ARMS = ('F3ap', 'F0L', 'Cand-AV-R', 'Cand-AV-O3S', 'Cand-AV-G')
ARM_DISP = {'F3ap': "F3a'", 'F0L': 'F0L', 'Cand-AV-R': 'Cand-AV-R', 'Cand-AV-O3S': 'Cand-AV-O3S', 'Cand-AV-G': 'Cand-AV-G'}

_W_FK = None
_W_URDF = None


def beijing_now():
    return datetime.now(BEIJING).strftime('%Y-%m-%d %H:%M:%S UTC+08:00')


def read_json(p: Path):
    return json.loads(p.read_text(encoding='utf-8'))


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def load_290_results():
    res = {}
    by_slot = {}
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
            assert found is not None
            d = read_json(OUT39 / 'RESULTS' / f'{found}.json')
            res[found] = d
            by_slot[(int(d['layout']), int(d['repeat']), d['arm'])] = d
    assert len(res) == 290
    return res, by_slot


def pct_ci(vals, alpha=0.05):
    if not vals:
        return None, None
    s = sorted(vals)
    n = len(s)
    return float(s[max(0, int(math.floor((alpha / 2.0) * n)))]), float(s[min(n - 1, int(math.floor((1.0 - alpha / 2.0) * n)))])


def scene_boot(scene_ids, stat_fn, *, n_boot=10000, seed=SEED):
    sids = list(scene_ids)
    n = len(sids)
    pt = stat_fn(sids)
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        d = [sids[rng.randrange(n)] for _ in range(n)]
        v = stat_fn(d)
        if v is not None and math.isfinite(v):
            draws.append(float(v))
    lo, hi = pct_ci(draws)
    return dict(
        point=round(float(pt), 4) if (pt is not None and math.isfinite(pt)) else None,
        ci95_lo=round(lo, 4) if lo is not None else None,
        ci95_hi=round(hi, 4) if hi is not None else None,
        valid_boot=len(draws),
        n_boot=n_boot,
    )


def run_p1(by_slot):
    scenes = sorted({k[0] for k in by_slot.keys()})
    assert len(scenes) == 29

    # RMST (failed window = 60.0 s) per arm
    rmst_by_arm = {}
    for idx_a, arm in enumerate(TEST_ARMS):
        by_sc = {sc: [float(by_slot[(sc, rep, arm)]['arrival_sim_s']) if by_slot[(sc, rep, arm)]['reached'] else 60.0 for rep in (1, 2)] for sc in scenes}
        rmst_by_arm[arm] = scene_boot(scenes, lambda sids, m=by_sc: sum(v for s in sids for v in m[s]) / (2.0 * len(sids)), seed=SEED + 100 + idx_a)

    contrasts = []
    for c_idx, other in enumerate(('F0L', 'Cand-AV-R', 'Cand-AV-O3S', 'Cand-AV-G')):
        pairs_by_sc = collections.defaultdict(list)
        all_pairs = []
        for sc in scenes:
            for rep in (1, 2):
                da = by_slot[(sc, rep, 'F3ap')]
                db = by_slot[(sc, rep, other)]
                if da['reached'] and db['reached']:
                    rec = dict(
                        scene=sc, rep=rep,
                        t_a=float(da['arrival_sim_s']), t_b=float(db['arrival_sim_s']),
                        w_a=float(da['near_static_before_success_s']), w_b=float(db['near_static_before_success_s']),
                        s_a=float(da.get('waiting_count') or 0), s_b=float(db.get('waiting_count') or 0),
                    )
                    pairs_by_sc[sc].append(rec)
                    all_pairs.append(rec)
        joint_scenes = sorted(pairs_by_sc.keys())

        def metric_block(ka, kb, seed_base, eps=0.0):
            def med_diff(sids):
                xs = [r[ka] - r[kb] for s in sids for r in pairs_by_sc[s]]
                return float(statistics.median(xs)) if xs else None

            def gm_ratio(sids):
                if eps == 0.0:
                    ls = [math.log(r[ka] / r[kb]) for s in sids for r in pairs_by_sc[s] if r[ka] > 0.0 and r[kb] > 0.0]
                else:
                    ls = [math.log((r[ka] + eps) / (r[kb] + eps)) for s in sids for r in pairs_by_sc[s]]
                return math.exp(sum(ls) / len(ls)) if ls else None

            n_pos = sum(1 for r in all_pairs if r[ka] > 0.0 and r[kb] > 0.0)
            out = dict(
                n_joint_pairs=len(all_pairs),
                n_joint_scenes=len(joint_scenes),
                n_both_positive=n_pos,
                median_diff=scene_boot(joint_scenes, med_diff, seed=seed_base),
                gm_ratio_positive=scene_boot(joint_scenes, gm_ratio, seed=seed_base + 1),
            )
            if eps > 0.0:
                out['gm_ratio_shifted_eps'] = eps
            else:
                # Also compute +1.0 shifted GM ratio when zeros exist (e.g., waiting_count / wait_s)
                if n_pos < len(all_pairs):
                    out['gm_ratio_plus1'] = scene_boot(
                        joint_scenes,
                        lambda sids: math.exp(sum(math.log((r[ka] + 1.0) / (r[kb] + 1.0)) for s in sids for r in pairs_by_sc[s]) / len([r for s in sids for r in pairs_by_sc[s]])) if [r for s in sids for r in pairs_by_sc[s]] else None,
                        seed=seed_base + 2,
                    )
            return out

        # Paired RMST diff (all 29 scenes x 2 reps = 58 pairs)
        rmst_pairs = {sc: [
            (float(by_slot[(sc, rep, 'F3ap')]['arrival_sim_s']) if by_slot[(sc, rep, 'F3ap')]['reached'] else 60.0)
            - (float(by_slot[(sc, rep, other)]['arrival_sim_s']) if by_slot[(sc, rep, other)]['reached'] else 60.0)
            for rep in (1, 2)
        ] for sc in scenes}
        rmst_diff = scene_boot(scenes, lambda sids, m=rmst_pairs: sum(v for s in sids for v in m[s]) / (2.0 * len(sids)), seed=SEED + 500 + c_idx * 20)

        contrasts.append(dict(
            contrast=f"F3a' vs {ARM_DISP[other]}",
            arm_a='F3ap',
            arm_b=other,
            joint_pairs=len(all_pairs),
            joint_scenes=len(joint_scenes),
            arrival_time_s=metric_block('t_a', 't_b', SEED + 200 + c_idx * 30),
            cumulative_wait_s=metric_block('w_a', 'w_b', SEED + 210 + c_idx * 30),
            stall_count=metric_block('s_a', 's_b', SEED + 220 + c_idx * 30),
            rmst_diff_s=rmst_diff,
        ))

    p1 = dict(
        round=40,
        stage='P1_paired_time_wait',
        analysis_status='解盲后探索性 (post_unblinding_exploratory)',
        primary_source='frozen Round 39 P5 (A3/A4/A5 primary definition)',
        generated_beijing=beijing_now(),
        rmst_60s_by_arm=rmst_by_arm,
        contrasts=contrasts,
    )
    save_json(OUT40 / 'P1/paired_time_wait_rmst.json', p1)
    print('R40_P1_DONE contrasts=4', flush=True)
    return p1


def _init_p3_worker():
    global _W_FK, _W_URDF
    _W_FK = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    _W_URDF = sm.dense_urdf_surface_points(sf.FROZEN_URDF)


def _cube_surface_dist_m(fk, urdf_pts, q, cid):
    vc = CENTERS[int(cid)]
    best = 1e9
    for lk in sf.MOVING_LINKS:
        T = fk.link_pose(lk, q)
        pw = urdf_pts[lk] @ T[:3, :3].T + T[:3, 3]
        excess = np.maximum(np.abs(pw - vc) - 0.025, 0.0)
        d = float(np.linalg.norm(excess, axis=1).min())
        if d < best:
            best = d
            if best == 0.0:
                return 0.0
    return best


def _p3_scan_window(args):
    tag, arm, layout = args
    fk = _W_FK
    urdf_pts = _W_URDF
    zpath = OUT39 / 'paper_windows/round39' / f'{tag}.zip'
    if zpath.is_file():
        with zipfile.ZipFile(zpath) as zf:
            with np.load(io.BytesIO(zf.read('window/physical_distances.npz'))) as npz:
                t_ns = np.array(npz['t_ns'], dtype=np.int64)
                q_arr = np.array(npz['q'], dtype=np.float64)
                dq_arr = np.array(npz['dq'], dtype=np.float64)
                d_unk = np.array(npz['distance_signed_m'], dtype=np.float64)
                cells = np.array(npz['cell'], dtype=np.int32)
    else:
        wdir = OUT39 / 'windows' / tag
        with np.load(wdir / 'physical_distances.npz') as npz:
            t_ns = np.array(npz['t_ns'], dtype=np.int64)
            q_arr = np.array(npz['q'], dtype=np.float64)
            dq_arr = np.array(npz['dq'], dtype=np.float64)
            d_unk = np.array(npz['distance_signed_m'], dtype=np.float64)
            cells = np.array(npz['cell'], dtype=np.int32)

    # Stride 10 samples (~5 ms, since physical_distances.npz has 2 samples/ms = 0.5 ms avg spacing);
    # integrate exact elapsed time from t_ns timestamps so armed_total_s matches exact window duration (<= 60.0 s).
    step = 10
    ks = np.arange(0, len(t_ns), step)
    if len(ks) >= 2:
        dts = np.diff(t_ns[ks]) * 1e-9
        dts = np.append(dts, float(np.median(dts)))
    elif len(ks) == 1:
        dts = np.array([0.005], dtype=np.float64)
    else:
        dts = np.array([], dtype=np.float64)
    moving_total_s = 0.0
    armed_total_s = float(np.sum(dts))
    mov_le50_s = 0.0
    all_le50_s = 0.0
    inside_all_s = 0.0
    inside_mov_s = 0.0

    for idx_k, k in enumerate(ks):
        dt = float(dts[idx_k])
        is_mov = float(np.max(np.abs(dq_arr[k]))) >= 0.01
        if is_mov:
            moving_total_s += dt
        dc = float(d_unk[k])
        if dc > 0.0934:  # 50mm + 25*sqrt(3)mm => cannot be within 50mm of cube
            continue
        if dc <= 0.050:
            # Guaranteed <= 50mm from cube surface (since cube contains center)
            all_le50_s += dt
            if is_mov:
                mov_le50_s += dt
            if dc <= 0.0434:
                d_surf = _cube_surface_dist_m(fk, urdf_pts, q_arr[k], int(cells[k]))
                if d_surf == 0.0:
                    inside_all_s += dt
                    if is_mov:
                        inside_mov_s += dt
        else:
            d_surf = _cube_surface_dist_m(fk, urdf_pts, q_arr[k], int(cells[k]))
            if d_surf <= 0.050:
                all_le50_s += dt
                if is_mov:
                    mov_le50_s += dt
                if d_surf == 0.0:
                    inside_all_s += dt
                    if is_mov:
                        inside_mov_s += dt

    return dict(
        tag=tag, arm=arm, layout=layout,
        armed_total_s=round(armed_total_s, 3),
        moving_total_s=round(moving_total_s, 3),
        moving_le50mm_cube_s=round(mov_le50_s, 3),
        armed_le50mm_cube_s=round(all_le50_s, 3),
        inside_cube_armed_s=round(inside_all_s, 3),
        inside_cube_moving_s=round(inside_mov_s, 3),
    )


def run_p3(res_by_tag):
    jobs = [(tag, d['arm'], int(d['layout'])) for tag, d in sorted(res_by_tag.items())]
    n_workers = min(12, os.cpu_count() or 4)
    print(f'P3: scanning exposure across {len(jobs)} windows on {n_workers} workers...', flush=True)
    win_exp = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_p3_worker) as ex:
        for r in ex.map(_p3_scan_window, jobs, chunksize=5):
            win_exp[r['tag']] = r

    q_events = sf.load_q_class_events(OUT39)
    c_events = sf.load_contact_events(OUT39)
    q_near_tags = {e['tag'] for e in q_events}
    q_contact_tags = {e['tag'] for e in c_events if (e.get('classification') == 'Q_CONTACT' or e.get('category') == 'q_contact')}
    q_all_tags = q_near_tags | q_contact_tags

    scenes = sorted({int(d['layout']) for d in res_by_tag.values()})
    per_arm = {}
    for arm in TEST_ARMS:
        tags = [t for t, d in res_by_tag.items() if d['arm'] == arm]
        mov50 = sum(win_exp[t]['moving_le50mm_cube_s'] for t in tags)
        all50 = sum(win_exp[t]['armed_le50mm_cube_s'] for t in tags)
        in_all = sum(win_exp[t]['inside_cube_armed_s'] for t in tags)
        in_mov = sum(win_exp[t]['inside_cube_moving_s'] for t in tags)
        qn = sum(1 for t in tags if t in q_near_tags)
        qc = sum(1 for t in tags if t in q_contact_tags)
        qa = qn + qc
        per_arm[arm] = dict(
            windows=len(tags),
            moving_le50mm_cube_total_s=round(mov50, 2),
            moving_le50mm_cube_per_win_mean_s=round(mov50 / len(tags), 3),
            armed_le50mm_cube_total_s=round(all50, 2),
            inside_cube_total_s=round(in_all, 2),
            inside_cube_per_win_mean_s=round(in_all / len(tags), 3),
            inside_cube_moving_total_s=round(in_mov, 2),
            q_near_events=qn,
            q_contact_events=qc,
            q_total_events=qa,
            q_near_per_100s_mov50=round(100.0 * qn / mov50, 4) if mov50 > 0 else None,
            q_total_per_100s_mov50=round(100.0 * qa / mov50, 4) if mov50 > 0 else None,
            q_near_per_100s_inside=round(100.0 * qn / in_all, 4) if in_all > 0 else None,
        )

    # Scene-clustered permutation tests (10,000 perms, permuting arm labels within each of the 29 scenes)
    # Build per-scene per-arm table of (q_near, q_total, mov50_s, in_s)
    sc_arm = {}
    for sc in scenes:
        for arm in TEST_ARMS:
            tags = [t for t, d in res_by_tag.items() if int(d['layout']) == sc and d['arm'] == arm]
            sc_arm[(sc, arm)] = dict(
                qn=sum(1 for t in tags if t in q_near_tags),
                qa=sum(1 for t in tags if t in q_all_tags),
                mov50=sum(win_exp[t]['moving_le50mm_cube_s'] for t in tags),
                in_s=sum(win_exp[t]['inside_cube_armed_s'] for t in tags),
            )

    def perm_test_pair(arm_a, arm_b, metric_key='qn', n_perm=10000, seed=SEED + 700):
        obs = sum(sc_arm[(sc, arm_a)][metric_key] - sc_arm[(sc, arm_b)][metric_key] for sc in scenes)
        rng = random.Random(seed)
        ge = 0
        for _ in range(n_perm):
            s = 0.0
            for sc in scenes:
                d = sc_arm[(sc, arm_a)][metric_key] - sc_arm[(sc, arm_b)][metric_key]
                s += d if rng.random() < 0.5 else -d
            if abs(s) >= abs(obs) - 1e-12:
                ge += 1
        return dict(arm_a=arm_a, arm_b=arm_b, metric=metric_key, obs_diff=obs, p_perm_two_sided=round((ge + 1) / (n_perm + 1), 5), n_perm=n_perm)

    def perm_test_groups(g1, g2, use_rate=False, metric_key='qn', n_perm=10000, seed=SEED + 750):
        all_g = list(g1) + list(g2)
        k1 = len(g1)
        def stat(assign):
            q1 = sum(sc_arm[(sc, a)][metric_key] for sc in scenes for a in assign[sc][:k1])
            q2 = sum(sc_arm[(sc, a)][metric_key] for sc in scenes for a in assign[sc][k1:])
            if not use_rate:
                return (q1 / k1) - (q2 / (len(all_g) - k1))
            e1 = sum(sc_arm[(sc, a)]['mov50'] for sc in scenes for a in assign[sc][:k1])
            e2 = sum(sc_arm[(sc, a)]['mov50'] for sc in scenes for a in assign[sc][k1:])
            return (100.0 * q1 / e1 if e1 > 0 else 0.0) - (100.0 * q2 / e2 if e2 > 0 else 0.0)
        obs_assign = {sc: list(all_g) for sc in scenes}
        obs = stat(obs_assign)
        rng = random.Random(seed)
        ge = 0
        for _ in range(n_perm):
            pa = {}
            for sc in scenes:
                lst = list(all_g)
                rng.shuffle(lst)
                pa[sc] = lst
            if abs(stat(pa)) >= abs(obs) - 1e-12:
                ge += 1
        return dict(
            group1=list(g1), group2=list(g2), metric=metric_key, exposure_adjusted_rate=use_rate,
            obs_diff=round(float(obs), 4), p_perm_two_sided=round((ge + 1) / (n_perm + 1), 5), n_perm=n_perm,
        )

    perm_tests = dict(
        f3ap_vs_cavr_q_near=perm_test_pair('F3ap', 'Cand-AV-R', 'qn', seed=SEED + 701),
        f3ap_vs_cavo_q_near=perm_test_pair('F3ap', 'Cand-AV-O3S', 'qn', seed=SEED + 702),
        f3ap_vs_cavo_q_total=perm_test_pair('F3ap', 'Cand-AV-O3S', 'qa', seed=SEED + 703),
        viscdf_vs_nonviscdf_q_near_count=perm_test_groups(('F3ap', 'F0L', 'Cand-AV-G'), ('Cand-AV-R', 'Cand-AV-O3S'), use_rate=False, metric_key='qn', seed=SEED + 710),
        viscdf_vs_nonviscdf_q_near_rate=perm_test_groups(('F3ap', 'F0L', 'Cand-AV-G'), ('Cand-AV-R', 'Cand-AV-O3S'), use_rate=True, metric_key='qn', seed=SEED + 711),
        viscdf_vs_nonviscdf_q_total_rate=perm_test_groups(('F3ap', 'F0L', 'Cand-AV-G'), ('Cand-AV-R', 'Cand-AV-O3S'), use_rate=True, metric_key='qa', seed=SEED + 712),
    )

    # Scene-level correlation: near-miss events vs 3s visibility rate
    def vis_rate(tags):
        s = sum(int((res_by_tag[t].get('selected_sensor_3s') or {}).get('seen') or 0) for t in tags)
        o = sum(int((res_by_tag[t].get('selected_sensor_3s') or {}).get('observed') or 0) for t in tags)
        return (s / o) if o > 0 else None

    # (a) 29 scenes: total Q near-miss count vs scene overall 3s visibility rate
    sc_q, sc_v = [], []
    for sc in scenes:
        ts = [t for t, d in res_by_tag.items() if int(d['layout']) == sc]
        vr = vis_rate(ts)
        if vr is not None:
            sc_q.append(sum(1 for t in ts if t in q_near_tags))
            sc_v.append(vr)
    sp_sc = spearmanr(sc_v, sc_q)
    pr_sc = pearsonr(sc_v, sc_q)

    # (b) 145 arm x scene cells (where observed > 0)
    as_q, as_v = [], []
    for sc in scenes:
        for arm in TEST_ARMS:
            ts = [t for t, d in res_by_tag.items() if int(d['layout']) == sc and d['arm'] == arm]
            vr = vis_rate(ts)
            if vr is not None:
                as_q.append(sum(1 for t in ts if t in q_near_tags))
                as_v.append(vr)
    sp_as = spearmanr(as_v, as_q)
    pr_as = pearsonr(as_v, as_q)

    # (c) 29 scenes within non-VisCDF arms (AV-R + AV-O3S)
    nv_q, nv_v = [], []
    for sc in scenes:
        ts = [t for t, d in res_by_tag.items() if int(d['layout']) == sc and d['arm'] in ('Cand-AV-R', 'Cand-AV-O3S')]
        vr = vis_rate(ts)
        if vr is not None:
            nv_q.append(sum(1 for t in ts if t in q_near_tags))
            nv_v.append(vr)
    sp_nv = spearmanr(nv_v, nv_q)
    pr_nv = pearsonr(nv_v, nv_q)

    p3 = dict(
        round=40,
        stage='P3_exposure_adjusted_nearmiss',
        analysis_status='解盲后探索性 (post_unblinding_exploratory)',
        generated_beijing=beijing_now(),
        per_arm=per_arm,
        scene_clustered_permutation_tests=perm_tests,
        visibility_3s_vs_nearmiss_correlation=dict(
            scene_level_29scenes=dict(n=len(sc_q), spearman_rho=round(float(sp_sc.correlation), 4), spearman_p=round(float(sp_sc.pvalue), 5), pearson_r=round(float(pr_sc[0]), 4), pearson_p=round(float(pr_sc[1]), 5)),
            arm_x_scene_145cells=dict(n=len(as_q), spearman_rho=round(float(sp_as.correlation), 4), spearman_p=round(float(sp_as.pvalue), 5), pearson_r=round(float(pr_as[0]), 4), pearson_p=round(float(pr_as[1]), 5)),
            nonviscdf_29scenes=dict(n=len(nv_q), spearman_rho=round(float(sp_nv.correlation), 4), spearman_p=round(float(sp_nv.pvalue), 5), pearson_r=round(float(pr_nv[0]), 4), pearson_p=round(float(pr_nv[1]), 5)),
        ),
        per_window_exposure=win_exp,
    )
    save_json(OUT40 / 'P3/nearmiss_exposure_analysis.json', p3)
    print('R40_P3_DONE', flush=True)
    return p3


def run_p4(res_by_tag):
    fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    urdf_pts = sm.dense_urdf_surface_points(sf.FROZEN_URDF)
    retained_tags = sorted(
        tag for tag in res_by_tag
        if (OUT39 / 'windows' / tag / 'native_original.zip').is_file()
    )
    print(f'P4: analyzing {len(retained_tags)} retained full-map windows...', flush=True)

    bins = {
        '<10mm': dict(instances=0, unique_scene_cids=set(), near50_cube=0, near50_center=0, center_inside_box=0),
        '10-25mm': dict(instances=0, unique_scene_cids=set(), near50_cube=0, near50_center=0, center_inside_box=0),
        '25-50mm': dict(instances=0, unique_scene_cids=set(), near50_cube=0, near50_center=0, center_inside_box=0),
    }
    per_win_rows = []
    world_cache = {}

    for tag in retained_tags:
        d = res_by_tag[tag]
        sc = int(d['layout'])
        wdir = OUT39 / 'windows' / tag
        wo = read_json(wdir / 'world_observer.json')
        wp = wo['source_world']
        if wp not in world_cache:
            world_cache[wp] = sf.parse_world_file(Path(wp))
        w = world_cache[wp]
        sources = sf._resolve_raw_sources(tag, wdir)
        grids, _ = sf._load_native_grids_from_sources(sources)
        tc = read_json(OUT39 / 'windows/timing' / tag / 'task_clock.json')
        a_ns = int(tc['arm_clock_ns'])
        c_ns = int(tc.get('cutoff_ros_ns') or (a_ns + 60_000_000_000))

        cell_to_objs = collections.defaultdict(set)
        for x in intersections(w):
            if x['name'] != 'physical_ground':
                cell_to_objs[int(x['cell'])].add(x['name'])
        b_ids = np.array(sorted(cell_to_objs.keys()), dtype=int)
        seen_f = np.zeros(len(b_ids), dtype=bool)
        for st, _, state, _ in grids:
            if a_ns <= st <= c_ns:
                seen_f |= (state[b_ids] == 1)
        free_cids = [int(c) for c in b_ids[seen_f]]

        # Load trajectory q samples (every 20 ms across armed window)
        zpath = OUT39 / 'paper_windows/round39' / f'{tag}.zip'
        if zpath.is_file():
            with zipfile.ZipFile(zpath) as zf:
                with np.load(io.BytesIO(zf.read('window/physical_distances.npz'))) as npz:
                    q_arr = np.array(npz['q'], dtype=np.float64)
        else:
            with np.load(wdir / 'physical_distances.npz') as npz:
                q_arr = np.array(npz['q'], dtype=np.float64)

        # Precompute link surface clouds along trajectory at 40ms stride (1500 frames) for exact proximity check
        q_sub = q_arr[::40]
        # Store per-frame bounding spheres/points for fast exact distance to each free_cid
        if free_cids:
            free_centers = np.array([CENTERS[c] for c in free_cids], dtype=np.float64)
            min_cube_d = np.full(len(free_cids), 1e9, dtype=np.float64)
            min_ctr_d = np.full(len(free_cids), 1e9, dtype=np.float64)
            for q in q_sub:
                for lk in sf.MOVING_LINKS:
                    T = fk.link_pose(lk, q)
                    pw = urdf_pts[lk] @ T[:3, :3].T + T[:3, 3]
                    # Center distance & cube distance to each free cell
                    # Fast AABB cull for this link
                    pmin, pmax = pw.min(axis=0), pw.max(axis=0)
                    for idx_c, vc in enumerate(free_centers):
                        if min_cube_d[idx_c] == 0.0 and min_ctr_d[idx_c] <= 0.05:
                            continue
                        # Quick AABB check against vc +/- (0.025 + current best)
                        gap = np.maximum(0.0, np.maximum(pmin - (vc + 0.025), (vc - 0.025) - pmax))
                        if float(np.linalg.norm(gap)) >= max(min_cube_d[idx_c], 0.055) and float(np.linalg.norm(gap)) >= min_ctr_d[idx_c]:
                            continue
                        diff = np.abs(pw - vc)
                        dc = float(np.linalg.norm(diff, axis=1).min())
                        if dc < min_ctr_d[idx_c]:
                            min_ctr_d[idx_c] = dc
                        exc = np.maximum(diff - 0.025, 0.0)
                        ds = float(np.linalg.norm(exc, axis=1).min())
                        if ds < min_cube_d[idx_c]:
                            min_cube_d[idx_c] = ds

            w_bins = collections.Counter()
            w_near = collections.Counter()
            for idx_c, cid in enumerate(free_cids):
                # Take max protrusion across any overlapping boxes on this cid
                best_pr = max(
                    (sf._box_protrusion_into_voxel_mm(w, oname, cid) for oname in sorted(cell_to_objs[cid])),
                    key=lambda x: float(x['protrusion_depth_mm']),
                )
                pm = float(best_pr['protrusion_depth_mm'])
                bname = '<10mm' if pm < 10.0 else ('10-25mm' if pm <= 25.0 else '25-50mm')
                bins[bname]['instances'] += 1
                bins[bname]['unique_scene_cids'].add((sc, cid))
                if best_pr.get('voxel_center_inside_box'):
                    bins[bname]['center_inside_box'] += 1
                w_bins[bname] += 1
                if min_cube_d[idx_c] <= 0.050:
                    bins[bname]['near50_cube'] += 1
                    w_near[bname] += 1
                if min_ctr_d[idx_c] <= 0.050:
                    bins[bname]['near50_center'] += 1
            per_win_rows.append(dict(tag=tag, arm=d['arm'], scene=sc, free_box_cells=len(free_cids), bins=dict(w_bins), near50_cube_bins=dict(w_near)))
        else:
            per_win_rows.append(dict(tag=tag, arm=d['arm'], scene=sc, free_box_cells=0, bins={}, near50_cube_bins={}))

    bin_table = {}
    tot_inst = sum(v['instances'] for v in bins.values())
    tot_near_cube = sum(v['near50_cube'] for v in bins.values())
    tot_near_ctr = sum(v['near50_center'] for v in bins.values())
    for k, v in bins.items():
        bin_table[k] = dict(
            instances=v['instances'],
            share_pct=round(100.0 * v['instances'] / tot_inst, 2) if tot_inst else 0.0,
            unique_scene_cells=len(v['unique_scene_cids']),
            center_inside_box_count=v['center_inside_box'],
            within_50mm_of_path_cube=v['near50_cube'],
            within_50mm_of_path_cube_pct=round(100.0 * v['near50_cube'] / v['instances'], 2) if v['instances'] else 0.0,
            within_50mm_of_path_center=v['near50_center'],
        )
    p4 = dict(
        round=40,
        stage='P4_map_rule_quantization',
        analysis_status='解盲后探索性 (post_unblinding_exploratory)',
        generated_beijing=beijing_now(),
        retained_full_map_windows=len(retained_tags),
        retained_windows_with_nonzero_free_box=sum(1 for r in per_win_rows if r['free_box_cells'] > 0),
        total_free_box_cell_instances=tot_inst,
        total_within_50mm_of_path_cube=tot_near_cube,
        total_within_50mm_of_path_center=tot_near_ctr,
        bins=bin_table,
        per_window=per_win_rows,
    )
    save_json(OUT40 / 'P4/map_rule_quantization.json', p4)
    print(f'R40_P4_DONE windows={len(retained_tags)} total_instances={tot_inst} near50_cube={tot_near_cube}', flush=True)
    return p4


def main():
    res_by_tag, by_slot = load_290_results()
    if '--p3-only' in sys.argv:
        run_p3(res_by_tag)
        print('R40_P3_ONLY_DONE', flush=True)
        return
    run_p1(by_slot)
    run_p3(res_by_tag)
    run_p4(res_by_tag)
    print('R40_P1_P3_P4_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
