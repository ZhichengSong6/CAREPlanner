#!/usr/bin/env python3
"""Round 39 P5 Frozen One-Shot Test-Set Analysis Script (Preregistered & Locked BEFORE Test Access).

Reads ONLY completed full 5-arm scene blocks from:
  - STUDY/viscdf_round39/RESULTS/
  - STUDY/viscdf_round39/paper_windows/round39/
  - STUDY/viscdf_round39/PREREG/test_strata_locked.json
  - STUDY/viscdf_round39/DR/test_order_registration.json
  - STUDY/viscdf_round39/PREREG/prereg_lock.json
  - STUDY/viscdf_round39/TESTLOG/test_file_access.jsonl

Handles clean block-level truncation automatically (excludes any partial <5-arm block).
Computes and writes STUDY/viscdf_round39/P5/test_final_analysis.json:
  1. Main Table (5 arms: F3a', F0L, Cand-AV-R, Cand-AV-O3S, Cand-AV-G):
       - Overall arrival rate & scene-mean arrival rate + 10,000-rep scene-cluster bootstrap 95% CI
       - Median arrival time (arrived windows) + 10,000-rep scene-cluster bootstrap 95% CI
       - Median cumulative wait (all & arrived windows) + 10,000-rep scene-cluster bootstrap 95% CI
       - 3s selected-sensor visibility rate (seen / observed) + 10,000-rep scene-cluster bootstrap 95% CI
  2. Hypothesis Tests (analysis unit = scene, averaging completed repeats per scene into {0.0, 0.5, 1.0}):
       - Sole Primary Test: F3a' vs F0L arrival rate (exact two-sided sign test, scene-mean diff + 95% CI,
         window discordant pairs, plus secondary metric paired diffs)
       - 4 Secondary Tests with Holm-Bonferroni correction across the 4 secondary arrival-rate tests:
         (F3a' vs Cand-AV-R, F3a' vs Cand-AV-O3S, F3a' vs Cand-AV-G, Cand-AV-O3S vs Cand-AV-R)
         reporting p_raw, p_holm, scene-mean diff + 95% CI, window discordant pairs, and secondary metric
         paired diffs (joint arrival-time GM ratio + 95% CI, cumulative wait diff + 95% CI, 3s visibility diff + 95% CI)
  3. Stratified Results (Hard vs Easy from test_strata_locked.json):
       - Per-arm arrival rate per stratum + F3a' vs F0L paired comparison per stratum
  4. Per-Arm Failure Bottleneck Proportions (deterministic 6-category R38/P1 taxonomy summing to 100%)
  5. Full Safety, FREEZE, NOPEEK, TESTLOG, NOLEAK, Disk, Cap, and Monitor Audit.

Usage:
  python3 p5_test_analysis39.py               # Run frozen analysis on STUDY/viscdf_round39
  python3 p5_test_analysis39.py --self-test   # Dry-test on synthetic 5-arm x 29-scene x 2-rep data (0 real test reads)
"""
import argparse
import collections
import csv
import io
import json
import math
import random
import re
import statistics
import sys
import tempfile
import time
import zipfile
from datetime import datetime
from math import comb
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
for _p in reversed((
    CODE,
    CODE.parent / 'viscdf_round38',
    CODE.parent / 'viscdf_round37',
    CODE.parent / 'viscdf_round36',
    CODE.parent / 'viscdf_round35',
    CODE.parent / 'viscdf_round34',
)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common39 import (
    BEIJING,
    DISK_HARD_STOP_BYTES,
    DISK_MAX_PRELAUNCH_BYTES,
    FORMAL_LIMIT,
    MONITOR,
    NONFORMAL_LIMIT,
    OUT as DEFAULT_OUT,
    ROOT,
    SEED,
    beijing_now,
    read,
    save,
    sha,
)

TEST_ARMS = ('F3ap', 'F0L', 'Cand-AV-R', 'Cand-AV-O3S', 'Cand-AV-G')
ARM_DISPLAY = {
    'F3ap': "F3a'",
    'F0L': 'F0L',
    'Cand-AV-R': 'Cand-AV-R',
    'Cand-AV-O3S': 'Cand-AV-O3S',
    'Cand-AV-G': 'Cand-AV-G',
}
EXPECTED_TEST_MANIFESTS = {
    'F3ap': ('native_F3ap_scope2.json', '22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab'),
    'F0L': ('native_F0L_scope2.json', '34d54e811a44e36443ff3a85fc7a8c4f3483f9dc8726c7cebb901ededcae6fe9'),
    'Cand-AV-R': ('native_Cand-AV-R_scope2.json', '365e54b5c0cb8240448f78ddf63bb01761ee154a0657f6df88895a4fed88e905'),
    'Cand-AV-O3S': ('native_Cand-AV-O3S_scope2.json', '3c223cacd7dd9ef69ac507019e504f4a179d44e947c3a675d555d84a4751a43a'),
    'Cand-AV-G': ('native_Cand-AV-G_scope2.json', 'c9a587c356e7fdd3ce78ad601574138a04d9807dfc46e8de5902f3a15b880127'),
}
EXPECTED_CONTROLLER_PREFIX = 'eb5c9ab8'
EXPECTED_V1_SHA = '4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002'

PRIMARY_CONTRAST = ('F3ap', 'F0L')
SECONDARY_CONTRASTS = (
    ('F3ap', 'Cand-AV-R'),
    ('F3ap', 'Cand-AV-O3S'),
    ('F3ap', 'Cand-AV-G'),
    ('Cand-AV-O3S', 'Cand-AV-R'),
)
BOTTLENECK_CATEGORIES = (
    '找到但跟不上',
    '被拒',
    'VisCDF 等看',
    'REPAIR',
    '超时',
    '其他',
)
FIELD_RE = re.compile(r'(\w+)=([^\s]+)')


def wall_ns_to_beijing(wns):
    if wns is None:
        return None
    return datetime.fromtimestamp(int(wns) / 1e9, tz=BEIJING).strftime('%Y-%m-%d %H:%M:%S %Z')


def exact_two_sided_sign_p(wins: int, losses: int) -> float:
    n = int(wins) + int(losses)
    if n == 0:
        return 1.0
    k = min(int(wins), int(losses))
    p = 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, p))


def holm_bonferroni(p_values):
    """Step-down Holm-Bonferroni adjusted p-values in original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def percentile_ci(samples, alpha=0.05):
    if not samples:
        return None, None
    s = sorted(samples)
    n = len(s)
    lo_idx = min(n - 1, max(0, int(math.floor((alpha / 2.0) * n))))
    hi_idx = min(n - 1, max(0, int(math.floor((1.0 - alpha / 2.0) * n))))
    return float(s[lo_idx]), float(s[hi_idx])


def bootstrap_scene_cluster(scene_ids, stat_fn, *, n_boot=10000, seed=SEED):
    """Resample scenes with replacement (preserving within-scene repeat cluster) and apply stat_fn."""
    sids = list(scene_ids)
    n = len(sids)
    if n == 0:
        return dict(point=None, ci95_lo=None, ci95_hi=None, n_scenes=0, n_boot=n_boot, valid_boot=0, seed=seed)
    point = stat_fn(sids)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        draw = [sids[rng.randrange(n)] for _ in range(n)]
        v = stat_fn(draw)
        if v is not None and math.isfinite(v):
            vals.append(float(v))
    lo, hi = percentile_ci(vals)
    return dict(
        point=float(point) if point is not None and math.isfinite(point) else None,
        ci95_lo=lo,
        ci95_hi=hi,
        n_scenes=n,
        n_boot=n_boot,
        valid_boot=len(vals),
        seed=seed,
    )


def tag_for_row(row, attempt=1):
    sc_code = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd', 'nonblocking_box': 'n'}[row['scene']]
    stem = f"c6{10 + row['round']}{row['group'].lower()}{row['case']}{sc_code}{row['repeat']}"
    return stem + (f'retry{attempt - 1}' if attempt > 1 else '')


def resolve_completed_tag(out_dir: Path, row, max_attempts=6):
    """Find the final completed/qualified tag for a preregistered test slot (preferring latest attempt if rerun)."""
    found = None
    for att in range(1, max_attempts + 1):
        tag = tag_for_row(row, att)
        res_p = out_dir / 'RESULTS' / f'{tag}.json'
        ret_p = out_dir / 'DK/window_retention' / f'{tag}.json'
        if res_p.is_file() and ret_p.is_file():
            found = tag
    return found


def _extract_failure_telemetry_from_zip(out_dir: Path, tag: str, res: dict):
    """Extract regime durations, LP event counts, and task_uncertified count from retained core zip."""
    zip_path = out_dir / 'paper_windows/round39' / f'{tag}.zip'
    if not zip_path.is_file():
        return dict(
            zip_present=False,
            NORMAL_s=0.0,
            REPAIR_s=0.0,
            PROBE_NORMAL_s=0.0,
            wait_vis=0,
            scp_failed=0,
            task_uncertified=0,
        )

    reg_dur = collections.Counter()
    lp_counts = collections.Counter()
    task_uncertified = 0
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        if 'window/result.json' not in names:
            return dict(
                zip_present=True,
                NORMAL_s=0.0,
                REPAIR_s=0.0,
                PROBE_NORMAL_s=0.0,
                wait_vis=0,
                scp_failed=0,
                task_uncertified=0,
            )
        wres = json.loads(zf.read('window/result.json').decode('utf-8'))
        arm_ns = int(wres['clock']['arm_clock_ns'])
        cutoff_ns = int(wres['clock']['cutoff_ros_ns'])

        if 'native/regime_summary.csv' in names:
            prev_t = arm_ns
            prev_s = None
            for row in csv.DictReader(io.StringIO(zf.read('native/regime_summary.csv').decode('utf-8', errors='replace'))):
                ts_s = row.get('%time')
                if not ts_s:
                    continue
                ts = int(ts_s)
                kv = dict(FIELD_RE.findall(row.get('field.data', '')))
                st = kv.get('state', 'UNKNOWN')
                if ts <= arm_ns:
                    prev_s = st
                    continue
                if ts > cutoff_ns:
                    break
                if prev_s is not None:
                    reg_dur[prev_s] += (ts - prev_t) / 1e9
                prev_t = ts
                prev_s = st
            if prev_s is not None and cutoff_ns > prev_t:
                reg_dur[prev_s] += (cutoff_ns - prev_t) / 1e9

        if 'native/local_planner_summary.csv' in names:
            for row in csv.DictReader(io.StringIO(zf.read('native/local_planner_summary.csv').decode('utf-8', errors='replace'))):
                ts_s = row.get('%time')
                if not ts_s:
                    continue
                ts = int(ts_s)
                if not (arm_ns <= ts <= cutoff_ns):
                    continue
                kv = dict(FIELD_RE.findall(row.get('field.data', '')))
                ev = kv.get('event', '')
                if ev:
                    lp_counts[ev] += 1

        if 'native/task_uncertified.csv' in names:
            for row in csv.DictReader(io.StringIO(zf.read('native/task_uncertified.csv').decode('utf-8', errors='replace'))):
                ts_s = row.get('%time')
                if not ts_s:
                    continue
                ts = int(ts_s)
                if arm_ns <= ts <= cutoff_ns:
                    task_uncertified += 1

    return dict(
        zip_present=True,
        NORMAL_s=float(reg_dur.get('NORMAL', 0.0)),
        REPAIR_s=float(reg_dur.get('REPAIR', 0.0)),
        PROBE_NORMAL_s=float(reg_dur.get('PROBE_NORMAL', 0.0)),
        wait_vis=int(lp_counts.get('waiting_visibility_obligation', 0)),
        scp_failed=int(lp_counts.get('scp_failed', 0)),
        task_uncertified=int(task_uncertified),
    )


def classify_failure_bottleneck(out_dir: Path, tag: str, res: dict):
    """Deterministic 6-category failure bottleneck classification (aligned 4/4 with P1 R38 F3a' audit)."""
    if res.get('reached'):
        return None, 'arrived'

    tel = _extract_failure_telemetry_from_zip(out_dir, tag, res)
    p2 = res.get('p2_cpp') or {}
    rej = res.get('rejection_stats') or {}
    by_gate = rej.get('by_safety_gate') or {}

    nl_holds = int(p2.get('p2_occ_nonlinear_exhausted_hold_count') or 0)
    lip_holds = int(p2.get('p2_occ_lipschitz_exhausted_hold_count') or 0)
    tot_rej = int(rej.get('total_final_rejections') or 0)
    occ_rej = int(by_gate.get('gcdf_occupied') or rej.get('gcdf_occupied_rejections') or 0)
    vbc_rej = int(by_gate.get('vbc') or 0)
    hold = str(res.get('last_hold_type') or '')
    hold_l = hold.lower()
    last_prog = res.get('last_progress_s')
    first_motion = res.get('first_motion_s')

    normal_s = tel['NORMAL_s']
    repair_s = tel['REPAIR_s']
    wait_vis = tel['wait_vis']
    scp_failed = tel['scp_failed']
    uncert = tel['task_uncertified']

    exhausted_holds = (
        'p2_occ_nonlinear_recheck_exhausted_hold',
        'p2_occ_lipschitz_exhausted_hold',
        'state_evidence_retry_exhausted_hold',
    )

    # 1. 超时: still making measurable progress near the 60s cutoff without an exhausted hold
    if last_prog is not None and float(last_prog) >= 55.0 and hold not in exhausted_holds:
        return '超时', f'last_progress_s={float(last_prog):.2f}s >= 55s'

    # 2. VisCDF 等看: visibility obligation wait dominates
    if wait_vis >= 25 or any(k in hold_l for k in ('visibility', 'viewpoint')):
        return 'VisCDF 等看', f'wait_vis={wait_vis}, REPAIR_s={repair_s:.2f}s, hold={hold or None}'

    # 3. 找到但跟不上: P2 QP/SCP nonlinear/Lipschitz exhausted hold or NORMAL-dominant SCP/uncertified stall
    if nl_holds >= 1 or lip_holds >= 1 or hold in ('p2_occ_nonlinear_recheck_exhausted_hold', 'p2_occ_lipschitz_exhausted_hold'):
        return '找到但跟不上', f'nl_holds={nl_holds}, lip_holds={lip_holds}, NORMAL_s={normal_s:.2f}s, hold={hold or None}'
    if normal_s >= 30.0 and (scp_failed >= 1 or uncert >= 1):
        return '找到但跟不上', f'NORMAL_s={normal_s:.2f}s, scp_failed={scp_failed}, uncert={uncert}'

    # 4. 被拒: heavy final-checker rejection wall (gcdf_occupied or gcdf_occupied+vbc in non-REPAIR-trapped window)
    if tot_rej >= 10 and occ_rej >= 10 and (occ_rej / tot_rej) >= 0.50:
        return '被拒', f'gcdf_occ={occ_rej}/{tot_rej} ({occ_rej / tot_rej:.1%})'
    if tot_rej >= 10 and ((occ_rej + vbc_rej) / tot_rej) >= 0.70 and repair_s < 30.0:
        return '被拒', f'occ+vbc={occ_rej + vbc_rej}/{tot_rej}, REPAIR_s={repair_s:.2f}s'

    # 5. REPAIR: trapped in REPAIR regime or repair/state_evidence hold
    if repair_s >= 30.0 or any(k in hold_l for k in ('repair', 'state_evidence', 'hold_q')):
        return 'REPAIR', f'REPAIR_s={repair_s:.2f}s, hold={hold or None}, wait_vis={wait_vis}'

    # 6. 找到但跟不上 (fallback): spent majority of window in NORMAL after moving without reaching goal
    if normal_s >= 30.0 and first_motion is not None:
        return '找到但跟不上', f'NORMAL_s={normal_s:.2f}s, last_prog={last_prog}, hold={hold or None}'

    # 7. 其他
    return '其他', f'first_motion={first_motion}, NORMAL_s={normal_s:.2f}s, REPAIR_s={repair_s:.2f}s, hold={hold or None}'


def _load_window_doc(out_dir: Path, tag: str, filename: str):
    direct = out_dir / 'windows' / tag / filename
    if direct.is_file():
        return read(direct)
    core_zip = out_dir / 'paper_windows/round39' / f'{tag}.zip'
    if core_zip.is_file():
        with zipfile.ZipFile(core_zip) as zf:
            for nm in zf.namelist():
                if nm == filename or nm.endswith('/' + filename):
                    return json.loads(zf.read(nm).decode('utf-8'))
    return None


def compute_main_arm_stats(arm_rows_by_scene, scene_ids, *, n_boot=10000, seed=SEED):
    """Compute main-table metrics + 10k scene-cluster bootstrap 95% CIs for one arm."""
    all_rows = [r for sid in scene_ids for r in arm_rows_by_scene[sid]]
    n_win = len(all_rows)
    arrived = sum(1 for r in all_rows if r['reached'])
    overall_rate = (arrived / n_win) if n_win else None

    def stat_scene_mean_arrival(sids):
        vals = []
        for sid in sids:
            rs = arm_rows_by_scene[sid]
            vals.append(sum(1 for r in rs if r['reached']) / len(rs))
        return sum(vals) / len(vals)

    def stat_median_arrival_time(sids):
        ts = [float(r['arrival_sim_s']) for sid in sids for r in arm_rows_by_scene[sid]
              if r['reached'] and r['arrival_sim_s'] is not None]
        return float(statistics.median(ts)) if ts else None

    def stat_median_wait_all(sids):
        ws = [float(r['near_static_before_success_s']) for sid in sids for r in arm_rows_by_scene[sid]
              if r['near_static_before_success_s'] is not None]
        return float(statistics.median(ws)) if ws else None

    def stat_median_wait_arrived(sids):
        ws = [float(r['near_static_before_success_s']) for sid in sids for r in arm_rows_by_scene[sid]
              if r['reached'] and r['near_static_before_success_s'] is not None]
        return float(statistics.median(ws)) if ws else None

    def stat_vis_3s(sids):
        seen = sum(int((r.get('selected_sensor_3s') or {}).get('seen') or 0) for sid in sids for r in arm_rows_by_scene[sid])
        obs = sum(int((r.get('selected_sensor_3s') or {}).get('observed') or 0) for sid in sids for r in arm_rows_by_scene[sid])
        return (seen / obs) if obs > 0 else None

    tot_seen = sum(int((r.get('selected_sensor_3s') or {}).get('seen') or 0) for r in all_rows)
    tot_obs = sum(int((r.get('selected_sensor_3s') or {}).get('observed') or 0) for r in all_rows)

    return dict(
        arrived=int(arrived),
        total_windows=int(n_win),
        n_scenes=len(scene_ids),
        overall_arrival_rate=overall_rate,
        scene_mean_arrival_rate=bootstrap_scene_cluster(scene_ids, stat_scene_mean_arrival, n_boot=n_boot, seed=seed),
        median_arrival_sim_s=bootstrap_scene_cluster(scene_ids, stat_median_arrival_time, n_boot=n_boot, seed=seed + 1),
        median_wait_all_s=bootstrap_scene_cluster(scene_ids, stat_median_wait_all, n_boot=n_boot, seed=seed + 2),
        median_wait_arrived_s=bootstrap_scene_cluster(scene_ids, stat_median_wait_arrived, n_boot=n_boot, seed=seed + 3),
        visibility_3s_seen=int(tot_seen),
        visibility_3s_observed=int(tot_obs),
        visibility_3s_rate=bootstrap_scene_cluster(scene_ids, stat_vis_3s, n_boot=n_boot, seed=seed + 4),
    )


def compute_paired_contrast(arm_a, arm_b, blocks_by_scene, scene_ids, *, n_boot=10000, seed=SEED):
    """Scene-unit exact sign test + 10k scene-cluster bootstrap CIs + window discordant pairs + secondary metrics."""
    s_wins = 0
    s_losses = 0
    s_ties = 0
    scene_win_ids = []
    scene_loss_ids = []

    w_a_wins = 0
    w_b_wins = 0
    w_both_1 = 0
    w_both_0 = 0
    joint_arr_pairs_by_scene = collections.defaultdict(list)
    wait_diff_all_by_scene = collections.defaultdict(list)
    wait_diff_joint_by_scene = collections.defaultdict(list)

    for sid in scene_ids:
        blks = blocks_by_scene[sid]
        mean_a = sum(int(b[arm_a]['reached']) for b in blks) / len(blks)
        mean_b = sum(int(b[arm_b]['reached']) for b in blks) / len(blks)
        if mean_a > mean_b + 1e-12:
            s_wins += 1
            scene_win_ids.append(sid)
        elif mean_b > mean_a + 1e-12:
            s_losses += 1
            scene_loss_ids.append(sid)
        else:
            s_ties += 1

        for b in blks:
            ra, rb = b[arm_a], b[arm_b]
            a_ok, b_ok = int(ra['reached']), int(rb['reached'])
            if a_ok == 1 and b_ok == 0:
                w_a_wins += 1
            elif a_ok == 0 and b_ok == 1:
                w_b_wins += 1
            elif a_ok == 1 and b_ok == 1:
                w_both_1 += 1
                ta, tb = ra.get('arrival_sim_s'), rb.get('arrival_sim_s')
                if ta is not None and tb is not None and float(ta) > 0 and float(tb) > 0:
                    joint_arr_pairs_by_scene[sid].append((float(ta), float(tb)))
                wa, wb = ra.get('near_static_before_success_s'), rb.get('near_static_before_success_s')
                if wa is not None and wb is not None:
                    wait_diff_joint_by_scene[sid].append(float(wa) - float(wb))
            else:
                w_both_0 += 1
            wa, wb = ra.get('near_static_before_success_s'), rb.get('near_static_before_success_s')
            if wa is not None and wb is not None:
                wait_diff_all_by_scene[sid].append(float(wa) - float(wb))

    def stat_scene_arr_diff(sids):
        diffs = []
        for sid in sids:
            blks = blocks_by_scene[sid]
            ma = sum(int(b[arm_a]['reached']) for b in blks) / len(blks)
            mb = sum(int(b[arm_b]['reached']) for b in blks) / len(blks)
            diffs.append(ma - mb)
        return sum(diffs) / len(diffs)

    def stat_joint_arr_gm_ratio(sids):
        logs = []
        for sid in sids:
            for ta, tb in joint_arr_pairs_by_scene.get(sid, ()):
                logs.append(math.log(ta) - math.log(tb))
        return math.exp(sum(logs) / len(logs)) if logs else None

    def stat_wait_diff_all(sids):
        vals = [d for sid in sids for d in wait_diff_all_by_scene.get(sid, ())]
        return float(sum(vals) / len(vals)) if vals else None

    def stat_wait_diff_joint(sids):
        vals = [d for sid in sids for d in wait_diff_joint_by_scene.get(sid, ())]
        return float(sum(vals) / len(vals)) if vals else None

    def stat_vis3s_diff(sids):
        sa = sum(int((b[arm_a].get('selected_sensor_3s') or {}).get('seen') or 0) for sid in sids for b in blocks_by_scene[sid])
        oa = sum(int((b[arm_a].get('selected_sensor_3s') or {}).get('observed') or 0) for sid in sids for b in blocks_by_scene[sid])
        sb = sum(int((b[arm_b].get('selected_sensor_3s') or {}).get('seen') or 0) for sid in sids for b in blocks_by_scene[sid])
        ob = sum(int((b[arm_b].get('selected_sensor_3s') or {}).get('observed') or 0) for sid in sids for b in blocks_by_scene[sid])
        if oa == 0 or ob == 0:
            return None
        return (sa / oa) - (sb / ob)

    joint_arr_diffs = [ta - tb for sid in scene_ids for ta, tb in joint_arr_pairs_by_scene.get(sid, ())]
    return dict(
        contrast=f'{ARM_DISPLAY[arm_a]} vs {ARM_DISPLAY[arm_b]}',
        arm_a=arm_a,
        arm_b=arm_b,
        n_scenes=len(scene_ids),
        n_blocks=sum(len(blocks_by_scene[sid]) for sid in scene_ids),
        scene_level=dict(
            a_wins=s_wins,
            b_wins=s_losses,
            ties=s_ties,
            a_win_scenes=scene_win_ids,
            b_win_scenes=scene_loss_ids,
            p_raw=exact_two_sided_sign_p(s_wins, s_losses),
            mean_diff=bootstrap_scene_cluster(scene_ids, stat_scene_arr_diff, n_boot=n_boot, seed=seed),
        ),
        window_level=dict(
            a_wins=w_a_wins,
            b_wins=w_b_wins,
            both_arrived=w_both_1,
            both_failed=w_both_0,
            p_window_sign=exact_two_sided_sign_p(w_a_wins, w_b_wins),
        ),
        secondary_metrics=dict(
            joint_arrived_pairs=len(joint_arr_diffs),
            joint_arrival_time_gm_ratio=bootstrap_scene_cluster(scene_ids, stat_joint_arr_gm_ratio, n_boot=n_boot, seed=seed + 10),
            joint_arrival_time_median_diff_s=float(statistics.median(joint_arr_diffs)) if joint_arr_diffs else None,
            wait_mean_diff_all_s=bootstrap_scene_cluster(scene_ids, stat_wait_diff_all, n_boot=n_boot, seed=seed + 11),
            wait_mean_diff_joint_s=bootstrap_scene_cluster(scene_ids, stat_wait_diff_joint, n_boot=n_boot, seed=seed + 12),
            visibility_3s_rate_diff=bootstrap_scene_cluster(scene_ids, stat_vis3s_diff, n_boot=n_boot, seed=seed + 13),
        ),
    )


def audit_freeze(out_dir: Path, *, check_disk_binaries=True):
    """Verify all 5 arm manifest SHAs, 26 binaries/arm, controller baseline, and V1 checkpoint."""
    manifests = {}
    binaries = {}
    all_ok = True
    for arm, (fname, expected_sha) in EXPECTED_TEST_MANIFESTS.items():
        mp = out_dir / 'c' / fname
        exists = mp.is_file()
        actual = sha(mp) if exists else None
        ok = bool(exists and actual == expected_sha)
        if not ok:
            all_ok = False
        manifests[arm] = dict(file=str(mp), expected_sha256=expected_sha, actual_sha256=actual, ok=ok)
        if exists and check_disk_binaries:
            mdoc = read(mp)
            bins = mdoc.get('binaries') or {}
            matched = 0
            mismatches = []
            for rel, entry in bins.items():
                bp = Path(entry['file'])
                if bp.is_file() and sha(bp) == entry['sha256']:
                    matched += 1
                else:
                    mismatches.append(rel)
            bok = (matched == len(bins) and len(bins) == 26)
            if not bok:
                all_ok = False
            binaries[arm] = dict(total=len(bins), matched=matched, mismatches=mismatches, ok=bok)

    ctrl_path = out_dir / 'controller/baseline.json'
    ctrl_fp = str(read(ctrl_path).get('fingerprint') or '') if ctrl_path.is_file() else ''
    ctrl_ok = ctrl_fp.startswith(EXPECTED_CONTROLLER_PREFIX)
    if not ctrl_ok:
        all_ok = False

    v1_path = ROOT / 'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
    v1_sha = sha(v1_path) if (check_disk_binaries and v1_path.is_file()) else (EXPECTED_V1_SHA if not check_disk_binaries else None)
    v1_ok = v1_sha == EXPECTED_V1_SHA
    if not v1_ok:
        all_ok = False

    return dict(
        all_ok=all_ok,
        manifests=manifests,
        binaries=binaries,
        controller=dict(fingerprint=ctrl_fp, expected_prefix=EXPECTED_CONTROLLER_PREFIX, ok=ctrl_ok),
        v1_checkpoint=dict(file=str(v1_path), sha256=v1_sha, expected_sha256=EXPECTED_V1_SHA, ok=v1_ok),
    )


def audit_testlog(out_dir: Path):
    """Audit PREREG lock timestamp vs TESTLOG/test_file_access.jsonl."""
    lock_path = out_dir / 'PREREG/prereg_lock.json'
    log_path = out_dir / 'TESTLOG/test_file_access.jsonl'
    if not lock_path.is_file() or not log_path.is_file():
        return dict(ok=False, reason='missing_prereg_lock_or_testlog')

    lock = read(lock_path)
    locked_ns = int(lock['prereg_locked_wall_ns'])
    records = []
    for ln in log_path.read_text(encoding='utf-8').splitlines():
        if ln.strip():
            row = json.loads(ln)
            if row.get('kind') == 'test_file_access':
                records.append(row)

    wall_list = [int(r['wall_ns']) for r in records]
    first_ns = min(wall_list) if wall_list else None
    pre_lock_violations = [r for r in records if int(r['wall_ns']) <= locked_ns]
    missing_sha = [r for r in records if not r.get('sha256')]

    ok = bool(
        lock.get('test_file_access_count_at_lock') == 0
        and len(records) > 0
        and first_ns is not None
        and first_ns > locked_ns
        and not pre_lock_violations
        and not missing_sha
    )
    return dict(
        ok=ok,
        prereg_lock_sha256=sha(lock_path),
        prereg_locked_wall_ns=locked_ns,
        prereg_locked_beijing=lock.get('prereg_locked_beijing'),
        test_file_access_count_at_lock=lock.get('test_file_access_count_at_lock'),
        total_test_access_records=len(records),
        first_test_access_wall_ns=first_ns,
        first_test_access_beijing=wall_ns_to_beijing(first_ns),
        first_access_after_lock_delta_s=round((first_ns - locked_ns) / 1e9, 3) if first_ns is not None else None,
        pre_lock_violations=len(pre_lock_violations),
        missing_sha_records=len(missing_sha),
    )


def audit_nopeek(out_dir: Path):
    """Verify P4 runner emitted zero performance statistics during live test execution."""
    p4_dir = out_dir / 'P4'
    status_log = p4_dir / 'status_lines.log'
    forbidden_tokens = ('reached=', 'arrived=', 'arrival_rate', 'win_rate', 'p_raw', 'p_holm', 'F3a\' wins')
    violations = []
    lines_checked = 0
    if status_log.is_file():
        for i, ln in enumerate(status_log.read_text(encoding='utf-8', errors='replace').splitlines(), start=1):
            lines_checked += 1
            low = ln.lower()
            for tok in forbidden_tokens:
                if tok.lower() in low:
                    violations.append(dict(line=i, token=tok, text=ln[:200]))
    return dict(
        ok=(len(violations) == 0),
        status_log_present=status_log.is_file(),
        status_lines_checked=lines_checked,
        violations=violations,
    )


def analyze(out_dir: Path = DEFAULT_OUT, *, n_boot=10000, check_disk_binaries=True, monitor_path=MONITOR):
    out_dir = Path(out_dir)
    order_reg = read(out_dir / 'DR/test_order_registration.json')
    strata_doc = read(out_dir / 'PREREG/test_strata_locked.json')
    stratum_by_layout = {int(k): v for k, v in strata_doc['stratum_by_layout'].items()}

    # Load Repeat 1 and Repeat 2 preregistrations
    all_planned_rows = []
    for cohort in ('TEST_R1', 'TEST_R2'):
        p = out_dir / 'windows' / f'preregistration_{cohort}.json'
        if p.is_file():
            all_planned_rows.extend(read(p)['rows'])

    # Group planned rows by (repeat, layout) -> 5-arm scene block
    planned_blocks = collections.defaultdict(list)
    for row in all_planned_rows:
        planned_blocks[(int(row['formal_repeat']), int(row['generated_scene_index']))].append(row)

    # Resolve completed windows and enforce strict complete 5-arm block admission
    complete_blocks = {}
    incomplete_blocks = []
    all_completed_windows = []

    for (rep, layout), rows in sorted(planned_blocks.items()):
        block_map = {}
        missing_arms = []
        for row in rows:
            arm = row['user_stack']
            tag = resolve_completed_tag(out_dir, row)
            if tag is None:
                missing_arms.append(arm)
                continue
            res = read(out_dir / 'RESULTS' / f'{tag}.json')
            rec = dict(
                tag=tag,
                cohort=row['report_group'],
                repeat=rep,
                layout=layout,
                name=f'{layout:02d}',
                case=row['case'],
                category=row['generated_category'],
                stratum=stratum_by_layout[layout],
                arm=arm,
                slot=row.get('test_slot'),
                block=row.get('test_block'),
                reached=bool(res.get('reached')),
                arrival_sim_s=res.get('arrival_sim_s'),
                near_static_before_success_s=res.get('near_static_before_success_s'),
                selected_sensor_3s=res.get('selected_sensor_3s') or {},
                min_goal_distance_cm=res.get('min_goal_distance_cm'),
                final_distance_cm=res.get('final_distance_cm'),
                first_motion_s=res.get('first_motion_s'),
                last_progress_s=res.get('last_progress_s'),
                last_hold_type=res.get('last_hold_type'),
                observations=res.get('observations'),
                p2_cpp=res.get('p2_cpp') or {},
                rejection_stats=res.get('rejection_stats') or {},
                physical_safety=res.get('physical_safety') or {},
                noleak_qualified=bool(res.get('noleak_qualified')),
                record_qualified=bool(res.get('record_qualified')),
                supervisor_backlog_p99_ms=res.get('supervisor_backlog_p99_ms'),
                host_max_census_gap_s=res.get('host_max_census_gap_s'),
            )
            block_map[arm] = rec
            all_completed_windows.append(rec)

        if set(block_map.keys()) == set(TEST_ARMS):
            complete_blocks[(rep, layout)] = block_map
        else:
            incomplete_blocks.append(dict(repeat=rep, layout=layout, completed_arms=sorted(block_map.keys()), missing_arms=sorted(missing_arms)))

    # Organize complete blocks by scene
    blocks_by_scene = collections.defaultdict(list)
    for (rep, layout) in sorted(complete_blocks):
        blocks_by_scene[layout].append(complete_blocks[(rep, layout)])

    scene_ids = sorted(blocks_by_scene.keys())
    complete_2rep_scenes = [sid for sid in scene_ids if len(blocks_by_scene[sid]) == 2]
    complete_1rep_only_scenes = [sid for sid in scene_ids if len(blocks_by_scene[sid]) == 1]

    # Build arm_rows_by_scene from complete blocks ONLY
    arm_rows_by_scene = {arm: {sid: [b[arm] for b in blocks_by_scene[sid]] for sid in scene_ids} for arm in TEST_ARMS}

    # 1. Main Table
    main_table = {
        arm: dict(
            display_name=ARM_DISPLAY[arm],
            **compute_main_arm_stats(arm_rows_by_scene[arm], scene_ids, n_boot=n_boot, seed=SEED + idx * 100),
        )
        for idx, arm in enumerate(TEST_ARMS)
    }

    # 2. Primary & Holm-Corrected Secondary Hypothesis Tests
    primary_test = compute_paired_contrast(
        PRIMARY_CONTRAST[0], PRIMARY_CONTRAST[1], blocks_by_scene, scene_ids, n_boot=n_boot, seed=SEED + 1000
    )
    primary_test['role'] = 'sole_primary_test'

    secondary_raw = []
    for idx, (a, b) in enumerate(SECONDARY_CONTRASTS):
        res_c = compute_paired_contrast(a, b, blocks_by_scene, scene_ids, n_boot=n_boot, seed=SEED + 2000 + idx * 100)
        res_c['role'] = 'secondary_test_holm_family_m4'
        secondary_raw.append(res_c)

    p_raw_list = [c['scene_level']['p_raw'] for c in secondary_raw]
    p_holm_list = holm_bonferroni(p_raw_list)
    for c, ph in zip(secondary_raw, p_holm_list):
        c['scene_level']['p_holm'] = ph

    # 3. Stratified Results (Hard vs Easy)
    stratified = {}
    for st in ('Hard', 'Easy'):
        st_scenes = [sid for sid in scene_ids if stratum_by_layout[sid] == st]
        per_arm_st = {
            arm: dict(
                display_name=ARM_DISPLAY[arm],
                arrived=sum(int(r['reached']) for sid in st_scenes for r in arm_rows_by_scene[arm][sid]),
                total_windows=sum(len(arm_rows_by_scene[arm][sid]) for sid in st_scenes),
                overall_arrival_rate=(
                    sum(int(r['reached']) for sid in st_scenes for r in arm_rows_by_scene[arm][sid])
                    / sum(len(arm_rows_by_scene[arm][sid]) for sid in st_scenes)
                    if st_scenes else None
                ),
                scene_mean_arrival_rate=bootstrap_scene_cluster(
                    st_scenes,
                    lambda sids, a=arm: sum(
                        sum(int(r['reached']) for r in arm_rows_by_scene[a][sid]) / len(arm_rows_by_scene[a][sid])
                        for sid in sids
                    ) / len(sids),
                    n_boot=n_boot,
                    seed=SEED + 3000 + (0 if st == 'Hard' else 500) + TEST_ARMS.index(arm) * 10,
                ),
            )
            for arm in TEST_ARMS
        }
        primary_st = compute_paired_contrast(
            PRIMARY_CONTRAST[0], PRIMARY_CONTRAST[1], blocks_by_scene, st_scenes,
            n_boot=n_boot, seed=SEED + 4000 + (0 if st == 'Hard' else 500),
        )
        stratified[st] = dict(
            stratum=st,
            n_scenes=len(st_scenes),
            n_blocks=sum(len(blocks_by_scene[sid]) for sid in st_scenes),
            scenes=st_scenes,
            per_arm=per_arm_st,
            primary_F3ap_vs_F0L=primary_st,
        )

    # 4. Per-Arm Failure Bottleneck Proportions (complete blocks)
    failure_bottlenecks = {}
    per_failure_details = []
    for arm in TEST_ARMS:
        counts = collections.Counter({cat: 0 for cat in BOTTLENECK_CATEGORIES})
        n_fail = 0
        for sid in scene_ids:
            for r in arm_rows_by_scene[arm][sid]:
                if r['reached']:
                    continue
                n_fail += 1
                cat, detail = classify_failure_bottleneck(out_dir, r['tag'], r)
                counts[cat] += 1
                per_failure_details.append(
                    dict(arm=arm, layout=r['layout'], repeat=r['repeat'], stratum=r['stratum'], tag=r['tag'], category=cat, detail=detail)
                )
        pcts = {cat: (round(100.0 * counts[cat] / n_fail, 2) if n_fail > 0 else 0.0) for cat in BOTTLENECK_CATEGORIES}
        failure_bottlenecks[arm] = dict(
            display_name=ARM_DISPLAY[arm],
            total_failures=int(n_fail),
            counts={cat: int(counts[cat]) for cat in BOTTLENECK_CATEGORIES},
            percentages=pcts,
            pct_sum=round(sum(pcts.values()), 2) if n_fail > 0 else 0.0,
        )

    # 5. Full Safety, FREEZE, TESTLOG, NOPEEK, NOLEAK, Runtime Exe, Disk, Cap, Monitor Audit
    total_contacts = 0
    min_unk = None
    min_real = None
    noleak_pass = 0
    rq_pass = 0
    max_backlog_p99 = None
    max_census_gap = None
    controller_checked = 0
    controller_mismatches = []
    runtime_manifest_mismatches = []

    for r in all_completed_windows:
        ps = r['physical_safety']
        total_contacts += int(ps.get('contacts') or 0)
        unk = ps.get('unknown_min_m')
        if unk is not None:
            uf = float(unk)
            if min_unk is None or uf < min_unk['value_m']:
                min_unk = dict(value_m=uf, value_mm=round(uf * 1000.0, 3), tag=r['tag'], arm=r['arm'], layout=r['layout'], repeat=r['repeat'])
        real = ps.get('minimum_m')
        if real is not None:
            rf = float(real)
            if min_real is None or rf < min_real['value_m']:
                min_real = dict(
                    value_m=rf, value_mm=round(rf * 1000.0, 3), tag=r['tag'], arm=r['arm'],
                    layout=r['layout'], repeat=r['repeat'], link=ps.get('link'), object=ps.get('object'),
                )
        if r['noleak_qualified']:
            noleak_pass += 1
        if r['record_qualified']:
            rq_pass += 1
        b99 = r.get('supervisor_backlog_p99_ms')
        if b99 is not None and (max_backlog_p99 is None or float(b99) > max_backlog_p99['p99_ms']):
            max_backlog_p99 = dict(p99_ms=float(b99), tag=r['tag'], arm=r['arm'], layout=r['layout'])
        cgap = r.get('host_max_census_gap_s')
        if cgap is not None and (max_census_gap is None or float(cgap) > max_census_gap['gap_s']):
            max_census_gap = dict(gap_s=float(cgap), tag=r['tag'], arm=r['arm'], layout=r['layout'])

        cf_doc = _load_window_doc(out_dir, r['tag'], 'controller_fingerprint.json')
        if cf_doc is not None:
            controller_checked += 1
            fp = str(cf_doc.get('actual_fingerprint') or '')
            if not (cf_doc.get('qualified') is True and fp.startswith(EXPECTED_CONTROLLER_PREFIX)):
                controller_mismatches.append(dict(tag=r['tag'], actual=fp, qualified=cf_doc.get('qualified')))

        prep_doc = _load_window_doc(out_dir, r['tag'], 'prepared.json')
        if prep_doc is not None:
            exp_msha = EXPECTED_TEST_MANIFESTS[r['arm']][1]
            if prep_doc.get('native_manifest_sha256') != exp_msha:
                runtime_manifest_mismatches.append(dict(tag=r['tag'], arm=r['arm'], actual=prep_doc.get('native_manifest_sha256'), expected=exp_msha))

    freeze_audit = audit_freeze(out_dir, check_disk_binaries=check_disk_binaries)
    freeze_audit['runtime_manifest_mismatches'] = runtime_manifest_mismatches
    freeze_audit['controller_mismatches'] = controller_mismatches
    freeze_audit['controller_checked_windows'] = controller_checked
    freeze_audit['all_ok'] = bool(freeze_audit['all_ok'] and not runtime_manifest_mismatches and not controller_mismatches)

    testlog_audit = audit_testlog(out_dir)
    nopeek_audit = audit_nopeek(out_dir)

    lc_path = out_dir / 'LC/round39.json'
    lc = read(lc_path) if lc_path.is_file() else {}
    cap_ok = bool(int(lc.get('formal', 0)) <= FORMAL_LIMIT and int(lc.get('nonformal', 0)) <= NONFORMAL_LIMIT and int(lc.get('pending', 0)) == 0)

    mon_doc = read(monitor_path) if (monitor_path and Path(monitor_path).is_file()) else {}
    final_bytes = mon_doc.get('project_upper_bytes')
    safety_all_ok = bool(
        total_contacts == 0
        and min_unk is not None and min_unk['value_m'] >= 0.005
        and min_real is not None and min_real['value_m'] >= 0.005
        and noleak_pass == len(all_completed_windows)
        and rq_pass == len(all_completed_windows)
    )

    report = dict(
        round=39,
        stage='P5_sealed_test_final_analysis',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        seed=SEED,
        n_boot=n_boot,
        arms=list(TEST_ARMS),
        arm_display=ARM_DISPLAY,
        order_registration_sha256=sha(out_dir / 'DR/test_order_registration.json'),
        strata_locked_sha256=sha(out_dir / 'PREREG/test_strata_locked.json'),
        coverage=dict(
            planned_windows=len(all_planned_rows),
            planned_blocks=len(planned_blocks),
            completed_windows_total=len(all_completed_windows),
            complete_5arm_blocks=len(complete_blocks),
            incomplete_blocks_excluded=incomplete_blocks,
            scenes_analyzed=len(scene_ids),
            complete_2rep_scenes=len(complete_2rep_scenes),
            complete_1rep_only_scenes=len(complete_1rep_only_scenes),
            truncated=bool(incomplete_blocks or len(complete_blocks) < len(planned_blocks)),
        ),
        main_table=main_table,
        primary_test=primary_test,
        secondary_tests=secondary_raw,
        stratified=stratified,
        failure_bottlenecks=failure_bottlenecks,
        failure_details=per_failure_details,
        audits=dict(
            safety=dict(
                all_ok=safety_all_ok,
                total_completed_windows=len(all_completed_windows),
                total_contacts=total_contacts,
                global_min_unknown=min_unk,
                global_min_real_object=min_real,
                noleak_passed=noleak_pass,
                noleak_total=len(all_completed_windows),
                record_qualified_passed=rq_pass,
                record_qualified_total=len(all_completed_windows),
                max_supervisor_backlog_p99=max_backlog_p99,
                max_host_census_gap=max_census_gap,
            ),
            freeze=freeze_audit,
            testlog=testlog_audit,
            nopeek=nopeek_audit,
            cap=dict(ok=cap_ok, launch_counts=lc, formal_limit=FORMAL_LIMIT, nonformal_limit=NONFORMAL_LIMIT),
            monitor=dict(
                live_healthy=(mon_doc.get('scan_error') is None and not mon_doc.get('pause_starts')) if mon_doc else None,
                final_upper_bytes=final_bytes,
                final_upper_gb=round(final_bytes / 1e9, 3) if final_bytes is not None else None,
                under_92gb=(final_bytes <= DISK_MAX_PRELAUNCH_BYTES) if final_bytes is not None else None,
                under_98gb=(final_bytes < DISK_HARD_STOP_BYTES) if final_bytes is not None else None,
            ),
        ),
        program_sha256=sha(Path(__file__)),
    )
    out_path = out_dir / 'P5/test_final_analysis.json'
    save(out_path, report)
    print(
        f'P5_TEST_ANALYSIS_DONE scenes={len(scene_ids)} blocks={len(complete_blocks)} '
        f'primary_p={primary_test["scene_level"]["p_raw"]:.4f} '
        f'safe={safety_all_ok} freeze={freeze_audit["all_ok"]} testlog={testlog_audit["ok"]} '
        f'out={out_path} sha={sha(out_path)}',
        flush=True,
    )
    return report


def run_self_test():
    """Dry-test p5_test_analysis39.py on synthetic 5-arm x 29-scene x 2-rep data (+1 partial block) BEFORE lock."""
    rng = random.Random(2026112620)
    with tempfile.TemporaryDirectory(prefix='r39_p5_selftest_') as td:
        tmp = Path(td)
        # 1. Copy real manifest files into tmp/c/ so SHA verification executes against exact real SHAs
        (tmp / 'c').mkdir(parents=True)
        for arm, (fname, exp_sha) in EXPECTED_TEST_MANIFESTS.items():
            src = DEFAULT_OUT / 'c' / fname
            dst = tmp / 'c' / fname
            dst.write_bytes(src.read_bytes())
            assert sha(dst) == exp_sha
        (tmp / 'controller').mkdir(parents=True)
        (tmp / 'controller/baseline.json').write_bytes((DEFAULT_OUT / 'controller/baseline.json').read_bytes())

        # 2. Synthetic PREREG lock + TESTLOG (strictly after lock)
        lock_ns = time.time_ns() - 5_000_000_000
        save(
            tmp / 'PREREG/prereg_lock.json',
            dict(
                prereg_locked_wall_ns=lock_ns,
                prereg_locked_beijing=wall_ns_to_beijing(lock_ns),
                test_file_access_count_at_lock=0,
            ),
        )
        (tmp / 'TESTLOG').mkdir(parents=True)
        (tmp / 'TESTLOG/test_file_access.jsonl').write_text(
            json.dumps(dict(kind='header', test_file_access_count_at_init=0)) + '\n'
            + json.dumps(dict(kind='test_file_access', wall_ns=lock_ns + 1_000_000_000, sha256='a' * 64, path='/synthetic/GEN/01/scene.world')) + '\n',
            encoding='utf-8',
        )
        (tmp / 'P4').mkdir(parents=True)
        (tmp / 'P4/status_lines.log').write_text(
            '[P4_STATUS] rep=1 done=10/290 contacts=0 min_unk_mm=12.3 min_real_mm=54.5 disk_gb=60.1 backlog_p99_max_ms=19.0 noleak=10/10 facility_reruns=0\n',
            encoding='utf-8',
        )
        save(tmp / 'LC/round39.json', dict(formal=290, nonformal=9, pending=0))

        # 3. Synthetic 29 scenes (15 Hard, 14 Easy) + 1 extra partial block (scene 99 rep 2, 2/5 arms)
        scenes = [i for i in range(1, 40) if i not in (4, 6, 16, 17, 19, 20, 25, 26, 36, 39)]
        assert len(scenes) == 29
        strata_map = {str(s): ('Hard' if idx < 15 else 'Easy') for idx, s in enumerate(scenes)}
        strata_map['99'] = 'Hard'
        save(tmp / 'PREREG/test_strata_locked.json', dict(stratum_by_layout=strata_map))

        arm_probs = {'F3ap': 0.90, 'F0L': 0.55, 'Cand-AV-R': 0.65, 'Cand-AV-O3S': 0.72, 'Cand-AV-G': 0.80}
        arm_codes = {'F3ap': 'f3ap', 'F0L': 'f0l', 'Cand-AV-R': 'cavr', 'Cand-AV-O3S': 'cavo', 'Cand-AV-G': 'cavg'}

        for rep in (1, 2):
            rows = []
            for blk_idx, lay in enumerate(scenes, start=1):
                order = list(TEST_ARMS)
                rng.shuffle(order)
                for arm in order:
                    row = dict(
                        round=32,
                        scene='baseline',
                        case='019',
                        repeat=rep,
                        formal_repeat=rep,
                        group=f'r39t{rep}{arm_codes[arm]}{lay:02d}',
                        report_group=f'TEST_R{rep}',
                        user_stack=arm,
                        generated_scene_index=lay,
                        generated_category='detour' if strata_map[str(lay)] == 'Hard' else 'nonblocking',
                        test_slot=len(rows) + 1,
                        test_block=blk_idx,
                    )
                    rows.append(row)
                    tag = tag_for_row(row, 1)
                    p_succ = arm_probs[arm] - (0.15 if strata_map[str(lay)] == 'Hard' else 0.0)
                    reached = rng.random() < p_succ
                    arr_s = round(rng.uniform(14.0, 42.0), 2) if reached else None
                    wait_s = round(rng.uniform(0.5, 18.0), 2)
                    obs_n = rng.randint(4, 12)
                    seen_n = rng.randint(0, obs_n)

                    # Vary failure telemetry across categories
                    fail_mode = rng.choice(['track', 'reject', 'viscdf', 'repair', 'timeout', 'other'])
                    nl_h = 5 if (not reached and fail_mode == 'track') else 0
                    occ_r = 15 if (not reached and fail_mode == 'reject') else 1
                    tot_r = 20 if (not reached and fail_mode == 'reject') else 3
                    last_prog = 57.5 if (not reached and fail_mode == 'timeout') else 22.0
                    hold = 'state_evidence_retry_exhausted_hold' if (not reached and fail_mode == 'repair') else None
                    save(
                        tmp / 'RESULTS' / f'{tag}.json',
                        dict(
                            tag=tag,
                            arm=arm,
                            layout=lay,
                            repeat=rep,
                            reached=reached,
                            arrival_sim_s=arr_s,
                            near_static_before_success_s=wait_s,
                            selected_sensor_3s=dict(seen=seen_n, observed=obs_n, rate=(seen_n / obs_n)),
                            first_motion_s=None if (not reached and fail_mode == 'other') else 0.5,
                            last_progress_s=last_prog,
                            last_hold_type=hold,
                            p2_cpp=dict(p2_occ_nonlinear_exhausted_hold_count=nl_h, p2_occ_lipschitz_exhausted_hold_count=0),
                            rejection_stats=dict(total_final_rejections=tot_r, gcdf_occupied_rejections=occ_r, by_safety_gate=dict(gcdf_occupied=occ_r, vbc=tot_r - occ_r)),
                            physical_safety=dict(contacts=0, unknown_min_m=0.015, minimum_m=0.0545, link='link4', object='box0'),
                            noleak_qualified=True,
                            record_qualified=True,
                            supervisor_backlog_p99_ms=16.5,
                            host_max_census_gap_s=1.2,
                        ),
                    )
                    save(tmp / 'DK/window_retention' / f'{tag}.json', dict(tag=tag, status='raw_retirement_recorded', kept_originals=False))
                    # Create minimal core zip for failure telemetry & freeze checks
                    zpath = tmp / 'paper_windows/round39' / f'{tag}.zip'
                    zpath.parent.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as zf:
                        zf.writestr('window/result.json', json.dumps(dict(clock=dict(arm_clock_ns=10_000_000_000, cutoff_ros_ns=70_000_000_000))))
                        zf.writestr('window/prepared.json', json.dumps(dict(native_manifest_sha256=EXPECTED_TEST_MANIFESTS[arm][1])))
                        zf.writestr('window/controller_fingerprint.json', json.dumps(dict(qualified=True, actual_fingerprint='eb5c9ab8' + '0' * 56)))
                        reg_csv = '%time,field.data\n10000000000,state=NORMAL\n'
                        if not reached and fail_mode in ('repair', 'viscdf'):
                            reg_csv += '15000000000,state=REPAIR\n'
                        zf.writestr('native/regime_summary.csv', reg_csv)
                        lp_lines = ['%time,field.data']
                        if not reached and fail_mode == 'viscdf':
                            for k in range(30):
                                lp_lines.append(f'{20_000_000_000 + k * 100_000_000},event=waiting_visibility_obligation')
                        zf.writestr('native/local_planner_summary.csv', '\n'.join(lp_lines) + '\n')

            # Add 1 incomplete block in rep 2 (only 2/5 arms completed) to verify automatic clean block truncation
            if rep == 2:
                for arm in TEST_ARMS:
                    row = dict(
                        round=32, scene='baseline', case='019', repeat=2, formal_repeat=2,
                        group=f'r39t2{arm_codes[arm]}99', report_group='TEST_R2', user_stack=arm,
                        generated_scene_index=99, generated_category='detour', test_slot=len(rows) + 1, test_block=30,
                    )
                    rows.append(row)
                    if arm in ('F3ap', 'F0L'):
                        tag = tag_for_row(row, 1)
                        save(tmp / 'RESULTS' / f'{tag}.json', dict(tag=tag, arm=arm, layout=99, repeat=2, reached=True, physical_safety=dict(contacts=0, unknown_min_m=0.02, minimum_m=0.05), noleak_qualified=True, record_qualified=True))
                        save(tmp / 'DK/window_retention' / f'{tag}.json', dict(tag=tag, status='raw_retirement_recorded'))

            save(tmp / 'windows' / f'preregistration_TEST_R{rep}.json', dict(rows=rows))

        save(tmp / 'DR/test_order_registration.json', dict(round=39, seed=SEED))
        mon_file = tmp / 'monitor.json'
        save(mon_file, dict(project_upper_bytes=60_000_000_000, scan_error=None, pause_starts=False))

        rep = analyze(tmp, n_boot=1000, check_disk_binaries=False, monitor_path=mon_file)
        assert rep['coverage']['scenes_analyzed'] == 29
        assert rep['coverage']['complete_5arm_blocks'] == 58
        assert len(rep['coverage']['incomplete_blocks_excluded']) == 1
        assert rep['coverage']['incomplete_blocks_excluded'][0]['layout'] == 99
        assert set(rep['main_table'].keys()) == set(TEST_ARMS)
        for arm in TEST_ARMS:
            mt = rep['main_table'][arm]
            assert mt['total_windows'] == 58
            ci = mt['scene_mean_arrival_rate']
            assert ci['ci95_lo'] <= ci['point'] <= ci['ci95_hi']
            fb = rep['failure_bottlenecks'][arm]
            if fb['total_failures'] > 0:
                assert abs(fb['pct_sum'] - 100.0) <= 0.1, fb
        assert len(rep['secondary_tests']) == 4
        for sc in rep['secondary_tests']:
            assert sc['scene_level']['p_holm'] >= sc['scene_level']['p_raw'] - 1e-12
            assert 0.0 <= sc['scene_level']['p_holm'] <= 1.0
        assert rep['stratified']['Hard']['n_scenes'] == 15
        assert rep['stratified']['Easy']['n_scenes'] == 14
        assert rep['audits']['safety']['all_ok'] is True
        assert rep['audits']['freeze']['all_ok'] is True
        assert rep['audits']['testlog']['ok'] is True
        assert rep['audits']['nopeek']['ok'] is True
        assert rep['audits']['cap']['ok'] is True
        print('P5_SELF_TEST_PASS scenes=29 complete_blocks=58 incomplete_excluded=1 all_assertions_ok=True', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Round 39 P5 Frozen One-Shot Test-Set Analysis')
    ap.add_argument('--self-test', action='store_true', help='Run synthetic 5-arm x 29-scene x 2-rep dry test (0 real test reads)')
    ap.add_argument('--n-boot', type=int, default=10000, help='Scene-cluster bootstrap replicates (default: 10000)')
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    else:
        analyze(DEFAULT_OUT, n_boot=args.n_boot)


if __name__ == '__main__':
    main()
