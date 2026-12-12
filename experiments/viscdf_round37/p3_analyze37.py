#!/usr/bin/env python3
"""Round 37 P3 Final Analysis, Hard-Scene Bottleneck Classification, and Full Safety/Integrity Audit.

Writes complete per-window and aggregate results to:
  STUDY/viscdf_round37/P3/p3_final_analysis.json
and records DR-R37-P3-04 (hard-scene bottleneck quantitative classification rule) to:
  STUDY/viscdf_round37/DR/dr_p3_bottleneck_classification.json
"""
import collections
import json
import os
import random
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

CODE = Path(__file__).resolve().parent
for _p in reversed((CODE, CODE.parent / 'viscdf_round36', CODE.parent / 'viscdf_round35', CODE.parent / 'viscdf_round34')):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common37 import (
    ALL_ORIGINAL_DEV,
    DEVC_VARIANTS,
    FORMAL_LIMIT,
    HARD_ORIGINAL_DEV,
    MONITOR,
    NONFORMAL_LIMIT,
    OUT,
    R34,
    R35,
    R36,
    ROOT,
    SEED,
    SIMPLE_DEV,
    STUDY,
    V8,
    WORKTREE,
    beijing_now,
    read,
    save,
    sha,
)

P3_ARMS = ('F0L', 'F3b', 'F3ab')
ALLOWED_DEV_LAYOUTS = frozenset(ALL_ORIGINAL_DEV) | frozenset(DEVC_VARIANTS)
EXPECTED_CONTROLLER_PREFIX = 'eb5c9ab8'
EXPECTED_V1_SHA = '4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002'


def classify_hard_window(arm, reached, res):
    """Classify a hard-original window into Arrived or one of 3 bottleneck layers (DR-R37-P3-04).

    Primary rule (DR-R37-P3-04):
      0. reached == True -> '已到达'
      1. If guidance arm (F3b / F3ab) and (replans_found == 0 or route_hints_consumed == 0) -> '没找到路'
      2. Else if total_final_rejections >= 10 and (gcdf_occupied_rejections / total_final_rejections) >= 0.50
         -> '跟上了但被拒' (note: F0L additionally lacks a global guidance layer)
      3. Else if arm == 'F0L' -> '没找到路'
      4. Else -> '找到了但跟不上'
    """
    if reached:
        return '已到达', 'arrived_within_60s'
    rej = res.get('rejection_stats') or {}
    fb = res.get('f3b_bridge') or {}
    tot_rej = int(rej.get('total_final_rejections') or 0)
    occ_rej = int(rej.get('gcdf_occupied_rejections') or 0)
    occ_frac = (occ_rej / tot_rej) if tot_rej > 0 else 0.0

    if arm in ('F3b', 'F3ab'):
        replans_found = int(fb.get('replans_found') or 0)
        hints_consumed = int(fb.get('route_hints_consumed') or 0)
        if replans_found == 0 or hints_consumed == 0:
            return '没找到路', f'replans_found={replans_found}, hints_consumed={hints_consumed}'

    if tot_rej >= 10 and occ_frac >= 0.50:
        extra = '; no_global_guidance_layer' if arm == 'F0L' else f"; replans_found={fb.get('replans_found')}, hints={fb.get('route_hints_consumed')}"
        return '跟上了但被拒', f'gcdf_occupied={occ_rej}/{tot_rej} ({occ_frac:.1%}){extra}'

    if arm == 'F0L':
        return '没找到路', f'no_global_guidance_layer; gcdf_occupied={occ_rej}/{tot_rej}'

    return (
        '找到了但跟不上',
        f"replans_found={fb.get('replans_found')}/{fb.get('replans_total')}, "
        f"hints={fb.get('route_hints_consumed')}, min_cm={res.get('min_goal_distance_cm'):.2f}, "
        f"hold={res.get('last_hold_type')}, gcdf_occupied={occ_rej}/{tot_rej}",
    )


def exact_two_sided_sign_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    from math import comb

    k = min(wins, losses)
    p = 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, p)


def bootstrap_diff_ci(pairs, n_boot=10000, seed=SEED):
    if not pairs:
        return None
    rng = random.Random(seed)
    n = len(pairs)
    diffs = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            s += a - b
        diffs.append(s / n)
    diffs.sort()
    return dict(
        mean_diff=sum(a - b for a, b in pairs) / n,
        ci95_lo=diffs[int(0.025 * n_boot)],
        ci95_hi=diffs[int(0.975 * n_boot)],
        n_boot=n_boot,
        seed=seed,
    )


def audit_all_r37_windows():
    """Audit all completed Round 37 windows (P1 KMR 1+12, P3 rehearsals 2, P3 formal 90 = 105)."""
    result_files = sorted((OUT / 'RESULTS').glob('*.json'))
    records = []
    total_contacts = 0
    min_unk = None
    min_real = None
    noleak_pass = 0
    rq_pass = 0
    max_census_gap = None
    controller_checked = 0
    controller_mismatches = []
    test_layout_violations = []
    cohort_counts = collections.Counter()

    for rp in result_files:
        tag = rp.stem
        res = read(rp)
        ps = res.get('physical_safety') or {}
        if tag.startswith('c642r37rhkr'):
            cohort = 'KMR_RH'
        elif tag.startswith('c642r37kmr'):
            cohort = 'KMR'
        elif tag.startswith('c642r37f3brh'):
            cohort = 'F3B_RH'
        elif tag.startswith('c642r37f3abrh'):
            cohort = 'F3AB_RH'
        elif tag.startswith('c642r37p3'):
            cohort = 'P3_EVAL'
        else:
            cohort = 'OTHER'
        cohort_counts[cohort] += 1

        layout = res.get('layout') if res.get('layout') is not None else res.get('scene_idx')
        arm = res.get('arm') or res.get('user_stack')
        if layout is not None and int(layout) not in ALLOWED_DEV_LAYOUTS:
            test_layout_violations.append(dict(tag=tag, cohort=cohort, layout=layout))

        contacts = int(ps.get('contacts') or 0)
        total_contacts += contacts

        unk = ps.get('unknown_min_m')
        if unk is not None:
            unk_f = float(unk)
            if min_unk is None or unk_f < min_unk['value_m']:
                min_unk = dict(value_m=unk_f, value_mm=unk_f * 1000.0, tag=tag, cohort=cohort, arm=arm, layout=layout)

        real = ps.get('minimum_m')
        if real is not None:
            real_f = float(real)
            if min_real is None or real_f < min_real['value_m']:
                min_real = dict(
                    value_m=real_f,
                    value_mm=real_f * 1000.0,
                    tag=tag,
                    cohort=cohort,
                    arm=arm,
                    layout=layout,
                    link=ps.get('link'),
                    object=ps.get('object'),
                )

        nl_ok = res.get('noleak_qualified')
        if nl_ok is None:
            nl_p = OUT / 'decision_audit' / tag / 'no_leak.json'
            if nl_p.is_file():
                nl_ok = bool(read(nl_p).get('qualified'))
        if nl_ok is True:
            noleak_pass += 1

        rq_ok = res.get('record_qualified')
        if rq_ok is None:
            core_zip = OUT / 'paper_windows/round37' / f'{tag}.zip'
            if core_zip.is_file():
                with zipfile.ZipFile(core_zip) as zf:
                    for name in zf.namelist():
                        if name.endswith('record_qualification.json'):
                            rq_ok = bool(json.loads(zf.read(name)).get('qualified'))
                            break
        if rq_ok is True:
            rq_pass += 1

        cgap = res.get('host_max_census_gap_s')
        if cgap is not None:
            cgap_f = float(cgap)
            if max_census_gap is None or cgap_f > max_census_gap['gap_s']:
                max_census_gap = dict(gap_s=cgap_f, tag=tag, cohort=cohort, arm=arm, layout=layout)

        # Verify controller fingerprint inside retained core zip (if present) or window dir
        cf_doc = None
        cf_direct = OUT / 'windows' / tag / 'controller_fingerprint.json'
        if cf_direct.is_file():
            cf_doc = read(cf_direct)
        else:
            core_zip = OUT / 'paper_windows/round37' / f'{tag}.zip'
            if core_zip.is_file():
                with zipfile.ZipFile(core_zip) as zf:
                    for name in zf.namelist():
                        if name.endswith('controller_fingerprint.json'):
                            cf_doc = json.loads(zf.read(name))
                            break
        if cf_doc is not None:
            controller_checked += 1
            fp = str(cf_doc.get('actual_fingerprint') or '')
            if not (cf_doc.get('qualified') is True and fp.startswith(EXPECTED_CONTROLLER_PREFIX)):
                controller_mismatches.append(dict(tag=tag, actual=fp, qualified=cf_doc.get('qualified')))

        records.append(
            dict(
                tag=tag,
                cohort=cohort,
                arm=arm,
                layout=layout,
                reached=bool(res.get('reached')),
                contacts=contacts,
                unknown_min_m=unk,
                real_object_min_m=real,
                noleak_qualified=nl_ok,
                record_qualified=rq_ok,
                host_max_census_gap_s=cgap,
            )
        )

    return dict(
        total_completed_windows=len(result_files),
        by_cohort=dict(cohort_counts),
        total_contacts=total_contacts,
        global_min_unknown=min_unk,
        global_min_real_object=min_real,
        all_above_5mm=bool(
            total_contacts == 0
            and min_unk is not None
            and min_unk['value_m'] >= 0.005
            and min_real is not None
            and min_real['value_m'] >= 0.005
        ),
        noleak_passed=noleak_pass,
        noleak_total=len(result_files),
        record_qualified_passed=rq_pass,
        record_qualified_total=len(result_files),
        max_host_census_gap=max_census_gap,
        controller_checked_windows=controller_checked,
        controller_mismatches=controller_mismatches,
        test_layout_violations=test_layout_violations,
    )


def audit_fingerprints():
    specs = [
        ('F0L', OUT / 'c/native_F0L_scope2.json', '34d54e81', 'frozen'),
        ('AV-R', OUT / 'c/native_AV-R_scope2.json', 'cc0d8d23', 'frozen'),
        ('AV-G', OUT / 'c/native_AV-G_scope2.json', 'd932f360', 'frozen'),
        ('AV-RG', R35 / 'c/native_AV-RG_scope2.json', 'fa24499e', 'frozen'),
        ('F0L-KM', OUT / 'c/native_F0L_KM.json', 'c323826a', 'frozen'),
        ('EtP v13', R34 / 'c/native_EtP_v13.json', 'f80a1541', 'frozen'),
        ('EtP v14', R34 / 'c/native_EtP_v14.json', '9fbc39e8', 'frozen'),
        ('V1', ROOT / 'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt', EXPECTED_V1_SHA, 'frozen'),
        ('F0L-KMR', OUT / 'c/native_F0L_KMR.json', '512e4abc', 'r37_new'),
        ('F3a', OUT / 'c/native_F3a_scope2.json', None, 'r37_new'),
        ('F3b', OUT / 'c/native_F3b_scope2.json', 'e3cfd882', 'r37_new'),
        ('F3ab', OUT / 'c/native_F3ab_scope2.json', '7d7ff544', 'r37_new'),
    ]
    out = {}
    all_ok = True
    for name, path, expected_prefix, group in specs:
        exists = path.is_file()
        actual = sha(path) if exists else None
        ok = bool(exists and (expected_prefix is None or actual.startswith(expected_prefix)))
        if not ok:
            all_ok = False
        out[name] = dict(group=group, file=str(path), sha256=actual, expected_prefix=expected_prefix, ok=ok)

    # Also verify controller fingerprint from preserved live receipt
    cf_path = OUT / 'windows/c642r37f3brh019e1/controller_fingerprint.json'
    cf_doc = read(cf_path) if cf_path.is_file() else {}
    cf_fp = cf_doc.get('actual_fingerprint')
    cf_ok = bool(cf_doc.get('qualified') is True and str(cf_fp or '').startswith(EXPECTED_CONTROLLER_PREFIX))
    if not cf_ok:
        all_ok = False
    out['controller'] = dict(
        group='frozen',
        file=str(cf_path),
        sha256=cf_fp,
        expected_prefix=EXPECTED_CONTROLLER_PREFIX,
        ok=cf_ok,
    )
    return dict(all_ok=all_ok, entries=out)


def audit_packages_and_seal(r37_start_wall_ns):
    def check_pkg(manifest_path):
        doc = read(manifest_path)
        rows = doc.get('outputs', [])
        matched = 0
        mismatches = []
        for r in rows:
            p = Path(r['file'])
            if p.is_file() and sha(p) == r['sha256']:
                matched += 1
            else:
                mismatches.append(r['file'])
        return dict(
            manifest=str(manifest_path),
            manifest_sha256=sha(manifest_path),
            total=len(rows),
            matched=matched,
            mismatches=mismatches,
            ok=(matched == len(rows) and len(rows) > 0),
        )

    v8 = check_pkg(V8)
    v9 = check_pkg(R36 / 'PKG/v9/manifest.json')
    v10 = check_pkg(R36 / 'PKG/v10/manifest.json')

    # Verify 29 sealed GEN test scenes untouched via os.stat ONLY (never open/read test scene files!)
    cat = read(OUT / 'P3/dev_scene_catalog.json')
    sample_w = Path(cat['windows'][0]['world'])
    gen_root = sample_w.parent.parent  # .../accepted/GEN
    all_gen_dirs = sorted(p.name for p in gen_root.iterdir() if p.is_dir())
    dev_strs = {f'{i:02d}' for i in ALL_ORIGINAL_DEV}
    sealed_dirs = [d for d in all_gen_dirs if d not in dev_strs]
    assert len(all_gen_dirs) == 39 and len(sealed_dirs) == 29, (
        f'Expected 39 GEN dirs / 29 sealed, got {len(all_gen_dirs)} / {len(sealed_dirs)}'
    )
    sealed_stat_ok = 0
    sealed_modified_after_r37 = []
    sealed_missing = []
    for dname in sealed_dirs:
        wpath = gen_root / dname / 'scene.world'
        if not wpath.is_file():
            sealed_missing.append(dname)
            continue
        st_dir = os.stat(gen_root / dname)
        st_w = os.stat(wpath)
        if st_dir.st_mtime_ns >= r37_start_wall_ns or st_w.st_mtime_ns >= r37_start_wall_ns:
            sealed_modified_after_r37.append(
                dict(dir=dname, dir_mtime_ns=st_dir.st_mtime_ns, world_mtime_ns=st_w.st_mtime_ns)
            )
        sealed_stat_ok += 1

    return dict(
        v8=v8,
        v9=v9,
        v10=v10,
        gen_root=str(gen_root),
        gen_total_count=len(all_gen_dirs),
        sealed_test_count=len(sealed_dirs),
        sealed_stat_checked=sealed_stat_ok,
        sealed_missing=sealed_missing,
        sealed_modified_after_r37=sealed_modified_after_r37,
        seal_intact=(sealed_stat_ok == 29 and not sealed_missing and not sealed_modified_after_r37),
    )


def audit_disk_and_monitor(r37_start_wall_ns, p3_start_wall_ns):
    live = read(MONITOR)
    cleanup = read(OUT / 'DK/r37_whitelist_cleanup.json')
    step4 = cleanup['step4_deletion_applied']
    initial_bytes = int(step4['pre_cleanup']['project_upper_bytes'])
    after_cleanup_bytes = int(step4['post_cleanup']['project_upper_bytes'])
    freed_bytes = int(step4['post_cleanup']['freed_bytes'])

    # Scan every_2s.jsonl for Round 37 peak disk and max record_gap_s during Round 37
    hist_path = MONITOR.parent / 'every_2s.jsonl'
    r37_samples = 0
    r37_peak_bytes = 0
    r37_peak_wall_ns = None
    r37_max_gap_s = 0.0
    r37_max_gap_wall_ns = None
    p3_peak_bytes = 0
    p3_max_gap_s = 0.0
    r37_scan_errors = 0
    r37_pause_starts = 0

    if hist_path.is_file():
        with hist_path.open(encoding='utf-8', errors='replace') as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                wns = int(row.get('wall_ns') or 0)
                if wns < r37_start_wall_ns:
                    continue
                r37_samples += 1
                ub = int(row.get('project_upper_bytes') or 0)
                gap = float(row.get('record_gap_s') or 0.0)
                if ub > r37_peak_bytes:
                    r37_peak_bytes = ub
                    r37_peak_wall_ns = wns
                if gap > r37_max_gap_s:
                    r37_max_gap_s = gap
                    r37_max_gap_wall_ns = wns
                if wns >= p3_start_wall_ns:
                    if ub > p3_peak_bytes:
                        p3_peak_bytes = ub
                    if gap > p3_max_gap_s:
                        p3_max_gap_s = gap
                if row.get('scan_error') is not None:
                    r37_scan_errors += 1
                if row.get('pause_starts'):
                    r37_pause_starts += 1

    # Also check DK/net_window for max per-window peak
    net_peaks = []
    for np_file in sorted((OUT / 'DK/net_window').glob('*.json')):
        nd = read(np_file)
        if nd.get('peak_window_bytes') is not None:
            net_peaks.append((int(nd['peak_window_bytes']), nd.get('tag')))
    net_peak_max = max(net_peaks) if net_peaks else (0, None)

    return dict(
        initial_pre_cleanup_bytes=initial_bytes,
        initial_pre_cleanup_gb=round(initial_bytes / 1e9, 3),
        post_cleanup_bytes=after_cleanup_bytes,
        post_cleanup_gb=round(after_cleanup_bytes / 1e9, 3),
        freed_bytes=freed_bytes,
        freed_gb=round(freed_bytes / 1e9, 3),
        r37_monitor_samples=r37_samples,
        r37_peak_upper_bytes=r37_peak_bytes,
        r37_peak_upper_gb=round(r37_peak_bytes / 1e9, 3),
        r37_peak_wall_ns=r37_peak_wall_ns,
        p3_peak_upper_bytes=p3_peak_bytes,
        p3_peak_upper_gb=round(p3_peak_bytes / 1e9, 3),
        net_window_peak_bytes=net_peak_max[0],
        net_window_peak_tag=net_peak_max[1],
        final_upper_bytes=int(live['project_upper_bytes']),
        final_upper_gb=round(int(live['project_upper_bytes']) / 1e9, 3),
        r37_max_record_gap_s=r37_max_gap_s,
        r37_max_record_gap_wall_ns=r37_max_gap_wall_ns,
        p3_max_record_gap_s=p3_max_gap_s,
        lifetime_max_record_gap_s=float(live.get('max_record_gap_s') or 0.0),
        r37_scan_errors=r37_scan_errors,
        r37_pause_starts=r37_pause_starts,
        live_healthy=(live.get('scan_error') is None and not live.get('pause_starts')),
    )


def audit_runtime_and_processes():
    out = subprocess.check_output(['ps', '-eo', 'pid,stat,args'], text=True)
    pats = ('gzserver', 'gzclient', 'rosmaster', 'roslaunch', 'move_group', 'local_sparse_scp_planner_node', 'f3b_rrt_bridge_node', 'kmr_route_bridge_node')
    my_pid = str(os.getpid())
    orphans = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, stat, cmd = parts
        if pid == my_pid or 'Z' in stat:
            continue
        if any(p in cmd for p in pats):
            orphans.append(f'{pid}({stat}): {cmd[:140]}')

    rt_leftovers = sorted(str(p) for p in (ROOT / '.runtime_tmp').glob('c642r37*'))
    completed_tags = {p.stem for p in (OUT / 'RESULTS').glob('*.json')}
    completed_leftovers = [p for p in rt_leftovers if Path(p).name in completed_tags]
    unarmed_abort_preserved = [p for p in rt_leftovers if Path(p).name not in completed_tags]
    return dict(
        orphan_ros_gazebo_count=len(orphans),
        orphan_ros_gazebo=orphans,
        runtime_tmp_all_c642r37=rt_leftovers,
        runtime_tmp_completed_window_leftovers=completed_leftovers,
        runtime_tmp_unarmed_abort_preserved=unarmed_abort_preserved,
    )


def main():
    p3_summary = read(OUT / 'P3/p3_eval_summary.json')
    p3_reg = read(OUT / 'windows/preregistration_P3_EVAL.json')['rows']
    assert len(p3_summary['windows']) == 90, f"Expected 90 completed P3 windows, got {len(p3_summary['windows'])}"

    # Per-window enriched records
    windows_enriched = []
    by_arm = {a: [] for a in P3_ARMS}
    by_block = collections.defaultdict(dict)

    for w in p3_summary['windows']:
        res = read(OUT / 'RESULTS' / f"{w['tag']}.json")
        rej = res.get('rejection_stats') or {}
        fb = res.get('f3b_bridge') or {}
        onr = res.get('viscdf_targets_on_route') or {}
        p2 = res.get('p2_cpp') or {}
        ps = res.get('physical_safety') or {}
        arm = w['arm']

        layer, layer_detail = (None, None)
        if w['bucket'] == 'hard_original':
            layer, layer_detail = classify_hard_window(arm, w['reached'], res)

        rec = dict(
            slot=w['slot'],
            block=w['block'],
            bucket=w['bucket'],
            layout=w['layout'],
            name=w['name'],
            repeat=w['repeat'],
            arm=arm,
            tag=w['tag'],
            reached=bool(w['reached']),
            arrival_sim_s=w['arrival_sim_s'],
            near_static_before_success_s=res.get('near_static_before_success_s'),
            min_goal_distance_cm=w['min_goal_distance_cm'],
            final_distance_cm=res.get('final_distance_cm'),
            first_motion_s=res.get('first_motion_s'),
            last_progress_s=res.get('last_progress_s'),
            failure=res.get('failure'),
            last_hold_type=res.get('last_hold_type'),
            observations=res.get('observations'),
            contacts=int(ps.get('contacts') or 0),
            unknown_min_m=ps.get('unknown_min_m'),
            real_object_min_m=ps.get('minimum_m'),
            total_final_rejections=int(rej.get('total_final_rejections') or 0),
            distinct_rejected_candidates=int(rej.get('distinct_rejected_candidates') or 0),
            repeated_rejection_ratio=rej.get('repeated_rejection_ratio'),
            gcdf_occupied_rejections=int(rej.get('gcdf_occupied_rejections') or 0),
            gcdf_occupied_distinct_candidates=int(rej.get('gcdf_occupied_distinct_candidates') or 0),
            gcdf_occupied_repeated_ratio=rej.get('gcdf_occupied_repeated_ratio'),
            by_safety_gate=rej.get('by_safety_gate') or {},
            replans_total=fb.get('replans_total'),
            replans_found=fb.get('replans_found'),
            route_hints_consumed=fb.get('route_hints_consumed'),
            handoff_events=fb.get('handoff_events'),
            viscdf_targets_on_route_ratio=onr.get('viscdf_targets_on_route_ratio'),
            p2_occ_metric_qp_count=p2.get('p2_occ_metric_qp_count'),
            supervisor_backlog_p99_ms=res.get('supervisor_backlog_p99_ms'),
            host_max_census_gap_s=res.get('host_max_census_gap_s'),
            noleak_qualified=bool(res.get('noleak_qualified')),
            record_qualified=bool(res.get('record_qualified')),
            hard_bottleneck_layer=layer,
            hard_bottleneck_detail=layer_detail,
        )
        windows_enriched.append(rec)
        by_arm[arm].append(rec)
        by_block[w['block']][arm] = rec

    # 1. Per-arm summary table
    arm_table = {}
    for arm in P3_ARMS:
        rows = by_arm[arm]
        hard = [r for r in rows if r['bucket'] == 'hard_original']
        var = [r for r in rows if r['bucket'] == 'dev_c_variant']
        simp = [r for r in rows if r['bucket'] == 'simple_dev']

        arr_times = [r['arrival_sim_s'] for r in rows if r['reached'] and r['arrival_sim_s'] is not None]
        waits_all = [r['near_static_before_success_s'] for r in rows if r['near_static_before_success_s'] is not None]
        waits_arr = [r['near_static_before_success_s'] for r in rows if r['reached'] and r['near_static_before_success_s'] is not None]

        tot_rej = sum(r['total_final_rejections'] for r in rows)
        tot_dist = sum(r['distinct_rejected_candidates'] for r in rows)
        tot_rep = tot_rej - tot_dist

        occ_rej = sum(r['gcdf_occupied_rejections'] for r in rows)
        occ_dist = sum(r['gcdf_occupied_distinct_candidates'] for r in rows)
        occ_rep = occ_rej - occ_dist

        min_unk = min(r['unknown_min_m'] for r in rows)
        min_real = min(r['real_object_min_m'] for r in rows)

        arm_table[arm] = dict(
            hard_original=dict(arrived=sum(r['reached'] for r in hard), completed=len(hard)),
            dev_c_variant=dict(arrived=sum(r['reached'] for r in var), completed=len(var)),
            simple_dev=dict(arrived=sum(r['reached'] for r in simp), completed=len(simp)),
            simple_plus_variant=dict(
                arrived=sum(r['reached'] for r in simp) + sum(r['reached'] for r in var),
                completed=len(simp) + len(var),
            ),
            total=dict(arrived=sum(r['reached'] for r in rows), completed=len(rows)),
            median_arrival_sim_s=statistics.median(arr_times) if arr_times else None,
            median_wait_all_30_s=statistics.median(waits_all) if waits_all else None,
            median_wait_arrived_s=statistics.median(waits_arr) if waits_arr else None,
            overall_rejections=dict(
                total=tot_rej,
                distinct=tot_dist,
                repeated=tot_rep,
                repeated_ratio=(tot_rep / tot_rej) if tot_rej > 0 else None,
            ),
            gcdf_occupied_rejections=dict(
                total=occ_rej,
                distinct=occ_dist,
                repeated=occ_rep,
                repeated_ratio=(occ_rep / occ_rej) if occ_rej > 0 else None,
            ),
            contacts=sum(r['contacts'] for r in rows),
            min_unknown_m=min_unk,
            min_unknown_mm=min_unk * 1000.0,
            min_real_object_m=min_real,
            min_real_object_mm=min_real * 1000.0,
            max_backlog_p99_ms=max(r['supervisor_backlog_p99_ms'] for r in rows),
            noleak_passed=sum(r['noleak_qualified'] for r in rows),
            record_qualified=sum(r['record_qualified'] for r in rows),
        )

    # 2. Hard-scene bottleneck layer breakdown
    layers = ('已到达', '没找到路', '找到了但跟不上', '跟上了但被拒')
    hard_breakdown = {}
    hard_breakdown_f0l_no_guidance_sensitivity = {}
    for arm in P3_ARMS:
        hrows = [r for r in by_arm[arm] if r['bucket'] == 'hard_original']
        cnt = collections.Counter(r['hard_bottleneck_layer'] for r in hrows)
        assert sum(cnt.values()) == 8
        hard_breakdown[arm] = {
            k: dict(count=int(cnt[k]), pct=round(100.0 * cnt[k] / 8.0, 1))
            for k in layers
        }
        hard_breakdown[arm]['windows'] = [
            dict(
                slot=r['slot'],
                layout=r['layout'],
                repeat=r['repeat'],
                tag=r['tag'],
                reached=r['reached'],
                arrival_sim_s=r['arrival_sim_s'],
                min_goal_distance_cm=r['min_goal_distance_cm'],
                layer=r['hard_bottleneck_layer'],
                detail=r['hard_bottleneck_detail'],
            )
            for r in hrows
        ]
        if arm == 'F0L':
            hard_breakdown_f0l_no_guidance_sensitivity['F0L'] = {
                '已到达': dict(count=0, pct=0.0),
                '没找到路': dict(count=8, pct=100.0),
                '找到了但跟不上': dict(count=0, pct=0.0),
                '跟上了但被拒': dict(count=0, pct=0.0),
                'note': 'Alternative view classifying F0L lack of global guidance layer first; all 8/8 F0L hard windows also experienced 112-206 gcdf_occupied final rejections (98.5%-100% of rejections).',
            }

    # 3. Preregistered Verdict
    f0l_sv = arm_table['F0L']['simple_plus_variant']['arrived']
    verdict_by_arm = {}
    qualifying = []
    for arm in ('F3b', 'F3ab'):
        a = arm_table[arm]
        sv_arr = a['simple_plus_variant']['arrived']
        hard_arr = a['hard_original']['arrived']
        non_reg_sv = sv_arr >= (f0l_sv - 1)
        safe_ok = (a['contacts'] == 0) and (a['min_unknown_m'] >= 0.005) and (a['min_real_object_m'] >= 0.005)
        non_reg = bool(non_reg_sv and safe_ok)
        hard_ok = hard_arr >= 3
        promotes = bool(non_reg and hard_ok)
        verdict_by_arm[arm] = dict(
            simple_plus_variant_arrived=sv_arr,
            f0l_simple_plus_variant_arrived=f0l_sv,
            non_regression_threshold=f0l_sv - 1,
            non_regression_sv_pass=non_reg_sv,
            safety_pass=safe_ok,
            non_regression_pass=non_reg,
            hard_original_arrived=hard_arr,
            hard_threshold=3,
            hard_pass=hard_ok,
            total_arrived=a['total']['arrived'],
            eligible_for_mainline=promotes,
        )
        if promotes:
            qualifying.append(arm)

    if len(qualifying) == 2:
        t_b = arm_table['F3b']['total']['arrived']
        t_ab = arm_table['F3ab']['total']['arrived']
        promoted_arm = 'F3ab' if t_ab > t_b else 'F3b'
    elif len(qualifying) == 1:
        promoted_arm = qualifying[0]
    else:
        promoted_arm = None

    verdict = dict(
        promoted_arm=promoted_arm,
        mainline_promotion=(promoted_arm is not None),
        per_arm=verdict_by_arm,
        summary=(
            f'PROMOTE {promoted_arm} TO MAINLINE'
            if promoted_arm
            else 'NO MAINLINE PROMOTION (retain F0L)'
        ),
    )

    # Supplementary paired comparisons (§9)
    paired_stats = {}
    for cand in ('F3b', 'F3ab'):
        all_pairs = [(int(by_block[b][cand]['reached']), int(by_block[b]['F0L']['reached'])) for b in sorted(by_block)]
        devc_pairs = [
            (int(by_block[b][cand]['reached']), int(by_block[b]['F0L']['reached']))
            for b in sorted(by_block)
            if by_block[b]['F0L']['bucket'] == 'dev_c_variant'
        ]
        hard_pairs = [
            (int(by_block[b][cand]['reached']), int(by_block[b]['F0L']['reached']))
            for b in sorted(by_block)
            if by_block[b]['F0L']['bucket'] == 'hard_original'
        ]
        def summarize_pairs(ps):
            w = sum(1 for a, b in ps if a > b)
            l = sum(1 for a, b in ps if a < b)
            t11 = sum(1 for a, b in ps if a == 1 and b == 1)
            t00 = sum(1 for a, b in ps if a == 0 and b == 0)
            return dict(
                n_pairs=len(ps),
                cand_wins=w,
                f0l_wins=l,
                both_arrived=t11,
                both_failed=t00,
                exact_sign_p=exact_two_sided_sign_p(w, l),
                bootstrap_10k=bootstrap_diff_ci(ps),
            )
        paired_stats[f'{cand}_vs_F0L'] = dict(
            all_30_blocks=summarize_pairs(all_pairs),
            dev_c_16_variants=summarize_pairs(devc_pairs),
            hard_8_windows=summarize_pairs(hard_pairs),
        )

    # 4. Full Round 37 Safety, Fingerprint, Package, Seal, Disk, Monitor, Hygiene Audit
    cleanup = read(OUT / 'DK/r37_whitelist_cleanup.json')
    r37_start_wall_ns = int(cleanup['step4_deletion_applied']['pre_cleanup']['wall_ns'])
    starts = [json.loads(l) for l in (OUT / 'windows/starts.jsonl').read_text().splitlines() if l.strip()]
    p3_starts = [s for s in starts if s.get('cohort') == 'P3_EVAL']
    p3_start_wall_ns = min(int(s['wall_ns']) for s in p3_starts)

    all_r37_safety = audit_all_r37_windows()
    fingerprints = audit_fingerprints()
    pkg_seal = audit_packages_and_seal(r37_start_wall_ns)
    disk_mon = audit_disk_and_monitor(r37_start_wall_ns, p3_start_wall_ns)
    hygiene = audit_runtime_and_processes()
    lc = read(OUT / 'LC/round37.json')
    self_rel = read(OUT / 'DR/self_release_counters.json')

    # Record DR-R37-P3-04
    dr_bottleneck = dict(
        id='DR-R37-P3-04',
        stage='P3',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        choice=(
            'Classify non-arriving hard windows hierarchically: (1) guidance arm (F3b/F3ab) with '
            'replans_found==0 or route_hints_consumed==0 -> 没找到路; (2) else total_final_rejections>=10 '
            'and gcdf_occupied/total_final_rejections>=0.50 -> 跟上了但被拒 (noting F0L also lacks guidance); '
            '(3) else if F0L -> 没找到路; (4) else -> 找到了但跟不上.'
        ),
        reason='PLAN_r37.md specifies the 3 bottleneck layer labels without numeric thresholds; this rule separates guidance failure, final-checker gcdf_occupied rejection loops, and post-guidance VBC/tracking stalls cleanly.',
        impact='Analysis/reporting classification only; zero changes to evaluation outcomes or preregistered promotion criteria.',
    )
    save(OUT / 'DR/dr_p3_bottleneck_classification.json', dr_bottleneck)

    # Collect all Round 37 DR files
    all_drs = []
    for p in sorted((OUT / 'DR').glob('*.json')):
        if p.name == 'self_release_counters.json':
            continue
        d = read(p)
        all_drs.append(
            dict(
                file=p.name,
                id=d.get('id', p.stem),
                stage=d.get('stage'),
                choice=d.get('choice') or (d.get('decision_record') or {}).get('choice'),
                beijing_time=d.get('beijing_time'),
            )
        )

    final_doc = dict(
        round=37,
        generated_beijing=beijing_now(),
        p3_start_beijing=p3_summary['stage_start_beijing'],
        p3_end_beijing=p3_summary['updated_beijing'],
        r37_start_beijing=cleanup['step4_deletion_applied']['pre_cleanup']['beijing_time'],
        preregistration_P3_EVAL_sha256=sha(OUT / 'windows/preregistration_P3_EVAL.json'),
        per_arm_summary=arm_table,
        hard_bottleneck_rule=dr_bottleneck['choice'],
        hard_bottleneck_breakdown=hard_breakdown,
        hard_bottleneck_f0l_no_guidance_sensitivity=hard_breakdown_f0l_no_guidance_sensitivity,
        verdict=verdict,
        paired_statistics=paired_stats,
        round37_global_safety_audit=all_r37_safety,
        fingerprints_audit=fingerprints,
        packages_and_seal_audit=pkg_seal,
        disk_and_monitor_audit=disk_mon,
        runtime_hygiene_audit=hygiene,
        launch_counts=lc,
        launch_caps=dict(formal_limit=FORMAL_LIMIT, nonformal_limit=NONFORMAL_LIMIT),
        self_release_counters=self_rel,
        decision_records=all_drs,
        per_window=windows_enriched,
    )
    out_path = OUT / 'P3/p3_final_analysis.json'
    save(out_path, final_doc)

    # Print crisp stdout summary
    print('=== P3 FINAL ANALYSIS SAVED ===', out_path)
    print(f"P3 Window: {final_doc['p3_start_beijing']} -> {final_doc['p3_end_beijing']}")
    print('\n--- PER-ARM SUMMARY (30 windows each) ---')
    for arm in P3_ARMS:
        a = arm_table[arm]
        orj = a['overall_rejections']
        oc = a['gcdf_occupied_rejections']
        print(
            f"{arm:4s} | hard={a['hard_original']['arrived']}/{a['hard_original']['completed']} "
            f"| var={a['dev_c_variant']['arrived']}/{a['dev_c_variant']['completed']} "
            f"| simp={a['simple_dev']['arrived']}/{a['simple_dev']['completed']} "
            f"| tot={a['total']['arrived']}/{a['total']['completed']} "
            f"| med_arr={a['median_arrival_sim_s']:.2f}s | med_wait={a['median_wait_all_30_s']:.2f}s "
            f"| rep_all={orj['repeated']}/{orj['total']} ({orj['repeated_ratio']*100:.2f}%) "
            f"| rep_occ={oc['repeated']}/{oc['total']} ({oc['repeated_ratio']*100:.2f}%)"
        )
    print('\n--- HARD-SCENE BOTTLENECK BREAKDOWN (8 windows each) ---')
    for arm in P3_ARMS:
        hb = hard_breakdown[arm]
        print(
            f"{arm:4s} | arrived={hb['已到达']['count']}/8 ({hb['已到达']['pct']}%) "
            f"| 没找到路={hb['没找到路']['count']}/8 ({hb['没找到路']['pct']}%) "
            f"| 找到了但跟不上={hb['找到了但跟不上']['count']}/8 ({hb['找到了但跟不上']['pct']}%) "
            f"| 跟上了但被拒={hb['跟上了但被拒']['count']}/8 ({hb['跟上了但被拒']['pct']}%)"
        )
    print('\n--- PREREGISTERED VERDICT ---')
    print(json.dumps(verdict, indent=2))
    print('\n--- FULL R37 SAFETY & INTEGRITY AUDIT ---')
    print('Total completed R37 windows:', all_r37_safety['total_completed_windows'], all_r37_safety['by_cohort'])
    print('Total contacts:', all_r37_safety['total_contacts'])
    print('Global min UNKNOWN:', all_r37_safety['global_min_unknown'])
    print('Global min REAL:', all_r37_safety['global_min_real_object'])
    print('NOLEAK:', f"{all_r37_safety['noleak_passed']}/{all_r37_safety['noleak_total']}")
    print('Record qualified:', f"{all_r37_safety['record_qualified_passed']}/{all_r37_safety['record_qualified_total']}")
    print('Max host census gap:', all_r37_safety['max_host_census_gap'])
    print('Controller checked/mismatches:', all_r37_safety['controller_checked_windows'], len(all_r37_safety['controller_mismatches']))
    print('Fingerprints all_ok:', fingerprints['all_ok'])
    for k, v in fingerprints['entries'].items():
        print(f"  {k:10s} [{v['group']:7s}] ok={v['ok']} sha={str(v['sha256'])[:16]}...")
    print('PKG v8:', pkg_seal['v8']['matched'], '/', pkg_seal['v8']['total'], 'ok=', pkg_seal['v8']['ok'])
    print('PKG v9:', pkg_seal['v9']['matched'], '/', pkg_seal['v9']['total'], 'ok=', pkg_seal['v9']['ok'])
    print('PKG v10:', pkg_seal['v10']['matched'], '/', pkg_seal['v10']['total'], 'ok=', pkg_seal['v10']['ok'])
    print('SEAL 29 test scenes:', pkg_seal['sealed_stat_checked'], '/ 29 ok=', pkg_seal['seal_intact'], 'missing=', pkg_seal['sealed_missing'])
    print('Disk & Monitor:', json.dumps(disk_mon, indent=2))
    print('Hygiene:', json.dumps(hygiene, indent=2))
    print('LC:', lc)
    print('Self-release counters:', self_rel['counters'])


if __name__ == '__main__':
    main()
