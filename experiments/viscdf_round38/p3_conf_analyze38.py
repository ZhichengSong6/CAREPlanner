#!/usr/bin/env python3
"""Round 38 P3 68-Window Confirmation Analysis, Gate Verdict, Test Candidate Freeze & Full R38 Audit.

Writes:
  - STUDY/viscdf_round38/P3/p3_conf_analysis.json
  - STUDY/viscdf_round38/DR/test_candidate_freeze.json  (ONLY if preregistered test-entry gate PASSED)

SEAL STRICT RULE:
  NEVER opens, reads, lists contents of, or calls os.stat on ANY of the 29 sealed GEN test scene files.
  Test-set seal is verified strictly via Round 38 run manifests, generated_scene_binding receipts,
  and all 70 armed NOLEAK file/exec traces (0 test layouts or sealed paths referenced).
"""
import collections
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from math import comb
from pathlib import Path

CODE = Path(__file__).resolve().parent
for _p in reversed((
    CODE,
    CODE.parent / 'viscdf_round37',
    CODE.parent / 'viscdf_round36',
    CODE.parent / 'viscdf_round35',
    CODE.parent / 'viscdf_round34',
)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common38 import (
    ALL_ORIGINAL_DEV,
    BEIJING,
    DEVC_VARIANTS,
    DISK_HARD_STOP_BYTES,
    DISK_LIMIT_BYTES,
    DISK_MAX_PRELAUNCH_BYTES,
    FORMAL_LIMIT,
    HARD_ORIGINAL_DEV,
    MONITOR,
    NONFORMAL_LIMIT,
    OUT,
    R34,
    R35,
    R36,
    R37,
    ROOT,
    SEED,
    SIMPLE_DEV,
    V8,
    WORKTREE,
    beijing_now,
    read,
    save,
    sha,
)

P3_ARMS = ('F3ap', 'F3abp')
ALLOWED_DEV_LAYOUTS = frozenset(ALL_ORIGINAL_DEV) | frozenset(DEVC_VARIANTS)
ALLOWED_DEV_GEN_DIRS = frozenset(f'{i:02d}' for i in ALL_ORIGINAL_DEV)
SEALED_TEST_GEN_DIRS = frozenset(f'{i:02d}' for i in range(1, 40) if f'{i:02d}' not in ALLOWED_DEV_GEN_DIRS)
assert len(SEALED_TEST_GEN_DIRS) == 29

GEN_PATH_RE = re.compile(r'/GEN/(\d{2})(?:/|$)')
EXPECTED_CONTROLLER_PREFIX = 'eb5c9ab8'
EXPECTED_V1_SHA = '4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002'


def wall_ns_to_beijing(wns):
    if wns is None:
        return None
    return datetime.fromtimestamp(int(wns) / 1e9, tz=BEIJING).strftime('%Y-%m-%d %H:%M:%S %Z')


def exact_two_sided_sign_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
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


def summarize_numeric_diffs(vals):
    if not vals:
        return dict(n=0, median=None, min=None, max=None, mean=None)
    return dict(
        n=len(vals),
        median=float(statistics.median(vals)),
        min=float(min(vals)),
        max=float(max(vals)),
        mean=float(sum(vals) / len(vals)),
    )


def classify_hard_window(arm, reached, res):
    if reached:
        return '已到达', 'arrived_within_60s'
    rej = res.get('rejection_stats') or {}
    fb = res.get('f3b_bridge') or {}
    tot_rej = int(rej.get('total_final_rejections') or 0)
    occ_rej = int(rej.get('gcdf_occupied_rejections') or 0)
    occ_frac = (occ_rej / tot_rej) if tot_rej > 0 else 0.0
    if arm == 'F3abp':
        replans_found = int(fb.get('replans_found') or 0)
        hints_consumed = int(fb.get('route_hints_consumed') or 0)
        if replans_found == 0 or hints_consumed == 0:
            return '没找到路', f'replans_found={replans_found}, hints_consumed={hints_consumed}'
    if tot_rej >= 10 and occ_frac >= 0.50:
        return '跟上了但被拒', f'gcdf_occupied={occ_rej}/{tot_rej} ({occ_frac:.1%}), min_cm={res.get("min_goal_distance_cm"):.2f}'
    if arm == 'F3ap':
        return '找到了但跟不上', f'no_guidance_bridge; min_cm={res.get("min_goal_distance_cm"):.2f}, gcdf_occupied={occ_rej}/{tot_rej}, hold={res.get("last_hold_type")}'
    return '找到了但跟不上', (
        f"replans_found={fb.get('replans_found')}/{fb.get('replans_total')}, "
        f"hints={fb.get('route_hints_consumed')}, min_cm={res.get('min_goal_distance_cm'):.2f}, "
        f"gcdf_occupied={occ_rej}/{tot_rej}, hold={res.get('last_hold_type')}"
    )


def _load_from_window_or_zip(tag, filename):
    direct = OUT / 'windows' / tag / filename
    if direct.is_file():
        return read(direct)
    core_zip = OUT / 'paper_windows/round38' / f'{tag}.zip'
    if core_zip.is_file():
        with zipfile.ZipFile(core_zip) as zf:
            for name in zf.namelist():
                if name.endswith('/' + filename) or name == filename:
                    return json.loads(zf.read(name))
    return None


def audit_all_r38_windows_and_seal():
    """Audit all completed Round 38 windows (2 rehearsals + 68 formal = 70) + strict zero-stat SEAL check."""
    result_files = sorted((OUT / 'RESULTS').glob('*.json'))
    total_contacts = 0
    min_unk = None
    min_real = None
    noleak_pass = 0
    rq_pass = 0
    max_census_gap = None
    max_backlog_p99 = None
    controller_checked = 0
    controller_mismatches = []
    test_layout_violations = []
    noleak_sealed_path_hits = []
    noleak_traces_scanned = 0
    noleak_paths_scanned = 0
    cohort_counts = collections.Counter()

    for rp in result_files:
        tag = rp.stem
        res = read(rp)
        ps = res.get('physical_safety') or {}
        if tag.startswith('c642r38f3aprh'):
            cohort = 'F3AP_RH'
        elif tag.startswith('c642r38f3abprh'):
            cohort = 'F3ABP_RH'
        elif tag.startswith('c642r38p3'):
            cohort = 'P3_CONF'
        else:
            cohort = 'OTHER'
        cohort_counts[cohort] += 1

        layout = res.get('layout') if res.get('layout') is not None else res.get('scene_idx')
        arm = res.get('arm') or res.get('user_stack')
        if layout is None or int(layout) not in ALLOWED_DEV_LAYOUTS:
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

        nl_doc = _load_from_window_or_zip(tag, 'NOLEAK.json')
        nl_ok = bool(res.get('noleak_qualified')) and (nl_doc is None or bool(nl_doc.get('qualified')))
        if nl_ok:
            noleak_pass += 1
        if nl_doc is not None:
            for tf in nl_doc.get('trace_files') or []:
                noleak_traces_scanned += 1
                for qpath in tf.get('queried_paths') or []:
                    noleak_paths_scanned += 1
                    m = GEN_PATH_RE.search(str(qpath))
                    if m and m.group(1) in SEALED_TEST_GEN_DIRS:
                        noleak_sealed_path_hits.append(dict(tag=tag, path=qpath, gen_dir=m.group(1)))

        rq_ok = bool(res.get('record_qualified'))
        if rq_ok:
            rq_pass += 1

        cgap = res.get('host_max_census_gap_s')
        if cgap is not None:
            cgap_f = float(cgap)
            if max_census_gap is None or cgap_f > max_census_gap['gap_s']:
                max_census_gap = dict(gap_s=cgap_f, tag=tag, cohort=cohort, arm=arm, layout=layout)

        b99 = res.get('supervisor_backlog_p99_ms')
        if b99 is not None:
            b99_f = float(b99)
            if max_backlog_p99 is None or b99_f > max_backlog_p99['p99_ms']:
                max_backlog_p99 = dict(p99_ms=b99_f, tag=tag, cohort=cohort, arm=arm, layout=layout)

        cf_doc = _load_from_window_or_zip(tag, 'controller_fingerprint.json')
        if cf_doc is not None:
            controller_checked += 1
            fp = str(cf_doc.get('actual_fingerprint') or '')
            if not (cf_doc.get('qualified') is True and fp.startswith(EXPECTED_CONTROLLER_PREFIX)):
                controller_mismatches.append(dict(tag=tag, actual=fp, qualified=cf_doc.get('qualified')))

    # Also verify all preregistration manifests & any remaining generated_scene_binding.json (incl. unarmed abort)
    prereg_checked = []
    for pfile in sorted((OUT / 'windows').glob('preregistration_*.json')):
        pdoc = read(pfile)
        rows = pdoc.get('rows', [])
        bad = [
            r.get('generated_scene_index')
            for r in rows
            if r.get('generated_scene_index') is not None and int(r['generated_scene_index']) not in ALLOWED_DEV_LAYOUTS
        ]
        if bad:
            test_layout_violations.append(dict(manifest=pfile.name, bad_layouts=bad))
        prereg_checked.append(dict(file=pfile.name, rows=len(rows), bad_layouts=len(bad)))

    bindings_checked = 0
    for bfile in sorted((OUT / 'windows').glob('*/generated_scene_binding.json')):
        bdoc = read(bfile)
        idx = bdoc.get('index')
        if idx is None or int(idx) not in ALLOWED_DEV_LAYOUTS:
            test_layout_violations.append(dict(binding=str(bfile), layout=idx))
        bindings_checked += 1

    seal_audit = dict(
        method='manifest_and_noleak_trace_only_zero_test_file_io_or_stat',
        sealed_test_scene_count=len(SEALED_TEST_GEN_DIRS),
        preregistration_manifests_checked=prereg_checked,
        window_bindings_checked=bindings_checked,
        noleak_traces_scanned=noleak_traces_scanned,
        noleak_queried_paths_scanned=noleak_paths_scanned,
        test_layout_violations=test_layout_violations,
        noleak_sealed_path_hits=noleak_sealed_path_hits,
        seal_intact=(not test_layout_violations and not noleak_sealed_path_hits and noleak_pass == len(result_files)),
    )

    safety_audit = dict(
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
        max_supervisor_backlog_p99=max_backlog_p99,
        controller_checked_windows=controller_checked,
        controller_mismatches=controller_mismatches,
        test_layout_violations=test_layout_violations,
    )
    return safety_audit, seal_audit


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
        ('F0L-KMR', R37 / 'c/native_F0L_KMR.json', '512e4abc', 'r37'),
        ('F3a', OUT / 'c/native_F3a_scope2.json', '285fda06', 'r37'),
        ('F3b', OUT / 'c/native_F3b_scope2.json', 'e3cfd882', 'r37'),
        ('F3ab', OUT / 'c/native_F3ab_scope2.json', '7d7ff544', 'r37'),
        ('F3ap', OUT / 'c/native_F3ap_scope2.json', '22cdd037', 'r38_new'),
        ('F3abp', OUT / 'c/native_F3abp_scope2.json', 'e5a2e944', 'r38_new'),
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

    # Verify all 26 binaries on disk for both Round 38 prime builds
    prime_binaries_audit = {}
    for arm, fname in (('F3ap', 'native_F3ap_scope2.json'), ('F3abp', 'native_F3abp_scope2.json')):
        mdoc = read(OUT / 'c' / fname)
        bins = mdoc.get('binaries', {})
        matched = 0
        mismatches = []
        for rel, entry in bins.items():
            p = Path(entry['file'])
            if p.is_file() and sha(p) == entry['sha256']:
                matched += 1
            else:
                mismatches.append(rel)
        ok = (matched == len(bins) and len(bins) == 26)
        if not ok:
            all_ok = False
        prime_binaries_audit[arm] = dict(total=len(bins), matched=matched, mismatches=mismatches, ok=ok)

    # Verify controller baseline receipt
    ctrl_path = OUT / 'controller/baseline.json'
    ctrl_doc = read(ctrl_path) if ctrl_path.is_file() else {}
    ctrl_fp = str(ctrl_doc.get('fingerprint') or '')
    ctrl_ok = ctrl_fp.startswith(EXPECTED_CONTROLLER_PREFIX)
    if not ctrl_ok:
        all_ok = False
    out['controller'] = dict(
        group='frozen',
        file=str(ctrl_path),
        sha256=ctrl_fp,
        expected_prefix=EXPECTED_CONTROLLER_PREFIX,
        ok=ctrl_ok,
    )
    return dict(all_ok=all_ok, entries=out, prime_binaries_audit=prime_binaries_audit)


def audit_packages():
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
    return dict(v8=v8, v9=v9, v10=v10, all_ok=bool(v8['ok'] and v9['ok'] and v10['ok']))


def audit_disk_and_monitor(r38_start_wall_ns, p3_start_wall_ns):
    live = read(MONITOR)
    hist_path = MONITOR.parent / 'every_2s.jsonl'
    r38_samples = 0
    r38_initial_bytes = None
    r38_initial_wall_ns = None
    p3_initial_bytes = None
    p3_initial_wall_ns = None
    r38_peak_bytes = 0
    r38_peak_wall_ns = None
    r38_max_gap_s = 0.0
    r38_max_gap_wall_ns = None
    p3_peak_bytes = 0
    p3_peak_wall_ns = None
    p3_max_gap_s = 0.0
    r38_scan_errors = 0
    r38_pause_starts = 0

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
                if wns < r38_start_wall_ns:
                    continue
                r38_samples += 1
                ub = int(row.get('project_upper_bytes') or 0)
                gap = float(row.get('record_gap_s') or 0.0)
                if r38_initial_bytes is None:
                    r38_initial_bytes = ub
                    r38_initial_wall_ns = wns
                if ub > r38_peak_bytes:
                    r38_peak_bytes = ub
                    r38_peak_wall_ns = wns
                if gap > r38_max_gap_s:
                    r38_max_gap_s = gap
                    r38_max_gap_wall_ns = wns
                if wns >= p3_start_wall_ns:
                    if p3_initial_bytes is None:
                        p3_initial_bytes = ub
                        p3_initial_wall_ns = wns
                    if ub > p3_peak_bytes:
                        p3_peak_bytes = ub
                        p3_peak_wall_ns = wns
                    if gap > p3_max_gap_s:
                        p3_max_gap_s = gap
                if row.get('scan_error') is not None:
                    r38_scan_errors += 1
                if row.get('pause_starts'):
                    r38_pause_starts += 1

    net_peaks = []
    net_deltas = []
    for np_file in sorted((OUT / 'DK/net_window').glob('*.json')):
        nd = read(np_file)
        if nd.get('peak_window_bytes') is not None:
            net_peaks.append((int(nd['peak_window_bytes']), nd.get('tag')))
        if nd.get('bytes_delta') is not None and nd.get('cohort') == 'P3_CONF':
            net_deltas.append(int(nd['bytes_delta']))
    net_peak_max = max(net_peaks) if net_peaks else (0, None)
    final_bytes = int(live['project_upper_bytes'])

    return dict(
        r38_initial_bytes=r38_initial_bytes,
        r38_initial_gb=round(r38_initial_bytes / 1e9, 3) if r38_initial_bytes is not None else None,
        r38_initial_beijing=wall_ns_to_beijing(r38_initial_wall_ns),
        p3_initial_bytes=p3_initial_bytes,
        p3_initial_gb=round(p3_initial_bytes / 1e9, 3) if p3_initial_bytes is not None else None,
        p3_initial_beijing=wall_ns_to_beijing(p3_initial_wall_ns),
        r38_monitor_samples=r38_samples,
        r38_peak_upper_bytes=r38_peak_bytes,
        r38_peak_upper_gb=round(r38_peak_bytes / 1e9, 3),
        r38_peak_beijing=wall_ns_to_beijing(r38_peak_wall_ns),
        p3_peak_upper_bytes=p3_peak_bytes,
        p3_peak_upper_gb=round(p3_peak_bytes / 1e9, 3),
        p3_peak_beijing=wall_ns_to_beijing(p3_peak_wall_ns),
        net_window_peak_bytes=net_peak_max[0],
        net_window_peak_gb=round(net_peak_max[0] / 1e9, 3),
        net_window_peak_tag=net_peak_max[1],
        p3_mean_net_bytes_per_window=int(round(sum(net_deltas) / len(net_deltas))) if net_deltas else None,
        p3_mean_net_mb_per_window=round((sum(net_deltas) / len(net_deltas)) / 1e6, 2) if net_deltas else None,
        final_upper_bytes=final_bytes,
        final_upper_gb=round(final_bytes / 1e9, 3),
        under_92gb_prelaunch=(final_bytes <= DISK_MAX_PRELAUNCH_BYTES),
        peak_under_98gb_hard_stop=(r38_peak_bytes < DISK_HARD_STOP_BYTES),
        r38_max_record_gap_s=r38_max_gap_s,
        r38_max_record_gap_beijing=wall_ns_to_beijing(r38_max_gap_wall_ns),
        p3_max_record_gap_s=p3_max_gap_s,
        lifetime_max_record_gap_s=float(live.get('max_record_gap_s') or 0.0),
        r38_scan_errors=r38_scan_errors,
        r38_pause_starts=r38_pause_starts,
        live_healthy=(live.get('scan_error') is None and not live.get('pause_starts')),
    )


def audit_runtime_and_processes():
    out = subprocess.check_output(['ps', '-eo', 'pid,stat,args'], text=True)
    pats = (
        'gzserver',
        'gzclient',
        'rosmaster',
        'roslaunch',
        'move_group',
        'local_sparse_scp_planner_node',
        'vbc_deadline_waypoint',
        'f3b_rrt_bridge_node',
        'kmr_route_bridge_node',
    )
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

    rt_leftovers = sorted(str(p) for p in (ROOT / '.runtime_tmp').glob('c642r38*'))
    completed_tags = {p.stem for p in (OUT / 'RESULTS').glob('*.json')}
    completed_leftovers = [p for p in rt_leftovers if Path(p).name in completed_tags]
    unarmed_abort_preserved = [p for p in rt_leftovers if Path(p).name not in completed_tags]
    return dict(
        orphan_ros_gazebo_count=len(orphans),
        orphan_ros_gazebo=orphans,
        runtime_tmp_all_c642r38=rt_leftovers,
        runtime_tmp_completed_window_leftovers=completed_leftovers,
        runtime_tmp_unarmed_abort_preserved=unarmed_abort_preserved,
    )


def main():
    p3_summary = read(OUT / 'P3/p3_conf_summary.json')
    assert len(p3_summary['windows']) == 68, f"Expected 68 completed P3 windows, got {len(p3_summary['windows'])}"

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
            p2_occ_metric_qp_count=int(p2.get('p2_occ_metric_qp_count') or 0),
            p2_occ_lipschitz_exhausted_hold_count=int(p2.get('p2_occ_lipschitz_exhausted_hold_count') or 0),
            p2_occ_repair_candidate_wait_count=int(p2.get('p2_occ_repair_candidate_wait_count') or 0),
            p2_occ_nonlinear_exhausted_hold_count=int(p2.get('p2_occ_nonlinear_exhausted_hold_count') or 0),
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

    # 1. Per-arm summary (34 windows each)
    arm_table = {}
    for arm in P3_ARMS:
        rows = by_arm[arm]
        assert len(rows) == 34, f'{arm}: expected 34 windows, got {len(rows)}'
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
            var_plus_simple=dict(
                arrived=sum(r['reached'] for r in var) + sum(r['reached'] for r in simp),
                completed=len(var) + len(simp),
            ),
            total=dict(arrived=sum(r['reached'] for r in rows), completed=len(rows)),
            median_arrival_sim_s=statistics.median(arr_times) if arr_times else None,
            median_wait_all_34_s=statistics.median(waits_all) if waits_all else None,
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
            p2_telemetry=dict(
                p2_occ_metric_qp_count=sum(r['p2_occ_metric_qp_count'] for r in rows),
                p2_occ_lipschitz_exhausted_hold_count=sum(r['p2_occ_lipschitz_exhausted_hold_count'] for r in rows),
                p2_occ_repair_candidate_replacement_wait_count=sum(r['p2_occ_repair_candidate_wait_count'] for r in rows),
                p2_occ_nonlinear_exhausted_hold_count=sum(r['p2_occ_nonlinear_exhausted_hold_count'] for r in rows),
                windows_with_lipschitz_hold=sum(1 for r in rows if r['p2_occ_lipschitz_exhausted_hold_count'] > 0),
                windows_with_repair_wait=sum(1 for r in rows if r['p2_occ_repair_candidate_wait_count'] > 0),
            ),
            contacts=sum(r['contacts'] for r in rows),
            min_unknown_m=min_unk,
            min_unknown_mm=min_unk * 1000.0,
            min_real_object_m=min_real,
            min_real_object_mm=min_real * 1000.0,
            max_backlog_p99_ms=max(r['supervisor_backlog_p99_ms'] for r in rows),
            noleak_passed=sum(r['noleak_qualified'] for r in rows),
            record_qualified=sum(r['record_qualified'] for r in rows),
            failed_windows=[
                dict(
                    slot=r['slot'],
                    block=r['block'],
                    bucket=r['bucket'],
                    name=r['name'],
                    layout=r['layout'],
                    repeat=r['repeat'],
                    tag=r['tag'],
                    min_goal_distance_cm=r['min_goal_distance_cm'],
                    failure=r['failure'],
                    last_hold_type=r['last_hold_type'],
                    total_final_rejections=r['total_final_rejections'],
                    gcdf_occupied_rejections=r['gcdf_occupied_rejections'],
                    p2_occ_lipschitz_exhausted_hold_count=r['p2_occ_lipschitz_exhausted_hold_count'],
                )
                for r in rows
                if not r['reached']
            ],
        )

    # 2. Paired comparison (F3ap vs F3abp across all 34 blocks)
    def paired_bucket(blocks):
        pairs = []
        f3ap_win_blocks = []
        f3abp_win_blocks = []
        arr_diffs = []
        wait_diffs_joint = []
        wait_diffs_all = []
        for b in blocks:
            ra = by_block[b]['F3ap']
            rb = by_block[b]['F3abp']
            a, b_ok = int(ra['reached']), int(rb['reached'])
            pairs.append((a, b_ok))
            label = f"{ra['name']}(r{ra['repeat']})" if ra['bucket'] == 'hard_original' else ra['name']
            if a > b_ok:
                f3ap_win_blocks.append(label)
            elif b_ok > a:
                f3abp_win_blocks.append(label)
            if a == 1 and b_ok == 1:
                if ra['arrival_sim_s'] is not None and rb['arrival_sim_s'] is not None:
                    arr_diffs.append(float(ra['arrival_sim_s']) - float(rb['arrival_sim_s']))
                if ra['near_static_before_success_s'] is not None and rb['near_static_before_success_s'] is not None:
                    wait_diffs_joint.append(float(ra['near_static_before_success_s']) - float(rb['near_static_before_success_s']))
            if ra['near_static_before_success_s'] is not None and rb['near_static_before_success_s'] is not None:
                wait_diffs_all.append(float(ra['near_static_before_success_s']) - float(rb['near_static_before_success_s']))
        w = len(f3ap_win_blocks)
        l = len(f3abp_win_blocks)
        t11 = sum(1 for a, b_ok in pairs if a == 1 and b_ok == 1)
        t00 = sum(1 for a, b_ok in pairs if a == 0 and b_ok == 0)
        return dict(
            n_blocks=len(blocks),
            f3ap_wins=w,
            f3abp_wins=l,
            both_arrived=t11,
            both_failed=t00,
            f3ap_win_blocks=f3ap_win_blocks,
            f3abp_win_blocks=f3abp_win_blocks,
            exact_sign_p=exact_two_sided_sign_p(w, l),
            bootstrap_10k=bootstrap_diff_ci(pairs),
            arrival_diff_f3ap_minus_f3abp_joint_s=summarize_numeric_diffs(arr_diffs),
            wait_diff_f3ap_minus_f3abp_joint_s=summarize_numeric_diffs(wait_diffs_joint),
            wait_diff_f3ap_minus_f3abp_all_s=summarize_numeric_diffs(wait_diffs_all),
        )

    all_blocks = sorted(by_block)
    paired_comparison = dict(
        all_34=paired_bucket(all_blocks),
        hard_12=paired_bucket([b for b in all_blocks if by_block[b]['F3ap']['bucket'] == 'hard_original']),
        dev_c_16=paired_bucket([b for b in all_blocks if by_block[b]['F3ap']['bucket'] == 'dev_c_variant']),
        simple_6=paired_bucket([b for b in all_blocks if by_block[b]['F3ap']['bucket'] == 'simple_dev']),
        var_plus_simple_22=paired_bucket([b for b in all_blocks if by_block[b]['F3ap']['bucket'] != 'hard_original']),
    )

    # 3. Exact Preregistered Selection & Test-Entry Gate Verdict
    a_hard = arm_table['F3ap']['hard_original']['arrived']
    b_hard = arm_table['F3abp']['hard_original']['arrived']
    a_vs = arm_table['F3ap']['var_plus_simple']['arrived']
    b_vs = arm_table['F3abp']['var_plus_simple']['arrived']

    prefer_f3ap_hard = a_hard >= (b_hard - 1)
    prefer_f3ap_vs = a_vs >= (b_vs - 1)
    selected_arm = 'F3ap' if (prefer_f3ap_hard and prefer_f3ap_vs) else 'F3abp'
    selected_display = "F3a'" if selected_arm == 'F3ap' else "F3ab'"

    sel = arm_table[selected_arm]
    gate_checks = dict(
        hard_ge_8_of_12=dict(value=sel['hard_original']['arrived'], threshold=8, denom=12, passed=sel['hard_original']['arrived'] >= 8),
        var_plus_simple_ge_17_of_22=dict(value=sel['var_plus_simple']['arrived'], threshold=17, denom=22, passed=sel['var_plus_simple']['arrived'] >= 17),
        contacts_eq_0=dict(value=sel['contacts'], threshold=0, passed=sel['contacts'] == 0),
        min_unknown_ge_5mm=dict(value_mm=sel['min_unknown_mm'], threshold_mm=5.0, passed=sel['min_unknown_m'] >= 0.005),
        min_real_ge_5mm=dict(value_mm=sel['min_real_object_mm'], threshold_mm=5.0, passed=sel['min_real_object_m'] >= 0.005),
    )
    gate_passed = all(c['passed'] for c in gate_checks.values())

    verdict = dict(
        selection_rule="If F3a'_hard >= F3ab'_hard - 1 AND F3a'_(var+simple) >= F3ab'_(var+simple) - 1 -> select F3a' (simpler); else select F3ab'",
        f3ap_hard=a_hard,
        f3abp_hard=b_hard,
        f3ap_var_plus_simple=a_vs,
        f3abp_var_plus_simple=b_vs,
        prefer_f3ap_hard=prefer_f3ap_hard,
        prefer_f3ap_var_plus_simple=prefer_f3ap_vs,
        selected_arm=selected_arm,
        selected_display_name=selected_display,
        test_entry_gate_checks=gate_checks,
        test_entry_gate_passed=gate_passed,
        status=('TEST_CANDIDATE_FROZEN' if gate_passed else 'GATE_FAILED_NO_TEST_ENTRY'),
    )

    # Hard-scene bottleneck summary (informative regardless of gate outcome)
    hard_breakdown = {}
    layers = ('已到达', '没找到路', '找到了但跟不上', '跟上了但被拒')
    for arm in P3_ARMS:
        hrows = [r for r in by_arm[arm] if r['bucket'] == 'hard_original']
        cnt = collections.Counter(r['hard_bottleneck_layer'] for r in hrows)
        hard_breakdown[arm] = {k: dict(count=int(cnt[k]), pct=round(100.0 * cnt[k] / 12.0, 1)) for k in layers}

    # 4. Full Round 38 Safety, Fingerprint, Package, Seal, Disk, Monitor, Hygiene Audit
    proto = read(OUT / 'protocol.json')
    r38_start_wall_ns = int(proto['wall_ns'])
    starts = [json.loads(l) for l in (OUT / 'windows/starts.jsonl').read_text().splitlines() if l.strip()]
    p3_starts = [s for s in starts if s.get('cohort') == 'P3_CONF']
    p3_start_wall_ns = min(int(s['wall_ns']) for s in p3_starts)

    safety_audit, seal_audit = audit_all_r38_windows_and_seal()
    fingerprints = audit_fingerprints()
    packages = audit_packages()
    disk_mon = audit_disk_and_monitor(r38_start_wall_ns, p3_start_wall_ns)
    hygiene = audit_runtime_and_processes()
    lc = read(OUT / 'LC/round38.json')
    self_rel = read(OUT / 'DR/self_release_counters.json')

    # Freeze record (ONLY if gate PASSED)
    freeze_path = OUT / 'DR/test_candidate_freeze.json'
    freeze_record = None
    if gate_passed:
        manifest_name = 'native_F3ap_scope2.json' if selected_arm == 'F3ap' else 'native_F3abp_scope2.json'
        manifest_path = OUT / 'c' / manifest_name
        mdoc = read(manifest_path)
        manifest_sha = sha(manifest_path)
        verified_binaries = {}
        for rel, entry in sorted(mdoc['binaries'].items()):
            actual_bsha = sha(Path(entry['file']))
            assert actual_bsha == entry['sha256'], f'Binary SHA mismatch for {rel}: {actual_bsha} != {entry["sha256"]}'
            verified_binaries[rel] = dict(file=entry['file'], sha256=actual_bsha)
        assert len(verified_binaries) == 26, f'Expected 26 binaries, got {len(verified_binaries)}'
        qual_path = OUT / 'qualification' / f'R38_{selected_arm}.json'
        freeze_record = dict(
            id='DR-R38-P3-03',
            stage='P3',
            label='测试候选',
            status='FROZEN_TEST_CANDIDATE',
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
            round=38,
            selected_arm=selected_arm,
            selected_display_name=selected_display,
            manifest_file=str(manifest_path),
            manifest_sha256=manifest_sha,
            source_tree=mdoc.get('source_tree'),
            parent_F0L_manifest_sha256=mdoc.get('parent_F0L_manifest_sha256'),
            parent_f3a_manifest_sha256=mdoc.get('parent_f3a_manifest_sha256'),
            p2_occupied_metric_qp=mdoc.get('p2_occupied_metric_qp'),
            p2_trust_region_fix=mdoc.get('p2_trust_region_fix'),
            p2_final_iter_trust_rad=mdoc.get('p2_final_iter_trust_rad'),
            binary_count=len(verified_binaries),
            binaries=verified_binaries,
            rehearsal_qualification_file=str(qual_path),
            rehearsal_qualification_sha256=sha(qual_path),
            preregistration_P3_CONF_sha256=sha(OUT / 'windows/preregistration_P3_CONF.json'),
            verdict=verdict,
            choice=f'Freeze {selected_display} ({selected_arm}, manifest {manifest_sha[:8]}...) as "测试候选" after passing all preregistered Round 38 P3 selection and test-entry gate criteria.',
            reason=f"F3a' matched F3ab' on hard ({a_hard}/12 vs {b_hard}/12) and var+simple ({a_vs}/22 vs {b_vs}/22) while being simpler (no RRT guidance bridge) and faster (median arrival {arm_table['F3ap']['median_arrival_sim_s']:.2f}s vs {arm_table['F3abp']['median_arrival_sim_s']:.2f}s), passing hard>=8/12, var+simple>=17/22, contacts==0, and min clearances >=5mm.",
            impact='Selected test candidate build and all 26 binary SHAs are frozen for conditional P5 test preregistration draft; test execution remains gated on explicit user approval.',
        )
        save(freeze_path, freeze_record)

    # Collect all Round 38 DRs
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
        round=38,
        generated_beijing=beijing_now(),
        r38_start_beijing=proto.get('beijing_time'),
        p3_start_beijing=p3_summary['stage_start_beijing'],
        p3_end_beijing=p3_summary['updated_beijing'],
        preregistration_P3_CONF_sha256=sha(OUT / 'windows/preregistration_P3_CONF.json'),
        per_arm_summary=arm_table,
        paired_comparison=paired_comparison,
        verdict=verdict,
        test_candidate_freeze_file=str(freeze_path) if freeze_record else None,
        test_candidate_freeze_sha256=sha(freeze_path) if freeze_record else None,
        hard_bottleneck_breakdown=hard_breakdown,
        round38_global_safety_audit=safety_audit,
        seal_audit=seal_audit,
        fingerprints_audit=fingerprints,
        packages_audit=packages,
        disk_and_monitor_audit=disk_mon,
        runtime_hygiene_audit=hygiene,
        launch_counts=lc,
        launch_caps=dict(formal_limit=FORMAL_LIMIT, nonformal_limit=NONFORMAL_LIMIT),
        self_release_counters=self_rel,
        decision_records=all_drs,
        per_window=windows_enriched,
    )
    out_path = OUT / 'P3/p3_conf_analysis.json'
    save(out_path, final_doc)

    # Crisp stdout report
    print('=== R38 P3 CONF ANALYSIS SAVED ===', out_path)
    print(f"R38 start: {final_doc['r38_start_beijing']} | P3: {final_doc['p3_start_beijing']} -> {final_doc['p3_end_beijing']}")
    print('\n--- PER-ARM SUMMARY (34 windows each) ---')
    for arm in P3_ARMS:
        a = arm_table[arm]
        orj = a['overall_rejections']
        oc = a['gcdf_occupied_rejections']
        p2t = a['p2_telemetry']
        print(
            f"{arm:5s} | hard={a['hard_original']['arrived']}/12 | var={a['dev_c_variant']['arrived']}/16 "
            f"| simp={a['simple_dev']['arrived']}/6 | var+simp={a['var_plus_simple']['arrived']}/22 "
            f"| tot={a['total']['arrived']}/34 | med_arr={a['median_arrival_sim_s']:.2f}s "
            f"| med_wait(all34)={a['median_wait_all_34_s']:.2f}s med_wait(arr)={a['median_wait_arrived_s']:.2f}s "
            f"| rep_all={orj['repeated']}/{orj['total']} ({orj['repeated_ratio']*100:.2f}%) "
            f"| rep_occ={oc['repeated']}/{oc['total']} ({oc['repeated_ratio']*100:.2f}%) "
            f"| lip_hold={p2t['p2_occ_lipschitz_exhausted_hold_count']} (wins={p2t['windows_with_lipschitz_hold']}) "
            f"| rep_wait={p2t['p2_occ_repair_candidate_replacement_wait_count']} (wins={p2t['windows_with_repair_wait']})"
        )
    print('\n--- PAIRED COMPARISON (F3ap vs F3abp) ---')
    for k in ('all_34', 'hard_12', 'dev_c_16', 'simple_6', 'var_plus_simple_22'):
        pc = paired_comparison[k]
        ad = pc['arrival_diff_f3ap_minus_f3abp_joint_s']
        wd = pc['wait_diff_f3ap_minus_f3abp_joint_s']
        print(
            f"{k:18s} | F3ap_win={pc['f3ap_wins']} F3abp_win={pc['f3abp_wins']} both1={pc['both_arrived']} both0={pc['both_failed']} "
            f"| sign_p={pc['exact_sign_p']:.4f} | win_a={pc['f3ap_win_blocks']} win_b={pc['f3abp_win_blocks']} "
            f"| dArr(n={ad['n']}): med={ad['median']:.2f}s [{ad['min']:.2f}, {ad['max']:.2f}] "
            f"| dWait_joint(n={wd['n']}): med={wd['median']:.2f}s [{wd['min']:.2f}, {wd['max']:.2f}]"
        )
    print('\n--- VERDICT ---')
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    if freeze_record:
        print(f"TEST_CANDIDATE_FREEZE saved: {freeze_path} sha={sha(freeze_path)[:16]}... binaries={freeze_record['binary_count']}")
    print('\n--- FULL R38 AUDIT ---')
    print('Completed windows:', safety_audit['total_completed_windows'], safety_audit['by_cohort'])
    print('Total contacts:', safety_audit['total_contacts'])
    print('Global min UNKNOWN:', safety_audit['global_min_unknown'])
    print('Global min REAL:', safety_audit['global_min_real_object'])
    print('NOLEAK:', f"{safety_audit['noleak_passed']}/{safety_audit['noleak_total']}")
    print('Record qualified:', f"{safety_audit['record_qualified_passed']}/{safety_audit['record_qualified_total']}")
    print('Max host census gap:', safety_audit['max_host_census_gap'])
    print('Max supervisor backlog p99:', safety_audit['max_supervisor_backlog_p99'])
    print('Controller checked/mismatches:', safety_audit['controller_checked_windows'], len(safety_audit['controller_mismatches']))
    print('SEAL intact:', seal_audit['seal_intact'], f"(traces={seal_audit['noleak_traces_scanned']}, paths={seal_audit['noleak_queried_paths_scanned']}, hits={len(seal_audit['noleak_sealed_path_hits'])})")
    print('Fingerprints all_ok:', fingerprints['all_ok'], 'prime_bins:', fingerprints['prime_binaries_audit'])
    print('Packages all_ok:', packages['all_ok'],
          f"v8={packages['v8']['matched']}/{packages['v8']['total']}",
          f"v9={packages['v9']['matched']}/{packages['v9']['total']}",
          f"v10={packages['v10']['matched']}/{packages['v10']['total']}")
    print('Disk & Monitor:', json.dumps(disk_mon, indent=2))
    print('Hygiene:', json.dumps(hygiene, indent=2))
    print('LC:', lc)
    print('Self-release:', self_rel['counters'])
    print('DRs:', [d['id'] for d in all_drs])


if __name__ == '__main__':
    main()
