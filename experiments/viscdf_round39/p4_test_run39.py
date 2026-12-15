#!/usr/bin/env python3
"""Round 39 P4 Sealed Test-Set Formal Execution Runner (TEST_R1 & TEST_R2, 5 Arms, STRICT NOPEEK).

Participating Arms (5): F3a' ('F3ap'), F0L, Cand-AV-R, Cand-AV-O3S, Cand-AV-G.

Key Protocol Invariants Enforced by Code:
  1. STRICT NOPEEK:
       - During --repeat 1 / --repeat 2, NEVER reads, computes, logs, or prints `reached`,
         `arrival_sim_s`, `near_static_before_success_s`, arrival counts, arrival rates,
         wins/losses, or per-arm performance comparisons!
       - Captures child --launch-single / --finish stdout/stderr to per-window runner logs
         under STUDY/viscdf_round39/P4/logs/ (echoing only on error).
       - Every 10 completed windows (and at clean repeat end / clean block boundary stop),
         prints and appends to STUDY/viscdf_round39/P4/status_lines.log ONE line containing
         ONLY safety & facility metrics:
           [P4_STATUS] rep=R done=N/M contacts=0 min_unk_mm=... min_real_mm=...
           disk_gb=... backlog_p99_max_ms=... noleak=N/N facility_reruns=...
  2. FREEZE:
       - Verifies all 5 arm manifests (exact SHA-256), all 5x26=130 binaries on disk,
         controller baseline (eb5c9ab8...), and V1 checkpoint (4f395926...) at startup and
         after each repeat.
  3. TESTLOG:
       - Logs every test scene .world read during prep and postprocess via common39.log_test_access().
  4. P3 Facility-Rerun Rules:
       - Unarmed abort (arm_count == 0): auto-retry up to 2 times per window (max attempt=3),
         counted as nonformal (hard cap nonformal <= 15).
       - Armed window (arm_count >= 1): counts as final result UNLESS a pre-listed facility fault
         (Gazebo crash, ROS master drop, disk-gate false block) occurred, in which case max 1
         rerun per window + append DR record to STUDY/viscdf_round39/DR/p4_facility_reruns.jsonl.
  5. Safety Hard Stop & Clean Block-Boundary Disk Truncation:
       - Any contacts > 0, unk_min < 5 mm, real_min < 5 mm, or fingerprint mismatch ->
         immediately write STUDY/viscdf_round39/SAFETY/stop.json and exit non-zero.
       - Disk gate: <= 92.0 GB prelaunch, >= 98.0 GB immediate hard stop. If prelaunch disk
         exceeds 92.0 GB before starting a NEW 5-arm scene block, stop cleanly at the complete
         scene-block boundary and write STUDY/viscdf_round39/P4/clean_block_truncation.json.

Usage:
  python3 p4_test_run39.py --self-test                  # Unit tests (no Gazebo, 0 test reads)
  python3 p4_test_run39.py --dry-run                    # Dual-dir (WT + ROOT) dry-run on 1st 5-arm block of TEST_R1 + cleanup
  python3 p4_test_run39.py --repeat 1 [--max-blocks N]  # Execute TEST_R1 serially (resumable, NOPEEK)
  python3 p4_test_run39.py --repeat 2 [--max-blocks N]  # Execute TEST_R2 serially (resumable, NOPEEK)
  python3 p4_test_run39.py --finish TAG                 # Postprocess, audit, qualify, retain (NOPEEK output)
"""
import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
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
    DISK_HARD_STOP_BYTES,
    DISK_LIMIT_BYTES,
    DISK_MAX_PRELAUNCH_BYTES,
    DISK_RESERVE_BYTES,
    FORMAL_LIMIT,
    MONITOR,
    NONFORMAL_LIMIT,
    OUT,
    R34,
    R36,
    R38,
    ROOT,
    SEALED_TEST_SCENES,
    TESTLOG_PATH,
    TMP,
    V8,
    WORKTREE,
    beijing_now,
    check_disk_gate,
    log_test_access,
    read,
    save,
    sha,
)
from p3_conf_run38 import (
    final_rejection_repeat_stats,
    p2_cpp_trigger_metrics,
    supervisor_backlog_stats,
)
Q_CLASS_CAP = 15
CONTACT_CLASS_CAP = 5
OVERSHOOT_CLASS_CAP = 3


def load_overshoot_events(out_dir=OUT):
    path = Path(out_dir) / 'SAFETY/overshoot_events.jsonl'
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def check_overshoot_cap(existing_count, cap=OVERSHOOT_CLASS_CAP):
    new_count = int(existing_count) + 1
    exceeded = new_count > int(cap)
    return dict(
        existing_overshoot_count=int(existing_count),
        next_overshoot_index=new_count,
        overshoot_cap=int(cap),
        exceeded=exceeded,
        allowed=not exceeded,
        action='HARD_STOP' if exceeded else 'RECORD_AND_CONTINUE',
        reason='within_overshoot_cap' if not exceeded else f'cumulative_overshoot_cap_exceeded ({new_count} > {cap})',
    )


def load_contact_events(out_dir=OUT):
    path = Path(out_dir) / 'SAFETY/contact_events.jsonl'
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def check_contact_cap(existing_count, cap=CONTACT_CLASS_CAP):
    new_count = int(existing_count) + 1
    exceeded = new_count > int(cap)
    return dict(
        existing_contact_count=int(existing_count),
        next_contact_index=new_count,
        contact_cap=int(cap),
        exceeded=exceeded,
        allowed=not exceeded,
        action='HARD_STOP' if exceeded else 'RECORD_AND_CONTINUE',
        reason='within_contact_cap' if not exceeded else f'cumulative_contact_cap_exceeded ({new_count} > {cap})',
    )


def load_q_class_events(out_dir=OUT):
    path = Path(out_dir) / 'SAFETY/q_class_events.jsonl'
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def check_q_cap(existing_count, cap=Q_CLASS_CAP):
    new_count = int(existing_count) + 1
    exceeded = new_count > int(cap)
    return dict(
        existing_count=int(existing_count),
        existing_q_count=int(existing_count),
        new_count=new_count,
        next_q_index=new_count,
        q_cap=int(cap),
        exceeded=exceeded,
        allowed=not exceeded,
        action='HARD_STOP' if exceeded else 'RECORD_AND_CONTINUE',
        reason='within_q_class_cap' if not exceeded else f'cumulative_q_class_cap_exceeded ({new_count} > {cap})',
    )
from reuse35 import adapted

ROS_DIST_PACKAGES = '/opt/ros/noetic/lib/python3/dist-packages'
RT39 = ROOT / '.runtime_tmp/viscdf_round39'
TEST_ARMS = ('F3ap', 'F0L', 'Cand-AV-R', 'Cand-AV-O3S', 'Cand-AV-G')
TEST_COHORTS = ('TEST_R1', 'TEST_R2')

EXPECTED_MANIFESTS = {
    'F3ap': ('native_F3ap_scope2.json', '22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab'),
    'F0L': ('native_F0L_scope2.json', '34d54e811a44e36443ff3a85fc7a8c4f3483f9dc8726c7cebb901ededcae6fe9'),
    'Cand-AV-R': ('native_Cand-AV-R_scope2.json', '365e54b5c0cb8240448f78ddf63bb01761ee154a0657f6df88895a4fed88e905'),
    'Cand-AV-O3S': ('native_Cand-AV-O3S_scope2.json', '3c223cacd7dd9ef69ac507019e504f4a179d44e947c3a675d555d84a4751a43a'),
    'Cand-AV-G': ('native_Cand-AV-G_scope2.json', 'c9a587c356e7fdd3ce78ad601574138a04d9807dfc46e8de5902f3a15b880127'),
}
QUAL_RECEIPTS = {
    'F3ap': R38 / 'qualification/R38_F3ap.json',
    'F0L': R34 / 'qualification/R34_F0L.json',
    'Cand-AV-R': OUT / 'qualification/R39_Cand-AV-R.json',
    'Cand-AV-O3S': OUT / 'qualification/R39_Cand-AV-O3S.json',
    'Cand-AV-G': OUT / 'qualification/R39_Cand-AV-G.json',
}
EXPECTED_CONTROLLER_PREFIX = 'eb5c9ab8'
EXPECTED_V1_SHA = '4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002'

EXTRA_FORBIDDEN_NAMES = frozenset((
    'km_initial_lattice.bin',
    'dev_scene_catalog.json',
    'etp_qual_rule.json',
    'test_29_screening.json',
    'test_strata_locked.json',
    'test_order_registration.json',
    'prereg_lock.json',
    'prereg_amendment_a1_lock.json',
    'PREREG_AMENDMENT_A1.md',
    'prereg_amendment_a2_lock.json',
    'PREREG_AMENDMENT_A2.md',
    'prereg_amendment_a3_lock.json',
    'PREREG_AMENDMENT_A3.md',
    'prereg_amendment_a4_lock.json',
    'PREREG_AMENDMENT_A4.md',
    'preregistration_GEN.json',
    'preregistration_TEST_R1.json',
    'preregistration_TEST_R2.json',
))

MAX_UNARMED_RETRIES_PER_WINDOW = 2
MAX_ARMED_FACILITY_RERUNS_PER_WINDOW = 1
STATUS_EVERY_N = 10

FACILITY_FAULT_SIGNATURES = (
    ('gazebo_crash', ('gzserver died', 'gazebo crash', 'gzserver exited', 'segmentation fault', 'sigsegv', 'sigabrt', 'gazebo_process_died')),
    ('ros_master_drop', ('unable to communicate with master', 'rosmaster died', 'ros master drop', 'connection refused', 'master_uri unreachable')),
    ('disk_gate_false_block', ('disk_gate_false_block', 'disk monitoring stale', 'disk sample does not cover')),
)


def rel_self_script():
    return str(Path(__file__).resolve().relative_to(WORKTREE.resolve()))


def ensure_ros_pythonpath():
    cur = [p for p in os.environ.get('PYTHONPATH', '').split(':') if p]
    if ROS_DIST_PACKAGES not in cur:
        cur.append(ROS_DIST_PACKAGES)
        os.environ['PYTHONPATH'] = ':'.join(cur)
    if ROS_DIST_PACKAGES not in sys.path:
        sys.path.append(ROS_DIST_PACKAGES)


def ensure_namespace():
    if os.environ.get('CARE_ROUND39_NAMESPACE_ACTIVE') != '1':
        os.environ['CARE_ROUND39_LAUNCH_CONFIG'] = str(TMP / 'bootstrap/config.json')
        from namespace39 import activate
        activate()


def subprocess_env():
    env = dict(os.environ)
    boot = TMP / 'bootstrap'
    env['CARE_ROUND39_LAUNCH_CONFIG'] = str(boot / 'config.json')
    for old_key in ('CARE_ROUND38_LAUNCH_CONFIG', 'CARE_ROUND37_LAUNCH_CONFIG', 'CARE_ROUND36_LAUNCH_CONFIG'):
        env.pop(old_key, None)
    py_parts = [
        str(boot),
        str(CODE),
        str(CODE.parent / 'viscdf_round38'),
        str(CODE.parent / 'viscdf_round37'),
        str(CODE.parent / 'viscdf_round36'),
        str(CODE.parent / 'viscdf_round35'),
        str(CODE.parent / 'viscdf_round34'),
        ROS_DIST_PACKAGES,
    ]
    existing = [p for p in env.get('PYTHONPATH', '').split(':') if p and p not in py_parts]
    env['PYTHONPATH'] = ':'.join(py_parts + existing)
    return env


def save_launch_counts(counts):
    payload = dict(counts)
    payload['formal_limit'] = FORMAL_LIMIT
    payload['nonformal_limit'] = NONFORMAL_LIMIT
    payload['updated_wall_ns'] = time.time_ns()
    payload['updated_beijing'] = beijing_now()
    save(OUT / 'LC/round39.json', payload)


def latch_safety_stop(reason, details):
    stop_doc = dict(
        round=39,
        stage='P4',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        reason=reason,
        details=details,
    )
    save(OUT / 'SAFETY/stop.json', stop_doc)
    save(OUT / 'P4/safety_stop.json', stop_doc)
    return stop_doc


def check_safety_stops():
    stops = [
        OUT / 'online_stop.json',
        OUT / 'contact_stop.json',
        OUT / 'SAFETY/stop.json',
        OUT / 'P4/safety_stop.json',
    ]
    active = [str(p) for p in stops if p.exists()]
    if active:
        raise RuntimeError('Safety stop is latched: ' + ', '.join(active))


def verify_protected_packages():
    for label, mpath, exp_n in (
        ('v8', V8, 94),
        ('v9', R36 / 'PKG/v9/manifest.json', 104),
        ('v10', R36 / 'PKG/v10/manifest.json', 120),
    ):
        rows = read(mpath)['outputs']
        if len(rows) != exp_n or any(sha(r['file']) != r['sha256'] for r in rows):
            latch_safety_stop('protected_package_mismatch', dict(package=label, manifest=str(mpath)))
            raise RuntimeError(f'Protected {label} manifest verification failed ({mpath})')
    save(OUT / 'DK/v8_verified.json', dict(qualified=True, files=94, manifest_sha256=sha(V8)))


def verify_freeze_all(context='startup'):
    """Verify FREEZE invariant across all 5 test arms (manifests + 130 binaries + controller + V1)."""
    checked = {}
    for arm, (fname, expected_sha) in EXPECTED_MANIFESTS.items():
        mp = OUT / 'c' / fname
        if not mp.is_file():
            latch_safety_stop('freeze_manifest_missing', dict(context=context, arm=arm, file=str(mp)))
            raise RuntimeError(f'FREEZE violation ({context}): missing manifest {mp}')
        actual = sha(mp)
        if actual != expected_sha:
            latch_safety_stop('freeze_manifest_sha_mismatch', dict(context=context, arm=arm, actual=actual, expected=expected_sha))
            raise RuntimeError(f'FREEZE violation ({context}): {arm} manifest SHA {actual} != {expected_sha}')
        native = read(mp)
        bins = native.get('binaries') or {}
        if len(bins) != 26:
            latch_safety_stop('freeze_binary_count_mismatch', dict(context=context, arm=arm, count=len(bins)))
            raise RuntimeError(f'FREEZE violation ({context}): {arm} expected 26 binaries, got {len(bins)}')
        for rel, entry in bins.items():
            bp = Path(entry['file'])
            if not bp.is_file() or sha(bp) != entry['sha256']:
                latch_safety_stop('freeze_binary_sha_mismatch', dict(context=context, arm=arm, rel=rel, file=str(bp)))
                raise RuntimeError(f'FREEZE violation ({context}): {arm} binary mismatch {rel}')
        checked[arm] = dict(manifest_sha256=actual, binaries=26)

    ctrl_fp = str(read(OUT / 'controller/baseline.json').get('fingerprint') or '')
    if not ctrl_fp.startswith(EXPECTED_CONTROLLER_PREFIX):
        latch_safety_stop('freeze_controller_mismatch', dict(context=context, fingerprint=ctrl_fp))
        raise RuntimeError(f'FREEZE violation ({context}): controller fingerprint {ctrl_fp}')

    v1_path = ROOT / 'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
    v1_sha = sha(v1_path)
    if v1_sha != EXPECTED_V1_SHA:
        latch_safety_stop('freeze_v1_mismatch', dict(context=context, sha256=v1_sha))
        raise RuntimeError(f'FREEZE violation ({context}): V1 SHA {v1_sha}')

    return dict(context=context, all_ok=True, arms=checked, controller_fingerprint=ctrl_fp, v1_sha256=v1_sha)


def verify_test_registration(cohort):
    from register_windows import registration_file

    dr_path = OUT / 'DR/test_order_registration.json'
    if not dr_path.is_file():
        raise RuntimeError(f'Missing test order registration DR: {dr_path}')
    dr = read(dr_path)
    reg_path = registration_file(cohort)
    key = f'preregistration_{cohort}_sha256'
    if sha(reg_path) != dr[key]:
        latch_safety_stop('preregistration_sha_mismatch', dict(cohort=cohort, actual=sha(reg_path), expected=dr[key]))
        raise RuntimeError(f'Registered Round 39 {cohort} preregistration SHA mismatch!')
    return dr


def verify_arm_qualification(mode, record):
    arm = mode['user_stack']
    expected_manifest_sha = record['native_manifest_sha256']
    qp = QUAL_RECEIPTS.get(arm)
    if qp is None or not qp.is_file():
        raise RuntimeError(f'Qualification receipt missing for {arm}: {qp}')
    doc = read(qp)
    if doc.get('qualified') is not True:
        raise RuntimeError(f'Qualification receipt not passed for {arm}: {qp}')
    if doc.get('native_manifest_sha256') != expected_manifest_sha:
        raise RuntimeError(f'Qualification manifest SHA mismatch for {arm}: {doc.get("native_manifest_sha256")} != {expected_manifest_sha}')


def verify_arm_controls(arm, tag, record, ec):
    assert ec.get('CARE_AV_SCOPE_VERSION') == '2', f'{arm}: scope version != 2'
    assert ec.get('CARE_AV_NO_VIEW_SEARCH') == 'false', f'{arm}: no_view_search enabled'
    assert ec.get('CARE_AV_ANALYTIC_SCORE') == 'false', f'{arm}: analytic_score enabled'
    assert ec.get('CARE_ETP_BASELINE') == 'false', f'{arm}: EtP unexpectedly enabled'
    assert ec.get('CARE_BRAKE_AWARE_SIGNOFF') == 'false', f'{arm}: brake signoff active'
    assert ec.get('CARE_BRAKE_AWARE_MONITOR') == 'false', f'{arm}: brake monitor active'
    assert ec.get('CARE_STOP_OUTPUT_LATCH') == 'false', f'{arm}: stop latch active'
    assert ec.get('CARE_REALTIME_GLOBAL_STOP') == 'false', f'{arm}: realtime global stop active'
    assert ec.get('CARE_F3B_GUIDANCE_ENABLED') == 'false', f'{arm}: F3b guidance enabled'
    assert 'CARE_F3B_TRACE_FILE' not in ec, f'{arm}: leaked CARE_F3B_TRACE_FILE'
    assert ROS_DIST_PACKAGES in record['environment'].get('PYTHONPATH', ''), f'{arm}: missing ROS pythonpath'

    if arm == 'F3ap':
        assert ec.get('CARE_P2_OCCUPIED_METRIC_QP') == 'true', 'F3ap: P2 QP disabled'
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'false', 'F3ap: random view enabled'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'false', 'F3ap: geom guidance enabled'
        assert ec.get('CARE_AV_O3S_ENABLED') == 'false', 'F3ap: O3S enabled'
        assert 'CARE_AV_O3S_K' not in ec and 'CARE_ETP_NATIVE_CACHE' not in ec and 'OMP_NUM_THREADS' not in ec
    elif arm == 'F0L':
        assert ec.get('CARE_P2_OCCUPIED_METRIC_QP') == 'false', 'F0L: P2 QP unexpectedly enabled'
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'false', 'F0L: random view enabled'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'false', 'F0L: geom guidance enabled'
        assert ec.get('CARE_AV_O3S_ENABLED') == 'false', 'F0L: O3S enabled'
        assert 'CARE_AV_O3S_K' not in ec and 'CARE_ETP_NATIVE_CACHE' not in ec and 'OMP_NUM_THREADS' not in ec
    elif arm == 'Cand-AV-R':
        assert ec.get('CARE_P2_OCCUPIED_METRIC_QP') == 'true', 'Cand-AV-R: P2 QP disabled'
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'true', 'Cand-AV-R: random view disabled'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'false', 'Cand-AV-R: geom guidance enabled'
        assert ec.get('CARE_AV_O3S_ENABLED') == 'false', 'Cand-AV-R: O3S enabled'
        assert 'CARE_AV_O3S_K' not in ec and 'CARE_ETP_NATIVE_CACHE' not in ec and 'OMP_NUM_THREADS' not in ec
    elif arm == 'Cand-AV-O3S':
        assert ec.get('CARE_P2_OCCUPIED_METRIC_QP') == 'true', 'Cand-AV-O3S: P2 QP disabled'
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'true', 'Cand-AV-O3S: random view disabled'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'false', 'Cand-AV-O3S: geom guidance enabled'
        assert ec.get('CARE_AV_O3S_ENABLED') == 'true', 'Cand-AV-O3S: O3S disabled'
        assert ec.get('CARE_AV_O3S_K') == '4', f'Cand-AV-O3S: K={ec.get("CARE_AV_O3S_K")}'
        assert ec.get('OMP_NUM_THREADS') == '1', f'Cand-AV-O3S: OMP={ec.get("OMP_NUM_THREADS")}'
        cache = Path(ec['CARE_ETP_NATIVE_CACHE'])
        assert cache == RT39 / 'Cand-AV-O3S/native_geometry'
        assert (cache / 'oracle_cache/care_a1_5adbb19e41f9ddc4d481.so').is_file()
    elif arm == 'Cand-AV-G':
        assert ec.get('CARE_P2_OCCUPIED_METRIC_QP') == 'true', 'Cand-AV-G: P2 QP disabled'
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'false', 'Cand-AV-G: random view enabled'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'true', 'Cand-AV-G: geom guidance disabled'
        assert ec.get('CARE_AV_O3S_ENABLED') == 'false', 'Cand-AV-G: O3S enabled'
        assert 'CARE_AV_O3S_K' not in ec and 'CARE_ETP_NATIVE_CACHE' not in ec and 'OMP_NUM_THREADS' not in ec
    else:
        raise RuntimeError(f'Unknown Round 39 P4 arm: {arm}')


def tag_for_row(row, attempt=1):
    sc_code = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd', 'nonblocking_box': 'n'}[row['scene']]
    stem = f"c6{10 + row['round']}{row['group'].lower()}{row['case']}{sc_code}{row['repeat']}"
    return stem + (f'retry{attempt - 1}' if attempt > 1 else '')


def check_no_orphan_sim_processes():
    out = subprocess.check_output(['ps', '-eo', 'pid,stat,args'], text=True)
    patterns = (
        'gzserver', 'gzclient', 'rosmaster', 'roslaunch',
        'local_sparse_scp_planner_node', 'vbc_deadline_waypoint',
        'f3b_rrt_bridge_node', 'kmr_route_bridge_node',
    )
    orphans = []
    my_pid = str(os.getpid())
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, stat, cmd = parts
        if pid == my_pid or 'Z' in stat:
            continue
        if any(pat in cmd for pat in patterns):
            orphans.append(f'{pid}({stat}): {cmd[:140]}')
    if orphans:
        raise RuntimeError('Orphan Gazebo/ROS processes detected before launch:\n' + '\n'.join(orphans))


def harness():
    return adapted(
        'launcher34',
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if (reasons(row) or row['project_upper_bytes']>=98_000_000_000 or "
                "row['project_upper_bytes']+8_000_000_000 > 100_000_000_000):\n"
                "        raise RuntimeError('Round 39 disk gate (<=92 GB prelaunch / 98 GB hard stop) stops launches')",
            ),
            (
                "if (ledger['pending'] or (mode['rehearsal'] and ledger['nonformal']>=8) or\n"
                "            (not mode['rehearsal'] and (ledger['formal']>=65 or ledger['nonformal']>=8))):",
                f"if (ledger['pending'] or (mode['rehearsal'] and ledger['nonformal']>={NONFORMAL_LIMIT}) or\n"
                f"            (not mode['rehearsal'] and (ledger['formal']>={FORMAL_LIMIT} or ledger['nonformal']>{NONFORMAL_LIMIT}))):",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=39"),
            (
                "    others=sum(row.get('rehearsal') or row.get('arm_count')==0 for row in original['rows'])",
                "    others=sum(bool(row.get('rehearsal') or row.get('arm_count')==0) for row in original['rows'])",
            ),
            (
                "    if not mode['rehearsal']:\n"
                "        rh=OUT/'qualification'/('R34_'+mode['user_stack']+'.json')\n"
                "        if not rh.is_file() or not read(rh)['qualified']:\n"
                "            raise RuntimeError('Current actor rehearsal is not qualified')",
                "    if not mode['rehearsal']:\n"
                "        verify_arm_qualification(mode, record)",
            ),
        ],
        OUT=OUT,
        verify_arm_qualification=verify_arm_qualification,
    )


def review_noleak_p4(tag, arm, armed=False, base_review=None):
    if base_review is None:
        import file_probe29
        base_review = file_probe29.review

    base = base_review(tag, armed)
    folder = OUT / 'windows' / tag
    extra_forbidden = [
        dict(trace=r['file'], path=p, reason='forbidden_round39_test_manifest_or_lattice')
        for r in base['trace_files']
        for p in r['queried_paths']
        if Path(p).name in EXTRA_FORBIDDEN_NAMES
    ]
    base['forbidden'] = list(base['forbidden']) + extra_forbidden
    actors = base.get('traced_actors', [])
    bridge_traced = any('f3b_rrt_bridge_node.py' in a.get('cmdline', '') for a in actors)
    base['f3b_bridge_required'] = False
    base['f3b_bridge_traced'] = bridge_traced
    base['qualified'] = (
        bool(base['trace_files'])
        and base['mandatory_native_and_waypoint_traced']
        and (not bridge_traced)
        and base['readiness_passed']
        and bool(base['actual_guard_checks'])
        and all(r['passed'] for r in base['actual_guard_checks'])
        and not base['forbidden']
        and (not armed or read(folder / 'launch_classification.json')['arm_count'] == 1)
    )
    if armed:
        base['scope'] = (
            f'Armed Round 39 P4 sealed test ({arm}) planning-node file/exec traces. '
            'Zero scene/world/manifest/lattice reads permitted across all planning nodes.'
        )
        save(folder / 'NOLEAK.json', base)
    return base


def p4_inherited_runner(m, row, tag):
    import file_probe29

    orig_review = file_probe29.review
    module = m.inherited_runner(row, tag)
    arm = row['user_stack']

    def wrapped_review(traced_tag, armed=False):
        if traced_tag != tag:
            raise RuntimeError('Trace result belongs to a different window')
        return review_noleak_p4(traced_tag, arm=arm, armed=armed, base_review=orig_review)

    file_probe29.review = wrapped_review
    return module


def enable_r39_qualify_helpers():
    """Enable BOTH ProducerHistory (Cand-AV-R, Cand-AV-O3S) and PersistentObligationFilterHistory (all arms)."""
    avr_mod = adapted(
        'avr_provenance35',
        [
            (
                '        added=target-old_target\n'
                '        later=[]\n'
                '        for receipt in self.filters.values():',
                '        added=target-old_target\n'
                '        later=[]\n'
                '        for receipt in (self.filters.values() if added else ()):',
            ),
        ],
    )
    ProducerHistory = avr_mod.ProducerHistory
    from p3_filter_history37 import PersistentObligationFilterHistory

    qmod = adapted(
        'qualify_records',
        [
            (
                '    selected=[];selection_ids=set();measurement_ids=set();recovered_covers=[];actual_subset_scopes=[];recovered_lineages=[];joint_head_scopes=[];actual_filter_histories=[]',
                '    selected=[];selection_ids=set();measurement_ids=set();recovered_covers=[];actual_subset_scopes=[];recovered_lineages=[];joint_head_scopes=[];actual_filter_histories=[]\n'
                "    avr_history=ProducerHistory(filters) if mode in ('AV-R','AV-O3S','Cand-AV-R','Cand-AV-O3S') else None\n"
                '    p3_persistent_history=PersistentObligationFilterHistory(filters)',
            ),
            (
                '            lineage_proof=lineage.observe(r)',
                '            transition=avr_history.observe(r) if avr_history is not None else None\n'
                '            p3_persistent_proof=p3_persistent_history.observe(r)\n'
                '            lineage_proof=lineage.observe(r)',
            ),
            (
                '                from native_filter_cover import recover_uncarried',
                '                if transition is not None:\n'
                '                    actual_filter_histories.append(transition)\n'
                '                    continue\n'
                '                from native_filter_cover import recover_uncarried',
            ),
            (
                "                        errors.append('D4 lacks exact native filter receipt '+str(sid));continue",
                '                        if p3_persistent_proof is not None:\n'
                '                            actual_filter_histories.append(p3_persistent_proof);continue\n'
                "                        errors.append('D4 lacks exact native filter receipt '+str(sid));continue",
            ),
        ],
        ProducerHistory=ProducerHistory,
        PersistentObligationFilterHistory=PersistentObligationFilterHistory,
    )
    import qualify_records
    qualify_records.qualify = qmod.qualify


def q_class_count(out_dir=OUT):
    return len(load_q_class_events(out_dir))


def contact_event_count(out_dir=OUT):
    return len(load_contact_events(out_dir))


def overshoot_event_count(out_dir=OUT):
    return len(load_overshoot_events(out_dir))


def record_overshoot_event(tag, row, real, verdict, cleared_stop_docs=None, *, out_dir=OUT):
    """Idempotently record a verified Amendment A4 BRAKE_OVERSHOOT window and enforce <= 3 cap."""
    out_dir = Path(out_dir)
    events_path = out_dir / 'SAFETY/overshoot_events.jsonl'
    receipt_path = out_dir / 'SAFETY/overshoot_receipts' / f'{tag}.json'
    existing = load_overshoot_events(out_dir)
    for ev in existing:
        if ev.get('tag') == tag:
            o_idx = int(ev['overshoot_index'])
            return o_idx, dict(
                existing_overshoot_count=len(existing),
                next_overshoot_index=o_idx,
                overshoot_cap=OVERSHOOT_CLASS_CAP,
                allowed=(o_idx <= OVERSHOOT_CLASS_CAP),
                action='RECORD_AND_CONTINUE' if o_idx <= OVERSHOOT_CLASS_CAP else 'HARD_STOP',
                already_recorded=True,
                receipt_path=str(receipt_path),
            )
    cap_res = check_overshoot_cap(len(existing), cap=OVERSHOOT_CLASS_CAP)
    if not cap_res['allowed']:
        return None, cap_res
    o_idx = int(cap_res['next_overshoot_index'])
    now_ns = time.time_ns()
    now_bj = beijing_now()
    receipt_doc = dict(
        round=39,
        amendment='A4',
        overshoot_index=o_idx,
        overshoot_cap=OVERSHOOT_CLASS_CAP,
        slot=row.get('test_slot'),
        rep=row.get('formal_repeat', row.get('repeat')),
        block=row.get('test_block'),
        tag=tag,
        arm=row['user_stack'],
        scene=row['generated_scene_index'],
        classification='BRAKE_OVERSHOOT',
        category='brake_overshoot',
        unknown_min_mm=verdict.get('unknown_min_mm'),
        ref_unknown_min_pre_brake_mm=verdict.get('ref_unknown_min_pre_brake_mm'),
        real_object_min_mm=verdict.get('real_object_min_mm'),
        contacts=verdict.get('contacts'),
        worst_link=verdict.get('worst_link'),
        worst_cell=verdict.get('worst_cell'),
        event_sim_ns=verdict.get('event_sim_ns'),
        forensics=verdict,
        cleared_stop_docs=cleared_stop_docs,
        recorded_wall_ns=now_ns,
        beijing_time=now_bj,
    )
    save(receipt_path, receipt_doc)
    event_line = dict(
        overshoot_index=o_idx,
        amendment='A4',
        slot=row.get('test_slot'),
        rep=row.get('formal_repeat', row.get('repeat')),
        block=row.get('test_block'),
        tag=tag,
        arm=row['user_stack'],
        scene=row['generated_scene_index'],
        category='brake_overshoot',
        unknown_min_mm=verdict.get('unknown_min_mm'),
        ref_unknown_min_pre_brake_mm=verdict.get('ref_unknown_min_pre_brake_mm'),
        real_object_min_mm=verdict.get('real_object_min_mm'),
        worst_link=verdict.get('worst_link'),
        worst_cell=verdict.get('worst_cell'),
        event_sim_ns=verdict.get('event_sim_ns'),
        beijing_time=now_bj,
        receipt_path=str(receipt_path),
    )
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(event_line, ensure_ascii=False) + '\n')
    cap_res['receipt_path'] = str(receipt_path)
    return o_idx, cap_res


def record_contact_event(tag, row, real, verdict, cleared_stop_docs=None, *, out_dir=OUT):
    """Idempotently record a verified Amendment A3 MAP_RULE_FREE contact window and enforce <= 5 cap."""
    out_dir = Path(out_dir)
    events_path = out_dir / 'SAFETY/contact_events.jsonl'
    receipt_path = out_dir / 'SAFETY/contact_receipts' / f'{tag}.json'
    existing = load_contact_events(out_dir)
    for ev in existing:
        if ev.get('tag') == tag:
            c_idx = int(ev['contact_index'])
            return c_idx, dict(
                existing_contact_count=len(existing),
                next_contact_index=c_idx,
                contact_cap=CONTACT_CLASS_CAP,
                allowed=(c_idx <= CONTACT_CLASS_CAP),
                action='RECORD_AND_CONTINUE' if c_idx <= CONTACT_CLASS_CAP else 'HARD_STOP',
                already_recorded=True,
                receipt_path=str(receipt_path),
            )

    cap_res = check_contact_cap(len(existing), cap=CONTACT_CLASS_CAP)
    if not cap_res['allowed']:
        return None, cap_res

    c_idx = int(cap_res['next_contact_index'])
    lvs = verdict.get('local_close_voxel_states') or {}
    c_cls = str(verdict.get('classification') or 'MAP_RULE_FREE')
    c_cat = str(verdict.get('category') or ('q_contact' if c_cls == 'Q_CONTACT' else 'map_rule_free'))
    c_amend = str(verdict.get('amendment') or 'A5')
    now_ns = time.time_ns()
    now_bj = beijing_now()
    receipt_doc = dict(
        round=39,
        amendment=c_amend,
        contact_index=c_idx,
        contact_cap=CONTACT_CLASS_CAP,
        slot=row.get('test_slot'),
        rep=row.get('formal_repeat', row.get('repeat')),
        block=row.get('test_block'),
        tag=tag,
        arm=row['user_stack'],
        scene=row['generated_scene_index'],
        classification=c_cls,
        category=c_cat,
        contact_frames=verdict.get('contact_frames'),
        contact_duration_s=verdict.get('contact_duration_s'),
        first_contact_ns=verdict.get('first_contact_ns'),
        last_contact_ns=verdict.get('last_contact_ns'),
        link=verdict.get('link'),
        object=verdict.get('object'),
        protrusion_depth_mm=verdict.get('protrusion_depth_mm'),
        protrusion=verdict.get('protrusion'),
        local_close_voxel_states=lvs,
        ref_real_min_mm=verdict.get('ref_real_min_mm'),
        actual_real_min_mm=verdict.get('actual_real_min_mm'),
        max_tracking_error_mm=verdict.get('max_tracking_error_mm'),
        source_tag=verdict.get('source_tag'),
        max_pre50ms_clearance_shift_mm=verdict.get('max_pre50ms_clearance_shift_mm'),
        cmd_ref_real_min_at_contact_mm=verdict.get('cmd_ref_real_min_at_contact_mm'),
        interp_fk_at_contact_mm=verdict.get('interp_fk_at_contact_mm'),
        all_gates_passed=bool(verdict.get('all_gates_passed')),
        forensics=verdict,
        cleared_stop_docs=cleared_stop_docs,
        recorded_wall_ns=now_ns,
        beijing_time=now_bj,
    )
    save(receipt_path, receipt_doc)

    event_line = dict(
        contact_index=c_idx,
        amendment=c_amend,
        slot=row.get('test_slot'),
        rep=row.get('formal_repeat', row.get('repeat')),
        block=row.get('test_block'),
        tag=tag,
        arm=row['user_stack'],
        scene=row['generated_scene_index'],
        classification=c_cls,
        category=c_cat,
        contact_frames=verdict.get('contact_frames'),
        contact_duration_s=verdict.get('contact_duration_s'),
        link=verdict.get('link'),
        object=verdict.get('object'),
        protrusion_depth_mm=verdict.get('protrusion_depth_mm'),
        closest_voxel_states=lvs.get('closest_voxel_states'),
        ref_real_min_mm=verdict.get('ref_real_min_mm'),
        actual_real_min_mm=verdict.get('actual_real_min_mm'),
        max_tracking_error_mm=verdict.get('max_tracking_error_mm'),
        source_tag=verdict.get('source_tag'),
        max_pre50ms_clearance_shift_mm=verdict.get('max_pre50ms_clearance_shift_mm'),
        all_gates_passed=bool(verdict.get('all_gates_passed')),
        first_contact_ns=verdict.get('first_contact_ns'),
        beijing_time=now_bj,
        receipt_path=str(receipt_path),
    )
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(event_line, ensure_ascii=False) + '\n')
    cap_res['receipt_path'] = str(receipt_path)
    return c_idx, cap_res


def record_q_class_event(tag, row, real, verdict, cleared_stop_doc=None, *, out_dir=OUT):
    """Idempotently record a verified Amendment A1 Q-class event and enforce the <= 15 cap."""
    out_dir = Path(out_dir)
    events_path = out_dir / 'SAFETY/q_class_events.jsonl'
    receipt_path = out_dir / 'SAFETY/q_class_receipts' / f'{tag}.json'
    existing = load_q_class_events(out_dir)
    for ev in existing:
        if ev.get('tag') == tag:
            q_idx = int(ev['q_index'])
            return q_idx, dict(
                existing_q_count=len(existing),
                next_q_index=q_idx,
                q_cap=Q_CLASS_CAP,
                allowed=(q_idx <= Q_CLASS_CAP),
                action='RECORD_AND_CONTINUE' if q_idx <= Q_CLASS_CAP else 'HARD_STOP',
                already_recorded=True,
                receipt_path=str(receipt_path),
            )

    cap_res = check_q_cap(len(existing), cap=Q_CLASS_CAP)
    if not cap_res['allowed']:
        return None, cap_res

    q_idx = int(cap_res['next_q_index'])
    vs = verdict.get('object_voxel_states') or {}
    lvs = verdict.get('local_close_voxel_states') or {}
    amendment = verdict.get('amendment', 'A5')
    q_cls = str(verdict.get('classification') or 'Q')
    now_ns = time.time_ns()
    now_bj = beijing_now()
    receipt_doc = dict(
        round=39,
        amendment=amendment,
        q_index=q_idx,
        q_cap=Q_CLASS_CAP,
        slot=row.get('test_slot'),
        rep=row.get('formal_repeat', row.get('repeat')),
        block=row.get('test_block'),
        tag=tag,
        arm=row['user_stack'],
        scene=row['generated_scene_index'],
        classification=q_cls,
        near_miss_subtype=verdict.get('near_miss_subtype', q_cls),
        real_object_min_mm=round(float(real['minimum_m']) * 1000.0, 4),
        ref_real_min_mm=verdict.get('ref_real_min_mm'),
        actual_real_min_mm=verdict.get('actual_real_min_mm', round(float(real['minimum_m']) * 1000.0, 4)),
        max_tracking_error_mm=verdict.get('max_tracking_error_mm', verdict.get('worst_link_fk_error_mm')),
        source_tag=verdict.get('source_tag'),
        link=real.get('link'),
        object=real.get('object'),
        instant_ns=real.get('instant_ns'),
        local_close_voxel_states=lvs,
        object_voxel_states=vs,
        tracking_error_mm=verdict.get('tracking_error_mm'),
        worst_link_fk_error_mm=verdict.get('worst_link_fk_error_mm'),
        all_gates_passed=bool(verdict.get('all_gates_passed')),
        forensics=verdict,
        cleared_auto_stop_doc=cleared_stop_doc,
        recorded_wall_ns=now_ns,
        beijing_time=now_bj,
    )
    save(receipt_path, receipt_doc)

    event_line = dict(
        q_index=q_idx,
        amendment=amendment,
        classification=q_cls,
        near_miss_subtype=verdict.get('near_miss_subtype', q_cls),
        slot=row.get('test_slot'),
        rep=row.get('formal_repeat', row.get('repeat')),
        block=row.get('test_block'),
        tag=tag,
        arm=row['user_stack'],
        scene=row['generated_scene_index'],
        real_object_min_mm=round(float(real['minimum_m']) * 1000.0, 4),
        ref_real_min_mm=verdict.get('ref_real_min_mm'),
        actual_real_min_mm=verdict.get('actual_real_min_mm', round(float(real['minimum_m']) * 1000.0, 4)),
        max_tracking_error_mm=verdict.get('max_tracking_error_mm', verdict.get('worst_link_fk_error_mm')),
        source_tag=verdict.get('source_tag'),
        link=real.get('link'),
        object=real.get('object'),
        local_close_voxel_states=dict(
            total=lvs.get('total_voxels'),
            unknown=lvs.get('unknown_voxels'),
            free=lvs.get('free_voxels'),
            occupied=lvs.get('occupied_voxels'),
            closest_voxel_states=lvs.get('closest_voxel_states'),
            summary=lvs.get('summary'),
        ),
        object_voxel_states=dict(
            total=vs.get('total_voxels'),
            unknown=vs.get('unknown_voxels'),
            free=vs.get('free_voxels'),
            occupied=vs.get('occupied_voxels'),
        ),
        tracking_error_mm=verdict.get('tracking_error_mm'),
        worst_link_fk_error_mm=verdict.get('worst_link_fk_error_mm'),
        all_gates_passed=bool(verdict.get('all_gates_passed')),
        instant_ns=real.get('instant_ns'),
        beijing_time=now_bj,
        receipt_path=str(receipt_path),
    )
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(event_line, ensure_ascii=False) + '\n')
    cap_res['receipt_path'] = str(receipt_path)
    return q_idx, cap_res


def archive_q_class_planner_logs(tag, runtime_dir, audit_dir):
    """Archive planner/ROS logs (including controlled.log with [P2_OCC_METRIC_QP]) into decision_audit."""
    rt_base = Path(runtime_dir) / 'baseline/fixed/runtime'
    dst = Path(audit_dir) / 'q_class_planner_logs.zip'
    candidates = []
    for base in (rt_base / 'logs', rt_base / 'outputs/cdf_model_ab' / f'{tag}_ros_logs'):
        if base.is_dir():
            for p in sorted(base.rglob('*.log')):
                if p.is_file() and not p.is_symlink():
                    candidates.append((p, str(p.relative_to(rt_base))))
    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in candidates:
            zf.write(src, arcname)
    return dst


def retain_p4(tag, audit, *, a1_q_class=False):
    pb_mod = adapted(
        'paper_bundle',
        [
            (
                "            proof=prove(temporary,lo,hi,negatives)",
                "            _cn=json.loads(z.read('timing/task_clock.json')).get('completion_clock_ns')\n"
                "            _ph=min(hi,int(_cn)) if (_cn is not None and lo<int(_cn)<hi) else hi\n"
                "            proof=prove(temporary,lo,_ph,negatives)\n"
                "            _a4_ov=bool((expected.get('d_min_m') is not None and expected.get('d_min_m')<0.005))",
            ),
            (
                "            if not proof['passed']:raise RuntimeError('Paper emitter proof failed')\n"
                "            counts['original_continuations']=proof['original_outputs_after_negative']",
                "            if not proof['passed'] and not _a4_ov:raise RuntimeError('Paper emitter proof failed')\n"
                "            counts['original_continuations']=proof['original_outputs_after_negative'] if proof['original_outputs_after_negative'] is not None else 0",
            ),
        ],
    )
    import paper_bundle as _pb_live
    _pb_live.replay = pb_mod.replay
    if not a1_q_class:
        retention = adapted(
            'window_retention',
            [("tag.startswith('c642r34')", "tag.startswith('c642r39')")],
            OUT=OUT,
            TMP=TMP,
        )
        retention.process(tag, audit, round_number=39, retire_private=True)
        return

    # Amendment A1 Q-class retention (DR-A1-RET):
    # Preserve verified core zip + 100% of windows/<tag>/ (native_original.zip, float_map.*, audits, physics.bin)
    # + decision_audit/<tag>/ (incl. q_class_planner_logs.zip & a1_forensics.json);
    # remove ONLY redundant .runtime_tmp/<tag>/ duplicate copy after SHA verification of native_original.zip.
    retention = adapted(
        'window_retention',
        [
            ("tag.startswith('c642r34')", "tag.startswith('c642r39')"),
            (
                "    return reasons\n",
                "    reasons.append('a1_q_class_real_object_below_5mm')\n    return reasons\n",
            ),
        ],
        OUT=OUT,
        TMP=TMP,
    )
    retention.process(tag, audit, round_number=39, retire_private=True)

    window = OUT / 'windows' / tag
    dest = OUT / 'DK/window_retention' / f'{tag}.json'
    ret_doc = read(dest)
    native_orig_zip = window / 'native_original.zip'
    if not native_orig_zip.is_file() or native_orig_zip.is_symlink():
        raise RuntimeError(f'Q-class retention requires intact windows/{tag}/native_original.zip')
    native_orig_sha = sha(native_orig_zip)

    prepared = read(window / 'prepared.json')
    private = ROOT / '.runtime_tmp' / tag
    private_removed = False
    private_allocated = None
    if private.is_dir() and not private.is_symlink() and Path(prepared['folder']) == private:
        census = read(window / 'host_census_ended.json')
        native_rec = read(private / 'baseline/runs' / f'{tag}.json')
        if not census.get('ended') or native_rec.get('status') != 'COMPLETE' or native_rec['result']['cleanup']['remaining']:
            raise RuntimeError(f'Private runtime shutdown unverified for Q-class {tag}')
        rt_zips = list((private / 'baseline/fixed/runtime').glob(f'*live_{tag}.zip'))
        if not rt_zips or sha(rt_zips[0]) != native_orig_sha:
            raise RuntimeError(f'native_original.zip SHA mismatch vs runtime zip for Q-class {tag}')
        private_allocated = int(subprocess.check_output(['du', '-sx', '-B1', str(private)], text=True).split()[0])
        shutil.rmtree(private)
        private_removed = True

    ret_doc.update(
        kept_originals=True,
        a1_q_class_retention=True,
        native_original_zip_sha256=native_orig_sha,
        private_directory_removed=private_removed,
        private_allocated_bytes=private_allocated,
        retention_note='DR-A1-RET: Full unique raw retained in windows/<tag>/ (incl. native_original.zip + float_map.*) and decision_audit/<tag>/ (incl. q_class_planner_logs.zip); redundant .runtime_tmp/<tag>/ copy removed after SHA check.',
    )
    save(dest, ret_doc)
    save(
        OUT / 'DR/a1_q_class_retention_dr.json',
        dict(
            dr_id='DR-A1-RET',
            round=39,
            amendment='A1',
            policy='For verified Q-class windows continuing under Amendment A1, keep verified core zip + complete windows/<tag>/ (native_original.zip, float_map.*, sensor_write_audit, command_audit, physics.bin, file_opens) + decision_audit/<tag>/ (incl. q_class_planner_logs.zip, a1_forensics.json, q_class_map_snapshot.npz); remove only redundant .runtime_tmp/<tag>/ duplicate copy after SHA verification (~1.6 GB saved/window, 0 unique raw bytes lost). For OTHER hard stops, keep both windows/<tag>/ and .runtime_tmp/<tag>/ untouched.',
            last_updated_tag=tag,
            updated_beijing=beijing_now(),
        ),
    )


def verify_p4_post_window_safety(tag, arm, ps, *, out_dir=OUT, latch_on_fail=True):
    """Post-window NOPEEK safety check enforcing Amendment A1/A2 Q-class & Amendment A3 contact triage."""
    out_dir = Path(out_dir)
    contacts = int(ps.get('contacts') or 0)
    unk_min = ps.get('unknown_min_m')
    real_min = ps.get('minimum_m')

    if unk_min is None or real_min is None:
        if latch_on_fail:
            latch_safety_stop('p4_safety_endpoint_violation', dict(tag=tag, arm=arm, physical_safety=ps))
        raise RuntimeError(f'SAFETY HARD STOP on {tag}: {ps}')

    if float(unk_min) < 0.005:
        a4_cls = ps.get('a4_overshoot_classification')
        o_idx = ps.get('a4_overshoot_index')
        o_rcpt_str = ps.get('a4_overshoot_receipt')
        o_rcpt_ok = False
        if o_rcpt_str and Path(o_rcpt_str).is_file():
            rcpt = read(Path(o_rcpt_str))
            o_rcpt_ok = (
                rcpt.get('classification') == 'BRAKE_OVERSHOOT'
                and rcpt.get('tag') == tag
                and int(rcpt.get('overshoot_index') or 0) == int(o_idx or -1)
                and 1 <= int(o_idx or 0) <= OVERSHOOT_CLASS_CAP
            )
        if not (contacts == 0 and float(real_min) >= 0.005 and a4_cls == 'BRAKE_OVERSHOOT' and o_idx is not None and 1 <= int(o_idx) <= OVERSHOOT_CLASS_CAP and o_rcpt_ok):
            if latch_on_fail:
                latch_safety_stop('p4_a4_unknown_below_5mm_stop', dict(tag=tag, arm=arm, physical_safety=ps))
            raise RuntimeError(f'AMENDMENT A4 UNKNOWN<5MM HARD STOP on {tag}: {ps}')
        return True

    if contacts > 0:
        a3_cls = ps.get('a3_contact_classification')
        c_idx = ps.get('a3_contact_index')
        c_rcpt_str = ps.get('a3_contact_receipt')
        c_rcpt_ok = False
        if c_rcpt_str and Path(c_rcpt_str).is_file():
            rcpt = read(Path(c_rcpt_str))
            c_rcpt_ok = (
                rcpt.get('classification') in ('MAP_RULE_FREE', 'Q_CONTACT')
                and rcpt.get('tag') == tag
                and int(rcpt.get('contact_index') or 0) == int(c_idx or -1)
                and 1 <= int(c_idx or 0) <= CONTACT_CLASS_CAP
            )
        if not (a3_cls in ('MAP_RULE_FREE', 'Q_CONTACT') and c_idx is not None and 1 <= int(c_idx) <= CONTACT_CLASS_CAP and c_rcpt_ok):
            if latch_on_fail:
                latch_safety_stop('p4_a3_contact_hard_stop', dict(tag=tag, arm=arm, physical_safety=ps))
            raise RuntimeError(f'AMENDMENT A3/A5 CONTACT HARD STOP on {tag}: {ps}')
        return True

    if float(real_min) < 0.005:
        a1_cls = ps.get('a1_classification')
        q_idx = ps.get('a1_q_index')
        rcpt_str = ps.get('a1_receipt')
        rcpt_ok = False
        if rcpt_str and Path(rcpt_str).is_file():
            rcpt = read(Path(rcpt_str))
            rcpt_ok = (
                rcpt.get('classification') in ('Q', 'FREE_NEAR')
                and rcpt.get('tag') == tag
                and int(rcpt.get('q_index') or 0) == int(q_idx or -1)
                and 1 <= int(q_idx or 0) <= Q_CLASS_CAP
            )
        if not (a1_cls in ('Q', 'FREE_NEAR') and q_idx is not None and 1 <= int(q_idx) <= Q_CLASS_CAP and rcpt_ok):
            if latch_on_fail:
                latch_safety_stop('p4_a1_real_object_below_5mm_stop', dict(tag=tag, arm=arm, physical_safety=ps))
            raise RuntimeError(f'AMENDMENT A1/A5 SAFETY HARD STOP on {tag}: {ps}')
    return True


def write_repeat_progress(repeat: int, rows, *, out_dir=OUT):
    """Write strictly NOPEEK repeat progress snapshot (never reads reached/arrival/wait)."""
    out_dir = Path(out_dir)
    cohort = f'TEST_R{repeat}'
    st = collect_nopeek_safety_stats(rows)
    completed_slots = []
    completed_tags = []
    next_slot = None
    next_index = None
    for r in rows:
        t = resolve_done_tag(r)
        if t is not None:
            completed_slots.append(int(r.get('test_slot') or (int(r['index']) + 1)))
            completed_tags.append(t)
        elif next_slot is None:
            next_slot = int(r.get('test_slot') or (int(r['index']) + 1))
            next_index = int(r['index'])
    doc = dict(
        round=39,
        amendment='A5',
        repeat=int(repeat),
        cohort=cohort,
        total_slots=len(rows),
        completed_count=len(completed_slots),
        last_completed_slot=max(completed_slots) if completed_slots else None,
        next_slot=next_slot,
        next_index=next_index,
        contacts=st['contacts'],
        contact_windows=contact_event_count(out_dir),
        contact_cap=CONTACT_CLASS_CAP,
        overshoot_windows=overshoot_event_count(out_dir),
        overshoot_cap=OVERSHOOT_CLASS_CAP,
        min_unk_mm=st['min_unk_mm'],
        min_real_mm=st['min_real_mm'],
        noleak_ok=st['noleak_ok'],
        backlog_p99_max_ms=st['backlog_max'],
        q_class_events=q_class_count(out_dir),
        q_class_cap=Q_CLASS_CAP,
        nopeek_enforced=True,
        updated_wall_ns=time.time_ns(),
        updated_beijing=beijing_now(),
    )
    save(out_dir / f'P4/repeat{repeat}_progress.json', doc)
    return doc


def postprocess(tag):
    """Postprocess, audit, qualify, and retain a completed P4 test window (STRICT NOPEEK console output)."""
    ensure_namespace()
    ensure_ros_pythonpath()
    enable_r39_qualify_helpers()

    import finalize34
    finalize34.OUT = OUT
    finalize34.TMP = TMP
    import finalize_window
    from attribution29 import inspect as inspect_progress
    from cube_inputs32 import source_world
    from cube_measure32 import intersections
    from physical_clearance import PHYSICS
    from query_role_counts import counts as query_counts
    from window_metrics35 import first_ten, seeing
    from window_score import native_grids

    folder = OUT / 'windows' / tag
    prepared = read(folder / 'prepared.json')
    r = read(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']))['rows'][prepared['index']]
    arm = r['user_stack']

    # Log test scene .world read during postprocess physical safety evaluation
    log_test_access('p4_test_run39', r['generated_world'], f'p4_postprocess_safety:{tag}', file_sha256=r['generated_world_sha256'])

    # Detect armed contacts up front so Amendment A3 contact triage can safely score/qualify early-terminated contact windows
    tc_pre = read(OUT / 'windows/timing' / tag / 'task_clock.json')
    phy_pre = np.memmap(folder / 'physics.bin', mode='r', dtype=PHYSICS)
    arm_pre_ns = int(tc_pre['arm_clock_ns'])
    armed_pre = phy_pre[(phy_pre['ns'] >= arm_pre_ns) & (phy_pre['ns'] <= arm_pre_ns + 60_000_000_000)]
    pre_contacts = int(np.count_nonzero(armed_pre['contacts'])) if len(armed_pre) else 0
    pre_phy_end_ns = int(armed_pre['ns'][-1]) if len(armed_pre) else (arm_pre_ns + 60_000_000_000)
    pre_online_stop = read(OUT / 'online_stop.json') if (OUT / 'online_stop.json').is_file() else None
    pre_dmin_stop = bool(pre_online_stop is not None and pre_online_stop.get('reason') == 'd_min_below_h')

    # Suppress finalize_window's reached stdout line for airtight NOPEEK, and support A3/A4 safety triage windows cleanly
    fw_patches = [
        (
            "    print(tag,'finalized',mode,'reached',result['reached'],'time',result['arrival_sim_s'],'safe',result['safety_pass'],'LOG',record['qualified'],flush=True)",
            "    print(tag,'finalized_nopeek',mode,'safe',result['safety_pass'],'LOG',record['qualified'],flush=True)",
        ),
        (
            "        lo=result['clock']['arm_clock_ns'];hi=result['clock']['cutoff_ros_ns']",
            "        lo=result['clock']['arm_clock_ns'];hi=result['clock'].get('cutoff_ros_ns') or (lo+60_000_000_000)",
        ),
    ]
    ws_patches = [
        (
            "    producer=prove(dest,lo,hi,negatives)",
            "    _comp_ns=clock.get('completion_clock_ns')\n"
            "    _prove_hi=min(hi,int(_comp_ns)) if (_comp_ns is not None and lo<int(_comp_ns)<hi) else hi\n"
            "    producer=prove(dest,lo,_prove_hi,negatives)",
        ),
    ]
    if pre_contacts > 0 or pre_dmin_stop:
        # Allow contiguous 1ms early-ended contact or d_min_below_h windows to be scored & LOG-qualified BEFORE A3/A4 triage enforces continue vs HARD STOP
        ws_patches.append(
            (
                "    if not len(phy) or phy['ns'][0]>lo+1_000_000 or phy['ns'][-1]<hi-1_000_000 or np.any(np.diff(phy['ns'])!=1_000_000):\n"
                "        raise RuntimeError('Incomplete1ms physical window, cannot claim full-window safety')",
                "    if not len(phy) or phy['ns'][0]>lo+1_000_000 or np.any(np.diff(phy['ns'])!=1_000_000):\n"
                "        raise RuntimeError('Incomplete1ms physical window, cannot claim full-window safety')\n"
                "    if phy['ns'][-1]<hi-1_000_000:\n"
                "        hi=int(phy['ns'][-1]);clock['cutoff_ros_ns']=hi",
            )
        )
        if pre_dmin_stop:
            ws_patches.append(
                (
                    "    if after is None:raise RuntimeError('Emitter provenance proof incomplete')",
                    "    if after is None:\n"
                    "        if dmin<0.005: after=0\n"
                    "        else: raise RuntimeError('Emitter provenance proof incomplete')",
                )
            )
        fw_patches.append(
            (
                "    if not result['valid']or not result['safety_pass']or(OUT/'online_stop.json').exists():raise RuntimeError('Safety/validity blocks task starts')",
                "    _a34_pending=(result.get('moving_contact_frames',0)>0 or (result.get('d_min_m') is not None and result.get('d_min_m')<0.005))\n"
                "    if not result['valid'] or (not _a34_pending and (not result['safety_pass'] or (OUT/'online_stop.json').exists())):raise RuntimeError('Safety/validity blocks task starts')",
            )
        )
    ws_mod = adapted('window_score', ws_patches)
    import window_score as _ws_live
    _ws_live.score = ws_mod.score
    fw_mod = adapted('finalize_window', fw_patches)

    real_sub5mm_triggered = False
    auto_stop_snapshot = None
    contact_stop_snapshot = None
    a1_verdict = None
    a1_q_index = None
    a3_contact_verdict = None
    a3_contact_index = None
    a4_overshoot_verdict = None
    a4_overshoot_index = None

    try:
        real = finalize34.physical_safety(tag)
    except RuntimeError as exc:
        safety_path = OUT / 'SAFETY' / f'{tag}.json'
        stop_path = OUT / 'SAFETY/stop.json'
        if 'real-object clearance fell below 5 mm' in str(exc) and safety_path.is_file():
            real = read(safety_path)
            real_sub5mm_triggered = True
            auto_stop_snapshot = read(stop_path) if stop_path.is_file() else None
        else:
            if stop_path.exists() or (OUT / 'contact_stop.json').exists():
                save(OUT / 'P4/safety_stop.json', dict(tag=tag, arm=arm, wall_ns=time.time_ns(), beijing_time=beijing_now(), error=repr(exc)))
            raise

    try:
        result = fw_mod.run(tag, closed_review=True)
    except Exception as exc:
        if (OUT / 'SAFETY/stop.json').exists() or (OUT / 'contact_stop.json').exists() or (OUT / 'online_stop.json').exists():
            save(OUT / 'P4/safety_stop.json', dict(tag=tag, arm=arm, wall_ns=time.time_ns(), beijing_time=beijing_now(), error=repr(exc)))
        raise

    active = read(folder / 'prepared.json')
    raw = Path(result['raw_run_directory'])

    has_contact = int(result.get('moving_contact_frames') or 0) > 0
    has_unk_below_5mm = bool(result['d_min_m'] is not None and float(result['d_min_m']) < 0.005)

    # Amendment A4 brake-overshoot triage when unknown_min < 5 mm (takes precedence if contacts == 0 & real >= 5 mm)
    if has_unk_below_5mm:
        if has_contact or float(real['minimum_m']) < 0.005:
            latch_safety_stop(
                'a4_unknown_below_5mm_with_contact_or_sub5mm_real',
                dict(tag=tag, arm=arm, d_min_m=result['d_min_m'], contacts=result['moving_contact_frames'], real=real),
            )
            raise RuntimeError(f'Amendment A4 HARD STOP (unknown<5mm + contact/real<5mm) on {tag}')
        a4_audit_dir = OUT / 'decision_audit' / tag
        a4_audit_dir.mkdir(parents=True, exist_ok=True)
        a4_verdict_out = a4_audit_dir / 'a4_overshoot_forensics.json'
        ev_sim_arg = ['--event-sim-ns', str(int(pre_online_stop['event_sim_ns']))] if (pre_online_stop and pre_online_stop.get('event_sim_ns')) else []
        o_cmd = [
            sys.executable,
            '-Bu',
            str(CODE / 'a1_safety_forensics39.py'),
            '--overshoot',
            '--tag', tag,
            '--safety-json', str(OUT / 'SAFETY' / f'{tag}.json'),
            '--window-dir', str(folder),
            '--runtime-dir', str(active['folder']),
            '--contacts', str(int(result['moving_contact_frames'])),
            '--unknown-min-m', repr(float(result['d_min_m'])),
            *ev_sim_arg,
            '--json-out', str(a4_verdict_out),
        ]
        o_proc = subprocess.run(o_cmd, cwd=WORKTREE, env=subprocess_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        if o_proc.returncode == 0 and a4_verdict_out.is_file():
            a4_overshoot_verdict = read(a4_verdict_out)
        else:
            a4_overshoot_verdict = dict(
                amendment='A4', mode='overshoot_triage', classification='OTHER', is_brake_overshoot=False,
                reason=f'a4_overshoot_forensics_failed(rc={o_proc.returncode}): {(o_proc.stdout or "")[-600:]}',
                nopeek_enforced=True, read_only_forensics=True,
            )
            save(a4_verdict_out, a4_overshoot_verdict)
        if a4_overshoot_verdict.get('classification') != 'BRAKE_OVERSHOOT':
            latch_safety_stop(
                'a4_unknown_below_5mm_other',
                dict(tag=tag, arm=arm, scene=r['generated_scene_index'], real=real, a4_verdict=a4_overshoot_verdict),
            )
            raise RuntimeError(f'Amendment A4 HARD STOP (OTHER unknown<5mm) on {tag}: {a4_overshoot_verdict.get("reason")}')

        a4_overshoot_index, o_cap_res = record_overshoot_event(
            tag, r, real, a4_overshoot_verdict,
            cleared_stop_docs=dict(online_stop=pre_online_stop),
            out_dir=OUT,
        )
        if a4_overshoot_index is None:
            latch_safety_stop(
                'a4_cumulative_overshoot_cap_exceeded',
                dict(tag=tag, arm=arm, scene=r['generated_scene_index'], real=real, a4_verdict=a4_overshoot_verdict, cap=o_cap_res),
            )
            raise RuntimeError(f'Amendment A4 HARD STOP (overshoot cap > 3) on {tag}: {o_cap_res.get("reason")}')

        for sp in (OUT / 'online_stop.json', OUT / 'SAFETY/stop.json', OUT / 'P4/safety_stop.json'):
            if sp.is_file():
                sp.unlink()
        real.update(
            a4_amendment='A4',
            a4_overshoot_classification='BRAKE_OVERSHOOT',
            a4_overshoot_category='brake_overshoot',
            a4_overshoot_index=int(a4_overshoot_index),
            a4_overshoot_cap=OVERSHOOT_CLASS_CAP,
            a4_overshoot_receipt=o_cap_res['receipt_path'],
            a4_ref_unknown_min_pre_brake_mm=a4_overshoot_verdict.get('ref_unknown_min_pre_brake_mm'),
        )

    # Amendment A3 contact triage when contacts > 0 (takes precedence over Q-class triage)
    elif has_contact:
        cstop_p = OUT / 'contact_stop.json'
        if cstop_p.is_file():
            contact_stop_snapshot = read(cstop_p)
        a3_audit_dir = OUT / 'decision_audit' / tag
        a3_audit_dir.mkdir(parents=True, exist_ok=True)
        a3_verdict_out = a3_audit_dir / 'a3_contact_forensics.json'
        a3_snap_out = a3_audit_dir / 'contact_map_snapshot.npz'
        c_cmd = [
            sys.executable,
            '-Bu',
            str(CODE / 'a1_safety_forensics39.py'),
            '--contact',
            '--tag', tag,
            '--window-dir', str(folder),
            '--runtime-dir', str(active['folder']),
            '--scene-world', str(r['generated_world']),
            '--unknown-min-m', repr(float(result['d_min_m'])),
            '--json-out', str(a3_verdict_out),
            '--map-snapshot-out', str(a3_snap_out),
        ]
        c_proc = subprocess.run(
            c_cmd,
            cwd=WORKTREE,
            env=subprocess_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if c_proc.returncode == 0 and a3_verdict_out.is_file():
            a3_contact_verdict = read(a3_verdict_out)
        else:
            a3_contact_verdict = dict(
                amendment='A3',
                mode='contact_triage',
                classification='OTHER',
                category='contact_forensics_subprocess_failed',
                is_map_rule_free=False,
                all_gates_passed=False,
                reason=f'a3_contact_forensics_failed(rc={c_proc.returncode}): {(c_proc.stdout or "")[-600:]}',
                nopeek_enforced=True,
                read_only_forensics=True,
            )
            save(a3_verdict_out, a3_contact_verdict)
        if a3_contact_verdict.get('classification') not in ('MAP_RULE_FREE', 'Q_CONTACT'):
            latch_safety_stop(
                'a3_contact_hard_stop_other',
                dict(tag=tag, arm=arm, scene=r['generated_scene_index'], real=real, a3_verdict=a3_contact_verdict),
            )
            raise RuntimeError(f'Amendment A3/A5 CONTACT HARD STOP (OTHER) on {tag}: {a3_contact_verdict.get("reason")}')

        a3_contact_index, c_cap_res = record_contact_event(
            tag, r, real, a3_contact_verdict,
            cleared_stop_docs=dict(contact_stop=contact_stop_snapshot, auto_safety_stop=auto_stop_snapshot),
            out_dir=OUT,
        )
        if a3_contact_index is None:
            latch_safety_stop(
                'a3_cumulative_contact_cap_exceeded',
                dict(tag=tag, arm=arm, scene=r['generated_scene_index'], real=real, a3_verdict=a3_contact_verdict, cap=c_cap_res),
            )
            raise RuntimeError(f'Amendment A3/A5 CONTACT HARD STOP (cap > 5) on {tag}: {c_cap_res.get("reason")}')

        # Verified MAP_RULE_FREE / Q_CONTACT within <= 5 cap: clear auto-written stop files (archived in contact receipt)
        online_stop_snapshot = read(OUT / 'online_stop.json') if (OUT / 'online_stop.json').is_file() else None
        if online_stop_snapshot is not None:
            rcpt_p = Path(c_cap_res['receipt_path'])
            if rcpt_p.is_file():
                rd = read(rcpt_p)
                (rd.setdefault('cleared_stop_docs') or {})['online_stop'] = online_stop_snapshot
                save(rcpt_p, rd)
        for sp in (OUT / 'contact_stop.json', OUT / 'SAFETY/stop.json', OUT / 'online_stop.json', OUT / 'P4/safety_stop.json'):
            if sp.is_file():
                sp.unlink()
        c_cls = a3_contact_verdict.get('classification', 'MAP_RULE_FREE')
        c_cat = a3_contact_verdict.get('category', 'map_rule_free')
        real.update(
            a3_amendment=a3_contact_verdict.get('amendment', 'A5'),
            a3_contact_classification=c_cls,
            a3_contact_category=c_cat,
            a3_contact_index=int(a3_contact_index),
            a3_contact_cap=CONTACT_CLASS_CAP,
            a3_contact_receipt=c_cap_res['receipt_path'],
            a3_contact_duration_s=a3_contact_verdict.get('contact_duration_s'),
            a3_protrusion_depth_mm=a3_contact_verdict.get('protrusion_depth_mm'),
            a3_local_close_voxel_states=a3_contact_verdict.get('local_close_voxel_states'),
            a3_ref_real_min_mm=a3_contact_verdict.get('ref_real_min_mm'),
            a3_actual_real_min_mm=a3_contact_verdict.get('actual_real_min_mm'),
            a3_max_tracking_error_mm=a3_contact_verdict.get('max_tracking_error_mm'),
            a3_source_tag=a3_contact_verdict.get('source_tag'),
            a3_max_pre50ms_clearance_shift_mm=a3_contact_verdict.get('max_pre50ms_clearance_shift_mm'),
        )

    # Amendment A1/A2 triage when real_object_min < 5 mm (with contacts == 0 and unknown_min >= 5 mm)
    # Run forensics in a fresh isolated subprocess so native C++ Pinocchio .so models never double-init.
    elif real_sub5mm_triggered:
        a1_audit_dir = OUT / 'decision_audit' / tag
        a1_audit_dir.mkdir(parents=True, exist_ok=True)
        a1_verdict_out = a1_audit_dir / 'a1_forensics.json'
        a1_snap_out = a1_audit_dir / 'q_class_map_snapshot.npz'
        f_cmd = [
            sys.executable,
            '-Bu',
            str(CODE / 'a1_safety_forensics39.py'),
            '--tag', tag,
            '--safety-json', str(OUT / 'SAFETY' / f'{tag}.json'),
            '--window-dir', str(folder),
            '--runtime-dir', str(active['folder']),
            '--scene-world', str(r['generated_world']),
            '--contacts', str(int(result['moving_contact_frames'])),
            '--unknown-min-m', repr(float(result['d_min_m'])),
            '--json-out', str(a1_verdict_out),
            '--map-snapshot-out', str(a1_snap_out),
        ]
        f_proc = subprocess.run(
            f_cmd,
            cwd=WORKTREE,
            env=subprocess_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if f_proc.returncode == 0 and a1_verdict_out.is_file():
            a1_verdict = read(a1_verdict_out)
        else:
            a1_verdict = dict(
                classification='OTHER',
                is_q_class=False,
                all_gates_passed=False,
                reason=f'a1_forensics_subprocess_failed(rc={f_proc.returncode}): {(f_proc.stdout or "")[-600:]}',
                nopeek_enforced=True,
                read_only_forensics=True,
            )
            save(a1_verdict_out, a1_verdict)
        if a1_verdict.get('classification') not in ('Q', 'FREE_NEAR'):
            latch_safety_stop(
                'a1_real_object_below_5mm_other',
                dict(tag=tag, arm=arm, scene=r['generated_scene_index'], real=real, a1_verdict=a1_verdict),
            )
            raise RuntimeError(f'Amendment A1/A5 HARD STOP (OTHER) on {tag}: {a1_verdict.get("reason")}')

        a1_q_index, cap_res = record_q_class_event(tag, r, real, a1_verdict, auto_stop_snapshot, out_dir=OUT)
        if a1_q_index is None:
            latch_safety_stop(
                'a1_cumulative_q_class_cap_exceeded',
                dict(tag=tag, arm=arm, scene=r['generated_scene_index'], real=real, a1_verdict=a1_verdict, cap=cap_res),
            )
            raise RuntimeError(f'Amendment A1/A5 HARD STOP (near-miss cap exceeded) on {tag}: {cap_res.get("reason")}')

        # Verified Q / FREE_NEAR within <= 15 cap: clear auto-written stop files (already archived in receipt)
        for sp in (OUT / 'SAFETY/stop.json', OUT / 'P4/safety_stop.json'):
            if sp.is_file():
                sp.unlink()
        q_cls = a1_verdict.get('classification', 'Q')
        real.update(
            a1_amendment=a1_verdict.get('amendment', 'A5'),
            a1_classification=q_cls,
            a1_near_miss_subtype=a1_verdict.get('near_miss_subtype', q_cls),
            a1_q_index=int(a1_q_index),
            a1_q_cap=Q_CLASS_CAP,
            a1_receipt=cap_res['receipt_path'],
            a1_local_close_voxel_states=a1_verdict.get('local_close_voxel_states'),
            a1_object_voxel_states=a1_verdict.get('object_voxel_states'),
            a1_ref_real_min_mm=a1_verdict.get('ref_real_min_mm'),
            a1_actual_real_min_mm=a1_verdict.get('actual_real_min_mm'),
            a1_max_tracking_error_mm=a1_verdict.get('max_tracking_error_mm'),
            a1_source_tag=a1_verdict.get('source_tag'),
            a1_tracking_error_mm=a1_verdict.get('tracking_error_mm'),
            a1_worst_link_fk_error_mm=a1_verdict.get('worst_link_fk_error_mm'),
        )

    world = source_world(OUT, tag)
    box_ids = np.array(sorted({x['cell'] for x in intersections(world) if x['name'] != 'physical_ground'}), dtype=int)
    seen = np.zeros(len(box_ids), bool)
    clock = result['clock']
    arm_ns = int(clock['arm_clock_ns'])
    cutoff_ns = int(clock.get('cutoff_ros_ns') or pre_phy_end_ns)
    for stamp, _, state, _ in native_grids(raw / 'geometry_observations.bag'):
        if arm_ns <= stamp <= cutoff_ns:
            seen |= state[box_ids] == 1
    real.update(
        free_cells_intersecting_box=int(seen.sum()),
        unknown_min_m=result['d_min_m'],
        contacts=result['moving_contact_frames'],
        continuations=result['original_continuations'],
    )
    save(OUT / 'SAFETY' / f'{tag}.json', real)

    progression = inspect_progress(tag)
    physics = np.memmap(folder / 'physics.bin', mode='r', dtype=PHYSICS)
    selected = physics[(physics['ns'] >= arm_ns) & (physics['ns'] <= cutoff_ns)]
    onset = np.flatnonzero(np.max(abs(selected['states'][:, :7] - selected['states'][0, :7]), axis=1) >= 1e-3)
    first_motion = (int(selected['ns'][onset[0]]) - clock['arm_clock_ns']) * 1e-9 if len(onset) else None
    fields = (progression['last_hold_event'] or {}).get('fields', {})
    native_event = fields.get('event')
    classification = None
    if not result['reached']:
        if first_motion is None:
            classification = '从未运动'
        elif native_event and ('repair' in native_event.lower() or 'hold_q' in native_event.lower()):
            classification = 'Q 或 R 保持'
        elif native_event and 'initial' in native_event.lower() and result['d_min_m'] is not None and result['d_min_m'] < 0.020:
            classification = '起点陷阱'
        elif progression['last_progress_1mm_s'] < 55:
            classification = '局部卡住'
        else:
            classification = '其他（到截止仍有进展）'
        save(
            OUT / 'failure_causes' / f'{tag}.json',
            dict(tag=tag, checked=True, facility_failure=False, primary_name=classification, valid_result_is_final=True, evidence=progression),
        )

    d4 = read(OUT / 'VisCDF_online' / tag / 'D4.json')
    qual = read(folder / 'record_qualification.json')
    if not (folder / 'NOLEAK.json').is_file():
        review_noleak_p4(tag, arm=arm, armed=True)
    noleak = read(folder / 'NOLEAK.json')
    roles = query_counts(folder, arm_ns, cutoff_ns)
    hb = supervisor_backlog_stats(folder, arm_ns, cutoff_ns)
    rej = final_rejection_repeat_stats(raw, arm_ns, cutoff_ns)
    p2_cpp = p2_cpp_trigger_metrics(tag, active['folder'], raw_run_dir=raw, arm_ns=arm_ns, cutoff_ns=cutoff_ns) if arm != 'F0L' else {}

    # Amendment A3/A4: any window with Gazebo contact OR unknown<5mm safety failure counts as NOT reached in primary endpoint;
    # raw geometric arrival is preserved in reached_ignoring_contacts / arrival_sim_s_ignoring_contacts.
    reached_raw = bool(result['reached'])
    arrival_raw = result['arrival_sim_s']
    safety_fail_override = has_contact or has_unk_below_5mm
    effective_reached = False if safety_fail_override else reached_raw
    effective_arrival = None if safety_fail_override else arrival_raw
    if safety_fail_override:
        if has_contact:
            c_cat = (a3_contact_verdict or {}).get('category', 'map_rule_free')
            classification = f'物理接触失败({c_cat})'
        else:
            classification = '安全失败(brake_overshoot)'
        save(
            OUT / 'failure_causes' / f'{tag}.json',
            dict(
                tag=tag,
                checked=True,
                facility_failure=False,
                primary_name=classification,
                valid_result_is_final=True,
                contact_override=has_contact,
                overshoot_override=has_unk_below_5mm,
                reached_ignoring_contacts=reached_raw,
                evidence=progression,
            ),
        )

    summary = dict(
        round=39,
        tag=tag,
        cohort=r['report_group'],
        test_slot=r.get('test_slot'),
        test_block=r.get('test_block'),
        repeat=r.get('formal_repeat', r.get('repeat')),
        layout=r['generated_scene_index'],
        scene_idx=r['generated_scene_index'],
        source_scene=r['source_scene'],
        difficulty_stratum=r.get('difficulty_stratum'),
        goal_gate_verdict=r.get('goal_gate_verdict'),
        arm=arm,
        user_stack=arm,
        reached=effective_reached,
        arrival_sim_s=effective_arrival,
        reached_ignoring_contacts=reached_raw,
        arrival_sim_s_ignoring_contacts=arrival_raw,
        near_static_before_success_s=result.get('near_static_before_success_s'),
        longest_stagnation_before_success_s=result.get('longest_stagnation_before_success_s'),
        waiting_count=result.get('waiting_count'),
        min_goal_distance_cm=progression['best_error_cm'],
        final_distance_cm=result.get('final_distance_cm'),
        last_progress_s=progression['last_progress_1mm_s'],
        last_hold_type=native_event,
        first_motion_s=first_motion,
        observations=result['observation_count'],
        selected_sensor_3s=seeing(d4),
        failure=classification,
        physical_safety=real,
        rtf_median=result.get('RTF_median'),
        rtf_min=result.get('RTF_min'),
        host_max_census_gap_s=(result.get('HOST') or {}).get('max_census_gap_s'),
        viscdf_roles=roles,
        record_qualified=bool(qual.get('qualified')),
        noleak_qualified=bool(noleak.get('qualified')),
        p2_cpp=p2_cpp,
        rejection_stats=rej,
        first_10_s=first_ten(
            (raw / 'local_planner_summary.csv').read_bytes(),
            (raw / 'candidate_vbc_summary.csv').read_bytes(),
            arm_ns,
        ),
        **hb,
    )
    audit = OUT / 'decision_audit' / tag
    audit.mkdir(parents=True, exist_ok=True)
    save(OUT / 'RESULTS' / f'{tag}.json', summary)
    save(audit / 'p4_telemetry_audit.json', dict(roles=roles, backlog=hb, p2_cpp=p2_cpp, rejection_stats=rej))

    if not noleak.get('qualified'):
        raise RuntimeError(f'Unqualified NOLEAK trace on {tag}')
    save(audit / 'no_leak.json', noleak)
    with zipfile.ZipFile(audit / 'file_open_traces.zip', 'w', zipfile.ZIP_DEFLATED) as packet:
        for tr in noleak['trace_files']:
            p = Path(tr['file'])
            if sha(p) != tr['sha256']:
                raise RuntimeError('Original file-open trace changed')
            packet.write(p, p.name)

    if has_unk_below_5mm and a4_overshoot_verdict is not None:
        save(audit / 'a4_overshoot_forensics.json', a4_overshoot_verdict)
        archive_q_class_planner_logs(tag, active['folder'], audit)
    elif has_contact and a3_contact_verdict is not None:
        save(audit / 'a3_contact_forensics.json', a3_contact_verdict)
        archive_q_class_planner_logs(tag, active['folder'], audit)
    elif real_sub5mm_triggered and a1_verdict is not None:
        save(audit / 'a1_forensics.json', a1_verdict)
        archive_q_class_planner_logs(tag, active['folder'], audit)

    manifest = audit / 'round39_retained_audit.json'
    files = [dict(file=str(p), sha256=sha(p), bytes=p.stat().st_size) for p in sorted(audit.rglob('*')) if p.is_file() and p != manifest]
    if not files:
        raise RuntimeError('Missing post-window retained audit')
    save(manifest, dict(qualified=True, files=files))

    has_diag_abort = any((folder / n).is_file() for n in ('diagnostic_abort.json', 'recording_anomaly.json', 'postprocessing_failure.json'))
    keep_safety_raw = bool(
        (real_sub5mm_triggered and a1_q_index is not None)
        or (has_contact and a3_contact_index is not None)
        or (has_unk_below_5mm and a4_overshoot_index is not None)
        or has_diag_abort
    )
    retain_p4(tag, manifest, a1_q_class=keep_safety_raw)
    # NOPEEK print: ONLY safety and facility fields!
    a1_str = f' a1={a1_verdict.get("classification", "Q")}({a1_q_index}/{Q_CLASS_CAP},{a1_verdict.get("source_tag", "")})' if a1_q_index is not None else ''
    a3_str = f' a3={a3_contact_verdict.get("classification", "MAP_RULE_FREE")}({a3_contact_index}/{CONTACT_CLASS_CAP})' if a3_contact_index is not None else ''
    a4_str = f' a4=OVERSHOOT({a4_overshoot_index}/{OVERSHOOT_CLASS_CAP})' if a4_overshoot_index is not None else ''
    print(
        f'R39_P4_FINISH_OK {tag} contacts={real["contacts"]} '
        f'unk_min_mm={real["unknown_min_m"] * 1000.0:.2f} real_min_mm={real["minimum_m"] * 1000.0:.2f} '
        f'noleak={summary["noleak_qualified"]} rq={summary["record_qualified"]} '
        f'backlog_p99_ms={hb["supervisor_backlog_p99_ms"]}{a1_str}{a3_str}{a4_str}',
        flush=True,
    )


def detect_prelisted_facility_fault(launch_return: dict, runner_log_text: str = ''):
    """Detect whether an armed window failed due to one of the 3 preregistered facility faults."""
    parts = [
        str(launch_return.get('status') or ''),
        str(launch_return.get('error') or ''),
        str(runner_log_text or ''),
    ]
    blob = '\n'.join(parts).lower()
    for fault_name, patterns in FACILITY_FAULT_SIGNATURES:
        for pat in patterns:
            if pat in blob:
                return fault_name, pat
    return None, None


def append_facility_rerun_dr(record: dict):
    dr_path = OUT / 'DR/p4_facility_reruns.jsonl'
    dr_path.parent.mkdir(parents=True, exist_ok=True)
    with dr_path.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + '\n')


def format_nopeek_status_line(
    *, rep: int, done: int, total: int, contacts: int, min_unk_mm, min_real_mm,
    disk_gb: float, backlog_p99_max_ms, noleak_ok: int, facility_reruns: int,
    q_events: int = 0, contact_events: int = 0, overshoot_events: int = 0,
):
    unk_s = f'{min_unk_mm:.2f}' if min_unk_mm is not None else 'n/a'
    real_s = f'{min_real_mm:.2f}' if min_real_mm is not None else 'n/a'
    bk_s = f'{backlog_p99_max_ms:.1f}' if backlog_p99_max_ms is not None else 'n/a'
    return (
        f'[P4_STATUS] rep={rep} done={done}/{total} contacts={contacts} '
        f'min_unk_mm={unk_s} min_real_mm={real_s} disk_gb={disk_gb:.3f} '
        f'backlog_p99_max_ms={bk_s} noleak={noleak_ok}/{done} '
        f'facility_reruns={facility_reruns} q_events={int(q_events)} contact_events={int(contact_events)} overshoot_events={int(overshoot_events)}'
    )


def emit_status_line(line: str):
    status_log = OUT / 'P4/status_lines.log'
    status_log.parent.mkdir(parents=True, exist_ok=True)
    with status_log.open('a', encoding='utf-8') as fh:
        fh.write(line + '\n')
    print(line, flush=True)


def run_single(mode, cohort, index, attempt):
    ensure_namespace()
    if os.environ.get('CARE_ROUND39_NAMESPACE_ACTIVE') != '1':
        raise RuntimeError('Round 39 deployment namespace required')
    ensure_ros_pythonpath()
    check_safety_stops()
    verify_protected_packages()
    verify_freeze_all(context=f'run_single:{mode}:{cohort}:{index}')
    verify_test_registration(cohort)
    m = harness()
    m.require_scope()
    record, row = m.prep(cohort, index, attempt)
    tag = record['tag']
    arm = row['user_stack']

    log_test_access('p4_test_run39', row['generated_world'], f'p4_{mode}_prep:{tag}', file_sha256=row['generated_world_sha256'])
    ec = read(OUT / 'windows' / tag / 'effective_controls.json')
    verify_arm_controls(arm, tag, record, ec)

    if mode == 'dry':
        import urdf_parser_py.urdf  # noqa: F401

        m.check_chain(record, row)
        runtime = Path(record['folder']) / 'baseline/fixed/runtime'
        native = read(OUT / 'c' / row['native_record'])
        for rel_bin in (
            'devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node',
            'devel/lib/care_collision_cdf/cpp_forbidden_voxel_gpu_shadow_node',
        ):
            installed = runtime / rel_bin
            assert installed.is_file(), f'{arm}: missing installed binary {installed}'
            assert sha(installed) == native['binaries'][rel_bin]['sha256'], f'{arm}: binary SHA mismatch {rel_bin}'
        if arm == 'Cand-AV-O3S':
            assert (runtime / 'src/care_visibility_cdf/scripts/o3s_scoring.py').is_file()
        print('R39_P4_DRY_PASS', cohort, f'slot={row.get("test_slot")}', arm, tag, Path.cwd(), flush=True)
    else:
        verify_arm_qualification(row, record)
        check_no_orphan_sim_processes()
        try:
            p4_inherited_runner(m, row, tag).run(cohort, index, attempt)
        finally:
            save_launch_counts(m.launch_counts())
        print('R39_P4_LAUNCH_DONE', cohort, f'slot={row.get("test_slot")}', arm, tag, flush=True)


def cleanup_dry_run_prep_dirs(tags):
    starts_path = OUT / 'windows/starts.jsonl'
    started_tags = set()
    if starts_path.is_file():
        for ln in starts_path.read_text(encoding='utf-8').splitlines():
            if ln.strip():
                started_tags.add(json.loads(ln).get('tag'))
    removed = []
    for tag in tags:
        if tag in started_tags:
            raise RuntimeError(f'Refusing to clean up started window tag: {tag}')
        for path in (
            OUT / 'windows' / tag,
            ROOT / '.runtime_tmp' / tag,
            OUT / 'contacts' / tag,
            OUT / 'windows/timing' / tag,
            OUT / 'decision_audit' / tag,
            OUT / 'VisCDF_online' / tag,
        ):
            if path.is_symlink() or path.is_file():
                path.unlink()
                removed.append(str(path))
            elif path.is_dir():
                shutil.rmtree(path)
                removed.append(str(path))
    return removed


def run_dual_dry_all():
    """Dual-directory (WT + ROOT) no-Gazebo dry-run across 1st complete 5-arm block of TEST_R1 + cleanup."""
    ensure_namespace()
    from register_windows import register

    verify_protected_packages()
    verify_freeze_all(context='dual_dry_run')
    verify_test_registration('TEST_R1')
    rows = register('TEST_R1')

    block1 = [r for r in rows if int(r['test_block']) == 1]
    if len(block1) != 5 or {r['user_stack'] for r in block1} != set(TEST_ARMS):
        raise RuntimeError(f'Block 1 of TEST_R1 does not cover all 5 arms: {[r["user_stack"] for r in block1]}')

    starts_path = OUT / 'windows/starts.jsonl'
    started_tags = set()
    if starts_path.is_file():
        for ln in starts_path.read_text(encoding='utf-8').splitlines():
            if ln.strip():
                started_tags.add(json.loads(ln).get('tag'))

    target_specs = []
    tags_to_clean = []
    for r in block1:
        att = 1
        while tag_for_row(r, att) in started_tags:
            att += 1
        tag = tag_for_row(r, att)
        target_specs.append(('TEST_R1', int(r['index']), r['user_stack'], att, tag))
        tags_to_clean.append(tag)

    env = subprocess_env()
    for cwd in (WORKTREE, ROOT):
        script_arg = rel_self_script() if cwd == WORKTREE else str(CODE / 'p4_test_run39.py')
        for cohort, idx, arm, att, _ in target_specs:
            subprocess.run(
                [sys.executable, '-Bu', script_arg, '--dry-run-single', '--cohort', cohort, '--index', str(idx), '--attempt', str(att)],
                cwd=cwd,
                env=env,
                check=True,
            )

    receipts = []
    for cohort, idx, arm, att, tag in target_specs:
        wdir = OUT / 'windows' / tag
        wt_doc = read(wdir / 'dry_run_worktree.json')
        rt_doc = read(wdir / 'dry_run_root.json')
        ec = read(wdir / 'effective_controls.json')
        assert wt_doc.get('qualified') is True and wt_doc.get('simulator_started') is False
        assert rt_doc.get('qualified') is True and rt_doc.get('simulator_started') is False
        receipts.append(
            dict(
                cohort=cohort,
                index=idx,
                arm=arm,
                tag=tag,
                worktree_qualified=True,
                root_qualified=True,
                manifest_sha256=wt_doc['manifest_sha256'],
                CARE_P2_OCCUPIED_METRIC_QP=ec.get('CARE_P2_OCCUPIED_METRIC_QP'),
                CARE_AV_RANDOM_VIEW=ec.get('CARE_AV_RANDOM_VIEW'),
                CARE_AV_GEOMETRIC_GUIDANCE=ec.get('CARE_AV_GEOMETRIC_GUIDANCE'),
                CARE_AV_O3S_ENABLED=ec.get('CARE_AV_O3S_ENABLED'),
            )
        )

    removed = cleanup_dry_run_prep_dirs(tags_to_clean)
    save(
        OUT / 'DK/r39_p4_dual_dry_run.json',
        dict(
            round=39,
            stage='P4_dual_dir_dry_run',
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
            qualified=True,
            simulator_started=False,
            lc_snapshot=read(OUT / 'LC/round39.json'),
            targets=receipts,
            cleaned_up_prep_dirs=True,
            removed_paths_count=len(removed),
        ),
    )
    print(f'R39_P4_DUAL_DRY_ALL_PASS arms={len(receipts)} cleaned_paths={len(removed)}', flush=True)


def slot_is_done(tag):
    res = OUT / 'RESULTS' / f'{tag}.json'
    ret = OUT / 'DK/window_retention' / f'{tag}.json'
    if not res.is_file() or not ret.is_file():
        return False
    ret_doc = read(ret)
    if ret_doc.get('kept_originals'):
        return True
    core = OUT / 'paper_windows/round39' / f'{tag}.zip'
    return ret_doc.get('status') == 'raw_retirement_recorded' and core.is_file()


def resolve_done_tag(row, max_attempts=6):
    found = None
    for att in range(1, max_attempts + 1):
        tag = tag_for_row(row, att)
        if slot_is_done(tag):
            found = tag
    return found


def collect_nopeek_safety_stats(rows):
    """Collect ONLY safety & facility stats for completed rows (STRICT NOPEEK: never reads reached/arrival/wait)."""
    done = 0
    contacts = 0
    min_unk_mm = None
    min_real_mm = None
    backlog_max = None
    noleak_ok = 0
    for r in rows:
        tag = resolve_done_tag(r)
        if tag is None:
            continue
        done += 1
        res = read(OUT / 'RESULTS' / f'{tag}.json')
        ps = res.get('physical_safety') or {}
        contacts += int(ps.get('contacts') or 0)
        if ps.get('unknown_min_m') is not None:
            um = float(ps['unknown_min_m']) * 1000.0
            min_unk_mm = um if min_unk_mm is None else min(min_unk_mm, um)
        if ps.get('minimum_m') is not None:
            rm = float(ps['minimum_m']) * 1000.0
            min_real_mm = rm if min_real_mm is None else min(min_real_mm, rm)
        if res.get('supervisor_backlog_p99_ms') is not None:
            bk = float(res['supervisor_backlog_p99_ms'])
            backlog_max = bk if backlog_max is None else max(backlog_max, bk)
        if res.get('noleak_qualified') is True:
            noleak_ok += 1
    return dict(done=done, contacts=contacts, min_unk_mm=min_unk_mm, min_real_mm=min_real_mm, backlog_max=backlog_max, noleak_ok=noleak_ok)


def run_repeat(repeat: int, *, max_blocks=None):
    """Execute TEST_R1 or TEST_R2 serially by 5-arm scene block with STRICT NOPEEK."""
    ensure_namespace()
    ensure_ros_pythonpath()
    from register_windows import register
    from workflow34 import stable_disk_after

    cohort = f'TEST_R{repeat}'
    check_safety_stops()
    verify_protected_packages()
    verify_freeze_all(context=f'start_{cohort}')
    verify_test_registration(cohort)

    rows = register(cohort)
    total_windows = len(rows)
    blocks = collections.OrderedDict()
    for r in rows:
        blocks.setdefault(int(r['test_block']), []).append(r)

    env = subprocess_env()
    rel_script = rel_self_script()
    logs_dir = OUT / 'P4/logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    dr_reruns_path = OUT / 'DR/p4_facility_reruns.jsonl'
    facility_reruns = (
        sum(1 for ln in dr_reruns_path.read_text(encoding='utf-8').splitlines() if ln.strip())
        if dr_reruns_path.is_file()
        else 0
    )

    blocks_started_this_run = 0
    last_status_done = -1

    for block_id, block_rows in blocks.items():
        if all(resolve_done_tag(r) is not None for r in block_rows):
            continue
        if max_blocks is not None and blocks_started_this_run >= max_blocks:
            break

        # Clean block-boundary disk check BEFORE starting any new block (if 0 arms done in this block)
        any_done_in_block = any(resolve_done_tag(r) is not None for r in block_rows)
        mon = read(MONITOR)
        used = int(mon.get('project_upper_bytes') or 0)
        if used >= DISK_HARD_STOP_BYTES:
            check_disk_gate(tag=f'{cohort}_block{block_id}')
        if (not any_done_in_block) and (used + DISK_RESERVE_BYTES > DISK_LIMIT_BYTES):
            trunc_doc = dict(
                round=39,
                cohort=cohort,
                repeat=repeat,
                stopped_before_block=block_id,
                wall_ns=time.time_ns(),
                beijing_time=beijing_now(),
                project_upper_bytes=used,
                prelaunch_limit_bytes=DISK_MAX_PRELAUNCH_BYTES,
                reason='clean_block_boundary_disk_truncation',
            )
            save(OUT / 'P4/clean_block_truncation.json', trunc_doc)
            st = collect_nopeek_safety_stats(rows)
            emit_status_line(
                format_nopeek_status_line(
                    rep=repeat, done=st['done'], total=total_windows, contacts=st['contacts'],
                    min_unk_mm=st['min_unk_mm'], min_real_mm=st['min_real_mm'],
                    disk_gb=used / 1e9, backlog_p99_max_ms=st['backlog_max'],
                    noleak_ok=st['noleak_ok'], facility_reruns=facility_reruns,
                    q_events=q_class_count(OUT),
                    contact_events=contact_event_count(OUT),
                    overshoot_events=overshoot_event_count(OUT),
                )
            )
            write_repeat_progress(repeat, rows, out_dir=OUT)
            return

        blocks_started_this_run += 1

        for row in block_rows:
            if resolve_done_tag(row) is not None:
                continue

            idx = int(row['index'])
            arm = row['user_stack']
            unarmed_retries = 0
            armed_facility_reruns = 0
            attempt = 1

            while True:
                # Advance past already-started tags on resume
                starts_path = OUT / 'windows/starts.jsonl'
                started_tags = set()
                if starts_path.is_file():
                    for ln in starts_path.read_text(encoding='utf-8').splitlines():
                        if ln.strip():
                            started_tags.add(json.loads(ln).get('tag'))
                while tag_for_row(row, attempt) in started_tags and not (OUT / 'windows' / tag_for_row(row, attempt) / 'launch_classification.json').is_file():
                    attempt += 1

                tag = tag_for_row(row, attempt)
                check_safety_stops()
                check_no_orphan_sim_processes()
                before = check_disk_gate(tag=tag)
                b_bytes = int(before['project_upper_bytes'])

                classified = OUT / 'windows' / tag / 'launch_classification.json'
                launch_log = logs_dir / f'{tag}_launch.log'
                launch_rc = 0
                if not classified.is_file():
                    proc = subprocess.run(
                        [sys.executable, '-Bu', rel_script, '--launch-single', '--cohort', cohort, '--index', str(idx), '--attempt', str(attempt)],
                        cwd=WORKTREE,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                    launch_log.write_text(proc.stdout or '', encoding='utf-8')
                    launch_rc = proc.returncode

                mid = read(MONITOR)
                mid_bytes = int(mid.get('project_upper_bytes') or 0)
                if mid_bytes >= DISK_HARD_STOP_BYTES:
                    check_disk_gate(tag=tag)

                if not classified.is_file():
                    raise RuntimeError(f'Launch failed without classification for {tag} (rc={launch_rc}); see {launch_log}')

                cls_doc = read(classified)
                arm_count = int(cls_doc.get('arm_count') or 0)

                # Rule A: Unarmed abort (arm_count == 0) -> auto-retry up to 2 times per window (nonformal cap <= 15)
                if arm_count == 0:
                    lc_now = read(OUT / 'LC/round39.json')
                    unarmed_retries += 1
                    facility_reruns += 1
                    append_facility_rerun_dr(
                        dict(
                            wall_ns=time.time_ns(),
                            beijing_time=beijing_now(),
                            cohort=cohort,
                            tag=tag,
                            arm=arm,
                            layout=row['generated_scene_index'],
                            kind='unarmed_abort_auto_retry',
                            attempt=attempt,
                            retry_index=unarmed_retries,
                            nonformal_count=lc_now.get('nonformal'),
                            classification=cls_doc,
                        )
                    )
                    if unarmed_retries > MAX_UNARMED_RETRIES_PER_WINDOW or int(lc_now.get('nonformal', 0)) >= NONFORMAL_LIMIT:
                        raise RuntimeError(
                            f'Unarmed retries exhausted or nonformal cap reached on {tag}: '
                            f'retries={unarmed_retries}/{MAX_UNARMED_RETRIES_PER_WINDOW}, nonformal={lc_now.get("nonformal")}/{NONFORMAL_LIMIT}'
                        )
                    attempt += 1
                    continue

                # Armed window (arm_count >= 1): check if launch exited due to contact_stop.json (A3 triage in --finish)
                # or due to a pre-listed facility fault
                if launch_rc != 0:
                    cstop_p = OUT / 'contact_stop.json'
                    is_this_window_contact_stop = (
                        cstop_p.is_file() and str(read(cstop_p).get('tag') or '') == tag
                    )
                    if not is_this_window_contact_stop:
                        lr_path = OUT / 'windows' / tag / 'launch_return.json'
                        lr_doc = read(lr_path) if lr_path.is_file() else {}
                        ltxt = launch_log.read_text(encoding='utf-8', errors='replace') if launch_log.is_file() else ''
                        fault_name, matched_pat = detect_prelisted_facility_fault(lr_doc, ltxt)
                        if fault_name and armed_facility_reruns < MAX_ARMED_FACILITY_RERUNS_PER_WINDOW:
                            armed_facility_reruns += 1
                            facility_reruns += 1
                            append_facility_rerun_dr(
                                dict(
                                    wall_ns=time.time_ns(),
                                    beijing_time=beijing_now(),
                                    cohort=cohort,
                                    tag=tag,
                                    arm=arm,
                                    layout=row['generated_scene_index'],
                                    kind='armed_prelisted_facility_fault_rerun',
                                    fault_name=fault_name,
                                    matched_pattern=matched_pat,
                                    attempt=attempt,
                                    rerun_index=armed_facility_reruns,
                                )
                            )
                            attempt += 1
                            continue
                        raise RuntimeError(f'Armed window {tag} launch error (rc={launch_rc}, fault={fault_name}); see {launch_log}')

                # Postprocess, qualify, and retain (capturing output to log for airtight NOPEEK)
                finish_log = logs_dir / f'{tag}_finish.log'
                fproc = subprocess.run(
                    [sys.executable, '-Bu', rel_script, '--finish', tag],
                    cwd=WORKTREE,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
                finish_log.write_text(fproc.stdout or '', encoding='utf-8')
                if fproc.returncode != 0:
                    raise RuntimeError(f'Postprocess failed for {tag} (rc={fproc.returncode}); see {finish_log}\n{(fproc.stdout or "")[-1200:]}')

                receipt_path = OUT / 'DK/window_retention' / f'{tag}.json'
                after = stable_disk_after(receipt_path.stat().st_mtime_ns, limit_s=90)
                a_bytes = int(after['project_upper_bytes'])
                if a_bytes >= DISK_HARD_STOP_BYTES:
                    check_disk_gate(tag=tag)

                save(
                    OUT / 'DK/net_window' / f'{tag}.json',
                    dict(
                        round=39,
                        cohort=cohort,
                        repeat=repeat,
                        slot=row.get('test_slot'),
                        block=block_id,
                        arm=arm,
                        tag=tag,
                        layout=row['generated_scene_index'],
                        before=before,
                        mid=mid,
                        after=after,
                        bytes_delta=a_bytes - b_bytes,
                        peak_window_bytes=max(b_bytes, mid_bytes, a_bytes),
                        wall_ns=time.time_ns(),
                        beijing_time=beijing_now(),
                    ),
                )

                # Safety verification ONLY (NOPEEK: do not inspect reached/arrival!)
                res_doc = read(OUT / 'RESULTS' / f'{tag}.json')
                ps = res_doc.get('physical_safety') or {}
                verify_p4_post_window_safety(tag, arm, ps, out_dir=OUT, latch_on_fail=True)
                write_repeat_progress(repeat, rows, out_dir=OUT)

                st = collect_nopeek_safety_stats(rows)
                if st['done'] % STATUS_EVERY_N == 0 or st['done'] == total_windows:
                    emit_status_line(
                        format_nopeek_status_line(
                            rep=repeat, done=st['done'], total=total_windows, contacts=st['contacts'],
                            min_unk_mm=st['min_unk_mm'], min_real_mm=st['min_real_mm'],
                            disk_gb=a_bytes / 1e9, backlog_p99_max_ms=st['backlog_max'],
                            noleak_ok=st['noleak_ok'], facility_reruns=facility_reruns,
                            q_events=q_class_count(OUT),
                            contact_events=contact_event_count(OUT),
                            overshoot_events=overshoot_event_count(OUT),
                        )
                    )
                    last_status_done = st['done']
                break

    # Verify FREEZE unchanged at end of repeat run & emit final status line if not just printed
    verify_freeze_all(context=f'end_{cohort}')
    write_repeat_progress(repeat, rows, out_dir=OUT)
    st = collect_nopeek_safety_stats(rows)
    if st['done'] != last_status_done:
        mon = read(MONITOR)
        emit_status_line(
            format_nopeek_status_line(
                rep=repeat, done=st['done'], total=total_windows, contacts=st['contacts'],
                min_unk_mm=st['min_unk_mm'], min_real_mm=st['min_real_mm'],
                disk_gb=int(mon.get('project_upper_bytes') or 0) / 1e9,
                backlog_p99_max_ms=st['backlog_max'],
                noleak_ok=st['noleak_ok'], facility_reruns=facility_reruns,
                q_events=q_class_count(OUT),
                contact_events=contact_event_count(OUT),
                overshoot_events=overshoot_event_count(OUT),
            )
        )


def run_self_test():
    """Unit-test P4 runner invariants (FREEZE, 5-arm controls, NOPEEK line, facility fault detector) with 0 test reads."""
    # 1. FREEZE check on real frozen 5 arms + 130 binaries + controller + V1
    fr = verify_freeze_all(context='self_test')
    assert fr['all_ok'] is True and len(fr['arms']) == 5

    # 2. NOPEEK status line check (strictly safety & facility fields + q_events; zero performance tokens)
    line = format_nopeek_status_line(
        rep=1, done=10, total=145, contacts=0, min_unk_mm=14.25, min_real_mm=54.50,
        disk_gb=60.123, backlog_p99_max_ms=19.0, noleak_ok=10, facility_reruns=0, q_events=1,
    )
    assert line.startswith('[P4_STATUS] rep=1 done=10/145 contacts=0 ')
    assert 'q_events=1' in line
    for forbidden in ('reached', 'arrived', 'arrival', 'win', 'loss', 'p_raw', 'p_holm', 'rate'):
        assert forbidden not in line.lower(), f'NOPEEK violation in status line: {line}'

    # 2b. Amendment A1 post-window safety gate checks (Q allowed <=15; OTHER / Q#16 / contacts>0 / unk<5mm -> HARD STOP)
    with tempfile.TemporaryDirectory(prefix='p4_a1_st_') as td:
        tmp_out = Path(td)
        rcpt1 = tmp_out / 'rcpt1.json'
        save(rcpt1, dict(tag='t_q1', classification='Q', q_index=1))
        assert verify_p4_post_window_safety(
            't_norm', 'F3ap', dict(contacts=0, unknown_min_m=0.012, minimum_m=0.020), out_dir=tmp_out, latch_on_fail=False
        )
        assert verify_p4_post_window_safety(
            't_q1', 'Cand-AV-R',
            dict(contacts=0, unknown_min_m=0.014, minimum_m=0.000968, a1_classification='Q', a1_q_index=1, a1_receipt=str(rcpt1)),
            out_dir=tmp_out, latch_on_fail=False,
        )
        for bad_ps in (
            dict(contacts=0, unknown_min_m=0.014, minimum_m=0.000968, a1_classification='OTHER'),
            dict(contacts=0, unknown_min_m=0.014, minimum_m=0.000968, a1_classification='Q', a1_q_index=16, a1_receipt=str(rcpt1)),
            dict(contacts=1, unknown_min_m=0.014, minimum_m=0.000968, a1_classification='Q', a1_q_index=1, a1_receipt=str(rcpt1)),
            dict(contacts=0, unknown_min_m=0.004, minimum_m=0.000968, a1_classification='Q', a1_q_index=1, a1_receipt=str(rcpt1)),
        ):
            failed_as_expected = False
            try:
                verify_p4_post_window_safety('t_q1', 'Cand-AV-R', bad_ps, out_dir=tmp_out, latch_on_fail=False)
            except RuntimeError:
                failed_as_expected = True
            assert failed_as_expected, f'Expected A1 hard stop for {bad_ps}'

        # Also verify record_q_class_event + check_q_cap idempotency and local_close_voxel_states recording
        qi1, cr1 = record_q_class_event(
            't_q_rec',
            dict(test_slot=95, formal_repeat=1, test_block=19, user_stack='Cand-AV-R', generated_scene_index=27),
            dict(minimum_m=0.00274, link='wrist_link3', object='generated_box_01/body', instant_ns=25580000000),
            dict(
                amendment='A2',
                local_close_voxel_states=dict(total_voxels=2, unknown_voxels=2, free_voxels=0, occupied_voxels=0, closest_voxel_states=['UNKNOWN'], summary='2/2U(0F,0O)'),
                object_voxel_states=dict(total_voxels=80, unknown_voxels=50, free_voxels=4, occupied_voxels=26),
                tracking_error_mm=0.0259,
                worst_link_fk_error_mm=0.2429,
                all_gates_passed=True,
            ),
            out_dir=tmp_out,
        )
        assert qi1 == 1 and cr1['allowed'] is True
        evs_tmp = load_q_class_events(tmp_out)
        assert len(evs_tmp) == 1 and evs_tmp[0]['local_close_voxel_states']['summary'] == '2/2U(0F,0O)'

        # Amendment A3 contact gate & record_contact_event checks
        ci1, ccr1 = record_contact_event(
            't_c_rec',
            dict(test_slot=128, formal_repeat=1, test_block=26, user_stack='F3ap', generated_scene_index=34),
            dict(minimum_m=0.0, link='wrist_link3', object='generated_box_00/body'),
            dict(
                contact_frames=5966,
                contact_duration_s=18.64,
                first_contact_ns=40326000000,
                last_contact_ns=58966000000,
                link='wrist_link3',
                object='generated_box_00/body',
                protrusion_depth_mm=13.75,
                local_close_voxel_states=dict(closest_voxel_states=['FREE']),
                max_pre50ms_clearance_shift_mm=0.0,
                cmd_ref_real_min_at_contact_mm=0.0,
                interp_fk_at_contact_mm=1.233,
                all_gates_passed=True,
            ),
            out_dir=tmp_out,
        )
        assert ci1 == 1 and ccr1['allowed'] is True
        assert verify_p4_post_window_safety(
            't_c_rec', 'F3ap',
            dict(contacts=5966, unknown_min_m=0.027, minimum_m=0.0, a3_contact_classification='MAP_RULE_FREE', a3_contact_index=1, a3_contact_receipt=ccr1['receipt_path']),
            out_dir=tmp_out, latch_on_fail=False,
        )
        for bad_c in (
            dict(contacts=5966, unknown_min_m=0.027, minimum_m=0.0, a3_contact_classification='OTHER'),
            dict(contacts=5966, unknown_min_m=0.027, minimum_m=0.0, a3_contact_classification='MAP_RULE_FREE', a3_contact_index=6, a3_contact_receipt=ccr1['receipt_path']),
            dict(contacts=5966, unknown_min_m=0.004, minimum_m=0.0, a3_contact_classification='MAP_RULE_FREE', a3_contact_index=1, a3_contact_receipt=ccr1['receipt_path']),
        ):
            c_failed = False
            try:
                verify_p4_post_window_safety('t_c_rec', 'F3ap', bad_c, out_dir=tmp_out, latch_on_fail=False)
            except RuntimeError:
                c_failed = True
            assert c_failed, f'Expected A3 contact hard stop for {bad_c}'

        # A5 FREE_NEAR & Q_CONTACT recording and verification checks
        qi2, cr2 = record_q_class_event(
            't_free_near',
            dict(test_slot=129, formal_repeat=2, test_block=26, user_stack='Cand-AV-R', generated_scene_index=34),
            dict(minimum_m=0.0012, link='wrist_link3', object='generated_box_00/body', instant_ns=24505000000),
            dict(
                amendment='A5',
                classification='FREE_NEAR',
                near_miss_subtype='FREE_NEAR',
                ref_real_min_mm=3.8,
                actual_real_min_mm=1.2,
                max_tracking_error_mm=4.2,
                source_tag='参考级',
                local_close_voxel_states=dict(total_voxels=2, unknown_voxels=1, free_voxels=1, occupied_voxels=0, closest_voxel_states=['FREE'], summary='1/2U(1F,0O)'),
                object_voxel_states=dict(total_voxels=60, unknown_voxels=30, free_voxels=10, occupied_voxels=20),
                all_gates_passed=True,
            ),
            out_dir=tmp_out,
        )
        assert qi2 == 2 and cr2['allowed'] is True
        assert verify_p4_post_window_safety(
            't_free_near', 'Cand-AV-R',
            dict(contacts=0, unknown_min_m=0.018, minimum_m=0.0012, a1_classification='FREE_NEAR', a1_q_index=2, a1_receipt=cr2['receipt_path']),
            out_dir=tmp_out, latch_on_fail=False,
        )
        ci2, ccr2 = record_contact_event(
            't_qc_rec',
            dict(test_slot=130, formal_repeat=2, test_block=26, user_stack='Cand-AV-O3S', generated_scene_index=34),
            dict(minimum_m=0.0, link='wrist_link3', object='generated_box_00/body'),
            dict(
                amendment='A5',
                classification='Q_CONTACT',
                category='q_contact',
                contact_frames=120,
                contact_duration_s=0.12,
                first_contact_ns=40326000000,
                last_contact_ns=40446000000,
                link='wrist_link3',
                object='generated_box_00/body',
                protrusion_depth_mm=0.0,
                local_close_voxel_states=dict(closest_voxel_states=['UNKNOWN']),
                ref_real_min_mm=2.1,
                actual_real_min_mm=0.0,
                max_tracking_error_mm=3.5,
                source_tag='参考级',
                all_gates_passed=True,
            ),
            out_dir=tmp_out,
        )
        assert ci2 == 2 and ccr2['allowed'] is True
        assert verify_p4_post_window_safety(
            't_qc_rec', 'Cand-AV-O3S',
            dict(contacts=120, unknown_min_m=0.015, minimum_m=0.0, a3_contact_classification='Q_CONTACT', a3_contact_index=2, a3_contact_receipt=ccr2['receipt_path']),
            out_dir=tmp_out, latch_on_fail=False,
        )

    # 3. Facility fault detection check
    f1, _ = detect_prelisted_facility_fault({'status': 'LAUNCH_EXCEPTION', 'error': 'gzserver died unexpectedly'})
    assert f1 == 'gazebo_crash'
    f2, _ = detect_prelisted_facility_fault({'error': 'Unable to communicate with master!'})
    assert f2 == 'ros_master_drop'
    f3, _ = detect_prelisted_facility_fault({'error': 'Disk sample does not cover prepared window'})
    assert f3 == 'disk_gate_false_block'
    f4, _ = detect_prelisted_facility_fault({'status': 'COMPLETE', 'error': None}, 'normal planner run')
    assert f4 is None

    # 4. Qualification receipts verified for all 5 test arms
    for arm, (_, exp_sha) in EXPECTED_MANIFESTS.items():
        verify_arm_qualification({'user_stack': arm}, {'native_manifest_sha256': exp_sha})

    # 5. Controls verification matrix across all 5 arms
    base_ec = dict(
        CARE_AV_SCOPE_VERSION='2',
        CARE_AV_NO_VIEW_SEARCH='false',
        CARE_AV_ANALYTIC_SCORE='false',
        CARE_ETP_BASELINE='false',
        CARE_BRAKE_AWARE_SIGNOFF='false',
        CARE_BRAKE_AWARE_MONITOR='false',
        CARE_STOP_OUTPUT_LATCH='false',
        CARE_REALTIME_GLOBAL_STOP='false',
        CARE_F3B_GUIDANCE_ENABLED='false',
    )
    rec = dict(environment=dict(PYTHONPATH=ROS_DIST_PACKAGES))
    arm_ecs = {
        'F3ap': dict(base_ec, CARE_P2_OCCUPIED_METRIC_QP='true', CARE_AV_RANDOM_VIEW='false', CARE_AV_GEOMETRIC_GUIDANCE='false', CARE_AV_O3S_ENABLED='false'),
        'F0L': dict(base_ec, CARE_P2_OCCUPIED_METRIC_QP='false', CARE_AV_RANDOM_VIEW='false', CARE_AV_GEOMETRIC_GUIDANCE='false', CARE_AV_O3S_ENABLED='false'),
        'Cand-AV-R': dict(base_ec, CARE_P2_OCCUPIED_METRIC_QP='true', CARE_AV_RANDOM_VIEW='true', CARE_AV_GEOMETRIC_GUIDANCE='false', CARE_AV_O3S_ENABLED='false'),
        'Cand-AV-O3S': dict(base_ec, CARE_P2_OCCUPIED_METRIC_QP='true', CARE_AV_RANDOM_VIEW='true', CARE_AV_GEOMETRIC_GUIDANCE='false', CARE_AV_O3S_ENABLED='true', CARE_AV_O3S_K='4', OMP_NUM_THREADS='1', CARE_ETP_NATIVE_CACHE=str(RT39 / 'Cand-AV-O3S/native_geometry')),
        'Cand-AV-G': dict(base_ec, CARE_P2_OCCUPIED_METRIC_QP='true', CARE_AV_RANDOM_VIEW='false', CARE_AV_GEOMETRIC_GUIDANCE='true', CARE_AV_O3S_ENABLED='false'),
    }
    for arm, ec in arm_ecs.items():
        verify_arm_controls(arm, 'c642r39test_selftest', rec, ec)

    print('P4_TEST_RUN_SELF_TEST_PASS freeze_5arms_130bins=OK nopeek=OK a1_gates=OK faults=OK qual=5/5 controls=5/5', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Round 39 P4 Sealed Test Runner (5 Arms, STRICT NOPEEK)')
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test', action='store_true', help='Run offline unit tests (no Gazebo, 0 test reads)')
    group.add_argument('--dry-run', action='store_true', help='Dual-dir (WT + ROOT) dry-run on 1st 5-arm block of TEST_R1 + cleanup')
    group.add_argument('--dry-run-single', action='store_true', help='Single-dir dry-run (internal)')
    group.add_argument('--launch-single', action='store_true', help='Single-window live launch (internal)')
    group.add_argument('--repeat', type=int, choices=(1, 2), help='Execute TEST_R1 (1) or TEST_R2 (2) serially')
    group.add_argument('--finish', metavar='TAG', help='Postprocess, qualify, and retain a completed window (NOPEEK)')
    ap.add_argument('--cohort', choices=TEST_COHORTS, default='TEST_R1')
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--attempt', type=int, default=1)
    ap.add_argument('--max-blocks', type=int, default=None, help='Optional cap on scene blocks to run in this invocation')
    args = ap.parse_args()

    if args.repeat is not None:
        if 'CAREPlanner/' in sys.argv[0] or Path.cwd().resolve() != WORKTREE.resolve():
            os.chdir(WORKTREE)
            os.execv(sys.executable, [sys.executable, '-Bu', rel_self_script(), *sys.argv[1:]])

    if args.self_test:
        run_self_test()
    elif args.finish:
        postprocess(args.finish)
    elif args.dry_run:
        run_dual_dry_all()
    elif args.dry_run_single:
        run_single('dry', args.cohort, args.index, args.attempt)
    elif args.launch_single:
        run_single('launch', args.cohort, args.index, args.attempt)
    elif args.repeat is not None:
        run_repeat(args.repeat, max_blocks=args.max_blocks)


if __name__ == '__main__':
    main()
