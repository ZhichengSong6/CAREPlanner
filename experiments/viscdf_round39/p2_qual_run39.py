#!/usr/bin/env python3
"""Round 39 P2 Part B Runner: Scene 04 Online Rehearsals (Cand-AV-R, Cand-AV-O3S, Cand-AV-G)
and EtP v14 6-Scene Simple-Dev Qualification (ETP_QUAL).

Supports:
  --enroll                     Lock DR/etp_qual_rule.json BEFORE enrolling cohorts:
                               CAND_AVR_RH, CAND_AVO3S_RH, CAND_AVG_RH, and ETP_QUAL.
  --dry-run                    Dual-directory (WT + ROOT) no-Gazebo dry-run across all 4 cohorts,
                               followed by clean removal of dry-run prep dirs.
  --rehearsal {Cand-AV-R,Cand-AV-O3S,Cand-AV-G}
                               Run Scene 04 online rehearsal, qualify, retain, and freeze
                               STUDY/viscdf_round39/qualification/R39_{arm}.json.
  --etp-qual                   Run EtP v14 6-scene simple-dev qualification (04, 16, 17, 20, 25, 36)
                               sequentially and write STUDY/viscdf_round39/P2/etp_v14_qualification.json.
  --finish TAG                 Postprocess, audit, qualify, and retain a completed window.
  --summarize-etp              Recompute STUDY/viscdf_round39/P2/etp_v14_qualification.json from completed results.
"""
import argparse
import collections
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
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
    ALL_ORIGINAL_DEV,
    DISK_HARD_STOP_BYTES,
    FORMAL_LIMIT,
    MONITOR,
    NONFORMAL_LIMIT,
    OUT,
    R36,
    R37,
    R38,
    ROOT,
    SEED,
    SIMPLE_DEV,
    STUDY,
    TESTLOG_PATH,
    TMP,
    V8,
    WORKTREE,
    beijing_now,
    check_disk_gate,
    freeze,
    read,
    save,
    sha,
)
from devc import CHECKS
from kmr_qualification37 import FIELD_RE, lines
from p3_conf_run38 import (
    final_rejection_repeat_stats,
    p2_cpp_trigger_metrics,
    supervisor_backlog_stats,
)
from reuse35 import adapted

ROS_DIST_PACKAGES = '/opt/ros/noetic/lib/python3/dist-packages'
RT34 = ROOT / '.runtime_tmp/viscdf_round34'
RT39 = ROOT / '.runtime_tmp/viscdf_round39'

P2_COHORTS = ('CAND_AVR_RH', 'CAND_AVO3S_RH', 'CAND_AVG_RH', 'ETP_QUAL')
ABLATION_ARMS = ('Cand-AV-R', 'Cand-AV-O3S', 'Cand-AV-G')
ARM_TO_RH_COHORT = {
    'Cand-AV-R': 'CAND_AVR_RH',
    'Cand-AV-O3S': 'CAND_AVO3S_RH',
    'Cand-AV-G': 'CAND_AVG_RH',
}
EXPECTED_MANIFESTS = {
    'Cand-AV-R': ('native_Cand-AV-R_scope2.json', '365e54b5'),
    'Cand-AV-O3S': ('native_Cand-AV-O3S_scope2.json', '3c223cac'),
    'Cand-AV-G': ('native_Cand-AV-G_scope2.json', 'c9a587c3'),
    'EtP': ('native_EtP_v14.json', '9fbc39e8'),
}
EXTRA_FORBIDDEN_NAMES = frozenset((
    'km_initial_lattice.bin',
    'dev_scene_catalog.json',
    'etp_qual_rule.json',
    'p2_qual_enrollment.json',
    'preregistration_GEN.json',
    'preregistration_CAND_AVR_RH.json',
    'preregistration_CAND_AVO3S_RH.json',
    'preregistration_CAND_AVG_RH.json',
    'preregistration_ETP_QUAL.json',
))
ALLOWED_DEV_LAYOUTS = frozenset(ALL_ORIGINAL_DEV)
ETP_QUAL_THRESHOLD = 3
ETP_QUAL_SCENES = tuple(SIMPLE_DEV)  # (4, 16, 17, 20, 25, 36)
assert ETP_QUAL_SCENES == (4, 16, 17, 20, 25, 36)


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
    """Explicit Round 39 namespace env so child processes behave identically from WT or ROOT."""
    env = dict(os.environ)
    boot = TMP / 'bootstrap'
    env['CARE_ROUND39_LAUNCH_CONFIG'] = str(boot / 'config.json')
    for old_key in (
        'CARE_ROUND38_LAUNCH_CONFIG',
        'CARE_ROUND37_LAUNCH_CONFIG',
        'CARE_ROUND36_LAUNCH_CONFIG',
    ):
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


def testlog_access_count():
    if not TESTLOG_PATH.is_file():
        return 0
    count = 0
    for ln in TESTLOG_PATH.read_text(encoding='utf-8').splitlines():
        if ln.strip():
            row = json.loads(ln)
            if row.get('kind') == 'test_file_access':
                count += 1
    return count


def assert_zero_test_reads():
    n = testlog_access_count()
    if n != 0:
        raise RuntimeError(f'SEAL VIOLATION: TESTLOG has {n} test_file_access records (must be 0 in P2)!')


def save_launch_counts(counts):
    payload = dict(counts)
    payload['formal_limit'] = FORMAL_LIMIT
    payload['nonformal_limit'] = NONFORMAL_LIMIT
    payload['updated_wall_ns'] = time.time_ns()
    payload['updated_beijing'] = beijing_now()
    save(OUT / 'LC/round39.json', payload)


def verify_protected_packages():
    for label, mpath, exp_n in (
        ('v8', V8, 94),
        ('v9', R36 / 'PKG/v9/manifest.json', 104),
        ('v10', R36 / 'PKG/v10/manifest.json', 120),
    ):
        rows = read(mpath)['outputs']
        if len(rows) != exp_n or any(sha(r['file']) != r['sha256'] for r in rows):
            raise RuntimeError(f'Protected {label} manifest verification failed ({mpath})')
    save(OUT / 'DK/v8_verified.json', dict(qualified=True, files=94, manifest_sha256=sha(V8)))


def verify_frozen_manifests():
    expected_extra = {
        'native_F3ap_scope2.json': '22cdd037',
        'native_F0L_scope2.json': '34d54e81',
    }
    out = {}
    for arm, (fname, prefix) in EXPECTED_MANIFESTS.items():
        mp = OUT / 'c' / fname
        if not mp.is_file():
            raise RuntimeError(f'Missing manifest for {arm}: {mp}')
        h = sha(mp)
        if not h.startswith(prefix):
            raise RuntimeError(f'Manifest SHA prefix mismatch for {arm}: {h} (expected {prefix}...)')
        out[arm] = dict(file=str(mp), filename=fname, sha256=h)
    for fname, prefix in expected_extra.items():
        mp = OUT / 'c' / fname
        h = sha(mp)
        if not h.startswith(prefix):
            raise RuntimeError(f'Frozen manifest SHA prefix mismatch for {fname}: {h} (expected {prefix}...)')
    ctrl_fp = str(read(OUT / 'controller/baseline.json').get('fingerprint') or '')
    if not ctrl_fp.startswith('eb5c9ab8'):
        raise RuntimeError(f'Frozen controller fingerprint mismatch: {ctrl_fp}')
    return out


def tag_for_row(row, attempt=1):
    sc_code = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd', 'nonblocking_box': 'n'}[row['scene']]
    stem = f"c6{10 + row['round']}{row['group'].lower()}{row['case']}{sc_code}{row['repeat']}"
    return stem + (f'retry{attempt - 1}' if attempt > 1 else '')


def check_no_orphan_sim_processes():
    out = subprocess.check_output(['ps', '-eo', 'pid,stat,args'], text=True)
    patterns = (
        'gzserver',
        'gzclient',
        'rosmaster',
        'roslaunch',
        'local_sparse_scp_planner_node',
        'vbc_deadline_waypoint',
        'f3b_rrt_bridge_node',
        'kmr_route_bridge_node',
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


def check_safety_stops():
    stops = [
        OUT / 'online_stop.json',
        OUT / 'contact_stop.json',
        OUT / 'SAFETY/stop.json',
        OUT / 'P2/safety_stop.json',
    ]
    active = [str(p) for p in stops if p.exists()]
    if active:
        raise RuntimeError('Safety stop is latched: ' + ', '.join(active))


# ---------------------------------------------------------------------------
# Task 1 & 2: Lock EtP v14 Qualification Rule + Enroll 4 P2 Cohorts
# ---------------------------------------------------------------------------


def make_p2_row(
    baseline,
    checks_sha,
    manifest_map,
    *,
    cohort,
    arm,
    block,
    group_name,
    rehearsal,
    index,
    p2_slot,
):
    fname, native = manifest_map[arm]
    world_path = Path(block['world'])
    if not world_path.is_file() or sha(world_path) != block['world_sha256']:
        raise RuntimeError(f'World missing or SHA mismatch for layout {block["layout"]}: {world_path}')
    if int(block['layout']) not in ALLOWED_DEV_LAYOUTS:
        raise RuntimeError(f'SEAL VIOLATION: layout {block["layout"]} is not in development set!')

    is_cand = arm in ABLATION_ARMS
    return dict(
        baseline,
        round=32,
        experiment_round=39,
        series='windows',
        stage='windows',
        kind='main',
        stack='F0L',
        model_payload_audit=False,
        window_sim_s=60,
        seed=SEED,
        case=block['case'],
        scene='baseline',
        repeat=1,
        formal_repeat=1,
        group=group_name,
        report_group=cohort,
        report_stack=arm,
        user_stack=arm,
        rehearsal=rehearsal,
        deployment_smoke=False,
        generated_scene_index=int(block['layout']),
        generated_world=str(world_path),
        generated_world_sha256=block['world_sha256'],
        generated_obstacles=block['obstacles'],
        generated_category=block['category'],
        generated_version='R39-development-only',
        GEN_C_passed=True,
        generated_manifest_sha256=checks_sha,
        native_record=fname,
        runtime_build_dir=str(Path(native['source_tree']).parent),
        planning_file_trace=True,
        known_map_diagnostic=False,
        source_scene=int(block['source_scene']),
        channel_intended_band=block.get('intended_band'),
        channel_actual_band=block.get('actual_band'),
        index=int(index),
        p2_slot=int(p2_slot),
        p2_layout_name=block['name'],
        q_goal_exceeds_native_limit=bool(block.get('q_goal_exceeds_native_limit', False)),
        f3b_guidance=False,
        p2_occupied_metric_qp=is_cand,
        p2_trust_region_fix=is_cand,
    )


def lock_etp_qual_rule(cat_path, cat_sha, etp_manifest_info):
    """Lock DR/etp_qual_rule.json BEFORE launching any EtP window (PLAN_r39.md P2)."""
    rule_path = OUT / 'DR/etp_qual_rule.json'
    if rule_path.is_file():
        doc = read(rule_path)
        if doc.get('native_manifest_sha256') != etp_manifest_info['sha256']:
            raise RuntimeError('Frozen DR/etp_qual_rule.json manifest SHA mismatch!')
        return rule_path, doc

    lc = read(OUT / 'LC/round39.json')
    if int(lc.get('formal', 0)) != 0:
        raise RuntimeError(f'EtP qualification rule must be locked at formal=0; found LC={lc}')
    starts_path = OUT / 'windows/starts.jsonl'
    if starts_path.is_file():
        for ln in starts_path.read_text(encoding='utf-8').splitlines():
            if ln.strip() and 'r39etq' in json.loads(ln).get('tag', ''):
                raise RuntimeError('EtP qualification rule must be locked BEFORE any EtP launch!')

    payload = dict(
        id='DR-R39-P2-ETP-RULE',
        round=39,
        stage='P2',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        locked_before_etp_launch=True,
        development_only=True,
        no_test_scenes_accessed=True,
        testlog_test_reads_at_lock=testlog_access_count(),
        lc_at_lock=lc,
        arm='EtP',
        build_name='EtP v14',
        cohort='ETP_QUAL',
        counting_class='nonformal',
        native_manifest=etp_manifest_info['filename'],
        native_manifest_sha256=etp_manifest_info['sha256'],
        dev_scene_catalog_file=str(cat_path),
        dev_scene_catalog_sha256=cat_sha,
        scenes=list(ETP_QUAL_SCENES),
        runs_per_scene=1,
        total_windows=len(ETP_QUAL_SCENES),
        window_pass_criteria=dict(
            arm_count_eq=1,
            record_qualified_eq=True,
            noleak_qualified_eq=True,
            noleak_allowlist=(
                'Round 34 documented EtP O3 allowlist: trace_vbc_deadline.* may read ONLY its bound '
                'CARE_ETP_WORLD file (recorded in registered_EtP_O3_world_reads); zero other forbidden '
                'scene/world/manifest/lattice reads permitted across all traced planning nodes.'
            ),
            contacts_eq=0,
            unknown_min_m_ge=0.005,
            real_object_min_m_ge=0.005,
            supervisor_backlog_p99_ms_le=200.0,
        ),
        qualification_threshold=dict(
            min_qualified_windows=ETP_QUAL_THRESHOLD,
            total_windows=len(ETP_QUAL_SCENES),
            if_met='INCLUDE_IN_TEST',
            if_not_met='EXCLUDE_APPENDIX_ONLY',
            rule_text=(
                'qualified_count >= 3 / 6 -> EtP v14 enters P4 test (INCLUDE_IN_TEST); '
                '< 3 / 6 -> EtP v14 excluded from P4 test, appendix only (EXCLUDE_APPENDIX_ONLY). '
                'Also record reached_count/6, arrival_sim_s, failure causes, and decision_wall explicitly.'
            ),
        ),
        decision_record=dict(
            choice=(
                'Lock the Round 39 EtP v14 qualification gate on the 6 simple development scenes '
                '(04, 16, 17, 20, 25, 36; 1 nonformal run each under frozen EtP v14 9fbc39e8...) '
                'with window pass iff arm_count==1, record_qualified==True, noleak_qualified==True '
                '(with R34 documented CARE_ETP_WORLD allowlist), contacts==0, unknown_min_m>=5mm, '
                'real_object_min_m>=5mm, and supervisor_backlog_p99_ms<=200ms; verdict INCLUDE_IN_TEST '
                'iff qualified_count >= 3/6 else EXCLUDE_APPENDIX_ONLY.'
            ),
            reason=(
                'PLAN_r39.md P2 requires pre-registering the exact EtP v14 6-scene qualification rule '
                'before launching any EtP qualification window, preserving Round 34 faithful EtP v14 '
                'execution and explicitly reporting reached_count/6 alongside qualified_count/6.'
            ),
            impact=(
                'Determines objectively whether frozen EtP v14 joins P4 formal test arms or is retained '
                'for appendix-only reporting, with SHA-256 locked prior to launch.'
            ),
        ),
        program_sha256=sha(Path(__file__)),
    )
    save(rule_path, payload)
    return rule_path, payload


def enroll_p2():
    assert_zero_test_reads()
    verify_protected_packages()
    manifests_meta = verify_frozen_manifests()

    # Load manifests and verify runtime assets
    manifest_map = {}
    for arm, info in manifests_meta.items():
        native = read(Path(info['file']))
        rbd = Path(native['source_tree']).parent
        if not (rbd / 'tree').is_dir() or not (rbd / 'native/local_sparse_scp_planner_node').is_file():
            raise RuntimeError(f'Missing runtime_build_dir assets for {arm}: {rbd}')
        if arm == 'EtP':
            cache = Path(native['EtP_native_cache'])
            if not (cache / 'oracle_cache/care_a1_5adbb19e41f9ddc4d481.so').is_file():
                raise RuntimeError(f'Missing prebuilt EtP v14 O3 .so in {cache}')
        elif arm == 'Cand-AV-O3S':
            cache = Path(native['av_o3s_native_cache'])
            if not (cache / 'oracle_cache/care_a1_5adbb19e41f9ddc4d481.so').is_file():
                raise RuntimeError(f'Missing prebuilt Cand-AV-O3S O3 .so in {cache}')
        manifest_map[arm] = (info['filename'], native)

    cat_path = R37 / 'P3/dev_scene_catalog.json'
    cat_sha = sha(cat_path)
    cat = read(cat_path)
    if cat.get('no_test_scenes_accessed') is not True:
        raise RuntimeError('Invalid dev_scene_catalog.json')
    simple_blocks = [w for w in cat['windows'] if w['bucket'] == 'simple_dev']
    if [int(w['layout']) for w in simple_blocks] != list(ETP_QUAL_SCENES):
        raise RuntimeError(f'Unexpected simple_dev layouts: {[w["layout"] for w in simple_blocks]}')
    scene04_block = next(w for w in simple_blocks if int(w['layout']) == 4)

    # 1. Lock DR/etp_qual_rule.json BEFORE enrolling / launching EtP
    rule_path, rule_doc = lock_etp_qual_rule(cat_path, cat_sha, manifests_meta['EtP'])
    rule_sha = sha(rule_path)

    baseline = read(STUDY / 'viscdf_round22/windows/preregistration.json')['rows'][9]
    checks_sha = sha(CHECKS)

    # 2. Build 3 ablation rehearsal cohorts (Scene 04)
    rh_specs = (
        ('CAND_AVR_RH', 'Cand-AV-R', 'r39cavr', 'R-Cand-AV-R', 'c642r39cavr019e1'),
        ('CAND_AVO3S_RH', 'Cand-AV-O3S', 'r39cavo', 'R-Cand-AV-O3S', 'c642r39cavo019e1'),
        ('CAND_AVG_RH', 'Cand-AV-G', 'r39cavg', 'R-Cand-AV-G', 'c642r39cavg019e1'),
    )
    prereg_info = {}
    all_tags = []
    for cohort, arm, grp, rh_label, expected_tag in rh_specs:
        row = make_p2_row(
            baseline,
            checks_sha,
            manifest_map,
            cohort=cohort,
            arm=arm,
            block=scene04_block,
            group_name=grp,
            rehearsal=rh_label,
            index=0,
            p2_slot=0,
        )
        tag = tag_for_row(row, 1)
        if tag != expected_tag:
            raise RuntimeError(f'Unexpected tag for {cohort}: {tag} != {expected_tag}')
        all_tags.append(tag)
        p = OUT / 'windows' / f'preregistration_{cohort}.json'
        freeze(
            p,
            dict(
                round=39,
                cohort=cohort,
                seed=SEED,
                dev_scene_catalog_file=str(cat_path),
                dev_scene_catalog_sha256=cat_sha,
                native_manifest=manifests_meta[arm]['filename'],
                native_manifest_sha256=manifests_meta[arm]['sha256'],
                formal_start_limit=FORMAL_LIMIT,
                non_motion_start_limit=NONFORMAL_LIMIT,
                no_test=True,
                rows=[row],
            ),
        )
        prereg_info[cohort] = dict(file=str(p), sha256=sha(p), tags=[tag], arm=arm)

    # 3. Build ETP_QUAL cohort (6 simple dev scenes, nonformal)
    etp_rows = []
    etp_tags = []
    for idx, blk in enumerate(simple_blocks):
        layout = int(blk['layout'])
        row = make_p2_row(
            baseline,
            checks_sha,
            manifest_map,
            cohort='ETP_QUAL',
            arm='EtP',
            block=blk,
            group_name=f'r39etq{layout:02d}',
            rehearsal='ETP-QUAL',
            index=idx,
            p2_slot=idx + 1,
        )
        tag = tag_for_row(row, 1)
        etp_rows.append(row)
        etp_tags.append(tag)
        all_tags.append(tag)

    if len(all_tags) != len(set(all_tags)) or len(etp_rows) != 6:
        raise RuntimeError(f'Duplicate or wrong count of P2 tags: {all_tags}')

    etp_p = OUT / 'windows/preregistration_ETP_QUAL.json'
    freeze(
        etp_p,
        dict(
            round=39,
            cohort='ETP_QUAL',
            seed=SEED,
            etp_qual_rule_file=str(rule_path),
            etp_qual_rule_sha256=rule_sha,
            dev_scene_catalog_file=str(cat_path),
            dev_scene_catalog_sha256=cat_sha,
            native_manifest=manifests_meta['EtP']['filename'],
            native_manifest_sha256=manifests_meta['EtP']['sha256'],
            formal_start_limit=FORMAL_LIMIT,
            non_motion_start_limit=NONFORMAL_LIMIT,
            no_test=True,
            rows=etp_rows,
        ),
    )
    prereg_info['ETP_QUAL'] = dict(file=str(etp_p), sha256=sha(etp_p), tags=etp_tags, arm='EtP')

    dr_enroll_path = OUT / 'DR/p2_qual_enrollment.json'
    dr_enroll = dict(
        id='DR-R39-P2-ENROLL',
        round=39,
        stage='P2',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        development_only=True,
        no_test_scenes_accessed=True,
        testlog_test_reads=testlog_access_count(),
        etp_qual_rule_file=str(rule_path),
        etp_qual_rule_sha256=rule_sha,
        arm_manifests=manifests_meta,
        preregistrations=prereg_info,
        total_nonformal_planned=len(all_tags),
        program_sha256=sha(Path(__file__)),
    )
    if dr_enroll_path.is_file():
        old = read(dr_enroll_path)
        if old.get('preregistrations') != prereg_info or old.get('etp_qual_rule_sha256') != rule_sha:
            raise RuntimeError('Frozen DR/p2_qual_enrollment.json differs from current enrollment!')
    else:
        save(dr_enroll_path, dr_enroll)

    print('R39_P2_ETP_RULE_SHA', rule_sha, rule_path, flush=True)
    for c, info in prereg_info.items():
        print(f'R39_P2_ENROLLED {c:14s} sha={info["sha256"][:16]} tags={info["tags"]}', flush=True)
    print('R39_P2_ENROLL_DR_SHA', sha(dr_enroll_path), flush=True)


def verify_p2_registration(cohort):
    from register_windows import registration_file

    dr_path = OUT / 'DR/p2_qual_enrollment.json'
    if not dr_path.is_file():
        raise RuntimeError(f'Missing P2 enrollment DR: {dr_path}')
    dr = read(dr_path)
    rule_path = OUT / 'DR/etp_qual_rule.json'
    if sha(rule_path) != dr['etp_qual_rule_sha256']:
        raise RuntimeError('DR/etp_qual_rule.json SHA mismatch!')
    reg_path = registration_file(cohort)
    if sha(reg_path) != dr['preregistrations'][cohort]['sha256']:
        raise RuntimeError(f'Registered Round 39 {cohort} preregistration SHA mismatch!')
    manifests_meta = verify_frozen_manifests()
    for arm, info in manifests_meta.items():
        if info['sha256'] != dr['arm_manifests'][arm]['sha256']:
            raise RuntimeError(f'Registered manifest SHA mismatch for {arm}')
    return dr


# ---------------------------------------------------------------------------
# Controls, Harness, NOLEAK, and Combined Qualify Helpers
# ---------------------------------------------------------------------------


def verify_arm_controls(arm, tag, record, ec):
    assert ec.get('CARE_AV_SCOPE_VERSION') == '2', f'{arm}: scope version != 2'
    assert ec.get('CARE_AV_NO_VIEW_SEARCH') == 'false', f'{arm}: no_view_search unexpectedly enabled'
    assert ec.get('CARE_AV_ANALYTIC_SCORE') == 'false', f'{arm}: analytic_score unexpectedly enabled'
    assert ec.get('CARE_BRAKE_AWARE_SIGNOFF') == 'false', f'{arm}: brake signoff active'
    assert ec.get('CARE_BRAKE_AWARE_MONITOR') == 'false', f'{arm}: brake monitor active'
    assert ec.get('CARE_STOP_OUTPUT_LATCH') == 'false', f'{arm}: stop latch active'
    assert ec.get('CARE_REALTIME_GLOBAL_STOP') == 'false', f'{arm}: realtime global stop active'
    assert ec.get('CARE_F3B_GUIDANCE_ENABLED') == 'false', f'{arm}: F3b guidance unexpectedly enabled'
    assert 'CARE_F3B_TRACE_FILE' not in ec, f'{arm}: leaked CARE_F3B_TRACE_FILE'
    assert ROS_DIST_PACKAGES in record['environment'].get('PYTHONPATH', ''), f'{arm}: missing ROS pythonpath'

    if arm == 'Cand-AV-R':
        assert ec.get('CARE_P2_OCCUPIED_METRIC_QP') == 'true', 'Cand-AV-R: P2 QP disabled'
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'true', 'Cand-AV-R: random view disabled'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'false', 'Cand-AV-R: geom guidance enabled'
        assert ec.get('CARE_AV_O3S_ENABLED') == 'false', 'Cand-AV-R: O3S enabled'
        assert ec.get('CARE_ETP_BASELINE') == 'false', 'Cand-AV-R: EtP enabled'
        assert 'CARE_AV_O3S_K' not in ec, 'Cand-AV-R: leaked CARE_AV_O3S_K'
        assert 'CARE_ETP_NATIVE_CACHE' not in ec, 'Cand-AV-R: leaked CARE_ETP_NATIVE_CACHE'
        assert 'OMP_NUM_THREADS' not in ec, 'Cand-AV-R: unexpected OMP_NUM_THREADS'
    elif arm == 'Cand-AV-O3S':
        assert ec.get('CARE_P2_OCCUPIED_METRIC_QP') == 'true', 'Cand-AV-O3S: P2 QP disabled'
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'true', 'Cand-AV-O3S: random view disabled'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'false', 'Cand-AV-O3S: geom guidance enabled'
        assert ec.get('CARE_AV_O3S_ENABLED') == 'true', 'Cand-AV-O3S: O3S disabled'
        assert ec.get('CARE_AV_O3S_K') == '4', f'Cand-AV-O3S: CARE_AV_O3S_K={ec.get("CARE_AV_O3S_K")} != 4'
        assert ec.get('OMP_NUM_THREADS') == '1', f'Cand-AV-O3S: OMP_NUM_THREADS={ec.get("OMP_NUM_THREADS")} != 1'
        assert ec.get('CARE_ETP_BASELINE') == 'false', 'Cand-AV-O3S: EtP enabled'
        cache = Path(ec['CARE_ETP_NATIVE_CACHE'])
        assert cache == RT39 / 'Cand-AV-O3S/native_geometry', f'Cand-AV-O3S: bad cache {cache}'
        assert (cache / 'oracle_cache/care_a1_5adbb19e41f9ddc4d481.so').is_file()
    elif arm == 'Cand-AV-G':
        assert ec.get('CARE_P2_OCCUPIED_METRIC_QP') == 'true', 'Cand-AV-G: P2 QP disabled'
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'false', 'Cand-AV-G: random view enabled'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'true', 'Cand-AV-G: geom guidance disabled'
        assert ec.get('CARE_AV_O3S_ENABLED') == 'false', 'Cand-AV-G: O3S enabled'
        assert ec.get('CARE_ETP_BASELINE') == 'false', 'Cand-AV-G: EtP enabled'
        assert 'CARE_AV_O3S_K' not in ec, 'Cand-AV-G: leaked CARE_AV_O3S_K'
        assert 'CARE_ETP_NATIVE_CACHE' not in ec, 'Cand-AV-G: leaked CARE_ETP_NATIVE_CACHE'
        assert 'OMP_NUM_THREADS' not in ec, 'Cand-AV-G: unexpected OMP_NUM_THREADS'
    elif arm == 'EtP':
        assert ec.get('CARE_P2_OCCUPIED_METRIC_QP') == 'false', 'EtP: P2 QP unexpectedly enabled'
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'true', 'EtP: random view compatibility flag off'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'true', 'EtP: geom guidance compatibility flag off'
        assert ec.get('CARE_AV_O3S_ENABLED') == 'false', 'EtP: O3S unexpectedly enabled'
        assert ec.get('CARE_ETP_BASELINE') == 'true', 'EtP: CARE_ETP_BASELINE disabled'
        assert 'CARE_AV_O3S_K' not in ec, 'EtP: leaked CARE_AV_O3S_K'
        cache = Path(ec['CARE_ETP_NATIVE_CACHE'])
        assert cache == RT34 / 'EtP14/native_geometry', f'EtP: unexpected cache {cache}'
        assert (cache / 'oracle_cache/care_a1_5adbb19e41f9ddc4d481.so').is_file()
        ew = Path(ec['CARE_ETP_WORLD'])
        assert ew.is_file() and ew.name == 'round25_baseline.world', f'EtP: bad CARE_ETP_WORLD {ew}'
    else:
        raise RuntimeError(f'Unknown Round 39 P2 arm: {arm}')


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
        ],
        OUT=OUT,
    )


def review_noleak_r39(tag, arm, armed=False, base_review=None):
    if base_review is None:
        import file_probe29
        base_review = file_probe29.review

    base = base_review(tag, armed)
    folder = OUT / 'windows' / tag
    controls = read(folder / 'effective_controls.json')
    allowed = controls.get('CARE_ETP_WORLD') if arm == 'EtP' else None

    allowed_reads = []
    disallowed = []
    for item in base.get('forbidden', []):
        actor = Path(item['trace']).name
        if allowed and item['path'] == allowed and actor.startswith('trace_vbc_deadline.'):
            allowed_reads.append(item)
        else:
            disallowed.append(item)

    extra_forbidden = [
        dict(trace=r['file'], path=p, reason='forbidden_round39_manifest_or_lattice')
        for r in base['trace_files']
        for p in r['queried_paths']
        if Path(p).name in EXTRA_FORBIDDEN_NAMES
    ]
    base['registered_EtP_O3_world_reads'] = allowed_reads
    base['forbidden'] = disallowed + extra_forbidden

    actors = base.get('traced_actors', [])
    bridge_traced = any('f3b_rrt_bridge_node.py' in a.get('cmdline', '') for a in actors)
    bridge_trace_files = [
        Path(r['file']).name
        for r in base['trace_files']
        if Path(r['file']).name.startswith('trace_receding_horizon_f3b_rrt_bridge.')
    ]
    bridge_ok = (not bridge_traced) and (not bridge_trace_files)
    base['f3b_bridge_required'] = False
    base['f3b_bridge_traced'] = bridge_traced
    base['f3b_bridge_trace_files'] = bridge_trace_files

    base['qualified'] = (
        bool(base['trace_files'])
        and base['mandatory_native_and_waypoint_traced']
        and bridge_ok
        and base['readiness_passed']
        and bool(base['actual_guard_checks'])
        and all(r['passed'] for r in base['actual_guard_checks'])
        and not base['forbidden']
        and (not armed or read(folder / 'launch_classification.json')['arm_count'] == 1)
    )
    if armed:
        if arm == 'EtP':
            base['scope'] = (
                'Armed Round 39 EtP v14 planning-node file/exec traces. Native planner may not read scene '
                'geometry or preregistration/lattice files. External EtP O3 score (trace_vbc_deadline.*) '
                'may read ONLY its bound development world (CARE_ETP_WORLD), matching Round 34.'
            )
        else:
            base['scope'] = (
                f'Armed Round 39 P2 ({arm}) planning-node file/exec traces. '
                'Zero scene/world/manifest/lattice reads permitted across all planning nodes.'
            )
        save(folder / 'NOLEAK.json', base)
    return base


def p2_inherited_runner(m, row, tag):
    import file_probe29

    orig_review = file_probe29.review
    module = m.inherited_runner(row, tag)
    arm = row['user_stack']

    def wrapped_review(traced_tag, armed=False):
        if traced_tag != tag:
            raise RuntimeError('Trace result belongs to a different window')
        return review_noleak_r39(traced_tag, arm=arm, armed=armed, base_review=orig_review)

    file_probe29.review = wrapped_review
    return module


def enable_r39_qualify_helpers():
    """Enable BOTH ProducerHistory (for AV-R/AV-O3S/Cand-AV-R/Cand-AV-O3S) and
    PersistentObligationFilterHistory (for all modes) in one atomic qualify_records adaptation,
    plus allow ETP-QUAL to skip mandatory motion (same as R-EtP in finalize_window).
    """
    from avr_provenance35 import ProducerHistory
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

    import finalize_window

    def r39_rehearsal_motion_required(row):
        diagnostic = (
            row.get('report_group') == 'DIAG'
            and row.get('user_stack') == 'F0L-diag'
            and row.get('rehearsal') in ('DIAG', 'DIAG_EQ')
        )
        return not diagnostic and row.get('rehearsal') not in ('R-EtP', 'ETP-QUAL')

    finalize_window.rehearsal_motion_required = r39_rehearsal_motion_required

    # Round 39 P0 retired R22 raw native_original.zip streams; fall back to immutable R38
    # recording_off_historical summary when R22 archives are absent (DR-R39-P2-SR1).
    import rehearsal_qualification
    orig_cycles = rehearsal_qualification.cycles
    r38_cycles_ref = R38 / 'RH/c642r38f3aprh019e1_cycles.json'

    def r39_cycles(tag):
        from runtime_common import OLD, WINDOWS
        if all((OLD / 'windows' / oldtag / 'native_original.zip').is_file() for oldtag in WINDOWS):
            return orig_cycles(tag)
        folder = OUT / 'windows' / tag
        clock = json.loads((OUT / 'windows/timing' / tag / 'task_clock.json').read_text())
        lo = clock['arm_clock_ns']
        hi = lo + 60_000_000_000
        parts = [np.fromfile(str(f), rehearsal_qualification.WIRE) for f in (folder / 'command_audit').glob('commands_*.bin')]
        rows = np.concatenate(parts)
        rows = rows[(rows['sim'] >= lo) & (rows['sim'] <= hi)]
        rec_on = {
            name: rehearsal_qualification.percentile(
                (rows[rows['stage'] == stage]['end'].astype(np.int64) - rows[rows['stage'] == stage]['begin'].astype(np.int64)) / 1000.0
            )
            for name, stage in [('tracker', 12), ('limiter', 13)]
        }
        raw = Path(json.loads((folder / 'result.json').read_text())['raw_run_directory'])
        with (raw / 'candidate_vbc_summary.csv').open() as f:
            data = list(csv.DictReader(f))
        rec_on['signoff'] = rehearsal_qualification.percentile(rehearsal_qualification.evaluation_us(data))
        ref_doc = read(r38_cycles_ref)
        historical = ref_doc['recording_off_historical']
        if [h['tag'] for h in historical] != list(WINDOWS):
            raise RuntimeError('Frozen R38 historical cycles reference tags do not match WINDOWS')
        out_doc = dict(
            tag=tag,
            recording_on=rec_on,
            recording_off_historical=historical,
            historical_reference_file=str(r38_cycles_ref),
            historical_reference_sha256=sha(r38_cycles_ref),
            historical_note='R22 native_original.zip streams retired in R39 P0 cleanup; immutable historical values carried verbatim from frozen R38 RH cycles receipt (DR-R39-P2-SR1).',
            definition='Complete callback/evaluation wall interval; end-record write itself excluded. Never substitute publication-only timing.',
        )
        save(OUT / 'RH' / f'{tag}_cycles.json', out_doc)
        return out_doc

    rehearsal_qualification.cycles = r39_cycles


# ---------------------------------------------------------------------------
# Trigger & Qualification Auditing
# ---------------------------------------------------------------------------


def p2_trigger_check(arm, folder, row, result, raw, private_dir, real_safety):
    from query_role_counts import counts as query_counts
    from window_metrics35 import random_trigger
    from avo3s_rehearsal36 import trigger_o3s

    folder = Path(folder)
    arm_ns = int(result['clock']['arm_clock_ns'])
    cutoff_ns = int(result['clock']['cutoff_ros_ns'])
    qual = read(folder / 'record_qualification.json')
    noleak = read(folder / 'NOLEAK.json')
    roles = query_counts(folder, arm_ns, cutoff_ns)
    hb = supervisor_backlog_stats(folder, arm_ns, cutoff_ns)
    rej = final_rejection_repeat_stats(raw, arm_ns, cutoff_ns)

    backlog_ok = hb['supervisor_backlog_p99_ms'] is not None and hb['supervisor_backlog_p99_ms'] <= 200.0
    contacts = int(real_safety.get('contacts') if real_safety.get('contacts') is not None else -1)
    unk_min = real_safety.get('unknown_min_m')
    real_min = real_safety.get('minimum_m')
    safety_ok = (
        contacts == 0
        and unk_min is not None and float(unk_min) >= 0.005
        and real_min is not None and float(real_min) >= 0.005
    )

    if arm in ABLATION_ARMS:
        p2_cpp = p2_cpp_trigger_metrics(folder.name, private_dir, raw_run_dir=raw, arm_ns=arm_ns, cutoff_ns=cutoff_ns)
        p2_ok = p2_cpp['p2_f3a_active_count'] >= 1 and p2_cpp['p2_occ_metric_qp_count'] > 0
        common_ok = bool(qual.get('qualified') and noleak.get('qualified') and safety_ok and backlog_ok and p2_ok)

        if arm == 'Cand-AV-R':
            rt = random_trigger(folder, arm_ns)
            sel_q = int(roles.get('selection_VisCDF_queries', -1))
            guid_q = int(roles.get('guidance_VisCDF_queries', 0))
            passed = bool(common_ok and rt['candidate_poses'] > 0 and sel_q == 0 and guid_q > 0)
            return dict(
                kind="P2 Cand-AV-R (F3a' P2 QP + uniform random viewpoint selection + V1 guidance)",
                passed=passed,
                record_qualified=bool(qual.get('qualified')),
                noleak_qualified=bool(noleak.get('qualified')),
                safety_ok=safety_ok,
                backlog_ok=backlog_ok,
                roles=roles,
                random_sampling=rt,
                candidate_poses=int(rt['candidate_poses']),
                decision_count=int(rt.get('decisions', rt.get('decision_count', 0))),
                p2_cpp=p2_cpp,
                backlog=hb,
                rejection_stats=rej,
            )

        if arm == 'Cand-AV-O3S':
            t_o3s = trigger_o3s(folder, arm_ns, cutoff_ns)
            sel_q = int(roles.get('selection_VisCDF_queries', -1))
            guid_q = int(roles.get('guidance_VisCDF_queries', 0))
            passed = bool(
                common_ok
                and t_o3s['candidate_poses'] > 0
                and t_o3s['o3_calls'] > 0
                and t_o3s['max_map_msgs_received'] > 0
                and sel_q == 0
                and guid_q > 0
            )
            return dict(
                kind="P2 Cand-AV-O3S (F3a' P2 QP + O3S K=4 raycast scoring + V1 guidance)",
                passed=passed,
                record_qualified=bool(qual.get('qualified')),
                noleak_qualified=bool(noleak.get('qualified')),
                safety_ok=safety_ok,
                backlog_ok=backlog_ok,
                roles=roles,
                o3s=t_o3s,
                candidate_poses=int(t_o3s['candidate_poses']),
                decision_count=int(t_o3s['decision_count']),
                o3_calls=int(t_o3s['o3_calls']),
                max_map_msgs_received=int(t_o3s['max_map_msgs_received']),
                p2_cpp=p2_cpp,
                backlog=hb,
                rejection_stats=rej,
            )

        if arm == 'Cand-AV-G':
            legacy_rows = [
                r
                for p in sorted((folder / 'viscdf_audit').glob('guidance_scope_*.jsonl'))
                for r in lines(p)
                if r.get('kind') == 'legacy_frontier'
                and r.get('ros_ns') is not None
                and arm_ns <= int(r['ros_ns']) <= cutoff_ns
            ]
            sel_q = int(roles.get('selection_VisCDF_queries', 0))
            guid_q = int(roles.get('guidance_VisCDF_queries', -1))
            passed = bool(common_ok and sel_q > 0 and guid_q == 0 and len(legacy_rows) > 0)
            return dict(
                kind="P2 Cand-AV-G (F3a' P2 QP + V1 viewpoint selection + geometric/legacy frontier guidance)",
                passed=passed,
                record_qualified=bool(qual.get('qualified')),
                noleak_qualified=bool(noleak.get('qualified')),
                safety_ok=safety_ok,
                backlog_ok=backlog_ok,
                roles=roles,
                legacy_frontier_count=len(legacy_rows),
                p2_cpp=p2_cpp,
                backlog=hb,
                rejection_stats=rej,
            )

    if arm == 'EtP':
        prog_path = folder / 'viscdf_audit/etp_progress.jsonl'
        gain_batches = 0
        if prog_path.is_file():
            gain_batches = sum(
                1 for r in lines(prog_path) if r.get('kind') == 'gain_batch_completed'
            )
        etp_rec_path = folder / 'EtP_record_qualification.json'
        etp_rec = read(etp_rec_path) if etp_rec_path.is_file() else {}
        fail_reasons = []
        if not qual.get('qualified'):
            fail_reasons.append(f"record_qualified=False: {qual.get('errors')}")
        if not noleak.get('qualified'):
            fail_reasons.append(f"noleak_qualified=False: forbidden={len(noleak.get('forbidden', []))}")
        if contacts != 0:
            fail_reasons.append(f'contacts={contacts}')
        if unk_min is None or float(unk_min) < 0.005:
            fail_reasons.append(f'unknown_min_m={unk_min}')
        if real_min is None or float(real_min) < 0.005:
            fail_reasons.append(f'real_object_min_m={real_min}')
        if not backlog_ok:
            fail_reasons.append(f"backlog_p99_ms={hb['supervisor_backlog_p99_ms']}")

        window_qualified = len(fail_reasons) == 0
        return dict(
            kind='P2 EtP v14 6-scene simple-dev qualification window',
            passed=window_qualified,
            etp_window_qualified=window_qualified,
            etp_window_failure_reasons=fail_reasons,
            gain_batch_completed_count=int(gain_batches),
            record_qualified=bool(qual.get('qualified')),
            record_errors=list(qual.get('errors') or []),
            etp_record_qualified=etp_rec.get('qualified'),
            etp_decisions_started=etp_rec.get('decisions_started'),
            etp_completed_results=etp_rec.get('completed_results'),
            etp_complete_exploration_decisions=etp_rec.get('complete_exploration_decisions'),
            noleak_qualified=bool(noleak.get('qualified')),
            registered_EtP_O3_world_reads_count=len(noleak.get('registered_EtP_O3_world_reads') or []),
            safety_ok=safety_ok,
            backlog_ok=backlog_ok,
            roles=roles,
            backlog=hb,
            rejection_stats=rej,
        )

    raise RuntimeError(f'Unknown Round 39 P2 arm: {arm}')


def p2_extra_fields(folder, row, result, raw, activated):
    from window_metrics35 import first_ten, seeing

    folder = Path(folder)
    arm_ns = int(result['clock']['arm_clock_ns'])
    d4 = read(OUT / 'VisCDF_online' / folder.name / 'D4.json')
    qual = read(folder / 'record_qualification.json')
    noleak_path = folder / 'NOLEAK.json'
    noleak_doc = read(noleak_path) if noleak_path.is_file() else {}
    hb = activated['backlog']
    return dict(
        round=39,
        cohort=row.get('report_group'),
        p2_slot=row.get('p2_slot'),
        p2_layout_name=row.get('p2_layout_name'),
        layout=row.get('generated_scene_index'),
        arm=row.get('user_stack'),
        rehearsal=row.get('rehearsal'),
        selected_sensor_3s=seeing(d4),
        near_static_before_success_s=result.get('near_static_before_success_s'),
        longest_stagnation_before_success_s=result.get('longest_stagnation_before_success_s'),
        waiting_count=result.get('waiting_count'),
        final_distance_cm=result.get('final_distance_cm'),
        rtf_median=result.get('RTF_median'),
        rtf_min=result.get('RTF_min'),
        host_max_census_gap_s=(result.get('HOST') or {}).get('max_census_gap_s'),
        viscdf_roles=activated['roles'],
        record_qualified=bool(qual.get('qualified')),
        record_errors=list(qual.get('errors') or []),
        noleak_qualified=bool(noleak_doc.get('qualified')),
        registered_EtP_O3_world_reads_count=len(noleak_doc.get('registered_EtP_O3_world_reads') or []),
        p2_cpp=activated.get('p2_cpp'),
        rejection_stats=activated.get('rejection_stats'),
        trigger_passed=bool(activated.get('passed')),
        trigger=activated,
        first_10_s=first_ten(
            (Path(raw) / 'local_planner_summary.csv').read_bytes(),
            (Path(raw) / 'candidate_vbc_summary.csv').read_bytes(),
            arm_ns,
        ),
        **hb,
    )


def retain_p2(tag, audit):
    retention = adapted(
        'window_retention',
        [("tag.startswith('c642r34')", "tag.startswith('c642r39')")],
        OUT=OUT,
        TMP=TMP,
    )
    retention.process(tag, audit, round_number=39, retire_private=True)


def postprocess(tag):
    """Postprocess, audit, qualify, and retain a completed Round 39 P2 window."""
    ensure_namespace()
    ensure_ros_pythonpath()
    enable_r39_qualify_helpers()

    import finalize_window
    from attribution29 import inspect as inspect_progress
    from cube_inputs32 import source_world
    from cube_measure32 import intersections
    from finalize34 import physical_safety as r34_physical_safety
    from physical_clearance import PHYSICS
    from window_score import native_grids

    # Ensure finalize34.OUT points to R39 OUT
    import finalize34
    finalize34.OUT = OUT
    finalize34.TMP = TMP

    folder = OUT / 'windows' / tag
    prepared = read(folder / 'prepared.json')
    r = read(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']))['rows'][prepared['index']]
    arm = r['user_stack']
    cohort = r['report_group']
    is_etp_qual = cohort == 'ETP_QUAL'

    # 1. Physical real-object clearance safety check (hard stop < 5 mm)
    try:
        real = r34_physical_safety(tag)
    except Exception as exc:
        if (OUT / 'SAFETY/stop.json').exists() or (OUT / 'contact_stop.json').exists():
            save(
                OUT / 'P2/safety_stop.json',
                dict(tag=tag, arm=arm, wall_ns=time.time_ns(), beijing_time=beijing_now(), error=repr(exc)),
            )
        raise

    # 2. Check for EtP diagnostic_abort BEFORE calling finalize_window.run(), because any EtP
    #    window with diagnostic_abort.json is unconditionally record_qualified=False (etp_records.py)
    #    and terminates producers early, which would otherwise cause window_score.py to fail with
    #    Incomplete1ms or producer_proof=False (writing a false online_stop.json despite 0 contacts
    #    and >= 5 mm clearances). Full safety hard stops are still enforced strictly here.
    finalize_error = None
    diag_abort_path = folder / 'diagnostic_abort.json'
    if is_etp_qual and diag_abort_path.is_file():
        diag_abort = read(diag_abort_path)
        native_run = read(Path(prepared['folder']) / 'baseline/runs' / f'{tag}.json')
        nres = native_run.get('result') or {}
        cg = nres.get('contact_guard') or {}
        existing_res = read(folder / 'result.json') if (folder / 'result.json').is_file() else {}
        contacts_n = (
            len(nres.get('contact_events') or [])
            + int(cg.get('nonempty_messages') or 0)
            + int(existing_res.get('moving_contact_frames') or 0)
        )
        if contacts_n > 0 or cg.get('tripped') is True or (OUT / 'online_stop.json').exists():
            stop_doc = dict(
                tag=tag,
                arm=arm,
                wall_ns=time.time_ns(),
                beijing_time=beijing_now(),
                reason='etp_aborted_window_contact_or_stop',
                contacts=contacts_n,
                contact_guard=cg,
            )
            save(OUT / 'SAFETY/stop.json', stop_doc)
            save(OUT / 'P2/safety_stop.json', stop_doc)
            raise RuntimeError(f'SAFETY HARD STOP on aborted EtP window {tag}: {stop_doc}')

        tclock = read(OUT / 'windows/timing' / tag / 'task_clock.json')
        arm_ns = int(tclock['arm_clock_ns'])
        hb_path = folder / 'supervisor_heartbeat.jsonl'
        hb_rows = [
            h for h in lines(hb_path)
            if h.get('ready') and int(h['simulation_ns']) >= arm_ns
        ] if hb_path.is_file() else []
        dmins = [float(h['d_min_m']) for h in hb_rows if h.get('d_min_m') is not None]
        if existing_res.get('d_min_m') is not None:
            dmins.append(float(existing_res['d_min_m']))
        unk_min_m = min(dmins) if dmins else None
        bks = [float(h['backlog_sim_s']) * 1000.0 for h in hb_rows if h.get('backlog_sim_s') is not None]
        hb_stats = dict(
            supervisor_samples=len(bks),
            supervisor_backlog_p99_ms=float(np.percentile(bks, 99)) if bks else None,
            supervisor_backlog_max_ms=float(max(bks)) if bks else None,
        )
        if unk_min_m is None or unk_min_m < 0.005 or real['minimum_m'] < 0.005:
            stop_doc = dict(
                tag=tag,
                arm=arm,
                wall_ns=time.time_ns(),
                beijing_time=beijing_now(),
                reason='etp_aborted_window_clearance_violation',
                unknown_min_m=unk_min_m,
                real_object_min_m=real['minimum_m'],
            )
            save(OUT / 'SAFETY/stop.json', stop_doc)
            save(OUT / 'P2/safety_stop.json', stop_doc)
            raise RuntimeError(f'SAFETY HARD STOP on aborted EtP window {tag}: {stop_doc}')

        real.update(
            unknown_min_m=unk_min_m,
            contacts=0,
            continuations=int(existing_res.get('original_continuations') or 0),
            executed_interval_only=True,
            elapsed_sim_s=float(tclock.get('elapsed_sim_s') or 0.0),
        )
        save(OUT / 'SAFETY' / f'{tag}.json', real)

        # Preserve accurate reached / arrival_sim_s (e.g. if goal was reached before late EtP abort)
        rt_dir = Path(prepared['folder']) / 'baseline/fixed/runtime'
        case_sum_path = rt_dir / 'outputs/phase_e_r1_mainline_30' / f'live_{tag}' / 'case_summaries' / f'phase_e_goal_{r["case"]}.json'
        case_sum = read(case_sum_path) if case_sum_path.is_file() else {}
        reached_val = bool(
            existing_res.get('reached')
            if 'reached' in existing_res
            else (case_sum.get('task_success') if 'task_success' in case_sum else nres.get('task_success', False))
        )
        arr_val = (
            existing_res.get('arrival_sim_s')
            if 'arrival_sim_s' in existing_res
            else case_sum.get('time_to_success_s')
        )

        noleak_path = folder / 'NOLEAK.json'
        noleak_doc = read(noleak_path) if noleak_path.is_file() else {}
        prog_path = folder / 'viscdf_audit/etp_progress.jsonl'
        gain_batches = sum(1 for x in lines(prog_path) if x.get('kind') == 'gain_batch_completed') if prog_path.is_file() else 0
        err_msg = f"EtP diagnostic_abort: {diag_abort.get('reason')} ({diag_abort.get('error')}); elapsed_sim_s={tclock.get('elapsed_sim_s')}s < 60s"
        fail_reasons = [
            f'record_qualified=False: {err_msg}',
            'EtP interval diagnostically aborted before 60s window boundary',
        ]
        if not noleak_doc.get('qualified'):
            fail_reasons.append(f"noleak_qualified=False: forbidden={len(noleak_doc.get('forbidden', []))}")
        if hb_stats['supervisor_backlog_p99_ms'] is None or hb_stats['supervisor_backlog_p99_ms'] > 200.0:
            fail_reasons.append(f"backlog_p99_ms={hb_stats['supervisor_backlog_p99_ms']}")

        activated = dict(
            kind='P2 EtP v14 6-scene simple-dev qualification window',
            passed=False,
            etp_window_qualified=False,
            etp_window_failure_reasons=fail_reasons,
            diagnostic_abort=diag_abort,
            gain_batch_completed_count=int(gain_batches),
            record_qualified=False,
            record_errors=[err_msg],
            noleak_qualified=bool(noleak_doc.get('qualified')),
            registered_EtP_O3_world_reads_count=len(noleak_doc.get('registered_EtP_O3_world_reads') or []),
            safety_ok=True,
            backlog_ok=bool(hb_stats['supervisor_backlog_p99_ms'] is not None and hb_stats['supervisor_backlog_p99_ms'] <= 200.0),
            roles={},
            backlog=hb_stats,
        )
        save(
            OUT / 'failure_causes' / f'{tag}.json',
            dict(
                tag=tag,
                checked=True,
                facility_failure=False,
                primary_name='EtP actor exception (diagnostic_abort)',
                valid_result_is_final=True,
                diagnostic_abort=diag_abort,
                reached_before_abort=reached_val,
                arrival_sim_s_before_abort=arr_val,
            ),
        )
        summary = dict(
            tag=tag,
            round=39,
            cohort=cohort,
            p2_slot=r.get('p2_slot'),
            p2_layout_name=r.get('p2_layout_name'),
            layout=r.get('generated_scene_index'),
            arm=arm,
            user_stack=arm,
            scene_idx=r['generated_scene_index'],
            source_scene=r['source_scene'],
            rehearsal=r.get('rehearsal'),
            reached=reached_val,
            arrival_sim_s=arr_val,
            elapsed_sim_s=float(tclock.get('elapsed_sim_s') or 0.0),
            failure=f"EtP_actor_exception: {diag_abort.get('error')}",
            diagnostic_abort=diag_abort,
            finalize_error=err_msg,
            physical_safety=real,
            record_qualified=False,
            record_errors=[err_msg],
            noleak_qualified=bool(noleak_doc.get('qualified')),
            registered_EtP_O3_world_reads_count=len(noleak_doc.get('registered_EtP_O3_world_reads') or []),
            trigger_passed=False,
            trigger=activated,
            **hb_stats,
        )
        audit = OUT / 'decision_audit' / tag
        audit.mkdir(parents=True, exist_ok=True)
        save(OUT / 'RESULTS' / f'{tag}.json', summary)
        save(OUT / 'TRIGGER' / f'{tag}.json', activated)
        save(audit / 'p2_trigger_audit.json', activated)
        if noleak_doc:
            save(audit / 'no_leak.json', noleak_doc)
        save(
            OUT / 'DK/window_retention' / f'{tag}.json',
            dict(
                tag=tag,
                kept_originals=True,
                reasons=['unqualified_recording_or_window', 'etp_diagnostic_abort_incomplete_window'],
                diagnostic_abort=diag_abort,
                status='kept_originals_unqualified_etp_abort',
            ),
        )
        print(
            'R39_P2_SCORED_ETP_ABORT',
            arm,
            tag,
            f'reached={reached_val}',
            f'arr={arr_val}',
            f'elapsed_sim_s={tclock.get("elapsed_sim_s")}',
            f'real_min={real["minimum_m"]:.4f}',
            f'unk_min={unk_min_m:.4f}',
            f'error={diag_abort.get("error")}',
            flush=True,
        )
        return

    try:
        result = finalize_window.run(tag, closed_review=True)
    except Exception as exc:
        if is_etp_qual and 'LOG qualification failed' in str(exc) and (folder / 'result.json').is_file():
            result = read(folder / 'result.json')
            if not result.get('valid') or not result.get('safety_pass') or (OUT / 'online_stop.json').exists():
                raise
            finalize_error = str(exc)
            print(f'R39_ETP_QUAL_LOG_FAIL_CAPTURED {tag}: {finalize_error}', flush=True)
        else:
            if (OUT / 'SAFETY/stop.json').exists() or (OUT / 'contact_stop.json').exists():
                save(
                    OUT / 'P2/safety_stop.json',
                    dict(tag=tag, arm=arm, wall_ns=time.time_ns(), beijing_time=beijing_now(), error=repr(exc)),
                )
            raise

    active = read(folder / 'prepared.json')
    raw = Path(result['raw_run_directory'])

    # 3. Simulation safety hard stop (unknown_min < 5 mm or contacts > 0)
    if (result['d_min_m'] is not None and result['d_min_m'] < 0.005) or result['moving_contact_frames']:
        stop_doc = dict(
            tag=tag,
            arm=arm,
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
            reason='simulation_safety_endpoint',
            d_min_m=result['d_min_m'],
            moving_contact_frames=result['moving_contact_frames'],
        )
        save(OUT / 'SAFETY/stop.json', stop_doc)
        save(OUT / 'P2/safety_stop.json', stop_doc)
        raise RuntimeError(f'Simulation safety event on {tag}: {stop_doc}')

    world = source_world(OUT, tag)
    box_ids = np.array(
        sorted({x['cell'] for x in intersections(world) if x['name'] != 'physical_ground'}),
        dtype=int,
    )
    seen = np.zeros(len(box_ids), bool)
    clock = result['clock']
    for stamp, _, state, _ in native_grids(raw / 'geometry_observations.bag'):
        if clock['arm_clock_ns'] <= stamp <= clock['cutoff_ros_ns']:
            seen |= state[box_ids] == 1
    real.update(
        free_cells_intersecting_box=int(seen.sum()),
        unknown_min_m=result['d_min_m'],
        contacts=result['moving_contact_frames'],
        continuations=result['original_continuations'],
    )
    save(OUT / 'SAFETY' / f'{tag}.json', real)

    # 4. Progress & failure cause attribution
    progression = inspect_progress(tag)
    physics = np.memmap(folder / 'physics.bin', mode='r', dtype=PHYSICS)
    selected = physics[(physics['ns'] >= clock['arm_clock_ns']) & (physics['ns'] <= clock['cutoff_ros_ns'])]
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
            dict(
                tag=tag,
                checked=True,
                facility_failure=False,
                primary_name=classification,
                valid_result_is_final=True,
                evidence=progression,
            ),
        )

    summary = dict(
        tag=tag,
        user_stack=arm,
        scene_idx=r['generated_scene_index'],
        source_scene=r['source_scene'],
        actual_band=r.get('channel_actual_band'),
        reached=result['reached'],
        arrival_sim_s=result['arrival_sim_s'],
        min_goal_distance_cm=progression['best_error_cm'],
        last_progress_s=progression['last_progress_1mm_s'],
        last_hold_type=native_event,
        first_motion_s=first_motion,
        observations=result['observation_count'],
        failure=classification,
        physical_safety=real,
        finalize_error=finalize_error,
    )

    if arm == 'EtP':
        import etp_metrics29
        etp_metrics29.OUT = OUT
        if (folder / 'viscdf_audit/etp_progress.jsonl').is_file() and (folder / 'viscdf_audit/etp_decisions.jsonl').is_file():
            etp = etp_metrics29.run(tag)
            summary['decision_wall'] = etp['full_exploration_decision_wall']
            summary['all_completed_decision_wall'] = etp['all_completed_decision_wall']
            summary['etp_full_exploration_count'] = etp['full_exploration_count']
            summary['etp_timeout_count'] = etp['timeout_count']
            summary['etp_completed_admissions'] = etp['completed_admissions']

    audit = OUT / 'decision_audit' / tag
    audit.mkdir(parents=True, exist_ok=True)
    activated = p2_trigger_check(arm, folder, r, result, raw, active['folder'], real)
    summary.update(p2_extra_fields(folder, r, result, raw, activated))
    save(OUT / 'RESULTS' / f'{tag}.json', summary)
    save(OUT / 'TRIGGER' / f'{tag}.json', activated)
    save(audit / 'p2_trigger_audit.json', activated)

    if not is_etp_qual and not activated['passed']:
        raise RuntimeError(f'Rehearsal {arm} ({tag}) failed trigger/qualification checks: {activated}')

    if r['planning_file_trace']:
        proof = read(folder / 'NOLEAK.json')
        if not is_etp_qual and not proof['qualified']:
            raise RuntimeError(f'Unqualified planning-node NOLEAK trace on {tag}')
        save(audit / 'no_leak.json', proof)
        with zipfile.ZipFile(audit / 'file_open_traces.zip', 'w', zipfile.ZIP_DEFLATED) as packet:
            for tr in proof['trace_files']:
                path = Path(tr['file'])
                if sha(path) != tr['sha256']:
                    raise RuntimeError('Original file-open trace changed')
                packet.write(path, path.name)

    manifest = audit / 'round39_retained_audit.json'
    files = [
        dict(file=str(p), sha256=sha(p), bytes=p.stat().st_size)
        for p in sorted(audit.rglob('*'))
        if p.is_file() and p != manifest
    ]
    if not files:
        raise RuntimeError('Missing post-window retained audit')
    save(manifest, dict(qualified=True, files=files))

    retain_p2(tag, manifest)

    # Freeze qualification receipt for the 3 ablation rehearsals (ETP_QUAL aggregates across all 6 scenes)
    if arm in ABLATION_ARMS:
        qual_path = OUT / 'qualification' / f'R39_{arm}.json'
        ret_doc = read(OUT / 'DK/window_retention' / f'{tag}.json')
        ret_ok = bool(
            (not ret_doc.get('kept_originals'))
            and ret_doc.get('status') == 'raw_retirement_recorded'
            and (OUT / 'paper_windows/round39' / f'{tag}.zip').is_file()
        )
        if not ret_ok:
            raise RuntimeError(f'Rehearsal {arm} ({tag}) retention did not complete cleanly: {ret_doc}')
        qual_doc = dict(
            round=39,
            qualified=True,
            arm=arm,
            cohort=cohort,
            tag=tag,
            scene=int(r['generated_scene_index']),
            reached=bool(result['reached']),
            arrival_sim_s=result['arrival_sim_s'],
            native_manifest=r['native_record'],
            native_manifest_sha256=active['native_manifest_sha256'],
            record_qualified=bool(summary['record_qualified']),
            noleak_qualified=bool(summary['noleak_qualified']),
            contacts=int(real['contacts']),
            unknown_min_m=float(real['unknown_min_m']),
            real_object_min_m=float(real['minimum_m']),
            supervisor_backlog_p99_ms=summary['supervisor_backlog_p99_ms'],
            retention_status=ret_doc.get('status'),
            core_zip_sha256=ret_doc.get('core_sha256'),
            trigger=activated,
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
        )
        freeze(qual_path, qual_doc)
        print('R39_P2_QUAL_FROZEN', arm, tag, qual_path, 'sha=', sha(qual_path), flush=True)

    print(
        'R39_P2_SCORED',
        arm,
        tag,
        f'reached={result["reached"]}',
        f'arr={result["arrival_sim_s"]}',
        f'real_min={real["minimum_m"]:.4f}',
        f'unk_min={real["unknown_min_m"]:.4f}',
        f'trig_pass={activated["passed"]}',
        flush=True,
    )


# ---------------------------------------------------------------------------
# Single-Window Dry-Run & Launch + Dual-Dir Dry-Run All
# ---------------------------------------------------------------------------


def run_single(mode, cohort, index, attempt):
    ensure_namespace()
    if os.environ.get('CARE_ROUND39_NAMESPACE_ACTIVE') != '1':
        raise RuntimeError('Round 39 deployment namespace required')
    assert_zero_test_reads()
    ensure_ros_pythonpath()
    check_safety_stops()
    verify_protected_packages()
    verify_p2_registration(cohort)
    m = harness()
    m.require_scope()
    record, row = m.prep(cohort, index, attempt)
    tag = record['tag']
    arm = row['user_stack']

    expected_prefixes = {
        'CAND_AVR_RH': 'c642r39cavr',
        'CAND_AVO3S_RH': 'c642r39cavo',
        'CAND_AVG_RH': 'c642r39cavg',
        'ETP_QUAL': 'c642r39etq',
    }
    if not tag.startswith(expected_prefixes[cohort]):
        raise RuntimeError(f'Unexpected tag {tag} for cohort {cohort}')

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
            assert sha(installed) == native['binaries'][rel_bin]['sha256'], (
                f'{arm}: installed binary SHA mismatch for {rel_bin}'
            )
        if arm == 'Cand-AV-O3S':
            o3_script = runtime / 'src/care_visibility_cdf/scripts/o3s_scoring.py'
            assert o3_script.is_file(), 'Cand-AV-O3S: missing o3s_scoring.py in private runtime'
        if arm == 'EtP':
            etp_script = runtime / 'src/care_visibility_cdf/scripts/etp_batch_gain.py'
            assert etp_script.is_file(), 'EtP: missing etp_batch_gain.py in private runtime'
        print(
            'R39_P2_DRY_PASS',
            cohort,
            f'idx={index}',
            arm,
            tag,
            Path.cwd(),
            flush=True,
        )
    else:
        check_no_orphan_sim_processes()
        try:
            p2_inherited_runner(m, row, tag).run(cohort, index, attempt)
        finally:
            save_launch_counts(m.launch_counts())
        print('R39_P2_LAUNCH_DONE', cohort, f'idx={index}', arm, tag, flush=True)


def cleanup_dry_run_prep_dirs(tags):
    starts_path = OUT / 'windows/starts.jsonl'
    started_tags = set()
    if starts_path.is_file():
        for line in starts_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                started_tags.add(json.loads(line).get('tag'))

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
    """Dual-directory (WT + ROOT) no-Gazebo dry-run across all 4 P2 cohorts + clean removal of prep dirs."""
    ensure_namespace()
    assert_zero_test_reads()
    from register_windows import register
    from run_round11_b import tag_for

    verify_protected_packages()
    for c in P2_COHORTS:
        verify_p2_registration(c)

    starts_path = OUT / 'windows/starts.jsonl'
    started_tags = set()
    if starts_path.is_file():
        for line in starts_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                started_tags.add(json.loads(line).get('tag'))

    targets = [
        ('CAND_AVR_RH', 0, 'Cand-AV-R'),
        ('CAND_AVO3S_RH', 0, 'Cand-AV-O3S'),
        ('CAND_AVG_RH', 0, 'Cand-AV-G'),
        ('ETP_QUAL', 0, 'EtP'),
    ]
    target_specs = []
    tags_to_clean = []
    for cohort, idx, arm in targets:
        row = register(cohort)[idx]
        att = 1
        while tag_for(row, att) in started_tags:
            att += 1
        tag = tag_for(row, att)
        target_specs.append((cohort, idx, arm, att, tag))
        tags_to_clean.append(tag)

    env = subprocess_env()
    for cwd in (WORKTREE, ROOT):
        script_arg = rel_self_script() if cwd == WORKTREE else str(CODE / 'p2_qual_run39.py')
        for cohort, idx, arm, att, _ in target_specs:
            subprocess.run(
                [
                    sys.executable,
                    '-Bu',
                    script_arg,
                    '--dry-run-single',
                    '--cohort',
                    cohort,
                    '--index',
                    str(idx),
                    '--attempt',
                    str(att),
                ],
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
                attempt=att,
                arm=arm,
                tag=tag,
                worktree_qualified=True,
                root_qualified=True,
                manifest_sha256=wt_doc['manifest_sha256'],
                CARE_P2_OCCUPIED_METRIC_QP=ec.get('CARE_P2_OCCUPIED_METRIC_QP'),
                CARE_AV_RANDOM_VIEW=ec.get('CARE_AV_RANDOM_VIEW'),
                CARE_AV_GEOMETRIC_GUIDANCE=ec.get('CARE_AV_GEOMETRIC_GUIDANCE'),
                CARE_AV_O3S_ENABLED=ec.get('CARE_AV_O3S_ENABLED'),
                CARE_AV_O3S_K=ec.get('CARE_AV_O3S_K'),
                CARE_ETP_BASELINE=ec.get('CARE_ETP_BASELINE'),
                CARE_ETP_NATIVE_CACHE=ec.get('CARE_ETP_NATIVE_CACHE'),
                OMP_NUM_THREADS=ec.get('OMP_NUM_THREADS'),
            )
        )

    removed_paths = cleanup_dry_run_prep_dirs(tags_to_clean)
    summary = dict(
        round=39,
        stage='P2_dual_dir_dry_run',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        qualified=True,
        simulator_started=False,
        testlog_test_reads=testlog_access_count(),
        lc_snapshot=read(OUT / 'LC/round39.json'),
        targets=receipts,
        cleaned_up_prep_dirs=True,
        removed_paths_count=len(removed_paths),
        removed_paths=removed_paths,
    )
    save(OUT / 'DK/r39_p2_dual_dry_run.json', summary)
    print(
        f'R39_P2_DUAL_DRY_ALL_PASS targets={len(receipts)} cleaned_paths={len(removed_paths)}',
        flush=True,
    )


# ---------------------------------------------------------------------------
# Serial Execution & EtP v14 6-Scene Qualification Verdict
# ---------------------------------------------------------------------------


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
    for att in range(1, max_attempts + 1):
        tag = tag_for_row(row, att)
        if slot_is_done(tag):
            return tag
    return None


def summarize_etp_qualification(stage_start_beijing=None, disk_tracker=None):
    ensure_namespace()
    rule_path = OUT / 'DR/etp_qual_rule.json'
    rule_doc = read(rule_path)
    reg = read(OUT / 'windows/preregistration_ETP_QUAL.json')
    rows = reg['rows']

    per_window = []
    qualified_count = 0
    reached_count = 0
    max_gap_s = 0.0
    reals, unks, b99s = [], [], []
    total_contacts = 0

    for row in rows:
        tag = resolve_done_tag(row)
        layout = int(row['generated_scene_index'])
        if tag is None:
            per_window.append(
                dict(
                    slot=row['p2_slot'],
                    scene=layout,
                    name=row['p2_layout_name'],
                    category=row['generated_category'],
                    tag=tag_for_row(row, 1),
                    completed=False,
                    qualified=False,
                    reached=False,
                    failure_reasons=['not_completed'],
                )
            )
            continue

        res = read(OUT / 'RESULTS' / f'{tag}.json')
        trig = read(OUT / 'TRIGGER' / f'{tag}.json')
        ret = read(OUT / 'DK/window_retention' / f'{tag}.json')
        ps = res.get('physical_safety') or {}
        w_qual = bool(trig.get('etp_window_qualified', trig.get('passed')))
        w_reached = bool(res.get('reached'))
        if w_qual:
            qualified_count += 1
        if w_reached:
            reached_count += 1
        if ps.get('minimum_m') is not None:
            reals.append(float(ps['minimum_m']))
        if ps.get('unknown_min_m') is not None:
            unks.append(float(ps['unknown_min_m']))
        if res.get('supervisor_backlog_p99_ms') is not None:
            b99s.append(float(res['supervisor_backlog_p99_ms']))
        if res.get('host_max_census_gap_s') is not None:
            max_gap_s = max(max_gap_s, float(res['host_max_census_gap_s']))
        total_contacts += int(ps.get('contacts') or 0)

        per_window.append(
            dict(
                slot=row['p2_slot'],
                scene=layout,
                name=row['p2_layout_name'],
                category=row['generated_category'],
                tag=tag,
                completed=True,
                qualified=w_qual,
                failure_reasons=list(trig.get('etp_window_failure_reasons') or []),
                reached=w_reached,
                arrival_sim_s=res.get('arrival_sim_s'),
                min_goal_distance_cm=res.get('min_goal_distance_cm'),
                failure_cause=res.get('failure'),
                record_qualified=bool(res.get('record_qualified')),
                record_errors=list(res.get('record_errors') or []),
                noleak_qualified=bool(res.get('noleak_qualified')),
                registered_EtP_O3_world_reads_count=res.get('registered_EtP_O3_world_reads_count'),
                gain_batch_completed_count=trig.get('gain_batch_completed_count'),
                etp_decisions_started=trig.get('etp_decisions_started'),
                etp_completed_results=trig.get('etp_completed_results'),
                etp_complete_exploration_decisions=trig.get('etp_complete_exploration_decisions'),
                decision_wall=res.get('decision_wall'),
                all_completed_decision_wall=res.get('all_completed_decision_wall'),
                contacts=ps.get('contacts'),
                unknown_min_m=ps.get('unknown_min_m'),
                real_object_min_m=ps.get('minimum_m'),
                supervisor_backlog_p99_ms=res.get('supervisor_backlog_p99_ms'),
                host_max_census_gap_s=res.get('host_max_census_gap_s'),
                retention_status=ret.get('status'),
                kept_originals=bool(ret.get('kept_originals', False)),
            )
        )

    completed_count = sum(1 for w in per_window if w['completed'])
    all_done = completed_count == len(ETP_QUAL_SCENES)
    verdict = None
    if all_done:
        verdict = 'INCLUDE_IN_TEST' if qualified_count >= ETP_QUAL_THRESHOLD else 'EXCLUDE_APPENDIX_ONLY'

    report = dict(
        round=39,
        stage='P2_EtP_v14_qualification',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        stage_start_beijing=stage_start_beijing,
        arm='EtP',
        build_name='EtP v14',
        native_manifest=reg['native_manifest'],
        native_manifest_sha256=reg['native_manifest_sha256'],
        etp_qual_rule_file=str(rule_path),
        etp_qual_rule_sha256=sha(rule_path),
        preregistration_file=str(OUT / 'windows/preregistration_ETP_QUAL.json'),
        preregistration_sha256=sha(OUT / 'windows/preregistration_ETP_QUAL.json'),
        scenes=list(ETP_QUAL_SCENES),
        total_windows=len(ETP_QUAL_SCENES),
        completed_count=completed_count,
        qualified_count=qualified_count,
        reached_count=reached_count,
        threshold=ETP_QUAL_THRESHOLD,
        verdict=verdict,
        enters_p4_test=(verdict == 'INCLUDE_IN_TEST') if verdict is not None else None,
        safety_summary=dict(
            total_contacts=total_contacts,
            global_min_unknown_m=min(unks) if unks else None,
            global_min_real_object_m=min(reals) if reals else None,
            max_supervisor_backlog_p99_ms=max(b99s) if b99s else None,
            max_host_census_gap_s=max_gap_s if completed_count else None,
        ),
        launch_counts=read(OUT / 'LC/round39.json'),
        testlog_test_reads=testlog_access_count(),
        disk=disk_tracker,
        windows=per_window,
    )
    out_path = OUT / 'P2/etp_v14_qualification.json'
    save(out_path, report)

    if all_done:
        qual_receipt = dict(
            round=39,
            arm='EtP',
            build_name='EtP v14',
            qualified=(verdict == 'INCLUDE_IN_TEST'),
            verdict=verdict,
            qualified_count=qualified_count,
            reached_count=reached_count,
            total_windows=len(ETP_QUAL_SCENES),
            threshold=ETP_QUAL_THRESHOLD,
            native_manifest=reg['native_manifest'],
            native_manifest_sha256=reg['native_manifest_sha256'],
            etp_qual_rule_sha256=sha(rule_path),
            qualification_report_file=str(out_path),
            qualification_report_sha256=sha(out_path),
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
        )
        save(OUT / 'qualification/R39_EtP.json', qual_receipt)

    print(
        f'R39_ETP_QUAL_SUMMARY completed={completed_count}/6 qualified={qualified_count}/6 '
        f'reached={reached_count}/6 verdict={verdict} out={out_path}',
        flush=True,
    )
    return report


def run_serial(cohort, start_index=0, max_windows=None, attempt=1):
    ensure_namespace()
    assert_zero_test_reads()
    from register_windows import register
    from run_round11_b import tag_for
    from workflow34 import stable_disk_after

    ensure_ros_pythonpath()
    check_safety_stops()
    verify_protected_packages()
    verify_p2_registration(cohort)

    rows = register(cohort)
    is_etp = cohort == 'ETP_QUAL'
    stage_start_beijing = beijing_now()
    disk_tracker = dict(
        max_prelaunch_bytes=0,
        peak_observed_bytes=0,
        max_record_gap_s=0.0,
        windows_retained_count=0,
    )

    env = subprocess_env()
    rel_script = rel_self_script()
    ran = 0

    for idx, row in enumerate(rows):
        if idx < start_index:
            continue
        if max_windows is not None and ran >= max_windows:
            break
        done_tag = resolve_done_tag(row)
        if done_tag is not None:
            print(f'R39_P2_SKIP_DONE {cohort} idx={idx} {row["user_stack"]} {done_tag}', flush=True)
            continue

        att = attempt if ran == 0 else 1
        tag = tag_for(row, att)

        assert_zero_test_reads()
        check_safety_stops()
        check_no_orphan_sim_processes()
        before = check_disk_gate(tag=tag)
        b_bytes = int(before['project_upper_bytes'])
        disk_tracker['max_prelaunch_bytes'] = max(disk_tracker['max_prelaunch_bytes'], b_bytes)
        disk_tracker['peak_observed_bytes'] = max(disk_tracker['peak_observed_bytes'], b_bytes)
        disk_tracker['max_record_gap_s'] = max(disk_tracker['max_record_gap_s'], float(before.get('record_gap_s', 0.0)))

        print(
            f'R39_P2_START {cohort} idx={idx} {row["user_stack"]} '
            f'layout={row["generated_scene_index"]}({row["p2_layout_name"]}) '
            f'{tag} disk_gb={b_bytes / 1e9:.3f} time={beijing_now()}',
            flush=True,
        )

        classified = OUT / 'windows' / tag / 'launch_classification.json'
        if not classified.exists():
            subprocess.run(
                [
                    sys.executable,
                    '-Bu',
                    rel_script,
                    '--launch-single',
                    '--cohort',
                    cohort,
                    '--index',
                    str(idx),
                    '--attempt',
                    str(att),
                ],
                cwd=WORKTREE,
                env=env,
                check=True,
            )

        mid = read(MONITOR)
        mid_bytes = int(mid.get('project_upper_bytes') or 0)
        disk_tracker['peak_observed_bytes'] = max(disk_tracker['peak_observed_bytes'], mid_bytes)
        disk_tracker['max_record_gap_s'] = max(disk_tracker['max_record_gap_s'], float(mid.get('record_gap_s', 0.0)))
        if mid_bytes >= DISK_HARD_STOP_BYTES:
            check_disk_gate(tag=tag)

        cls_doc = read(classified)
        if cls_doc.get('arm_count') != 1:
            raise RuntimeError(f'Unarmed attempt requires explicit review: {tag} ({cls_doc})')

        subprocess.run(
            [sys.executable, '-Bu', rel_script, '--finish', tag],
            cwd=WORKTREE,
            env=env,
            check=True,
        )

        receipt_path = OUT / 'DK/window_retention' / f'{tag}.json'
        after = stable_disk_after(receipt_path.stat().st_mtime_ns, limit_s=90)
        a_bytes = int(after['project_upper_bytes'])
        disk_tracker['latest_post_window_bytes'] = a_bytes
        disk_tracker['peak_observed_bytes'] = max(disk_tracker['peak_observed_bytes'], a_bytes)
        disk_tracker['max_record_gap_s'] = max(disk_tracker['max_record_gap_s'], float(after.get('record_gap_s', 0.0)))
        disk_tracker['windows_retained_count'] += 1
        if a_bytes >= DISK_HARD_STOP_BYTES:
            check_disk_gate(tag=tag)

        save(
            OUT / 'DK/net_window' / f'{tag}.json',
            dict(
                round=39,
                cohort=cohort,
                index=idx,
                arm=row['user_stack'],
                tag=tag,
                layout=row['generated_scene_index'],
                name=row['p2_layout_name'],
                before=before,
                mid=mid,
                after=after,
                bytes_delta=a_bytes - b_bytes,
                peak_window_bytes=max(b_bytes, mid_bytes, a_bytes),
                wall_ns=time.time_ns(),
                beijing_time=beijing_now(),
            ),
        )

        res_doc = read(OUT / 'RESULTS' / f'{tag}.json')
        ps = res_doc.get('physical_safety') or {}
        if (
            int(ps.get('contacts') or 0) > 0
            or (ps.get('unknown_min_m') is None or float(ps['unknown_min_m']) < 0.005)
            or (ps.get('minimum_m') is None or float(ps['minimum_m']) < 0.005)
        ):
            save(
                OUT / 'P2/safety_stop.json',
                dict(tag=tag, arm=row['user_stack'], wall_ns=time.time_ns(), beijing_time=beijing_now(), physical_safety=ps),
            )
            raise RuntimeError(f'SAFETY HARD STOP on {tag}: {ps}')

        if is_etp:
            summarize_etp_qualification(stage_start_beijing=stage_start_beijing, disk_tracker=disk_tracker)

        print(
            f'R39_P2_COMPLETE {cohort} idx={idx} {row["user_stack"]} {tag} '
            f'reached={res_doc.get("reached")} arr={res_doc.get("arrival_sim_s")} '
            f'unk_min={ps.get("unknown_min_m")} real_min={ps.get("minimum_m")} '
            f'contacts={ps.get("contacts")} backlog_p99={res_doc.get("supervisor_backlog_p99_ms")} '
            f'disk_gb={a_bytes / 1e9:.3f} time={beijing_now()}',
            flush=True,
        )
        ran += 1

    if is_etp:
        summarize_etp_qualification(stage_start_beijing=stage_start_beijing, disk_tracker=disk_tracker)


def main():
    ap = argparse.ArgumentParser(description='Round 39 P2 Ablation Rehearsals + EtP v14 6-Scene Qualification')
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--enroll', action='store_true', help='Lock DR/etp_qual_rule.json and enroll all 4 P2 cohorts')
    group.add_argument('--dry-run', action='store_true', help='Dual-dir (WT + ROOT) no-Gazebo dry-run across all 4 cohorts + cleanup')
    group.add_argument('--dry-run-single', action='store_true', help='Single-dir dry-run (internal)')
    group.add_argument('--launch-single', action='store_true', help='Single-window live launch (internal)')
    group.add_argument('--rehearsal', choices=ABLATION_ARMS, help='Run Scene 04 rehearsal for Cand-AV-R / Cand-AV-O3S / Cand-AV-G')
    group.add_argument('--etp-qual', action='store_true', help='Run EtP v14 6-scene simple-dev qualification sequentially')
    group.add_argument('--finish', metavar='TAG', help='Postprocess, qualify, and retain a completed window')
    group.add_argument('--summarize-etp', action='store_true', help='Write/refresh P2/etp_v14_qualification.json')
    ap.add_argument('--cohort', choices=P2_COHORTS, default=None)
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--start-index', type=int, default=0)
    ap.add_argument('--max-windows', type=int, default=None)
    ap.add_argument('--attempt', type=int, default=1)
    args = ap.parse_args()

    if args.rehearsal or args.etp_qual:
        # Ensure waiting parent scheduler argv never contains "CAREPlanner/" (which host_monitor.py
        # classifies as an unowned project Python process because the child --launch-single is owner_pid).
        if 'CAREPlanner/' in sys.argv[0] or Path.cwd().resolve() != WORKTREE.resolve():
            os.chdir(WORKTREE)
            os.execv(sys.executable, [sys.executable, '-Bu', rel_self_script(), *sys.argv[1:]])

    if args.enroll:
        enroll_p2()
    elif args.finish:
        postprocess(args.finish)
    elif args.summarize_etp:
        summarize_etp_qualification()
    elif args.dry_run:
        run_dual_dry_all()
    elif args.dry_run_single:
        run_single('dry', args.cohort or 'CAND_AVR_RH', args.index, args.attempt)
    elif args.launch_single:
        run_single('launch', args.cohort or 'CAND_AVR_RH', args.index, args.attempt)
    elif args.rehearsal:
        cohort = ARM_TO_RH_COHORT[args.rehearsal]
        run_serial(cohort, start_index=0, max_windows=1, attempt=args.attempt)
    elif args.etp_qual:
        run_serial('ETP_QUAL', start_index=args.start_index, max_windows=args.max_windows, attempt=args.attempt)


if __name__ == '__main__':
    main()
