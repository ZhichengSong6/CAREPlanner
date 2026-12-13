#!/usr/bin/env python3
"""Enroll Round 38 P3 rehearsals (F3AP_RH, F3ABP_RH) and 68-window formal confirmation order (P3_CONF).

Block order (34 blocks x 2 arms = 68 formal windows):
  - Blocks  1..12: 4 hard original dev scenes (06, 19, 26, 39) x 3 reps (rep1, rep2, rep3)
  - Blocks 13..18: 6 simple dev scenes (04, 16, 17, 20, 25, 36) x 1 rep
  - Blocks 19..34: 16 dev-C variants (1061-1064, 1191-1194, 1261-1264, 1391-1394) x 1 rep

Within EVERY (scene, rep) block, arm order over [F3ap, F3abp] is randomized
deterministically with random.Random(2026112620).

Outputs:
  - STUDY/viscdf_round38/windows/preregistration_F3AP_RH.json   (c642r38f3aprh019e1, Scene 04)
  - STUDY/viscdf_round38/windows/preregistration_F3ABP_RH.json  (c642r38f3abprh019e1, Scene 04)
  - STUDY/viscdf_round38/windows/preregistration_P3_CONF.json   (68 formal windows)
  - STUDY/viscdf_round38/DR/p3_order_registration.json          (SHA-256 registered at formal=0)
"""
import json
import random
import sys
import time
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
    DEVC_VARIANTS,
    FORMAL_LIMIT,
    HARD_ORIGINAL_DEV,
    NONFORMAL_LIMIT,
    OUT,
    R37,
    SEED,
    SIMPLE_DEV,
    STUDY,
    V8,
    beijing_now,
    freeze,
    read,
    save,
    sha,
)
from devc import CHECKS

P3_ARMS = ('F3ap', 'F3abp')
ARM_CODE = {
    'F3ap': 'f3ap',
    'F3abp': 'f3abp',
}
EXPECTED_MANIFESTS = {
    'F3ap': ('native_F3ap_scope2.json', '22cdd037'),
    'F3abp': ('native_F3abp_scope2.json', 'e5a2e944'),
}
ALLOWED_DEV_LAYOUTS = frozenset(ALL_ORIGINAL_DEV) | frozenset(DEVC_VARIANTS)


def tag_for(row, attempt=1):
    sc_code = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd', 'nonblocking_box': 'n'}[row['scene']]
    stem = f"c6{10 + row['round']}{row['group'].lower()}{row['case']}{sc_code}{row['repeat']}"
    return stem + (f'retry{attempt - 1}' if attempt > 1 else '')


def make_row(
    baseline,
    checks_sha,
    manifest_map,
    cohort,
    arm,
    block,
    group_name,
    repeat,
    rehearsal,
    index,
    p3_slot,
    p3_block,
    p3_bucket,
):
    fname, native = manifest_map[arm]
    world_path = Path(block['world'])
    if not world_path.is_file() or sha(world_path) != block['world_sha256']:
        raise RuntimeError(f'World missing or SHA mismatch for layout {block["layout"]}: {world_path}')
    if block['layout'] not in ALLOWED_DEV_LAYOUTS:
        raise RuntimeError(f'SEAL VIOLATION: layout {block["layout"]} is not in development set!')

    return dict(
        baseline,
        round=32,
        experiment_round=38,
        series='windows',
        stage='windows',
        kind='main',
        stack='F0L',
        model_payload_audit=False,
        window_sim_s=60,
        seed=SEED,
        case=block['case'],
        scene='baseline',
        repeat=int(repeat),
        formal_repeat=int(repeat),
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
        generated_version='R38-development-only',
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
        p3_slot=int(p3_slot),
        p3_block=int(p3_block),
        p3_bucket=p3_bucket,
        p3_layout_name=block['name'],
        q_goal_exceeds_native_limit=bool(block.get('q_goal_exceeds_native_limit', False)),
        f3b_guidance=bool(arm == 'F3abp'),
        p2_occupied_metric_qp=True,
        p2_trust_region_fix=True,
    )


def enroll_p3():
    # 1. Verify zero Round 38 formal/rehearsal starts have occurred prior to order registration
    lc_path = OUT / 'LC/round38.json'
    lc = read(lc_path)
    if int(lc.get('formal', 0)) != 0:
        raise RuntimeError(f'P3 order registration must occur at formal=0; found LC={lc}')
    starts_path = OUT / 'windows/starts.jsonl'
    if starts_path.is_file():
        for line in starts_path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            tag = json.loads(line).get('tag', '')
            if tag.startswith(('c642r38p3', 'c642r38f3ap', 'c642r38f3abp')):
                raise RuntimeError(f'P3 order registration must precede all P3 windows; found {tag}')

    # 2. Verify V8 protected manifest intact
    v8_rows = read(V8)['outputs']
    if len(v8_rows) != 94 or any(sha(r['file']) != r['sha256'] for r in v8_rows):
        raise RuntimeError('Protected v8 manifest check failed before P3 enrollment')

    # 3. Verify both arm manifests match registered SHA prefixes and runtime assets exist
    manifest_map = {}
    manifest_shas = {}
    for arm, (fname, prefix) in EXPECTED_MANIFESTS.items():
        mp = OUT / 'c' / fname
        if not mp.is_file():
            raise RuntimeError(f'Missing arm manifest: {mp}')
        h = sha(mp)
        if not h.startswith(prefix):
            raise RuntimeError(f'Manifest SHA prefix mismatch for {arm}: {h} (expected {prefix}...)')
        native = read(mp)
        if native.get('p2_occupied_metric_qp') is not True or native.get('p2_trust_region_fix') is not True:
            raise RuntimeError(f'Manifest {mp} missing p2_occupied_metric_qp / p2_trust_region_fix flags')
        if arm == 'F3abp' and native.get('f3b_guidance') is not True:
            raise RuntimeError(f'Manifest {mp} missing f3b_guidance=True')
        if arm == 'F3ap' and native.get('f3b_guidance') is True:
            raise RuntimeError(f'Manifest {mp} unexpectedly enables f3b_guidance')
        rbd = Path(native['source_tree']).parent
        if not (rbd / 'tree').is_dir() or not (rbd / 'native/local_sparse_scp_planner_node').is_file():
            raise RuntimeError(f'Missing runtime_build_dir assets for {arm}: {rbd}')
        manifest_map[arm] = (fname, native)
        manifest_shas[arm] = dict(file=str(mp), sha256=h, source_tree=native['source_tree'])

    # 4. Read verified R37 P3 dev scene catalog (development-only; zero test scenes touched)
    cat_path = R37 / 'P3/dev_scene_catalog.json'
    cat_sha = sha(cat_path)
    cat = read(cat_path)
    windows = cat['windows']
    if len(windows) != 30 or cat.get('no_test_scenes_accessed') is not True:
        raise RuntimeError(f'Invalid dev_scene_catalog.json: count={len(windows)}')

    hard_r12 = [w for w in windows if w['bucket'] == 'hard_original']
    simple_blocks = [w for w in windows if w['bucket'] == 'simple_dev']
    devc_blocks = [w for w in windows if w['bucket'] == 'dev_c_variant']
    if len(hard_r12) != 8 or len(simple_blocks) != 6 or len(devc_blocks) != 16:
        raise RuntimeError(
            f'Unexpected bucket counts in catalog: hard={len(hard_r12)} simple={len(simple_blocks)} devc={len(devc_blocks)}'
        )

    # Verify exact expected block layout ordering inside each catalog bucket
    expected_hard_r12 = [(l, r) for r in (1, 2) for l in HARD_ORIGINAL_DEV]
    expected_simple = [(l, 1) for l in SIMPLE_DEV]
    expected_devc = [(l, 1) for l in DEVC_VARIANTS]
    if [(w['layout'], w['repeat']) for w in hard_r12] != expected_hard_r12:
        raise RuntimeError('Hard original block order mismatch in catalog')
    if [(w['layout'], w['repeat']) for w in simple_blocks] != expected_simple:
        raise RuntimeError('Simple dev block order mismatch in catalog')
    if [(w['layout'], w['repeat']) for w in devc_blocks] != expected_devc:
        raise RuntimeError('Dev-C variant block order mismatch in catalog')

    # Extend hard originals to 3 reps (12 blocks: rep1 -> rep2 -> rep3 over 06, 19, 26, 39)
    hard_r3 = [dict(w, repeat=3) for w in hard_r12[:4]]
    hard_blocks = hard_r12 + hard_r3
    expected_hard_r123 = [(l, r) for r in (1, 2, 3) for l in HARD_ORIGINAL_DEV]
    if [(w['layout'], w['repeat']) for w in hard_blocks] != expected_hard_r123:
        raise RuntimeError('Extended 12 hard original block order mismatch')

    # Ordered 34 blocks: 12 hard -> 6 simple -> 16 dev-C (truncation-from-back safe per PLAN_r38.md)
    ordered_blocks = hard_blocks + simple_blocks + devc_blocks
    if len(ordered_blocks) != 34:
        raise RuntimeError(f'Expected 34 blocks, got {len(ordered_blocks)}')
    scene04_block = next(w for w in simple_blocks if w['layout'] == 4)

    baseline = read(STUDY / 'viscdf_round22/windows/preregistration.json')['rows'][9]
    checks_sha = sha(CHECKS)

    # 5. Build rehearsal preregistrations (Scene 04)
    f3ap_rh_row = make_row(
        baseline,
        checks_sha,
        manifest_map,
        cohort='F3AP_RH',
        arm='F3ap',
        block=scene04_block,
        group_name='r38f3aprh',
        repeat=1,
        rehearsal='R-F3ap',
        index=0,
        p3_slot=0,
        p3_block=0,
        p3_bucket='rehearsal',
    )
    f3abp_rh_row = make_row(
        baseline,
        checks_sha,
        manifest_map,
        cohort='F3ABP_RH',
        arm='F3abp',
        block=scene04_block,
        group_name='r38f3abprh',
        repeat=1,
        rehearsal='R-F3abp',
        index=0,
        p3_slot=0,
        p3_block=0,
        p3_bucket='rehearsal',
    )
    f3ap_rh_tag = tag_for(f3ap_rh_row, 1)
    f3abp_rh_tag = tag_for(f3abp_rh_row, 1)
    if f3ap_rh_tag != 'c642r38f3aprh019e1':
        raise RuntimeError(f'Unexpected F3AP_RH tag: {f3ap_rh_tag}')
    if f3abp_rh_tag != 'c642r38f3abprh019e1':
        raise RuntimeError(f'Unexpected F3ABP_RH tag: {f3abp_rh_tag}')

    # 6. Build 68-window formal P3_CONF schedule with per-block randomized [F3ap, F3abp]
    rng = random.Random(SEED)
    formal_rows = []
    order_summary = []
    block_permutations = []
    for block_idx, blk in enumerate(ordered_blocks, start=1):
        arms = list(P3_ARMS)
        rng.shuffle(arms)
        block_permutations.append(
            dict(
                block=block_idx,
                bucket=blk['bucket'],
                layout=blk['layout'],
                name=blk['name'],
                repeat=blk['repeat'],
                arm_order=list(arms),
            )
        )
        for arm in arms:
            slot = len(formal_rows) + 1
            idx = len(formal_rows)
            group_name = f"r38p3{ARM_CODE[arm]}{blk['layout']}"
            row = make_row(
                baseline,
                checks_sha,
                manifest_map,
                cohort='P3_CONF',
                arm=arm,
                block=blk,
                group_name=group_name,
                repeat=blk['repeat'],
                rehearsal=False,
                index=idx,
                p3_slot=slot,
                p3_block=block_idx,
                p3_bucket=blk['bucket'],
            )
            tag = tag_for(row, 1)
            formal_rows.append(row)
            order_summary.append(
                dict(
                    slot=slot,
                    index=idx,
                    block=block_idx,
                    bucket=blk['bucket'],
                    layout=blk['layout'],
                    name=blk['name'],
                    repeat=blk['repeat'],
                    case=blk['case'],
                    arm=arm,
                    tag=tag,
                    native_record=row['native_record'],
                )
            )

    if len(formal_rows) != 68:
        raise RuntimeError(f'Expected 68 formal rows, got {len(formal_rows)}')
    formal_tags = [x['tag'] for x in order_summary]
    all_new_tags = [f3ap_rh_tag, f3abp_rh_tag] + formal_tags
    if len(set(formal_tags)) != 68 or len(set(all_new_tags)) != 70:
        raise RuntimeError('Duplicate P3 tags detected!')
    win_dir = OUT / 'windows'
    if win_dir.is_dir():
        existing_dirs = {p.name for p in win_dir.iterdir() if p.is_dir() and p.name.startswith('c642')}
        overlap = set(all_new_tags) & existing_dirs
        if overlap:
            raise RuntimeError(f'P3 tags collide with existing windows: {sorted(overlap)[:5]}')

    # Verify balanced arm counts across all buckets
    for arm in P3_ARMS:
        arm_rows = [r for r in formal_rows if r['user_stack'] == arm]
        if len(arm_rows) != 34:
            raise RuntimeError(f'Expected 34 rows for {arm}, got {len(arm_rows)}')
        if sum(r['p3_bucket'] == 'hard_original' for r in arm_rows) != 12:
            raise RuntimeError(f'Arm {arm} hard_original count != 12')
        if sum(r['p3_bucket'] == 'simple_dev' for r in arm_rows) != 6:
            raise RuntimeError(f'Arm {arm} simple_dev count != 6')
        if sum(r['p3_bucket'] == 'dev_c_variant' for r in arm_rows) != 16:
            raise RuntimeError(f'Arm {arm} dev_c_variant count != 16')

    # Verify first-arm balance summary (informational)
    first_arm_counts = {a: sum(1 for bp in block_permutations if bp['arm_order'][0] == a) for a in P3_ARMS}

    # 7. Write preregistration files (immutable freeze)
    f3ap_rh_path = OUT / 'windows/preregistration_F3AP_RH.json'
    f3abp_rh_path = OUT / 'windows/preregistration_F3ABP_RH.json'
    p3_conf_path = OUT / 'windows/preregistration_P3_CONF.json'

    freeze(
        f3ap_rh_path,
        dict(
            round=38,
            cohort='F3AP_RH',
            seed=SEED,
            dev_scene_catalog_file=str(cat_path),
            dev_scene_catalog_sha256=cat_sha,
            native_manifest='native_F3ap_scope2.json',
            native_manifest_sha256=manifest_shas['F3ap']['sha256'],
            formal_start_limit=FORMAL_LIMIT,
            non_motion_start_limit=NONFORMAL_LIMIT,
            no_test=True,
            rows=[f3ap_rh_row],
        ),
    )
    freeze(
        f3abp_rh_path,
        dict(
            round=38,
            cohort='F3ABP_RH',
            seed=SEED,
            dev_scene_catalog_file=str(cat_path),
            dev_scene_catalog_sha256=cat_sha,
            native_manifest='native_F3abp_scope2.json',
            native_manifest_sha256=manifest_shas['F3abp']['sha256'],
            formal_start_limit=FORMAL_LIMIT,
            non_motion_start_limit=NONFORMAL_LIMIT,
            no_test=True,
            rows=[f3abp_rh_row],
        ),
    )
    freeze(
        p3_conf_path,
        dict(
            round=38,
            cohort='P3_CONF',
            seed=SEED,
            arms=list(P3_ARMS),
            blocks=34,
            windows_per_arm=34,
            total_windows=68,
            block_order_policy=(
                'hard_original(12: 06/19/26/39 rep1, rep2, rep3) -> '
                'simple_dev(6: 04/16/17/20/25/36 rep1) -> '
                'dev_c_variant(16: 1061..1394 rep1)'
            ),
            within_block_randomization='random.Random(2026112620).shuffle([F3ap, F3abp]) per block',
            first_arm_counts=first_arm_counts,
            dev_scene_catalog_file=str(cat_path),
            dev_scene_catalog_sha256=cat_sha,
            arm_manifests=manifest_shas,
            formal_start_limit=FORMAL_LIMIT,
            non_motion_start_limit=NONFORMAL_LIMIT,
            no_test=True,
            rows=formal_rows,
        ),
    )

    # 8. Write DR/p3_order_registration.json BEFORE any P3 launch (at formal=0)
    dr_path = OUT / 'DR/p3_order_registration.json'
    dr_payload = dict(
        id='DR-R38-P3-01',
        stage='P3',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        round=38,
        seed=SEED,
        development_only=True,
        no_test_scenes_accessed=True,
        decision_record=dict(
            choice=(
                'Order the 34 Round 38 P3 blocks as 12 hard original blocks (06/19/26/39 reps 1, 2, 3) -> '
                '6 simple dev blocks (04/16/17/20/25/36 rep 1) -> 16 dev-C variant blocks (1061..1394 rep 1), '
                'randomizing [F3ap, F3abp] within every (scene, rep) block via random.Random(2026112620).'
            ),
            reason=(
                'PLAN_r38.md specifies truncation from the back if disk or time runs short while keeping both '
                'arms paired; placing hard originals (12) and simple dev scenes (6) first secures the primary '
                'hard-scene gate (>=8/12) and simple-scene check earliest, while preserving strict within-block '
                'synchronous 2-arm randomization across all 34 blocks.'
            ),
            impact=(
                'All 68 formal windows remain strictly synchronous and randomized within every (scene, rep) '
                'block; exact preregistration_P3_CONF.json SHA-256 and both prime manifests '
                '(F3ap=22cdd037..., F3abp=e5a2e944...) are frozen at formal=0 before any P3 launch.'
            ),
        ),
        lc_at_registration=lc,
        p3_formal_starts_at_registration=0,
        p3_rehearsal_starts_at_registration=0,
        v8_manifest_sha256=sha(V8),
        dev_scene_catalog_file=str(cat_path),
        dev_scene_catalog_sha256=cat_sha,
        arm_manifests=manifest_shas,
        preregistration_F3AP_RH_file=str(f3ap_rh_path),
        preregistration_F3AP_RH_sha256=sha(f3ap_rh_path),
        f3ap_rehearsal_tag=f3ap_rh_tag,
        preregistration_F3ABP_RH_file=str(f3abp_rh_path),
        preregistration_F3ABP_RH_sha256=sha(f3abp_rh_path),
        f3abp_rehearsal_tag=f3abp_rh_tag,
        preregistration_P3_CONF_file=str(p3_conf_path),
        preregistration_P3_CONF_sha256=sha(p3_conf_path),
        formal_window_count=len(formal_rows),
        unique_tag_count=len(set(formal_tags)),
        first_arm_counts=first_arm_counts,
        block_permutations=block_permutations,
        order=order_summary,
        program_sha256=sha(Path(__file__)),
    )
    save(dr_path, dr_payload)

    print('R38_P3_F3AP_RH_SHA', sha(f3ap_rh_path), 'tag=', f3ap_rh_tag, flush=True)
    print('R38_P3_F3ABP_RH_SHA', sha(f3abp_rh_path), 'tag=', f3abp_rh_tag, flush=True)
    print('R38_P3_CONF_PREREG_SHA', sha(p3_conf_path), 'rows=', len(formal_rows), 'first_arm=', first_arm_counts, flush=True)
    print('R38_P3_ORDER_REG_SHA', sha(dr_path), flush=True)
    print(
        'R38_P3_SAMPLE_SLOTS',
        [(x['slot'], x['block'], x['bucket'], x['name'], x['repeat'], x['arm'], x['tag']) for x in order_summary[:6]],
        flush=True,
    )


if __name__ == '__main__':
    enroll_p3()
