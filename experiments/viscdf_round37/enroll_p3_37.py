#!/usr/bin/env python3
"""Enroll Round 37 P3 rehearsals (F3B_RH, F3AB_RH) and 90-window formal evaluation order (P3_EVAL).

Block order (30 blocks x 3 arms = 90 formal windows):
  - Blocks  1..8 : 4 hard original dev scenes (06, 19, 26, 39) x 2 reps (rep1 then rep2)
  - Blocks  9..14: 6 simple dev scenes (04, 16, 17, 20, 25, 36) x 1 rep
  - Blocks 15..30: 16 dev-C variants (1061-1064, 1191-1194, 1261-1264, 1391-1394) x 1 rep

Within EVERY (scene, rep) block, arm order over [F0L, F3b, F3ab] is randomized
deterministically with random.Random(2026112620).

Outputs:
  - STUDY/viscdf_round37/windows/preregistration_F3B_RH.json
  - STUDY/viscdf_round37/windows/preregistration_F3AB_RH.json
  - STUDY/viscdf_round37/windows/preregistration_P3_EVAL.json
  - STUDY/viscdf_round37/DR/p3_order_registration.json
"""
import random
import sys
import time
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
    NONFORMAL_LIMIT,
    OUT,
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

P3_ARMS = ('F0L', 'F3b', 'F3ab')
ARM_CODE = {
    'F0L': 'f0l',
    'F3b': 'f3b',
    'F3ab': 'f3ab',
}
EXPECTED_MANIFESTS = {
    'F0L': ('native_F0L_scope2.json', '34d54e81'),
    'F3b': ('native_F3b_scope2.json', 'e3cfd882'),
    'F3ab': ('native_F3ab_scope2.json', '7d7ff544'),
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
        experiment_round=37,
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
        generated_version='R37-development-only',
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
        f3b_guidance=bool(arm in ('F3b', 'F3ab')),
        p2_occupied_metric_qp=bool(arm == 'F3ab'),
    )


def enroll_p3():
    # 1. Verify zero P3 starts have occurred prior to order registration
    starts_path = OUT / 'windows/starts.jsonl'
    if starts_path.is_file():
        for line in starts_path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            import json
            tag = json.loads(line).get('tag', '')
            if tag.startswith(('c642r37p3', 'c642r37f3b', 'c642r37f3ab')):
                raise RuntimeError(f'P3 order registration must precede all P3 windows; found {tag}')

    # 2. Verify V8 protected manifest intact
    v8_rows = read(V8)['outputs']
    if len(v8_rows) != 94 or any(sha(r['file']) != r['sha256'] for r in v8_rows):
        raise RuntimeError('Protected v8 manifest check failed before P3 enrollment')

    # 3. Verify all 3 arm manifests match frozen/registered SHA prefixes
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
        rbd = Path(native['source_tree']).parent
        if not (rbd / 'tree').is_dir() or not (rbd / 'native/local_sparse_scp_planner_node').is_file():
            raise RuntimeError(f'Missing runtime_build_dir assets for {arm}: {rbd}')
        manifest_map[arm] = (fname, native)
        manifest_shas[arm] = dict(file=str(mp), sha256=h, source_tree=native['source_tree'])

    # 4. Read verified P3 dev scene catalog (30 blocks)
    cat_path = OUT / 'P3/dev_scene_catalog.json'
    cat_sha = sha(cat_path)
    cat = read(cat_path)
    windows = cat['windows']
    if len(windows) != 30 or cat.get('no_test_scenes_accessed') is not True:
        raise RuntimeError(f'Invalid dev_scene_catalog.json: count={len(windows)}')

    hard_blocks = [w for w in windows if w['bucket'] == 'hard_original']
    simple_blocks = [w for w in windows if w['bucket'] == 'simple_dev']
    devc_blocks = [w for w in windows if w['bucket'] == 'dev_c_variant']
    if len(hard_blocks) != 8 or len(simple_blocks) != 6 or len(devc_blocks) != 16:
        raise RuntimeError(
            f'Unexpected bucket counts: hard={len(hard_blocks)} simple={len(simple_blocks)} devc={len(devc_blocks)}'
        )

    # Verify exact expected block layout ordering inside each bucket
    expected_hard = [(l, r) for r in (1, 2) for l in HARD_ORIGINAL_DEV]
    expected_simple = [(l, 1) for l in SIMPLE_DEV]
    expected_devc = [(l, 1) for l in DEVC_VARIANTS]
    if [(w['layout'], w['repeat']) for w in hard_blocks] != expected_hard:
        raise RuntimeError('Hard original block order mismatch')
    if [(w['layout'], w['repeat']) for w in simple_blocks] != expected_simple:
        raise RuntimeError('Simple dev block order mismatch')
    if [(w['layout'], w['repeat']) for w in devc_blocks] != expected_devc:
        raise RuntimeError('Dev-C variant block order mismatch')

    # Ordered 30 blocks: 8 hard -> 6 simple -> 16 dev-C (truncation-from-back safe per PLAN_r37.md)
    ordered_blocks = hard_blocks + simple_blocks + devc_blocks
    scene04_block = next(w for w in simple_blocks if w['layout'] == 4)

    baseline = read(STUDY / 'viscdf_round22/windows/preregistration.json')['rows'][9]
    checks_sha = sha(CHECKS)

    # 5. Build rehearsal preregistrations (Scene 04)
    f3b_rh_row = make_row(
        baseline,
        checks_sha,
        manifest_map,
        cohort='F3B_RH',
        arm='F3b',
        block=scene04_block,
        group_name='r37f3brh',
        repeat=1,
        rehearsal='R-F3b',
        index=0,
        p3_slot=0,
        p3_block=0,
        p3_bucket='rehearsal',
    )
    f3ab_rh_row = make_row(
        baseline,
        checks_sha,
        manifest_map,
        cohort='F3AB_RH',
        arm='F3ab',
        block=scene04_block,
        group_name='r37f3abrh',
        repeat=1,
        rehearsal='R-F3ab',
        index=0,
        p3_slot=0,
        p3_block=0,
        p3_bucket='rehearsal',
    )
    f3b_rh_tag = tag_for(f3b_rh_row, 1)
    f3ab_rh_tag = tag_for(f3ab_rh_row, 1)
    if f3b_rh_tag != 'c642r37f3brh019e1':
        raise RuntimeError(f'Unexpected F3B_RH tag: {f3b_rh_tag}')
    if f3ab_rh_tag != 'c642r37f3abrh019e1':
        raise RuntimeError(f'Unexpected F3AB_RH tag: {f3ab_rh_tag}')

    # 6. Build 90-window formal P3_EVAL schedule with per-block randomized [F0L, F3b, F3ab]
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
            group_name = f"r37p3{ARM_CODE[arm]}{blk['layout']}"
            row = make_row(
                baseline,
                checks_sha,
                manifest_map,
                cohort='P3_EVAL',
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

    if len(formal_rows) != 90:
        raise RuntimeError(f'Expected 90 formal rows, got {len(formal_rows)}')
    formal_tags = [x['tag'] for x in order_summary]
    all_new_tags = [f3b_rh_tag, f3ab_rh_tag] + formal_tags
    if len(set(formal_tags)) != 90 or len(set(all_new_tags)) != 92:
        raise RuntimeError('Duplicate P3 tags detected!')
    existing_dirs = {p.name for p in (OUT / 'windows').iterdir() if p.is_dir() and p.name.startswith('c642')}
    overlap = set(all_new_tags) & existing_dirs
    if overlap:
        raise RuntimeError(f'P3 tags collide with existing windows: {sorted(overlap)[:5]}')

    # Verify balanced arm counts across all buckets
    for arm in P3_ARMS:
        arm_rows = [r for r in formal_rows if r['user_stack'] == arm]
        if len(arm_rows) != 30:
            raise RuntimeError(f'Expected 30 rows for {arm}, got {len(arm_rows)}')
        if sum(r['p3_bucket'] == 'hard_original' for r in arm_rows) != 8:
            raise RuntimeError(f'Arm {arm} hard_original count != 8')
        if sum(r['p3_bucket'] == 'simple_dev' for r in arm_rows) != 6:
            raise RuntimeError(f'Arm {arm} simple_dev count != 6')
        if sum(r['p3_bucket'] == 'dev_c_variant' for r in arm_rows) != 16:
            raise RuntimeError(f'Arm {arm} dev_c_variant count != 16')

    # 7. Write preregistration files (immutable freeze)
    f3b_rh_path = OUT / 'windows/preregistration_F3B_RH.json'
    f3ab_rh_path = OUT / 'windows/preregistration_F3AB_RH.json'
    p3_eval_path = OUT / 'windows/preregistration_P3_EVAL.json'

    freeze(
        f3b_rh_path,
        dict(
            round=37,
            cohort='F3B_RH',
            seed=SEED,
            dev_scene_catalog_file=str(cat_path),
            dev_scene_catalog_sha256=cat_sha,
            native_manifest='native_F3b_scope2.json',
            native_manifest_sha256=manifest_shas['F3b']['sha256'],
            formal_start_limit=FORMAL_LIMIT,
            non_motion_start_limit=NONFORMAL_LIMIT,
            no_test=True,
            rows=[f3b_rh_row],
        ),
    )
    freeze(
        f3ab_rh_path,
        dict(
            round=37,
            cohort='F3AB_RH',
            seed=SEED,
            dev_scene_catalog_file=str(cat_path),
            dev_scene_catalog_sha256=cat_sha,
            native_manifest='native_F3ab_scope2.json',
            native_manifest_sha256=manifest_shas['F3ab']['sha256'],
            formal_start_limit=FORMAL_LIMIT,
            non_motion_start_limit=NONFORMAL_LIMIT,
            no_test=True,
            rows=[f3ab_rh_row],
        ),
    )
    freeze(
        p3_eval_path,
        dict(
            round=37,
            cohort='P3_EVAL',
            seed=SEED,
            arms=list(P3_ARMS),
            blocks=30,
            windows_per_arm=30,
            total_windows=90,
            block_order_policy='hard_original(8: 06/19/26/39 rep1 then rep2) -> simple_dev(6: 04/16/17/20/25/36) -> dev_c_variant(16: 1061..1394)',
            within_block_randomization='random.Random(2026112620).shuffle([F0L, F3b, F3ab]) per block',
            dev_scene_catalog_file=str(cat_path),
            dev_scene_catalog_sha256=cat_sha,
            arm_manifests=manifest_shas,
            formal_start_limit=FORMAL_LIMIT,
            non_motion_start_limit=NONFORMAL_LIMIT,
            no_test=True,
            rows=formal_rows,
        ),
    )

    # 8. Write DR/p3_order_registration.json BEFORE any P3 launch
    lc = read(OUT / 'LC/round37.json')
    dr_path = OUT / 'DR/p3_order_registration.json'
    dr_payload = dict(
        id='DR-R37-P3-01',
        stage='P3',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        round=37,
        seed=SEED,
        development_only=True,
        no_test_scenes_accessed=True,
        decision_record=dict(
            choice=(
                'Order the 30 P3 blocks as 8 hard original blocks (06/19/26/39 rep1 then rep2) -> '
                '6 simple dev blocks (04/16/17/20/25/36) -> 16 dev-C variant blocks (1061..1394), '
                'randomizing [F0L, F3b, F3ab] within every (scene, rep) block via random.Random(2026112620).'
            ),
            reason=(
                'PLAN_r37.md specifies truncation from the back if disk or time runs short; placing hard originals '
                'and simple dev scenes first secures the primary hard-scene acceptance criterion (>=3/8) and '
                'simple-scene non-regression check earliest, while preserving strict within-block synchronous '
                '3-arm randomization across all 30 blocks.'
            ),
            impact=(
                'All 90 windows remain strictly synchronous and randomized within every (scene, rep) block; '
                'exact preregistration_P3_EVAL.json SHA-256 is frozen before any P3 launch.'
            ),
        ),
        lc_at_registration=lc,
        p3_formal_starts_at_registration=0,
        p3_rehearsal_starts_at_registration=0,
        v8_manifest_sha256=sha(V8),
        dev_scene_catalog_file=str(cat_path),
        dev_scene_catalog_sha256=cat_sha,
        arm_manifests=manifest_shas,
        preregistration_F3B_RH_file=str(f3b_rh_path),
        preregistration_F3B_RH_sha256=sha(f3b_rh_path),
        f3b_rehearsal_tag=f3b_rh_tag,
        preregistration_F3AB_RH_file=str(f3ab_rh_path),
        preregistration_F3AB_RH_sha256=sha(f3ab_rh_path),
        f3ab_rehearsal_tag=f3ab_rh_tag,
        preregistration_P3_EVAL_file=str(p3_eval_path),
        preregistration_P3_EVAL_sha256=sha(p3_eval_path),
        formal_window_count=len(formal_rows),
        unique_tag_count=len(set(formal_tags)),
        block_permutations=block_permutations,
        order=order_summary,
        program_sha256=sha(Path(__file__)),
    )
    save(dr_path, dr_payload)

    print('R37_P3_F3B_RH_SHA', sha(f3b_rh_path), 'tag=', f3b_rh_tag, flush=True)
    print('R37_P3_F3AB_RH_SHA', sha(f3ab_rh_path), 'tag=', f3ab_rh_tag, flush=True)
    print('R37_P3_EVAL_PREREG_SHA', sha(p3_eval_path), 'rows=', len(formal_rows), flush=True)
    print('R37_P3_ORDER_REG_SHA', sha(dr_path), flush=True)
    print('R37_P3_SAMPLE_SLOTS', [(x['slot'], x['block'], x['bucket'], x['name'], x['arm'], x['tag']) for x in order_summary[:6]], flush=True)


if __name__ == '__main__':
    enroll_p3()
