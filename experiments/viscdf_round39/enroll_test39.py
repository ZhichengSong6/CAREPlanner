#!/usr/bin/env python3
"""Round 39 P3 Test Order Enrollment (TEST_R1, TEST_R2) & DR/test_order_registration.json.

Executed ONLY AFTER Phase A PREREG lock (`PREREG/prereg_lock.json`), `GOALGATE/test_29_screening.json`,
and `PREREG/test_strata_locked.json` are generated.

Design (PLAN_r39.md P3 + TEST_PREREGISTRATION_FINAL.md):
  - 5 qualified arms: F3a' ('F3ap'), F0L, Cand-AV-R, Cand-AV-O3S, Cand-AV-G.
    (EtP v14 excluded per DR-R39-P2-ETP-RULE: 2/6 < 3/6 -> appendix only.)
  - Excludes any INVALID_GENERATION_EXCLUDE test scene automatically.
  - Repeat 1 (TEST_R1): all admitted test scenes in ascending scene index order x 5 arms.
  - Repeat 2 (TEST_R2): all admitted test scenes in ascending scene index order x 5 arms.
  - Within every (repeat, scene) 5-arm block, arm order is uniformly shuffled with a single
    deterministic stream `random.Random(2026112620)`.
  - Logs every admitted test scene .world verification via `common39.log_test_access()`.
  - Freezes:
      * STUDY/viscdf_round39/windows/preregistration_TEST_R1.json
      * STUDY/viscdf_round39/windows/preregistration_TEST_R2.json
      * STUDY/viscdf_round39/DR/test_order_registration.json (at formal=0)

Usage:
  python3 enroll_test39.py             # Enroll TEST_R1 and TEST_R2 AFTER Phase A lock + GOALGATE + strata
  python3 enroll_test39.py --self-test # Synthetic temp-dir unit test (0 real test reads)
"""
import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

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
    FORMAL_LIMIT,
    NONFORMAL_LIMIT,
    OUT as DEFAULT_OUT,
    R34,
    R36,
    R38,
    SEALED_TEST_SCENES,
    SEED,
    STUDY,
    TESTLOG_PATH,
    V8,
    beijing_now,
    freeze,
    log_test_access,
    read,
    save,
    sha,
)
from devc import CHECKS

TEST_ARMS = ('F3ap', 'F0L', 'Cand-AV-R', 'Cand-AV-O3S', 'Cand-AV-G')
ARM_CODE = {
    'F3ap': 'f3ap',
    'F0L': 'f0l',
    'Cand-AV-R': 'cavr',
    'Cand-AV-O3S': 'cavo',
    'Cand-AV-G': 'cavg',
}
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
    'Cand-AV-R': DEFAULT_OUT / 'qualification/R39_Cand-AV-R.json',
    'Cand-AV-O3S': DEFAULT_OUT / 'qualification/R39_Cand-AV-O3S.json',
    'Cand-AV-G': DEFAULT_OUT / 'qualification/R39_Cand-AV-G.json',
}


def tag_for_row(row, attempt=1):
    sc_code = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd', 'nonblocking_box': 'n'}[row['scene']]
    stem = f"c6{10 + row['round']}{row['group'].lower()}{row['case']}{sc_code}{row['repeat']}"
    return stem + (f'retry{attempt - 1}' if attempt > 1 else '')


def make_test_row(
    baseline,
    checks_sha,
    manifest_map,
    *,
    cohort,
    arm,
    scene_rec,
    stratum,
    repeat,
    index,
    test_slot,
    test_block,
):
    fname, native = manifest_map[arm]
    layout = int(scene_rec['layout'])
    if layout in ALL_ORIGINAL_DEV or layout not in SEALED_TEST_SCENES:
        raise RuntimeError(f'Scene {layout} is not in the 29 sealed GEN test scenes!')
    is_p2 = arm != 'F0L'
    group_name = f"r39t{repeat}{ARM_CODE[arm]}{layout:02d}"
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
        case=str(scene_rec['case']).zfill(3),
        scene='baseline',
        repeat=int(repeat),
        formal_repeat=int(repeat),
        group=group_name,
        report_group=cohort,
        report_stack=arm,
        user_stack=arm,
        rehearsal=False,
        deployment_smoke=False,
        generated_scene_index=layout,
        generated_split='test',
        generated_world=str(scene_rec['world']),
        generated_world_sha256=scene_rec['world_sha256'],
        generated_obstacles=scene_rec['obstacles'],
        generated_category=scene_rec['category'],
        generated_version='R39-sealed-test',
        GEN_C_passed=True,
        generated_manifest_sha256=checks_sha,
        native_record=fname,
        runtime_build_dir=str(Path(native['source_tree']).parent),
        planning_file_trace=True,
        known_map_diagnostic=False,
        source_scene=layout,
        channel_intended_band=None,
        channel_actual_band=None,
        index=int(index),
        test_slot=int(test_slot),
        test_block=int(test_block),
        test_layout_name=f'{layout:02d}',
        difficulty_stratum=stratum,
        goal_gate_verdict=scene_rec['verdict'],
        q_goal_exceeds_native_limit=bool(scene_rec['verdict'] == 'CLAMP_AND_EVAL'),
        q_goal_eval=scene_rec.get('q_goal_eval'),
        f3b_guidance=False,
        p2_occupied_metric_qp=is_p2,
        p2_trust_region_fix=is_p2,
    )


def enroll_test(out_dir: Path = DEFAULT_OUT, *, testlog_path=TESTLOG_PATH, check_packages=True):
    out_dir = Path(out_dir)

    # 1. Verify PREREG lock exists and wall clock is strictly after lock
    lock_path = out_dir / 'PREREG/prereg_lock.json'
    if not lock_path.is_file():
        raise RuntimeError(f'Missing PREREG lock: {lock_path}')
    lock = read(lock_path)
    if time.time_ns() <= int(lock['prereg_locked_wall_ns']):
        raise RuntimeError('Clock violation vs PREREG lock')

    # 2. Verify formal == 0 and no TEST_R1/TEST_R2 starts have occurred
    lc = read(out_dir / 'LC/round39.json')
    if int(lc.get('formal', 0)) != 0:
        raise RuntimeError(f'Test order registration must occur at formal=0; found LC={lc}')
    starts_path = out_dir / 'windows/starts.jsonl'
    if starts_path.is_file():
        for ln in starts_path.read_text(encoding='utf-8').splitlines():
            if ln.strip() and 'r39t' in json.loads(ln).get('tag', ''):
                raise RuntimeError(f'Found existing test start before enrollment: {ln}')

    # 3. Verify protected packages intact
    if check_packages:
        for label, mpath, exp_n in (
            ('v8', V8, 94),
            ('v9', R36 / 'PKG/v9/manifest.json', 104),
            ('v10', R36 / 'PKG/v10/manifest.json', 120),
        ):
            rows = read(mpath)['outputs']
            if len(rows) != exp_n or any(sha(r['file']) != r['sha256'] for r in rows):
                raise RuntimeError(f'Protected {label} manifest check failed before test enrollment')

    # 4. Verify all 5 participating arm manifests, 26 binaries/arm, and qualification receipts; confirm EtP excluded
    manifest_map = {}
    manifest_shas = {}
    qual_shas = {}
    for arm, (fname, expected_sha) in EXPECTED_MANIFESTS.items():
        mp = out_dir / 'c' / fname
        if not mp.is_file():
            raise RuntimeError(f'Missing manifest for {arm}: {mp}')
        h = sha(mp)
        if h != expected_sha:
            raise RuntimeError(f'Manifest SHA mismatch for {arm}: {h} != {expected_sha}')
        native = read(mp)
        rbd = Path(native['source_tree']).parent
        if not (rbd / 'tree').is_dir() or not (rbd / 'native/local_sparse_scp_planner_node').is_file():
            raise RuntimeError(f'Missing runtime assets for {arm}: {rbd}')
        if arm == 'Cand-AV-O3S':
            cache = Path(native['av_o3s_native_cache'])
            if not (cache / 'oracle_cache/care_a1_5adbb19e41f9ddc4d481.so').is_file():
                raise RuntimeError(f'Missing Cand-AV-O3S prebuilt O3 .so in {cache}')
        for rel, entry in native['binaries'].items():
            bp = Path(entry['file'])
            if not bp.is_file() or sha(bp) != entry['sha256']:
                raise RuntimeError(f'Binary mismatch for {arm} {rel}')
        qp = QUAL_RECEIPTS[arm]
        if not qp.is_file():
            raise RuntimeError(f'Missing qualification receipt for {arm}: {qp}')
        qdoc = read(qp)
        if qdoc.get('qualified') is not True or qdoc.get('native_manifest_sha256') != h:
            raise RuntimeError(f'Qualification receipt invalid for {arm}: {qp}')
        manifest_map[arm] = (fname, native)
        manifest_shas[arm] = dict(file=str(mp), filename=fname, sha256=h, source_tree=native['source_tree'])
        qual_shas[arm] = dict(file=str(qp), sha256=sha(qp))

    etp_q = read(DEFAULT_OUT / 'qualification/R39_EtP.json')
    if etp_q.get('verdict') != 'EXCLUDE_APPENDIX_ONLY' or etp_q.get('qualified') is not False:
        raise RuntimeError(f'Unexpected EtP qualification receipt: {etp_q}')

    # 5. Read GOALGATE & locked strata, verify every admitted world SHA with TESTLOG
    gg_path = out_dir / 'GOALGATE/test_29_screening.json'
    st_path = out_dir / 'PREREG/test_strata_locked.json'
    gg = read(gg_path)
    st = read(st_path)
    admitted = sorted((s for s in gg['scenes'] if s.get('admitted')), key=lambda s: int(s['layout']))
    excluded = sorted((s for s in gg['scenes'] if not s.get('admitted')), key=lambda s: int(s['layout']))
    if len(admitted) != st['admitted_scenes_count']:
        raise RuntimeError('Mismatch between GOALGATE admitted scenes and test_strata_locked.json')
    stratum_by_layout = {int(k): v for k, v in st['stratum_by_layout'].items()}

    for s in admitted:
        wp = Path(s['world'])
        wsha = sha(wp)
        log_test_access(
            'enroll_test39',
            wp,
            'p3_test_order_enrollment_world_verify',
            file_sha256=wsha,
            log_path=testlog_path,
        )
        if wsha != s['world_sha256']:
            raise RuntimeError(f'Admitted test world SHA changed for GEN/{s["name"]}')

    # 6. Build Repeat 1 (TEST_R1) and Repeat 2 (TEST_R2) schedules with single RNG(2026112620)
    baseline = read(STUDY / 'viscdf_round22/windows/preregistration.json')['rows'][9]
    checks_sha = sha(CHECKS)
    rng = random.Random(SEED)

    per_repeat_rows = {1: [], 2: []}
    block_permutations = []
    all_tags = []
    first_arm_counts = {1: {a: 0 for a in TEST_ARMS}, 2: {a: 0 for a in TEST_ARMS}}

    for repeat in (1, 2):
        cohort = f'TEST_R{repeat}'
        for block_idx, s in enumerate(admitted, start=1):
            layout = int(s['layout'])
            arms = list(TEST_ARMS)
            rng.shuffle(arms)
            first_arm_counts[repeat][arms[0]] += 1
            block_permutations.append(
                dict(
                    cohort=cohort,
                    repeat=repeat,
                    block=block_idx,
                    layout=layout,
                    name=s['name'],
                    case=s['case'],
                    stratum=stratum_by_layout[layout],
                    goal_gate_verdict=s['verdict'],
                    arm_order=list(arms),
                )
            )
            for arm in arms:
                idx = len(per_repeat_rows[repeat])
                slot = idx + 1
                row = make_test_row(
                    baseline,
                    checks_sha,
                    manifest_map,
                    cohort=cohort,
                    arm=arm,
                    scene_rec=s,
                    stratum=stratum_by_layout[layout],
                    repeat=repeat,
                    index=idx,
                    test_slot=slot,
                    test_block=block_idx,
                )
                tag = tag_for_row(row, 1)
                all_tags.append(tag)
                per_repeat_rows[repeat].append(row)

    total_formal = len(per_repeat_rows[1]) + len(per_repeat_rows[2])
    if len(all_tags) != len(set(all_tags)):
        raise RuntimeError('Duplicate tags generated across TEST_R1 / TEST_R2!')
    if total_formal > FORMAL_LIMIT:
        raise RuntimeError(f'Planned formal windows ({total_formal}) exceed FORMAL_LIMIT ({FORMAL_LIMIT})!')

    # 7. Freeze preregistration_TEST_R1.json & preregistration_TEST_R2.json
    prereg_paths = {}
    prereg_shas = {}
    for repeat in (1, 2):
        cohort = f'TEST_R{repeat}'
        p = out_dir / 'windows' / f'preregistration_{cohort}.json'
        freeze(
            p,
            dict(
                round=39,
                cohort=cohort,
                repeat=repeat,
                seed=SEED,
                arms=list(TEST_ARMS),
                admitted_scenes=[int(s['layout']) for s in admitted],
                excluded_scenes=[int(s['layout']) for s in excluded],
                blocks=len(admitted),
                windows_per_arm=len(admitted),
                total_windows=len(per_repeat_rows[repeat]),
                within_block_randomization='random.Random(2026112620).shuffle([F3ap, F0L, Cand-AV-R, Cand-AV-O3S, Cand-AV-G]) per block (R1 then R2)',
                first_arm_counts=first_arm_counts[repeat],
                prereg_lock_sha256=sha(lock_path),
                goalgate_file=str(gg_path),
                goalgate_sha256=sha(gg_path),
                strata_file=str(st_path),
                strata_sha256=sha(st_path),
                arm_manifests=manifest_shas,
                formal_start_limit=FORMAL_LIMIT,
                non_motion_start_limit=NONFORMAL_LIMIT,
                rows=per_repeat_rows[repeat],
            ),
        )
        prereg_paths[cohort] = str(p)
        prereg_shas[cohort] = sha(p)

    # 8. Write DR/test_order_registration.json
    dr_path = out_dir / 'DR/test_order_registration.json'
    dr_doc = dict(
        id='DR-R39-P3-ORDER',
        round=39,
        stage='P3',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        seed=SEED,
        arms=list(TEST_ARMS),
        etp_v14_excluded=True,
        etp_v14_exclusion_receipt=str(DEFAULT_OUT / 'qualification/R39_EtP.json'),
        etp_v14_exclusion_sha256=sha(DEFAULT_OUT / 'qualification/R39_EtP.json'),
        lc_at_registration=lc,
        formal_starts_at_registration=0,
        prereg_lock_file=str(lock_path),
        prereg_lock_sha256=sha(lock_path),
        goalgate_file=str(gg_path),
        goalgate_sha256=sha(gg_path),
        strata_file=str(st_path),
        strata_sha256=sha(st_path),
        admitted_scene_count=len(admitted),
        excluded_scene_count=len(excluded),
        admitted_scenes=[int(s['layout']) for s in admitted],
        excluded_scenes=[int(s['layout']) for s in excluded],
        strata_counts=st['counts'],
        windows_per_repeat=len(per_repeat_rows[1]),
        total_formal_windows=total_formal,
        unique_tags_verified=len(all_tags),
        arm_manifests=manifest_shas,
        arm_qualifications=qual_shas,
        preregistration_TEST_R1_file=prereg_paths['TEST_R1'],
        preregistration_TEST_R1_sha256=prereg_shas['TEST_R1'],
        preregistration_TEST_R2_file=prereg_paths['TEST_R2'],
        preregistration_TEST_R2_sha256=prereg_shas['TEST_R2'],
        first_arm_counts=first_arm_counts,
        block_permutations=block_permutations,
        program_sha256=sha(Path(__file__)),
    )
    save(dr_path, dr_doc)
    print(
        f'TEST_ORDER_ENROLLED admitted={len(admitted)} excluded={len(excluded)} '
        f'per_repeat={len(per_repeat_rows[1])} total_formal={total_formal} '
        f'R1_sha={prereg_shas["TEST_R1"][:16]} R2_sha={prereg_shas["TEST_R2"][:16]} '
        f'DR_sha={sha(dr_path)[:16]}',
        flush=True,
    )
    return dr_doc


def run_self_test():
    """Unit-test enroll_test() on synthetic temp data with ZERO real test-scene reads."""
    with tempfile.TemporaryDirectory(prefix='r39_enroll_selftest_') as td:
        tmp = Path(td)
        (tmp / 'c').mkdir(parents=True)
        for arm, (fname, _) in EXPECTED_MANIFESTS.items():
            (tmp / 'c' / fname).write_bytes((DEFAULT_OUT / 'c' / fname).read_bytes())
        save(tmp / 'LC/round39.json', dict(formal=0, nonformal=9, pending=0))
        lock_ns = time.time_ns() - 1_000_000_000
        save(tmp / 'PREREG/prereg_lock.json', dict(prereg_locked_wall_ns=lock_ns, test_file_access_count_at_lock=0))

        fake_world = tmp / 'fake.world'
        fake_world.write_text('<sdf version="1.6"><world name="default"></world></sdf>\n', encoding='utf-8')
        wsha = sha(fake_world)
        fake_scenes = []
        strata_map = {}
        for i, lay in enumerate(SEALED_TEST_SCENES[:4]):
            admitted = i < 3  # 3 admitted, 1 excluded
            fake_scenes.append(
                dict(
                    layout=lay,
                    name=f'{lay:02d}',
                    case='019',
                    category='detour' if i % 2 == 0 else 'nonblocking',
                    world=str(fake_world),
                    world_sha256=wsha,
                    obstacles=[],
                    verdict='PASS_IN_BOUNDS' if admitted else 'INVALID_GENERATION_EXCLUDE',
                    admitted=admitted,
                    q_goal_eval=[0.0] * 7 if admitted else None,
                )
            )
            if admitted:
                strata_map[str(lay)] = 'Hard' if i % 2 == 0 else 'Easy'

        save(tmp / 'GOALGATE/test_29_screening.json', dict(scenes=fake_scenes))
        save(
            tmp / 'PREREG/test_strata_locked.json',
            dict(
                admitted_scenes_count=3,
                counts=dict(Hard=2, Easy=1),
                stratum_by_layout=strata_map,
            ),
        )
        fake_log = tmp / 'TESTLOG/test_file_access.jsonl'
        dr = enroll_test(tmp, testlog_path=fake_log, check_packages=False)
        assert dr['admitted_scene_count'] == 3 and dr['excluded_scene_count'] == 1
        assert dr['windows_per_repeat'] == 15 and dr['total_formal_windows'] == 30
        assert dr['formal_starts_at_registration'] == 0
        r1 = read(tmp / 'windows/preregistration_TEST_R1.json')
        r2 = read(tmp / 'windows/preregistration_TEST_R2.json')
        assert len(r1['rows']) == 15 and len(r2['rows']) == 15
        assert all(row['generated_split'] == 'test' for row in r1['rows'] + r2['rows'])
        assert len({tag_for_row(row, 1) for row in r1['rows'] + r2['rows']}) == 30
        log_rows = [json.loads(ln) for ln in fake_log.read_text(encoding='utf-8').splitlines() if ln.strip()]
        assert sum(1 for r in log_rows if r.get('kind') == 'test_file_access') == 3
        print('ENROLL_TEST_SELF_TEST_PASS admitted=3 excluded=1 windows=15x2=30', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Round 39 P3 Test Order Enrollment (TEST_R1, TEST_R2)')
    ap.add_argument('--self-test', action='store_true', help='Run synthetic temp-dir unit test (0 real test reads)')
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        enroll_test()


if __name__ == '__main__':
    main()
