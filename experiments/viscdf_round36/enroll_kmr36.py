"""Generate and preregister the Round 36 KM-R 12-window order and scene 04 rehearsal."""
import random
import shutil
import time
from pathlib import Path

from common36 import CODE, OUT, R35, SEED, freeze, read, save, sha
from enroll import read_variants, scene
from reuse35 import adapted

FORMAL_ORIGINALS = (6, 19, 26, 39)
FORMAL_VARIANTS = (1061, 1191, 1192, 1393)
REHEARSAL_LAYOUT = 4


def copy_verified(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copyfile(src, dst)
    if sha(dst) != sha(src):
        raise RuntimeError(f'Frozen reference mismatch: {dst} != {src}')


def build_kmr_row(roster, cohort, desc, route_info, key, repeat, rehearsal=False, block=None):
    row = roster.plan(cohort, 'F0L-KMR', desc, key, repeat, rehearsal=rehearsal, trace=True)
    row.update(
        group='r36' + key,
        experiment_round=36,
        generated_version='R36-development-only',
        formal_repeat=repeat,
        report_stack='F0L',
        user_stack='F0L-KMR',
        known_map_diagnostic=True,
        kmr_route_diagnostic=True,
        diagnostic_only=True,
        not_a_candidate=True,
        kmr_block=block,
        kmr_layout_name=route_info['name'],
        kmr_route_rule=route_info['rule'],
        kmr_route_truncated=bool(route_info['truncated']),
        kmr_route_file=route_info['route_file'],
        kmr_route_sha256=route_info['route_sha256'],
    )
    return row


def enroll_kmr():
    # Ensure frozen Round 35 KM observer geometry receipt is copied and verified into Round 36
    copy_verified(R35 / 'DA/KM_observer_geometry.json', OUT / 'DA/KM_observer_geometry.json')

    selection_path = OUT / 'KMR/route_selection.json'
    selection = read(selection_path)
    excluded = set(selection['excluded_layouts'])
    formal_by_layout = {r['layout']: r for r in selection['formal_routes']}
    rehearsal_info = selection['rehearsal_route']

    # Verify route files on disk match route_selection.json SHA-256
    for r in [*selection['formal_routes'], rehearsal_info]:
        if sha(Path(r['route_file'])) != r['route_sha256']:
            raise RuntimeError(f'Route file SHA mismatch for layout {r["layout"]}')

    # Adapt enroll.plan to recognize F0L-KMR -> native_F0L_KMR.json
    roster = adapted(
        'enroll',
        [
            (
                "'F0L-KM':'native_F0L_KM.json',",
                "'F0L-KM':'native_F0L_KM.json',\n        'F0L-KMR':'native_F0L_KMR.json',",
            ),
            (
                "report_stack='F0L' if mode=='F0L-KM' else mode",
                "report_stack='F0L' if mode in ('F0L-KM','F0L-KMR') else mode",
            ),
            (
                "known_map_diagnostic=mode=='F0L-KM'",
                "known_map_diagnostic=mode in ('F0L-KM','F0L-KMR')",
            ),
        ],
        OUT=OUT,
    )

    originals = {i: scene(i) for i in (*FORMAL_ORIGINALS, REHEARSAL_LAYOUT)}
    variants = {v['index']: v for v in read_variants()}
    descs = {**originals, **variants}

    # Block 1 = 4 original layouts + 4 failed variants (shuffled with SEED)
    # Block 2 = 4 original layouts (shuffled sequentially with the same SEED RNG)
    rng = random.Random(SEED)
    block1_layouts = [i for i in (*FORMAL_ORIGINALS, *FORMAL_VARIANTS) if i not in excluded]
    block2_layouts = [i for i in FORMAL_ORIGINALS if i not in excluded]
    rng.shuffle(block1_layouts)
    rng.shuffle(block2_layouts)

    formal_rows = []
    for layout in block1_layouts:
        r = build_kmr_row(
            roster, 'KMR', descs[layout], formal_by_layout[layout],
            key=f'kmr{layout}', repeat=1, rehearsal=False, block=1,
        )
        formal_rows.append(r)
    for layout in block2_layouts:
        r = build_kmr_row(
            roster, 'KMR', descs[layout], formal_by_layout[layout],
            key=f'kmr{layout}', repeat=2, rehearsal=False, block=2,
        )
        formal_rows.append(r)

    for idx, r in enumerate(formal_rows):
        r['index'] = idx

    # Verify all tags are unique (exact run_round11_b.tag_for formula for round >= 12)
    def tag_for(r, attempt=1):
        sc_code = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd'}[r['scene']]
        stem = f"c6{10 + r['round']}{r['group'].lower()}{r['case']}{sc_code}{r['repeat']}"
        return stem + (f'retry{attempt - 1}' if attempt > 1 else '')

    tags = [tag_for(r, 1) for r in formal_rows]
    if len(set(tags)) != len(tags):
        raise RuntimeError(f'Duplicate KMR formal tags: {tags}')

    kmr_reg_path = OUT / 'windows/preregistration_KMR.json'
    kmr_payload = dict(
        round=36,
        cohort='KMR',
        seed=SEED,
        diagnostic_only=True,
        not_a_candidate=True,
        excluded_layouts=sorted(excluded),
        block1_layouts=block1_layouts,
        block2_layouts=block2_layouts,
        route_selection_sha256=sha(selection_path),
        native_manifest='native_F0L_KMR.json',
        native_manifest_sha256=sha(OUT / 'c/native_F0L_KMR.json'),
        formal_start_limit=148,
        non_motion_start_limit=8,
        no_test=True,
        rows=formal_rows,
    )
    freeze(kmr_reg_path, kmr_payload)

    # Rehearsal preregistration (scene 04)
    rh_row = build_kmr_row(
        roster, 'KMR_RH', originals[REHEARSAL_LAYOUT], rehearsal_info,
        key='rhkr', repeat=1, rehearsal='R-KMR', block=0,
    )
    rh_row['index'] = 0
    rh_tag = tag_for(rh_row, 1)
    kmr_rh_path = OUT / 'windows/preregistration_KMR_RH.json'
    kmr_rh_payload = dict(
        round=36,
        cohort='KMR_RH',
        seed=SEED,
        diagnostic_only=True,
        not_a_candidate=True,
        route_selection_sha256=sha(selection_path),
        native_manifest='native_F0L_KMR.json',
        native_manifest_sha256=sha(OUT / 'c/native_F0L_KMR.json'),
        formal_start_limit=148,
        non_motion_start_limit=8,
        no_test=True,
        rows=[rh_row],
    )
    freeze(kmr_rh_path, kmr_rh_payload)

    # Register SHA-256 in DR/kmr_order_registration.json
    order_summary = [
        dict(
            slot=i + 1,
            index=r['index'],
            block=r['kmr_block'],
            repeat=r['formal_repeat'],
            layout=r['generated_scene_index'],
            name=r['kmr_layout_name'],
            case=r['case'],
            rule=r['kmr_route_rule'],
            truncated=r['kmr_route_truncated'],
            route_sha256=r['kmr_route_sha256'],
            tag=tag_for(r, 1),
        )
        for i, r in enumerate(formal_rows)
    ]
    v9_manifest = OUT / 'PKG/v9/manifest.json'
    dr_path = OUT / 'DR/kmr_order_registration.json'
    dr_record = dict(
        wall_ns=time.time_ns(),
        round=36,
        seed=SEED,
        shuffle_convention='Single random.Random(2026112620) instance: rng.shuffle(block1) then rng.shuffle(block2)',
        diagnostic_only=True,
        preregistration_KMR_file=str(kmr_reg_path),
        preregistration_KMR_sha256=sha(kmr_reg_path),
        preregistration_KMR_RH_file=str(kmr_rh_path),
        preregistration_KMR_RH_sha256=sha(kmr_rh_path),
        rehearsal_tag=rh_tag,
        route_selection_sha256=sha(selection_path),
        native_F0L_KMR_sha256=sha(OUT / 'c/native_F0L_KMR.json'),
        v9_manifest_sha256=sha(v9_manifest),
        excluded_layouts=sorted(excluded),
        formal_window_count=len(formal_rows),
        order=order_summary,
        program_sha256=sha(Path(__file__)),
    )
    save(dr_path, dr_record)

    print('KMR_PREREG_SHA', sha(kmr_reg_path), 'rows=', len(formal_rows), flush=True)
    print('KMR_RH_PREREG_SHA', sha(kmr_rh_path), 'tag=', rh_tag, flush=True)
    print('KMR_ORDER_REG_SHA', sha(dr_path), flush=True)
    for row in order_summary:
        print(f'  slot={row["slot"]:2d} block={row["block"]} rep={row["repeat"]} '
              f'layout={row["layout"]:4d} ({row["name"]:5s}) case={row["case"]} '
              f'rule={row["rule"]} tag={row["tag"]}', flush=True)


if __name__ == '__main__':
    enroll_kmr()
