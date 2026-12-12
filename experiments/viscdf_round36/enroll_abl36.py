"""Register Round 36 revised 4-arm ablation order (AV-O3 -> AV-O3S) and ABL_R1/ABL_R2 preregistrations."""
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import time

from common36 import CODE, OUT, R35, SEED, TMP, freeze, read, save, sha
from enroll import read_variants
from reuse35 import adapted

BEIJING = timezone(timedelta(hours=8))

ORIG_ORDER_SHA = 'f273ae223c64885b04312e41991eb8fe6724bd01301d69b71c89622a48cad6d0'
EXPECTED_MANIFESTS = {
    'F0L': ('native_F0L_scope2.json', '34d54e81'),
    'AV-R': ('native_AV-R_scope2.json', 'cc0d8d23'),
    'AV-G': ('native_AV-G_scope2.json', 'd932f360'),
    'AV-O3S': ('native_AV-O3S_scope2.json', 'e10b304c'),
}
ARM_CODE = {
    'F0L': 'af',
    'AV-R': 'ar',
    'AV-G': 'ag',
    'AV-O3S': 'ao',
}


def tag_for(row, attempt=1):
    scene = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd', 'nonblocking_box': 'n'}[row['scene']]
    stem = f"c6{10 + row['round']}{row['group'].lower()}{row['case']}{scene}{row['repeat']}"
    return stem + (f'retry{attempt - 1}' if attempt > 1 else '')


def register_revised():
    # 1. Verify zero formal starts before registration
    lc = read(OUT / 'LC/round36.json')
    if lc.get('formal', 0) != 0:
        raise RuntimeError(f'Order revision must precede all formal windows; got formal={lc.get("formal")}')

    # 2. Verify original ablations_order.json is untouched
    orig_path = OUT / 'DR/ablations_order.json'
    orig_sha = sha(orig_path)
    if orig_sha != ORIG_ORDER_SHA:
        raise RuntimeError(f'Original ablations_order.json SHA mismatch: {orig_sha}')
    orig_doc = read(orig_path)
    orig_rows = orig_doc['rows']
    if len(orig_rows) != 128:
        raise RuntimeError(f'Expected 128 slots, got {len(orig_rows)}')

    # 3. Verify all 4 arm manifests and K=4 for AV-O3S
    manifest_shas = {}
    for arm, (fname, prefix) in EXPECTED_MANIFESTS.items():
        p = OUT / 'c' / fname
        if not p.is_file():
            raise RuntimeError(f'Missing arm manifest: {p}')
        h = sha(p)
        if not h.startswith(prefix):
            raise RuntimeError(f'Manifest SHA prefix mismatch for {arm}: {h} (expected {prefix}...)')
        manifest_shas[arm] = dict(file=str(p), sha256=h)
    o3s_manifest = read(OUT / 'c/native_AV-O3S_scope2.json')
    if o3s_manifest.get('av_o3s_k') != 4:
        raise RuntimeError(f'Expected AV-O3S K=4, got {o3s_manifest.get("av_o3s_k")}')

    # 4. Build revised 128-slot order: exact same order, ONLY renaming 'AV-O3' -> 'AV-O3S'
    revised_rows = []
    renamed_count = 0
    for r in orig_rows:
        nr = dict(r)
        if nr['arm'] == 'AV-O3':
            nr['arm'] = 'AV-O3S'
            renamed_count += 1
        revised_rows.append(nr)
    if renamed_count != 32:
        raise RuntimeError(f'Expected 32 renamed AV-O3 slots, got {renamed_count}')

    revised_path = OUT / 'DR/ablations_order_r36_revised.json'
    revised_doc = dict(orig_doc, rows=revised_rows)
    freeze(revised_path, revised_doc)
    revised_sha = sha(revised_path)

    # 5. Build preregistration_ABL_R1.json (slots 1-64) and preregistration_ABL_R2.json (slots 65-128)
    roster = adapted('enroll', [], OUT=OUT)
    variants = {v['index']: v for v in read_variants()}
    if len(variants) != 16:
        raise RuntimeError(f'Expected 16 dev-C variants, got {len(variants)}')

    cohorts = {'ABL_R1': [], 'ABL_R2': []}
    all_tags = []
    for r in revised_rows:
        cohort = 'ABL_R1' if r['repeat'] == 1 else 'ABL_R2'
        arm = r['arm']
        layout = r['layout']
        desc = variants[layout]
        key = f'{ARM_CODE[arm]}{layout}'
        row = roster.plan(cohort, arm, desc, key, r['repeat'], rehearsal=False, trace=True)
        row.update(
            group='r36' + key,
            experiment_round=36,
            generated_version='R36-development-only',
            formal_repeat=r['repeat'],
            slot=r['slot'],
            family=r['family'],
            variant=r['variant'],
            arm=arm,
            index=len(cohorts[cohort]),
        )
        t = tag_for(row, 1)
        all_tags.append(t)
        cohorts[cohort].append(row)

    # Verify zero tag collisions (within 128 and against existing windows)
    if len(set(all_tags)) != 128:
        raise RuntimeError(f'Duplicate ablation tags detected: {128 - len(set(all_tags))} duplicates')
    existing_tags = {p.name for p in (OUT / 'windows').iterdir() if p.is_dir() and p.name.startswith('c642')}
    overlap = set(all_tags) & existing_tags
    if overlap:
        raise RuntimeError(f'Ablation tags collide with existing windows: {sorted(overlap)[:5]}')

    prereg_shas = {}
    for cohort, rows in cohorts.items():
        if len(rows) != 64:
            raise RuntimeError(f'Expected 64 rows in {cohort}, got {len(rows)}')
        p = OUT / 'windows' / f'preregistration_{cohort}.json'
        payload = dict(
            round=36,
            cohort=cohort,
            seed=SEED,
            revised_order_sha256=revised_sha,
            original_order_sha256=orig_sha,
            formal_start_limit=148,
            non_motion_start_limit=8,
            no_test=True,
            rows=rows,
        )
        freeze(p, payload)
        prereg_shas[cohort] = dict(file=str(p), sha256=sha(p), count=len(rows))

    # 6. Write DR/order_revision_r36.json
    now_ns = time.time_ns()
    beijing_iso = datetime.now(BEIJING).strftime('%Y-%m-%d %H:%M:%S %Z')
    rev_dr_path = OUT / 'DR/order_revision_r36.json'
    rev_dr = dict(
        wall_ns=now_ns,
        beijing_time=beijing_iso,
        round=36,
        original_order_file=str(orig_path),
        original_order_sha256=orig_sha,
        revised_order_file=str(revised_path),
        revised_order_sha256=revised_sha,
        revision_note=(
            'AV-O3 replaced by AV-O3S at K=4 '
            f'(native_AV-O3S_scope2.json SHA {manifest_shas["AV-O3S"]["sha256"]}); '
            'all 128 slots and arm interleaving order unchanged; original ablations_order.json untouched.'
        ),
        av_o3s_k=4,
        renamed_slot_count=renamed_count,
        total_slots=128,
        formal_starts_at_registration=lc['formal'],
        nonformal_starts_at_registration=lc['nonformal'],
        arm_manifests=manifest_shas,
        preregistrations=prereg_shas,
        v9_manifest_sha256=sha(OUT / 'PKG/v9/manifest.json'),
        program_sha256=sha(Path(__file__)),
    )
    freeze(rev_dr_path, rev_dr)

    # Ensure bootstrap sitecustomize.py points to CODE
    boot = TMP / 'bootstrap'
    boot.mkdir(parents=True, exist_ok=True)
    save(boot / 'config.json', dict(
        code32=str(CODE.parent / 'viscdf_round32'),
        round_output=str(OUT),
        temporary=str(TMP / 'launcher'),
    ))
    (boot / 'sitecustomize.py').write_text(
        f'import sys\nsys.path.insert(0,{str(CODE)!r})\n'
        'from namespace36 import activate\nactivate()\n'
    )

    print('ORDER_REVISION_REGISTERED', beijing_iso, flush=True)
    print('  original_order_sha256:', orig_sha)
    print('  revised_order_sha256 :', revised_sha)
    print('  order_revision_sha256:', sha(rev_dr_path))
    print('  prereg_ABL_R1_sha256 :', prereg_shas['ABL_R1']['sha256'])
    print('  prereg_ABL_R2_sha256 :', prereg_shas['ABL_R2']['sha256'])
    print('  sample_R1_tags       :', all_tags[:4], '...', all_tags[60:64])
    print('  sample_R2_tags       :', all_tags[64:68])


if __name__ == '__main__':
    register_revised()
