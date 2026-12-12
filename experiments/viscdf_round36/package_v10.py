"""Assemble and deterministically verify Round 36 paper package v10 without modifying v9."""
from pathlib import Path
import shutil
import sys
import tempfile

from common36 import OUT, V8, read, save, sha

V9 = OUT / 'PKG/v9/manifest.json'
EXPECTED_V8_MANIFEST_SHA256 = '75ee7459fc0ad10d36c870cda6dbbdc794768a57c571b1f1e7b1adc720695871'
EXPECTED_V9_MANIFEST_SHA256 = 'b6e0a01d65dd8eb1cddb9d4dd95e98a2ba779b19e367d37f4a82fcd253300be8'
EXPECTED_V9_OUTPUT_COUNT = 104

TABLES = {
    'four_arm_pairs': 'ABL/four_arm_analysis.json',
    'synchronous_order_revised': 'DR/ablations_order_r36_revised.json',
    'order_revision_r36': 'DR/order_revision_r36.json',
    'o3s_k_registration': 'DR/o3s_k_registration.json',
    'o3s_k_benchmark': 'O3S/k_benchmark.json',
    'o3s_offline_equivalence': 'O3S/offline_equivalence.json',
    'o3s_code_diff_whitelist': 'O3S/code_diff_whitelist.json',
    'retained_score_count_supplement': 'SCORE/retained_receipt_count_supplement.json',
    'current_holds': 'HOLD/r36_holds_attribution.json',
    'round35_early_detail': 'HOLD/r35_avr_early8_detail.json',
    'h1_complete': 'H1/h1_complete.json',
    'h2_complete': 'H2/h2_complete.json',
    'kmr_route_selection': 'KMR/route_selection.json',
    'kmr_order_registration': 'DR/kmr_order_registration.json',
    'f3_0b_optimistic': 'F3_0b/results.json',
    'r36_safety_summary': 'SAFETY/r36_safety_summary.json',
}

MISSING = {
    'KMR_diagnostic_online': (
        'KM-R 12 formal windows not executed because KMR_RH rehearsal stopped at '
        'self-release cap 3/3 (handoff_events == 0, missed 0.12 rad tol by 0.0247 rad; '
        'all 7 KM-R qualification rules & route_hints_consumed=80 passed).'
    ),
    'four_arm_ablation_slots_102_128': (
        '27 Repeat-2 slots truncated from back per P7.3 disk gate '
        '(slot 102 pre-arm staging pushed project_upper_bytes to 87.728 GB > 86.0 GB).'
    ),
}

SCIENTIFIC_SCOPE = [
    'Development layouts only; 29 sealed GEN test layouts untouched',
    'Synchronous 4-arm ablation (F0L / AV-R / AV-G / AV-O3S@K=4) completed 101/128 slots (64 Repeat-1 + 37 Repeat-2; 25 matched complete blocks across all 4 arms + 1 unmatched F0L slot 101); slots 102..128 truncated from back under P7.3 disk gate',
    'KM-R diagnostic online 12-window cohort not executed after KMR_RH rehearsal reached self-release cap 3/3 (handoff_events=0, missed 0.12 rad tol by 0.0247 rad; all 7 KM-R qualification rules and route_hints_consumed=80 passed)',
    'F3-0b optimistic search is offline-only, never deployed in any build tree',
    'All 104 frozen v9 outputs (94 v8 + 10 v9 Round 36 tables) preserved byte-for-byte without modifying PKG/v9/',
]


def verify_v9_baseline():
    """Verify frozen PKG/v9 manifest and all 104 frozen v9 outputs without touching them."""
    if not V9.is_file():
        raise RuntimeError(f'Frozen v9 manifest missing: {V9}')
    actual_v9_sha = sha(V9)
    if actual_v9_sha != EXPECTED_V9_MANIFEST_SHA256:
        raise RuntimeError(
            f'Frozen v9 manifest SHA mismatch: {actual_v9_sha} != {EXPECTED_V9_MANIFEST_SHA256}'
        )
    baseline = read(V9)
    if baseline.get('version') != 'v9':
        raise RuntimeError(f"Unexpected v9 manifest version: {baseline.get('version')}")
    if baseline.get('v8_manifest_sha256') != EXPECTED_V8_MANIFEST_SHA256:
        raise RuntimeError('Frozen v9 manifest v8_manifest_sha256 mismatch')
    if len(baseline.get('outputs', [])) != EXPECTED_V9_OUTPUT_COUNT:
        raise RuntimeError(
            f"Frozen v9 manifest output count mismatch: {len(baseline.get('outputs', []))} != {EXPECTED_V9_OUTPUT_COUNT}"
        )
    v9_by_name = {}
    for row in baseline['outputs']:
        source = Path(row['file'])
        if not source.is_file():
            raise RuntimeError(f'Protected v9 output missing: {source}')
        actual = sha(source)
        if actual != row['sha256']:
            raise RuntimeError(
                f"Protected v9 output changed: {row['name']} ({actual} != {row['sha256']})"
            )
        v9_by_name[row['name']] = row['sha256']
    return baseline, v9_by_name


def verify_cross_bindings(v9_by_name, new_data, new_shas):
    """Assert SHA-256 provenance links across v9 and new Round 36 tables."""
    bindings = [
        (
            'order_revision_r36 -> v9/synchronous_order',
            new_data['order_revision_r36']['original_order_sha256'],
            v9_by_name['synchronous_order'],
        ),
        (
            'order_revision_r36 -> synchronous_order_revised',
            new_data['order_revision_r36']['revised_order_sha256'],
            new_shas['synchronous_order_revised'],
        ),
        (
            'four_arm_pairs -> v9/synchronous_order',
            new_data['four_arm_pairs']['metadata']['original_order_sha256'],
            v9_by_name['synchronous_order'],
        ),
        (
            'four_arm_pairs -> synchronous_order_revised',
            new_data['four_arm_pairs']['metadata']['revised_order_sha256'],
            new_shas['synchronous_order_revised'],
        ),
        (
            'retained_score_count_supplement -> v9/retained_score_agreement',
            new_data['retained_score_count_supplement']['pilot_sha256'],
            v9_by_name['retained_score_agreement'],
        ),
        (
            'h1_complete -> v9/H1_rejections',
            new_data['h1_complete']['source_rejections_sha256'],
            v9_by_name['H1_rejections'],
        ),
        (
            'h2_complete -> v9/H2_native_motion_fixture',
            new_data['h2_complete']['source_fixture_sha256'],
            v9_by_name['H2_native_motion_fixture'],
        ),
        (
            'h2_complete -> v9/F3_search',
            new_data['h2_complete']['source_f3_results_sha256'],
            v9_by_name['F3_search'],
        ),
        (
            'round35_early_detail -> v9/historical_holds',
            new_data['round35_early_detail']['source_sha256'],
            v9_by_name['historical_holds'],
        ),
        (
            'kmr_route_selection -> v9/H2_native_motion_fixture',
            new_data['kmr_route_selection']['native_motion_fixture_sha256'],
            v9_by_name['H2_native_motion_fixture'],
        ),
    ]
    for label, observed, expected in bindings:
        if observed != expected:
            raise RuntimeError(f'Cross-table SHA binding failed ({label}): {observed} != {expected}')


def build(destination=None):
    """Build PKG/v10 cleanly without touching PKG/v9."""
    target_root = Path(destination) if destination is not None else (OUT / 'PKG/v10')
    v9_dir = V9.parent.resolve()
    resolved_target = target_root.resolve()
    if resolved_target == v9_dir or v9_dir in resolved_target.parents:
        raise RuntimeError(f'Refusing to write inside protected PKG/v9 directory: {target_root}')

    baseline, v9_by_name = verify_v9_baseline()
    target_root.mkdir(parents=True, exist_ok=True)

    files = []
    v9_verified = 0
    for row in baseline['outputs']:
        source = Path(row['file'])
        rel = source.relative_to(V9.parent)
        target = target_root / 'v9' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha(target) != row['sha256']:
            raise RuntimeError(f"Copied v9 output SHA mismatch: {row['name']}")
        v9_verified += 1
        files.append(dict(name='v9/' + row['name'], file=str(target), sha256=row['sha256']))

    if v9_verified != EXPECTED_V9_OUTPUT_COUNT:
        raise RuntimeError(f'Expected {EXPECTED_V9_OUTPUT_COUNT} v9 outputs, got {v9_verified}')

    new_data = {}
    new_shas = {}
    for metric, rel in TABLES.items():
        source = OUT / rel
        if not source.is_file():
            raise RuntimeError(f'Required Round 36 table missing: {metric} ({source})')
        data = read(source)
        src_sha = sha(source)
        target = target_root / (metric + '.json')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha(target) != src_sha:
            raise RuntimeError(f'Copied Round 36 table SHA mismatch: {metric}')
        new_data[metric] = data
        new_shas[metric] = src_sha
        files.append(dict(name=metric, file=str(target), sha256=src_sha))

    verify_cross_bindings(v9_by_name, new_data, new_shas)

    for row in files:
        if sha(row['file']) != row['sha256']:
            raise RuntimeError(f"Final v10 output SHA check failed: {row['name']}")

    manifest_path = target_root / 'manifest.json'
    manifest = dict(
        version='v10',
        v8_manifest_sha256=sha(V8) if V8.is_file() else EXPECTED_V8_MANIFEST_SHA256,
        v9_manifest_sha256=EXPECTED_V9_MANIFEST_SHA256,
        v9_originals_preserved=v9_verified,
        r36_new_tables=len(TABLES),
        total_outputs=len(files),
        outputs=files,
        missing=MISSING,
        scientific_scope=SCIENTIFIC_SCOPE,
    )
    save(manifest_path, manifest)

    # Post-check that PKG/v9 manifest is still untouched
    if sha(V9) != EXPECTED_V9_MANIFEST_SHA256:
        raise RuntimeError('Protected PKG/v9 manifest changed during build')

    manifest_sha = sha(manifest_path)
    print(
        'V10',
        len(files),
        f'v9={v9_verified}/{EXPECTED_V9_OUTPUT_COUNT}',
        f'new={len(TABLES)}',
        manifest_sha,
        list(MISSING.keys()),
        flush=True,
    )
    return manifest, manifest_sha


def replay():
    """One-command deterministic verification: rebuild cleanly and assert 100% SHA match."""
    destination = OUT / 'PKG/v10'
    manifest_path = destination / 'manifest.json'
    prior_manifest_sha = sha(manifest_path) if manifest_path.is_file() else None
    prior_outputs = (
        {row['name']: row['sha256'] for row in read(manifest_path)['outputs']}
        if manifest_path.is_file()
        else None
    )

    # 1. Clean isolated staging rebuild to verify self-contained reconstruction
    with tempfile.TemporaryDirectory(prefix='pkg_v10_replay_') as tmpdir:
        staged_manifest, _ = build(Path(tmpdir) / 'v10')
        staged_outputs = {row['name']: row['sha256'] for row in staged_manifest['outputs']}

    # 2. Live rebuild in PKG/v10
    rebuilt_manifest, rebuilt_manifest_sha = build(destination)
    rebuilt_outputs = {row['name']: row['sha256'] for row in rebuilt_manifest['outputs']}

    if staged_outputs != rebuilt_outputs:
        raise RuntimeError('Isolated staging replay outputs differ from live PKG/v10 outputs')

    if prior_manifest_sha is not None:
        if rebuilt_manifest_sha != prior_manifest_sha:
            raise RuntimeError(
                f'Replay manifest SHA mismatch: {rebuilt_manifest_sha} != {prior_manifest_sha}'
            )
        if rebuilt_outputs != prior_outputs:
            raise RuntimeError('Replay output SHA map differs from prior PKG/v10 manifest')
    else:
        # Confirm second pass produces byte-identical manifest.json
        _, second_manifest_sha = build(destination)
        if second_manifest_sha != rebuilt_manifest_sha:
            raise RuntimeError(
                f'Second-pass determinism check failed: {second_manifest_sha} != {rebuilt_manifest_sha}'
            )

    # Re-verify every single file referenced in manifest.json on disk
    for row in rebuilt_manifest['outputs']:
        if sha(row['file']) != row['sha256']:
            raise RuntimeError(f"Post-replay disk SHA mismatch: {row['name']}")

    # Re-verify frozen v9 baseline 104/104 untouched
    verify_v9_baseline()

    print(
        'V10_REPLAY_PASS',
        f'outputs={len(rebuilt_outputs)}',
        f'v9_match={EXPECTED_V9_OUTPUT_COUNT}/{EXPECTED_V9_OUTPUT_COUNT}',
        f'manifest_sha256={rebuilt_manifest_sha}',
        flush=True,
    )


if __name__ == '__main__':
    if sys.argv[1:] == ['--replay']:
        replay()
    elif not sys.argv[1:]:
        build()
    else:
        raise SystemExit(f'Usage: {sys.argv[0]} [--replay]')
