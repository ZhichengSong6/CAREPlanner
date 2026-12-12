"""Enroll Round 37 P1 KM-R preserving exact Round 36 12-window preregistered order (3e340605...)."""
import copy
import time
from pathlib import Path

from common37 import (
    FORMAL_LIMIT,
    NONFORMAL_LIMIT,
    OUT,
    R36,
    SEED,
    TMP,
    beijing_now,
    freeze,
    read,
    save,
    sha,
)

EXPECTED_R36_KMR_SHA_PREFIX = '3e340605'
EXPECTED_R36_KMR_RH_SHA_PREFIX = '370cb68e'


def tag_for(r, attempt=1):
    sc_code = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd'}[r['scene']]
    stem = f"c6{10 + r['round']}{r['group'].lower()}{r['case']}{sc_code}{r['repeat']}"
    return stem + (f'retry{attempt - 1}' if attempt > 1 else '')


def adapt_row_to_r37(row, runtime_build_dir):
    out = copy.deepcopy(row)
    if not str(out['group']).startswith('r36'):
        raise RuntimeError(f'Unexpected source R36 group prefix: {out["group"]}')
    out['group'] = 'r37' + out['group'][3:]
    out['experiment_round'] = 37
    out['generated_version'] = 'R37-development-only'
    out['runtime_build_dir'] = str(runtime_build_dir)
    # Verify route file integrity
    rf = Path(out['kmr_route_file'])
    if not rf.is_file() or sha(rf) != out['kmr_route_sha256']:
        raise RuntimeError(f'KMR route file missing or SHA mismatch: {rf}')
    return out


def enroll_kmr37():
    r36_kmr_path = R36 / 'windows/preregistration_KMR.json'
    r36_rh_path = R36 / 'windows/preregistration_KMR_RH.json'
    r36_kmr_sha = sha(r36_kmr_path)
    r36_rh_sha = sha(r36_rh_path)
    if not r36_kmr_sha.startswith(EXPECTED_R36_KMR_SHA_PREFIX):
        raise RuntimeError(f'R36 preregistration_KMR.json SHA drift: {r36_kmr_sha}')
    if not r36_rh_sha.startswith(EXPECTED_R36_KMR_RH_SHA_PREFIX):
        raise RuntimeError(f'R36 preregistration_KMR_RH.json SHA drift: {r36_rh_sha}')

    manifest_path = OUT / 'c/native_F0L_KMR.json'
    if not manifest_path.is_file():
        raise RuntimeError(f'Build Round 37 F0L-KMR first: missing {manifest_path}')
    manifest_sha = sha(manifest_path)
    runtime_build_dir = TMP / 'F0L-KMR'

    r36_kmr = read(r36_kmr_path)
    r36_rh = read(r36_rh_path)

    r37_formal_rows = [adapt_row_to_r37(r, runtime_build_dir) for r in r36_kmr['rows']]
    r37_rh_rows = [adapt_row_to_r37(r, runtime_build_dir) for r in r36_rh['rows']]

    # Verify exact 12-window order parity with R36
    def order_key(rows):
        return [
            (r['index'], r['kmr_block'], r['formal_repeat'], r['generated_scene_index'], r['case'], r['kmr_route_sha256'])
            for r in rows
        ]

    if order_key(r37_formal_rows) != order_key(r36_kmr['rows']) or len(r37_formal_rows) != 12:
        raise RuntimeError('Round 37 KMR order does not exactly match preregistered Round 36 12-window order')
    if order_key(r37_rh_rows) != order_key(r36_rh['rows']) or len(r37_rh_rows) != 1:
        raise RuntimeError('Round 37 KMR_RH rehearsal does not match Round 36')

    formal_tags = [tag_for(r, 1) for r in r37_formal_rows]
    if len(set(formal_tags)) != 12 or any(not t.startswith('c642r37kmr') for t in formal_tags):
        raise RuntimeError(f'Invalid Round 37 KMR tags: {formal_tags}')
    rh_tag = tag_for(r37_rh_rows[0], 1)
    if not rh_tag.startswith('c642r37rhkr'):
        raise RuntimeError(f'Invalid Round 37 KMR_RH tag: {rh_tag}')

    kmr_reg_path = OUT / 'windows/preregistration_KMR.json'
    kmr_payload = dict(
        r36_kmr,
        round=37,
        r36_source_preregistration_file=str(r36_kmr_path),
        r36_source_preregistration_sha256=r36_kmr_sha,
        native_manifest='native_F0L_KMR.json',
        native_manifest_sha256=manifest_sha,
        formal_start_limit=FORMAL_LIMIT,
        non_motion_start_limit=NONFORMAL_LIMIT,
        rows=r37_formal_rows,
    )
    freeze(kmr_reg_path, kmr_payload)

    kmr_rh_path = OUT / 'windows/preregistration_KMR_RH.json'
    kmr_rh_payload = dict(
        r36_rh,
        round=37,
        r36_source_preregistration_file=str(r36_rh_path),
        r36_source_preregistration_sha256=r36_rh_sha,
        native_manifest='native_F0L_KMR.json',
        native_manifest_sha256=manifest_sha,
        formal_start_limit=FORMAL_LIMIT,
        non_motion_start_limit=NONFORMAL_LIMIT,
        rows=r37_rh_rows,
    )
    freeze(kmr_rh_path, kmr_rh_payload)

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
        for i, r in enumerate(r37_formal_rows)
    ]
    dr_path = OUT / 'DR/kmr_order_registration.json'
    save(
        dr_path,
        dict(
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
            round=37,
            seed=SEED,
            diagnostic_only=True,
            r36_source_preregistration_KMR_sha256=r36_kmr_sha,
            r36_source_preregistration_KMR_RH_sha256=r36_rh_sha,
            exact_12_window_order_preserved=True,
            preregistration_KMR_file=str(kmr_reg_path),
            preregistration_KMR_sha256=sha(kmr_reg_path),
            preregistration_KMR_RH_file=str(kmr_rh_path),
            preregistration_KMR_RH_sha256=sha(kmr_rh_path),
            rehearsal_tag=rh_tag,
            route_selection_sha256=r36_kmr['route_selection_sha256'],
            native_F0L_KMR_sha256=manifest_sha,
            formal_window_count=len(r37_formal_rows),
            order=order_summary,
            program_sha256=sha(Path(__file__)),
        ),
    )
    print('R37_KMR_PREREG_SHA', sha(kmr_reg_path), 'r36_src=', r36_kmr_sha[:12], 'rows=', len(r37_formal_rows), flush=True)
    print('R37_KMR_RH_PREREG_SHA', sha(kmr_rh_path), 'tag=', rh_tag, flush=True)
    print('R37_KMR_ORDER_REG_SHA', sha(dr_path), flush=True)


if __name__ == '__main__':
    enroll_kmr37()
