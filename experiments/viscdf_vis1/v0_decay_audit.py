#!/usr/bin/env python3
"""VIS-1 V0: Verify F3a' temporal_decay_time, FREE/OCCUPIED/UNKNOWN thresholds,
and count cells reverting to UNKNOWN via decay across all 290 Round 39 windows.
"""
import ctypes as ct
import hashlib
import io
import json
import math
import re
import struct
import time
import zipfile
from pathlib import Path
import numpy as np
import yaml

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT39 = STUDY / 'viscdf_round39'
OUT_VIS1 = STUDY / 'viscdf_vis1'

BASE_YAML = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml'
PRIOR_YAML = ROOT / '.runtime_tmp/c621_sources/phase_e/src/care_confidence_map/config/confidence_map_static_box_ray.yaml'
F3AP_CM_CPP = ROOT / '.runtime_tmp/viscdf_round38/F3a_prime/tree/src/care_confidence_map/src/confidence_map_node.cpp'
TRACKING_HPP = ROOT / '.worktrees/online-planner-612/src/care_confidence_map/include/care_confidence_map/tracking_evidence_grid.hpp'
LAUNCH_FILE = ROOT / '.runtime_tmp/viscdf_round38/F3a_prime/tree/src/egocentric_arm_planner/launch/phaseC4_4_verified_regime_planner.launch'
SHADOW_CPP = ROOT / '.runtime_tmp/viscdf_round38/F3a_prime/tree/src/care_collision_cdf/src/cpp_forbidden_voxel_gpu_shadow_node.cpp'

SWA_DTYPE = np.dtype([
    ('source_ns', '<u8'),
    ('write_ns', '<u8'),
    ('revision', '<u8'),
    ('cell', '<u4'),
    ('sensors', '<u4'),
])

CELL_DTYPE = np.dtype([
    ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
    ('confidence', '<f4'), ('bootstrap_confidence', '<f4'),
    ('test_known_free_confidence', '<f4'), ('current_visibility', '<f4'),
    ('occupancy', '<f4'), ('last_seen_time', '<f8'),
    ('residual_confidence', '<f4'), ('residual_visibility', '<f4'),
    ('residual_occupancy', '<f4'), ('residual_last_seen', '<f8'),
    ('residual_child_seen', '<f8', (8,)),
    ('residual_seen_mask', 'u1'), ('residual_required_mask', 'u1'),
    ('last_finite', '<f8'), ('only_no_return', 'u1'),
])
assert CELL_DTYPE.itemsize == 135, CELL_DTYPE.itemsize


def _get_lz4_decompress():
    try:
        import lz4.block
        return lambda data, raw_size: lz4.block.decompress(data, uncompressed_size=raw_size)
    except Exception:
        pass
    for libname in ('liblz4.so.1', 'liblz4.so'):
        try:
            lib = ct.CDLL(libname)
            lib.LZ4_decompress_safe.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_int]
            lib.LZ4_decompress_safe.restype = ct.c_int

            def _dec(data: bytes, raw_size: int) -> bytes:
                out = ct.create_string_buffer(raw_size)
                n = lib.LZ4_decompress_safe(data, out, len(data), raw_size)
                if n != raw_size:
                    raise RuntimeError(f'LZ4_decompress_safe failed: {n} != {raw_size}')
                return out.raw
            return _dec
        except OSError:
            continue
    raise RuntimeError('No lz4 decompressor available')


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_window_tags():
    rows = []
    for rep in (1, 2):
        reg = json.loads((OUT39 / f'windows/preregistration_TEST_R{rep}.json').read_text())
        for r in reg['rows']:
            tag = f"c642{r['group']}{r['case']}e{r['repeat']}"
            rows.append((tag, r['user_stack'], int(r['generated_scene_index']), rep))
    assert len(rows) == 290, len(rows)
    return rows


def audit_sensor_writes_window(tag: str, decay_s: float, half_life_s: float, tracking_age_s: float):
    wdir = OUT39 / 'windows' / tag
    zpath = OUT39 / 'paper_windows/round39' / f'{tag}.zip'
    res = json.loads((wdir / 'result.json').read_text())
    arm_ns = int(res['clock']['arm_clock_ns'])
    tc_path = OUT39 / 'windows/timing' / tag / 'task_clock.json'
    if tc_path.is_file():
        tc = json.loads(tc_path.read_text())
        cutoff_ns = int(tc.get('cutoff_ros_ns') or (arm_ns + 60_000_000_000))
    else:
        cutoff_ns = arm_ns + 60_000_000_000

    # Read initial_native_state.npy (bootstrap prior cells: state == 1) and sensor_free_*.bin
    init_state = None
    swa_bytes = None
    e3_lines = None

    if zpath.is_file():
        with zipfile.ZipFile(zpath) as zf:
            names = zf.namelist()
            if 'window/initial_native_state.npy' in names:
                init_state = np.load(io.BytesIO(zf.read('window/initial_native_state.npy')))
            swa_names = [n for n in names if 'sensor_write_audit/sensor_free_' in n and n.endswith('.bin')]
            if swa_names:
                swa_bytes = zf.read(swa_names[0])
            if 'native/e3_summary.csv' in names:
                e3_lines = zf.read('native/e3_summary.csv').decode('utf-8', errors='replace').splitlines()
    else:
        if (wdir / 'initial_native_state.npy').is_file():
            init_state = np.load(wdir / 'initial_native_state.npy')
        swa_files = sorted((wdir / 'sensor_write_audit').glob('sensor_free_*.bin'))
        if swa_files:
            swa_bytes = swa_files[0].read_bytes()
        noz = wdir / 'native_original.zip'
        if noz.is_file():
            with zipfile.ZipFile(noz) as zf:
                if 'run/e3_summary.csv' in zf.namelist():
                    e3_lines = zf.read('run/e3_summary.csv').decode('utf-8', errors='replace').splitlines()

    if swa_bytes is None:
        raise RuntimeError(f'Missing sensor_free_*.bin for {tag}')

    # Window actual end time from physics / physical_distances / arrival
    t_end_ns = cutoff_ns
    if res.get('reached') and res.get('arrival_sim_s') is not None:
        # Armed window ends shortly after arrival; still check up to cutoff_ns OR actual last e3/swa timestamp
        pass
    # Get actual last e3 timestamp if available (capped at cutoff_ns)
    last_e3_ns = None
    if e3_lines and len(e3_lines) > 1:
        try:
            last_e3_ns = int(e3_lines[-1].split(',')[0])
        except Exception:
            last_e3_ns = None
    # Effective evaluation end: min(cutoff_ns, last_e3_ns) if last_e3_ns else cutoff_ns
    # Also check strictly against cutoff_ns (worst-case upper bound)!
    n_rec = len(swa_bytes) // 32
    rec = np.frombuffer(swa_bytes[:n_rec * 32], dtype=SWA_DTYPE)
    if n_rec == 0:
        return dict(tag=tag, n_rec=0, first_src_s=None, arm_s=arm_ns / 1e9, end_s=t_end_ns / 1e9,
                    max_age_in_armed_s=0.0, max_age_actual_end_s=0.0,
                    reverted_conf05_cells=0, reverted_trackgrid_cells=0,
                    reverted_actual_conf05_cells=0, reverted_actual_trackgrid_cells=0)

    # Filter out bootstrap prior cells (they have bootstrap_confidence = 1.0 which never decays)
    prior_mask = np.zeros(33212, dtype=bool)
    if init_state is not None:
        flat_init = init_state.reshape(-1)
        prior_mask[:len(flat_init)] = (flat_init == 1)

    cells = rec['cell']
    src_ns = rec['source_ns'].astype(np.int64)
    # Keep only non-prior cells written at or before cutoff_ns
    keep = (~prior_mask[cells]) & (src_ns <= cutoff_ns)
    cells_k = cells[keep]
    src_k = src_ns[keep]
    if len(cells_k) == 0:
        return dict(tag=tag, n_rec=int(n_rec), first_src_s=float(src_ns[0]) / 1e9,
                    arm_s=arm_ns / 1e9, end_s=t_end_ns / 1e9,
                    max_age_in_armed_s=0.0, max_age_actual_end_s=0.0,
                    reverted_conf05_cells=0, reverted_trackgrid_cells=0,
                    reverted_actual_conf05_cells=0, reverted_actual_trackgrid_cells=0)

    # Sort by (cell, src_ns) to find exact per-cell max age during armed window
    order = np.lexsort((src_k, cells_k))
    c_sorted = cells_k[order]
    t_sorted = src_k[order]

    # Segment boundaries per unique cell
    diff_cell = np.flatnonzero(np.diff(c_sorted)) + 1
    starts = np.r_[0, diff_cell]
    ends = np.r_[diff_cell, len(c_sorted)]

    # Actual end of this window (using max of last sensor write or arrival or last_e3, capped by cutoff_ns)
    actual_end_ns = min(cutoff_ns, max(int(t_sorted.max()), last_e3_ns or 0))
    if res.get('reached') and res.get('arrival_sim_s') is not None:
        arr_abs_ns = arm_ns + int(round(float(res['arrival_sim_s']) * 1e9))
        actual_end_ns = min(actual_end_ns, max(arr_abs_ns, arm_ns))

    # Vectorized max-age computation per unique cell:
    # 1) Inter-observation gaps inside [t_i, t_{i+1}] where t_{i+1} > arm_ns:
    #    max age just before t_{i+1} is (min(t_{i+1}, actual_end_ns) - t_i) if t_i < actual_end_ns
    same_cell_mask = (c_sorted[:-1] == c_sorted[1:])
    t_prev = t_sorted[:-1][same_cell_mask]
    t_next = t_sorted[1:][same_cell_mask]
    c_gap = c_sorted[:-1][same_cell_mask]

    # Gaps active during [arm_ns, actual_end_ns]
    active_actual = (t_next > arm_ns) & (t_prev < actual_end_ns)
    gaps_actual_s = (np.minimum(t_next[active_actual], actual_end_ns) - t_prev[active_actual]) / 1e9

    # Final tail gap from last observation of each cell to actual_end_ns
    t_last = t_sorted[ends - 1]
    c_uniq = c_sorted[starts]
    tail_actual_s = np.maximum(0.0, (actual_end_ns - t_last) / 1e9)
    # Only count cells observed before actual_end_ns
    tail_actual_s = np.where(t_last < actual_end_ns, tail_actual_s, 0.0)

    # Also compute upper-bound tail to full cutoff_ns
    tail_cutoff_s = np.maximum(0.0, (cutoff_ns - t_last) / 1e9)

    # Per-cell max gap (actual_end)
    per_cell_max_actual = tail_actual_s.copy()
    if len(gaps_actual_s) > 0:
        # Map c_gap back to index in c_uniq
        gap_cells = c_gap[active_actual]
        idx_map = np.searchsorted(c_uniq, gap_cells)
        np.maximum.at(per_cell_max_actual, idx_map, gaps_actual_s)

    # Per-cell max gap (full cutoff_ns)
    active_cut = (t_next > arm_ns)
    gaps_cut_s = (t_next[active_cut] - t_prev[active_cut]) / 1e9
    per_cell_max_cut = tail_cutoff_s.copy()
    if len(gaps_cut_s) > 0:
        idx_map_c = np.searchsorted(c_uniq, c_gap[active_cut])
        np.maximum.at(per_cell_max_cut, idx_map_c, gaps_cut_s)

    rev_act_05 = int(np.sum(per_cell_max_actual >= half_life_s))
    rev_act_tg = int(np.sum(per_cell_max_actual >= tracking_age_s))
    rev_cut_05 = int(np.sum(per_cell_max_cut >= half_life_s))
    rev_cut_tg = int(np.sum(per_cell_max_cut >= tracking_age_s))

    return dict(
        tag=tag,
        n_rec=int(n_rec),
        n_unique_nonprior_free_cells=int(len(c_uniq)),
        first_src_s=round(float(src_ns.min()) / 1e9, 3),
        arm_s=round(arm_ns / 1e9, 3),
        actual_end_s=round(actual_end_ns / 1e9, 3),
        cutoff_s=round(cutoff_ns / 1e9, 3),
        max_age_actual_end_s=round(float(per_cell_max_actual.max()), 3),
        max_age_cutoff_s=round(float(per_cell_max_cut.max()), 3),
        reverted_actual_conf05_cells=rev_act_05,
        reverted_actual_trackgrid_cells=rev_act_tg,
        reverted_cutoff_conf05_cells=rev_cut_05,
        reverted_cutoff_trackgrid_cells=rev_cut_tg,
    )


def audit_float_map_snapshots(tag: str, lz4_dec):
    """Direct snapshot-by-snapshot audit of retained float_map.lz4blocks."""
    wdir = OUT39 / 'windows' / tag
    res = json.loads((wdir / 'result.json').read_text())
    arm_ns = int(res['clock']['arm_clock_ns'])
    tc_path = OUT39 / 'windows/timing' / tag / 'task_clock.json'
    cutoff_ns = int(json.loads(tc_path.read_text()).get('cutoff_ros_ns') or (arm_ns + 60_000_000_000)) if tc_path.is_file() else (arm_ns + 60_000_000_000)

    idx_rows = [json.loads(l) for l in (wdir / 'float_map.index.jsonl').read_text().splitlines() if l.strip()]
    ver_rows = [json.loads(l) for l in (wdir / 'float_map.versions.jsonl').read_text().splitlines() if l.strip()]
    by_sha = {r['sha256']: r for r in idx_rows}

    # Pick chronological unique snapshots within [arm_ns, cutoff_ns] (plus last before arm_ns)
    armed_vers = [v for v in ver_rows if arm_ns <= int(v['ros_ns']) <= cutoff_ns]
    if not armed_vers:
        return dict(tag=tag, snapshots=0, free_to_unknown_cells=0, occ_to_unknown_cells=0, occ_conf_le05_cells=0, min_free_conf=None, min_occ_conf=None)

    seen_free = np.zeros(33212, dtype=bool)
    seen_occ = np.zeros(33212, dtype=bool)
    rev_free = np.zeros(33212, dtype=bool)
    rev_occ = np.zeros(33212, dtype=bool)
    occ_conf_le05 = np.zeros(33212, dtype=bool)
    min_free_conf = 1.0
    min_occ_conf = 1.0
    last_sha = None
    checked = 0

    with (wdir / 'float_map.lz4blocks').open('rb') as bf:
        # Sample every snapshot whose sha changed (plus final snapshot)
        for v in armed_vers:
            sha = v['sha256']
            if sha == last_sha and v is not armed_vers[-1]:
                continue
            last_sha = sha
            ir = by_sha[sha]
            bf.seek(int(ir['offset']))
            raw_sz, packed_sz = struct.unpack('<QQ', bf.read(16))
            raw = lz4_dec(bf.read(packed_sz), raw_sz)
            prior_active = raw[56] != 0
            arr = np.frombuffer(raw, dtype=CELL_DTYPE, offset=57)
            t_now = int(v['ros_ns']) / 1e9
            # Reconstruct exact effectiveConfidence (non-ground-partitioned)
            boot = arr['bootstrap_confidence'] if prior_active else 0.0
            eff_conf = np.maximum(np.maximum(arr['confidence'], boot), arr['test_known_free_confidence'])
            is_occ = arr['occupancy'] > 0.5
            is_free = (~is_occ) & (eff_conf > 0.5)
            is_unk = (~is_occ) & (eff_conf <= 0.5)

            rev_free |= (seen_free & is_unk)
            rev_occ |= (seen_occ & is_unk)
            occ_conf_le05 |= (is_occ & (eff_conf <= 0.5))

            if np.any(is_free):
                # Only non-prior free cells
                np_free = is_free & (boot <= 0.5)
                if np.any(np_free):
                    min_free_conf = min(min_free_conf, float(eff_conf[np_free].min()))
            if np.any(is_occ):
                min_occ_conf = min(min_occ_conf, float(eff_conf[is_occ].min()))

            seen_free |= is_free
            seen_occ |= is_occ
            checked += 1

    return dict(
        tag=tag,
        snapshots_checked=checked,
        total_armed_versions=len(armed_vers),
        free_to_unknown_cells=int(rev_free.sum()),
        occ_to_unknown_cells=int(rev_occ.sum()),
        occ_conf_le05_cells=int(occ_conf_le05.sum()),
        min_nonprior_free_conf=round(min_free_conf, 5),
        min_occ_conf=round(min_occ_conf, 5),
    )


def main():
    t0 = time.time()
    OUT_VIS1.joinpath('V0').mkdir(parents=True, exist_ok=True)
    base_cfg = yaml.safe_load(BASE_YAML.read_text())
    decay_s = float(base_cfg['confidence_map']['temporal_decay_time'])
    ray_persistent_occ = bool(base_cfg['confidence_map']['ray_persistent_occupied'])
    half_life_s = decay_s * math.log(2.0)

    # Parse tracking_grid_max_age_s from header
    m_age = re.search(r'tracking_grid_max_age_s\s*=\s*([0-9.eE+-]+)', TRACKING_HPP.read_text())
    max_age_s = float(m_age.group(1)) if m_age else 0.10
    tracking_age_s = half_life_s - max_age_s

    rows = load_window_tags()
    swa_results = []
    for i, (tag, arm, sc, rep) in enumerate(rows):
        r = audit_sensor_writes_window(tag, decay_s, half_life_s, tracking_age_s)
        r['arm'] = arm
        r['scene'] = sc
        r['repeat'] = rep
        swa_results.append(r)

    # Direct float_map verification on all retained float_map windows
    lz4_dec = _get_lz4_decompress()
    fm_tags = sorted(tag for tag, _, _, _ in rows if (OUT39 / 'windows' / tag / 'float_map.lz4blocks').is_file())
    fm_results = [audit_float_map_snapshots(tag, lz4_dec) for tag in fm_tags]

    # Summarize
    tot_rev_act_05 = sum(r['reverted_actual_conf05_cells'] for r in swa_results)
    tot_rev_act_tg = sum(r['reverted_actual_trackgrid_cells'] for r in swa_results)
    tot_rev_cut_05 = sum(r['reverted_cutoff_conf05_cells'] for r in swa_results)
    tot_rev_cut_tg = sum(r['reverted_cutoff_trackgrid_cells'] for r in swa_results)
    win_rev_act_05 = [r for r in swa_results if r['reverted_actual_conf05_cells'] > 0]
    win_rev_act_tg = [r for r in swa_results if r['reverted_actual_trackgrid_cells'] > 0]
    win_rev_cut_05 = [r for r in swa_results if r['reverted_cutoff_conf05_cells'] > 0]

    max_age_act = max(r['max_age_actual_end_s'] for r in swa_results)
    max_age_cut = max(r['max_age_cutoff_s'] for r in swa_results)
    top_age = sorted(swa_results, key=lambda x: x['max_age_actual_end_s'], reverse=True)[:10]

    fm_tot_free_rev = sum(r['free_to_unknown_cells'] for r in fm_results)
    fm_tot_occ_rev = sum(r['occ_to_unknown_cells'] for r in fm_results)
    fm_tot_occ_le05 = sum(r['occ_conf_le05_cells'] for r in fm_results)

    out = dict(
        round='VIS-1',
        stage='V0_decay_verification',
        elapsed_s=round(time.time() - t0, 2),
        config=dict(
            temporal_decay_time_s=decay_s,
            half_life_s=round(half_life_s, 4),
            tracking_grid_max_age_s=max_age_s,
            tracking_grid_last_free_age_s=round(tracking_age_s, 4),
            ray_persistent_occupied=ray_persistent_occ,
            thresholds=dict(
                OCCUPIED='occupancy > 0.5 (ray_persistent_occupied=true; takes precedence in tracking_grid & pointcloud, never reverts to UNKNOWN)',
                FREE='occupancy <= 0.5 and effective_confidence > 0.5 (or bootstrap_confidence > 0.5 startup prior which never decays; tracking_grid requires age < 100*ln(2) - 0.10 = 69.2147 s)',
                UNKNOWN='occupancy <= 0.5 and effective_confidence <= 0.5 (forbidden_space_confidence_threshold = 0.50; frontier_confidence_threshold = 0.50; e3_summary counts effective_confidence <= 1e-4 as never-seen unknown)',
            ),
            base_yaml_path=str(BASE_YAML),
            base_yaml_sha256=sha256_file(BASE_YAML),
            prior_radii_yaml_path=str(PRIOR_YAML),
            runtime_synthesized_path='<window_runtime>/src/care_confidence_map/config/round12_diagnostic_prior.yaml (synthesized by round12_runtime.py::install_diagnostic_prior)',
            confidence_map_cpp=str(F3AP_CM_CPP),
            tracking_grid_hpp=str(TRACKING_HPP),
        ),
        round39_290_windows_sensor_free_audit=dict(
            windows_audited=len(swa_results),
            max_cell_age_actual_window_end_s=max_age_act,
            max_cell_age_full_cutoff_s=max_age_cut,
            free_to_unknown_cells_actual_conf05=tot_rev_act_05,
            free_to_unknown_windows_actual_conf05=len(win_rev_act_05),
            free_to_unknown_cells_actual_trackgrid=tot_rev_act_tg,
            free_to_unknown_windows_actual_trackgrid=len(win_rev_act_tg),
            free_to_unknown_cells_cutoff_conf05=tot_rev_cut_05,
            free_to_unknown_windows_cutoff_conf05=len(win_rev_cut_05),
            free_to_unknown_cells_cutoff_trackgrid=tot_rev_cut_tg,
            occupied_to_unknown_cells_by_code_invariant=0,
            top10_max_age_windows=top_age,
            reverted_actual_windows_detail=win_rev_act_05[:20],
        ),
        retained_15_float_map_direct_audit=dict(
            windows_audited=len(fm_results),
            free_to_unknown_cells=fm_tot_free_rev,
            occ_to_unknown_cells=fm_tot_occ_rev,
            occ_conf_le05_cells=fm_tot_occ_le05,
            per_window=fm_results,
        ),
    )
    out_p = OUT_VIS1 / 'V0/decay_audit.json'
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
    print(f"V0_DONE elapsed={out['elapsed_s']}s windows={len(swa_results)} "
          f"max_age_act={max_age_act}s max_age_cut={max_age_cut}s "
          f"rev_act_05={tot_rev_act_05} (wins={len(win_rev_act_05)}) "
          f"rev_act_tg={tot_rev_act_tg} (wins={len(win_rev_act_tg)}) "
          f"fm15_free_rev={fm_tot_free_rev} fm15_occ_rev={fm_tot_occ_rev} fm15_occ_le05={fm_tot_occ_le05}")
    for r in top_age[:5]:
        print("  top_age:", r)


if __name__ == '__main__':
    main()
