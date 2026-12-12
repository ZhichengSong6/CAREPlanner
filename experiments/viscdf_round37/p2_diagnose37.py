#!/usr/bin/env python3
"""Round 37 P2 Part 1: Model Mismatch Diagnosis (State-by-state, Link-by-link, & Online F0L).

Produces structured diagnostic report at:
  STUDY/viscdf_round37/P2/p2_diagnosis_part1.json

Constraints:
  - Uses ONLY dev / dev-C data (Round 35 KM H1 rejections, Round 34 & Round 36 F0L windows).
  - Never touches any of the 29 sealed GEN test scenes or frozen build trees.
"""
from collections import Counter, defaultdict
import ctypes as ct
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import torch

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WT = ROOT / '.worktrees/viscdf-paper-round26'
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
FROZEN_TREE = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree'

for p in (
    WT / 'experiments/viscdf_round36',
    WT / 'experiments/viscdf_round35',
    WT / 'experiments/viscdf_round34',
    WT / 'experiments/viscdf_round33',
    WT / 'experiments/viscdf_round32',
    FROZEN_TREE / 'src/care_collision_cdf/scripts',
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common36 import read, save, sha
from map_resolution import (
    CHECKPOINT,
    CHECKPOINT_SHA,
    FrozenGeometry,
    occupied_lattice,
    prepare_lattice,
)
from routes36 import layouts
from collision_cdf_model import CollisionCDF

FIELD = re.compile(r'([A-Za-z0-9_]+)=([^ ,]+)')
VOXEL_SIZE_M = 0.05
VOXEL_CIRCUMRADIUS_M = 0.5 * math.sqrt(3.0) * VOXEL_SIZE_M  # 0.04330127018922193 m
LOCAL_PROX_MARGIN_M = 0.025
GCDF_SAFETY_MARGIN = 0.010
URDF_PRIM = FROZEN_TREE / 'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
URDF_MESH = FROZEN_TREE / 'src/arm_description/urdf/Arm.urdf'


def quantiles(vals):
    arr = np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return dict(count=0, min=None, p10=None, median=None, p90=None, max=None, mean=None)
    return dict(
        count=int(len(arr)),
        min=float(np.min(arr)),
        p10=float(np.percentile(arr, 10)),
        median=float(np.median(arr)),
        p90=float(np.percentile(arr, 90)),
        max=float(np.max(arr)),
        mean=float(np.mean(arr)),
    )


def parse_primitive_catalog(urdf_path: Path, ignored=('base_link', 'link1')):
    """Replicate VbcPrimitiveModel::load ordering (std::map sorted by link name)."""
    root = ET.parse(urdf_path).getroot()
    by_link = {}
    for link in root.findall('link'):
        name = link.attrib['name']
        if name in ignored:
            continue
        cols = link.findall('collision')
        if not cols:
            continue
        entries = []
        for idx, c in enumerate(cols):
            cname = c.attrib.get('name', f'{name}_col{idx}')
            geom = c.find('geometry')
            child = list(geom)[0]
            kind = child.tag
            dims = dict(child.attrib)
            entries.append(dict(
                link_name=name,
                collision_name=cname,
                collision_index=idx,
                kind=kind,
                dims=dims,
            ))
        by_link[name] = entries
    catalog = []
    for lname in sorted(by_link):
        for entry in by_link[lname]:
            entry['primitive_index'] = len(catalog)
            catalog.append(entry)
    return catalog


def parse_trajectories(archive, csv_name):
    out = {}
    if csv_name not in archive.namelist():
        return out
    for row in csv.DictReader(io.StringIO(archive.read(csv_name).decode())):
        stamp = int(row['field.header.stamp'])
        pts = []
        times = []
        i = 0
        while row.get(f'field.points{i}.positions0'):
            pts.append([float(row[f'field.points{i}.positions{j}']) for j in range(7)])
            t_sec = row.get(f'field.points{i}.time_from_start')
            times.append(float(t_sec) * 1e-9 if t_sec not in (None, '') else i * 0.05)
            i += 1
        if pts:
            out[stamp] = (np.asarray(pts, dtype=float), np.asarray(times, dtype=float))
    return out


def eval_gcdf_with_grad(cdf: CollisionCDF, pts_xyz: np.ndarray, qs: np.ndarray):
    """Evaluate f(p, q) and ||grad_q f(p, q)||_2 for paired rows [B, 3] and [B, 7]."""
    p_t = torch.as_tensor(pts_xyz, dtype=torch.float32, device=cdf.device)
    q_t = torch.as_tensor(qs, dtype=torch.float32, device=cdf.device)
    d, g = cdf.pair_distance_and_gradient(p_t, q_t)
    return d.cpu().numpy().astype(float), g.cpu().numpy().astype(float)


def true_cspace_dist_to_primitive_collision(geom: FrozenGeometry, q0: np.ndarray, point_xyz: np.ndarray):
    """Estimate signed joint-space L2 distance (rad) from q0 to d_center(q, point_xyz) == 0.

    If d_center(q0, p) <= 0 (already inside primitive), returns <= 0 (negative distance to escape).
    Uses multi-step finite-difference gradient ascent/descent in joint space on d_center(q, p).
    """
    pt = np.ascontiguousarray(point_xyz.reshape(1, 3), dtype=float)
    d_buf = np.empty(1, dtype=np.float32)
    o_buf = np.empty(1, dtype=np.int32)

    def eval_d(q):
        if geom.lib.d1_centers(np.ascontiguousarray(q, float), pt, 1, d_buf, o_buf):
            raise RuntimeError('d1_centers failed')
        return float(d_buf[0])

    d0 = eval_d(q0)
    sign = 1.0 if d0 > 0.0 else -1.0  # >0: descend toward 0; <=0: ascend toward 0
    q = q0.copy()
    eps = 1e-4
    for _ in range(60):
        dc = eval_d(q)
        if sign > 0 and dc <= 1e-5:
            break
        if sign < 0 and dc >= -1e-5:
            break
        g = np.empty(7, dtype=float)
        for j in range(7):
            qp = q.copy(); qp[j] += eps
            qm = q.copy(); qm[j] -= eps
            g[j] = (eval_d(qp) - eval_d(qm)) / (2.0 * eps)
        gn = float(np.linalg.norm(g))
        if gn < 1e-8:
            break
        # Newton step along gradient to reach d == 0, clamped to 0.05 rad
        step = np.clip(-dc / (gn * gn), -0.05 / gn, 0.05 / gn)
        q = np.clip(q + step * g, geom.limits[:, 0], geom.limits[:, 1])
    dist_rad = float(np.linalg.norm(q - q0))
    return sign * dist_rad, float(eval_d(q))


def load_mesh_geometry():
    """Load exact Arm.urdf STL mesh geometry from generate_scenes.py for comparison."""
    import contextlib
    import importlib.util
    for p in (WT / 'experiments/viscdf_round24', WT / 'experiments/viscdf_round23'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    spec = importlib.util.spec_from_file_location(
        '_p2_mesh_geom', WT / 'experiments/viscdf_round24/generate_scenes.py'
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tmp_mesh = ROOT / '.runtime_tmp/viscdf_round37/p2_mesh_tmp'
    tmp_mesh.mkdir(parents=True, exist_ok=True)
    mod.TMP = tmp_mesh
    with contextlib.redirect_stdout(io.StringIO()):
        mg = mod.Geometry()
    return mg


def mesh_point_distance(mg, q: np.ndarray, point_xyz: np.ndarray, voxel_size: float = 0.0):
    """Exact FCL distance from moving Arm.urdf meshes to point (or cube of side voxel_size)."""
    indices = np.flatnonzero(mg.owners > 0)  # moving links (>0 excludes base_link)
    handles = (ct.c_void_p * len(indices))(*(mg.parts[j][2] for j in indices))
    body = np.ascontiguousarray(mg.body(q)[indices])
    owners = np.ascontiguousarray(mg.owners[indices])
    side = max(voxel_size, 1e-6)
    box = np.ascontiguousarray(
        np.array([[point_xyz[0], point_xyz[1], point_xyz[2], side, side, side]], dtype=float)
    )
    out = np.empty(len(indices), dtype=float)
    cnt = mg.lib.scene_constraints(handles, body, len(indices), owners, box, 1, 1 | 8, out)
    if cnt != len(out):
        raise RuntimeError('mesh scene_constraints count mismatch')
    best_i = int(np.argmin(out))
    part_idx = int(indices[best_i])
    return float(out[best_i]), str(mg.parts[part_idx][0])


def analyze_online_f0l_windows(label, zip_paths):
    """Audit all final verification_outcome rejections across online F0L windows."""
    total_outcomes = 0
    total_safe = 0
    total_unsafe = 0
    by_gate = Counter()
    by_gate_view = Counter()
    occ_mismatch_count = 0       # gcdf_occupied where hard_occupied_learned_min_d >= 0.010 and occupied_volume_min_m < 0
    occ_learned_viol_count = 0   # gcdf_occupied where hard_occupied_learned_min_d < 0.010
    occ_mixed_mismatch_count = 0 # gcdf_mixed where occupied_volume_min_m < 0 and learned_occ >= 0.010
    occ_center_neg = 0
    occ_center_pos = 0
    occ_center_in_local_band = 0 # d_center <= 0.025 m
    occ_center_only_final_band = 0 # 0.025 < d_center < 0.043301 m
    occ_vol_vals = []
    occ_center_vals = []
    occ_fg_dmin_vals = []
    occ_local_dmin_vals = []
    per_window = []

    for zp in sorted(zip_paths):
        tag = zp.stem
        with zipfile.ZipFile(zp) as z:
            res = json.loads(z.read('window/result.json'))
            arm_ns = int(res['clock']['arm_clock_ns'])
            cutoff_ns = int(res['clock']['cutoff_ros_ns'])
            # Load final_gcdf_selector_summary and local_planner_summary
            fg = []
            if 'native/final_gcdf_selector_summary.csv' in z.namelist():
                for row in csv.DictReader(io.StringIO(z.read('native/final_gcdf_selector_summary.csv').decode())):
                    fg.append((int(row['%time']), dict(FIELD.findall(row['field.data']))))
            lp = []
            if 'native/local_planner_summary.csv' in z.namelist():
                for row in csv.DictReader(io.StringIO(z.read('native/local_planner_summary.csv').decode())):
                    d = dict(FIELD.findall(row['field.data']))
                    if d.get('event') == 'candidate_published':
                        lp.append((int(row['%time']), d))
            win_unsafe = 0
            win_occ = 0
            win_occ_mm = 0
            fg_idx = 0
            if 'native/verification_outcome.csv' in z.namelist():
                for row in csv.DictReader(io.StringIO(z.read('native/verification_outcome.csv').decode())):
                    t = int(row['%time'])
                    if not (arm_ns <= t <= cutoff_ns):
                        continue
                    evt = dict(FIELD.findall(row['field.data']))
                    total_outcomes += 1
                    r = evt.get('result', 'unknown')
                    if r == 'safe':
                        total_safe += 1
                        continue
                    total_unsafe += 1
                    win_unsafe += 1
                    gate = evt.get('safety_gate', 'unknown')
                    view = evt.get('verification_view', 'unknown')
                    by_gate[gate] += 1
                    by_gate_view[f'{gate}|{view}'] += 1

                    # Find latest final_gcdf_selector_summary at or before t
                    while fg_idx + 1 < len(fg) and fg[fg_idx + 1][0] <= t:
                        fg_idx += 1
                    fg_dmin = None
                    if fg and fg[fg_idx][0] <= t:
                        raw_d = fg[fg_idx][1].get('d_min')
                        if raw_d not in (None, 'nan'):
                            fg_dmin = float(raw_d)

                    occ_vol_raw = evt.get('occupied_volume_min_m')
                    occ_vol = float(occ_vol_raw) if occ_vol_raw not in (None, 'nan', 'inf', '-inf') else None
                    hard_occ_raw = evt.get('hard_occupied_learned_min_d')
                    hard_occ = float(hard_occ_raw) if hard_occ_raw not in (None, 'nan', 'inf', '-inf') else None
                    raw_learned_raw = evt.get('raw_learned_min_d')
                    raw_learned = float(raw_learned_raw) if raw_learned_raw not in (None, 'nan', 'inf', '-inf') else None

                    # Choose best available learned min_d for occupied
                    learned_d = hard_occ if hard_occ is not None else (raw_learned if raw_learned is not None else fg_dmin)

                    if gate == 'gcdf_occupied':
                        win_occ += 1
                        if occ_vol is not None:
                            occ_vol_vals.append(occ_vol)
                            c_m = occ_vol + VOXEL_CIRCUMRADIUS_M
                            occ_center_vals.append(c_m)
                            if c_m <= 0.0:
                                occ_center_neg += 1
                            else:
                                occ_center_pos += 1
                            if c_m <= LOCAL_PROX_MARGIN_M:
                                occ_center_in_local_band += 1
                            else:
                                occ_center_only_final_band += 1
                        if learned_d is not None:
                            occ_fg_dmin_vals.append(learned_d)
                        # Check local planner min_d near raw_candidate_stamp_ns
                        raw_ns = int(evt.get('raw_candidate_stamp_ns', 0) or 0)
                        if raw_ns > 0:
                            cands = [d for lt, d in lp if raw_ns <= lt <= t]
                            if cands:
                                md = cands[-1].get('min_d')
                                if md not in (None, 'nan', 'inf', '-inf'):
                                    occ_local_dmin_vals.append(float(md))
                        if occ_vol is not None and occ_vol < 0.0 and (learned_d is None or learned_d >= GCDF_SAFETY_MARGIN):
                            occ_mismatch_count += 1
                            win_occ_mm += 1
                        elif learned_d is not None and learned_d < GCDF_SAFETY_MARGIN:
                            occ_learned_viol_count += 1
                    elif gate == 'gcdf_mixed':
                        if occ_vol is not None and occ_vol < 0.0 and (hard_occ is None or hard_occ >= GCDF_SAFETY_MARGIN):
                            occ_mixed_mismatch_count += 1
            per_window.append(dict(
                tag=tag,
                reached=bool(res.get('reached', False)),
                unsafe=win_unsafe,
                gcdf_occupied=win_occ,
                gcdf_occupied_model_mismatch=win_occ_mm,
            ))

    return dict(
        cohort=label,
        windows=len(zip_paths),
        total_outcomes=total_outcomes,
        total_safe=total_safe,
        total_unsafe=total_unsafe,
        unsafe_by_gate=dict(by_gate.most_common()),
        unsafe_by_gate_view=dict(by_gate_view.most_common()),
        gcdf_occupied_total=by_gate.get('gcdf_occupied', 0),
        gcdf_occupied_model_mismatch=occ_mismatch_count,
        gcdf_occupied_learned_below_0_01=occ_learned_viol_count,
        gcdf_mixed_with_occ_mismatch=occ_mixed_mismatch_count,
        gcdf_occupied_share_of_all_unsafe=(by_gate.get('gcdf_occupied', 0) / total_unsafe) if total_unsafe else 0.0,
        model_mismatch_share_of_all_unsafe=(occ_mismatch_count / total_unsafe) if total_unsafe else 0.0,
        model_mismatch_share_of_gcdf_occupied=(occ_mismatch_count / by_gate['gcdf_occupied']) if by_gate.get('gcdf_occupied') else 0.0,
        occ_center_le_0=occ_center_neg,
        occ_center_gt_0=occ_center_pos,
        occ_center_in_local_25mm_band=occ_center_in_local_band,
        occ_center_only_in_final_25_to_43mm_band=occ_center_only_final_band,
        occ_vol_m=quantiles(occ_vol_vals),
        occ_center_m=quantiles(occ_center_vals),
        occ_final_gcdf_dmin=quantiles(occ_fg_dmin_vals),
        occ_local_planner_dmin=quantiles(occ_local_dmin_vals),
        windows_with_gcdf_occupied=sum(1 for w in per_window if w['gcdf_occupied'] > 0),
        per_window=per_window,
    )


def main():
    t0 = time.monotonic()
    if sha(CHECKPOINT) != CHECKPOINT_SHA:
        raise RuntimeError('Frozen GCDF checkpoint SHA mismatch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cdf = CollisionCDF(str(CHECKPOINT), device=device, checkpoint_key='5000', activation='relu')
    geom = FrozenGeometry()
    mg = load_mesh_geometry()

    catalog = parse_primitive_catalog(URDF_PRIM)
    # Cross-check against d1_geometry.so
    for i, entry in enumerate(catalog):
        so_link = geom.lib.d1_link_name(i).decode()
        if so_link != entry['link_name']:
            raise RuntimeError(f'Primitive {i} link mismatch: {so_link} != {entry["link_name"]}')
    print(f'[P2] Verified {len(catalog)} primitives in d1_geometry.so against Arm_with_self_filter_collision.urdf', flush=True)

    # Load H1 artifacts
    h1_path = STUDY / 'viscdf_round36/H1/h1_complete.json'
    rej_path = STUDY / 'viscdf_round36/H1/rejections.json'
    h1 = read(h1_path)
    rej = read(rej_path)
    rows = rej['rows']
    enriched = h1['enriched_rows']
    assert len(rows) == 1165 and len(enriched) == 1165

    # Build map from (tag, seq) -> cluster_id and identify the 41 deduplicated candidate representatives
    scenes = {layout['index']: layout for layout in layouts()}
    occ_by_layout = {}
    for d in h1['deduplication_table']:
        layout = d['layout']
        occ_xyz, radius, n_occ, n_mask = occupied_lattice(scenes[layout]['obstacles'], 1)
        occ_by_layout[layout] = (occ_xyz, radius)

    # Load raw and audited trajectories for all 12 KM windows
    zip_cache = {}
    for r in rows:
        tag = r['tag']
        if tag not in zip_cache:
            zp = STUDY / 'viscdf_round35/paper_windows/round35' / f'{tag}.zip'
            with zipfile.ZipFile(zp) as z:
                raw_t = parse_trajectories(z, 'native/raw_candidate_trajectory.csv')
                aud_t = parse_trajectories(z, 'native/audited_candidate_trajectory.csv')
                vo_map = {}
                for vr in csv.DictReader(io.StringIO(z.read('native/verification_outcome.csv').decode())):
                    vd = dict(FIELD.findall(vr['field.data']))
                    vo_map[int(vd['seq'])] = (int(vr['%time']), vd)
                local_sel = []
                if 'native/local_cdf_selector_summary.csv' in z.namelist():
                    for sr in csv.DictReader(io.StringIO(z.read('native/local_cdf_selector_summary.csv').decode())):
                        local_sel.append((int(sr['%time']), dict(FIELD.findall(sr['field.data']))))
                final_sel = []
                if 'native/final_gcdf_selector_summary.csv' in z.namelist():
                    for sr in csv.DictReader(io.StringIO(z.read('native/final_gcdf_selector_summary.csv').decode())):
                        final_sel.append((int(sr['%time']), dict(FIELD.findall(sr['field.data']))))
            zip_cache[tag] = (raw_t, aud_t, vo_map, local_sel, final_sel)

    print(f'[P2] Loaded {len(zip_cache)} KM window zips in {time.monotonic()-t0:.1f}s', flush=True)

    # -------------------------------------------------------------------------
    # Evaluate EVERY ONE of the 1,165 rows on BOTH audited and raw trajectories
    # -------------------------------------------------------------------------
    aud_link_all = Counter()
    aud_prim_all = Counter()
    aud_link_335 = Counter()
    aud_prim_335 = Counter()
    raw_link_all = Counter()
    raw_link_540 = Counter()
    aud_band_counts = Counter()
    raw_band_counts = Counter()
    aud_knot_bucket = Counter()
    raw_knot_bucket = Counter()
    aud_parity_errs = []
    aud_vs_mesh_335 = []
    aud_gcdf_at_worst_335 = []
    aud_grad_norm_335 = []
    aud_d_center_335 = []
    aud_d_vol_335 = []
    aud_mesh_inside_335 = 0
    aud_mesh_outside_335 = 0
    aud_view_counts = Counter()

    d_buf_by_layout = {l: (np.empty(len(v[0]), np.float32), np.empty(len(v[0]), np.int32)) for l, v in occ_by_layout.items()}

    # Pre-collect worst pairs for batched GPU GCDF eval
    row_aud_worst = []
    row_raw_worst = []

    for idx, (r, er) in enumerate(zip(rows, enriched)):
        tag = r['tag']
        layout = r['layout']
        raw_t, aud_t, vo_map, _, _ = zip_cache[tag]
        occ_xyz, radius = occ_by_layout[layout]
        d_buf, o_buf = d_buf_by_layout[layout]
        _, vd = vo_map[r['seq']]
        view = vd.get('verification_view', 'unknown')
        aud_view_counts[view] += 1

        # Audited trajectory
        aud_entry = aud_t.get(r['audited_stamp_ns'])
        raw_entry = raw_t.get(r['raw_stamp_ns'])
        assert raw_entry is not None, f'Missing raw traj for {tag} seq={r["seq"]}'
        q_raw, t_raw = raw_entry
        if aud_entry is not None:
            q_aud, t_aud = aud_entry
        else:
            q_aud, t_aud = q_raw, t_raw

        # Scan audited knots
        best_a = (math.inf, -1, -1, -1)  # (d_center, knot, voxel_idx, prim_idx)
        for k, q in enumerate(q_aud):
            if geom.lib.d1_centers(np.ascontiguousarray(q, float), occ_xyz, len(occ_xyz), d_buf, o_buf):
                raise RuntimeError('d1_centers failed')
            vi = int(d_buf.argmin())
            dc = float(d_buf[vi])
            if dc < best_a[0]:
                best_a = (dc, k, vi, int(o_buf[vi]))

        # Scan raw knots
        best_r = (math.inf, -1, -1, -1)
        for k, q in enumerate(q_raw):
            if geom.lib.d1_centers(np.ascontiguousarray(q, float), occ_xyz, len(occ_xyz), d_buf, o_buf):
                raise RuntimeError('d1_centers failed')
            vi = int(d_buf.argmin())
            dc = float(d_buf[vi])
            if dc < best_r[0]:
                best_r = (dc, k, vi, int(o_buf[vi]))

        dc_a, ka, via, pia = best_a
        dc_r, kr, vir, pir = best_r
        vol_a = dc_a - VOXEL_CIRCUMRADIUS_M
        if r['final_occupied_m'] is not None:
            aud_parity_errs.append(abs(vol_a - r['final_occupied_m']))

        link_a = catalog[pia]['link_name']
        col_a = catalog[pia]['collision_name']
        link_r = catalog[pir]['link_name']
        col_r = catalog[pir]['collision_name']

        aud_link_all[link_a] += 1
        aud_prim_all[f'{link_a}:{col_a}'] += 1
        raw_link_all[link_r] += 1

        if dc_a <= 0.0:
            aud_band_counts['d_center <= 0 (inside primitive)'] += 1
        elif dc_a <= LOCAL_PROX_MARGIN_M:
            aud_band_counts['0 < d_center <= 25mm (in LOCAL band)'] += 1
        elif dc_a < VOXEL_CIRCUMRADIUS_M:
            aud_band_counts['25mm < d_center < 43.3mm (INVISIBLE to LOCAL!)'] += 1
        else:
            aud_band_counts['d_center >= 43.3mm (safe)'] += 1

        if dc_r <= 0.0:
            raw_band_counts['d_center <= 0 (inside primitive)'] += 1
            raw_link_540[link_r] += 1
        elif dc_r <= LOCAL_PROX_MARGIN_M:
            raw_band_counts['0 < d_center <= 25mm (in LOCAL band)'] += 1
        elif dc_r < VOXEL_CIRCUMRADIUS_M:
            raw_band_counts['25mm < d_center < 43.3mm (INVISIBLE to LOCAL!)'] += 1
        else:
            raw_band_counts['d_center >= 43.3mm (safe)'] += 1

        aud_knot_bucket['k=0' if ka == 0 else ('k=1..5' if ka <= 5 else f'k>5 (k={ka}/{len(q_aud)-1})' if ka >= len(q_aud)-2 else 'k>5_mid')] += 1
        raw_knot_bucket['k=0' if kr == 0 else ('k=1..5' if kr <= 5 else 'k=6..20')] += 1

        is_335 = (er['final_occupied_center_m'] is not None and er['final_occupied_center_m'] <= 0.0)
        if is_335:
            aud_link_335[link_a] += 1
            aud_prim_335[f'{link_a}:{col_a}'] += 1
            aud_d_center_335.append(dc_a)
            aud_d_vol_335.append(vol_a)

        row_aud_worst.append(dict(
            global_idx=idx,
            layout=layout,
            tag=tag,
            seq=r['seq'],
            view=view,
            has_aud_csv=(aud_entry is not None),
            n_aud_knots=len(q_aud),
            n_raw_knots=len(q_raw),
            dc_a=dc_a,
            vol_a=vol_a,
            final_occ_logged=r['final_occupied_m'],
            ka=ka,
            via=via,
            pia=pia,
            link_a=link_a,
            col_a=col_a,
            q_ka=q_aud[ka],
            xyz_a=occ_xyz[via],
            is_335=is_335,
            dc_r=dc_r,
            kr=kr,
            vir=vir,
            pir=pir,
            link_r=link_r,
            col_r=col_r,
            q_kr=q_raw[kr],
            xyz_r=occ_xyz[vir],
        ))

    # Batch evaluate GCDF + gradient at the exact worst (xyz, q_k) for ALL 1,165 rows (audited & raw)
    aud_pts = np.asarray([x['xyz_a'] for x in row_aud_worst], dtype=float)
    aud_qs = np.asarray([x['q_ka'] for x in row_aud_worst], dtype=float)
    aud_gcdf, aud_grad = eval_gcdf_with_grad(cdf, aud_pts, aud_qs)
    aud_gnorm = np.linalg.norm(aud_grad, axis=1)

    raw_pts = np.asarray([x['xyz_r'] for x in row_aud_worst], dtype=float)
    raw_qs = np.asarray([x['q_kr'] for x in row_aud_worst], dtype=float)
    raw_gcdf, raw_grad = eval_gcdf_with_grad(cdf, raw_pts, raw_qs)
    raw_gnorm = np.linalg.norm(raw_grad, axis=1)

    for i, x in enumerate(row_aud_worst):
        x['gcdf_at_worst_a'] = float(aud_gcdf[i])
        x['grad_norm_a'] = float(aud_gnorm[i])
        x['gcdf_at_worst_r'] = float(raw_gcdf[i])
        x['grad_norm_r'] = float(raw_gnorm[i])
        if x['is_335']:
            aud_gcdf_at_worst_335.append(float(aud_gcdf[i]))
            aud_grad_norm_335.append(float(aud_gnorm[i]))

    # Compute exact Arm.urdf STL mesh distance on ALL 335 rows (deduped by (q_ka, xyz_a) for speed)
    mesh_cache = {}
    mesh_link_335 = Counter()
    for x in row_aud_worst:
        if not x['is_335']:
            continue
        key = (tuple(np.round(x['q_ka'], 6)), tuple(np.round(x['xyz_a'], 4)))
        if key not in mesh_cache:
            d_pt, mlink = mesh_point_distance(mg, x['q_ka'], x['xyz_a'], voxel_size=0.0)
            d_cube, mlink_c = mesh_point_distance(mg, x['q_ka'], x['xyz_a'], voxel_size=VOXEL_SIZE_M)
            mesh_cache[key] = (d_pt, mlink, d_cube, mlink_c)
        d_pt, mlink, d_cube, mlink_c = mesh_cache[key]
        x['mesh_pt_dist_a'] = d_pt
        x['mesh_pt_link_a'] = mlink
        x['mesh_cube_dist_a'] = d_cube
        aud_vs_mesh_335.append(d_pt)
        mesh_link_335[mlink] += 1
        if d_pt <= 1e-4:
            aud_mesh_inside_335 += 1
        else:
            aud_mesh_outside_335 += 1

    print(f'[P2] Audited 1,165 rows (335 d_center<=0: mesh_inside={aud_mesh_inside_335}, mesh_outside={aud_mesh_outside_335}) in {time.monotonic()-t0:.1f}s', flush=True)

    # -------------------------------------------------------------------------
    # Deep-dive on the 41 Deduplicated H1 Candidates
    # -------------------------------------------------------------------------
    row_by_key = {(x['tag'], x['seq']): x for x in row_aud_worst}
    candidates_41 = []
    cand41_link_aud = Counter()
    cand41_prim_aud = Counter()
    cand41_band_aud = Counter()
    cand41_cspace_errs = []

    for d_layout in h1['deduplication_table']:
        layout = d_layout['layout']
        occ_xyz, _ = occ_by_layout[layout]
        for cl in d_layout['clusters']:
            x = row_by_key[(cl['rep_tag'], cl['rep_seq'])]
            # Compute true joint-space L2 distance to d_center <= 0 for this worst (xyz, q_k)
            cspace_true_a, cspace_res_a = true_cspace_dist_to_primitive_collision(geom, x['q_ka'], x['xyz_a'])
            cspace_true_r, cspace_res_r = true_cspace_dist_to_primitive_collision(geom, x['q_kr'], x['xyz_r'])
            d_mesh_pt, mlink = mesh_point_distance(mg, x['q_ka'], x['xyz_a'], voxel_size=0.0)
            d_mesh_cube, _ = mesh_point_distance(mg, x['q_ka'], x['xyz_a'], voxel_size=VOXEL_SIZE_M)

            # Compare point sets at worst knot q_ka: LOCAL (<=0.025m) vs FINAL (<=0.043301m)
            d_buf, o_buf = d_buf_by_layout[layout]
            geom.lib.d1_centers(np.ascontiguousarray(x['q_ka'], float), occ_xyz, len(occ_xyz), d_buf, o_buf)
            n_local_occ = int(np.sum(d_buf <= LOCAL_PROX_MARGIN_M))
            n_final_occ = int(np.sum(d_buf <= VOXEL_CIRCUMRADIUS_M))
            n_only_final = int(np.sum((d_buf > LOCAL_PROX_MARGIN_M) & (d_buf <= VOXEL_CIRCUMRADIUS_M)))

            # Check Jacobian displacement bound for ||dq||_2 = 0.010 rad
            # Max single-joint displacement for 0.010 rad:
            max_disp_001 = max(
                float(geom.lib.d1_displacement(np.ascontiguousarray(np.eye(7)[j] * GCDF_SAFETY_MARGIN, float)))
                for j in range(7)
            )

            cand41_link_aud[x['link_a']] += 1
            cand41_prim_aud[f"{x['link_a']}:{x['col_a']}"] += 1
            if x['dc_a'] <= 0.0:
                band = 'd_center <= 0'
            elif x['dc_a'] <= LOCAL_PROX_MARGIN_M:
                band = '0 < d_center <= 25mm'
            else:
                band = '25mm < d_center < 43.3mm'
            cand41_band_aud[band] += 1
            cand41_cspace_errs.append(x['gcdf_at_worst_a'] - cspace_true_a)

            candidates_41.append(dict(
                layout=layout,
                cluster_id=cl['cluster_id'],
                proposals=cl['proposals'],
                rep_tag=cl['rep_tag'],
                rep_seq=cl['rep_seq'],
                view=x['view'],
                aud_worst_knot=x['ka'],
                aud_n_knots=x['n_aud_knots'],
                aud_link=x['link_a'],
                aud_collision=x['col_a'],
                aud_voxel_xyz=x['xyz_a'].tolist(),
                aud_d_center_m=x['dc_a'],
                aud_d_occ_vol_m=x['vol_a'],
                aud_final_occ_logged_m=x['final_occ_logged'],
                aud_gcdf_at_worst_rad=x['gcdf_at_worst_a'],
                aud_gcdf_grad_norm=x['grad_norm_a'],
                aud_true_cspace_dist_rad=cspace_true_a,
                aud_gcdf_minus_true_cspace_rad=x['gcdf_at_worst_a'] - cspace_true_a,
                aud_mesh_pt_dist_m=d_mesh_pt,
                aud_mesh_pt_link=mlink,
                aud_mesh_cube_dist_m=d_mesh_cube,
                aud_occ_in_local_25mm=n_local_occ,
                aud_occ_in_final_43mm=n_final_occ,
                aud_occ_invisible_to_local=n_only_final,
                aud_worst_visible_to_local=(x['dc_a'] <= LOCAL_PROX_MARGIN_M),
                raw_worst_knot=x['kr'],
                raw_link=x['link_r'],
                raw_collision=x['col_r'],
                raw_d_center_m=x['dc_r'],
                raw_d_occ_vol_m=x['dc_r'] - VOXEL_CIRCUMRADIUS_M,
                raw_gcdf_at_worst_rad=x['gcdf_at_worst_r'],
                raw_true_cspace_dist_rad=cspace_true_r,
            ))

    assert len(candidates_41) == 41

    # -------------------------------------------------------------------------
    # Unit & Eikonal verification on 500 random near-surface (x, q) pairs across all links
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(20261212)
    rand_qs = rng.uniform(geom.limits[:, 0], geom.limits[:, 1], size=(100, 7))
    # Sample points on the 5cm lattice that are within 0.05m of robot primitives
    _, _, full_grid, _ = prepare_lattice(1)
    full_grid = np.ascontiguousarray(full_grid, dtype=float)
    d_grid = np.empty(len(full_grid), np.float32)
    o_grid = np.empty(len(full_grid), np.int32)
    unit_pts, unit_qs, unit_dc, unit_links, unit_mesh_d = [], [], [], [], []
    for q in rand_qs:
        geom.lib.d1_centers(np.ascontiguousarray(q, float), full_grid, len(full_grid), d_grid, o_grid)
        inside = np.flatnonzero(d_grid <= 0.0)
        near = np.flatnonzero((d_grid > 0.0) & (d_grid <= 0.05))
        pick = []
        if len(inside) > 0:
            pick.extend(rng.choice(inside, size=min(4, len(inside)), replace=False).tolist())
        if len(near) > 0:
            pick.extend(rng.choice(near, size=min(4, len(near)), replace=False).tolist())
        for vi in pick:
            unit_pts.append(full_grid[vi])
            unit_qs.append(q)
            unit_dc.append(float(d_grid[vi]))
            unit_links.append(catalog[int(o_grid[vi])]['link_name'])
    unit_pts = np.asarray(unit_pts, dtype=float)
    unit_qs = np.asarray(unit_qs, dtype=float)
    unit_dc = np.asarray(unit_dc, dtype=float)
    u_gcdf, u_grad = eval_gcdf_with_grad(cdf, unit_pts, unit_qs)
    u_gnorm = np.linalg.norm(u_grad, axis=1)

    # Link-level false-safe rate on random inside-primitive points (d_center <= 0)
    by_link_inside = defaultdict(list)
    for dc, gval, lnk in zip(unit_dc, u_gcdf, unit_links):
        if dc <= 0.0:
            by_link_inside[lnk].append(float(gval))
    random_inside_by_link = {
        lnk: dict(
            count=len(vs),
            gcdf_ge_0_01_rate=float(np.mean(np.asarray(vs) >= GCDF_SAFETY_MARGIN)),
            gcdf_gt_0_rate=float(np.mean(np.asarray(vs) > 0.0)),
            gcdf_quantiles=quantiles(vs),
        )
        for lnk, vs in sorted(by_link_inside.items())
    }

    # Jacobian displacement bound across all joints for ||dq||_2 = 0.010 rad
    per_joint_disp_001 = {
        f'j{j+1}': float(geom.lib.d1_displacement(np.ascontiguousarray(np.eye(7)[j] * GCDF_SAFETY_MARGIN, float)))
        for j in range(7)
    }
    max_l2_disp_001 = float(geom.lib.d1_displacement(np.ascontiguousarray(np.ones(7) * (GCDF_SAFETY_MARGIN / math.sqrt(7.0)), float)))

    # -------------------------------------------------------------------------
    # Round 34 & Round 36 F0L Online Final Rejections
    # -------------------------------------------------------------------------
    r34_f0l_zips = []
    r34_res_dir = STUDY / 'viscdf_round34/RESULTS'
    for rp in sorted(r34_res_dir.glob('*.json')):
        d = json.loads(rp.read_text())
        if d.get('user_stack', d.get('arm')) == 'F0L':
            zp = STUDY / 'viscdf_round34/paper_windows/round34' / f'{rp.stem}.zip'
            if zp.is_file():
                r34_f0l_zips.append(zp)
    r36_f0l_zips = sorted((STUDY / 'viscdf_round36/paper_windows/round36').glob('c642r36af*.zip'))

    print(f'[P2] Auditing {len(r34_f0l_zips)} R34 F0L zips and {len(r36_f0l_zips)} R36 F0L zips...', flush=True)
    r34_audit = analyze_online_f0l_windows('round34_F0L', r34_f0l_zips)
    r36_audit = analyze_online_f0l_windows('round36_F0L', r36_f0l_zips)
    combined_audit = analyze_online_f0l_windows('round34_plus_round36_F0L', r34_f0l_zips + r36_f0l_zips)

    # Assemble full diagnostic report
    report = dict(
        generated_wall_ns=time.time_ns(),
        elapsed_s=time.monotonic() - t0,
        gcdf_checkpoint=str(CHECKPOINT),
        gcdf_checkpoint_sha256=CHECKPOINT_SHA,
        unit_and_threshold_analysis=dict(
            gcdf_output_unit='signed_joint_space_L2_distance_rad',
            evidence=dict(
                code_doc='collision_cdf_model.py (idiap/cdf MLPRegression), docs/model_assets.txt (Signed C-space distance; 25 mm is spatial sampling spacing, NOT obstacle radius), planner_c5_5_vbc_gcdf_regime.yaml L165-170, occupied_clearance.py L15',
                random_near_surface_eikonal_grad_norm=quantiles(u_gnorm),
                h1_all_1165_audited_grad_norm=quantiles(aud_grad_norm_335 + [x['grad_norm_a'] for x in row_aud_worst if not x['is_335']]),
                h1_335_inside_grad_norm=quantiles(aud_grad_norm_335),
                optimizer_threshold_rad=GCDF_SAFETY_MARGIN,
                final_voxel_circumradius_m=VOXEL_CIRCUMRADIUS_M,
                per_joint_max_workspace_disp_for_0_01rad_m=per_joint_disp_001,
                equal_norm_l2_0_01rad_disp_bound_m=max_l2_disp_001,
                unit_conversion_conclusion=(
                    '0.010 is joint-space L2 distance in radians; 43.301 mm (0.5*sqrt(3)*0.05 m) is workspace Euclidean voxel circumradius in meters. '
                    'Even at the worst joint lever arm, 0.010 rad produces <= 7.8 mm workspace displacement (and for wrist links <= 2.3 mm), '
                    'so threshold 0.010 rad cannot represent 43.3 mm voxel volume clearance. Moreover, cdf_25mm_v2 predicts positive C-space distance even when d_center <= 0.'
                ),
            ),
            random_inside_primitive_by_link=random_inside_by_link,
        ),
        point_set_and_pipeline_comparison=dict(
            map_source='IDENTICAL: both Channel::LOCAL and Channel::FINAL read the same MapIndex inside cpp_forbidden_voxel_gpu_shadow_node (/care_planner/confidence_map/points, 5 cm 38x38x23 lattice, same 1,227-cell startup prior, same 22-cell FIXED_MOUNT mask upstream, no downsampling).',
            geometry_backend_local_vs_final='IDENTICAL: both local_scp_pair_export and final_executable_gcdf_pair_export run gcdf_primitive_anchor_node on Arm_with_self_filter_collision.urdf with ignored_risk_links=[base_link, link1], body_inflation_m=0.0 (21 primitives).',
            critical_point_set_mismatch_1_search_band=(
                'cpp_forbidden_voxel_gpu_shadow_node.cpp L634-638: protect_occupied is TRUE only for Channel::FINAL and Channel::EXECUTION, FALSE for Channel::LOCAL! '
                'Therefore Channel::LOCAL uses search_margin = proximity_margin = 0.025 m (25 mm), while Channel::FINAL uses occupied_band = max(0.025, 0.04330127) = 0.04330127 m (43.3 mm) and protects worst_occupied from pair caps. '
                'Any occupied voxel with 25 mm < d_center <= 43.3 mm is COMPLETELY INVISIBLE to the optimizer (LOCAL) yet REJECTED by FINAL!'
            ),
            critical_point_set_mismatch_2_constraint_function=(
                'Even when an occupied voxel IS in the LOCAL batch (d_center <= 25 mm), local_sparse_scp_planner.cpp ONLY constrains neural batch.distance[i] >= 0.010 rad and IGNORES batch.approx_body_clearance_m[i] (and CARE_OCCUPIED_VOLUME_QP_ENABLED=false). '
                'Final check (optimized_trajectory_continuity_node.py + occupied_clearance.py) enforces BOTH neural batch.distance >= 0.010 AND metric approx_body_clearance_m - 0.04330127 >= 0.0 m.'
            ),
            critical_point_set_mismatch_3_horizon_and_executable=(
                'In REPAIR/PROBE, local_sparse_scp_planner only enforces ordinary CDF rows on k=1..5 (constraint_horizon_steps=5) and always skips k=0; final check audits the full constructed executable (measured-rebased prefix + braking + hold, or full_horizon in NORMAL).'
            ),
            robot_geometry_comparison_cdf_vs_primitives=(
                'occupied_clearance.py / gcdf_primitive_anchor_node use 21 analytic Box/Cylinder primitives in Arm_with_self_filter_collision.urdf (including wrist_link3_sensor1/2 blocks). '
                'Arm.urdf uses STL meshes for links + separate fixed sensor links (*_sensor*_link). '
                'cdf_25mm_v2 training URDF/mesh provenance was never remotely verified against Arm_with_self_filter_collision.urdf (see docs/model_assets.txt L23) and exhibits severe false-safe bias especially on specific links (see link breakdown).'
            ),
        ),
        h1_1165_rows_diagnosis=dict(
            total_rows=len(row_aud_worst),
            audited_csv_matched=sum(1 for x in row_aud_worst if x['has_aud_csv']),
            audited_vs_logged_final_occ_abs_err_m=quantiles(aud_parity_errs),
            verification_views=dict(aud_view_counts),
            audited_band_breakdown=dict(aud_band_counts),
            raw_band_breakdown=dict(raw_band_counts),
            audited_knot_buckets=dict(aud_knot_bucket),
            raw_knot_buckets=dict(raw_knot_bucket),
            audited_all_1165_by_link=dict(aud_link_all.most_common()),
            audited_all_1165_by_primitive=dict(aud_prim_all.most_common()),
            raw_all_1165_by_link=dict(raw_link_all.most_common()),
            raw_540_inside_by_link=dict(raw_link_540.most_common()),
            subset_335_center_le_0=dict(
                count=len(aud_d_center_335),
                by_link=dict(aud_link_335.most_common()),
                by_primitive=dict(aud_prim_335.most_common()),
                d_center_m=quantiles(aud_d_center_335),
                d_occ_vol_m=quantiles(aud_d_vol_335),
                gcdf_pred_at_worst_voxel_rad=quantiles(aud_gcdf_at_worst_335),
                gcdf_grad_norm_at_worst_voxel=quantiles(aud_grad_norm_335),
                arm_urdf_mesh_pt_dist_m=quantiles(aud_vs_mesh_335),
                arm_urdf_mesh_inside_count=aud_mesh_inside_335,
                arm_urdf_mesh_outside_count=aud_mesh_outside_335,
                arm_urdf_mesh_nearest_link=dict(mesh_link_335.most_common()),
            ),
        ),
        h1_41_dedup_candidates=dict(
            count=len(candidates_41),
            by_link=dict(cand41_link_aud.most_common()),
            by_primitive=dict(cand41_prim_aud.most_common()),
            by_band=dict(cand41_band_aud.most_common()),
            worst_visible_to_local_25mm_count=sum(1 for c in candidates_41 if c['aud_worst_visible_to_local']),
            worst_invisible_to_local_25mm_count=sum(1 for c in candidates_41 if not c['aud_worst_visible_to_local']),
            gcdf_at_worst_rad=quantiles([c['aud_gcdf_at_worst_rad'] for c in candidates_41]),
            true_cspace_dist_rad=quantiles([c['aud_true_cspace_dist_rad'] for c in candidates_41]),
            gcdf_minus_true_cspace_rad=quantiles(cand41_cspace_errs),
            candidates=candidates_41,
        ),
        online_f0l_rejections=dict(
            round34=r34_audit,
            round36=r36_audit,
            combined_r34_r36=combined_audit,
        ),
    )

    out_path = STUDY / 'viscdf_round37/P2/p2_diagnosis_part1.json'
    save(out_path, report)
    print(f'[P2] Saved {out_path} in {time.monotonic()-t0:.1f}s', flush=True)

    # Concise stdout summary
    print('\n=== UNIT & EIKONAL ===')
    print('  random near-surface ||grad_q f||_2:', json.dumps(report['unit_and_threshold_analysis']['evidence']['random_near_surface_eikonal_grad_norm']))
    print('  max disp for 0.01 rad per joint (m):', json.dumps(per_joint_disp_001))
    print('  random inside primitive (d_center<=0) false-safe rate by link:')
    for lnk, st in random_inside_by_link.items():
        print(f'    {lnk:12s}: n={st["count"]:3d}, gcdf>=0.01: {st["gcdf_ge_0_01_rate"]:.3f}, gcdf_med={st["gcdf_quantiles"]["median"]:.4f} rad')

    print('\n=== H1 1,165 ROWS & 335 INSIDE-PRIMITIVE BREAKDOWN ===')
    print('  audited parity err max (m):', report['h1_1165_rows_diagnosis']['audited_vs_logged_final_occ_abs_err_m']['max'])
    print('  audited bands (1165):', dict(aud_band_counts))
    print('  raw bands (1165):    ', dict(raw_band_counts))
    print('  audited 1165 by link:', dict(aud_link_all.most_common()))
    print('  audited 335 by link: ', dict(aud_link_335.most_common()))
    print('  audited 335 by prim: ', dict(aud_prim_335.most_common()))
    print('  335 d_center (m):    ', json.dumps(quantiles(aud_d_center_335)))
    print('  335 gcdf@worst (rad):', json.dumps(quantiles(aud_gcdf_at_worst_335)))
    print('  335 Arm.urdf mesh:   inside=', aud_mesh_inside_335, 'outside=', aud_mesh_outside_335, 'mesh_pt_dist=', json.dumps(quantiles(aud_vs_mesh_335)))

    print('\n=== 41 DEDUPLICATED CANDIDATES ===')
    print('  41 by link:', dict(cand41_link_aud.most_common()))
    print('  41 by prim:', dict(cand41_prim_aud.most_common()))
    print('  41 by band:', dict(cand41_band_aud.most_common()))
    print('  41 gcdf@worst:', json.dumps(quantiles([c['aud_gcdf_at_worst_rad'] for c in candidates_41])))
    print('  41 true_cspace:', json.dumps(quantiles([c['aud_true_cspace_dist_rad'] for c in candidates_41])))
    print('  41 gcdf - true_cspace:', json.dumps(quantiles(cand41_cspace_errs)))

    print('\n=== R34 & R36 ONLINE F0L FINAL REJECTIONS ===')
    for aud in (r34_audit, r36_audit, combined_audit):
        print(
            f"  {aud['cohort']:25s}: wins={aud['windows']:2d}, unsafe={aud['total_unsafe']:5d}, "
            f"gcdf_occ={aud['gcdf_occupied_total']:4d} ({100*aud['gcdf_occupied_share_of_all_unsafe']:.1f}%), "
            f"model_mismatch={aud['gcdf_occupied_model_mismatch']:4d} ({100*aud['model_mismatch_share_of_all_unsafe']:.1f}% of unsafe, "
            f"{100*aud['model_mismatch_share_of_gcdf_occupied']:.1f}% of gcdf_occ), "
            f"learned<0.01={aud['gcdf_occupied_learned_below_0_01']}, "
            f"d_ctr<=0={aud['occ_center_le_0']}, d_ctr>0={aud['occ_center_gt_0']}, "
            f"in_25mm={aud['occ_center_in_local_25mm_band']}, only_25_43mm={aud['occ_center_only_in_final_25_to_43mm_band']}"
        )
        print('    gates:', aud['unsafe_by_gate'])


if __name__ == '__main__':
    main()
