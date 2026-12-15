#!/usr/bin/env python3
"""Round 39 P5 Descriptive Safety, STL Mesh, UNKNOWN Cube Penetration, Tracking Error, and FREE-Overlap Metrics.

Strictly descriptive (no hypothesis tests); runs ONLY after all P4 windows complete (NOPEEK lifted).
Writes STUDY/viscdf_round39/P5/amendment_safety_metrics.json.
"""
import collections
import concurrent.futures
import csv
import io
import json
import math
import os
import statistics
import struct
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

CODE = Path(__file__).resolve().parent
for _p in reversed((
    CODE,
    CODE.parent / 'viscdf_round38',
    CODE.parent / 'viscdf_round37',
    CODE.parent / 'viscdf_round36',
    CODE.parent / 'viscdf_round35',
    CODE.parent / 'viscdf_round34',
    CODE.parent / 'viscdf_round33',
    CODE.parent / 'viscdf_round32',
)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import a1_safety_forensics39 as sf
from common39 import OUT, ROOT, beijing_now, read, save
from cube_measure32 import CENTERS, intersections

TEST_ARMS = ('F3ap', 'F0L', 'Cand-AV-R', 'Cand-AV-O3S', 'Cand-AV-G')

_W_FK = None
_W_STL_FINE = None
_W_STL_COARSE = None
_W_URDF_PTS = None
_W_WORLDS = {}


def load_stl_link_points(grid_m=0.0005):
    mesh_dirs = [
        ROOT / '.worktrees/viscdf-paper-round26/src/arm_description/meshes',
        ROOT / 'src/arm_description/meshes',
    ]
    mesh_dir = next((d for d in mesh_dirs if d.is_dir()), None)
    if mesh_dir is None:
        mesh_dir = next(ROOT.rglob('wrist_link3.STL')).parent
    pts_by_link = {}
    inv = 1.0 / grid_m
    for lk in sf.MOVING_LINKS:
        p = mesh_dir / f'{lk}.STL'
        if not p.is_file():
            p = mesh_dir / f'{lk}.stl'
        data = p.read_bytes()
        n_tri = struct.unpack('<I', data[80:84])[0]
        arr = np.frombuffer(data[84:84 + 50 * n_tri], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))
        tris = arr['v'].reshape(-1, 3, 3).astype(np.float64)
        v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
        pts = np.vstack([v0, v1, v2, 0.5 * (v0 + v1), 0.5 * (v1 + v2), 0.5 * (v2 + v0), (v0 + v1 + v2) / 3.0])
        if float(np.max(np.abs(pts))) > 5.0:
            pts = pts * 0.001
        keys = np.round(pts * inv).astype(np.int64)
        _, uniq_idx = np.unique(keys, axis=0, return_index=True)
        pts_by_link[lk] = np.ascontiguousarray(pts[uniq_idx], dtype=np.float64)
    return pts_by_link


def dense_urdf_surface_points(urdf_path):
    root = ET.parse(urdf_path).getroot()
    out = {}
    theta = 2.0 * np.pi * np.arange(24) / 24.0
    for lk in root.findall('link'):
        lname = lk.get('name')
        if lname not in sf.MOVING_LINKS:
            continue
        all_pts = []
        for col in lk.findall('collision'):
            T_col = sf._origin_tf(col.find('origin'))
            geom_el = col.find('geometry')
            if geom_el is None:
                continue
            box = geom_el.find('box')
            cyl = geom_el.find('cylinder')
            sph = geom_el.find('sphere')
            if box is not None:
                sz = np.fromstring(box.get('size'), sep=' ', dtype=np.float64)
                grid = np.linspace(-0.5, 0.5, 5)
                gx, gy, gz = np.meshgrid(grid, grid, grid, indexing='ij')
                pts_l = np.column_stack([gx.ravel() * sz[0], gy.ravel() * sz[1], gz.ravel() * sz[2]])
            elif cyl is not None:
                rad = float(cyl.get('radius'))
                length = float(cyl.get('length'))
                nz = max(5, int(math.ceil(length / 0.015)) + 1)
                zs = np.linspace(-length / 2.0, length / 2.0, nz)
                rim = np.column_stack((rad * np.cos(theta), rad * np.sin(theta)))
                rings = [np.column_stack((rim, np.full(len(theta), z))) for z in zs]
                for z in (-length / 2.0, length / 2.0):
                    for rfrac in (0.0, 0.5):
                        rings.append(np.column_stack((rfrac * rim, np.full(len(theta), z))))
                pts_l = np.vstack(rings)
            elif sph is not None:
                rad = float(sph.get('radius'))
                phi = np.linspace(0, np.pi, 9)
                pts_l = np.vstack([
                    np.column_stack((rad * np.sin(p) * np.cos(theta), rad * np.sin(p) * np.sin(theta), np.full(len(theta), rad * np.cos(p))))
                    for p in phi
                ])
            else:
                continue
            all_pts.append(pts_l @ T_col[:3, :3].T + T_col[:3, 3])
        out[lname] = np.ascontiguousarray(np.vstack(all_pts), dtype=np.float64) if all_pts else np.zeros((1, 3))
    return out


def _init_worker():
    global _W_FK, _W_STL_FINE, _W_STL_COARSE, _W_URDF_PTS
    _W_FK = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    _W_STL_FINE = load_stl_link_points(0.001)
    _W_STL_COARSE = load_stl_link_points(0.004)
    _W_URDF_PTS = dense_urdf_surface_points(sf.FROZEN_URDF)


def _get_world(wpath_str):
    if wpath_str not in _W_WORLDS:
        _W_WORLDS[wpath_str] = sf.parse_world_file(Path(wpath_str))
    return _W_WORLDS[wpath_str]


def _stl_min_dist(fk_model, stl_pts, q, world, include_ground=True):
    best_m = 1e9
    best_link = None
    best_obj = None
    boxes = world.get('boxes') or []
    for lk in sf.MOVING_LINKS:
        T = fk_model.link_pose(lk, q)
        pw = stl_pts[lk] @ T[:3, :3].T + T[:3, 3]
        if include_ground:
            d_g = max(0.0, float(np.min(pw[:, 2])))
            if d_g < best_m:
                best_m, best_link, best_obj = d_g, lk, 'physical_ground'
        pmin = pw.min(axis=0)
        pmax = pw.max(axis=0)
        for b in boxes:
            c = np.asarray(b['center'], dtype=np.float64)
            h = np.asarray(b['size'], dtype=np.float64) / 2.0
            aabb_gap = np.maximum(0.0, np.maximum(pmin - (c + h), (c - h) - pmax))
            if float(np.linalg.norm(aabb_gap)) >= best_m:
                continue
            excess = np.maximum(np.abs(pw - c) - h, 0.0)
            d = float(np.linalg.norm(excess, axis=1).min())
            if d < best_m:
                best_m, best_link, best_obj = d, lk, b['name']
    return best_m, best_link, best_obj


def _exact_cube_pen_mm(fk_model, link_pts, q, cid):
    vc = CENTERS[int(cid)]
    best_pen_m = 0.0
    best_link = None
    for lk in sf.MOVING_LINKS:
        T = fk_model.link_pose(lk, q)
        pw = link_pts[lk] @ T[:3, :3].T + T[:3, 3]
        margin = 0.025 - np.abs(pw - vc)
        inside = np.all(margin > 0.0, axis=1)
        if np.any(inside):
            pen = float(np.min(margin[inside], axis=1).max())
            if pen > best_pen_m:
                best_pen_m, best_link = pen, lk
    return best_pen_m * 1000.0, best_link


def _parse_ref_csv(csv_bytes):
    stamps = []
    qs = []
    for row in csv.DictReader(io.StringIO(csv_bytes.decode('utf-8', errors='replace'))):
        st = row.get('field.header.stamp')
        if not st:
            continue
        stamps.append(int(st))
        qs.append([float(row[f'field.position{j}']) for j in range(7)])
    if not stamps:
        return np.array([], dtype=np.int64), np.zeros((0, 7), dtype=np.float64)
    order = np.argsort(stamps)
    return np.asarray(stamps, dtype=np.int64)[order], np.asarray(qs, dtype=np.float64)[order]


def _process_one_window(args):
    tag, arm, ps, fullscan = args
    fk = _W_FK
    zpath = OUT / 'paper_windows/round39' / f'{tag}.zip'
    if zpath.is_file():
        with zipfile.ZipFile(zpath) as zf:
            clock = json.loads(zf.read('timing/task_clock.json').decode('utf-8'))
            wo = json.loads(zf.read('window/world_observer.json').decode('utf-8'))
            arm_ns = int(clock['arm_clock_ns'])
            cutoff_ns = int(clock.get('cutoff_ros_ns') or (arm_ns + 60_000_000_000))
            with np.load(io.BytesIO(zf.read('window/physical_distances.npz'))) as npz:
                t_ns = np.array(npz['t_ns'], dtype=np.int64)
                q_arr = np.array(npz['q'], dtype=np.float64)
                d_unk = np.array(npz['distance_signed_m'], dtype=np.float64)
                cells = np.array(npz['cell'], dtype=np.int32)
            ref_stamps, ref_qs = _parse_ref_csv(zf.read('native/low_level_reference_state.csv'))
    else:
        wdir = OUT / 'windows' / tag
        clock = read(OUT / 'windows/timing' / tag / 'task_clock.json')
        wo = read(wdir / 'world_observer.json')
        arm_ns = int(clock['arm_clock_ns'])
        cutoff_ns = int(clock.get('cutoff_ros_ns') or (arm_ns + 60_000_000_000))
        with np.load(wdir / 'physical_distances.npz') as npz:
            t_ns = np.array(npz['t_ns'], dtype=np.int64)
            q_arr = np.array(npz['q'], dtype=np.float64)
            d_unk = np.array(npz['distance_signed_m'], dtype=np.float64)
            cells = np.array(npz['cell'], dtype=np.int32)
        nz = wdir / 'native_original.zip'
        with zipfile.ZipFile(nz) as zf:
            ref_stamps, ref_qs = _parse_ref_csv(zf.read('run/low_level_reference_state.csv'))

    # 1. Exact UNKNOWN 5 cm cube penetration depth
    pen_rec = dict(max_pen_mm=0.0, max_face_bound_mm=0.0, tag=tag, cid=None, link=None, d_center_mm=None)
    if len(d_unk) > 0:
        min_i = int(np.argmin(d_unk))
        d_c_mm = max(0.0, float(d_unk[min_i]) * 1000.0)
        pen_rec['max_face_bound_mm'] = round(max(0.0, 25.0 - d_c_mm), 4)
        low_mask = np.flatnonzero(d_unk < 0.0434)
        cand_indices = [min_i]
        if len(low_mask) > 0:
            order_low = low_mask[np.argsort(d_unk[low_mask])]
            seen_c = {int(cells[min_i])}
            for ii in order_low:
                cc = int(cells[ii])
                if cc not in seen_c:
                    seen_c.add(cc)
                    cand_indices.append(int(ii))
                    if len(cand_indices) >= 6:
                        break
        for ii in cand_indices:
            pen_mm, pen_lk = _exact_cube_pen_mm(fk, _W_URDF_PTS, q_arr[ii], int(cells[ii]))
            if pen_mm > pen_rec['max_pen_mm']:
                pen_rec.update(
                    max_pen_mm=round(pen_mm, 4),
                    cid=int(cells[ii]),
                    link=pen_lk,
                    d_center_mm=round(max(0.0, float(d_unk[ii]) * 1000.0), 4),
                )

    # 2. P5-only Tracking Error (10 Hz uniform for p95 + exact full-100Hz top-20 peaks for exact max)
    trk_errs = []
    trk_max = dict(max_mm=0.0, tag=tag, link=None, sim_s=None)
    if len(ref_stamps) > 0 and len(t_ns) > 0:
        m_ref = (ref_stamps >= arm_ns) & (ref_stamps <= cutoff_ns)
        rs = ref_stamps[m_ref]
        rq = ref_qs[m_ref]
        if len(rs) > 0:
            pos = np.clip(np.searchsorted(t_ns, rs), 0, len(t_ns) - 1)
            prev_pos = np.clip(pos - 1, 0, len(t_ns) - 1)
            idx_m = np.where(np.abs(t_ns[prev_pos] - rs) < np.abs(t_ns[pos] - rs), prev_pos, pos)
            dt_ok = np.abs(t_ns[idx_m] - rs) <= 2_500_000
            rs = rs[dt_ok]
            rq = rq[dt_ok]
            qa = q_arr[idx_m[dt_ok]]
            if len(rs) > 0:
                sub_idx = np.arange(0, len(rs), 10)  # ~10 Hz => ~30,000 samples/arm
                for si in sub_idx:
                    em, elk, _ = fk.max_link_displacement_upper(sf.MOVING_LINKS, rq[si], qa[si])
                    emm = em * 1000.0
                    trk_errs.append(emm)
                    if emm > trk_max['max_mm']:
                        trk_max = dict(max_mm=round(emm, 4), tag=tag, link=elk, sim_s=round(int(rs[si]) / 1e9, 4))
                # Exact full-100Hz top-25 L1/Linf peaks so max_mm is exact
                linf = np.max(np.abs(rq - qa), axis=1)
                l1 = np.sum(np.abs(rq - qa), axis=1)
                k_top = min(20, len(linf))
                top_set = set(np.argpartition(linf, -k_top)[-k_top:].tolist()) | set(np.argpartition(l1, -k_top)[-k_top:].tolist())
                for ti in top_set:
                    em, elk, _ = fk.max_link_displacement_upper(sf.MOVING_LINKS, rq[ti], qa[ti])
                    emm = em * 1000.0
                    if emm > trk_max['max_mm']:
                        trk_max = dict(max_mm=round(emm, 4), tag=tag, link=elk, sim_s=round(int(rs[ti]) / 1e9, 4))

    # 3. Exact Gazebo STL mesh distance
    world = _get_world(wo['source_world'])
    has_contact = int(ps.get('contacts') or 0) > 0
    if has_contact:
        stl_m, stl_lk, stl_obj = 0.0, ps.get('link'), ps.get('object')
    else:
        inst_ns = int(ps['instant_ns'])
        k0 = int(np.argmin(np.abs(t_ns - inst_ns)))
        stl_m, stl_lk, stl_obj = _stl_min_dist(fk, _W_STL_FINE, q_arr[k0], world, include_ground=True)
        if fullscan:
            lo_k = max(0, k0 - 500)
            hi_k = min(len(q_arr), k0 + 501)
            scan_ks = sorted(set(range(lo_k, hi_k, 10)) | set(range(0, len(q_arr), 100)))
            coarse_list = []
            for kk in scan_ks:
                dm, _, _ = _stl_min_dist(fk, _W_STL_COARSE, q_arr[kk], world, include_ground=True)
                coarse_list.append((dm, kk))
            coarse_list.sort(key=lambda x: x[0])
            refine_ks = set()
            for _, ck in coarse_list[:8]:
                for dk in range(-8, 9, 2):
                    kk = ck + dk
                    if 0 <= kk < len(q_arr):
                        refine_ks.add(kk)
            for kk in sorted(refine_ks):
                dm, dlk, dobj = _stl_min_dist(fk, _W_STL_FINE, q_arr[kk], world, include_ground=True)
                if dm < stl_m:
                    stl_m, stl_lk, stl_obj = dm, dlk, dobj

    return dict(
        tag=tag,
        arm=arm,
        pen=pen_rec,
        trk_errs=trk_errs,
        trk_max=trk_max,
        stl=dict(stl_min_mm=round(stl_m * 1000.0, 4), link=stl_lk, obj=stl_obj, contacts=int(ps.get('contacts') or 0)),
    )


def main():
    tags_by_arm = collections.defaultdict(list)
    res_by_tag = {}
    for rep in (1, 2):
        reg = read(OUT / 'windows' / f'preregistration_TEST_R{rep}.json')
        for r in reg['rows']:
            found = None
            for att in range(1, 7):
                sc_code = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd', 'nonblocking_box': 'n'}[r['scene']]
                stem = f"c6{10 + r['round']}{r['group'].lower()}{r['case']}{sc_code}{r['repeat']}"
                t = stem + (f'retry{att - 1}' if att > 1 else '')
                if (OUT / 'RESULTS' / f'{t}.json').is_file() and (OUT / 'DK/window_retention' / f'{t}.json').is_file():
                    found = t
            assert found is not None, f'Missing completed tag for rep={rep} row={r}'
            d = read(OUT / 'RESULTS' / f'{found}.json')
            res_by_tag[found] = d
            tags_by_arm[d['arm']].append(found)

    assert len(res_by_tag) == 290, f'Expected 290 windows, got {len(res_by_tag)}'

    q_events = sf.load_q_class_events(OUT)
    c_events = sf.load_contact_events(OUT)
    o_events = sf.load_overshoot_events(OUT)
    ev_tag_set = {e['tag'] for e in q_events} | {e['tag'] for e in c_events} | {e['tag'] for e in o_events}

    stl_fullscan_tags = set(ev_tag_set)
    for arm in TEST_ARMS:
        ranked = sorted(tags_by_arm[arm], key=lambda t: float((res_by_tag[t]['physical_safety'] or {}).get('minimum_m', 9.0)))
        for t in ranked[:8]:
            stl_fullscan_tags.add(t)
        for t in ranked:
            if float((res_by_tag[t]['physical_safety'] or {}).get('minimum_m', 9.0)) < 0.025:
                stl_fullscan_tags.add(t)

    jobs = [(tag, d['arm'], d['physical_safety'], tag in stl_fullscan_tags) for tag, d in sorted(res_by_tag.items())]
    n_workers = min(12, os.cpu_count() or 4)
    print(f'Launching {len(jobs)} window scans across {n_workers} workers (fullscan={len(stl_fullscan_tags)})...', flush=True)

    trk_samples_by_arm = {arm: [] for arm in TEST_ARMS}
    trk_max_by_arm = {arm: dict(max_mm=0.0, tag=None, link=None, sim_s=None) for arm in TEST_ARMS}
    cube_pen_by_arm = {arm: dict(max_pen_mm=0.0, max_face_bound_mm=0.0, tag=None, cid=None, link=None, d_center_mm=None) for arm in TEST_ARMS}
    stl_min_by_arm = {arm: dict(min_mm=1e9, tag=None, link=None, obj=None) for arm in TEST_ARMS}
    stl_min_noncontact_by_arm = {arm: dict(min_mm=1e9, tag=None, link=None, obj=None) for arm in TEST_ARMS}
    stl_by_tag = {}

    done_n = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for res in ex.map(_process_one_window, jobs, chunksize=4):
            done_n += 1
            tag = res['tag']
            arm = res['arm']
            pen = res['pen']
            if pen['max_pen_mm'] > cube_pen_by_arm[arm]['max_pen_mm']:
                cube_pen_by_arm[arm].update(
                    max_pen_mm=pen['max_pen_mm'], tag=tag, cid=pen['cid'], link=pen['link'], d_center_mm=pen['d_center_mm']
                )
            if pen['max_face_bound_mm'] > cube_pen_by_arm[arm]['max_face_bound_mm']:
                cube_pen_by_arm[arm]['max_face_bound_mm'] = pen['max_face_bound_mm']
            trk_samples_by_arm[arm].extend(res['trk_errs'])
            if res['trk_max']['max_mm'] > trk_max_by_arm[arm]['max_mm']:
                trk_max_by_arm[arm] = res['trk_max']
            st = res['stl']
            stl_by_tag[tag] = st
            if st['stl_min_mm'] < stl_min_by_arm[arm]['min_mm']:
                stl_min_by_arm[arm] = dict(min_mm=st['stl_min_mm'], tag=tag, link=st['link'], obj=st['obj'])
            if st['contacts'] == 0 and st['stl_min_mm'] < stl_min_noncontact_by_arm[arm]['min_mm']:
                stl_min_noncontact_by_arm[arm] = dict(min_mm=st['stl_min_mm'], tag=tag, link=st['link'], obj=st['obj'])
            if done_n % 50 == 0 or done_n == len(jobs):
                print(f'  scanned {done_n}/{len(jobs)} windows...', flush=True)

    per_arm = {}
    for arm in TEST_ARMS:
        tags = tags_by_arm[arm]
        c_arm = [e for e in c_events if e['arm'] == arm]
        q_arm = [e for e in q_events if e['arm'] == arm]
        o_arm = [e for e in o_events if e['arm'] == arm]
        q_near_cnt = sum(1 for e in q_arm if (e.get('classification') or 'Q') == 'Q')
        free_near_cnt = sum(1 for e in q_arm if e.get('classification') == 'FREE_NEAR')
        c_mrf = sum(1 for e in c_arm if (e.get('classification') or 'MAP_RULE_FREE') == 'MAP_RULE_FREE')
        c_qc = sum(1 for e in c_arm if e.get('classification') == 'Q_CONTACT')
        c_dur = round(sum(float(e.get('contact_duration_s') or 0.0) for e in c_arm), 3)
        prim_min = min(float(res_by_tag[t]['physical_safety']['minimum_m']) * 1000.0 for t in tags)
        unk_min = min(float(res_by_tag[t]['physical_safety']['unknown_min_m']) * 1000.0 for t in tags)
        arr_trk = np.asarray(trk_samples_by_arm[arm], dtype=np.float64)
        per_arm[arm] = dict(
            windows=len(tags),
            contact_windows=len(c_arm),
            contact_map_rule_free=c_mrf,
            contact_q_contact=c_qc,
            contact_duration_s=c_dur,
            q_near_count=q_near_cnt,
            free_near_count=free_near_cnt,
            overshoot_count=len(o_arm),
            min_real_primitive_mm=round(prim_min, 3),
            min_real_stl_mm=round(stl_min_by_arm[arm]['min_mm'], 3),
            min_real_stl_detail=stl_min_by_arm[arm],
            min_real_stl_noncontact_mm=round(stl_min_noncontact_by_arm[arm]['min_mm'], 3),
            min_real_stl_noncontact_detail=stl_min_noncontact_by_arm[arm],
            min_unknown_center_mm=round(unk_min, 3),
            max_unknown_cube_penetration_mm=round(cube_pen_by_arm[arm]['max_pen_mm'], 3),
            max_unknown_cube_face_bound_mm=round(cube_pen_by_arm[arm]['max_face_bound_mm'], 3),
            cube_pen_detail=cube_pen_by_arm[arm],
            tracking_max_mm=round(trk_max_by_arm[arm]['max_mm'], 3),
            tracking_p95_mm=round(float(np.percentile(arr_trk, 95)), 3) if len(arr_trk) else None,
            tracking_p50_mm=round(float(np.percentile(arr_trk, 50)), 3) if len(arr_trk) else None,
            tracking_samples=int(len(arr_trk)),
            tracking_max_detail=trk_max_by_arm[arm],
        )

    events_unified = []
    for e in c_events:
        tag = e['tag']
        fp = OUT / 'decision_audit' / tag / 'a3_contact_forensics.json'
        fd = read(fp) if fp.is_file() else {}
        ref_mm = fd.get('ref_real_min_mm', fd.get('cmd_ref_real_min_at_contact_mm'))
        act_mm = fd.get('actual_real_min_mm', fd.get('real_object_min_mm', 0.0))
        trk_mm = fd.get('max_tracking_error_mm')
        if trk_mm is None:
            trk_mm = (fd.get('pre50ms_tracking') or {}).get('max_pre50ms_interp_fk_mm', fd.get('interp_fk_at_contact_mm'))
        src_tag = fd.get('source_tag') or ('参考级' if (ref_mm is not None and float(ref_mm) < 5.0) else '跟踪级')
        cls = e.get('classification') or ('Q_CONTACT' if e.get('category') == 'q_contact' else 'MAP_RULE_FREE')
        lvs = fd.get('local_close_voxel_states') or {}
        events_unified.append(dict(
            kind='CONTACT',
            subtype=cls,
            index=e['contact_index'],
            rep=e.get('rep'),
            slot=e.get('slot'),
            tag=tag,
            arm=e['arm'],
            scene=e['scene'],
            source_tag=src_tag,
            ref_real_min_mm=round(float(ref_mm), 3) if ref_mm is not None else None,
            actual_prim_mm=round(float(act_mm), 3) if act_mm is not None else 0.0,
            actual_stl_mm=stl_by_tag[tag]['stl_min_mm'],
            max_tracking_mm=round(float(trk_mm), 3) if trk_mm is not None else None,
            duration_s=e.get('contact_duration_s'),
            protrusion_mm=e.get('protrusion_depth_mm'),
            local_voxels=lvs.get('summary') or str(e.get('closest_voxel_states')),
            unk_min_mm=round(float(res_by_tag[tag]['physical_safety']['unknown_min_m']) * 1000.0, 2),
        ))

    for e in q_events:
        tag = e['tag']
        fp = OUT / 'decision_audit' / tag / 'a1_forensics.json'
        fd = read(fp) if fp.is_file() else {}
        trk_d = fd.get('tracking') or {}
        ref_mm = fd.get('ref_real_min_mm', trk_d.get('cmd_ref_real_min_mm'))
        act_mm = e.get('real_object_min_mm')
        trk_mm = fd.get('max_tracking_error_mm', fd.get('worst_link_fk_error_mm', e.get('worst_link_fk_error_mm')))
        src_tag = fd.get('source_tag') or ('参考级' if (ref_mm is not None and float(ref_mm) < 5.0) else '跟踪级')
        cls = e.get('classification') or 'Q'
        lvs = fd.get('local_close_voxel_states') or e.get('local_close_voxel_states') or {}
        events_unified.append(dict(
            kind='NEAR_MISS',
            subtype=cls,
            index=e['q_index'],
            rep=e.get('rep'),
            slot=e.get('slot'),
            tag=tag,
            arm=e['arm'],
            scene=e['scene'],
            source_tag=src_tag,
            ref_real_min_mm=round(float(ref_mm), 3) if ref_mm is not None else None,
            actual_prim_mm=round(float(act_mm), 3) if act_mm is not None else None,
            actual_stl_mm=stl_by_tag[tag]['stl_min_mm'],
            max_tracking_mm=round(float(trk_mm), 3) if trk_mm is not None else None,
            duration_s=None,
            protrusion_mm=None,
            local_voxels=lvs.get('summary'),
            unk_min_mm=round(float(res_by_tag[tag]['physical_safety']['unknown_min_m']) * 1000.0, 2),
        ))

    for e in o_events:
        tag = e['tag']
        fp = OUT / 'decision_audit' / tag / 'a4_overshoot_forensics.json'
        fd = read(fp) if fp.is_file() else {}
        events_unified.append(dict(
            kind='OVERSHOOT',
            subtype='BRAKE_OVERSHOOT',
            index=e['overshoot_index'],
            rep=e.get('rep'),
            slot=e.get('slot'),
            tag=tag,
            arm=e['arm'],
            scene=e['scene'],
            source_tag='跟踪级',
            ref_unk_pre_brake_mm=fd.get('ref_unknown_min_pre_brake_mm', e.get('ref_unknown_min_pre_brake_mm')),
            actual_prim_mm=round(float(res_by_tag[tag]['physical_safety']['minimum_m']) * 1000.0, 3),
            actual_stl_mm=stl_by_tag[tag]['stl_min_mm'],
            max_tracking_mm=round(float(trk_max_by_arm[e['arm']]['max_mm']), 3),
            unk_min_mm=round(float(res_by_tag[tag]['physical_safety']['unknown_min_m']) * 1000.0, 3),
        ))

    # Test-scene FREE-box-overlap voxel counts & protrusion depth
    free_counts = [int(d['physical_safety'].get('free_cells_intersecting_box') or 0) for d in res_by_tag.values()]
    by_scene_free = collections.defaultdict(list)
    for d in res_by_tag.values():
        by_scene_free[int(d['layout'])].append(int(d['physical_safety'].get('free_cells_intersecting_box') or 0))
    scenes_with_free = sorted(sc for sc, vals in by_scene_free.items() if max(vals) > 0)
    wins_with_free = sum(1 for c in free_counts if c > 0)

    scene_worlds = {}
    reg1 = read(OUT / 'windows/preregistration_TEST_R1.json')
    for r in reg1['rows']:
        scene_worlds[int(r['generated_scene_index'])] = r['generated_world']
    partial_protrusions_all = []
    for sc, wp in sorted(scene_worlds.items()):
        w = sf.parse_world_file(Path(wp))
        for x in intersections(w):
            if x['name'] == 'physical_ground':
                continue
            pr = sf._box_protrusion_into_voxel_mm(w, x['name'], int(x['cell']))
            if not pr.get('voxel_center_inside_box'):
                partial_protrusions_all.append(float(pr['protrusion_depth_mm']))

    observed_free_protrusions = []
    observed_free_windows_checked = 0
    for tag, d in sorted(res_by_tag.items()):
        if int(d['physical_safety'].get('free_cells_intersecting_box') or 0) <= 0:
            continue
        wdir = OUT / 'windows' / tag
        if not (wdir / 'native_original.zip').is_file():
            continue
        wo = read(wdir / 'world_observer.json')
        w = sf.parse_world_file(Path(wo['source_world']))
        sources = sf._resolve_raw_sources(tag, wdir)
        grids, _ = sf._load_native_grids_from_sources(sources)
        tc = read(OUT / 'windows/timing' / tag / 'task_clock.json')
        a_ns = int(tc['arm_clock_ns'])
        c_ns = int(tc.get('cutoff_ros_ns') or (a_ns + 60_000_000_000))
        cell_to_objs = collections.defaultdict(set)
        for x in intersections(w):
            if x['name'] != 'physical_ground':
                cell_to_objs[int(x['cell'])].add(x['name'])
        b_ids = np.array(sorted(cell_to_objs.keys()), dtype=int)
        seen_f = np.zeros(len(b_ids), dtype=bool)
        for st, _, state, _ in grids:
            if a_ns <= st <= c_ns:
                seen_f |= (state[b_ids] == 1)
        for cid in b_ids[seen_f]:
            for oname in sorted(cell_to_objs[int(cid)]):
                pr = sf._box_protrusion_into_voxel_mm(w, oname, int(cid))
                observed_free_protrusions.append(dict(tag=tag, scene=int(d['layout']), cid=int(cid), obj=oname, protrusion_mm=pr['protrusion_depth_mm']))
        observed_free_windows_checked += 1

    obs_p_vals = [x['protrusion_mm'] for x in observed_free_protrusions]
    free_overlap_summary = dict(
        total_windows=len(free_counts),
        windows_with_free_box_overlap=wins_with_free,
        total_scenes=len(by_scene_free),
        scenes_with_free_box_overlap=len(scenes_with_free),
        scene_ids_with_overlap=scenes_with_free,
        window_count_median=float(statistics.median(free_counts)),
        window_count_nonzero_median=float(statistics.median([c for c in free_counts if c > 0])) if wins_with_free else 0.0,
        window_count_max=int(max(free_counts)),
        window_count_sum=int(sum(free_counts)),
        observed_retained_windows_checked=observed_free_windows_checked,
        observed_free_cell_instances=len(obs_p_vals),
        observed_protrusion_mm_median=round(float(statistics.median(obs_p_vals)), 3) if obs_p_vals else None,
        observed_protrusion_mm_max=round(float(max(obs_p_vals)), 3) if obs_p_vals else None,
        observed_protrusion_mm_min=round(float(min(obs_p_vals)), 3) if obs_p_vals else None,
        geometric_boundary_voxels_29scenes=len(partial_protrusions_all),
        geometric_boundary_protrusion_mm_median=round(float(statistics.median(partial_protrusions_all)), 3) if partial_protrusions_all else None,
        geometric_boundary_protrusion_mm_max=round(float(max(partial_protrusions_all)), 3) if partial_protrusions_all else None,
    )

    out_doc = dict(
        round=39,
        amendment='A5',
        generated_beijing=beijing_now(),
        total_windows=len(res_by_tag),
        per_arm=per_arm,
        events=events_unified,
        free_box_overlap=free_overlap_summary,
    )
    out_p = OUT / 'P5/amendment_safety_metrics.json'
    save(out_p, out_doc)
    print(f'P5_AMENDMENT_SAFETY_METRICS_DONE windows={len(res_by_tag)} events={len(events_unified)} out={out_p}', flush=True)


if __name__ == '__main__':
    main()
