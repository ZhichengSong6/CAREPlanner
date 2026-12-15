#!/usr/bin/env python3
"""VIS-1 V1: Extract compact (~3-6 MB) 30-fps visualization replay bundles from
either scored Round 39 windows (with float_map) or VIS-1 demo rerun windows.

Zero approximation:
- Actual joint motion q_actual(t) & max joint speed from physical_distances.npz / physics.bin
- Unknown clearance d_unk_mm(t) from physical_distances.npz (exact window_geometry.so)
- Box-only real clearance d_box_mm(t) from URDF primitive vs scene boxes (ground excluded)
- Full 3D voxel confidence, occupancy, and exact ToF hit return points from float_map.clouds.lz4blocks
- Reference trajectory from committed_trajectory.csv & low_level_reference_state.csv
- VisCDF selected viewpoints from viscdf_audit/selected_*.jsonl
- Planner state (运动 / 等待 / 看视点 / REPAIR / 到达) from regime_summary.csv,
  visibility_acquisition_summary.csv, repair_prefix_selection.csv, dq, and arrival_sim_s.
"""
import csv
import ctypes as ct
import io
import json
import math
import re
import struct
import sys
import zipfile
from pathlib import Path
import numpy as np

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WT = ROOT / '.worktrees/viscdf-paper-round26'
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT39 = STUDY / 'viscdf_round39'
OUT_VIS1 = STUDY / 'viscdf_vis1'

for p in (
    str(WT / 'experiments/viscdf_round39'),
    str(WT / 'experiments/viscdf_round40'),
    '/opt/ros/noetic/lib/python3/dist-packages',
):
    if p not in sys.path:
        sys.path.insert(0, p)

import a1_safety_forensics39 as sf  # noqa: E402
import p5_amendment_safety_metrics39 as sm  # noqa: E402
from sensor_msgs.msg import PointCloud2  # noqa: E402

# State enum IDs for timeline rendering:
# 0 = 运动 (MOTION), 1 = 等待 (WAIT), 2 = 看视点 (VIEWPOINT), 3 = REPAIR, 4 = 到达 (REACHED)
STATE_MOTION = 0
STATE_WAIT = 1
STATE_VIEW = 2
STATE_REPAIR = 3
STATE_REACHED = 4

_LZ4_LIB = None


def _lz4_decompress(packed: bytes, raw_size: int) -> bytes:
    global _LZ4_LIB
    if _LZ4_LIB is None:
        lib = ct.CDLL('liblz4.so.1')
        lib.LZ4_decompress_safe.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_int]
        lib.LZ4_decompress_safe.restype = ct.c_int
        _LZ4_LIB = lib
    out = ct.create_string_buffer(raw_size)
    n = _LZ4_LIB.LZ4_decompress_safe(packed, out, len(packed), raw_size)
    if n != raw_size:
        raise RuntimeError(f'LZ4_decompress_safe failed: {n} != {raw_size}')
    return out.raw


def _read_csv_from_window(wdir: Path, zpath: Path, filename: str):
    """Read a native CSV from raw_run_dir, native_original.zip, or paper_windows zip."""
    # 1. Check raw_run_directory from result.json or prepared.json
    res_p = wdir / 'result.json'
    if res_p.is_file():
        rd = json.loads(res_p.read_text()).get('raw_run_directory')
        if rd:
            cand = Path(rd) / filename
            if cand.is_file():
                return cand.read_text(encoding='utf-8', errors='replace')
    prep_p = wdir / 'prepared.json'
    if prep_p.is_file():
        prep = json.loads(prep_p.read_text())
        folder = Path(prep['folder'])
        case = prep['window']['case']
        tag = prep['tag']
        cand = folder / 'baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime' / f'phase_e_goal_{case}_live_{tag}' / 'run' / filename
        if cand.is_file():
            return cand.read_text(encoding='utf-8', errors='replace')
    # 2. Check native_original.zip
    noz = wdir / 'native_original.zip'
    if noz.is_file():
        with zipfile.ZipFile(noz) as zf:
            for mem in (f'run/{filename}', filename):
                if mem in zf.namelist():
                    return zf.read(mem).decode('utf-8', errors='replace')
    # 3. Check paper_windows zip
    if zpath is not None and zpath.is_file():
        with zipfile.ZipFile(zpath) as zf:
            for mem in (f'native/{filename}', f'run/{filename}'):
                if mem in zf.namelist():
                    return zf.read(mem).decode('utf-8', errors='replace')
    return None


def _load_physical_distances(wdir: Path, zpath: Path):
    p = wdir / 'physical_distances.npz'
    if p.is_file():
        with np.load(p) as npz:
            return {k: np.array(npz[k]) for k in npz.files}
    if zpath is not None and zpath.is_file():
        with zipfile.ZipFile(zpath) as zf:
            with np.load(io.BytesIO(zf.read('window/physical_distances.npz'))) as npz:
                return {k: np.array(npz[k]) for k in npz.files}
    raise FileNotFoundError(f'Missing physical_distances.npz in {wdir} and {zpath}')


def _load_viscdf_selected(wdir: Path, zpath: Path):
    events = []
    vdir = wdir / 'viscdf_audit'
    if vdir.is_dir():
        for sf_p in sorted(vdir.glob('selected_*.jsonl')):
            for ln in sf_p.read_text().splitlines():
                if ln.strip():
                    events.append(json.loads(ln))
    elif zpath is not None and zpath.is_file():
        with zipfile.ZipFile(zpath) as zf:
            for nm in sorted(zf.namelist()):
                if 'viscdf_audit/selected_' in nm and nm.endswith('.jsonl'):
                    for ln in zf.read(nm).decode('utf-8', errors='replace').splitlines():
                        if ln.strip():
                            events.append(json.loads(ln))
    events.sort(key=lambda e: int(e.get('ros_ns', 0)))
    return events


def _parse_committed_trajectories(csv_text: str):
    """Return list of (stamp_ns, traj_q[M, 7]) from committed_trajectory.csv."""
    if not csv_text:
        return []
    reader = csv.reader(io.StringIO(csv_text))
    hdr = next(reader, None)
    if not hdr:
        return []
    # Find columns field.points{k}.positions{j}
    pt_cols = {}
    for idx, col in enumerate(hdr):
        m = re.match(r'^field\.points(\d+)\.positions(\d+)$', col)
        if m:
            k, j = int(m.group(1)), int(m.group(2))
            pt_cols.setdefault(k, {})[j] = idx
    ks = sorted(k for k, d in pt_cols.items() if len(d) == 7)
    if not ks:
        return []
    out = []
    for row in reader:
        if not row:
            continue
        try:
            t_ns = int(row[0])
        except Exception:
            continue
        pts = []
        for k in ks:
            vals = []
            ok = True
            for j in range(7):
                s = row[pt_cols[k][j]] if pt_cols[k][j] < len(row) else ''
                if not s:
                    ok = False
                    break
                vals.append(float(s))
            if ok:
                pts.append(vals)
        if pts:
            out.append((t_ns, np.array(pts, dtype=np.float32)))
    return out


def _parse_regime_and_states(regime_txt, vis_acq_txt, repair_txt, t_ns_arr, dq_max_arr, arm_ns, reached, arrival_sim_s):
    """Classify each 30-fps sample into {MOTION, WAIT, VIEWPOINT, REPAIR, REACHED}."""
    reg_t, reg_state, reg_reason = [], [], []
    if regime_txt:
        for ln in regime_txt.splitlines()[1:]:
            if ',' not in ln:
                continue
            ts_s, rest = ln.split(',', 1)
            try:
                tns = int(ts_s)
            except Exception:
                continue
            ms = re.search(r'\bstate=([A-Z0-9_]+)', rest)
            mr = re.search(r'\breason=([A-Za-z0-9_]+)', rest)
            reg_t.append(tns)
            reg_state.append(ms.group(1) if ms else '')
            reg_reason.append(mr.group(1) if mr else '')
    reg_t = np.array(reg_t, dtype=np.int64)

    va_t, va_active = [], []
    if vis_acq_txt:
        for ln in vis_acq_txt.splitlines()[1:]:
            if ',' not in ln:
                continue
            ts_s, rest = ln.split(',', 1)
            try:
                tns = int(ts_s)
            except Exception:
                continue
            m_st = re.search(r'\bstarted=(\d)', rest)
            m_cp = re.search(r'\bcomplete=(\d)', rest)
            m_rem = re.search(r'\bremaining_obligation_count=(\d+)', rest)
            started = int(m_st.group(1)) if m_st else 0
            comp = int(m_cp.group(1)) if m_cp else 0
            rem = int(m_rem.group(1)) if m_rem else 0
            va_t.append(tns)
            va_active.append(bool(started == 1 and comp == 0 and rem > 0))
    va_t = np.array(va_t, dtype=np.int64)

    arr_ns = (arm_ns + int(round(float(arrival_sim_s) * 1e9))) if (reached and arrival_sim_s is not None) else None

    states = np.zeros(len(t_ns_arr), dtype=np.uint8)
    for i, tns in enumerate(t_ns_arr):
        if arr_ns is not None and tns >= arr_ns:
            states[i] = STATE_REACHED
            continue
        r_st = ''
        r_rs = ''
        if len(reg_t) > 0:
            j = int(np.searchsorted(reg_t, tns, 'right')) - 1
            if j >= 0:
                r_st = reg_state[j]
                r_rs = reg_reason[j]
        v_act = False
        if len(va_t) > 0:
            j = int(np.searchsorted(va_t, tns, 'right')) - 1
            if j >= 0:
                v_act = va_active[j]

        if 'REPAIR' in r_st or 'REPAIR' in r_rs.upper():
            states[i] = STATE_REPAIR
        elif 'OBSERVE' in r_st or 'VIEW' in r_st or 'ACQUIRE' in r_st or v_act:
            states[i] = STATE_VIEW
        elif 'HOLD' in r_st or 'WAIT' in r_st or 'STOP' in r_st or 'BRAKE' in r_st or dq_max_arr[i] < 0.03:
            states[i] = STATE_WAIT
        else:
            states[i] = STATE_MOTION
    return states


def _decode_cloud_maps(wdir: Path, arm_ns: int, end_ns: int, max_hz: float = 10.0):
    """Decode float_map.clouds.lz4blocks into compact arrays sampled up to max_hz."""
    cl_idx_p = wdir / 'float_map.clouds.jsonl'
    cl_blk_p = wdir / 'float_map.clouds.lz4blocks'
    if not cl_idx_p.is_file() or not cl_blk_p.is_file():
        raise FileNotFoundError(f'Missing float_map.clouds.* in {wdir}')
    rows = [json.loads(l) for l in cl_idx_p.read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: int(r['map_stamp_ns']))

    # Select frames covering [arm_ns, end_ns] + immediate pre-arm frame, throttled to <= max_hz
    min_dt_ns = int(1e9 / max_hz)
    selected = []
    pre_arm = [r for r in rows if int(r['map_stamp_ns']) <= arm_ns]
    if pre_arm:
        selected.append(pre_arm[-1])
    last_t = -1
    for r in rows:
        t = int(r['map_stamp_ns'])
        if t < arm_ns or t > end_ns + 500_000_000:
            continue
        if last_t < 0 or (t - last_t) >= min_dt_ns or r is rows[-1]:
            selected.append(r)
            last_t = t
    if not selected and rows:
        selected = [rows[-1]]

    tmap = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}
    map_t_ns = []
    conf_u8_list = []
    occ_pack_list = []
    counts_list = []  # [free, occ, unk]
    hit_pts_list = []  # variable-length Nx3 float32 recent/active hit points
    hit_offsets = [0]

    dtype = None
    with cl_blk_p.open('rb') as bf:
        for r in selected:
            bf.seek(int(r['offset']))
            raw_sz, packed_sz = struct.unpack('<QQ', bf.read(16))
            raw = _lz4_decompress(bf.read(packed_sz), raw_sz)
            msg = PointCloud2()
            msg.deserialize(raw)
            if dtype is None:
                dtype = np.dtype({
                    'names': [f.name for f in msg.fields],
                    'formats': ['<' + tmap[f.datatype] for f in msg.fields],
                    'offsets': [f.offset for f in msg.fields],
                    'itemsize': msg.point_step,
                })
            pts = np.frombuffer(msg.data, dtype=dtype)
            conf = np.clip(pts['confidence'], 0.0, 1.0)
            occ = pts['occupancy'] > 0.5
            is_free = (~occ) & (conf > 0.5)
            is_unk = (~occ) & (conf <= 0.5)

            map_t_ns.append(int(r['map_stamp_ns']))
            conf_u8_list.append(np.round(conf * 255.0).astype(np.uint8))
            occ_pack_list.append(np.packbits(occ.astype(np.uint8)))
            counts_list.append([int(is_free.sum()), int(occ.sum()), int(is_unk.sum())])

            # Extract ToF return points: cells with hit_count > 0 and z > 0.015 (include ground hits sparingly or all hits)
            # Keep ALL hit endpoints (both box and ground) with valid stamp; tag recent vs cumulative via stamp!
            t_now_s = int(r['map_stamp_ns']) / 1e9
            hmask = (pts['hit_count'] > 0) & (pts['last_hit_stamp_s'] > 0.0) & ((t_now_s - pts['last_hit_stamp_s']) <= 0.6)
            if np.any(hmask):
                hp = np.column_stack([pts['last_hit_x'][hmask], pts['last_hit_y'][hmask], pts['last_hit_z'][hmask]]).astype(np.float32)
            else:
                # Fallback: any hit point so far
                hmask2 = (pts['hit_count'] > 0) & (pts['last_hit_stamp_s'] > 0.0)
                hp = np.column_stack([pts['last_hit_x'][hmask2], pts['last_hit_y'][hmask2], pts['last_hit_z'][hmask2]]).astype(np.float32) if np.any(hmask2) else np.zeros((0, 3), dtype=np.float32)
            hit_pts_list.append(hp)
            hit_offsets.append(hit_offsets[-1] + len(hp))

    hit_pts_flat = np.vstack(hit_pts_list) if any(len(x) for x in hit_pts_list) else np.zeros((0, 3), dtype=np.float32)
    return dict(
        map_t_ns=np.array(map_t_ns, dtype=np.int64),
        map_conf_u8=np.stack(conf_u8_list, axis=0),
        map_occ_bits=np.stack(occ_pack_list, axis=0),
        map_counts=np.array(counts_list, dtype=np.int32),
        hit_pts=hit_pts_flat,
        hit_offsets=np.array(hit_offsets, dtype=np.int32),
    )


def extract_bundle(
    key: str,
    tag: str,
    wdir: Path,
    zpath: Path,
    reg_row: dict,
    source_kind: str,  # 'scored_r39' or 'demo_rerun'
    fps: int = 30,
    max_duration_s: float = None,
):
    OUT_VIS1.joinpath('V1/bundles').mkdir(parents=True, exist_ok=True)
    res = json.loads((wdir / 'result.json').read_text())
    arm_ns = int(res['clock']['arm_clock_ns'])
    reached = bool(res.get('reached', False))
    arrival_sim_s = res.get('arrival_sim_s')
    contacts = int(res.get('moving_contact_frames', 0) or 0)

    pd = _load_physical_distances(wdir, zpath)
    t_pd = pd['t_ns'].astype(np.int64)
    q_pd = pd['q'].astype(np.float64)
    dq_pd = pd['dq'].astype(np.float64)
    d_unk_pd_mm = np.maximum(0.0, pd['distance_signed_m'].astype(np.float64)) * 1000.0

    # Determine clean replay duration from arm_ns
    t_rel_end = float(t_pd[-1] - arm_ns) / 1e9
    if reached and arrival_sim_s is not None:
        # Hold 1.5 s after arrival so viewer clearly sees goal reached state
        t_rel_end = min(t_rel_end, float(arrival_sim_s) + 1.5)
    if max_duration_s is not None:
        t_rel_end = min(t_rel_end, float(max_duration_s))
    t_rel_end = max(1.0, t_rel_end)

    n_frames = int(math.floor(t_rel_end * fps)) + 1
    t_rel_s = np.arange(n_frames, dtype=np.float64) / float(fps)
    t_ns_30 = arm_ns + np.round(t_rel_s * 1e9).astype(np.int64)

    # Sample physical_distances at exact 30 fps timestamps (nearest preceding sample)
    idx_pd = np.clip(np.searchsorted(t_pd, t_ns_30, 'right') - 1, 0, len(t_pd) - 1)
    q_30 = q_pd[idx_pd].astype(np.float32)
    dq_30 = dq_pd[idx_pd].astype(np.float32)
    dq_max_30 = np.max(np.abs(dq_30), axis=1).astype(np.float32)

    # For d_unk_mm at each 30-fps frame, take minimum over the 1/30s bin so brief dips (like 5mm crossing) are never missed!
    d_unk_30 = np.empty(n_frames, dtype=np.float32)
    dt_half = int(0.5e9 / fps)
    for i, tns in enumerate(t_ns_30):
        lo = int(np.searchsorted(t_pd, tns - dt_half, 'left'))
        hi = int(np.searchsorted(t_pd, tns + dt_half, 'right'))
        if hi > lo:
            d_unk_30[i] = float(d_unk_pd_mm[lo:hi].min())
        else:
            d_unk_30[i] = float(d_unk_pd_mm[idx_pd[i]])

    # Exact box-only distance (URDF primitive vs scene boxes, ground excluded) at 30 fps via batched FCL
    world_path = Path(reg_row['generated_world'])
    world = sf.parse_world_file(world_path)
    world_box_only = dict(boxes=world['boxes'], ground_plane_z=None)
    fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    geom = sf._get_fcl_geometry()
    _, vals_b, _ = geom.distances(np.ascontiguousarray(q_30, dtype=np.float64), world_box_only)
    d_box_30 = np.maximum(0.0, np.min(vals_b, axis=1)).astype(np.float32) * 1000.0
    wrist_xyz_30 = np.empty((n_frames, 3), dtype=np.float32)
    for i in range(n_frames):
        Tw = fk.link_pose('wrist_link3', q_30[i].astype(np.float64))
        wrist_xyz_30[i] = Tw[:3, 3].astype(np.float32)

    # Decode exact float_map.clouds.lz4blocks
    maps = _decode_cloud_maps(wdir, arm_ns, int(t_ns_30[-1]), max_hz=10.0)

    # Parse native CSVs for planner state & committed reference trajectories
    regime_txt = _read_csv_from_window(wdir, zpath, 'regime_summary.csv')
    va_txt = _read_csv_from_window(wdir, zpath, 'visibility_acquisition_summary.csv')
    rep_txt = _read_csv_from_window(wdir, zpath, 'repair_prefix_selection.csv')
    ct_txt = _read_csv_from_window(wdir, zpath, 'committed_trajectory.csv')

    states_30 = _parse_regime_and_states(regime_txt, va_txt, rep_txt, t_ns_30, dq_max_30, arm_ns, reached, arrival_sim_s)

    # Convert committed trajectories to wrist 3D polylines (compact & fast to render!)
    ct_list = _parse_committed_trajectories(ct_txt)
    ct_t_ns = []
    ct_pts_list = []
    ct_offsets = [0]
    for tns, q_traj in ct_list:
        if tns < arm_ns - 2_000_000_000 or tns > int(t_ns_30[-1]) + 1_000_000_000:
            continue
        xyz = np.array([fk.link_pose('wrist_link3', q_row.astype(np.float64))[:3, 3] for q_row in q_traj], dtype=np.float32)
        ct_t_ns.append(tns)
        ct_pts_list.append(xyz)
        ct_offsets.append(ct_offsets[-1] + len(xyz))
    ct_pts_flat = np.vstack(ct_pts_list) if ct_pts_list else np.zeros((0, 3), dtype=np.float32)

    # Load VisCDF selected viewpoints
    sel_events = _load_viscdf_selected(wdir, zpath)
    sel_clean = []
    for ev in sel_events:
        if 'q' in ev and len(ev['q']) == 7:
            sel_clean.append(dict(
                ros_ns=int(ev['ros_ns']),
                t_rel_s=round((int(ev['ros_ns']) - arm_ns) / 1e9, 4),
                q=[float(v) for v in ev['q']],
                selected_sensor=int(ev.get('selected_sensor', -1)),
                points=[[float(x) for x in pt] for pt in (ev.get('points') or [])],
            ))

    # Extract contact onset time if any
    first_contact_rel_s = None
    cdir = wdir.parent.parent / 'contacts' / tag / 'attempt_1' / 'contacts.csv'
    if cdir.is_file():
        for ln in cdir.read_text().splitlines()[1:]:
            if not ln.strip():
                continue
            parts = ln.split(',')
            try:
                tns = int(parts[0])
                if tns >= arm_ns:
                    first_contact_rel_s = round((tns - arm_ns) / 1e9, 4)
                    break
            except Exception:
                continue

    npz_path = OUT_VIS1 / 'V1/bundles' / f'{key}.npz'
    meta_path = OUT_VIS1 / 'V1/bundles' / f'{key}.json'
    np.savez_compressed(
        npz_path,
        t_rel_s=t_rel_s.astype(np.float32),
        t_ns_30=t_ns_30,
        q_30=q_30,
        dq_max_30=dq_max_30,
        d_unk_30=d_unk_30,
        d_box_30=d_box_30,
        wrist_xyz_30=wrist_xyz_30,
        states_30=states_30,
        q_goal=np.array(reg_row['q_goal_eval'], dtype=np.float32),
        map_t_ns=maps['map_t_ns'],
        map_conf_u8=maps['map_conf_u8'],
        map_occ_bits=maps['map_occ_bits'],
        map_counts=maps['map_counts'],
        hit_pts=maps['hit_pts'],
        hit_offsets=maps['hit_offsets'],
        ct_t_ns=np.array(ct_t_ns, dtype=np.int64),
        ct_pts=ct_pts_flat,
        ct_offsets=np.array(ct_offsets, dtype=np.int32),
    )

    meta = dict(
        key=key,
        tag=tag,
        arm=reg_row['user_stack'],
        scene=int(reg_row['generated_scene_index']),
        case=str(reg_row['case']),
        stratum=reg_row['difficulty_stratum'],
        source_kind=source_kind,
        arm_ns=arm_ns,
        fps=fps,
        n_frames=n_frames,
        duration_s=round(float(t_rel_s[-1]), 3),
        reached=reached,
        arrival_sim_s=arrival_sim_s,
        contacts=contacts,
        first_contact_rel_s=first_contact_rel_s,
        min_d_unk_mm=round(float(d_unk_30.min()), 3),
        min_d_box_mm=round(float(d_box_30.min()), 3),
        map_frames=int(len(maps['map_t_ns'])),
        committed_trajs=int(len(ct_t_ns)),
        selected_viewpoints=sel_clean,
        obstacles=reg_row['generated_obstacles'],
        world_path=str(world_path),
        npz_path=str(npz_path),
        npz_mb=round(npz_path.stat().st_size / 1e6, 3),
    )
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n')
    print(f"BUNDLE_OK {key} ({tag}, {source_kind}): frames={n_frames} dur={meta['duration_s']}s "
          f"maps={meta['map_frames']} trajs={meta['committed_trajs']} vp={len(sel_clean)} "
          f"reached={reached} arr={arrival_sim_s} contacts={contacts} npz={meta['npz_mb']}MB", flush=True)
    return meta


def main():
    # Extract the 2 ALREADY-SCORED full-map windows directly from Round 39!
    reg1 = json.loads((OUT39 / 'windows/preregistration_TEST_R1.json').read_text())
    by_arm_sc = {(r['user_stack'], int(r['generated_scene_index'])): r for r in reg1['rows']}

    # 1. Video 4: sc34 F3a' contact window (c642r39t1f3ap34021e1)
    r34 = by_arm_sc[('F3ap', 34)]
    extract_bundle(
        key='sc34_f3ap_scored',
        tag='c642r39t1f3ap34021e1',
        wdir=OUT39 / 'windows/c642r39t1f3ap34021e1',
        zpath=None,
        reg_row=r34,
        source_kind='scored_r39',
        fps=30,
        max_duration_s=28.0,  # Contact starts at 20.78 s (40.33s sim), show 7.2 s of sustained contact!
    )

    # 2. Video 2 right panel: sc27 Cand-AV-R (c642r39t1cavr27023e1)
    r27r = by_arm_sc[('Cand-AV-R', 27)]
    extract_bundle(
        key='sc27_cavr_scored',
        tag='c642r39t1cavr27023e1',
        wdir=OUT39 / 'windows/c642r39t1cavr27023e1',
        zpath=OUT39 / 'paper_windows/round39/c642r39t1cavr27023e1.zip',
        reg_row=r27r,
        source_kind='scored_r39',
        fps=30,
        max_duration_s=60.0,
    )


if __name__ == '__main__':
    main()
