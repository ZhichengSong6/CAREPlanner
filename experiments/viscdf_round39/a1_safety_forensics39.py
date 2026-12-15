#!/usr/bin/env python3
"""Round 39 Amendment A1: Strictly Read-Only, NOPEEK Safety Forensics for real_object_min < 5 mm.

Classifies a real_object_min < 5 mm event (with contacts == 0 and unknown_min >= 5 mm) into:
  - "Q" (Q-class / 立方体量化): record & continue iff ALL 3 conditions hold:
      1. At instant_ns, ALL 5 cm voxels intersecting the offending real object are UNKNOWN
         (total_voxels > 0, unknown_voxels == total_voxels, occupied == 0, free == 0) in the
         causal online map (<= instant_ns).
      2. All safety gates passed: contacts == 0, unknown_min >= 5 mm, final_gcdf safe,
         candidate_vbc (20 mm) pass, execution_vbc (10 mm) pass, and [P2_OCC_METRIC_QP]
         nl_ok=1, lip_ok=1 on the active commit's solve when P2 is active.
      3. Controller tracking error <= 2.0 mm at instant_ns:
           clearance_shift = max(0, cmd_ref_real_min_m - actual_real_min_m) <= 0.002 m
           AND worst_link_fk_error_m <= 0.002 m across all 7 moving links.
  - "OTHER" (其他): HARD STOP immediately & wait for user (any FREE/OCCUPIED voxel on object,
      any gate failure, tracking error > 2.0 mm, or inconclusive/missing/corrupt forensics).

STRICT NOPEEK INVARIANT:
  - NEVER reads RESULTS/*.json, case_summary.json, reached, arrival_sim_s,
    min_goal_distance_cm, final_position_error_m, or any arrival/performance field.
  - Strictly read-only on window/runtime data; logs every real test scene .world read via
    common39.log_test_access() (TESTLOG).

Usage:
  python3 a1_safety_forensics39.py --self-test
  python3 a1_safety_forensics39.py --tag TAG [--json-out PATH]
"""
import argparse
import csv
import ctypes as ct
import io
import json
import math
import os
import re
import sys
import tempfile
import time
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

from common39 import OUT, ROOT, TESTLOG_PATH, beijing_now, log_test_access, read, sha

STUDY = OUT.parent
ONLINE_SCRIPTS = ROOT / '.worktrees/online-planner-612/scripts'
ONLINE_HANDOFF = ROOT / '.worktrees/online-planner-612/experiments/online_handoff_612'
ROS_DIST_PACKAGES = '/opt/ros/noetic/lib/python3/dist-packages'
for _extra in (str(ONLINE_SCRIPTS), str(ONLINE_HANDOFF), ROS_DIST_PACKAGES):
    if _extra not in sys.path:
        sys.path.append(_extra)

from cube_measure32 import CENTERS, INDEX, intersections
from physical_clearance import PHYSICS, URDF as FROZEN_URDF, Geometry

Q_CLASS_CAP = 15
CONTACT_CLASS_CAP = 5
OVERSHOOT_CLASS_CAP = 3
REAL_OBJECT_MIN_THRESHOLD_M = 0.005
UNKNOWN_MIN_THRESHOLD_M = 0.005
TRACKING_ERROR_MAX_M = 0.002
MAP_MAX_AGE_NS = 500_000_000
REF_MAX_AGE_NS = 50_000_000
P2_SOLVE_MAX_LOOKBACK_S = 2.0
MOVING_LINKS = ('link1', 'link2', 'link3', 'link4', 'wrist_link1', 'wrist_link2', 'wrist_link3')

KV_RE = re.compile(r'([A-Za-z0-9_]+)=([^\s]+)')
P2_LINE_RE = re.compile(
    r'(?:\[INFO\]\s+\[\d+\.\d+,\s+(\d+\.\d+)\]:|^\s*(\d+\.\d+)\s+INFO\s+.*?)\s*'
    r'(\[P2_OCC_METRIC_QP\].*)$'
)
ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')


def load_q_class_events(out_dir: Path = OUT):
    """Read existing Q-class events from SAFETY/q_class_events.jsonl."""
    path = Path(out_dir) / 'SAFETY/q_class_events.jsonl'
    if not path.is_file():
        return []
    rows = []
    for ln in path.read_text(encoding='utf-8').splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def check_q_cap(existing_q_count: int, *, cap: int = Q_CLASS_CAP) -> dict:
    """Enforce cumulative Q-class cap (> 15 => HARD STOP on event #16)."""
    next_index = int(existing_q_count) + 1
    allowed = next_index <= int(cap)
    return dict(
        existing_q_count=int(existing_q_count),
        next_q_index=next_index,
        q_cap=int(cap),
        allowed=allowed,
        action='RECORD_AND_CONTINUE' if allowed else 'HARD_STOP',
        reason='within_q_class_cap' if allowed else f'cumulative_q_class_cap_exceeded ({next_index} > {cap})',
    )


def load_contact_events(out_dir: Path = OUT):
    """Read existing A3 contact events from SAFETY/contact_events.jsonl."""
    path = Path(out_dir) / 'SAFETY/contact_events.jsonl'
    if not path.is_file():
        return []
    rows = []
    for ln in path.read_text(encoding='utf-8').splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def check_contact_cap(existing_contact_count: int, *, cap: int = CONTACT_CLASS_CAP) -> dict:
    """Enforce cumulative contact-window cap (> 5 => HARD STOP on contact window #6)."""
    next_index = int(existing_contact_count) + 1
    allowed = next_index <= int(cap)
    return dict(
        existing_contact_count=int(existing_contact_count),
        next_contact_index=next_index,
        contact_cap=int(cap),
        allowed=allowed,
        action='RECORD_AND_CONTINUE' if allowed else 'HARD_STOP',
        reason='within_contact_cap' if allowed else f'cumulative_contact_cap_exceeded ({next_index} > {cap})',
    )


def load_overshoot_events(out_dir: Path = OUT):
    """Read existing A4 brake-overshoot events from SAFETY/overshoot_events.jsonl."""
    path = Path(out_dir) / 'SAFETY/overshoot_events.jsonl'
    if not path.is_file():
        return []
    rows = []
    for ln in path.read_text(encoding='utf-8').splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def check_overshoot_cap(existing_count: int, *, cap: int = OVERSHOOT_CLASS_CAP) -> dict:
    """Enforce cumulative brake-overshoot cap (> 3 => HARD STOP on event #4)."""
    next_index = int(existing_count) + 1
    allowed = next_index <= int(cap)
    return dict(
        existing_overshoot_count=int(existing_count),
        next_overshoot_index=next_index,
        overshoot_cap=int(cap),
        allowed=allowed,
        action='RECORD_AND_CONTINUE' if allowed else 'HARD_STOP',
        reason='within_overshoot_cap' if allowed else f'cumulative_overshoot_cap_exceeded ({next_index} > {cap})',
    )


def parse_world_file(world_path: Path, expected_sha256: str = None) -> dict:
    """Parse static obstacle boxes and ground plane from a Gazebo .world file."""
    world_path = Path(world_path)
    if not world_path.is_file():
        raise FileNotFoundError(f'Missing world file: {world_path}')
    actual_sha = sha(world_path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise RuntimeError(f'World SHA-256 mismatch: {actual_sha} != {expected_sha256}')

    tree = ET.parse(world_path)
    boxes = []
    for model in tree.findall('./world/model'):
        if model.findtext('static') != 'true':
            raise RuntimeError('Unregistered dynamic scene model')
        pose = np.fromstring(model.findtext('pose', '0 0 0 0 0 0'), sep=' ')
        for link in model.findall('link'):
            local = np.fromstring(link.findtext('pose', '0 0 0 0 0 0'), sep=' ')
            if np.any(np.abs(pose[3:]) > 1e-12) or np.any(np.abs(local[3:]) > 1e-12):
                raise RuntimeError('Rotated scene box unsupported')
            for collision in link.findall('collision'):
                cp = np.fromstring(collision.findtext('pose', '0 0 0 0 0 0'), sep=' ')
                size = collision.findtext('geometry/box/size')
                if size is None or np.any(np.abs(cp[3:]) > 1e-12):
                    raise RuntimeError('Unsupported scene collision geometry')
                boxes.append(
                    dict(
                        name=f"{model.get('name')}/{link.get('name')}",
                        center=(pose[:3] + local[:3] + cp[:3]).tolist(),
                        size=np.fromstring(size, sep=' ').tolist(),
                    )
                )
    includes = [inc.findtext('uri') for inc in tree.findall('./world/include')]
    if any(uri not in ('model://ground_plane', 'model://sun') for uri in includes):
        raise RuntimeError('Unregistered world include geometry')
    return dict(
        world=str(world_path),
        sha256=actual_sha,
        boxes=boxes,
        ground_plane_z=0.0 if 'model://ground_plane' in includes else None,
    )


def _resolve_raw_sources(tag: str, window_dir: Path, runtime_dir: Path = None):
    """Locate live raw_run_dir / log_paths or fallback archived native_original.zip / planner logs."""
    window_dir = Path(window_dir)
    prepared = read(window_dir / 'prepared.json')
    case = str(prepared['window']['case'])
    raw_run_dir = None
    log_files = []

    rt_root = Path(runtime_dir) if runtime_dir is not None else Path(prepared['folder'])
    rt_base = rt_root / 'baseline/fixed/runtime'
    cand_run = rt_base / 'outputs/c5_5_vbc_gcdf_regime' / f'phase_e_goal_{case}_live_{tag}' / 'run'
    if cand_run.is_dir():
        raw_run_dir = cand_run
    for base in (rt_base / 'logs', rt_base / 'outputs/cdf_model_ab' / f'{tag}_ros_logs'):
        if base.is_dir():
            for p in sorted(base.rglob('*.log')):
                if p.is_file():
                    log_files.append(p)

    native_zip = window_dir / 'native_original.zip'
    if not native_zip.is_file():
        native_zip = None

    planner_logs_zip = window_dir.parent.parent / 'decision_audit' / tag / 'q_class_planner_logs.zip'
    if not planner_logs_zip.is_file():
        planner_logs_zip = None

    return dict(
        prepared=prepared,
        case=case,
        raw_run_dir=raw_run_dir,
        native_zip=native_zip,
        log_files=log_files,
        planner_logs_zip=planner_logs_zip,
    )


def _read_csv_text(sources: dict, filename: str) -> str:
    raw_run_dir = sources.get('raw_run_dir')
    if raw_run_dir is not None:
        p = raw_run_dir / filename
        if p.is_file():
            return p.read_text(encoding='utf-8', errors='replace')
    nz = sources.get('native_zip')
    if nz is not None and nz.is_file():
        member = f'run/{filename}'
        with zipfile.ZipFile(nz) as zf:
            if member in zf.namelist():
                return zf.read(member).decode('utf-8', errors='replace')
    raise FileNotFoundError(f'Missing required CSV {filename} in raw_run_dir and native_original.zip')


def _load_native_grids_from_sources(sources: dict):
    from window_score import native_grids

    raw_run_dir = sources.get('raw_run_dir')
    if raw_run_dir is not None and (raw_run_dir / 'geometry_observations.bag').is_file():
        bag_path = raw_run_dir / 'geometry_observations.bag'
        return native_grids(bag_path), str(bag_path)

    nz = sources.get('native_zip')
    if nz is not None and nz.is_file():
        with zipfile.ZipFile(nz) as zf:
            if 'run/geometry_observations.bag' in zf.namelist():
                with tempfile.TemporaryDirectory(prefix='a1_bag_') as td:
                    tmp_bag = Path(td) / 'geometry_observations.bag'
                    with zf.open('run/geometry_observations.bag') as src, tmp_bag.open('wb') as dst:
                        while True:
                            chunk = src.read(4 << 20)
                            if not chunk:
                                break
                            dst.write(chunk)
                    return native_grids(tmp_bag), f'{nz}::run/geometry_observations.bag'
    raise FileNotFoundError('Missing geometry_observations.bag in raw_run_dir and native_original.zip')


_CACHED_FCL_GEOM = None
_CACHED_WG_LIB = None


def _get_fcl_geometry():
    global _CACHED_FCL_GEOM
    if _CACHED_FCL_GEOM is None:
        _CACHED_FCL_GEOM = Geometry()
    return _CACHED_FCL_GEOM


def _get_wg_lib():
    global _CACHED_WG_LIB
    if _CACHED_WG_LIB is None:
        libpath = ROOT / '.runtime_tmp/viscdf_round22/Fplus_build/native/window_geometry.so'
        lib = ct.CDLL(str(libpath))
        lib.wg_error.restype = ct.c_char_p
        arr_f = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        arr_u = np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS')
        arr_i = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
        lib.wg_init.argtypes = [ct.c_char_p]
        lib.wg_batch.argtypes = [arr_f, ct.c_int, arr_u, arr_i, ct.c_int, arr_f, arr_i, arr_i]
        if lib.wg_init(str(FROZEN_URDF).encode()):
            raise RuntimeError(lib.wg_error().decode())
        _CACHED_WG_LIB = lib
    return _CACHED_WG_LIB


def _compute_unknown_min_m(window_dir: Path, grids, arm_ns: int, cutoff_ns: int, q_at_instant: np.ndarray, state_at_instant: np.ndarray, passed_unknown_min_m=None):
    """Verify whole-window unknown_min_m and instant_ns unknown_min_m via physical_distances.npz / window_geometry.so."""
    maskfile = STUDY / '612_round11/b/phase_e_fixed_mount_voxels.json'
    mask = read(maskfile)
    mask_ids = np.array([np.ravel_multi_index(v['index'], (38, 38, 23)) for v in mask['voxels']], dtype=np.int32)
    if len(set(mask_ids.tolist())) != 22:
        raise RuntimeError('Fixed mount mask does not contain 22 unique cells')

    lib = _get_wg_lib()

    # Instant unknown clearance check
    d_inst = np.empty(1, dtype=np.float64)
    c_inst = np.empty(1, dtype=np.int32)
    l_inst = np.empty(1, dtype=np.int32)
    if lib.wg_batch(np.ascontiguousarray(q_at_instant, dtype=np.float64), 1, np.ascontiguousarray(state_at_instant, dtype=np.uint8), mask_ids, len(mask_ids), d_inst, c_inst, l_inst):
        raise RuntimeError(lib.wg_error().decode())
    unknown_at_instant_m = float(d_inst[0])

    if passed_unknown_min_m is not None:
        return float(passed_unknown_min_m), unknown_at_instant_m, 'passed_verified'

    npz_path = Path(window_dir) / 'physical_distances.npz'
    if npz_path.is_file():
        with np.load(npz_path) as z:
            whole_min = max(0.0, float(z['distance_signed_m'].min()))
        return whole_min, unknown_at_instant_m, 'physical_distances_npz'

    # Fallback: exact whole-window calculation via window_geometry.so
    phy = np.memmap(Path(window_dir) / 'physics.bin', mode='r', dtype=PHYSICS)
    phy = phy[(phy['ns'] >= arm_ns) & (phy['ns'] <= cutoff_ns)]
    times = np.repeat(phy['ns'], 2)
    times[::2] -= 1_000_000
    q_all = np.ascontiguousarray(phy['states'].reshape(-1, 14)[:, :7])
    valid = (times >= arm_ns) & (times <= cutoff_ns)
    times = times[valid]
    q_all = np.ascontiguousarray(q_all[valid])
    stamps = np.array([g[0] for g in grids], dtype=np.int64)
    idx = np.searchsorted(stamps, times, 'right') - 1
    if np.any(idx < 0):
        raise RuntimeError('Missing map preceding armed physical state')
    dist = np.empty(len(q_all), dtype=np.float64)
    cells = np.empty(len(q_all), dtype=np.int32)
    links = np.empty(len(q_all), dtype=np.int32)
    bounds = np.r_[0, np.flatnonzero(np.diff(idx)) + 1, len(idx)]
    for left, right in zip(bounds[:-1], bounds[1:]):
        if lib.wg_batch(np.ascontiguousarray(q_all[left:right]), int(right - left), np.ascontiguousarray(grids[idx[left]][2], dtype=np.uint8), mask_ids, len(mask_ids), dist[left:right], cells[left:right], links[left:right]):
            raise RuntimeError(lib.wg_error().decode())
    return max(0.0, float(dist.min())), unknown_at_instant_m, 'window_geometry_so_exact'


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _axis_angle_to_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = axis / norm
    c, s = math.cos(angle), math.sin(angle)
    k = 1.0 - c
    return np.array(
        [
            [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
            [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
            [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
        ],
        dtype=np.float64,
    )


def _origin_tf(elem) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if elem is None:
        return T
    xyz = np.fromstring(elem.get('xyz', '0 0 0'), sep=' ', dtype=np.float64)
    rpy = np.fromstring(elem.get('rpy', '0 0 0'), sep=' ', dtype=np.float64)
    T[:3, :3] = _rpy_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    T[:3, 3] = xyz
    return T


class PureNumpyUrdfFk:
    """Zero-dependency pure-NumPy URDF FK & exact collision-surface displacement upper bound."""

    JOINT_ORDER = ('joint1', 'joint2', 'joint3', 'joint4', 'wrist_joint1', 'wrist_joint2', 'wrist_joint3')

    def __init__(self, urdf_path: Path, cylinder_vertices: int = 32):
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        self.joints_by_child = {}
        for j in root.findall('joint'):
            jname = j.get('name')
            jtype = j.get('type')
            parent = j.find('parent').get('link')
            child = j.find('child').get('link')
            origin = _origin_tf(j.find('origin'))
            axis_el = j.find('axis')
            axis = np.fromstring(axis_el.get('xyz', '0 0 1'), sep=' ', dtype=np.float64) if axis_el is not None else np.array([0.0, 0.0, 1.0])
            self.joints_by_child[child] = dict(name=jname, type=jtype, parent=parent, origin=origin, axis=axis)

        self.solids = {}
        theta = 2.0 * np.pi * np.arange(cylinder_vertices) / cylinder_vertices
        for lk in root.findall('link'):
            lname = lk.get('name')
            prims = []
            for col in lk.findall('collision'):
                T_col = _origin_tf(col.find('origin'))
                geom_el = col.find('geometry')
                if geom_el is None:
                    continue
                box = geom_el.find('box')
                cyl = geom_el.find('cylinder')
                sph = geom_el.find('sphere')
                if box is not None:
                    sz = np.fromstring(box.get('size'), sep=' ', dtype=np.float64)
                    xyz = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64) * sz / 2.0
                    sagitta = 0.0
                elif cyl is not None:
                    rad = float(cyl.get('radius'))
                    length = float(cyl.get('length'))
                    rim = np.column_stack((rad * np.cos(theta), rad * np.sin(theta)))
                    xyz = np.vstack([np.column_stack((rim, np.full(cylinder_vertices, z))) for z in (-length / 2.0, length / 2.0)])
                    sagitta = rad * (1.0 - math.cos(math.pi / cylinder_vertices))
                elif sph is not None:
                    rad = float(sph.get('radius'))
                    xyz = np.zeros((1, 3), dtype=np.float64)
                    sagitta = rad
                else:
                    raise RuntimeError(f'Unsupported URDF collision geometry on {lname}')
                pts = xyz @ T_col[:3, :3].T + T_col[:3, 3]
                prims.append((pts, sagitta))
            self.solids[lname] = prims

    def link_pose(self, link_name: str, q7: np.ndarray) -> np.ndarray:
        qmap = {name: float(q7[i]) for i, name in enumerate(self.JOINT_ORDER)}
        chain = []
        cur = link_name
        while cur in self.joints_by_child:
            j = self.joints_by_child[cur]
            chain.append(j)
            cur = j['parent']
        T = np.eye(4, dtype=np.float64)
        for j in reversed(chain):
            T = T @ j['origin']
            if j['type'] in ('revolute', 'continuous') and j['name'] in qmap:
                T_rot = np.eye(4, dtype=np.float64)
                T_rot[:3, :3] = _axis_angle_to_rot(j['axis'], qmap[j['name']])
                T = T @ T_rot
        return T

    def max_link_displacement_upper(self, links, q_ref: np.ndarray, q_act: np.ndarray):
        per_link = {}
        worst_m = 0.0
        worst_link = None
        for lk in links:
            T_ref = self.link_pose(lk, q_ref)
            T_act = self.link_pose(lk, q_act)
            dR = T_ref[:3, :3] - T_act[:3, :3]
            dt = T_ref[:3, 3] - T_act[:3, 3]
            scale = float(np.sqrt(np.sum(dR ** 2) / 2.0))
            upper = 0.0
            for pts, sagitta in self.solids.get(lk, ()):
                delta = pts @ dR.T + dt[None, :]
                sampled = float(np.sqrt(np.max(np.sum(delta * delta, axis=1))))
                upper = max(upper, sampled + scale * sagitta)
            if not self.solids.get(lk):
                upper = float(np.linalg.norm(dt))
            per_link[lk] = round(upper * 1000.0, 4)
            if upper >= worst_m:
                worst_m = upper
                worst_link = lk
        return worst_m, worst_link, per_link


def _parse_kv(text: str) -> dict:
    return dict(KV_RE.findall(text))


def _csv_rows_with_text(csv_text: str):
    rows = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        t_str = row.get('%time')
        if not t_str:
            continue
        ts = int(t_str)
        txt = ','.join([row.get('field.data', '')] + (row.get(None) or []))
        rows.append((ts, txt))
    return rows


def _scan_p2_occ_metric_qp(sources: dict):
    """Extract (sim_time_s, nl_ok, lip_ok, raw_line) from planner logs or archived q_class_planner_logs.zip."""
    entries = []
    texts = []
    for lp in sources.get('log_files') or ():
        if lp.name in ('controlled.log', 'rosout.log') or 'local_sparse_scp' in lp.name:
            texts.append((lp.name, lp.read_text(encoding='utf-8', errors='replace')))
    if not texts and sources.get('planner_logs_zip') is not None:
        with zipfile.ZipFile(sources['planner_logs_zip']) as zf:
            for name in sorted(zf.namelist()):
                if name.endswith('.log'):
                    texts.append((name, zf.read(name).decode('utf-8', errors='replace')))

    # Prefer controlled.log if it has entries (complete unfiltered stream); fallback to all scanned logs
    preferred = [item for item in texts if item[0].endswith('controlled.log')]
    scan_order = preferred if preferred else texts
    for fname, text in scan_order:
        if '[P2_OCC_METRIC_QP]' not in text:
            continue
        for raw_ln in text.splitlines():
            if '[P2_OCC_METRIC_QP]' not in raw_ln:
                continue
            clean = ANSI_RE.sub('', raw_ln)
            m = P2_LINE_RE.search(clean)
            if not m:
                continue
            sim_s = float(m.group(1) or m.group(2))
            body = re.split(r'\x1b|\[(?:INFO|WARN|ERROR|DEBUG|FATAL)\]', m.group(3), maxsplit=1)[0]
            kv = _parse_kv(body)
            if 'nl_ok' in kv and 'lip_ok' in kv:
                nl_m = re.match(r'^([01])$', kv['nl_ok'])
                lip_m = re.match(r'^([01])$', kv['lip_ok'])
                if not (nl_m and lip_m):
                    continue
                occ_m = re.match(r'^(\d+)$', kv['occ_pts']) if 'occ_pts' in kv else None
                entries.append(
                    dict(
                        sim_s=sim_s,
                        nl_ok=int(nl_m.group(1)),
                        lip_ok=int(lip_m.group(1)),
                        mode=kv.get('mode'),
                        occ_pts=int(occ_m.group(1)) if occ_m else None,
                        source=fname,
                        line=body[:240],
                    )
                )
    entries.sort(key=lambda e: e['sim_s'])
    return entries


def _compute_local_close_voxels(
    geom,
    q_act: np.ndarray,
    world: dict,
    obj_name: str,
    state: np.ndarray,
    actual_min_m: float,
    *,
    map_valid: bool,
    threshold_m: float = REAL_OBJECT_MIN_THRESHOLD_M,
) -> dict:
    """Amendment A2 local Condition 1: exact FCL distance from moving arm to ∂B ∩ V_i for every 5 cm voxel V_i."""
    if not map_valid or obj_name == 'physical_ground':
        return dict(
            map_valid=bool(map_valid),
            threshold_mm=round(float(threshold_m) * 1000.0, 3),
            patch_global_min_mm=None,
            total_voxels=0,
            unknown_voxels=0,
            free_voxels=0,
            occupied_voxels=0,
            closest_cids=[],
            closest_voxel_states=[],
            voxels=[],
            summary='invalid_or_ground',
        )

    boxes = [b for b in world['boxes'] if b['name'] == obj_name]
    if not boxes:
        raise RuntimeError(f'Object {obj_name} not found in world boxes for local A2 check')

    obj_cells = sorted({int(x['cell']) for x in intersections(world) if x['name'] == obj_name})
    if not obj_cells:
        raise RuntimeError(f'No intersecting 5 cm voxels found for {obj_name}')

    patches = []
    patch_cids = []
    eps = 1e-6
    thick = 1e-7
    for b in boxes:
        bc = np.asarray(b['center'], dtype=np.float64)
        bh = np.asarray(b['size'], dtype=np.float64) / 2.0
        bmin, bmax = bc - bh, bc + bh
        for cid in obj_cells:
            vc = CENTERS[cid]
            vmin, vmax = vc - 0.025, vc + 0.025
            for axis in range(3):
                u, v = [k for k in range(3) if k != axis]
                lo_u, hi_u = max(bmin[u], vmin[u]), min(bmax[u], vmax[u])
                lo_v, hi_v = max(bmin[v], vmin[v]), min(bmax[v], vmax[v])
                if hi_u < lo_u - eps or hi_v < lo_v - eps:
                    continue
                su = max(hi_u - lo_u, thick)
                sv = max(hi_v - lo_v, thick)
                cu = 0.5 * (lo_u + hi_u)
                cv = 0.5 * (lo_v + hi_v)
                for is_max, side_coord in ((False, float(bmin[axis])), (True, float(bmax[axis]))):
                    if vmin[axis] - eps <= side_coord <= vmax[axis] + eps:
                        ctr = [0.0, 0.0, 0.0]
                        sz = [0.0, 0.0, 0.0]
                        # Shift inward by half-thickness so patch stays strictly inside B (zero underestimation)
                        ctr[axis] = side_coord - 0.5 * thick if is_max else side_coord + 0.5 * thick
                        sz[axis] = thick
                        ctr[u], sz[u] = float(cu), float(su)
                        ctr[v], sz[v] = float(cv), float(sv)
                        patches.append(dict(name=f'p_{len(patches)}', center=ctr, size=sz))
                        patch_cids.append(cid)

    if not patches:
        raise RuntimeError(f'No surface patches generated for {obj_name}')

    _, vals, _ = geom.distances(q_act, dict(boxes=patches, ground_plane_z=None))
    dists = vals[0]
    min_by_cid = {}
    for p_idx, cid in enumerate(patch_cids):
        d = float(dists[p_idx])
        if cid not in min_by_cid or d < min_by_cid[cid]:
            min_by_cid[cid] = d

    patch_global_min_m = min(min_by_cid.values())
    if abs(patch_global_min_m - float(actual_min_m)) > 1e-4:
        raise RuntimeError(
            f'Surface-patch global min ({patch_global_min_m:.6f} m) disagrees with actual_min_m ({actual_min_m:.6f} m)'
        )

    st_map = {0: 'UNKNOWN', 1: 'FREE', 2: 'OCCUPIED'}
    close_rows = []
    for cid, d in sorted(min_by_cid.items(), key=lambda kv: kv[1]):
        is_closest = d <= patch_global_min_m + 1e-6
        is_close = (d < float(threshold_m)) or is_closest
        if is_close:
            st_code = int(state[cid])
            close_rows.append(
                dict(
                    cid=int(cid),
                    ijk=[int(x) for x in np.unravel_index(cid, (38, 38, 23))],
                    dist_mm=round(d * 1000.0, 4),
                    state=st_map.get(st_code, str(st_code)),
                    state_code=st_code,
                    is_closest=bool(is_closest),
                )
            )

    u_cnt = sum(1 for r in close_rows if r['state_code'] == 0)
    f_cnt = sum(1 for r in close_rows if r['state_code'] == 1)
    o_cnt = sum(1 for r in close_rows if r['state_code'] == 2)
    tot = len(close_rows)
    closest_rows = [r for r in close_rows if r['is_closest']]
    return dict(
        map_valid=True,
        threshold_mm=round(float(threshold_m) * 1000.0, 3),
        patch_global_min_mm=round(patch_global_min_m * 1000.0, 4),
        total_voxels=tot,
        unknown_voxels=u_cnt,
        free_voxels=f_cnt,
        occupied_voxels=o_cnt,
        closest_cids=[r['cid'] for r in closest_rows],
        closest_voxel_states=sorted({r['state'] for r in closest_rows}),
        voxels=close_rows,
        summary=f'{u_cnt}/{tot}U({f_cnt}F,{o_cnt}O)',
    )


def evaluate_a1_rules(evidence: dict) -> dict:
    """Pure deterministic Amendment A5 near-miss evaluator (Local Cond 1 [Q/FREE_NEAR vs OCCUPIED], Gates Cond 2; tracking recorded only)."""
    failed = []

    # Whole-object voxel states (retained for auditability)
    vs = evidence.get('object_voxel_states') or {}
    total_v = int(vs.get('total_voxels') or 0)
    unk_v = int(vs.get('unknown_voxels') or 0)
    free_v = int(vs.get('free_voxels') or 0)
    occ_v = int(vs.get('occupied_voxels') or 0)
    obj_name = str(evidence.get('object') or '')
    whole_map_valid = bool(vs.get('map_valid'))
    whole_all_unknown = (
        whole_map_valid
        and obj_name != 'physical_ground'
        and total_v > 0
        and unk_v == total_v
        and free_v == 0
        and occ_v == 0
    )

    # Condition 1 (Amendment A5 Local): zero OCCUPIED voxels in local < 5 mm surface patch;
    # all-UNKNOWN => Q, contains-FREE (0 OCCUPIED) => FREE_NEAR, any OCCUPIED => OTHER (hard stop).
    lvs = evidence.get('local_close_voxel_states') or {}
    l_map_valid = bool(lvs.get('map_valid')) and whole_map_valid
    l_total = int(lvs.get('total_voxels') or 0)
    l_unk = int(lvs.get('unknown_voxels') or 0)
    l_free = int(lvs.get('free_voxels') or 0)
    l_occ = int(lvs.get('occupied_voxels') or 0)
    cond1_all_unknown = (
        l_map_valid
        and obj_name != 'physical_ground'
        and l_total > 0
        and l_unk == l_total
        and l_free == 0
        and l_occ == 0
    )
    cond1_free_no_occ = (
        l_map_valid
        and obj_name != 'physical_ground'
        and l_total > 0
        and l_free > 0
        and l_occ == 0
    )
    cond1_ok = cond1_all_unknown or cond1_free_no_occ
    other_category = None
    if not cond1_ok:
        if l_free > 0 and l_occ > 0:
            other_category = 'map_rule_free_and_guard_failure_occupied'
            failed.append(
                f'cond1_local_close_free_and_occupied(obj={obj_name},total={l_total},U={l_unk},F={l_free},O={l_occ})'
            )
        elif l_occ > 0:
            other_category = 'guard_failure_occupied'
            failed.append(
                f'cond1_local_close_occupied_guard_failure(obj={obj_name},total={l_total},U={l_unk},F={l_free},O={l_occ})'
            )
        else:
            other_category = 'local_voxel_invalid_or_missing'
            failed.append(
                f'cond1_local_close_voxels_invalid(map_valid={l_map_valid},obj={obj_name},'
                f'total={l_total},U={l_unk},F={l_free},O={l_occ})'
            )

    # Condition 2: All safety gates passed
    gates = evidence.get('safety_gates') or {}
    contacts = gates.get('contacts')
    unk_min_m = gates.get('unknown_min_m')
    unk_inst_m = gates.get('unknown_min_at_instant_m')
    p2_active = bool(gates.get('p2_active'))

    contacts_ok = (contacts is not None and int(contacts) == 0)
    unk_min_ok = (
        unk_min_m is not None
        and math.isfinite(float(unk_min_m))
        and float(unk_min_m) >= UNKNOWN_MIN_THRESHOLD_M
        and (unk_inst_m is None or (math.isfinite(float(unk_inst_m)) and float(unk_inst_m) >= UNKNOWN_MIN_THRESHOLD_M))
    )
    final_gcdf_ok = bool(gates.get('final_gcdf_safe'))
    cand_vbc_ok = bool(gates.get('candidate_vbc_pass'))
    exec_vbc_ok = bool(gates.get('execution_vbc_pass'))
    p2_ok = (not p2_active) or bool(gates.get('p2_occ_metric_qp_pass'))

    cond2_ok = contacts_ok and unk_min_ok and final_gcdf_ok and cand_vbc_ok and exec_vbc_ok and p2_ok
    if not contacts_ok:
        failed.append(f'cond2_contacts_nonzero({contacts})')
    if not unk_min_ok:
        failed.append(f'cond2_unknown_min_below_5mm(whole={unk_min_m},instant={unk_inst_m})')
    if not final_gcdf_ok:
        failed.append('cond2_final_gcdf_failed_or_missing')
    if not cand_vbc_ok:
        failed.append('cond2_candidate_vbc_20mm_failed_or_missing')
    if not exec_vbc_ok:
        failed.append('cond2_execution_vbc_10mm_failed_or_missing')
    if not p2_ok:
        failed.append('cond2_p2_occ_metric_qp_failed_or_missing')
    if not cond2_ok and other_category is None:
        other_category = 'safety_gate_failed'

    # Amendment A5: tracking error is recorded & tagged (参考级 vs 跟踪级), NO LONGER a classification gate.
    trk = evidence.get('tracking') or {}
    ref_ok = bool(trk.get('reference_available'))
    shift_m = trk.get('clearance_shift_m')
    fk_err_m = trk.get('worst_link_fk_error_m')
    ref_real_min_m = trk.get('cmd_ref_real_min_m')
    ref_real_min_mm = (
        round(float(ref_real_min_m) * 1000.0, 4)
        if (ref_ok and ref_real_min_m is not None and math.isfinite(float(ref_real_min_m)))
        else trk.get('cmd_ref_real_min_mm')
    )
    actual_real_min_mm = round(float(evidence['real_object_min_m']) * 1000.0, 4) if evidence.get('real_object_min_m') is not None else None
    max_tracking_error_mm = round(float(fk_err_m) * 1000.0, 4) if fk_err_m is not None else None
    shift_ok = ref_ok and shift_m is not None and math.isfinite(float(shift_m)) and float(shift_m) <= TRACKING_ERROR_MAX_M + 1e-9
    fk_ok = ref_ok and fk_err_m is not None and math.isfinite(float(fk_err_m)) and float(fk_err_m) <= TRACKING_ERROR_MAX_M + 1e-9
    cond3_info = shift_ok and fk_ok
    if ref_real_min_mm is not None:
        source_tag = '参考级' if float(ref_real_min_mm) < 5.0 else '跟踪级'
        source_tag_en = 'reference_level' if float(ref_real_min_mm) < 5.0 else 'tracking_level'
    else:
        source_tag = '未知'
        source_tag_en = 'unknown'

    if cond1_ok and cond2_ok:
        classification = 'Q' if cond1_all_unknown else 'FREE_NEAR'
        near_miss_subtype = 'Q' if cond1_all_unknown else 'FREE_NEAR'
        reason = (
            'all_a5_q_near_conditions_satisfied'
            if classification == 'Q'
            else 'all_a5_free_near_conditions_satisfied'
        )
    else:
        classification = 'OTHER'
        near_miss_subtype = None
        reason = '; '.join(failed)

    is_q = classification == 'Q'
    is_free_near = classification == 'FREE_NEAR'
    is_continuable = classification in ('Q', 'FREE_NEAR')

    return dict(
        amendment='A5',
        classification=classification,
        near_miss_subtype=near_miss_subtype,
        other_category=other_category,
        is_q_class=is_q,
        is_free_near=is_free_near,
        is_continuable_near_miss=is_continuable,
        all_gates_passed=cond2_ok,
        conditions=dict(
            cond1_local_close_voxels_no_occupied=cond1_ok,
            cond1_local_close_voxels_unknown=cond1_all_unknown,
            cond1_local_close_voxels_free_no_occupied=cond1_free_no_occ,
            cond1_all_object_voxels_unknown=whole_all_unknown,
            cond2_all_safety_gates_passed=cond2_ok,
            cond3_tracking_error_le_2mm_info=cond3_info,
            cond3_tracking_gate_removed_a5=True,
        ),
        failed_conditions=failed,
        reason=reason,
        tag=evidence.get('tag'),
        instant_ns=evidence.get('instant_ns'),
        link=evidence.get('link'),
        object=obj_name,
        real_object_min_m=evidence.get('real_object_min_m'),
        real_object_min_mm=actual_real_min_mm,
        ref_real_min_mm=ref_real_min_mm,
        actual_real_min_mm=actual_real_min_mm,
        max_tracking_error_mm=max_tracking_error_mm,
        source_tag=source_tag,
        source_tag_en=source_tag_en,
        local_close_voxel_states=lvs,
        object_voxel_states=vs,
        safety_gates=gates,
        tracking=trk,
        tracking_error_mm=round(float(shift_m) * 1000.0, 4) if shift_m is not None else None,
        worst_link_fk_error_mm=max_tracking_error_mm,
        nopeek_enforced=True,
        read_only_forensics=True,
    )


evaluate_a2_rules = evaluate_a1_rules


def _box_protrusion_into_voxel_mm(world: dict, obj_name: str, cid: int) -> dict:
    """Compute geometric protrusion depth (mm) of offending box B into 5 cm voxel cid."""
    boxes = [b for b in world['boxes'] if b['name'] == obj_name]
    vc = CENTERS[int(cid)]
    vmin, vmax = vc - 0.025, vc + 0.025
    best_depth = 0.0
    best_ext = [0.0, 0.0, 0.0]
    center_inside = False
    for b in boxes:
        bc = np.asarray(b['center'], dtype=np.float64)
        bh = np.asarray(b['size'], dtype=np.float64) / 2.0
        bmin, bmax = bc - bh, bc + bh
        ov = np.maximum(0.0, np.minimum(bmax, vmax) - np.maximum(bmin, vmin))
        if np.all(ov > 0.0):
            depth = float(np.min(ov)) * 1000.0
            if depth >= best_depth:
                best_depth = depth
                best_ext = [round(float(x) * 1000.0, 3) for x in ov]
                center_inside = bool(np.all((vc >= bmin) & (vc <= bmax)))
    return dict(
        cid=int(cid),
        ijk=[int(x) for x in np.unravel_index(int(cid), (38, 38, 23))],
        protrusion_depth_mm=round(best_depth, 3),
        overlap_extents_mm=best_ext,
        voxel_center_inside_box=center_inside,
    )


def _evaluate_pre50ms_tracking(
    sources: dict,
    t_all: np.ndarray,
    q_all: np.ndarray,
    first_c_ns: int,
    geom,
    world: dict,
    j_obj: int,
) -> dict:
    """Amendment A3 Cond 3: linearly interpolated tracking error over [first_c_ns - 50 ms, first_c_ns]."""
    ref_text = _read_csv_text(sources, 'low_level_reference_state.csv')
    ref_rows = []
    for row in csv.DictReader(io.StringIO(ref_text)):
        st_str = row.get('field.header.stamp')
        if not st_str:
            continue
        ref_rows.append((int(st_str), [float(row[f'field.position{j}']) for j in range(7)]))
    ref_rows.sort(key=lambda x: x[0])
    if not ref_rows:
        return dict(reference_available=False, reason='empty_reference_csv')
    ref_stamps = np.array([r[0] for r in ref_rows], dtype=np.int64)
    ref_qs = np.array([r[1] for r in ref_rows], dtype=np.float64)

    fk_model = PureNumpyUrdfFk(FROZEN_URDF)
    timeline = []
    max_shift_m = 0.0
    max_fk_m = 0.0
    cmd_ref_at_contact_m = None
    interp_fk_at_contact_m = None

    for dt_ms in range(50, -1, -5):
        tns = int(first_c_ns) - dt_ms * 1_000_000
        k = int(np.argmin(np.abs(t_all - tns)))
        tk = int(t_all[k])
        if abs(tk - tns) > 5_000_000:
            return dict(reference_available=False, reason=f'missing_physics_sample_at_T-{dt_ms}ms')
        rix = int(np.searchsorted(ref_stamps, tk, 'right') - 1)
        if rix < 0 or (tk - int(ref_stamps[rix])) > REF_MAX_AGE_NS:
            return dict(reference_available=False, reason=f'stale_reference_at_T-{dt_ms}ms')
        if rix + 1 < len(ref_stamps) and ref_stamps[rix + 1] > ref_stamps[rix] and (ref_stamps[rix + 1] - ref_stamps[rix]) <= REF_MAX_AGE_NS:
            alpha = (tk - ref_stamps[rix]) / float(ref_stamps[rix + 1] - ref_stamps[rix])
            q_ref = (1.0 - alpha) * ref_qs[rix] + alpha * ref_qs[rix + 1]
        else:
            q_ref = ref_qs[rix]
        q_act = np.ascontiguousarray(q_all[k:k + 1], dtype=np.float64)
        _, va, _ = geom.distances(q_act, world)
        _, vr, _ = geom.distances(q_ref[None, :], world)
        act_d = float(va[0, j_obj])
        ref_d = float(vr[0, j_obj])
        shift_m = max(0.0, ref_d - act_d)
        wfk_m, wlk, _ = fk_model.max_link_displacement_upper(MOVING_LINKS, q_ref, q_act[0])
        if shift_m > max_shift_m:
            max_shift_m = shift_m
        if wfk_m > max_fk_m:
            max_fk_m = wfk_m
        if dt_ms == 0:
            cmd_ref_at_contact_m = ref_d
            interp_fk_at_contact_m = wfk_m
        timeline.append(
            dict(
                dt_ms=-dt_ms,
                sim_s=round(tk / 1e9, 4),
                act_min_mm=round(act_d * 1000.0, 4),
                ref_min_mm=round(ref_d * 1000.0, 4),
                clearance_shift_mm=round(shift_m * 1000.0, 4),
                interp_fk_mm=round(wfk_m * 1000.0, 4),
                worst_link=wlk,
            )
        )

    return dict(
        reference_available=True,
        samples_checked=len(timeline),
        max_pre50ms_clearance_shift_m=max_shift_m,
        max_pre50ms_clearance_shift_mm=round(max_shift_m * 1000.0, 4),
        cmd_ref_real_min_at_contact_m=cmd_ref_at_contact_m,
        cmd_ref_real_min_at_contact_mm=round(float(cmd_ref_at_contact_m) * 1000.0, 4) if cmd_ref_at_contact_m is not None else None,
        interp_fk_at_contact_m=interp_fk_at_contact_m,
        interp_fk_at_contact_mm=round(float(interp_fk_at_contact_m) * 1000.0, 4) if interp_fk_at_contact_m is not None else None,
        max_pre50ms_interp_fk_mm=round(max_fk_m * 1000.0, 4),
        timeline=timeline,
    )


def evaluate_a3_contact_rules(evidence: dict) -> dict:
    """Pure deterministic Amendment A5 contact triage (MAP_RULE_FREE / Q_CONTACT vs OTHER; tracking recorded only)."""
    failed = []
    obj_name = str(evidence.get('object') or '')
    vs = evidence.get('object_voxel_states') or {}
    lvs = evidence.get('local_close_voxel_states') or {}
    protrusion = evidence.get('protrusion') or {}
    closest_states = list(lvs.get('closest_voxel_states') or [])
    map_valid = bool(vs.get('map_valid')) and bool(lvs.get('map_valid'))
    prot_mm = float(protrusion.get('protrusion_depth_mm') or 0.0)
    l_occ = int(lvs.get('occupied_voxels') or 0)
    l_free = int(lvs.get('free_voxels') or 0)

    # Contact triage checks the actual contact-point voxels (closest_voxel_states, per A3/A5),
    # not non-contact neighboring voxels (e.g., an OCCUPIED box-interior voxel above a FREE bottom-protrusion voxel).
    has_occ = 'OCCUPIED' in closest_states
    has_free = 'FREE' in closest_states
    has_unk = 'UNKNOWN' in closest_states

    cond1_free = (
        map_valid
        and obj_name != 'physical_ground'
        and len(closest_states) > 0
        and (not has_occ)
        and has_free
    )
    cond1_q_contact = (
        map_valid
        and obj_name != 'physical_ground'
        and len(closest_states) > 0
        and (not has_occ)
        and (not has_free)
        and has_unk
    )
    cond1_ok = cond1_free or cond1_q_contact
    other_category = None
    if not cond1_ok:
        if has_occ:
            other_category = 'contact_voxel_occupied'
            failed.append(f'cond1_contact_voxel_occupied(obj={obj_name},closest={closest_states})')
        else:
            other_category = 'contact_voxel_invalid_or_ground'
            failed.append(f'cond1_contact_voxel_invalid(map_valid={map_valid},obj={obj_name},closest={closest_states})')

    gates = evidence.get('safety_gates') or {}
    unk_min_m = gates.get('unknown_min_m')
    unk_inst_m = gates.get('unknown_min_at_instant_m')
    p2_active = bool(gates.get('p2_active'))
    unk_min_ok = (
        unk_min_m is not None
        and math.isfinite(float(unk_min_m))
        and float(unk_min_m) >= UNKNOWN_MIN_THRESHOLD_M
        and (unk_inst_m is None or (math.isfinite(float(unk_inst_m)) and float(unk_inst_m) >= UNKNOWN_MIN_THRESHOLD_M))
    )
    final_gcdf_ok = bool(gates.get('final_gcdf_safe'))
    cand_vbc_ok = bool(gates.get('candidate_vbc_pass'))
    exec_vbc_ok = bool(gates.get('execution_vbc_pass'))
    p2_ok = (not p2_active) or bool(gates.get('p2_occ_metric_qp_pass'))
    cond2_ok = unk_min_ok and final_gcdf_ok and cand_vbc_ok and exec_vbc_ok and p2_ok
    if not unk_min_ok:
        failed.append(f'cond2_unknown_min_below_5mm(whole={unk_min_m},instant={unk_inst_m})')
    if not final_gcdf_ok:
        failed.append('cond2_final_gcdf_failed_or_missing')
    if not cand_vbc_ok:
        failed.append('cond2_candidate_vbc_20mm_failed_or_missing')
    if not exec_vbc_ok:
        failed.append('cond2_execution_vbc_10mm_failed_or_missing')
    if not p2_ok:
        failed.append('cond2_p2_occ_metric_qp_failed_or_missing')
    if not cond2_ok and other_category is None:
        other_category = 'safety_gate_failed'

    # Amendment A5: pre-50ms tracking error <= 2 mm removed as classification gate; recorded & tagged only.
    trk = evidence.get('pre50ms_tracking') or {}
    ref_ok = bool(trk.get('reference_available'))
    max_shift_m = trk.get('max_pre50ms_clearance_shift_m')
    cmd_at_c_m = trk.get('cmd_ref_real_min_at_contact_m')
    ref_real_min_mm = (
        round(float(cmd_at_c_m) * 1000.0, 4)
        if (ref_ok and cmd_at_c_m is not None and math.isfinite(float(cmd_at_c_m)))
        else trk.get('cmd_ref_real_min_at_contact_mm')
    )
    actual_real_min_mm = round(float(evidence['real_object_min_m']) * 1000.0, 4) if evidence.get('real_object_min_m') is not None else None
    max_trk_mm = trk.get('max_pre50ms_interp_fk_mm')
    if max_trk_mm is None:
        max_trk_mm = trk.get('interp_fk_at_contact_mm')
    shift_ok = ref_ok and max_shift_m is not None and math.isfinite(float(max_shift_m)) and float(max_shift_m) <= TRACKING_ERROR_MAX_M + 1e-9
    cmd_ok = ref_ok and cmd_at_c_m is not None and math.isfinite(float(cmd_at_c_m)) and float(cmd_at_c_m) <= TRACKING_ERROR_MAX_M + 1e-9
    cond3_info = shift_ok and cmd_ok
    if ref_real_min_mm is not None:
        source_tag = '参考级' if float(ref_real_min_mm) < 5.0 else '跟踪级'
        source_tag_en = 'reference_level' if float(ref_real_min_mm) < 5.0 else 'tracking_level'
    else:
        source_tag = '未知'
        source_tag_en = 'unknown'

    if cond1_ok and cond2_ok:
        if cond1_free:
            classification = 'MAP_RULE_FREE'
            category = 'map_rule_free'
            reason = 'all_a5_free_contact_conditions_satisfied'
        else:
            classification = 'Q_CONTACT'
            category = 'q_contact'
            reason = 'all_a5_q_contact_conditions_satisfied'
    else:
        classification = 'OTHER'
        category = other_category or 'other'
        reason = '; '.join(failed)

    is_mrf = classification == 'MAP_RULE_FREE'
    is_qc = classification == 'Q_CONTACT'
    return dict(
        amendment='A5',
        mode='contact_triage',
        classification=classification,
        category=category,
        is_map_rule_free=is_mrf,
        is_q_contact=is_qc,
        is_continuable_contact=(is_mrf or is_qc),
        all_gates_passed=cond2_ok,
        conditions=dict(
            cond1_contact_voxel_no_occupied=cond1_ok,
            cond1_contact_voxel_free=cond1_free,
            cond1_contact_voxel_unknown=cond1_q_contact,
            cond2_all_safety_gates_passed=cond2_ok,
            cond3_pre50ms_tracking_le_2mm_info=cond3_info,
            cond3_tracking_gate_removed_a5=True,
        ),
        failed_conditions=failed,
        reason=reason,
        tag=evidence.get('tag'),
        first_contact_ns=evidence.get('first_contact_ns'),
        last_contact_ns=evidence.get('last_contact_ns'),
        contact_frames=evidence.get('contact_frames'),
        contact_duration_s=evidence.get('contact_duration_s'),
        link=evidence.get('link'),
        object=obj_name,
        real_object_min_mm=actual_real_min_mm,
        ref_real_min_mm=ref_real_min_mm,
        actual_real_min_mm=actual_real_min_mm,
        max_tracking_error_mm=max_trk_mm,
        source_tag=source_tag,
        source_tag_en=source_tag_en,
        protrusion=protrusion,
        protrusion_depth_mm=round(prot_mm, 3),
        local_close_voxel_states=lvs,
        object_voxel_states=vs,
        safety_gates=gates,
        pre50ms_tracking=trk,
        max_pre50ms_clearance_shift_mm=trk.get('max_pre50ms_clearance_shift_mm'),
        cmd_ref_real_min_at_contact_mm=ref_real_min_mm,
        interp_fk_at_contact_mm=trk.get('interp_fk_at_contact_mm'),
        nopeek_enforced=True,
        read_only_forensics=True,
    )


def classify_contact(
    tag: str,
    window_dir: Path,
    runtime_dir: Path = None,
    scene_world_path: Path = None,
    *,
    unknown_min_m=None,
    log_access: bool = True,
    testlog_path: Path = TESTLOG_PATH,
    return_map_snapshot: bool = False,
) -> dict:
    """Run full read-only, NOPEEK Amendment A3 contact forensics on a contacts > 0 window."""
    window_dir = Path(window_dir)
    try:
        if scene_world_path is None:
            wo = read(window_dir / 'world_observer.json')
            scene_world_path = Path(wo['source_world'])
        else:
            scene_world_path = Path(scene_world_path)
        world = parse_world_file(scene_world_path)
        if log_access:
            log_test_access(
                'a1_safety_forensics39',
                scene_world_path,
                f'a3_contact_forensics_world_read:{tag}',
                file_sha256=world['sha256'],
                log_path=testlog_path,
            )

        sources = _resolve_raw_sources(tag, window_dir, runtime_dir=runtime_dir)
        timing_path = window_dir.parent / 'timing' / tag / 'task_clock.json'
        clock = read(timing_path)
        arm_ns = int(clock['arm_clock_ns'])
        cutoff_ns = int(clock.get('cutoff_ros_ns') or (arm_ns + 60_000_000_000))

        physics = np.memmap(window_dir / 'physics.bin', mode='r', dtype=PHYSICS)
        armed_phy = physics[(physics['ns'] >= arm_ns) & (physics['ns'] <= cutoff_ns)]
        c_idx = np.flatnonzero(armed_phy['contacts'])
        if len(c_idx) == 0:
            raise RuntimeError(f'classify_contact called on {tag} with 0 armed contact frames')
        first_c_ns = int(armed_phy['ns'][c_idx[0]])
        last_c_ns = int(armed_phy['ns'][c_idx[-1]])
        contact_frames = int(len(c_idx))
        contact_duration_s = round((last_c_ns - first_c_ns) / 1e9, 4)

        t_all = np.repeat(physics['ns'], 2)
        t_all[::2] -= 1_000_000
        q_all = np.ascontiguousarray(physics['states'].reshape(-1, 14)[:, :7])
        k_fc = int(np.argmin(np.abs(t_all - first_c_ns)))
        q_fc = np.ascontiguousarray(q_all[k_fc:k_fc + 1], dtype=np.float64)

        geom = _get_fcl_geometry()
        objs, v0, w0 = geom.distances(q_fc, world)
        j_obj = int(np.argmin(v0[0]))
        obj_name = objs[j_obj]
        witness_link = geom.links[int(w0[0, j_obj])]
        actual_min_m = float(v0[0, j_obj])

        # Causal online map at first_c_ns
        grids, grid_source = _load_native_grids_from_sources(sources)
        if not grids:
            raise RuntimeError('Empty native grid stream in geometry_observations.bag')
        stamps = np.array([g[0] for g in grids], dtype=np.int64)
        gix = int(np.searchsorted(stamps, first_c_ns, 'right') - 1)
        if gix < 0:
            raise RuntimeError(f'No causal map published at or before first_c_ns={first_c_ns}')
        map_stamp_ns = int(stamps[gix])
        map_age_ns = int(first_c_ns - map_stamp_ns)
        state = np.asarray(grids[gix][2], dtype=np.uint8)
        map_valid = (
            state.shape == (33212,)
            and bool(np.all((state == 0) | (state == 1) | (state == 2)))
            and (0 <= map_age_ns <= MAP_MAX_AGE_NS)
        )
        obj_cells = [x for x in intersections(world) if x['name'] == obj_name]
        cell_ids = np.array(sorted({int(x['cell']) for x in obj_cells}), dtype=int)
        vals = state[cell_ids] if (map_valid and len(cell_ids) > 0) else np.array([], dtype=np.uint8)
        voxel_states = dict(
            map_valid=map_valid,
            map_source=grid_source,
            map_stamp_ns=map_stamp_ns,
            map_age_ms=round(map_age_ns / 1e6, 3),
            map_version=int(grids[gix][3]),
            total_voxels=int(len(cell_ids)),
            unknown_voxels=int(np.count_nonzero(vals == 0)),
            free_voxels=int(np.count_nonzero(vals == 1)),
            occupied_voxels=int(np.count_nonzero(vals == 2)),
        )
        local_voxel_states = _compute_local_close_voxels(
            geom, q_fc, world, obj_name, state, actual_min_m, map_valid=map_valid, threshold_m=REAL_OBJECT_MIN_THRESHOLD_M
        )
        protrusion = (
            _box_protrusion_into_voxel_mm(world, obj_name, local_voxel_states['closest_cids'][0])
            if (local_voxel_states.get('closest_cids') and obj_name != 'physical_ground')
            else dict(protrusion_depth_mm=0.0)
        )

        # Safety gates at first_c_ns (same exact checks as classify)
        whole_unk_min_m, inst_unk_min_m, unk_source = _compute_unknown_min_m(
            window_dir, grids, arm_ns, cutoff_ns, q_fc, state, passed_unknown_min_m=unknown_min_m
        )
        adm_rows = _csv_rows_with_text(_read_csv_text(sources, 'candidate_admission_status.csv'))
        active_commit = None
        stages_by_seq = {}
        for ts, txt in adm_rows:
            kv = _parse_kv(txt)
            seq = kv.get('sequence')
            stage = kv.get('admission_stage')
            if seq is not None and stage is not None:
                stages_by_seq.setdefault(seq, set()).add(stage)
            if stage == 'terminal' and kv.get('committed') == '1':
                exec_ns = int(kv.get('execution_stamp_ns') or ts)
                if exec_ns <= first_c_ns:
                    active_commit = dict(
                        terminal_ts_ns=ts,
                        sequence=seq,
                        result=kv.get('result'),
                        committed=int(kv.get('committed')),
                        safety_gate=kv.get('safety_gate'),
                        execution_stamp_ns=exec_ns,
                        raw_candidate_stamp_ns=int(kv['raw_candidate_stamp_ns']) if 'raw_candidate_stamp_ns' in kv else None,
                        audited_trajectory_stamp_ns=int(kv['audited_trajectory_stamp_ns']) if 'audited_trajectory_stamp_ns' in kv else None,
                        committed_duration_s=float(kv['committed_duration_s']) if 'committed_duration_s' in kv else None,
                        stages=sorted(stages_by_seq.get(seq, ())),
                    )

        final_gcdf_risk_rows = _csv_rows_with_text(_read_csv_text(sources, 'final_gcdf_risk_summary.csv'))
        commit_rows = _csv_rows_with_text(_read_csv_text(sources, 'commit_summary.csv'))
        final_gcdf_safe = False
        if active_commit is not None:
            exec_ns = active_commit['execution_stamp_ns']
            has_gcdf_and_vbc_stage = ('gcdf' in active_commit['stages'] and 'vbc' in active_commit['stages'])
            commit_verified_safe = any(
                abs(ts - exec_ns) <= 200_000_000 and 'source=candidate_verified_safe_committed' in txt
                for ts, txt in commit_rows
            )
            risk_at_commit = any(
                (active_commit['raw_candidate_stamp_ns'] or exec_ns) - 50_000_000 <= ts <= first_c_ns
                and ('unsafe' in txt.lower() or 'violation=1' in txt.lower())
                for ts, txt in final_gcdf_risk_rows
            )
            final_gcdf_safe = bool(
                active_commit['result'] == 'safe'
                and active_commit['committed'] == 1
                and has_gcdf_and_vbc_stage
                and commit_verified_safe
                and (not risk_at_commit)
            )

        cand_vbc_rows = _csv_rows_with_text(_read_csv_text(sources, 'candidate_vbc_summary.csv'))
        cand_vbc_matches = []
        cand_vbc_prior_rejected = 0
        if active_commit is not None:
            seq_tok = f"context_request_sequence={active_commit['sequence']}"
            aud_ns = active_commit.get('audited_trajectory_stamp_ns')
            aud_tok_json = f'trajectory_stamp_ns:"{aud_ns}"' if aud_ns else None
            aud_tok_kv = f'trajectory_stamp_ns={aud_ns}' if aud_ns else None
            for ts, txt in cand_vbc_rows:
                if ts > first_c_ns + 50_000_000:
                    continue
                if aud_ns is not None:
                    if (aud_tok_json in txt) or (aud_tok_kv in txt):
                        kv = _parse_kv(txt)
                        cand_vbc_matches.append(dict(ts_ns=ts, success=int(kv.get('success', -1)), has_violation=int(kv.get('has_violation', -1)), violation_count=int(kv.get('violation_count', -1))))
                    elif seq_tok in txt:
                        kv = _parse_kv(txt)
                        if int(kv.get('has_violation', 0)) != 0:
                            cand_vbc_prior_rejected += 1
                elif seq_tok in txt:
                    kv = _parse_kv(txt)
                    cand_vbc_matches.append(dict(ts_ns=ts, success=int(kv.get('success', -1)), has_violation=int(kv.get('has_violation', -1)), violation_count=int(kv.get('violation_count', -1))))
        candidate_vbc_pass = bool(
            cand_vbc_matches
            and all(m['success'] == 1 and m['has_violation'] == 0 and m['violation_count'] == 0 for m in cand_vbc_matches)
        )

        exec_vbc_rows = _csv_rows_with_text(_read_csv_text(sources, 'execution_vbc_summary.csv'))
        exec_stop_rows = _csv_rows_with_text(_read_csv_text(sources, 'execution_vbc_stop_request.csv'))
        exec_window_start = active_commit['execution_stamp_ns'] if active_commit is not None else max(arm_ns, first_c_ns - 1_000_000_000)
        exec_in_window = []
        exec_violations = 0
        latest_exec_ts = None
        for ts, txt in exec_vbc_rows:
            if exec_window_start <= ts <= first_c_ns:
                kv = _parse_kv(txt)
                if not (kv.get('success') == '1' and kv.get('has_violation') == '0'):
                    exec_violations += 1
                exec_in_window.append(ts)
                latest_exec_ts = ts
        exec_stops_in_window = [ts for ts, _ in exec_stop_rows if exec_window_start <= ts <= first_c_ns]
        execution_vbc_pass = bool(
            exec_in_window
            and latest_exec_ts is not None
            and (first_c_ns - latest_exec_ts) <= 500_000_000
            and exec_violations == 0
            and len(exec_stops_in_window) == 0
        )

        ec = read(window_dir / 'effective_controls.json')
        p2_active = (str(ec.get('CARE_P2_OCCUPIED_METRIC_QP', 'false')).lower() == 'true')
        p2_detail = None
        p2_pass = True
        if p2_active:
            p2_entries = _scan_p2_occ_metric_qp(sources)
            target_s = (
                active_commit['raw_candidate_stamp_ns'] / 1e9
                if (active_commit is not None and active_commit.get('raw_candidate_stamp_ns') is not None)
                else first_c_ns / 1e9
            )
            eligible_p2 = [e for e in p2_entries if e['sim_s'] <= target_s + 0.005]
            if eligible_p2:
                last_p2 = eligible_p2[-1]
                age_s = target_s - last_p2['sim_s']
                p2_pass = bool(age_s <= P2_SOLVE_MAX_LOOKBACK_S and last_p2['nl_ok'] == 1 and last_p2['lip_ok'] == 1)
                p2_detail = dict(last_p2, target_sim_s=round(target_s, 6), age_s=round(age_s, 6))
            else:
                p2_pass = False
                p2_detail = dict(target_sim_s=round(target_s, 6), found=False)

        safety_gates = dict(
            contacts=contact_frames,
            unknown_min_m=whole_unk_min_m,
            unknown_min_mm=round(whole_unk_min_m * 1000.0, 4),
            unknown_min_at_instant_m=inst_unk_min_m,
            unknown_min_at_instant_mm=round(inst_unk_min_m * 1000.0, 4),
            unknown_min_source=unk_source,
            active_commit=active_commit,
            final_gcdf_safe=final_gcdf_safe,
            candidate_vbc_pass=candidate_vbc_pass,
            candidate_vbc_matches=len(cand_vbc_matches),
            candidate_vbc_seq_prior_rejected=cand_vbc_prior_rejected,
            execution_vbc_pass=execution_vbc_pass,
            execution_vbc_rows_checked=len(exec_in_window),
            execution_vbc_violations=exec_violations,
            execution_vbc_stop_requests=len(exec_stops_in_window),
            p2_active=p2_active,
            p2_occ_metric_qp_pass=p2_pass,
            p2_occ_metric_qp_detail=p2_detail,
        )

        pre50ms_tracking = _evaluate_pre50ms_tracking(sources, t_all, q_all, first_c_ns, geom, world, j_obj)

        evidence = dict(
            tag=tag,
            first_contact_ns=first_c_ns,
            last_contact_ns=last_c_ns,
            contact_frames=contact_frames,
            contact_duration_s=contact_duration_s,
            link=witness_link,
            object=obj_name,
            real_object_min_m=actual_min_m,
            protrusion=protrusion,
            local_close_voxel_states=local_voxel_states,
            object_voxel_states=voxel_states,
            safety_gates=safety_gates,
            pre50ms_tracking=pre50ms_tracking,
        )
        verdict = evaluate_a3_contact_rules(evidence)
        verdict['evaluated_wall_ns'] = time.time_ns()
        verdict['evaluated_beijing'] = beijing_now()
        if return_map_snapshot:
            verdict['_map_snapshot'] = dict(
                state=state,
                cell_ids=cell_ids,
                map_stamp_ns=map_stamp_ns,
                instant_ns=first_c_ns,
            )
        return verdict
    except Exception as exc:
        return dict(
            amendment='A3',
            mode='contact_triage',
            classification='OTHER',
            category='forensics_inconclusive_or_error',
            is_map_rule_free=False,
            all_gates_passed=False,
            conditions=dict(
                cond1_contact_voxel_free=False,
                cond2_all_safety_gates_passed=False,
                cond3_pre50ms_tracking_le_2mm=False,
            ),
            failed_conditions=[f'contact_forensics_error:{type(exc).__name__}:{exc}'],
            reason=f'contact_forensics_error: {type(exc).__name__}: {exc}',
            tag=tag,
            nopeek_enforced=True,
            read_only_forensics=True,
            evaluated_wall_ns=time.time_ns(),
            evaluated_beijing=beijing_now(),
        )


def classify(
    tag: str,
    safety_json,
    window_dir: Path,
    runtime_dir: Path = None,
    scene_world_path: Path = None,
    *,
    contacts=None,
    unknown_min_m=None,
    log_access: bool = True,
    testlog_path: Path = TESTLOG_PATH,
    return_map_snapshot: bool = False,
) -> dict:
    """Run full read-only, NOPEEK Amendment A1 safety forensics on a real_object_min < 5 mm window."""
    window_dir = Path(window_dir)
    safety = read(safety_json) if isinstance(safety_json, (str, Path)) else dict(safety_json)
    instant_ns = int(safety['instant_ns'])
    obj_name = str(safety['object'])
    actual_min_m = float(safety['minimum_m'])
    witness_link = str(safety.get('link') or '')

    try:
        # 0. Resolve and read scene .world (logging via TESTLOG!)
        if scene_world_path is None:
            wo = read(window_dir / 'world_observer.json')
            scene_world_path = Path(wo['source_world'])
        else:
            scene_world_path = Path(scene_world_path)
        expected_wsha = safety.get('world_sha256')
        world = parse_world_file(scene_world_path, expected_sha256=expected_wsha)
        if log_access:
            log_test_access(
                'a1_safety_forensics39',
                scene_world_path,
                f'a1_safety_forensics_world_read:{tag}',
                file_sha256=world['sha256'],
                log_path=testlog_path,
            )

        sources = _resolve_raw_sources(tag, window_dir, runtime_dir=runtime_dir)
        timing_path = window_dir.parent / 'timing' / tag / 'task_clock.json'
        clock = read(timing_path)
        arm_ns = int(clock['arm_clock_ns'])
        cutoff_ns = int(clock.get('cutoff_ros_ns') or (arm_ns + 60_000_000_000))

        # 1. Load physics.bin (contacts + actual joint state at instant_ns)
        physics = np.memmap(window_dir / 'physics.bin', mode='r', dtype=PHYSICS)
        armed_phy = physics[(physics['ns'] >= arm_ns) & (physics['ns'] <= cutoff_ns)]
        phy_contacts = int(np.count_nonzero(armed_phy['contacts']))
        effective_contacts = phy_contacts if contacts is None else max(phy_contacts, int(contacts))

        t_all = np.repeat(physics['ns'], 2)
        t_all[::2] -= 1_000_000
        q_all = np.ascontiguousarray(physics['states'].reshape(-1, 14)[:, :7])
        matches = np.flatnonzero(t_all == instant_ns)
        if len(matches) == 0:
            raise RuntimeError(f'No physics.bin sample found at instant_ns={instant_ns}')

        geom = _get_fcl_geometry()
        objs, vals_act, _ = geom.distances(q_all[matches], world)
        if obj_name not in objs:
            raise RuntimeError(f'Object {obj_name} not present in scene world {scene_world_path}')
        j_obj = objs.index(obj_name)
        best_k = int(np.argmin(vals_act[:, j_obj]))
        q_act = np.ascontiguousarray(q_all[matches[best_k]:matches[best_k] + 1], dtype=np.float64)
        recomputed_actual_min_m = float(vals_act[best_k, j_obj])
        if abs(recomputed_actual_min_m - actual_min_m) > 1e-5:
            raise RuntimeError(f'Recomputed actual_min_m ({recomputed_actual_min_m}) differs from safety_json ({actual_min_m})')

        # 2. Condition 1: Causal online map at <= instant_ns & intersecting 5 cm voxel states
        grids, grid_source = _load_native_grids_from_sources(sources)
        if not grids:
            raise RuntimeError('Empty native grid stream in geometry_observations.bag')
        stamps = np.array([g[0] for g in grids], dtype=np.int64)
        gix = int(np.searchsorted(stamps, instant_ns, 'right') - 1)
        if gix < 0:
            raise RuntimeError(f'No causal map published at or before instant_ns={instant_ns}')
        map_stamp_ns = int(stamps[gix])
        map_age_ns = int(instant_ns - map_stamp_ns)
        state = np.asarray(grids[gix][2], dtype=np.uint8)
        map_valid = (
            state.shape == (33212,)
            and bool(np.all((state == 0) | (state == 1) | (state == 2)))
            and (0 <= map_age_ns <= MAP_MAX_AGE_NS)
        )

        obj_cells = [x for x in intersections(world) if x['name'] == obj_name]
        cell_ids = np.array(sorted({int(x['cell']) for x in obj_cells}), dtype=int)
        vals = state[cell_ids] if (map_valid and len(cell_ids) > 0) else np.array([], dtype=np.uint8)
        voxel_states = dict(
            map_valid=map_valid,
            map_source=grid_source,
            map_stamp_ns=map_stamp_ns,
            map_age_ms=round(map_age_ns / 1e6, 3),
            map_version=int(grids[gix][3]),
            total_voxels=int(len(cell_ids)),
            unknown_voxels=int(np.count_nonzero(vals == 0)),
            free_voxels=int(np.count_nonzero(vals == 1)),
            occupied_voxels=int(np.count_nonzero(vals == 2)),
        )
        local_voxel_states = _compute_local_close_voxels(
            geom,
            q_act,
            world,
            obj_name,
            state,
            actual_min_m,
            map_valid=map_valid,
            threshold_m=REAL_OBJECT_MIN_THRESHOLD_M,
        )

        # 3. Condition 2: Safety gates at active commit/seq covering instant_ns
        whole_unk_min_m, inst_unk_min_m, unk_source = _compute_unknown_min_m(
            window_dir, grids, arm_ns, cutoff_ns, q_act, state, passed_unknown_min_m=unknown_min_m
        )

        # 3a. Active commit covering instant_ns from candidate_admission_status.csv
        adm_rows = _csv_rows_with_text(_read_csv_text(sources, 'candidate_admission_status.csv'))
        active_commit = None
        stages_by_seq = {}
        for ts, txt in adm_rows:
            kv = _parse_kv(txt)
            seq = kv.get('sequence')
            stage = kv.get('admission_stage')
            if seq is not None and stage is not None:
                stages_by_seq.setdefault(seq, set()).add(stage)
            if stage == 'terminal' and kv.get('committed') == '1':
                exec_ns = int(kv.get('execution_stamp_ns') or ts)
                if exec_ns <= instant_ns:
                    active_commit = dict(
                        terminal_ts_ns=ts,
                        sequence=seq,
                        result=kv.get('result'),
                        committed=int(kv.get('committed')),
                        safety_gate=kv.get('safety_gate'),
                        execution_stamp_ns=exec_ns,
                        raw_candidate_stamp_ns=int(kv['raw_candidate_stamp_ns']) if 'raw_candidate_stamp_ns' in kv else None,
                        audited_trajectory_stamp_ns=int(kv['audited_trajectory_stamp_ns']) if 'audited_trajectory_stamp_ns' in kv else None,
                        committed_duration_s=float(kv['committed_duration_s']) if 'committed_duration_s' in kv else None,
                        stages=sorted(stages_by_seq.get(seq, ())),
                    )

        # Check final_gcdf_risk_summary.csv & commit_summary.csv
        final_gcdf_risk_rows = _csv_rows_with_text(_read_csv_text(sources, 'final_gcdf_risk_summary.csv'))
        commit_rows = _csv_rows_with_text(_read_csv_text(sources, 'commit_summary.csv'))
        final_gcdf_safe = False
        if active_commit is not None:
            seq = active_commit['sequence']
            exec_ns = active_commit['execution_stamp_ns']
            has_gcdf_and_vbc_stage = ('gcdf' in active_commit['stages'] and 'vbc' in active_commit['stages'])
            commit_verified_safe = any(
                abs(ts - exec_ns) <= 200_000_000 and 'source=candidate_verified_safe_committed' in txt
                for ts, txt in commit_rows
            )
            risk_at_commit = any(
                (active_commit['raw_candidate_stamp_ns'] or exec_ns) - 50_000_000 <= ts <= instant_ns
                and ('unsafe' in txt.lower() or 'violation=1' in txt.lower())
                for ts, txt in final_gcdf_risk_rows
            )
            final_gcdf_safe = bool(
                active_commit['result'] == 'safe'
                and active_commit['committed'] == 1
                and has_gcdf_and_vbc_stage
                and commit_verified_safe
                and (not risk_at_commit)
            )

        # 3b. candidate_vbc 20 mm pass for active commit (match exact audited_trajectory_stamp_ns when present;
        # a single context_request_sequence may have an earlier untrimmed proposal rejected by VBC before the
        # trimmed trajectory passes VBC and is committed).
        cand_vbc_rows = _csv_rows_with_text(_read_csv_text(sources, 'candidate_vbc_summary.csv'))
        cand_vbc_matches = []
        cand_vbc_prior_rejected = 0
        if active_commit is not None:
            seq_tok = f"context_request_sequence={active_commit['sequence']}"
            aud_ns = active_commit.get('audited_trajectory_stamp_ns')
            aud_tok_json = f'trajectory_stamp_ns:"{aud_ns}"' if aud_ns else None
            aud_tok_kv = f'trajectory_stamp_ns={aud_ns}' if aud_ns else None
            for ts, txt in cand_vbc_rows:
                if ts > instant_ns + 50_000_000:
                    continue
                if aud_ns is not None:
                    is_committed_match = (aud_tok_json in txt) or (aud_tok_kv in txt)
                    if is_committed_match:
                        kv = _parse_kv(txt)
                        cand_vbc_matches.append(
                            dict(
                                ts_ns=ts,
                                success=int(kv.get('success', -1)),
                                has_violation=int(kv.get('has_violation', -1)),
                                violation_count=int(kv.get('violation_count', -1)),
                            )
                        )
                    elif seq_tok in txt:
                        kv = _parse_kv(txt)
                        if int(kv.get('has_violation', 0)) != 0:
                            cand_vbc_prior_rejected += 1
                elif seq_tok in txt:
                    kv = _parse_kv(txt)
                    cand_vbc_matches.append(
                        dict(
                            ts_ns=ts,
                            success=int(kv.get('success', -1)),
                            has_violation=int(kv.get('has_violation', -1)),
                            violation_count=int(kv.get('violation_count', -1)),
                        )
                    )
        candidate_vbc_pass = bool(
            cand_vbc_matches
            and all(m['success'] == 1 and m['has_violation'] == 0 and m['violation_count'] == 0 for m in cand_vbc_matches)
        )

        # 3c. execution_vbc 10 mm pass over [execution_stamp_ns, instant_ns]
        exec_vbc_rows = _csv_rows_with_text(_read_csv_text(sources, 'execution_vbc_summary.csv'))
        exec_stop_rows = _csv_rows_with_text(_read_csv_text(sources, 'execution_vbc_stop_request.csv'))
        exec_window_start = active_commit['execution_stamp_ns'] if active_commit is not None else max(arm_ns, instant_ns - 1_000_000_000)
        exec_in_window = []
        exec_violations = 0
        latest_exec_ts = None
        for ts, txt in exec_vbc_rows:
            if exec_window_start <= ts <= instant_ns:
                kv = _parse_kv(txt)
                ok = (kv.get('success') == '1' and kv.get('has_violation') == '0')
                if not ok:
                    exec_violations += 1
                exec_in_window.append(ts)
                latest_exec_ts = ts
        exec_stops_in_window = [ts for ts, _ in exec_stop_rows if exec_window_start <= ts <= instant_ns]
        execution_vbc_pass = bool(
            exec_in_window
            and latest_exec_ts is not None
            and (instant_ns - latest_exec_ts) <= 500_000_000
            and exec_violations == 0
            and len(exec_stops_in_window) == 0
        )

        # 3d. [P2_OCC_METRIC_QP] nl_ok=1, lip_ok=1 when P2 active
        ec = read(window_dir / 'effective_controls.json')
        p2_active = (str(ec.get('CARE_P2_OCCUPIED_METRIC_QP', 'false')).lower() == 'true')
        p2_detail = None
        p2_pass = True
        if p2_active:
            p2_entries = _scan_p2_occ_metric_qp(sources)
            target_s = (
                active_commit['raw_candidate_stamp_ns'] / 1e9
                if (active_commit is not None and active_commit.get('raw_candidate_stamp_ns') is not None)
                else instant_ns / 1e9
            )
            eligible_p2 = [e for e in p2_entries if e['sim_s'] <= target_s + 0.005]
            if eligible_p2:
                last_p2 = eligible_p2[-1]
                age_s = target_s - last_p2['sim_s']
                p2_pass = bool(age_s <= P2_SOLVE_MAX_LOOKBACK_S and last_p2['nl_ok'] == 1 and last_p2['lip_ok'] == 1)
                p2_detail = dict(last_p2, target_sim_s=round(target_s, 6), age_s=round(age_s, 6))
            else:
                p2_pass = False
                p2_detail = dict(target_sim_s=round(target_s, 6), found=False)

        safety_gates = dict(
            contacts=effective_contacts,
            unknown_min_m=whole_unk_min_m,
            unknown_min_mm=round(whole_unk_min_m * 1000.0, 4),
            unknown_min_at_instant_m=inst_unk_min_m,
            unknown_min_at_instant_mm=round(inst_unk_min_m * 1000.0, 4),
            unknown_min_source=unk_source,
            active_commit=active_commit,
            final_gcdf_safe=final_gcdf_safe,
            candidate_vbc_pass=candidate_vbc_pass,
            candidate_vbc_matches=len(cand_vbc_matches),
            candidate_vbc_seq_prior_rejected=cand_vbc_prior_rejected,
            execution_vbc_pass=execution_vbc_pass,
            execution_vbc_rows_checked=len(exec_in_window),
            execution_vbc_violations=exec_violations,
            execution_vbc_stop_requests=len(exec_stops_in_window),
            p2_active=p2_active,
            p2_occ_metric_qp_pass=p2_pass,
            p2_occ_metric_qp_detail=p2_detail,
        )

        # 4. Condition 3: Controller tracking error <= 2.0 mm at instant_ns
        ref_text = _read_csv_text(sources, 'low_level_reference_state.csv')
        ref_rows = []
        for row in csv.DictReader(io.StringIO(ref_text)):
            st_str = row.get('field.header.stamp')
            if not st_str:
                continue
            ref_rows.append((int(st_str), [float(row[f'field.position{j}']) for j in range(7)]))
        ref_rows.sort(key=lambda x: x[0])
        if not ref_rows:
            tracking = dict(reference_available=False, reason='empty_reference_csv')
        else:
            ref_stamps = np.array([r[0] for r in ref_rows], dtype=np.int64)
            rix = int(np.searchsorted(ref_stamps, instant_ns, 'right') - 1)
            if rix < 0 or (instant_ns - int(ref_stamps[rix])) > REF_MAX_AGE_NS:
                tracking = dict(
                    reference_available=False,
                    reason='no_fresh_reference_before_instant',
                    ref_age_ms=round((instant_ns - int(ref_stamps[rix])) / 1e6, 3) if rix >= 0 else None,
                )
            else:
                q_ref = np.array([ref_rows[rix][1]], dtype=np.float64)
                _, vals_ref, _ = geom.distances(q_ref, world)
                cmd_ref_min_m = float(vals_ref[0, j_obj])
                clearance_shift_m = max(0.0, cmd_ref_min_m - actual_min_m)

                fk_model = PureNumpyUrdfFk(FROZEN_URDF)
                worst_fk_m, worst_fk_link, per_link_fk_mm = fk_model.max_link_displacement_upper(
                    MOVING_LINKS, q_ref[0], q_act[0]
                )

                tracking = dict(
                    reference_available=True,
                    reference_stamp_ns=int(ref_stamps[rix]),
                    reference_age_ms=round((instant_ns - int(ref_stamps[rix])) / 1e6, 3),
                    actual_real_min_m=actual_min_m,
                    actual_real_min_mm=round(actual_min_m * 1000.0, 4),
                    cmd_ref_real_min_m=cmd_ref_min_m,
                    cmd_ref_real_min_mm=round(cmd_ref_min_m * 1000.0, 4),
                    clearance_shift_m=clearance_shift_m,
                    clearance_shift_mm=round(clearance_shift_m * 1000.0, 4),
                    max_joint_err_rad=round(float(np.max(np.abs(q_ref - q_act))), 6),
                    worst_link_fk_error_m=worst_fk_m,
                    worst_link_fk_error_mm=round(worst_fk_m * 1000.0, 4),
                    worst_link_fk_link=worst_fk_link,
                    per_link_fk_upper_mm=per_link_fk_mm,
                )

        evidence = dict(
            tag=tag,
            instant_ns=instant_ns,
            link=witness_link,
            object=obj_name,
            real_object_min_m=actual_min_m,
            world_path=str(scene_world_path),
            world_sha256=world['sha256'],
            local_close_voxel_states=local_voxel_states,
            object_voxel_states=voxel_states,
            safety_gates=safety_gates,
            tracking=tracking,
        )
        verdict = evaluate_a1_rules(evidence)
        verdict['evaluated_wall_ns'] = time.time_ns()
        verdict['evaluated_beijing'] = beijing_now()
        if return_map_snapshot:
            verdict['_map_snapshot'] = dict(
                state=state,
                cell_ids=cell_ids,
                map_stamp_ns=map_stamp_ns,
                instant_ns=instant_ns,
            )
        return verdict
    except Exception as exc:
        return dict(
            amendment='A2',
            classification='OTHER',
            other_category='forensics_inconclusive_or_error',
            is_q_class=False,
            all_gates_passed=False,
            conditions=dict(
                cond1_local_close_voxels_unknown=False,
                cond1_all_object_voxels_unknown=False,
                cond2_all_safety_gates_passed=False,
                cond3_tracking_error_le_2mm=False,
            ),
            failed_conditions=[f'forensics_inconclusive_or_error:{type(exc).__name__}:{exc}'],
            reason=f'forensics_inconclusive_or_error: {type(exc).__name__}: {exc}',
            tag=tag,
            instant_ns=instant_ns,
            link=witness_link,
            object=obj_name,
            real_object_min_m=actual_min_m,
            real_object_min_mm=round(actual_min_m * 1000.0, 4),
            local_close_voxel_states=None,
            object_voxel_states=None,
            safety_gates=None,
            tracking=None,
            tracking_error_mm=None,
            worst_link_fk_error_mm=None,
            nopeek_enforced=True,
            read_only_forensics=True,
            evaluated_wall_ns=time.time_ns(),
            evaluated_beijing=beijing_now(),
        )


def evaluate_a4_overshoot_rules(evidence: dict) -> dict:
    """Pure deterministic Amendment A4 brake-overshoot triage (BRAKE_OVERSHOOT vs OTHER)."""
    failed = []
    unk_min_m = evidence.get('unknown_min_m')
    ref_pre_m = evidence.get('ref_unknown_min_pre_brake_m')
    cand_vbc_ok = bool(evidence.get('candidate_vbc_pass'))
    contacts = evidence.get('contacts')
    real_min_m = evidence.get('real_object_min_m')

    c1 = unk_min_m is not None and math.isfinite(float(unk_min_m)) and float(unk_min_m) < UNKNOWN_MIN_THRESHOLD_M
    c2 = cand_vbc_ok and ref_pre_m is not None and math.isfinite(float(ref_pre_m)) and float(ref_pre_m) >= 0.020 - 1e-6
    c3 = contacts is not None and int(contacts) == 0
    c4 = real_min_m is not None and math.isfinite(float(real_min_m)) and float(real_min_m) >= REAL_OBJECT_MIN_THRESHOLD_M

    if not c1:
        failed.append(f'cond1_unknown_min_not_below_5mm({unk_min_m})')
    if not c2:
        failed.append(f'cond2_ref_unknown_below_20mm_or_cand_vbc_fail(cand_vbc={cand_vbc_ok},ref_pre_m={ref_pre_m})')
    if not c3:
        failed.append(f'cond3_contacts_nonzero({contacts})')
    if not c4:
        failed.append(f'cond4_real_object_min_below_5mm({real_min_m})')

    is_bo = c1 and c2 and c3 and c4
    return dict(
        amendment='A4',
        mode='overshoot_triage',
        classification='BRAKE_OVERSHOOT' if is_bo else 'OTHER',
        category='brake_overshoot' if is_bo else 'other',
        is_brake_overshoot=is_bo,
        conditions=dict(
            cond1_unknown_below_5mm=c1,
            cond2_ref_unknown_ge_20mm=c2,
            cond3_contacts_zero=c3,
            cond4_real_object_ge_5mm=c4,
        ),
        failed_conditions=failed,
        reason='all_a4_brake_overshoot_conditions_satisfied' if is_bo else '; '.join(failed),
        tag=evidence.get('tag'),
        event_sim_ns=evidence.get('event_sim_ns'),
        unknown_min_m=unk_min_m,
        unknown_min_mm=round(float(unk_min_m) * 1000.0, 4) if unk_min_m is not None else None,
        ref_unknown_min_pre_brake_m=ref_pre_m,
        ref_unknown_min_pre_brake_mm=round(float(ref_pre_m) * 1000.0, 4) if ref_pre_m is not None else None,
        candidate_vbc_pass=cand_vbc_ok,
        contacts=contacts,
        real_object_min_m=real_min_m,
        real_object_min_mm=round(float(real_min_m) * 1000.0, 4) if real_min_m is not None else None,
        worst_link=evidence.get('worst_link'),
        worst_cell=evidence.get('worst_cell'),
        max_pre_brake_fk_err_mm=evidence.get('max_pre_brake_fk_err_mm'),
        first_exec_vbc_viol_ns=evidence.get('first_exec_vbc_viol_ns'),
        nopeek_enforced=True,
        read_only_forensics=True,
    )


def classify_overshoot(
    tag: str,
    safety_json,
    window_dir: Path,
    runtime_dir: Path = None,
    *,
    contacts=None,
    unknown_min_m=None,
    event_sim_ns=None,
) -> dict:
    """Run read-only, NOPEEK Amendment A4 brake-overshoot triage on an unknown_min < 5 mm window."""
    window_dir = Path(window_dir)
    try:
        safety = read(safety_json) if isinstance(safety_json, (str, Path)) else dict(safety_json)
        real_min_m = float(safety['minimum_m'])
        sources = _resolve_raw_sources(tag, window_dir, runtime_dir=runtime_dir)
        clock = read(window_dir.parent / 'timing' / tag / 'task_clock.json')
        arm_ns = int(clock['arm_clock_ns'])
        physics = np.memmap(window_dir / 'physics.bin', mode='r', dtype=PHYSICS)
        armed_phy = physics[(physics['ns'] >= arm_ns) & (physics['ns'] <= arm_ns + 60_000_000_000)]
        cutoff_ns = int(armed_phy['ns'][-1]) if len(armed_phy) else (arm_ns + 60_000_000_000)
        phy_contacts = int(np.count_nonzero(armed_phy['contacts']))
        effective_contacts = phy_contacts if contacts is None else max(phy_contacts, int(contacts))

        grids, _ = _load_native_grids_from_sources(sources)
        stamps = np.array([g[0] for g in grids], dtype=np.int64)

        t_all = np.repeat(armed_phy['ns'], 2)
        t_all[::2] -= 1_000_000
        q_all = np.ascontiguousarray(armed_phy['states'].reshape(-1, 14)[:, :7])
        valid = (t_all >= arm_ns) & (t_all <= cutoff_ns)
        t_all = t_all[valid]
        q_all = np.ascontiguousarray(q_all[valid])

        # Load FCL first for shared lib deps, then window_geometry.so
        _ = _get_fcl_geometry()
        lib = _get_wg_lib()
        mask = read(STUDY / '612_round11/b/phase_e_fixed_mount_voxels.json')
        mask_ids = np.array([np.ravel_multi_index(v['index'], (38, 38, 23)) for v in mask['voxels']], dtype=np.int32)

        npz_p = window_dir / 'physical_distances.npz'
        if npz_p.is_file():
            with np.load(npz_p) as z:
                dists_all = z['distance_signed_m']
                widx = int(np.argmin(dists_all))
                whole_unk_min_m = max(0.0, float(dists_all[widx]))
                ev_ns = int(event_sim_ns or z['t_ns'][widx])
                worst_link_idx = int(z['link'][widx])
                worst_cell = int(z['cell'][widx])
        else:
            gidx = np.searchsorted(stamps, t_all, 'right') - 1
            dists_all = np.empty(len(q_all), dtype=np.float64)
            cells_all = np.empty(len(q_all), dtype=np.int32)
            links_all = np.empty(len(q_all), dtype=np.int32)
            bounds = np.r_[0, np.flatnonzero(np.diff(gidx)) + 1, len(gidx)]
            for left, right in zip(bounds[:-1], bounds[1:]):
                if lib.wg_batch(np.ascontiguousarray(q_all[left:right]), int(right - left), np.ascontiguousarray(grids[gidx[left]][2], dtype=np.uint8), mask_ids, len(mask_ids), dists_all[left:right], cells_all[left:right], links_all[left:right]):
                    raise RuntimeError(lib.wg_error().decode())
            widx = int(np.argmin(dists_all))
            whole_unk_min_m = max(0.0, float(dists_all[widx]))
            ev_ns = int(event_sim_ns or t_all[widx])
            worst_link_idx = int(links_all[widx])
            worst_cell = int(cells_all[widx])

        if unknown_min_m is not None:
            whole_unk_min_m = min(whole_unk_min_m, float(unknown_min_m))
        worst_link = MOVING_LINKS[worst_link_idx] if 0 <= worst_link_idx < len(MOVING_LINKS) else str(worst_link_idx)

        # Active commit & candidate_vbc 20mm check at ev_ns
        adm_rows = _csv_rows_with_text(_read_csv_text(sources, 'candidate_admission_status.csv'))
        active_commit = None
        for ts, txt in adm_rows:
            kv = _parse_kv(txt)
            if kv.get('admission_stage') == 'terminal' and kv.get('committed') == '1':
                exec_ns = int(kv.get('execution_stamp_ns') or ts)
                if exec_ns <= ev_ns:
                    active_commit = dict(
                        sequence=kv.get('sequence'),
                        execution_stamp_ns=exec_ns,
                        audited_trajectory_stamp_ns=int(kv['audited_trajectory_stamp_ns']) if 'audited_trajectory_stamp_ns' in kv else None,
                    )
        cand_vbc_pass = False
        if active_commit is not None:
            cvbc_rows = _csv_rows_with_text(_read_csv_text(sources, 'candidate_vbc_summary.csv'))
            aud_ns = active_commit.get('audited_trajectory_stamp_ns')
            seq_tok = f"context_request_sequence={active_commit['sequence']}"
            matched = []
            for ts, txt in cvbc_rows:
                if ts > ev_ns + 50_000_000:
                    continue
                if aud_ns is not None:
                    if f'trajectory_stamp_ns:"{aud_ns}"' in txt or f'trajectory_stamp_ns={aud_ns}' in txt:
                        kv = _parse_kv(txt)
                        matched.append((int(kv.get('success', -1)), int(kv.get('has_violation', -1))))
                elif seq_tok in txt:
                    kv = _parse_kv(txt)
                    matched.append((int(kv.get('success', -1)), int(kv.get('has_violation', -1))))
            cand_vbc_pass = bool(matched and all(s == 1 and v == 0 for s, v in matched))

        # Find first execution_vbc violation before ev_ns (when tracker initiates brake / reference snap)
        exec_rows = _csv_rows_with_text(_read_csv_text(sources, 'execution_vbc_summary.csv'))
        exec_start = active_commit['execution_stamp_ns'] if active_commit is not None else max(arm_ns, ev_ns - 1_000_000_000)
        first_viol_ns = next((ts for ts, txt in exec_rows if exec_start <= ts <= ev_ns and 'has_violation=1' in txt), ev_ns)

        # Evaluate planned reference unknown clearance over [max(exec_start, first_viol_ns - 250 ms), first_viol_ns - 20 ms]
        # (strictly before execution_vbc emergency reference snap)
        ref_text = _read_csv_text(sources, 'low_level_reference_state.csv')
        ref_rows = []
        for row in csv.DictReader(io.StringIO(ref_text)):
            if row.get('field.header.stamp'):
                ref_rows.append((int(row['field.header.stamp']), [float(row[f'field.position{j}']) for j in range(7)]))
        ref_rows.sort(key=lambda x: x[0])
        ref_stamps = np.array([r[0] for r in ref_rows], dtype=np.int64)
        ref_qs = np.array([r[1] for r in ref_rows], dtype=np.float64)

        pre_lo = max(exec_start, first_viol_ns - 250_000_000)
        pre_hi = max(pre_lo, first_viol_ns - 20_000_000)
        sel_r = np.flatnonzero((ref_stamps >= pre_lo) & (ref_stamps <= pre_hi))
        ref_unk_min_pre = None
        max_fk_mm = 0.0
        if len(sel_r) > 0:
            fk = PureNumpyUrdfFk(FROZEN_URDF)
            vals_r = []
            for ri in sel_r:
                rts = int(ref_stamps[ri])
                gix = int(np.searchsorted(stamps, rts, 'right') - 1)
                if gix < 0:
                    continue
                dr, cr, lr = np.empty(1), np.empty(1, np.int32), np.empty(1, np.int32)
                if lib.wg_batch(np.ascontiguousarray(ref_qs[ri:ri + 1]), 1, np.ascontiguousarray(grids[gix][2], dtype=np.uint8), mask_ids, len(mask_ids), dr, cr, lr):
                    raise RuntimeError(lib.wg_error().decode())
                vals_r.append(float(dr[0]))
                ka = int(np.argmin(np.abs(t_all - rts)))
                wfk, _, _ = fk.max_link_displacement_upper(MOVING_LINKS, ref_qs[ri], q_all[ka])
                max_fk_mm = max(max_fk_mm, wfk * 1000.0)
            if vals_r:
                ref_unk_min_pre = max(0.0, float(min(vals_r)))

        ev = dict(
            tag=tag,
            event_sim_ns=ev_ns,
            unknown_min_m=whole_unk_min_m,
            ref_unknown_min_pre_brake_m=ref_unk_min_pre,
            candidate_vbc_pass=cand_vbc_pass,
            contacts=effective_contacts,
            real_object_min_m=real_min_m,
            worst_link=worst_link,
            worst_cell=worst_cell,
            max_pre_brake_fk_err_mm=round(max_fk_mm, 3),
            first_exec_vbc_viol_ns=first_viol_ns,
        )
        verdict = evaluate_a4_overshoot_rules(ev)
        verdict['evaluated_wall_ns'] = time.time_ns()
        verdict['evaluated_beijing'] = beijing_now()
        return verdict
    except Exception as exc:
        return dict(
            amendment='A4',
            mode='overshoot_triage',
            classification='OTHER',
            category='overshoot_forensics_error',
            is_brake_overshoot=False,
            conditions=dict(
                cond1_unknown_below_5mm=False,
                cond2_ref_unknown_ge_20mm=False,
                cond3_contacts_zero=False,
                cond4_real_object_ge_5mm=False,
            ),
            failed_conditions=[f'overshoot_forensics_error:{type(exc).__name__}:{exc}'],
            reason=f'overshoot_forensics_error: {type(exc).__name__}: {exc}',
            tag=tag,
            nopeek_enforced=True,
            read_only_forensics=True,
            evaluated_wall_ns=time.time_ns(),
            evaluated_beijing=beijing_now(),
        )


def run_self_test():
    """Unit tests (Amendment A2): Window 42 -> Q, Window 95 -> Q, original 6 neg tests + 2 new local closest-voxel neg tests."""
    tag42 = 'c642r39t1cavr10007e1'
    safety42_path = OUT / 'SAFETY' / f'{tag42}.json'
    wdir42 = OUT / 'windows' / tag42
    rt42 = ROOT / '.runtime_tmp' / tag42
    wo42 = read(wdir42 / 'world_observer.json')

    tag95 = 'c642r39t1cavr27023e1'
    safety95_path = OUT / 'SAFETY' / f'{tag95}.json'
    wdir95 = OUT / 'windows' / tag95
    rt95 = ROOT / '.runtime_tmp' / tag95
    wo95 = read(wdir95 / 'world_observer.json')

    # Use a temporary testlog during self-test so self-test doesn't spam real TESTLOG
    with tempfile.TemporaryDirectory(prefix='a2_selftest_') as td:
        tmp_testlog = Path(td) / 'selftest_testlog.jsonl'

        # 1. Real Window 42 -> MUST deterministically return Q under A2 (1/1 local U, 36/36 whole U)
        v42 = classify(
            tag42,
            safety42_path,
            wdir42,
            rt42 if rt42.is_dir() else None,
            Path(wo42['source_world']),
            log_access=True,
            testlog_path=tmp_testlog,
        )
        assert v42['classification'] == 'Q' and v42['amendment'] == 'A5' and v42['source_tag'] == '参考级', f'Expected Q on Window 42, got {v42}'
        vs42 = v42['object_voxel_states']
        lvs42 = v42['local_close_voxel_states']
        assert vs42['total_voxels'] == 36 and vs42['unknown_voxels'] == 36 and vs42['free_voxels'] == 0 and vs42['occupied_voxels'] == 0, vs42
        assert lvs42['total_voxels'] == 1 and lvs42['unknown_voxels'] == 1 and lvs42['free_voxels'] == 0 and lvs42['occupied_voxels'] == 0, lvs42
        assert v42['all_gates_passed'] is True
        assert abs(v42['tracking_error_mm'] - 0.5367) < 0.01, v42['tracking_error_mm']
        assert v42['worst_link_fk_error_mm'] <= 2.0, v42['worst_link_fk_error_mm']
        assert tmp_testlog.is_file() and 'a1_safety_forensics_world_read' in tmp_testlog.read_text(encoding='utf-8')

        # 2. Real Window 95 -> MUST deterministically return Q under A2 (2/2 local U despite 50U/4F/26O whole box)
        v95 = classify(
            tag95,
            safety95_path,
            wdir95,
            rt95 if rt95.is_dir() else None,
            Path(wo95['source_world']),
            log_access=True,
            testlog_path=tmp_testlog,
            return_map_snapshot=True,
        )
        snap95 = v95.pop('_map_snapshot')
        assert v95['classification'] == 'Q' and v95['amendment'] == 'A5' and v95['source_tag'] == '参考级', f'Expected Q on Window 95 under A5, got {v95}'
        vs95 = v95['object_voxel_states']
        lvs95 = v95['local_close_voxel_states']
        assert vs95['total_voxels'] == 80 and vs95['unknown_voxels'] == 50 and vs95['free_voxels'] == 4 and vs95['occupied_voxels'] == 26, vs95
        assert lvs95['total_voxels'] == 2 and lvs95['unknown_voxels'] == 2 and lvs95['free_voxels'] == 0 and lvs95['occupied_voxels'] == 0, lvs95
        assert v95['all_gates_passed'] is True
        assert v95['tracking_error_mm'] <= 2.0 and v95['worst_link_fk_error_mm'] <= 2.0, v95

        # 2b. Real Window 126 (c642r39t1cavo34021e1): trimmed sequence=10 commit passed candidate_vbc 20mm
        # (audited_trajectory_stamp_ns=23533000000), local=3/3U, Gazebo contacts=0 (STL mesh >=7.10mm) -> Q
        tag126 = 'c642r39t1cavo34021e1'
        safety126_path = OUT / 'SAFETY' / f'{tag126}.json'
        wdir126 = OUT / 'windows' / tag126
        if safety126_path.is_file() and (wdir126 / 'world_observer.json').is_file():
            rt126 = ROOT / '.runtime_tmp' / tag126
            wo126 = read(wdir126 / 'world_observer.json')
            v126 = classify(
                tag126,
                safety126_path,
                wdir126,
                rt126 if rt126.is_dir() else None,
                Path(wo126['source_world']),
                log_access=True,
                testlog_path=tmp_testlog,
            )
            assert v126['classification'] == 'Q' and v126['amendment'] == 'A5', f'Expected Q on Window 126, got {v126}'
            lvs126 = v126['local_close_voxel_states']
            assert lvs126['total_voxels'] == 3 and lvs126['unknown_voxels'] == 3 and lvs126['free_voxels'] == 0 and lvs126['occupied_voxels'] == 0, lvs126
            assert v126['safety_gates']['candidate_vbc_pass'] is True
            assert v126['safety_gates']['candidate_vbc_matches'] == 1
            assert v126['safety_gates']['candidate_vbc_seq_prior_rejected'] == 1

        # Build clean synthetic base evidence modeled after Window 95 (partially observed box, local close voxels all U -> Q)
        base_ev = dict(
            tag='c642r39_synthetic',
            instant_ns=25580000000,
            link='wrist_link3',
            object='generated_box_01/body',
            real_object_min_m=0.00274,
            local_close_voxel_states=dict(map_valid=True, total_voxels=2, unknown_voxels=2, free_voxels=0, occupied_voxels=0),
            object_voxel_states=dict(map_valid=True, total_voxels=80, unknown_voxels=50, free_voxels=4, occupied_voxels=26),
            safety_gates=dict(
                contacts=0,
                unknown_min_m=0.016,
                unknown_min_at_instant_m=0.035,
                final_gcdf_safe=True,
                candidate_vbc_pass=True,
                execution_vbc_pass=True,
                p2_active=True,
                p2_occ_metric_qp_pass=True,
            ),
            tracking=dict(
                reference_available=True,
                clearance_shift_m=0.000026,
                worst_link_fk_error_m=0.000243,
            ),
        )
        assert evaluate_a1_rules(base_ev)['classification'] == 'Q'

        # Amendment A5: FREE voxel in local <5mm region (with 0 OCCUPIED) -> FREE_NEAR (record & continue)
        ev_free = json.loads(json.dumps(base_ev))
        ev_free['local_close_voxel_states']['unknown_voxels'] = 1
        ev_free['local_close_voxel_states']['free_voxels'] = 1
        r_free = evaluate_a1_rules(ev_free)
        assert r_free['classification'] == 'FREE_NEAR' and r_free['is_free_near'] is True and not r_free['conditions']['cond1_local_close_voxels_unknown'], r_free

        # Original Negative (2): OCCUPIED voxel in local <5mm region -> OTHER (guard_failure_occupied)
        ev_occ = json.loads(json.dumps(base_ev))
        ev_occ['local_close_voxel_states']['unknown_voxels'] = 1
        ev_occ['local_close_voxel_states']['occupied_voxels'] = 1
        r_occ = evaluate_a1_rules(ev_occ)
        assert r_occ['classification'] == 'OTHER' and r_occ['other_category'] == 'guard_failure_occupied' and not r_occ['conditions']['cond1_local_close_voxels_unknown'], r_occ

        # Original Negative (3): Safety gate failed (each gate individually) -> OTHER
        for gate_field, bad_val in (
            ('contacts', 1),
            ('unknown_min_m', 0.0049),
            ('final_gcdf_safe', False),
            ('candidate_vbc_pass', False),
            ('execution_vbc_pass', False),
            ('p2_occ_metric_qp_pass', False),
        ):
            ev_g = json.loads(json.dumps(base_ev))
            ev_g['safety_gates'][gate_field] = bad_val
            r_g = evaluate_a1_rules(ev_g)
            assert r_g['classification'] == 'OTHER' and not r_g['conditions']['cond2_all_safety_gates_passed'], (gate_field, r_g)

        # Amendment A5: Tracking error > 2 mm is NO LONGER a gate — verify Q classification & 参考级/跟踪级 tagging
        ev_t1 = json.loads(json.dumps(base_ev))
        ev_t1['tracking'].update(clearance_shift_m=0.0046, worst_link_fk_error_m=0.0055, cmd_ref_real_min_m=0.0046)
        r_t1 = evaluate_a1_rules(ev_t1)
        assert r_t1['classification'] == 'Q' and r_t1['source_tag'] == '参考级' and r_t1['max_tracking_error_mm'] == 5.5, r_t1

        ev_t2 = json.loads(json.dumps(base_ev))
        ev_t2['tracking'].update(clearance_shift_m=0.0046, worst_link_fk_error_m=0.0055, cmd_ref_real_min_m=0.0072)
        r_t2 = evaluate_a1_rules(ev_t2)
        assert r_t2['classification'] == 'Q' and r_t2['source_tag'] == '跟踪级', r_t2

        # Original Negative (5): Missing/corrupt map (both rule-level and end-to-end missing bag) -> OTHER
        ev_map = json.loads(json.dumps(base_ev))
        ev_map['object_voxel_states']['map_valid'] = False
        r_map = evaluate_a1_rules(ev_map)
        assert r_map['classification'] == 'OTHER', r_map

        bad_wdir = Path(td) / 'corrupt_window'
        bad_wdir.mkdir(parents=True, exist_ok=True)
        r_corrupt = classify(
            'c642r39_corrupt',
            dict(tag='c642r39_corrupt', minimum_m=0.001, link='wrist_link3', object='generated_box_00/body', instant_ns=30348000000),
            bad_wdir,
            None,
            Path(td) / 'nonexistent.world',
            log_access=False,
        )
        assert r_corrupt['classification'] == 'OTHER' and 'forensics_inconclusive_or_error' in r_corrupt['reason'], r_corrupt

        # Original Negative (6): Cumulative near-miss count 16 > 15 -> HARD_STOP
        cap15 = check_q_cap(14, cap=Q_CLASS_CAP)
        cap16 = check_q_cap(15, cap=Q_CLASS_CAP)
        assert cap15['allowed'] is True and cap15['next_q_index'] == 15 and cap15['action'] == 'RECORD_AND_CONTINUE', cap15
        assert cap16['allowed'] is False and cap16['next_q_index'] == 16 and cap16['action'] == 'HARD_STOP', cap16

        # Amendment A5 Geometric checks on real Window 95 geometry:
        # Closest point in FREE (0 OCC) -> FREE_NEAR; Closest point in OCCUPIED -> OTHER (guard_failure_occupied)
        geom = _get_fcl_geometry()
        s95 = read(safety95_path)
        world95 = parse_world_file(Path(wo95['source_world']), expected_sha256=s95.get('world_sha256'))
        phy95 = np.memmap(wdir95 / 'physics.bin', mode='r', dtype=PHYSICS)
        t95 = np.repeat(phy95['ns'], 2)
        t95[::2] -= 1_000_000
        q95_all = np.ascontiguousarray(phy95['states'].reshape(-1, 14)[:, :7])
        m95 = np.flatnonzero(t95 == int(s95['instant_ns']))
        o95, va95, _ = geom.distances(q95_all[m95], world95)
        j95 = o95.index(s95['object'])
        bk95 = int(np.argmin(va95[:, j95]))
        q95_act = np.ascontiguousarray(q95_all[m95[bk95]:m95[bk95] + 1], dtype=np.float64)
        closest_cid = int(lvs95['closest_cids'][0])

        # A5 FREE_NEAR positive: Closest point in FREE voxel (0 OCCUPIED) -> FREE_NEAR
        st_mut_free = np.array(snap95['state'], dtype=np.uint8, copy=True)
        st_mut_free[closest_cid] = 1
        lvs_mut_free = _compute_local_close_voxels(geom, q95_act, world95, s95['object'], st_mut_free, float(s95['minimum_m']), map_valid=True)
        ev_closest_free = json.loads(json.dumps(base_ev))
        ev_closest_free['local_close_voxel_states'] = lvs_mut_free
        r_cf = evaluate_a1_rules(ev_closest_free)
        assert r_cf['classification'] == 'FREE_NEAR' and r_cf['is_free_near'] is True and 'FREE' in lvs_mut_free['closest_voxel_states'], r_cf

        # A5 Negative: Closest point in OCCUPIED voxel -> OTHER (guard_failure_occupied)
        st_mut_occ = np.array(snap95['state'], dtype=np.uint8, copy=True)
        st_mut_occ[closest_cid] = 2
        lvs_mut_occ = _compute_local_close_voxels(geom, q95_act, world95, s95['object'], st_mut_occ, float(s95['minimum_m']), map_valid=True)
        ev_closest_occ = json.loads(json.dumps(base_ev))
        ev_closest_occ['local_close_voxel_states'] = lvs_mut_occ
        r_co = evaluate_a1_rules(ev_closest_occ)
        assert r_co['classification'] == 'OTHER' and r_co['other_category'] == 'guard_failure_occupied' and 'OCCUPIED' in lvs_mut_occ['closest_voxel_states'], r_co

        # Real Repeat 2 Window 128 (c642r39t2cavo34021e2): must classify as Q (参考级) under A5 despite 5.55 mm FK error
        tag_r2w128 = 'c642r39t2cavo34021e2'
        wdir_r2w128 = OUT / 'windows' / tag_r2w128
        s_r2w128 = OUT / 'SAFETY' / f'{tag_r2w128}.json'
        r2w128_msg = 'skip'
        if s_r2w128.is_file() and (wdir_r2w128 / 'world_observer.json').is_file():
            wo_r2w128 = read(wdir_r2w128 / 'world_observer.json')
            rt_r2w128 = ROOT / '.runtime_tmp' / tag_r2w128
            vr2w128 = classify(
                tag_r2w128,
                s_r2w128,
                wdir_r2w128,
                rt_r2w128 if rt_r2w128.is_dir() else None,
                Path(wo_r2w128['source_world']),
                log_access=True,
                testlog_path=tmp_testlog,
            )
            assert vr2w128['classification'] == 'Q' and vr2w128['source_tag'] == '参考级', vr2w128
            assert vr2w128['ref_real_min_mm'] < 5.0 and vr2w128['max_tracking_error_mm'] > 2.0, vr2w128
            r2w128_msg = f'r2w128=Q({vr2w128["source_tag"]},ref={vr2w128["ref_real_min_mm"]:.2f}mm,trk={vr2w128["max_tracking_error_mm"]:.2f}mm)'

        # Amendment A3/A5 Contact Triage self-tests: real Window 128 -> MAP_RULE_FREE + Q_CONTACT + negative tests
        tag128 = 'c642r39t1f3ap34021e1'
        wdir128 = OUT / 'windows' / tag128
        c128_msg = 'skip'
        if (wdir128 / 'world_observer.json').is_file() and (wdir128 / 'physics.bin').is_file():
            rt128 = ROOT / '.runtime_tmp' / tag128
            wo128 = read(wdir128 / 'world_observer.json')
            vc128 = classify_contact(
                tag128,
                wdir128,
                rt128 if rt128.is_dir() else None,
                Path(wo128['source_world']),
                log_access=True,
                testlog_path=tmp_testlog,
            )
            assert vc128['classification'] == 'MAP_RULE_FREE' and vc128['is_map_rule_free'] is True, vc128
            assert vc128['local_close_voxel_states']['closest_voxel_states'] == ['FREE'], vc128
            assert abs(vc128['protrusion_depth_mm'] - 13.75) < 0.1, vc128['protrusion_depth_mm']
            assert vc128['all_gates_passed'] is True
            assert vc128['source_tag'] == '参考级', vc128
            c128_msg = f'win128=MAP_RULE_FREE({vc128["source_tag"]},dur={vc128["contact_duration_s"]:.2f}s,prot={vc128["protrusion_depth_mm"]:.2f}mm)'

        base_c = dict(
            tag='c642r39_contact_synth',
            first_contact_ns=40326000000,
            last_contact_ns=58966000000,
            contact_frames=5966,
            contact_duration_s=18.64,
            link='wrist_link3',
            object='generated_box_00/body',
            real_object_min_m=0.0,
            protrusion=dict(protrusion_depth_mm=13.75),
            local_close_voxel_states=dict(map_valid=True, closest_voxel_states=['FREE'], free_voxels=1, unknown_voxels=0, occupied_voxels=0),
            object_voxel_states=dict(map_valid=True),
            safety_gates=dict(unknown_min_m=0.027, unknown_min_at_instant_m=0.027, final_gcdf_safe=True, candidate_vbc_pass=True, execution_vbc_pass=True, p2_active=True, p2_occ_metric_qp_pass=True),
            pre50ms_tracking=dict(reference_available=True, max_pre50ms_clearance_shift_m=0.0, cmd_ref_real_min_at_contact_m=0.0, max_pre50ms_interp_fk_mm=1.2),
        )
        assert evaluate_a3_contact_rules(base_c)['classification'] == 'MAP_RULE_FREE'
        # A5: Q_CONTACT (all UNKNOWN, 0 FREE, 0 OCCUPIED) -> Q_CONTACT; tracking > 2 mm still passes
        ec_q = json.loads(json.dumps(base_c))
        ec_q['local_close_voxel_states'] = dict(map_valid=True, closest_voxel_states=['UNKNOWN'], free_voxels=0, unknown_voxels=2, occupied_voxels=0)
        ec_q['pre50ms_tracking'].update(max_pre50ms_clearance_shift_m=0.006, cmd_ref_real_min_at_contact_m=0.006)
        rc_q = evaluate_a3_contact_rules(ec_q)
        assert rc_q['classification'] == 'Q_CONTACT' and rc_q['is_q_contact'] is True and rc_q['source_tag'] == '跟踪级', rc_q
        ec_ft = json.loads(json.dumps(base_c))
        ec_ft['pre50ms_tracking'].update(max_pre50ms_clearance_shift_m=0.005, cmd_ref_real_min_at_contact_m=0.001)
        rc_ft = evaluate_a3_contact_rules(ec_ft)
        assert rc_ft['classification'] == 'MAP_RULE_FREE' and rc_ft['source_tag'] == '参考级', rc_ft

        # Verify non-contact neighbor OCCUPIED voxel does NOT falsely fail a FREE contact (DR-R39-P4c-SR1)
        ec_nb = json.loads(json.dumps(base_c))
        ec_nb['local_close_voxel_states'] = dict(map_valid=True, closest_voxel_states=['FREE'], free_voxels=2, unknown_voxels=1, occupied_voxels=1)
        assert evaluate_a3_contact_rules(ec_nb)['classification'] == 'MAP_RULE_FREE'

        for mut_name, mut_fn in (
            ('occ', lambda e: e['local_close_voxel_states'].update(closest_voxel_states=['OCCUPIED'], occupied_voxels=1)),
            ('gate_vbc', lambda e: e['safety_gates'].update(candidate_vbc_pass=False)),
            ('gate_unk', lambda e: e['safety_gates'].update(unknown_min_m=0.004)),
            ('map_invalid', lambda e: e['local_close_voxel_states'].update(map_valid=False)),
        ):
            ec_m = json.loads(json.dumps(base_c))
            mut_fn(ec_m)
            rc_m = evaluate_a3_contact_rules(ec_m)
            assert rc_m['classification'] == 'OTHER', (mut_name, rc_m)
        cc5 = check_contact_cap(4, cap=CONTACT_CLASS_CAP)
        cc6 = check_contact_cap(5, cap=CONTACT_CLASS_CAP)
        assert cc5['allowed'] is True and cc5['next_contact_index'] == 5
        assert cc6['allowed'] is False and cc6['action'] == 'HARD_STOP'

        # Amendment A4 Brake-Overshoot self-tests: real Repeat 2 Window 118 -> BRAKE_OVERSHOOT + 5 negative tests
        tag118 = 'c642r39t2f0l32003e2'
        wdir118 = OUT / 'windows' / tag118
        s118_p = OUT / 'SAFETY' / f'{tag118}.json'
        o118_msg = 'skip'
        if s118_p.is_file() and (wdir118 / 'physics.bin').is_file():
            rt118 = ROOT / '.runtime_tmp' / tag118
            vo118 = classify_overshoot(tag118, s118_p, wdir118, rt118 if rt118.is_dir() else None, contacts=0, event_sim_ns=35650000000)
            assert vo118['classification'] == 'BRAKE_OVERSHOOT' and vo118['is_brake_overshoot'] is True, vo118
            assert vo118['unknown_min_mm'] < 5.0 and vo118['ref_unknown_min_pre_brake_mm'] >= 20.0, vo118
            o118_msg = f'r2w118=BRAKE_OVERSHOOT(unk={vo118["unknown_min_mm"]:.2f}mm,ref_pre={vo118["ref_unknown_min_pre_brake_mm"]:.2f}mm)'

        base_o = dict(tag='c642r39_ov_synth', unknown_min_m=0.00463, ref_unknown_min_pre_brake_m=0.0226, candidate_vbc_pass=True, contacts=0, real_object_min_m=0.0545)
        assert evaluate_a4_overshoot_rules(base_o)['classification'] == 'BRAKE_OVERSHOOT'
        for oname, omut in (
            ('ref_below_20', lambda e: e.update(ref_unknown_min_pre_brake_m=0.018)),
            ('cand_vbc_fail', lambda e: e.update(candidate_vbc_pass=False)),
            ('contacts_nz', lambda e: e.update(contacts=1)),
            ('real_below_5', lambda e: e.update(real_object_min_m=0.004)),
        ):
            eo = dict(base_o); omut(eo)
            assert evaluate_a4_overshoot_rules(eo)['classification'] == 'OTHER', (oname, eo)
        oc3 = check_overshoot_cap(2, cap=OVERSHOOT_CLASS_CAP)
        oc4 = check_overshoot_cap(3, cap=OVERSHOOT_CLASS_CAP)
        assert oc3['allowed'] is True and oc4['allowed'] is False and oc4['action'] == 'HARD_STOP'

    print(
        f'A5_SAFETY_FORENSICS_SELF_TEST_PASS '
        f'win42={v42["classification"]}(local={lvs42["summary"]}) '
        f'win95={v95["classification"]}(local={lvs95["summary"]}) '
        f'{r2w128_msg} {c128_msg} {o118_msg} free_near=OK q_contact=OK negs=OK',
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description='Round 39 Amendment A1 Read-Only NOPEEK Safety Forensics')
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test', action='store_true', help='Run real Window 42 + synthetic negative unit tests')
    group.add_argument('--tag', metavar='TAG', help='Run forensics on a specific window tag')
    ap.add_argument('--contact', action='store_true', help='Run Amendment A3 contact triage instead of sub-5mm Q triage')
    ap.add_argument('--overshoot', action='store_true', help='Run Amendment A4 brake-overshoot triage (unknown_min < 5 mm)')
    ap.add_argument('--event-sim-ns', type=int, default=None)
    ap.add_argument('--safety-json', metavar='PATH', default=None)
    ap.add_argument('--window-dir', metavar='PATH', default=None)
    ap.add_argument('--runtime-dir', metavar='PATH', default=None)
    ap.add_argument('--scene-world', metavar='PATH', default=None)
    ap.add_argument('--contacts', type=int, default=None)
    ap.add_argument('--unknown-min-m', type=float, default=None)
    ap.add_argument('--json-out', metavar='PATH', help='Optional path to write verdict JSON')
    ap.add_argument('--map-snapshot-out', metavar='PATH', default=None, help='Optional .npz path to save instant_ns map snapshot')
    ap.add_argument('--no-testlog', action='store_true', help='Skip TESTLOG append (diagnostic use only)')
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    tag = args.tag
    wdir = Path(args.window_dir) if args.window_dir else (OUT / 'windows' / tag)
    rt = Path(args.runtime_dir) if args.runtime_dir else (ROOT / '.runtime_tmp' / tag)
    safety_p = Path(args.safety_json) if args.safety_json else (OUT / 'SAFETY' / f'{tag}.json')
    world_p = Path(args.scene_world) if args.scene_world else None
    if args.overshoot:
        verdict = classify_overshoot(
            tag,
            safety_p,
            wdir,
            rt if rt.is_dir() else None,
            contacts=args.contacts,
            unknown_min_m=args.unknown_min_m,
            event_sim_ns=args.event_sim_ns,
        )
    elif args.contact:
        verdict = classify_contact(
            tag,
            wdir,
            rt if rt.is_dir() else None,
            world_p,
            unknown_min_m=args.unknown_min_m,
            log_access=not args.no_testlog,
            return_map_snapshot=bool(args.map_snapshot_out),
        )
    else:
        verdict = classify(
            tag,
            safety_p,
            wdir,
            rt if rt.is_dir() else None,
            world_p,
            contacts=args.contacts,
            unknown_min_m=args.unknown_min_m,
            log_access=not args.no_testlog,
            return_map_snapshot=bool(args.map_snapshot_out),
        )
    snap = verdict.pop('_map_snapshot', None)
    if args.map_snapshot_out and snap is not None:
        sp = Path(args.map_snapshot_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            sp,
            state=np.asarray(snap['state'], dtype=np.uint8),
            object_cell_ids=np.asarray(snap['cell_ids'], dtype=np.int32),
            map_stamp_ns=np.int64(snap['map_stamp_ns']),
            instant_ns=np.int64(snap['instant_ns']),
        )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(verdict, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(verdict, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
