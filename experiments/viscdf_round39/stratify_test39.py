#!/usr/bin/env python3
"""Round 39 P3 Objective Geometric Difficulty Stratification (Zero Run Results).

Computes a purely geometric, deterministic difficulty stratum ('Hard' vs 'Easy') for any
GEN scene directly from its .world obstacle boxes and (q_start, clamp(q_goal, NATIVE_LIMITS))
using the exact frozen geometry stack from map_resolution.py:
  - Frozen Pinocchio/FCL collision library: .runtime_tmp/viscdf_round31/D1/d1_geometry.so
  - Frozen collision URDF: Arm_with_self_filter_collision.urdf (21 moving-body primitives)
  - Frozen 5 cm occupancy lattice: 38x38x23, origin [-0.95, -0.95, 0.0], size=0.05 m,
    voxel circumradius r = 0.05 * sqrt(3) / 2, floor z=0 included, 22-cell FIXED_MOUNT mask ignored.

Exact rule (locked BEFORE any sealed test scene is accessed):
  Evaluate 129 evenly spaced configurations along the direct joint-space segment
  q(t) = (1 - t) * q_start + t * q_goal_eval,  t in [0, 1],
  where q_goal_eval = clamp(q_goal, NATIVE_LIMITS) (per PROTOCOL_STANDING.md §11).
  Let direct_min_clearance_m = min_{t} [ min_{v in occupied_lattice} d1_centers(q(t), v) - r ].
    - Hard ('难'): direct_min_clearance_m <= 0.0 m  (direct joint trajectory blocked by obstacle)
    - Easy ('易'): direct_min_clearance_m >  0.0 m  (direct joint trajectory clear)

Also records:
  - direct_obstacle_lattice_clearance_m: 5 cm lattice clearance to workspace boxes only (no floor)
  - min_box_to_direct_path_m: continuous clearance to 2 cm dense surface samples of all world boxes.

Usage:
  --verify-dev    Verify 10/10 exact match on the 10 development scenes ONLY (0 test reads).
                  Writes STUDY/viscdf_round39/PREREG/stratify_dev_verify.json.
  --screen-test   Stratify all admitted test scenes from GOALGATE/test_29_screening.json AFTER
                  PREREG/prereg_lock.json is committed, logging every .world read via TESTLOG.
                  Writes STUDY/viscdf_round39/PREREG/test_strata_locked.json.
"""
import argparse
import ctypes as ct
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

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

from common39 import (
    ALL_ORIGINAL_DEV,
    HARD_ORIGINAL_DEV,
    NATIVE_LIMITS,
    OUT,
    R37,
    ROOT,
    SIMPLE_DEV,
    STUDY,
    TESTLOG_PATH,
    beijing_now,
    log_test_access,
    read,
    save,
    sha,
)
from cube_inputs32 import load_mask22

D1_GEOMETRY_SO = ROOT / '.runtime_tmp/viscdf_round31/D1/d1_geometry.so'
COLLISION_URDF = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
MASKFILE = STUDY / '612_round11/b/phase_e_fixed_mount_voxels.json'
DEV_CATALOG_PATH = R37 / 'P3/dev_scene_catalog.json'
PREREG_LOCK_PATH = OUT / 'PREREG/prereg_lock.json'
GOALGATE_TEST_PATH = OUT / 'GOALGATE/test_29_screening.json'

LATTICE_ORIGIN = np.array([-0.95, -0.95, 0.0], dtype=np.float64)
LATTICE_SHAPE = (38, 38, 23)
VOXEL_SIZE_M = 0.05
VOXEL_RADIUS_M = VOXEL_SIZE_M * math.sqrt(3.0) / 2.0
DIRECT_SAMPLES = 129
BOX_SURFACE_STEP_M = 0.02

STRATUM_HARD = 'Hard'
STRATUM_EASY = 'Easy'


def parse_world_boxes(world_path: Path):
    """Parse axis-aligned obstacle boxes strictly from a Gazebo .world XML file."""
    text = Path(world_path).read_text(encoding='utf-8')
    root = ET.fromstring(text)
    boxes = []
    for model in root.findall('world/model'):
        name = model.get('name', '')
        pose_txt = model.findtext('pose')
        size_txt = model.findtext('link/collision/geometry/box/size')
        if pose_txt is None or size_txt is None:
            continue
        pose = np.fromstring(pose_txt, sep=' ')
        size = np.fromstring(size_txt, sep=' ')
        if len(pose) < 3 or len(size) != 3:
            continue
        if len(pose) >= 6 and np.any(np.abs(pose[3:6]) > 1e-9):
            raise RuntimeError(f'Unexpected rotated box in {world_path}: {name} pose={pose}')
        boxes.append(
            dict(
                name=name,
                center_m=[float(v) for v in pose[:3]],
                size_m=[float(v) for v in size[:3]],
            )
        )
    return boxes


class DirectPathGeometry:
    """Frozen d1_geometry.so + 5 cm occupancy lattice evaluator (matching map_resolution.py)."""

    def __init__(self):
        if not D1_GEOMETRY_SO.is_file():
            raise FileNotFoundError(f'Missing frozen d1_geometry.so: {D1_GEOMETRY_SO}')
        if not COLLISION_URDF.is_file():
            raise FileNotFoundError(f'Missing frozen collision URDF: {COLLISION_URDF}')
        if not MASKFILE.is_file():
            raise FileNotFoundError(f'Missing frozen FIXED_MOUNT mask: {MASKFILE}')

        self.lib_sha256 = sha(D1_GEOMETRY_SO)
        self.urdf_sha256 = sha(COLLISION_URDF)
        self.mask_sha256 = sha(MASKFILE)

        self.lib = ct.CDLL(str(D1_GEOMETRY_SO))
        arr = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        f32 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
        i32 = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
        self.lib.d1_init.argtypes = [ct.c_char_p, ct.c_char_p]
        self.lib.d1_centers.argtypes = [arr, arr, ct.c_int, f32, i32]
        self.lib.d1_error.restype = ct.c_char_p
        count = self.lib.d1_init(str(COLLISION_URDF).encode(), str(COLLISION_URDF).encode())
        if count != 21:
            raise RuntimeError(f'd1_init expected 21 primitives, got {count}: {self.lib.d1_error().decode()}')

        ids = np.indices(LATTICE_SHAPE).reshape(3, -1).T
        self.xyz = np.ascontiguousarray(LATTICE_ORIGIN + ids * VOXEL_SIZE_M, dtype=np.float64)
        mask = np.zeros(LATTICE_SHAPE, dtype=bool)
        for idx in load_mask22(MASKFILE):
            mask[idx] = True
        self.ignore = mask.reshape(-1)
        self.lo = np.array([b[0] for b in NATIVE_LIMITS], dtype=np.float64)
        self.hi = np.array([b[1] for b in NATIVE_LIMITS], dtype=np.float64)

    def _occupied_points(self, boxes, floor=True):
        occ = np.zeros(len(self.xyz), dtype=bool)
        if floor:
            occ |= (self.xyz[:, 2] - VOXEL_SIZE_M / 2.0) <= 1e-12
        for b in boxes:
            c = np.asarray(b['center_m'], dtype=np.float64)
            h = np.asarray(b['size_m'], dtype=np.float64) / 2.0
            occ |= (np.abs(self.xyz - c) <= h + VOXEL_SIZE_M / 2.0 + 1e-12).all(axis=1)
        pts = np.ascontiguousarray(self.xyz[occ & ~self.ignore], dtype=np.float64)
        return pts, int(occ.sum()), int(self.ignore.sum())

    def _box_surface_points(self, boxes):
        chunks = []
        for b in boxes:
            c = np.asarray(b['center_m'], dtype=np.float64)
            h = np.asarray(b['size_m'], dtype=np.float64) / 2.0
            axes = [
                np.linspace(c[k] - h[k], c[k] + h[k], max(2, int(math.ceil(2.0 * h[k] / BOX_SURFACE_STEP_M)) + 1))
                for k in range(3)
            ]
            for k in range(3):
                other = [j for j in range(3) if j != k]
                g1, g2 = np.meshgrid(axes[other[0]], axes[other[1]], indexing='ij')
                for side in (c[k] - h[k], c[k] + h[k]):
                    p = np.empty((g1.size, 3), dtype=np.float64)
                    p[:, k] = side
                    p[:, other[0]] = g1.ravel()
                    p[:, other[1]] = g2.ravel()
                    chunks.append(p)
        if not chunks:
            return np.empty((0, 3), dtype=np.float64)
        return np.ascontiguousarray(np.vstack(chunks), dtype=np.float64)

    def _min_distance_along_segment(self, qs, pts, radius=0.0):
        if len(pts) == 0:
            return None, None
        d_buf = np.empty(len(pts), dtype=np.float32)
        o_buf = np.empty(len(pts), dtype=np.int32)
        best = math.inf
        best_step = 0
        for idx, q in enumerate(qs):
            qc = np.ascontiguousarray(q, dtype=np.float64)
            if self.lib.d1_centers(qc, pts, len(pts), d_buf, o_buf):
                raise RuntimeError(self.lib.d1_error().decode())
            val = float(d_buf.min()) - radius
            if val < best:
                best = val
                best_step = idx
        return float(best), int(best_step)

    def evaluate_scene(self, boxes, q_start, q_goal):
        q0 = np.asarray(q_start, dtype=np.float64).reshape(7)
        q1 = np.clip(np.asarray(q_goal, dtype=np.float64).reshape(7), self.lo, self.hi)
        qs = np.linspace(q0, q1, DIRECT_SAMPLES)

        pts_full, occ_full, masked_count = self._occupied_points(boxes, floor=True)
        pts_obs, occ_obs, _ = self._occupied_points(boxes, floor=False)
        pts_surf = self._box_surface_points(boxes)

        direct_min_clearance_m, worst_step = self._min_distance_along_segment(qs, pts_full, radius=VOXEL_RADIUS_M)
        obs_lattice_clearance_m, _ = self._min_distance_along_segment(qs, pts_obs, radius=VOXEL_RADIUS_M)
        min_box_to_direct_path_m, _ = self._min_distance_along_segment(qs, pts_surf, radius=0.0)

        if direct_min_clearance_m is None:
            raise RuntimeError('Empty full occupied lattice (floor missing)')
        direct_blocked = bool(direct_min_clearance_m <= 0.0)
        stratum = STRATUM_HARD if direct_blocked else STRATUM_EASY

        return dict(
            stratum=stratum,
            stratum_zh='难' if stratum == STRATUM_HARD else '易',
            direct_blocked=direct_blocked,
            direct_min_clearance_m=float(direct_min_clearance_m),
            direct_min_clearance_mm=round(float(direct_min_clearance_m) * 1000.0, 3),
            direct_worst_sample_index=int(worst_step),
            direct_obstacle_lattice_clearance_m=obs_lattice_clearance_m,
            min_box_to_direct_path_m=min_box_to_direct_path_m,
            min_box_to_direct_path_mm=(
                round(float(min_box_to_direct_path_m) * 1000.0, 3)
                if min_box_to_direct_path_m is not None
                else None
            ),
            occupied_voxels_with_floor=int(occ_full),
            occupied_voxels_boxes_only=int(occ_obs),
            masked_voxels=int(masked_count),
            box_count=len(boxes),
            q_start=[float(v) for v in q0],
            q_goal_clamped=[float(v) for v in q1],
        )


def verify_dev(output_path=None):
    """Calibrate/verify objective geometric rule on the 10 dev scenes ONLY (0 test reads)."""
    cat = read(DEV_CATALOG_PATH)
    if cat.get('no_test_scenes_accessed') is not True:
        raise RuntimeError(f'Invalid dev catalog: {DEV_CATALOG_PATH}')

    dev_map = {}
    for w in cat['windows']:
        if w['bucket'] in ('hard_original', 'simple_dev') and int(w['layout']) not in dev_map:
            dev_map[int(w['layout'])] = w
    if sorted(dev_map) != sorted(ALL_ORIGINAL_DEV):
        raise RuntimeError(f'Unexpected dev scenes in catalog: {sorted(dev_map)}')

    geom = DirectPathGeometry()
    rows = []
    exact_matches = 0
    for layout in sorted(dev_map):
        w = dev_map[layout]
        world_path = Path(w['world'])
        if sha(world_path) != w['world_sha256']:
            raise RuntimeError(f'Dev world SHA mismatch for scene {layout:02d}')
        boxes = parse_world_boxes(world_path)
        ev = geom.evaluate_scene(boxes, w['q_start'], w['q_goal'])
        expected = STRATUM_HARD if layout in HARD_ORIGINAL_DEV else STRATUM_EASY
        matched = ev['stratum'] == expected
        if matched:
            exact_matches += 1
        rows.append(
            dict(
                layout=layout,
                name=f'{layout:02d}',
                case=w['case'],
                category=w['category'],
                world=str(world_path),
                world_sha256=w['world_sha256'],
                expected_dev_stratum=expected,
                exact_match=matched,
                **ev,
            )
        )

    if exact_matches != 10:
        raise RuntimeError(f'Dev calibration failed: matched only {exact_matches}/10!')

    hard_vals = [r['direct_min_clearance_m'] for r in rows if r['stratum'] == STRATUM_HARD]
    easy_vals = [r['direct_min_clearance_m'] for r in rows if r['stratum'] == STRATUM_EASY]
    hard_box = [r['min_box_to_direct_path_m'] for r in rows if r['stratum'] == STRATUM_HARD]
    easy_box = [r['min_box_to_direct_path_m'] for r in rows if r['stratum'] == STRATUM_EASY]

    report = dict(
        round=39,
        task='P3_objective_geometric_stratification_dev_verify',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        development_only=True,
        no_test_scenes_accessed=True,
        rule=dict(
            name='direct_joint_path_5cm_occupied_lattice_clearance',
            hard_condition='direct_min_clearance_m <= 0.0',
            easy_condition='direct_min_clearance_m > 0.0',
            direct_samples=DIRECT_SAMPLES,
            voxel_size_m=VOXEL_SIZE_M,
            voxel_radius_m=VOXEL_RADIUS_M,
            floor_included=True,
            fixed_mount_mask_ignored=True,
            goal_endpoint='clamp(q_goal, NATIVE_LIMITS)',
            zero_run_results_used=True,
        ),
        frozen_geometry=dict(
            d1_geometry_so=str(D1_GEOMETRY_SO),
            d1_geometry_so_sha256=geom.lib_sha256,
            collision_urdf=str(COLLISION_URDF),
            collision_urdf_sha256=geom.urdf_sha256,
            fixed_mount_mask=str(MASKFILE),
            fixed_mount_mask_sha256=geom.mask_sha256,
        ),
        dev_scenes_total=len(rows),
        exact_matches=exact_matches,
        exact_match_rate=f'{exact_matches}/10',
        counts=dict(
            Hard=sum(r['stratum'] == STRATUM_HARD for r in rows),
            Easy=sum(r['stratum'] == STRATUM_EASY for r in rows),
        ),
        separation_margins=dict(
            hard_max_direct_min_clearance_m=max(hard_vals),
            easy_min_direct_min_clearance_m=min(easy_vals),
            hard_max_box_surface_m=max(hard_box),
            easy_min_box_surface_m=min(easy_box),
        ),
        scenes=rows,
        program_sha256=sha(Path(__file__)),
    )
    out_path = Path(output_path) if output_path else (OUT / 'PREREG/stratify_dev_verify.json')
    save(out_path, report)
    print(
        f'STRATIFY_DEV_VERIFY_PASS match={exact_matches}/10 Hard={report["counts"]["Hard"]} '
        f'Easy={report["counts"]["Easy"]} hard_max={max(hard_vals):.5f}m easy_min={min(easy_vals):.5f}m '
        f'out={out_path} sha={sha(out_path)}',
        flush=True,
    )
    return report


def _require_prereg_lock(lock_path=PREREG_LOCK_PATH):
    lp = Path(lock_path)
    if not lp.is_file():
        raise RuntimeError(f'PREREG LOCK MISSING: refusing test stratification before {lp} exists!')
    lock = read(lp)
    locked_ns = int(lock.get('prereg_locked_wall_ns') or 0)
    if locked_ns <= 0 or lock.get('test_file_access_count_at_lock') != 0:
        raise RuntimeError(f'INVALID PREREG LOCK: {lock}')
    now_ns = time.time_ns()
    if now_ns <= locked_ns:
        raise RuntimeError(f'Clock ordering violation: now_ns={now_ns} <= prereg_locked_wall_ns={locked_ns}')
    return lock


def screen_test(goalgate_path=None, output_path=None, *, testlog_path=TESTLOG_PATH):
    """Stratify all admitted sealed GEN test scenes AFTER PREREG lock, logging every .world read."""
    lock = _require_prereg_lock()
    gg_path = Path(goalgate_path) if goalgate_path else GOALGATE_TEST_PATH
    if not gg_path.is_file():
        raise FileNotFoundError(f'Missing GOALGATE screening receipt: {gg_path}')
    gg = read(gg_path)
    gg_sha = sha(gg_path)

    geom = DirectPathGeometry()
    rows = []
    excluded_rows = []
    for s in gg['scenes']:
        if not s.get('admitted'):
            excluded_rows.append(dict(layout=s['layout'], name=s['name'], verdict=s['verdict']))
            continue
        world_path = Path(s['world'])
        world_sha = sha(world_path)
        log_test_access(
            'stratify_test39',
            world_path,
            'p3_objective_geometric_stratification',
            file_sha256=world_sha,
            log_path=testlog_path,
        )
        if world_sha != s['world_sha256']:
            raise RuntimeError(f'Test world SHA mismatch for GEN/{s["name"]}: {world_sha} != {s["world_sha256"]}')
        boxes = parse_world_boxes(world_path)
        q_goal_for_eval = s['q_goal_eval'] if s.get('q_goal_eval') is not None else s['q_goal_original']
        ev = geom.evaluate_scene(boxes, s['q_start'], q_goal_for_eval)
        rows.append(
            dict(
                layout=int(s['layout']),
                name=s['name'],
                case=s['case'],
                case_id=s['case_id'],
                category=s['category'],
                goal_gate_verdict=s['verdict'],
                world=str(world_path),
                world_sha256=world_sha,
                **ev,
            )
        )

    hard_scenes = [r['layout'] for r in rows if r['stratum'] == STRATUM_HARD]
    easy_scenes = [r['layout'] for r in rows if r['stratum'] == STRATUM_EASY]

    report = dict(
        round=39,
        task='P3_objective_geometric_stratification_test_locked',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        prereg_lock_file=str(PREREG_LOCK_PATH),
        prereg_lock_sha256=sha(PREREG_LOCK_PATH),
        prereg_locked_wall_ns=int(lock['prereg_locked_wall_ns']),
        goalgate_file=str(gg_path),
        goalgate_sha256=gg_sha,
        testlog_path=str(testlog_path),
        zero_run_results_used=True,
        rule=dict(
            name='direct_joint_path_5cm_occupied_lattice_clearance',
            hard_condition='direct_min_clearance_m <= 0.0',
            easy_condition='direct_min_clearance_m > 0.0',
            direct_samples=DIRECT_SAMPLES,
            voxel_size_m=VOXEL_SIZE_M,
            voxel_radius_m=VOXEL_RADIUS_M,
            floor_included=True,
            fixed_mount_mask_ignored=True,
            goal_endpoint='clamp(q_goal, NATIVE_LIMITS)',
        ),
        frozen_geometry=dict(
            d1_geometry_so=str(D1_GEOMETRY_SO),
            d1_geometry_so_sha256=geom.lib_sha256,
            collision_urdf=str(COLLISION_URDF),
            collision_urdf_sha256=geom.urdf_sha256,
            fixed_mount_mask=str(MASKFILE),
            fixed_mount_mask_sha256=geom.mask_sha256,
        ),
        admitted_scenes_count=len(rows),
        excluded_scenes_count=len(excluded_rows),
        counts=dict(Hard=len(hard_scenes), Easy=len(easy_scenes)),
        hard_scenes=hard_scenes,
        easy_scenes=easy_scenes,
        stratum_by_layout={str(r['layout']): r['stratum'] for r in rows},
        excluded_scenes=excluded_rows,
        scenes=rows,
        program_sha256=sha(Path(__file__)),
    )
    out_path = Path(output_path) if output_path else (OUT / 'PREREG/test_strata_locked.json')
    save(out_path, report)
    print(
        f'STRATIFY_TEST_LOCKED admitted={len(rows)} Hard={len(hard_scenes)} Easy={len(easy_scenes)} '
        f'excluded={len(excluded_rows)} out={out_path} sha={sha(out_path)}',
        flush=True,
    )
    return report


def main():
    ap = argparse.ArgumentParser(description='Round 39 P3 Objective Geometric Stratification (0 run results)')
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--verify-dev', action='store_true', help='Verify 10/10 match on 10 dev scenes ONLY')
    group.add_argument('--screen-test', action='store_true', help='Stratify admitted test scenes AFTER PREREG lock')
    ap.add_argument('--goalgate', type=str, default='', help='Optional path to GOALGATE test screening JSON')
    ap.add_argument('--output', type=str, default='', help='Optional output JSON path')
    args = ap.parse_args()

    if args.verify_dev:
        verify_dev(output_path=args.output or None)
    elif args.screen_test:
        screen_test(goalgate_path=args.goalgate or None, output_path=args.output or None)


if __name__ == '__main__':
    main()
