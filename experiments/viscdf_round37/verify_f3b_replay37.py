"""Round 37 P3 F3b 16-map offline replay parity check against Round 36 F3-0b.

Invokes f3b_rrt_bridge_node.py's actual FrozenRRTGeometry and optimistic_rrt_connect
on all 16 Round 36 online partial maps (6, 19, 26, 39, 1061, 1191, 1192, 1393 at
3s and 10s) with budget=0.5 s and exact F3-0b seeds (SEED + layout), verifying
16/16 parity against STUDY/viscdf_round36/F3_0b/results.json AND bit-identical
waypoints against f3_0b_optimistic36.optimistic_search.
"""
import importlib.util
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError:
    import types

    class _ExactNumpyKDTree:
        def __init__(self, pts):
            self._pts = np.asarray(pts, dtype=np.float64)

        def query(self, p):
            d = np.linalg.norm(self._pts - np.asarray(p, dtype=np.float64), axis=1)
            i = int(np.argmin(d))
            return float(d[i]), i

    cKDTree = _ExactNumpyKDTree
    _sp = types.ModuleType('scipy')
    _sps = types.ModuleType('scipy.spatial')
    _sps.cKDTree = _ExactNumpyKDTree
    _sp.spatial = _sps
    sys.modules['scipy'] = _sp
    sys.modules['scipy.spatial'] = _sps

CODE = Path(__file__).resolve().parent
for _p in reversed((
    CODE,
    CODE.parent / 'viscdf_round36',
    CODE.parent / 'viscdf_round35',
    CODE.parent / 'viscdf_round34',
    CODE.parent / 'viscdf_round33',
    CODE.parent / 'viscdf_round32',
)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common37 import OUT, R36, SEED, beijing_now, read, save, sha
from f3_0b_optimistic36 import evaluate_path, optimistic_search as f3_0b_search
from map_resolution import FrozenGeometry as RefFrozenGeometry, Roadmap, prepare_lattice
from maps36 import historical_windows, snapshots
from physical_clearance import Geometry as PhysicalGeometry
from routes36 import layouts


def load_f3b_module():
    path = CODE / 'f3b_rrt_bridge_node.py'
    spec = importlib.util.spec_from_file_location('f3b_rrt_bridge_node', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['f3b_rrt_bridge_node'] = mod
    spec.loader.exec_module(mod)
    assert Path(mod.__file__).resolve() == path.resolve()
    return mod


def run():
    if os.environ.get('OMP_NUM_THREADS') != '1' or os.environ.get('OPENBLAS_NUM_THREADS') != '1':
        raise RuntimeError('Set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 before running')

    f3b = load_f3b_module()
    f3b_geom = f3b.FrozenRRTGeometry()
    # d1_geometry.so has process-global static Pinocchio state, so reuse f3b_geom
    # (which exposes the identical .lib/.limits/.metric ABI) for Roadmap & F3-0b rerun.
    ref_geom = f3b_geom
    phys_geom = PhysicalGeometry()
    _, _, grid, mask = prepare_lattice(1)

    ref_results_path = R36 / 'F3_0b/results.json'
    ref_results = read(ref_results_path)
    ref_by_key = {}
    for row in ref_results['rows']:
        t05 = next(t for t in row['trials'] if abs(float(t['limit_s']) - 0.5) < 1e-9)
        ref_by_key[(int(row['layout']), int(row['elapsed_s']))] = (row, t05)

    items = {r['index']: r for r in layouts()}
    gt_roads = {}
    rows = []

    for index, root, tag in historical_windows():
        item = items[index]
        if index not in gt_roads:
            gt_roads[index] = Roadmap(ref_geom, item['obstacles'], 1)
        gt_road = gt_roads[index]

        route = read(R36 / f'H2/routes/{index}.json')
        start, goal_raw = np.asarray(route['route']['route_q'], dtype=float)[[0, -1]]
        goal_clamped_ref = np.clip(goal_raw, f3b.LO_NATIVE, f3b.HI_NATIVE)

        for elapsed, labels, evidence in snapshots(root, tag):
            if elapsed not in (3, 10):
                continue
            if labels is None:
                raise RuntimeError(f'Missing snapshot for layout={index} t={elapsed}s')

            xyz_occ = np.ascontiguousarray(grid[(labels == 2) & ~mask], dtype=float)
            xyz_obs = np.ascontiguousarray(grid[(labels != 0) & ~mask], dtype=float)
            obs_tree = cKDTree(xyz_obs)
            seed = SEED + index

            # Run F3b's actual planner function (passes raw goal; F3b clamps internally)
            res_f3b, knots_f3b = f3b.optimistic_rrt_connect(
                f3b_geom, xyz_occ, start, goal_raw, budget_s=0.5, seed=seed
            )
            # Also run F3-0b's search directly to verify bit-identical waypoints
            res_orig, knots_orig = f3_0b_search(
                ref_geom, xyz_occ, start, goal_clamped_ref, f3b.LO_NATIVE, f3b.HI_NATIVE, 0.5, seed
            )

            ref_row, ref_t05 = ref_by_key[(int(index), int(elapsed))]
            ref_ev = ref_t05['evaluation']

            ev_f3b = None
            val_res = None
            max_knot_diff = None
            knots_bit_identical = False
            if res_f3b['success'] and knots_f3b is not None:
                ev_f3b = evaluate_path(
                    ref_geom, phys_geom, item, knots_f3b, labels, grid, mask, gt_road, obs_tree
                )
                val_res = f3b.validate_route_against_occupied(
                    f3b_geom, xyz_occ, knots_f3b, start_idx=0, budget_s=0.35
                )
                assert val_res['valid'], f'F3b own route failed self-validation on {index}_{elapsed}s: {val_res}'
                if knots_orig is not None and len(knots_orig) == len(knots_f3b):
                    arr_a = np.asarray(knots_f3b, dtype=np.float64)
                    arr_b = np.asarray(knots_orig, dtype=np.float64)
                    max_knot_diff = float(np.max(np.abs(arr_a - arr_b)))
                    knots_bit_identical = bool(np.array_equal(arr_a, arr_b))

            margin_diff = (
                abs(float(res_f3b['margin_m']) - float(ref_t05['margin_m']))
                if (res_f3b['margin_m'] is not None and ref_t05['margin_m'] is not None)
                else (0.0 if res_f3b['margin_m'] == ref_t05['margin_m'] else math.inf)
            )
            unk_diff = (
                abs(
                    float(ev_f3b['unknown_voxel_sample_fraction'])
                    - float(ref_ev['unknown_voxel_sample_fraction'])
                )
                if (ev_f3b is not None and ref_ev is not None)
                else (0.0 if ev_f3b == ref_ev else math.inf)
            )

            matched = bool(
                res_f3b['success'] == ref_t05['success']
                and res_f3b['reason'] == ref_t05['reason']
                and res_f3b['queries'] == res_orig['queries']
                and (ev_f3b is not None) == (ref_ev is not None)
                and (
                    ev_f3b is None
                    or (
                        ev_f3b['path_knots'] == ref_ev['path_knots']
                        and ev_f3b['dense_samples'] == ref_ev['dense_samples']
                        and ev_f3b['gt_feasible'] == ref_ev['gt_feasible']
                        and ev_f3b['gt_physical_collision_free'] == ref_ev['gt_physical_collision_free']
                        and unk_diff <= 1e-12
                    )
                )
                and margin_diff <= 1e-12
                and knots_bit_identical
            )

            row_out = dict(
                layout=int(index),
                elapsed_s=int(elapsed),
                seed=int(seed),
                occupied_count=int(len(xyz_occ)),
                goal_clamped=bool(res_f3b['goal_clamped']),
                matched_f3_0b=matched,
                knots_bit_identical=knots_bit_identical,
                max_knot_abs_diff=max_knot_diff,
                margin_abs_diff=float(margin_diff),
                unknown_frac_abs_diff=float(unk_diff),
                queries_same_env_exact_match=bool(res_f3b['queries'] == res_orig['queries']),
                queries_diff_vs_r36_archive=int(res_f3b['queries'] - ref_t05['queries']),
                f3b=dict(
                    success=bool(res_f3b['success']),
                    reason=res_f3b['reason'],
                    wall_s=float(res_f3b['wall_s']),
                    queries=int(res_f3b['queries']),
                    margin_m=res_f3b['margin_m'],
                    path_knots=None if ev_f3b is None else int(ev_f3b['path_knots']),
                    gt_feasible=None if ev_f3b is None else bool(ev_f3b['gt_feasible']),
                    gt_physical_collision_free=(
                        None if ev_f3b is None else bool(ev_f3b['gt_physical_collision_free'])
                    ),
                    unknown_voxel_sample_fraction=(
                        None if ev_f3b is None else float(ev_f3b['unknown_voxel_sample_fraction'])
                    ),
                    self_validation_valid=None if val_res is None else bool(val_res['valid']),
                    self_validation_wall_s=None if val_res is None else float(val_res['wall_s']),
                ),
                f3_0b_ref=dict(
                    success=bool(ref_t05['success']),
                    reason=ref_t05['reason'],
                    wall_s=float(ref_t05['wall_s']),
                    queries=int(ref_t05['queries']),
                    margin_m=ref_t05['margin_m'],
                    path_knots=None if ref_ev is None else int(ref_ev['path_knots']),
                    gt_feasible=None if ref_ev is None else bool(ref_ev['gt_feasible']),
                    gt_physical_collision_free=(
                        None if ref_ev is None else bool(ref_ev['gt_physical_collision_free'])
                    ),
                    unknown_voxel_sample_fraction=(
                        None if ref_ev is None else float(ref_ev['unknown_voxel_sample_fraction'])
                    ),
                ),
                direct_f3_0b_rerun_wall_s=float(res_orig['wall_s']),
                map=evidence,
            )
            rows.append(row_out)
            print(
                f"F3b_REPLAY layout={index:4d} t={elapsed:2d}s match={matched} bit_eq={knots_bit_identical} "
                f"reason={res_f3b['reason']:17s} wall={res_f3b['wall_s']:.4f}s (ref={ref_t05['wall_s']:.4f}s) "
                f"val={val_res['wall_s'] if val_res else 0:.4f}s knots={row_out['f3b']['path_knots']} "
                f"q={res_f3b['queries']} gt={row_out['f3b']['gt_feasible']}",
                flush=True,
            )

    rows.sort(key=lambda r: (r['layout'] >= 1000, r['layout'], r['elapsed_s']))
    matched_count = sum(1 for r in rows if r['matched_f3_0b'])
    bit_eq_count = sum(1 for r in rows if r['knots_bit_identical'])
    walls = [r['f3b']['wall_s'] for r in rows]
    val_walls = [r['f3b']['self_validation_wall_s'] for r in rows if r['f3b']['self_validation_wall_s'] is not None]

    report = dict(
        round=37,
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        budget_s=0.5,
        seed_base=SEED,
        map_count=len(rows),
        matched_f3_0b_count=matched_count,
        bit_identical_waypoints_count=bit_eq_count,
        all_16_matched=bool(len(rows) == 16 and matched_count == 16 and bit_eq_count == 16),
        found_count=sum(1 for r in rows if r['f3b']['success']),
        gt_5cm_guard_feasible_count=sum(1 for r in rows if r['f3b']['gt_feasible']),
        gt_physical_collision_free_count=sum(1 for r in rows if r['f3b']['gt_physical_collision_free']),
        wall_s_min=float(min(walls)),
        wall_s_median=float(np.median(walls)),
        wall_s_p99=float(np.percentile(walls, 99)),
        wall_s_max=float(max(walls)),
        self_validation_wall_s_median=float(np.median(val_walls)),
        self_validation_wall_s_max=float(max(val_walls)),
        f3b_bridge_script=str(CODE / 'f3b_rrt_bridge_node.py'),
        f3b_bridge_sha256=sha(CODE / 'f3b_rrt_bridge_node.py'),
        f3_0b_results_ref=str(ref_results_path),
        f3_0b_results_ref_sha256=sha(ref_results_path),
        python_executable=sys.executable,
        numpy_version=np.__version__,
        torch_version=f3b_geom.torch.__version__,
        program_sha256=sha(Path(__file__)),
        rows=rows,
    )

    out_path = OUT / 'P3/f3b_16map_replay.json'
    save(out_path, report)
    print(
        f"R37_F3B_16MAP_REPLAY matched={matched_count}/{len(rows)} bit_eq={bit_eq_count}/{len(rows)} "
        f"wall_min={report['wall_s_min']:.4f}s wall_p50={report['wall_s_median']:.4f}s "
        f"wall_max={report['wall_s_max']:.4f}s val_max={report['self_validation_wall_s_max']:.4f}s "
        f"sha={sha(out_path)}",
        flush=True,
    )
    if not report['all_16_matched']:
        raise RuntimeError(f'F3b 16-map replay parity FAILED: {matched_count}/16 matched, {bit_eq_count}/16 bit-identical')


if __name__ == '__main__':
    run()
