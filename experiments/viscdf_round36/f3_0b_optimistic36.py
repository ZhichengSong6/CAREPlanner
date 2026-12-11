"""Round 36 P6 F3-0b offline optimistic search (OCCUPIED-only, native joint limits).

Strictly offline analysis only: does not enter any build tree or online run.
"""
import math
import os
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common36 import OUT, SEED, read, save, sha
from layout35 import samples as dense_samples
from map_resolution import FrozenGeometry, Roadmap, occupied_lattice, prepare_lattice
from maps36 import historical_windows, snapshots
from physical_clearance import Geometry as PhysicalGeometry
from routes36 import layouts

DEADLINES = (0.5, 2.0, 10.0)
STEP = 0.18
RADIUS = 0.05 * math.sqrt(3.0) / 2.0
NATIVE_MARGIN = 0.01
VBC_UNKNOWN_M = 0.020
LABEL_NAMES = {0: 'UNKNOWN', 1: 'FREE', 2: 'OCCUPIED'}


class DeadlineReached(Exception):
    pass


class OptimisticLatticeCheck(Roadmap):
    def __init__(self, geometry, xyz_occ, deadline):
        self.geom = geometry
        self.xyz = xyz_occ
        self.deadline = deadline
        self.radius = RADIUS
        self.cache = {}
        self.edges = {}

    def metric(self, q):
        if time.perf_counter() >= self.deadline:
            raise DeadlineReached
        if len(self.xyz) == 0:
            return (math.inf, None, -1, -1)
        return super().metric(q)


class Tree:
    def __init__(self, root):
        self.nodes = [root.copy()]
        self.parent = [-1]
        self.margins = [math.inf]

    def add(self, sample, guard):
        i = int(np.argmin(np.linalg.norm(np.asarray(self.nodes) - sample, axis=1)))
        parent = self.nodes[i]
        delta = sample - parent
        distance = float(np.linalg.norm(delta))
        if distance <= 1e-10:
            return i, True
        q = sample if distance <= STEP else parent + delta * (STEP / distance)
        margin = guard.edge(parent, q)
        if margin is None:
            return None, False
        self.nodes.append(q)
        self.parent.append(i)
        self.margins.append(min(self.margins[i], margin))
        return len(self.nodes) - 1, distance <= STEP

    def path_from_root(self, idx):
        chain = []
        cur = idx
        while cur != -1:
            chain.append(self.nodes[cur])
            cur = self.parent[cur]
        chain.reverse()
        return chain


def optimistic_search(geometry, xyz_occ, start, goal, lo_native, hi_native, limit, seed):
    begin = time.perf_counter()
    guard = OptimisticLatticeCheck(geometry, xyz_occ, begin + limit)
    rng = np.random.default_rng(seed)
    result = dict(success=False, reason='budget', margin_m=None)
    path_knots = None
    try:
        for name, q in [('start', start), ('goal', goal)]:
            clearance, learned, *_ = guard.metric(q)
            result[name + '_geometry_margin_m'] = None if math.isinf(clearance) else float(clearance)
            result[name + '_learned'] = None if learned is None else float(learned)
            if clearance < 0 or (learned is not None and learned < 0.01):
                result['reason'] = f'{name}_guard_rejected'
                break
        if result['reason'] == 'budget':
            margin = guard.edge(start, goal)
            if margin is not None:
                result.update(success=True, reason='certified_direct', margin_m=float(margin))
                path_knots = [start.copy(), goal.copy()]
            else:
                a, b = Tree(start), Tree(goal)
                a_is_start = True
                while time.perf_counter() < guard.deadline:
                    sample = b.nodes[0] if rng.random() < 0.15 else rng.uniform(lo_native, hi_native)
                    i, _ = a.add(sample, guard)
                    if i is not None:
                        while True:
                            j, reached = b.add(a.nodes[i], guard)
                            if j is None or reached:
                                break
                        if reached:
                            result.update(
                                success=True,
                                reason='certified_connect',
                                margin_m=float(min(a.margins[i], b.margins[j])),
                            )
                            if a_is_start:
                                p_start = a.path_from_root(i)
                                p_goal = b.path_from_root(j)
                            else:
                                p_start = b.path_from_root(j)
                                p_goal = a.path_from_root(i)
                            # p_goal[-1] equals p_start[-1] (the connection state)
                            path_knots = p_start + list(reversed(p_goal[:-1]))
                            break
                    a, b = b, a
                    a_is_start = not a_is_start
    except DeadlineReached:
        pass

    elapsed = time.perf_counter() - begin
    if elapsed > limit and result['success']:
        result.update(success=False, reason='completed_after_limit', margin_m=None)
        path_knots = None

    return dict(result, wall_s=float(elapsed), limit_s=float(limit), queries=len(guard.cache), seed=int(seed)), path_knots


def evaluate_path(geometry, phys_geom, item, path_knots, labels, grid, mask, gt_road, obs_tree):
    """Evaluate a found optimistic path against online UNKNOWN voxels and offline ground truth."""
    knots = np.asarray(path_knots, dtype=float)
    dense = dense_samples(knots)
    n_samples = len(dense)

    # Joint-space cumulative arc length (L2) for normalized position in [0, 1]
    if n_samples > 1:
        seg_lens = np.linalg.norm(np.diff(dense, axis=0), axis=1)
        cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum_len[-1])
        arc_pos = (cum_len / total_len) if total_len > 1e-12 else np.linspace(0.0, 1.0, n_samples)
    else:
        arc_pos = np.array([0.0])

    # 1. Fraction of dense path sample points intersecting UNKNOWN voxels
    xyz_unk = np.ascontiguousarray(grid[(labels == 0) & ~mask], dtype=float)
    unk_voxel_hits = 0
    unk_vbc20_hits = 0
    if len(xyz_unk):
        dist = np.empty(len(xyz_unk), dtype=np.float32)
        owner = np.empty(len(xyz_unk), dtype=np.int32)
        for q in dense:
            if geometry.lib.d1_centers(np.ascontiguousarray(q, float), xyz_unk, len(xyz_unk), dist, owner):
                raise RuntimeError('UNKNOWN distance evaluation failed')
            dmin = float(dist.min())
            if dmin < RADIUS:
                unk_voxel_hits += 1
            if dmin <= VBC_UNKNOWN_M + 1e-12:
                unk_vbc20_hits += 1

    # 2. Ground-truth 5 cm guard check (FrozenGeometry + real scene boxes + floor + GCDF)
    gt_min_clearance = math.inf
    gt_min_gcdf = math.inf
    gt_geom_feasible = True
    gt_feasible = True
    first_infeasible = None

    # Map occupied ground-truth voxel coords back to lattice index to read online label
    grid_origin = np.array([-0.95, -0.95, 0.0])

    for i, q in enumerate(dense):
        clearance, learned, nearest, owner_idx = gt_road.metric(q)
        if clearance < gt_min_clearance:
            gt_min_clearance = float(clearance)
        if learned is not None and learned < gt_min_gcdf:
            gt_min_gcdf = float(learned)
        geom_bad = clearance < 0.0
        gcdf_bad = (learned is not None and learned < 0.01)
        if geom_bad:
            gt_geom_feasible = False
        if geom_bad or gcdf_bad:
            gt_feasible = False
            if first_infeasible is None:
                p_collide = gt_road.xyz[nearest]
                ijk = np.rint((p_collide - grid_origin) / 0.05).astype(int)
                flat_id = int((ijk[0] * 38 + ijk[1]) * 23 + ijk[2])
                online_lbl = int(labels[flat_id]) if 0 <= flat_id < len(labels) else -1
                dist_obs, _ = obs_tree.query(p_collide)
                link_name = geometry.lib.d1_link_name(int(owner_idx)).decode()
                first_infeasible = dict(
                    sample_index=int(i),
                    sample_fraction=float(i / max(1, n_samples - 1)),
                    normalized_arc_position=float(arc_pos[i]),
                    reason='occupied_collision' if geom_bad else 'gcdf_margin',
                    gt_clearance_m=float(clearance),
                    gt_learned=None if learned is None else float(learned),
                    colliding_link=link_name,
                    colliding_voxel_xyz=p_collide.tolist(),
                    colliding_voxel_online_label=LABEL_NAMES.get(online_lbl, str(online_lbl)),
                    dist_to_observed_region_m=float(dist_obs),
                )

    # 3. Exact continuous physical clearance (libFCL against real boxes + ground)
    world_desc = dict(
        boxes=[dict(name=f'box_{k}', center=b['center_m'], size=b['size_m']) for k, b in enumerate(item['obstacles'])],
        ground_plane_z=0.0,
    )
    names, phys_vals, phys_witness = phys_geom.distances(np.ascontiguousarray(dense, dtype=float), world_desc)
    phys_min_per_sample = phys_vals.min(axis=1)
    phys_min_idx = int(phys_min_per_sample.argmin())
    phys_min_obj_col = int(phys_vals[phys_min_idx].argmin())
    phys_min_m = float(phys_min_per_sample[phys_min_idx])
    phys_first_lt5 = np.flatnonzero(phys_min_per_sample < 0.005)
    phys_first_col = np.flatnonzero(phys_min_per_sample <= 0.0)

    return dict(
        path_knots=int(len(knots)),
        dense_samples=int(n_samples),
        unknown_voxel_sample_fraction=float(unk_voxel_hits / n_samples),
        unknown_vbc20mm_sample_fraction=float(unk_vbc20_hits / n_samples),
        unknown_voxel_samples=int(unk_voxel_hits),
        unknown_vbc20mm_samples=int(unk_vbc20_hits),
        gt_feasible=bool(gt_feasible),
        gt_geom_feasible=bool(gt_geom_feasible),
        gt_min_clearance_m=float(gt_min_clearance),
        gt_min_gcdf=None if math.isinf(gt_min_gcdf) else float(gt_min_gcdf),
        first_infeasible=first_infeasible,
        gt_physical_min_m=phys_min_m,
        gt_physical_min_object=names[phys_min_obj_col],
        gt_physical_min_link=phys_geom.links[int(phys_witness[phys_min_idx, phys_min_obj_col])],
        gt_physical_collision_free=bool(len(phys_first_col) == 0),
        gt_physical_ge_5mm=bool(len(phys_first_lt5) == 0),
        gt_physical_first_collision_arc_pos=None if len(phys_first_col) == 0 else float(arc_pos[int(phys_first_col[0])]),
    )


def run():
    if os.environ.get('OMP_NUM_THREADS') != '1' or os.environ.get('OPENBLAS_NUM_THREADS') != '1':
        raise RuntimeError('Set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 before running')

    out_dir = OUT / 'F3_0b'
    rows_dir = out_dir / 'rows'
    rows_dir.mkdir(parents=True, exist_ok=True)

    geometry = FrozenGeometry()
    phys_geom = PhysicalGeometry()
    _, _, grid, mask = prepare_lattice(1)

    lo_native = geometry.limits[:, 0] + NATIVE_MARGIN
    hi_native = geometry.limits[:, 1] - NATIVE_MARGIN

    protocol = dict(
        wall_ns=time.time_ns(),
        offline_only=True,
        not_in_any_build_tree=True,
        budgets_s=list(DEADLINES),
        seed_base=SEED,
        step_rad=STEP,
        goal_bias=0.15,
        joint_limits='native execution limits [lo + 0.01, hi - 0.01]',
        native_joint_margin_rad=NATIVE_MARGIN,
        goal_clamping_policy=(
            'Clamp q_goal to [lo+0.01, hi-0.01] for search target when task endpoint touches URDF bound '
            '(task 026 wrist_joint1=+3.14 -> +3.13, delta=0.01 rad); all sampled states strictly inside native limits.'
        ),
        optimistic_obstacle_rule='Only OCCUPIED (label==2 & ~mask) is solid; UNKNOWN (label==0) treated as passable.',
        unknown_fraction_primary='Fraction of <=1 deg L1 dense samples whose swept arm intersects any UNKNOWN 5 cm circumsphere (d < RADIUS=0.043301 m).',
        unknown_fraction_secondary='Fraction of dense samples within 20 mm VBC threshold of any UNKNOWN voxel center.',
        ground_truth_primary='Frozen 5 cm native occupied lattice + floor (Roadmap factor=1) + frozen GCDF >= 0.01.',
        ground_truth_secondary='Exact continuous libFCL physical clearance to real scene boxes and z=0 floor.',
        first_infeasible_distance_definition=(
            'Euclidean workspace distance (m) from the colliding ground-truth occupied voxel center at the first '
            'infeasible dense sample along the path to the nearest observed voxel center (FREE union OCCUPIED, ~mask) '
            'at that map snapshot timestamp.'
        ),
        program_sha256=sha(Path(__file__)),
    )
    save(out_dir / 'protocol.json', protocol)

    items = {r['index']: r for r in layouts()}
    gt_roads = {}
    records = []

    for index, root, tag in historical_windows():
        item = items[index]
        if index not in gt_roads:
            gt_roads[index] = Roadmap(geometry, item['obstacles'], 1)
        gt_road = gt_roads[index]
        route = read(OUT / f'H2/routes/{index}.json')
        start, goal_raw = np.asarray(route['route']['route_q'], dtype=float)[[0, -1]]
        if np.any(start < lo_native) or np.any(start > hi_native):
            raise RuntimeError(f'Start state outside native limits in layout {index}')
        goal_search = np.clip(goal_raw, lo_native, hi_native)
        goal_clamped = bool(np.any(goal_search != goal_raw))
        goal_clamp_linf = float(np.max(np.abs(goal_search - goal_raw)))

        for elapsed, labels, evidence in snapshots(root, tag):
            if elapsed not in (3, 10):
                continue
            if labels is None:
                raise RuntimeError(f'Missing snapshot for layout={index} t={elapsed}s')
            xyz_occ = np.ascontiguousarray(grid[(labels == 2) & ~mask], dtype=float)
            xyz_obs = np.ascontiguousarray(grid[(labels != 0) & ~mask], dtype=float)
            obs_tree = cKDTree(xyz_obs)

            trials = []
            for budget in DEADLINES:
                res, path_knots = optimistic_search(
                    geometry, xyz_occ, start, goal_search, lo_native, hi_native, budget, SEED + index
                )
                if res['success'] and path_knots is not None:
                    ev = evaluate_path(
                        geometry, phys_geom, item, path_knots, labels, grid, mask, gt_road, obs_tree
                    )
                else:
                    ev = None
                trials.append(dict(res, evaluation=ev))

            row = dict(
                layout=index,
                source_scene=item['source_scene'],
                variant=item.get('target'),
                elapsed_s=elapsed,
                kind=f'{elapsed}s',
                map=evidence,
                map_counts=dict(
                    occupied=int(((labels == 2) & ~mask).sum()),
                    free=int(((labels == 1) & ~mask).sum()),
                    unknown=int(((labels == 0) & ~mask).sum()),
                ),
                goal_clamped=goal_clamped,
                goal_clamp_linf_rad=goal_clamp_linf,
                trials=trials,
            )
            save(rows_dir / f'{index}_{elapsed}s.json', row)
            records.append(row)
            summary_str = ' | '.join(
                f'{t["limit_s"]}s:{"OK" if t["success"] else t["reason"]}({t["wall_s"]:.2f}s'
                + (
                    f',unk={t["evaluation"]["unknown_voxel_sample_fraction"]:.2f},gt={"Y" if t["evaluation"]["gt_feasible"] else "N"},'
                    f'clr={t["evaluation"]["gt_min_clearance_m"]*1000:+.1f}mm'
                    + (
                        f',fail@{t["evaluation"]["first_infeasible"]["normalized_arc_position"]:.2f}/d_obs={t["evaluation"]["first_infeasible"]["dist_to_observed_region_m"]:.3f}m'
                        if t['evaluation']['first_infeasible']
                        else ''
                    )
                    if t['evaluation']
                    else ''
                )
                + ')'
                for t in trials
            )
            print(f'F3_0b layout={index:4d} t={elapsed:2d}s: {summary_str}', flush=True)

    # Sort deterministically: originals (6,19,26,39) then variants (1061,1191,1192,1393), 3s then 10s
    order_key = lambda r: (r['layout'] >= 1000, r['layout'], r['elapsed_s'])
    records.sort(key=order_key)

    rollups = []
    for budget in DEADLINES:
        vals = [t for r in records for t in r['trials'] if t['limit_s'] == budget]
        found = [t for t in vals if t['success']]
        gt_ok = [t for t in found if t['evaluation']['gt_feasible']]
        phys_ok = [t for t in found if t['evaluation']['gt_physical_collision_free']]
        rollups.append(dict(
            budget_s=budget,
            maps=len(vals),
            found=len(found),
            gt_5cm_guard_feasible=len(gt_ok),
            gt_physical_collision_free=len(phys_ok),
            wall_s_p50_p99=np.percentile([t['wall_s'] for t in vals], [50, 99]).tolist(),
            unknown_voxel_frac_median=float(np.median([t['evaluation']['unknown_voxel_sample_fraction'] for t in found])) if found else None,
        ))

    results = dict(
        wall_ns=time.time_ns(),
        offline_only=True,
        not_in_any_build_tree=True,
        map_count=len(records),
        total_runs=sum(len(r['trials']) for r in records),
        protocol_sha256=sha(out_dir / 'protocol.json'),
        program_sha256=sha(Path(__file__)),
        rollups=rollups,
        rows=records,
    )
    save(out_dir / 'results.json', results)
    print('F3_0B_RESULTS_SHA', sha(out_dir / 'results.json'), flush=True)
    for ru in rollups:
        print('ROLLUP', ru, flush=True)


if __name__ == '__main__':
    run()
