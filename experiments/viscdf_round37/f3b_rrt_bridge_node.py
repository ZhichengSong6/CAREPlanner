#!/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python
"""Online F3b Optimistic RRT-Connect Guidance Bridge (Round 37 P3).

Combines the exact Round 36 F3-0b optimistic RRT-Connect planner (OCCUPIED-only
obstacles excluding the 22 fixed-mount mask cells, UNKNOWN treated as potentially
passable, native joint limits [lo+0.01, hi-0.01], clamped goal, 0.5 s bounded
single-thread CPU budget) with the fixed Round 37 KM-R receding-waypoint bridge
interface (monotonic nearest-L2 reached_index, lookahead route_index, 2-point
[measured_q, route_q[route_index]] publication onto /care_planner/task_trajectory,
handoff to nominal trajectory at L-inf <= 0.15 rad or reached_index >= last_idx).

Replan triggers (all executed non-blocking on a dedicated worker thread):
  1. startup: first frame once joint state, nominal task trajectory (q_goal),
     and initial /care_planner/confidence_map/points are available.
  2. occupied_invalidation: incoming /care_planner/confidence_map/points adds
     new OCCUPIED voxels colliding with the remaining active guidance route
     (from reached_index to end) under the exact same OCCUPIED guard.
  3. stall_2s: continuous >= 2.0 s sim time with no progress (joint displacement
     < 0.03 rad L-inf, no reached_index advancement, and no goal-distance
     reduction >= 0.03 rad L-inf) while not yet within handoff tolerance of goal,
     respecting a 2.0 s post-replan cooldown.

NOLEAK contract:
  Never opens or queries any .world, .sdf, scenes.json, generated_scene_binding.json,
  km_initial_lattice.bin, or ground-truth scene/manifest file. Reads ONLY live ROS
  topics (/care_planner/confidence_map/points, /care_arm/joint_states,
  /care_planner/kmr_nominal_task_trajectory, /care_planner/c4_4/regime_summary,
  /care_planner/ee_target_pose) and frozen robot/GCDF assets (d1_geometry.so,
  Arm_with_self_filter_collision.urdf, cdf_25mm_v2/model.pt,
  phase_e_fixed_mount_voxels.json).
"""
import os

# Enforce single-threaded CPU execution before importing NumPy/PyTorch so RRT
# never contends with Gazebo, SCP, or the GPU shadow selector.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('TORCH_NUM_THREADS', '1')

import copy
import ctypes as ct
import hashlib
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Frozen robot / lattice / F3-0b constants
# ---------------------------------------------------------------------------

DEFAULT_JOINT_NAMES = (
    'joint1',
    'joint2',
    'joint3',
    'joint4',
    'wrist_joint1',
    'wrist_joint2',
    'wrist_joint3',
)

URDF_LIMITS = np.array(
    [
        [-3.14, 3.14],
        [-2.30, 2.30],
        [-3.14, 3.14],
        [-2.65, 2.65],
        [-3.14, 3.14],
        [-3.14, 3.14],
        [-1.20, 1.20],
    ],
    dtype=np.float64,
)

NATIVE_MARGIN = 0.01
LO_NATIVE = URDF_LIMITS[:, 0] + NATIVE_MARGIN
HI_NATIVE = URDF_LIMITS[:, 1] - NATIVE_MARGIN

GRID_ORIGIN = np.array([-0.95, -0.95, 0.0], dtype=np.float64)
GRID_RES = 0.05
GRID_SHAPE = (38, 38, 23)

STEP_RAD = 0.18
GOAL_BIAS = 0.15
RADIUS_M = 0.05 * math.sqrt(3.0) / 2.0
EXACT_LIMIT_RAD = math.pi / 180.0
LEARNED_THRESHOLD = 0.01
LEARNED_NEAR_BAND_M = 0.075
LEARNED_MAX_POINTS = 250
DEFAULT_BUDGET_S = 0.5
DEFAULT_SEED_BASE = 2026112620

GCDF_CHECKPOINT_SHA = 'd153c5b08af0d2b8ce12da500fe13d5d0b04cfc0d9ce07a2e6ad4d2dfd93a4e6'
URDF_SHA = '91b37820703833249460c4abbafd043a0f834350487ae104cd6319ab45e6d95a'

PROJECT_ROOT = Path('/home/zhicheng/Project/CAREPlanner')
DEFAULT_D1_GEOMETRY_SO = PROJECT_ROOT / '.runtime_tmp/viscdf_round31/D1/d1_geometry.so'
DEFAULT_GCDF_CHECKPOINT = (
    PROJECT_ROOT
    / 'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime'
    / 'src/care_collision_cdf/checkpoints/cdf_25mm_v2/model.pt'
)
DEFAULT_FIXED_MASK_FILE = (
    PROJECT_ROOT
    / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
    / '612_round11/b/phase_e_fixed_mount_voxels.json'
)
DEFAULT_AVX_TREE = PROJECT_ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree'


def _sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _linf(a, b):
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def _l2(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def load_fixed_mount_mask22(mask_path=None):
    """Load the exact 22 fixed-mount native lattice cell indices."""
    p = Path(
        mask_path
        or os.environ.get('CARE_FIXED_MASK_FILE', '').strip()
        or DEFAULT_FIXED_MASK_FILE
    )
    payload = json.loads(p.read_text(encoding='utf-8'))
    result = set()
    for row in payload['voxels']:
        values = row['index'] if isinstance(row, dict) else row
        if len(values) != 3 or any(not isinstance(v, int) for v in values):
            raise ValueError('Invalid native mask index')
        idx = (int(values[0]), int(values[1]), int(values[2]))
        if any(v < 0 or v >= lim for v, lim in zip(idx, GRID_SHAPE)):
            raise ValueError(f'Mask index outside native lattice: {idx}')
        result.add(idx)
    if len(result) != 22 or len(payload['voxels']) != 22:
        raise ValueError(f'Mask must contain exactly 22 distinct native cells, got {len(result)}')
    return frozenset(result), p, _sha256_file(p)


def resolve_urdf_path(urdf_path=None):
    candidates = []
    if urdf_path:
        candidates.append(Path(urdf_path))
    env_urdf = os.environ.get('CARE_GEOMETRY_URDF', '').strip()
    if env_urdf:
        candidates.append(Path(env_urdf))
    script_dir = Path(__file__).resolve().parent
    # Runtime tree layout: <tree>/src/egocentric_arm_planner/scripts/f3b_rrt_bridge_node.py
    if len(script_dir.parents) >= 3:
        candidates.append(
            script_dir.parents[2] / 'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
        )
        candidates.append(
            script_dir.parents[1] / 'arm_description/urdf/Arm_with_self_filter_collision.urdf'
        )
    candidates.append(DEFAULT_AVX_TREE / 'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f'Arm_with_self_filter_collision.urdf not found in {candidates}')


def resolve_collision_cdf_scripts_dir():
    script_dir = Path(__file__).resolve().parent
    candidates = []
    if len(script_dir.parents) >= 2:
        candidates.append(script_dir.parents[1] / 'care_collision_cdf/scripts')
    if len(script_dir.parents) >= 3:
        candidates.append(script_dir.parents[2] / 'src/care_collision_cdf/scripts')
    candidates.append(DEFAULT_AVX_TREE / 'src/care_collision_cdf/scripts')
    for c in candidates:
        if (c / 'collision_cdf_model.py').is_file():
            return c
    raise FileNotFoundError(f'collision_cdf_model.py not found in {candidates}')


def extract_occupied_from_pointcloud2(msg, mask22_set):
    """Vectorized decode of OCCUPIED (occupancy > 0.5, excluding 22 fixed-mount cells).

    Returns (xyz_occ_float64_contiguous, occupied_key_frozenset) or (None, None) on malformed msg.
    """
    if msg is None or msg.header.frame_id != 'base_link' or msg.height != 1:
        return None, None
    fields = {f.name: f for f in msg.fields}
    names = ('x', 'y', 'z', 'occupancy')
    if any(n not in fields for n in names):
        return None, None
    byte = '>' if msg.is_bigendian else '<'
    try:
        dtype = np.dtype(
            dict(
                names=list(names),
                formats=[byte + 'f4'] * 4,
                offsets=[fields[n].offset for n in names],
                itemsize=msg.point_step,
            )
        )
        arr = np.frombuffer(msg.data, dtype=dtype, count=msg.width)
        occ_mask = arr['occupancy'] > 0.5
        if not np.any(occ_mask):
            return np.empty((0, 3), dtype=np.float64), frozenset()
        pts = np.column_stack((arr['x'][occ_mask], arr['y'][occ_mask], arr['z'][occ_mask])).astype(
            np.float64
        )
        if not np.isfinite(pts).all():
            return None, None
        ijk = np.rint((pts - GRID_ORIGIN) / GRID_RES).astype(np.int64)
        keys = []
        keep_mask = np.ones(len(pts), dtype=bool)
        for i in range(len(pts)):
            key = (int(ijk[i, 0]), int(ijk[i, 1]), int(ijk[i, 2]))
            if key in mask22_set:
                keep_mask[i] = False
            else:
                keys.append(key)
        xyz_occ = np.ascontiguousarray(pts[keep_mask], dtype=np.float64)
        return xyz_occ, frozenset(keys)
    except (ValueError, KeyError, TypeError):
        return None, None


# ---------------------------------------------------------------------------
# Exact F3-0b FrozenGeometry + OptimisticLatticeGuard + RRT-Connect
# ---------------------------------------------------------------------------


class DeadlineReached(Exception):
    pass


# d1_geometry.so holds process-global static Pinocchio kinematics state (`fk`);
# calling d1_init more than once per process appends duplicate DOFs (nq=14).
_D1_SINGLETON_LOCK = threading.Lock()
_D1_SINGLETON = None  # tuple(so_path_resolved, urdf_path_resolved, lib, primitive_count)


def _load_d1_library_once(d1_so_path, urdf_path):
    global _D1_SINGLETON
    so_res = str(Path(d1_so_path).resolve())
    urdf_res = str(Path(urdf_path).resolve())
    with _D1_SINGLETON_LOCK:
        if _D1_SINGLETON is not None:
            prev_so, prev_urdf, prev_lib, prev_cnt = _D1_SINGLETON
            if prev_so != so_res or prev_urdf != urdf_res:
                raise RuntimeError(
                    f'd1_geometry.so already initialized with ({prev_so}, {prev_urdf}); '
                    f'cannot re-init with ({so_res}, {urdf_res})'
                )
            return prev_lib, prev_cnt
        lib = ct.CDLL(so_res)
        arr = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        f32 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
        i32 = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
        lib.d1_init.argtypes = [ct.c_char_p, ct.c_char_p]
        lib.d1_init.restype = ct.c_int
        lib.d1_error.restype = ct.c_char_p
        lib.d1_centers.argtypes = [arr, arr, ct.c_int, f32, i32]
        lib.d1_centers.restype = ct.c_int
        lib.d1_displacement.argtypes = [arr]
        lib.d1_displacement.restype = ct.c_double
        lib.d1_link_name.argtypes = [ct.c_int]
        lib.d1_link_name.restype = ct.c_char_p

        urdf_bytes = urdf_res.encode('utf-8')
        primitive_count = int(lib.d1_init(urdf_bytes, urdf_bytes))
        if primitive_count != 21:
            raise RuntimeError(f'd1_init failed: {lib.d1_error().decode()}')
        _D1_SINGLETON = (so_res, urdf_res, lib, primitive_count)
        return lib, primitive_count


class FrozenRRTGeometry:
    """Self-contained replica of map_resolution.FrozenGeometry (CPU-only, single-thread)."""

    def __init__(self, d1_so_path=None, urdf_path=None, checkpoint_path=None):
        self.d1_so_path = Path(
            d1_so_path
            or os.environ.get('CARE_F3B_D1_GEOMETRY_SO', '').strip()
            or DEFAULT_D1_GEOMETRY_SO
        )
        self.urdf_path = resolve_urdf_path(urdf_path)
        self.checkpoint_path = Path(
            checkpoint_path
            or os.environ.get('CARE_F3B_GCDF_CHECKPOINT', '').strip()
            or DEFAULT_GCDF_CHECKPOINT
        )

        self.d1_so_sha256 = _sha256_file(self.d1_so_path)
        self.urdf_sha256 = _sha256_file(self.urdf_path)
        self.checkpoint_sha256 = _sha256_file(self.checkpoint_path)

        if self.urdf_sha256 != URDF_SHA:
            raise RuntimeError(f'Frozen URDF SHA mismatch: {self.urdf_sha256} != {URDF_SHA}')
        if self.checkpoint_sha256 != GCDF_CHECKPOINT_SHA:
            raise RuntimeError(
                f'Frozen GCDF checkpoint SHA mismatch: {self.checkpoint_sha256} != {GCDF_CHECKPOINT_SHA}'
            )

        self.lib, self.primitive_count = _load_d1_library_once(self.d1_so_path, self.urdf_path)

        cdf_scripts = str(resolve_collision_cdf_scripts_dir())
        if cdf_scripts not in sys.path:
            sys.path.insert(0, cdf_scripts)
        from collision_cdf_model import CollisionCDF
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        self.torch = torch
        self.network = CollisionCDF(
            str(self.checkpoint_path),
            device='cpu',
            checkpoint_key='5000',
            activation='relu',
        )
        self.limits = URDF_LIMITS.copy()

    def metric(self, q, xyz, radius=RADIUS_M):
        q = np.ascontiguousarray(q, dtype=np.float64)
        d = np.empty(len(xyz), dtype=np.float32)
        owner = np.empty(len(xyz), dtype=np.int32)
        if self.lib.d1_centers(q, xyz, len(xyz), d, owner):
            raise RuntimeError(self.lib.d1_error().decode())
        nearest = int(d.argmin())
        clearance = float(d[nearest]) - radius
        ids = np.flatnonzero(d <= LEARNED_NEAR_BAND_M)
        ids = ids[np.argsort(d[ids], kind='stable')[:LEARNED_MAX_POINTS]]
        learned = None
        if clearance >= 0.0 and len(ids):
            p = np.column_stack((xyz[ids], np.broadcast_to(q, (len(ids), 7)))).astype(np.float32)
            with self.torch.inference_mode():
                learned = float(self.network.model(self.torch.from_numpy(p)).min())
        return clearance, learned, nearest, int(owner[nearest])


class OptimisticLatticeGuard:
    """Exact replica of f3_0b_optimistic36.OptimisticLatticeCheck + map_resolution.Roadmap."""

    def __init__(self, geometry, xyz_occ, deadline):
        self.geom = geometry
        self.xyz = np.ascontiguousarray(xyz_occ, dtype=np.float64).reshape(-1, 3)
        self.deadline = float(deadline)
        self.radius = RADIUS_M
        self.cache = {}
        self.edges = {}

    def metric(self, q):
        if time.perf_counter() >= self.deadline:
            raise DeadlineReached
        if len(self.xyz) == 0:
            return (math.inf, None, -1, -1)
        key = q.tobytes()
        if key not in self.cache:
            self.cache[key] = self.geom.metric(q, self.xyz, self.radius)
        return self.cache[key]

    def edge(self, a, b):
        key = tuple(sorted((a.tobytes(), b.tobytes())))
        if key not in self.edges:
            left, right = self.metric(a), self.metric(b)
            if min(left[0], right[0]) < 0.0 or any(
                m[1] is not None and m[1] < LEARNED_THRESHOLD for m in (left, right)
            ):
                self.edges[key] = None
            else:
                self.edges[key] = self.certify(a, b, left, right, 0)
        return self.edges[key]

    def certify(self, a, b, left, right, depth):
        delta = np.ascontiguousarray(b - a, dtype=np.float64)
        bound = self.geom.lib.d1_displacement(delta) / 2.0
        lower = min(left[0], right[0]) - bound - 1e-7
        if np.sum(np.abs(delta)) <= EXACT_LIMIT_RAD and lower >= 0.0:
            return lower
        if depth >= 17:
            return lower if np.sum(np.abs(delta)) <= EXACT_LIMIT_RAD and lower >= 0.0 else None
        middle = (a + b) / 2.0
        mid = self.metric(middle)
        if mid[0] < 0.0 or (mid[1] is not None and mid[1] < LEARNED_THRESHOLD):
            return None
        lo = self.certify(a, middle, left, mid, depth + 1)
        if lo is None:
            return None
        hi = self.certify(middle, b, mid, right, depth + 1)
        return min(lo, hi) if hi is not None else None


class RRTTree:
    """Exact replica of f3_0b_optimistic36.Tree."""

    def __init__(self, root):
        self.nodes = [root.copy()]
        self.parent = [-1]
        self.margins = [math.inf]

    def add(self, sample, guard, step_rad=STEP_RAD):
        i = int(np.argmin(np.linalg.norm(np.asarray(self.nodes) - sample, axis=1)))
        parent = self.nodes[i]
        delta = sample - parent
        distance = float(np.linalg.norm(delta))
        if distance <= 1e-10:
            return i, True
        q = sample if distance <= step_rad else parent + delta * (step_rad / distance)
        margin = guard.edge(parent, q)
        if margin is None:
            return None, False
        self.nodes.append(q)
        self.parent.append(i)
        self.margins.append(min(self.margins[i], margin))
        return len(self.nodes) - 1, distance <= step_rad

    def path_from_root(self, idx):
        chain = []
        cur = idx
        while cur != -1:
            chain.append(self.nodes[cur])
            cur = self.parent[cur]
        chain.reverse()
        return chain


def optimistic_rrt_connect(
    geometry,
    xyz_occ,
    start,
    goal,
    budget_s=DEFAULT_BUDGET_S,
    seed=DEFAULT_SEED_BASE,
    step_rad=STEP_RAD,
    goal_bias=GOAL_BIAS,
):
    """Exact F3-0b optimistic RRT-Connect planner (OCCUPIED-only, native limits, clamped goal).

    Returns (result_dict, path_knots_list_or_None).
    """
    start_raw = np.ascontiguousarray(start, dtype=np.float64).reshape(7)
    goal_raw = np.ascontiguousarray(goal, dtype=np.float64).reshape(7)
    start_search = np.ascontiguousarray(np.clip(start_raw, LO_NATIVE, HI_NATIVE), dtype=np.float64)
    goal_search = np.ascontiguousarray(np.clip(goal_raw, LO_NATIVE, HI_NATIVE), dtype=np.float64)
    start_clamped = bool(np.any(start_search != start_raw))
    goal_clamped = bool(np.any(goal_search != goal_raw))
    goal_clamp_linf = float(np.max(np.abs(goal_search - goal_raw)))

    begin = time.perf_counter()
    guard = OptimisticLatticeGuard(geometry, xyz_occ, begin + float(budget_s))
    rng = np.random.default_rng(int(seed))
    result = dict(
        success=False,
        reason='budget',
        margin_m=None,
        start_clamped=start_clamped,
        goal_clamped=goal_clamped,
        goal_clamp_linf_rad=goal_clamp_linf,
    )
    path_knots = None
    try:
        for name, q in [('start', start_search), ('goal', goal_search)]:
            clearance, learned, *_ = guard.metric(q)
            result[name + '_geometry_margin_m'] = None if math.isinf(clearance) else float(clearance)
            result[name + '_learned'] = None if learned is None else float(learned)
            if clearance < 0.0 or (learned is not None and learned < LEARNED_THRESHOLD):
                result['reason'] = f'{name}_guard_rejected'
                break
        if result['reason'] == 'budget':
            margin = guard.edge(start_search, goal_search)
            if margin is not None:
                result.update(success=True, reason='certified_direct', margin_m=float(margin))
                path_knots = [start_search.copy(), goal_search.copy()]
            else:
                a, b = RRTTree(start_search), RRTTree(goal_search)
                a_is_start = True
                while time.perf_counter() < guard.deadline:
                    sample = b.nodes[0] if rng.random() < goal_bias else rng.uniform(LO_NATIVE, HI_NATIVE)
                    i, _ = a.add(sample, guard, step_rad=step_rad)
                    if i is not None:
                        while True:
                            j, reached = b.add(a.nodes[i], guard, step_rad=step_rad)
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
                            path_knots = p_start + list(reversed(p_goal[:-1]))
                            break
                    a, b = b, a
                    a_is_start = not a_is_start
    except DeadlineReached:
        pass

    elapsed = time.perf_counter() - begin
    if elapsed > float(budget_s) and result['success']:
        result.update(success=False, reason='completed_after_limit', margin_m=None)
        path_knots = None

    return (
        dict(
            result,
            wall_s=float(elapsed),
            limit_s=float(budget_s),
            queries=int(len(guard.cache)),
            seed=int(seed),
            occupied_count=int(len(guard.xyz)),
        ),
        path_knots,
    )


def validate_route_against_occupied(geometry, xyz_occ, route_q, start_idx=0, budget_s=0.35):
    """Validate remaining route_q[start_idx:] under the exact same OCCUPIED guard.

    Returns dict(valid=bool, failed_index=int|None, reason=str, wall_s=float, queries=int).
    """
    t0 = time.perf_counter()
    if route_q is None or len(route_q) < 2:
        return dict(valid=False, failed_index=None, reason='empty_route', wall_s=0.0, queries=0)
    xyz = np.ascontiguousarray(xyz_occ, dtype=np.float64).reshape(-1, 3)
    if len(xyz) == 0:
        return dict(valid=True, failed_index=None, reason='no_occupied', wall_s=0.0, queries=0)
    idx0 = max(0, min(int(start_idx), len(route_q) - 1))
    knots = [np.ascontiguousarray(q, dtype=np.float64).reshape(7) for q in route_q[idx0:]]
    guard = OptimisticLatticeGuard(geometry, xyz, t0 + float(budget_s))
    try:
        for offset, q in enumerate(knots):
            clearance, learned, *_ = guard.metric(q)
            if clearance < 0.0 or (learned is not None and learned < LEARNED_THRESHOLD):
                return dict(
                    valid=False,
                    failed_index=int(idx0 + offset),
                    reason='knot_guard_rejected',
                    wall_s=float(time.perf_counter() - t0),
                    queries=int(len(guard.cache)),
                )
        for offset in range(len(knots) - 1):
            if guard.edge(knots[offset], knots[offset + 1]) is None:
                return dict(
                    valid=False,
                    failed_index=int(idx0 + offset),
                    reason='edge_guard_rejected',
                    wall_s=float(time.perf_counter() - t0),
                    queries=int(len(guard.cache)),
                )
        return dict(
            valid=True,
            failed_index=None,
            reason='valid',
            wall_s=float(time.perf_counter() - t0),
            queries=int(len(guard.cache)),
        )
    except DeadlineReached:
        return dict(
            valid=False,
            failed_index=int(idx0),
            reason='validation_timeout',
            wall_s=float(time.perf_counter() - t0),
            queries=int(len(guard.cache)),
        )


# ---------------------------------------------------------------------------
# Fixed Round 37 KM-R Bridge Waypoint Advancement & Handoff Logic
# ---------------------------------------------------------------------------


def compute_waypoint_step(
    q,
    route_q,
    reached_index,
    route_index,
    hints_published,
    waypoint_tol_rad=0.15,
    handoff_tol_rad=0.15,
    metric='l2',
):
    """Exact fixed KM-R bridge waypoint logic (monotonic nearest L2 + L-inf handoff)."""
    last_index = len(route_q) - 1
    dist_fn = _linf if metric == 'linf' else _l2

    closest_index = min(
        range(reached_index, last_index + 1),
        key=lambda idx: (dist_fn(q, route_q[idx]), idx),
    )
    new_reached_index = max(reached_index, closest_index)

    target_floor = new_reached_index + 1 if new_reached_index < last_index else last_index
    new_route_index = max(route_index, target_floor)
    while (
        new_route_index < last_index
        and _linf(q, route_q[new_route_index]) <= waypoint_tol_rad
    ):
        new_route_index += 1

    advanced = (new_reached_index != reached_index) or (new_route_index != route_index)
    dist_to_final_linf = _linf(q, route_q[last_index])

    within_handoff = dist_to_final_linf <= handoff_tol_rad
    reached_last = new_reached_index >= last_index
    should_handoff = bool(hints_published >= 1 and (within_handoff or reached_last))
    handoff_reason = None
    if should_handoff:
        handoff_reason = 'within_handoff_tol' if within_handoff else 'reached_last_waypoint'

    return dict(
        closest_index=int(closest_index),
        new_reached_index=int(new_reached_index),
        new_route_index=int(new_route_index),
        advanced=bool(advanced),
        dist_to_final_linf=float(dist_to_final_linf),
        should_handoff=should_handoff,
        handoff_reason=handoff_reason,
    )


# ---------------------------------------------------------------------------
# Online ROS Bridge Node
# ---------------------------------------------------------------------------


class F3bRRTBridgeNode:
    def __init__(self, geometry=None, start_worker_thread=True):
        import rospy
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import JointState, PointCloud2
        from std_msgs.msg import String
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        self._rospy = rospy
        self._JointTrajectory = JointTrajectory
        self._JointTrajectoryPoint = JointTrajectoryPoint

        init_t0 = time.perf_counter()
        self._lock = threading.RLock()
        self._trace_lock = threading.Lock()
        self._worker_cv = threading.Condition(self._lock)
        self._shutdown = False

        self._joint_names = tuple(DEFAULT_JOINT_NAMES)
        self._mask22_set, self._mask22_path, self._mask22_sha256 = load_fixed_mount_mask22()
        self._geometry = geometry if geometry is not None else FrozenRRTGeometry()

        # Exact F3-0b & fixed KM-R bridge parameters
        self._budget_s = float(rospy.get_param('~replan_budget_s', DEFAULT_BUDGET_S))
        self._step_rad = float(rospy.get_param('~step_rad', STEP_RAD))
        self._goal_bias = float(rospy.get_param('~goal_bias', GOAL_BIAS))
        self._seed_base = int(
            os.environ.get('CARE_F3B_SEED_BASE', str(rospy.get_param('~seed_base', DEFAULT_SEED_BASE)))
        )
        self._waypoint_tol_rad = float(rospy.get_param('~waypoint_advance_tolerance_rad', 0.15))
        self._handoff_tol_rad = float(rospy.get_param('~handoff_tolerance_rad', 0.15))
        self._ref_speed_rad_s = float(rospy.get_param('~reference_speed_rad_s', 0.50))
        self._republish_period_s = float(rospy.get_param('~republish_period_s', 0.75))
        self._joint_state_timeout_s = float(rospy.get_param('~joint_state_timeout_s', 0.25))
        self._stall_timeout_s = float(rospy.get_param('~stall_timeout_s', 2.0))
        self._stall_disp_rad = float(rospy.get_param('~stall_displacement_rad', 0.03))
        self._replan_cooldown_s = float(rospy.get_param('~replan_cooldown_s', 2.0))

        trace_env = os.environ.get('CARE_F3B_TRACE_FILE', '').strip()
        if trace_env:
            self._trace_path = Path(trace_env)
        else:
            audit_dir = os.environ.get('CARE_VISCDF_AUDIT_DIR', '/tmp')
            self._trace_path = Path(audit_dir) / 'f3b_bridge.jsonl'
        self._trace_path.parent.mkdir(parents=True, exist_ok=True)

        # Runtime state
        self._state = 'WAITING_INPUTS'
        self._active_mode = 'UNKNOWN'
        self._goal_revision = 0
        self._goal_key = None

        self._latest_q = None
        self._latest_q_ros_s = -math.inf
        self._latest_nominal = None
        self._q_goal = None

        self._has_map = False
        self._latest_xyz_occ = np.empty((0, 3), dtype=np.float64)
        self._latest_occ_keys = frozenset()
        self._latest_map_stamp_s = -math.inf
        self._map_seq = 0

        # Active route state
        self._route_q = None
        self._route_replan_idx = None
        self._route_goal_revision = -1
        self._route_invalidated = False
        self._validated_occ_keys = frozenset()
        self._reached_index = 0
        self._route_index = 1
        self._route_hints_published = 0

        # Replan scheduling state
        self._startup_triggered = False
        self._pending_replan_trigger = None
        self._replan_in_flight = False
        self._replan_counter = 0
        self._last_replan_complete_sim_s = -math.inf

        # Stall progress tracker
        self._progress_q = None
        self._progress_sim_s = None
        self._progress_reached_idx = 0
        self._progress_goal_dist_linf = math.inf

        # Counters & metrics
        self._hints_published = 0
        self._nominal_forwarded = 0
        self._handoff_events = 0
        self._occupied_invalidations = 0
        self._stall_triggers = 0
        self._last_publish_ros_s = -math.inf
        self._handoff_ros_ns = None
        self._handoff_sim_s = None
        self._repair_interruptions = 0

        self._occlusion_reroute_active = (
            os.environ.get('CARE_OCCLUSION_REROUTE_ENABLED', 'false').lower() == 'true'
        )
        self._task_pub = rospy.Publisher(
            '/care_planner/task_trajectory', JointTrajectory, queue_size=1, latch=True
        )
        self._nominal_handoff_pub = rospy.Publisher(
            '/care_planner/nominal_task_trajectory', JointTrajectory, queue_size=1, latch=True
        )

        init_wall_s = time.perf_counter() - init_t0
        self._trace(
            'init_ready',
            d1_geometry_so=str(self._geometry.d1_so_path),
            d1_geometry_sha256=self._geometry.d1_so_sha256,
            urdf_path=str(self._geometry.urdf_path),
            urdf_sha256=self._geometry.urdf_sha256,
            gcdf_checkpoint=str(self._geometry.checkpoint_path),
            gcdf_checkpoint_sha256=self._geometry.checkpoint_sha256,
            mask22_path=str(self._mask22_path),
            mask22_sha256=self._mask22_sha256,
            mask22_count=len(self._mask22_set),
            budget_s=self._budget_s,
            step_rad=self._step_rad,
            goal_bias=self._goal_bias,
            seed_base=self._seed_base,
            waypoint_advance_tol_rad=self._waypoint_tol_rad,
            handoff_tol_rad=self._handoff_tol_rad,
            reference_speed_rad_s=self._ref_speed_rad_s,
            republish_period_s=self._republish_period_s,
            stall_timeout_s=self._stall_timeout_s,
            stall_disp_rad=self._stall_disp_rad,
            replan_cooldown_s=self._replan_cooldown_s,
            omp_num_threads=os.environ.get('OMP_NUM_THREADS'),
            torch_num_threads=int(self._geometry.torch.get_num_threads()),
            init_wall_s=float(init_wall_s),
        )

        self._worker_thread = None
        if start_worker_thread:
            self._worker_thread = threading.Thread(
                target=self._worker_loop, name='f3b_rrt_worker', daemon=True
            )
            self._worker_thread.start()

        self._subs = [
            rospy.Subscriber('/care_arm/joint_states', JointState, self._joint_cb, queue_size=1),
            rospy.Subscriber(
                '/care_planner/confidence_map/points',
                PointCloud2,
                self._map_cb,
                queue_size=1,
                buff_size=8 * 1024 * 1024,
            ),
            rospy.Subscriber(
                '/care_planner/kmr_nominal_task_trajectory',
                JointTrajectory,
                self._nominal_cb,
                queue_size=2,
            ),
            rospy.Subscriber('/care_planner/c4_4/regime_summary', String, self._regime_cb, queue_size=4),
            rospy.Subscriber('/care_planner/ee_target_pose', PoseStamped, self._goal_cb, queue_size=1),
        ]
        self._timer = rospy.Timer(rospy.Duration(0.02), self._tick)
        rospy.loginfo(
            '[f3b_rrt_bridge] ready budget=%.2fs step=%.2f seed_base=%d init=%.3fs',
            self._budget_s,
            self._step_rad,
            self._seed_base,
            init_wall_s,
        )

    def shutdown(self):
        with self._lock:
            self._shutdown = True
            self._worker_cv.notify_all()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)

    def _trace(self, event, **fields):
        now_ros = self._rospy.Time.now()
        row = dict(
            event=event,
            ros_ns=int(now_ros.to_nsec()),
            ros_s=float(now_ros.to_sec()),
            wall_ns=time.time_ns(),
            state=self._state,
            active_mode=self._active_mode,
            **fields,
        )
        with self._trace_lock:
            with self._trace_path.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps(row, separators=(',', ':')) + '\n')

    def _forward_pub(self):
        return self._nominal_handoff_pub if self._occlusion_reroute_active else self._task_pub

    def _forward_topic_name(self):
        return '/care_planner/nominal_task_trajectory' if self._occlusion_reroute_active else '/care_planner/task_trajectory'

    def _reset_progress_locked(self, q, now_s):
        self._progress_q = None if q is None else list(q)
        self._progress_sim_s = float(now_s) if (now_s is not None and now_s > 0.0) else None
        self._progress_reached_idx = int(self._reached_index)
        if q is not None and self._q_goal is not None:
            self._progress_goal_dist_linf = float(_linf(q, self._q_goal))
        else:
            self._progress_goal_dist_linf = math.inf

    def _maybe_request_startup_locked(self):
        if (
            not self._startup_triggered
            and self._latest_q is not None
            and self._q_goal is not None
            and self._has_map
        ):
            self._startup_triggered = True
            self._pending_replan_trigger = 'startup'
            self._worker_cv.notify_all()
            return True
        return False

    # ------------------------------------------------------------------
    # ROS Callbacks (strictly lightweight, non-blocking)
    # ------------------------------------------------------------------

    def _joint_cb(self, msg):
        if msg is None or not msg.name or not msg.position:
            return
        idx_map = {n: i for i, n in enumerate(msg.name)}
        q = []
        for name in self._joint_names:
            i = idx_map.get(name)
            if i is None or i >= len(msg.position):
                return
            v = float(msg.position[i])
            if not math.isfinite(v):
                return
            q.append(v)
        now_s = float(self._rospy.Time.now().to_sec())
        with self._lock:
            self._latest_q = q
            self._latest_q_ros_s = now_s
            if self._progress_q is None and now_s > 0.0:
                self._reset_progress_locked(q, now_s)
            self._maybe_request_startup_locked()

    def _map_cb(self, msg):
        xyz_occ, occ_keys = extract_occupied_from_pointcloud2(msg, self._mask22_set)
        if xyz_occ is None:
            return
        stamp_s = float(msg.header.stamp.to_sec())
        with self._lock:
            self._latest_xyz_occ = xyz_occ
            self._latest_occ_keys = occ_keys
            self._latest_map_stamp_s = stamp_s
            self._has_map = True
            self._map_seq += 1
            startup_fired = self._maybe_request_startup_locked()
            need_check = (
                self._state == 'ROUTING'
                and self._route_q is not None
                and not self._route_invalidated
                and bool(self._latest_occ_keys - self._validated_occ_keys)
            )
            if startup_fired or need_check:
                self._worker_cv.notify_all()

    def _goal_cb(self, msg):
        if msg is None:
            return
        p = msg.pose.position
        o = msg.pose.orientation
        key = (msg.header.frame_id, p.x, p.y, p.z, o.x, o.y, o.z, o.w)
        with self._lock:
            if self._goal_key == key:
                return
            self._goal_key = key
            self._goal_revision += 1
            rev = self._goal_revision
        self._trace('goal_observed', goal_revision=rev)

    def _regime_cb(self, msg):
        if msg is None or not msg.data:
            return
        tokens = dict(w.split('=', 1) for w in msg.data.split() if '=' in w)
        new_mode = tokens.get('state')
        if not new_mode:
            return
        log_change = False
        with self._lock:
            old_mode = self._active_mode
            if new_mode != old_mode:
                self._active_mode = new_mode
                if self._state == 'ROUTING' and new_mode == 'REPAIR':
                    self._repair_interruptions += 1
                log_change = True
                inter = self._repair_interruptions
                idx = self._route_index
        if log_change:
            self._trace(
                'regime_transition',
                previous_mode=old_mode,
                new_mode=new_mode,
                waypoint_index=idx,
                repair_interruptions=inter,
            )

    def _nominal_cb(self, msg):
        if msg is None or not msg.points or msg.header.frame_id != 'base_link':
            return
        if tuple(msg.joint_names) != self._joint_names:
            return
        last_pos = msg.points[-1].positions
        if len(last_pos) != 7 or not all(math.isfinite(float(v)) for v in last_pos):
            return
        new_q_goal = [float(v) for v in last_pos]

        forward_msg = None
        forward_reason = None
        fwd_count = 0
        with self._lock:
            self._latest_nominal = copy.deepcopy(msg)
            goal_changed = self._q_goal is None or _linf(new_q_goal, self._q_goal) > 1e-4
            first_goal = self._q_goal is None
            if goal_changed:
                self._q_goal = new_q_goal
                if not first_goal:
                    self._goal_revision += 1
                    self._route_q = None
                    self._route_invalidated = False
                    self._state = 'PLANNING_STARTUP'
                    self._pending_replan_trigger = 'goal_changed'
                    self._worker_cv.notify_all()
            if self._state == 'WAITING_INPUTS':
                self._state = 'PLANNING_STARTUP'
            self._maybe_request_startup_locked()

            # Forward nominal safely whenever no valid active F3b route is controlling task_trajectory
            if self._state in ('WAITING_INPUTS', 'PLANNING_STARTUP', 'FALLBACK_NOMINAL', 'HANDED_OFF') or self._route_invalidated:
                self._nominal_forwarded += 1
                fwd_count = self._nominal_forwarded
                forward_msg = copy.deepcopy(msg)
                forward_reason = (
                    'route_invalidated_fallback'
                    if self._route_invalidated
                    else f'state_{self._state.lower()}'
                )
            goal_rev = self._goal_revision

        self._trace(
            'nominal_received',
            nominal_stamp_ns=int(msg.header.stamp.to_nsec()),
            nominal_points=len(msg.points),
            q_goal=new_q_goal,
            goal_changed=bool(goal_changed),
            goal_revision=goal_rev,
        )
        if forward_msg is not None:
            self._forward_pub().publish(forward_msg)
            self._trace(
                'nominal_forwarded',
                nominal_stamp_ns=int(forward_msg.header.stamp.to_nsec()),
                nominal_points=len(forward_msg.points),
                nominal_forwarded_count=fwd_count,
                reason=forward_reason,
                handoff_topic=self._forward_topic_name(),
            )

    # ------------------------------------------------------------------
    # Dedicated Worker Thread: OCCUPIED Validation + Bounded 0.5s RRT-Connect
    # ------------------------------------------------------------------

    def _worker_loop(self):
        while True:
            with self._lock:
                while not self._shutdown and not self._has_worker_task_locked():
                    self._worker_cv.wait(timeout=0.1)
                if self._shutdown:
                    return
            try:
                self.process_worker_once()
            except Exception as exc:
                self._rospy.logerr_throttle(1.0, '[f3b_rrt_bridge] worker error: %s', exc)
                self._trace('runtime_error', where='worker', error=repr(exc))

    def _has_worker_task_locked(self):
        if self._pending_replan_trigger is not None and not self._replan_in_flight:
            if self._latest_q is not None and self._q_goal is not None and self._has_map:
                return True
        if (
            self._state == 'ROUTING'
            and self._route_q is not None
            and not self._route_invalidated
            and not self._replan_in_flight
            and bool(self._latest_occ_keys - self._validated_occ_keys)
        ):
            return True
        return False

    def process_worker_once(self):
        """Execute at most one validation or replan step (callable synchronously in tests)."""
        # 1. Check if active route needs OCCUPIED invalidation check
        val_job = None
        replan_job = None
        with self._lock:
            if (
                self._pending_replan_trigger is None
                and not self._replan_in_flight
                and self._state == 'ROUTING'
                and self._route_q is not None
                and not self._route_invalidated
                and bool(self._latest_occ_keys - self._validated_occ_keys)
            ):
                new_keys = self._latest_occ_keys - self._validated_occ_keys
                val_job = (
                    list(self._route_q),
                    int(self._reached_index),
                    int(self._route_index),
                    int(self._route_replan_idx) if self._route_replan_idx is not None else -1,
                    self._latest_xyz_occ.copy(),
                    frozenset(self._latest_occ_keys),
                    int(len(new_keys)),
                )

        if val_job is not None:
            route_copy, reached_idx, route_idx, old_rep_idx, xyz_occ, occ_keys, new_cnt = val_job
            val_res = validate_route_against_occupied(
                self._geometry, xyz_occ, route_copy, start_idx=reached_idx, budget_s=0.35
            )
            now_s = float(self._rospy.Time.now().to_sec())
            invalidated = False
            fallback_msg = None
            fwd_count = 0
            with self._lock:
                # Only apply if same route is still active
                if self._state == 'ROUTING' and self._route_replan_idx == old_rep_idx:
                    if val_res['valid']:
                        self._validated_occ_keys = occ_keys
                    else:
                        invalidated = True
                        self._occupied_invalidations += 1
                        self._route_invalidated = True
                        self._pending_replan_trigger = 'occupied_invalidation'
                        if self._latest_nominal is not None:
                            fallback_msg = copy.deepcopy(self._latest_nominal)
                            fallback_msg.header.stamp = self._rospy.Time.now()
                            self._nominal_forwarded += 1
                            fwd_count = self._nominal_forwarded
            if invalidated:
                self._trace(
                    'occupied_invalidation',
                    sim_s=now_s,
                    replan_idx_old=old_rep_idx,
                    reached_index=reached_idx,
                    route_index=route_idx,
                    failed_segment_idx=val_res['failed_index'],
                    failed_reason=val_res['reason'],
                    validation_wall_s=val_res['wall_s'],
                    new_occupied_count=new_cnt,
                    total_occupied_count=int(len(xyz_occ)),
                    occupied_invalidations=self._occupied_invalidations,
                )
                if fallback_msg is not None:
                    self._forward_pub().publish(fallback_msg)
                    self._trace(
                        'nominal_forwarded',
                        nominal_stamp_ns=int(fallback_msg.header.stamp.to_nsec()),
                        nominal_points=len(fallback_msg.points),
                        nominal_forwarded_count=fwd_count,
                        reason='occupied_invalidation_pause',
                        handoff_topic=self._forward_topic_name(),
                    )

        # 2. Check if a replan is pending
        with self._lock:
            if (
                self._pending_replan_trigger is not None
                and not self._replan_in_flight
                and self._latest_q is not None
                and self._q_goal is not None
                and self._has_map
            ):
                trigger = self._pending_replan_trigger
                self._pending_replan_trigger = None
                self._replan_in_flight = True
                replan_idx = self._replan_counter
                self._replan_counter += 1
                replan_job = (
                    trigger,
                    replan_idx,
                    self._seed_base + replan_idx,
                    list(self._latest_q),
                    list(self._q_goal),
                    int(self._goal_revision),
                    self._latest_xyz_occ.copy(),
                    frozenset(self._latest_occ_keys),
                )

        if replan_job is None:
            return val_job is not None

        trigger, replan_idx, seed, q_start, q_goal, goal_rev, xyz_occ, occ_keys = replan_job
        req_sim_s = float(self._rospy.Time.now().to_sec())
        self._trace(
            'replan_requested',
            trigger=trigger,
            replan_idx=replan_idx,
            seed=seed,
            sim_s=req_sim_s,
            occupied_count=int(len(xyz_occ)),
            q_start=q_start,
            q_goal=q_goal,
            goal_revision=goal_rev,
        )

        try:
            res, path_knots = optimistic_rrt_connect(
                self._geometry,
                xyz_occ,
                q_start,
                q_goal,
                budget_s=self._budget_s,
                seed=seed,
                step_rad=self._step_rad,
                goal_bias=self._goal_bias,
            )
        finally:
            with self._lock:
                self._replan_in_flight = False

        done_sim_s = float(self._rospy.Time.now().to_sec())
        found = bool(res['success'] and path_knots is not None and len(path_knots) >= 2)
        route_list = [[float(v) for v in q] for q in path_knots] if found else None

        should_publish_now = False
        fallback_msg = None
        fwd_count = 0
        stale_goal = False

        with self._lock:
            self._last_replan_complete_sim_s = done_sim_s
            if goal_rev != self._goal_revision:
                stale_goal = True
            elif found:
                self._route_q = route_list
                self._route_replan_idx = replan_idx
                self._route_goal_revision = goal_rev
                self._route_invalidated = False
                self._validated_occ_keys = occ_keys
                self._reached_index = 0
                self._route_index = 1
                self._route_hints_published = 0
                self._state = 'ROUTING'
                self._reset_progress_locked(self._latest_q, done_sim_s)
                should_publish_now = True
            else:
                self._route_q = None
                self._route_invalidated = False
                self._state = 'FALLBACK_NOMINAL'
                self._reset_progress_locked(self._latest_q, done_sim_s)
                if self._latest_nominal is not None:
                    fallback_msg = copy.deepcopy(self._latest_nominal)
                    fallback_msg.header.stamp = self._rospy.Time.now()
                    self._nominal_forwarded += 1
                    fwd_count = self._nominal_forwarded

        self._trace(
            'replan_completed',
            trigger=trigger,
            replan_idx=replan_idx,
            seed=seed,
            sim_s=done_sim_s,
            wall_s=res['wall_s'],
            limit_s=res['limit_s'],
            found=found,
            stale_goal=stale_goal,
            reason=res['reason'],
            margin_m=res['margin_m'],
            queries=res['queries'],
            occupied_count=res['occupied_count'],
            knots_count=0 if route_list is None else len(route_list),
            start_clamped=res['start_clamped'],
            goal_clamped=res['goal_clamped'],
            goal_clamp_linf_rad=res['goal_clamp_linf_rad'],
            route_q=route_list,
        )

        if should_publish_now:
            self._maybe_step(force_publish=True, reason=f'replan_{trigger}')
        elif fallback_msg is not None:
            self._forward_pub().publish(fallback_msg)
            self._trace(
                'nominal_forwarded',
                nominal_stamp_ns=int(fallback_msg.header.stamp.to_nsec()),
                nominal_points=len(fallback_msg.points),
                nominal_forwarded_count=fwd_count,
                reason=f'replan_failed_{trigger}',
                handoff_topic=self._forward_topic_name(),
            )
        return True

    # ------------------------------------------------------------------
    # 50 Hz Waypoint Publishing, Handoff, and Stall-2s Monitor
    # ------------------------------------------------------------------

    def _build_route_trajectory(self, measured_q, target_q, stamp):
        knots = [measured_q, target_q]
        msg = self._JointTrajectory()
        msg.header.frame_id = 'base_link'
        msg.header.stamp = stamp
        msg.joint_names = list(self._joint_names)
        elapsed = 0.0
        for k, q in enumerate(knots):
            if k > 0:
                step = _linf(q, knots[k - 1])
                elapsed += max(0.05, step / max(self._ref_speed_rad_s, 1e-3))
            pt = self._JointTrajectoryPoint()
            pt.positions = list(q)
            pt.velocities = [0.0] * 7
            pt.accelerations = [0.0] * 7
            pt.time_from_start = self._rospy.Duration.from_sec(elapsed)
            msg.points.append(pt)
        return msg

    def _tick(self, _event):
        try:
            self._maybe_step(force_publish=False, reason='periodic')
        except Exception as exc:
            self._rospy.logerr_throttle(1.0, '[f3b_rrt_bridge] tick error: %s', exc)
            self._trace('runtime_error', where='tick', error=repr(exc))

    def _maybe_step(self, force_publish=False, reason='periodic'):
        now = self._rospy.Time.now()
        now_s = float(now.to_sec())
        publish_msg = None
        handoff_msg = None
        handoff_info = None
        hint_info = None
        stall_info = None

        with self._lock:
            if self._latest_q is None:
                return
            age = now_s - self._latest_q_ros_s
            if not (0.0 <= age <= self._joint_state_timeout_s) and not force_publish:
                return
            q = list(self._latest_q)

            # 1. Fixed KM-R bridge waypoint tracking when ROUTING on a valid route
            if self._state == 'ROUTING' and self._route_q is not None and not self._route_invalidated:
                last_index = len(self._route_q) - 1
                step = compute_waypoint_step(
                    q=q,
                    route_q=self._route_q,
                    reached_index=self._reached_index,
                    route_index=self._route_index,
                    hints_published=self._route_hints_published,
                    waypoint_tol_rad=self._waypoint_tol_rad,
                    handoff_tol_rad=self._handoff_tol_rad,
                    metric='l2',
                )
                self._reached_index = step['new_reached_index']
                self._route_index = step['new_route_index']
                advanced = step['advanced']
                dist_to_final = step['dist_to_final_linf']

                if step['should_handoff']:
                    self._state = 'HANDED_OFF'
                    self._handoff_events += 1
                    self._handoff_ros_ns = int(now.to_nsec())
                    self._handoff_sim_s = now_s
                    handoff_msg = copy.deepcopy(self._latest_nominal)
                    if handoff_msg is not None:
                        handoff_msg.header.stamp = now
                        self._nominal_forwarded += 1
                    handoff_info = dict(
                        replan_idx=self._route_replan_idx,
                        waypoint_index=last_index,
                        reached_index=self._reached_index,
                        closest_index=step['closest_index'],
                        handoff_reason=step['handoff_reason'],
                        distance_linf_rad=float(dist_to_final),
                        handoff_ros_ns=self._handoff_ros_ns,
                        handoff_sim_s=self._handoff_sim_s,
                        handoff_events=self._handoff_events,
                        hints_published=self._hints_published,
                        route_hints_published=self._route_hints_published,
                        nominal_forwarded_count=self._nominal_forwarded,
                        nominal_stamp_ns=None if handoff_msg is None else int(handoff_msg.header.stamp.to_nsec()),
                        repair_interruptions=self._repair_interruptions,
                    )
                elif force_publish or advanced or (now_s - self._last_publish_ros_s >= self._republish_period_s):
                    target_q = list(self._route_q[self._route_index])
                    publish_msg = self._build_route_trajectory(q, target_q, now)
                    self._hints_published += 1
                    self._route_hints_published += 1
                    self._last_publish_ros_s = now_s
                    hint_info = dict(
                        hints_published=self._hints_published,
                        route_hints_published=self._route_hints_published,
                        replan_idx=self._route_replan_idx,
                        waypoint_index=self._route_index,
                        reached_index=self._reached_index,
                        closest_index=step['closest_index'],
                        remaining_knots=len(self._route_q) - self._route_index,
                        distance_to_current_rad=float(_linf(q, target_q)),
                        distance_to_final_rad=float(dist_to_final),
                        reference_stamp_ns=int(now.to_nsec()),
                        points=len(publish_msg.points),
                        duration_s=float(publish_msg.points[-1].time_from_start.to_sec()),
                        reason='waypoint_advanced' if advanced else reason,
                        target_q=target_q,
                    )

            # 2. Stall-2s trigger check (sim-time based, active after startup when not at goal)
            if (
                self._startup_triggered
                and self._q_goal is not None
                and self._has_map
                and now_s > 0.0
                and self._state in ('ROUTING', 'FALLBACK_NOMINAL', 'HANDED_OFF')
            ):
                dist_goal_linf = float(_linf(q, self._q_goal))
                if self._progress_q is None or self._progress_sim_s is None or now_s < self._progress_sim_s:
                    self._reset_progress_locked(q, now_s)
                else:
                    joint_disp = float(_linf(q, self._progress_q))
                    wp_progressed = (
                        self._state == 'ROUTING' and self._reached_index > self._progress_reached_idx
                    )
                    goal_progressed = dist_goal_linf <= (self._progress_goal_dist_linf - self._stall_disp_rad)
                    if joint_disp >= self._stall_disp_rad or wp_progressed or goal_progressed:
                        self._progress_q = list(q)
                        self._progress_sim_s = now_s
                        self._progress_reached_idx = int(self._reached_index)
                        self._progress_goal_dist_linf = min(self._progress_goal_dist_linf, dist_goal_linf)
                    elif dist_goal_linf > self._handoff_tol_rad:
                        stall_dur = now_s - self._progress_sim_s
                        since_replan = now_s - self._last_replan_complete_sim_s
                        if (
                            stall_dur >= self._stall_timeout_s
                            and since_replan >= self._replan_cooldown_s
                            and not self._replan_in_flight
                            and self._pending_replan_trigger is None
                        ):
                            self._stall_triggers += 1
                            stall_info = dict(
                                sim_s=now_s,
                                stall_duration_s=float(stall_dur),
                                since_last_replan_s=float(since_replan) if math.isfinite(since_replan) else None,
                                dist_to_goal_linf=dist_goal_linf,
                                reached_index=self._reached_index,
                                route_index=self._route_index,
                                q_current=list(q),
                                q_ref=list(self._progress_q),
                                stall_triggers=self._stall_triggers,
                            )
                            self._progress_sim_s = now_s
                            self._progress_q = list(q)
                            self._pending_replan_trigger = 'stall_2s'
                            self._worker_cv.notify_all()

        if handoff_info is not None:
            if handoff_msg is not None:
                self._forward_pub().publish(handoff_msg)
            self._trace('handoff_to_nominal', **handoff_info)
            self._rospy.loginfo(
                '[f3b_rrt_bridge] HANDED_OFF at sim_s=%.3f hints=%d dist=%.4f rad reason=%s',
                handoff_info['handoff_sim_s'],
                handoff_info['hints_published'],
                handoff_info['distance_linf_rad'],
                handoff_info['handoff_reason'],
            )
        elif publish_msg is not None:
            self._task_pub.publish(publish_msg)
            self._trace('route_hint_published', **hint_info)

        if stall_info is not None:
            self._trace('stall_2s_triggered', **stall_info)


def main():
    import rospy

    rospy.init_node('receding_horizon_f3b_rrt_bridge', anonymous=False)
    node = F3bRRTBridgeNode()
    rospy.on_shutdown(node.shutdown)
    rospy.spin()


if __name__ == '__main__':
    main()
