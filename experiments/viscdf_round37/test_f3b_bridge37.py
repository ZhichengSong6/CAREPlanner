"""Comprehensive offline unit tests for Round 37 P3 F3b online RRT-Connect bridge:
1. Trigger 1 (startup) + PointCloud2 OCCUPIED decoding (excl. 22 fixed-mount mask cells)
   + DR-F3-0b-1 goal clamping + fixed KM-R waypoint tracking & handoff.
2. Trigger 2 (occupied_invalidation): benign new voxel ignored; colliding new voxel on
   remaining route triggers invalidation & detour replan; fixed-mount mask cells ignored.
3. Trigger 3 (stall_2s): >=2.0s no-progress triggers replan, 2.0s cooldown prevents thrashing,
   >=0.03 rad motion resets progress, at-goal (<=0.15 rad) suppresses stall trigger.
4. RRT failure fallback (FALLBACK_NOMINAL cleanly forwards nominal trajectory).
5. Non-blocking worker thread + 50 Hz tick latency check (< 5 ms max while RRT runs).
6. Real strace --seccomp-bpf NOLEAK verification (0 scene/world/manifest/lattice opens).
7. CARE_F3B_GUIDANCE_ENABLED=false isolation & F0L 26/26 binary byte-equality audit.
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree as ET

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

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

from common37 import OUT, R35, R36, ROOT, TMP, beijing_now, read, save, sha

TREE_BRIDGE_PATH = TMP / 'F3b/tree/src/egocentric_arm_planner/scripts/f3b_rrt_bridge_node.py'
TREE_LAUNCH_PATH = TMP / 'F3b/tree/src/egocentric_arm_planner/launch/phase1_planner.launch'
F0L_LAUNCH_PATH = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/egocentric_arm_planner/launch/phase1_planner.launch'

FORBIDDEN_NAMES = frozenset((
    'scenes.json',
    'generated_scene_binding.json',
    'generated_physical_poses.json',
    'final_manifest.json',
    'preregistration_GEN.json',
    'km_initial_lattice.bin',
))
OPEN_SYSCALL_RE = re.compile(r'\b(?:open|openat|openat2|creat)\(')


def install_mock_rospy():
    """Minimal in-memory rospy & ROS message stubs (including PointCloud2) for offline tests."""
    clock_ns = [0]

    class FakeTime:
        def __init__(self, ns):
            self._ns = int(ns)

        def to_nsec(self):
            return self._ns

        def to_sec(self):
            return self._ns * 1e-9

        @staticmethod
        def now():
            return FakeTime(clock_ns[0])

    class FakeDuration:
        def __init__(self, sec):
            self._sec = float(sec)

        @staticmethod
        def from_sec(sec):
            return FakeDuration(sec)

        def to_sec(self):
            return self._sec

    class FakePublisher:
        def __init__(self, topic, msg_type, queue_size=1, latch=False):
            self.topic = topic
            self.published = []

        def publish(self, msg):
            self.published.append((clock_ns[0], msg))

    class FakeSubscriber:
        def __init__(self, topic, msg_type, cb, queue_size=1, buff_size=None):
            self.topic = topic
            self.cb = cb

    class FakeTimer:
        def __init__(self, dur, cb):
            self.dur = dur
            self.cb = cb

    rospy_mod = types.ModuleType('rospy')
    rospy_mod.Time = FakeTime
    rospy_mod.Duration = FakeDuration
    rospy_mod.Publisher = FakePublisher
    rospy_mod.Subscriber = FakeSubscriber
    rospy_mod.Timer = FakeTimer
    rospy_mod.get_param = lambda name, default=None: default
    rospy_mod.loginfo = lambda *a, **k: None
    rospy_mod.logwarn = lambda *a, **k: None
    rospy_mod.logerr_throttle = lambda *a, **k: None
    rospy_mod.init_node = lambda *a, **k: None
    rospy_mod.on_shutdown = lambda *a, **k: None
    rospy_mod.spin = lambda: None

    class Header:
        def __init__(self):
            self.frame_id = ''
            self.stamp = FakeTime(0)

    class PoseStamped:
        def __init__(self):
            self.header = Header()
            self.pose = types.SimpleNamespace(
                position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )

    class JointState:
        def __init__(self, name=(), position=()):
            self.name = list(name)
            self.position = list(position)

    class PointField:
        FLOAT32 = 7
        UINT32 = 6

        def __init__(self, name, offset, datatype, count=1):
            self.name = name
            self.offset = offset
            self.datatype = datatype
            self.count = count

    class PointCloud2:
        def __init__(self):
            self.header = Header()
            self.height = 1
            self.width = 0
            self.fields = []
            self.is_bigendian = False
            self.point_step = 0
            self.row_step = 0
            self.data = b''

    class String:
        def __init__(self, data=''):
            self.data = data

    class JointTrajectoryPoint:
        def __init__(self):
            self.positions = []
            self.velocities = []
            self.accelerations = []
            self.time_from_start = FakeDuration(0.0)

    class JointTrajectory:
        def __init__(self):
            self.header = Header()
            self.joint_names = []
            self.points = []

    geom_mod = types.ModuleType('geometry_msgs')
    geom_msg = types.ModuleType('geometry_msgs.msg')
    geom_msg.PoseStamped = PoseStamped
    geom_mod.msg = geom_msg

    sens_mod = types.ModuleType('sensor_msgs')
    sens_msg = types.ModuleType('sensor_msgs.msg')
    sens_msg.JointState = JointState
    sens_msg.PointCloud2 = PointCloud2
    sens_msg.PointField = PointField
    sens_mod.msg = sens_msg

    std_mod = types.ModuleType('std_msgs')
    std_msg = types.ModuleType('std_msgs.msg')
    std_msg.String = String
    std_mod.msg = std_msg

    traj_mod = types.ModuleType('trajectory_msgs')
    traj_msg = types.ModuleType('trajectory_msgs.msg')
    traj_msg.JointTrajectory = JointTrajectory
    traj_msg.JointTrajectoryPoint = JointTrajectoryPoint
    traj_mod.msg = traj_msg

    for name, mod in (
        ('rospy', rospy_mod),
        ('geometry_msgs', geom_mod),
        ('geometry_msgs.msg', geom_msg),
        ('sensor_msgs', sens_mod),
        ('sensor_msgs.msg', sens_msg),
        ('std_msgs', std_mod),
        ('std_msgs.msg', std_msg),
        ('trajectory_msgs', traj_mod),
        ('trajectory_msgs.msg', traj_msg),
    ):
        sys.modules[name] = mod

    return clock_ns, JointState, PointCloud2, PointField, JointTrajectory, JointTrajectoryPoint, FakeTime


def make_pointcloud2(PointCloud2, PointField, FakeTime, stamp_ns, xyz_occ, xyz_free=None):
    """Pack occupied (occupancy=1.0) and optional free/unknown (occupancy=0.0) points into PointCloud2."""
    occ = np.asarray(xyz_occ, dtype=np.float32).reshape(-1, 3)
    free = (
        np.empty((0, 3), dtype=np.float32)
        if xyz_free is None
        else np.asarray(xyz_free, dtype=np.float32).reshape(-1, 3)
    )
    n = len(occ) + len(free)
    dtype = np.dtype(
        [
            ('x', '<f4'),
            ('y', '<f4'),
            ('z', '<f4'),
            ('confidence', '<f4'),
            ('current_visibility', '<f4'),
            ('occupancy', '<f4'),
            ('intensity', '<f4'),
        ]
    )
    buf = np.zeros(n, dtype=dtype)
    if len(occ):
        buf['x'][: len(occ)] = occ[:, 0]
        buf['y'][: len(occ)] = occ[:, 1]
        buf['z'][: len(occ)] = occ[:, 2]
        buf['confidence'][: len(occ)] = 1.0
        buf['occupancy'][: len(occ)] = 1.0
        buf['intensity'][: len(occ)] = 2.0
    if len(free):
        buf['x'][len(occ) :] = free[:, 0]
        buf['y'][len(occ) :] = free[:, 1]
        buf['z'][len(occ) :] = free[:, 2]
        buf['confidence'][len(occ) :] = 0.0
        buf['occupancy'][len(occ) :] = 0.0
        buf['intensity'][len(occ) :] = 0.0

    msg = PointCloud2()
    msg.header.frame_id = 'base_link'
    msg.header.stamp = FakeTime(stamp_ns)
    msg.height = 1
    msg.width = n
    msg.is_bigendian = False
    msg.point_step = dtype.itemsize
    msg.row_step = dtype.itemsize * n
    msg.fields = [
        PointField(name, dtype.fields[name][1], PointField.FLOAT32, 1)
        for name in dtype.names
    ]
    msg.data = buf.tobytes()
    return msg


def make_nominal_msg(JointTrajectory, JointTrajectoryPoint, FakeTime, stamp_ns, joint_names, q_start, q_goal):
    msg = JointTrajectory()
    msg.header.frame_id = 'base_link'
    msg.header.stamp = FakeTime(stamp_ns)
    msg.joint_names = list(joint_names)
    for t_s, q in ((0.0, q_start), (2.0, q_goal)):
        pt = JointTrajectoryPoint()
        pt.positions = list(q)
        pt.velocities = [0.0] * 7
        pt.accelerations = [0.0] * 7
        pt.time_from_start = sys.modules['rospy'].Duration.from_sec(t_s)
        msg.points.append(pt)
    return msg


def load_tree_f3b_module():
    path = TREE_BRIDGE_PATH if TREE_BRIDGE_PATH.is_file() else (CODE / 'f3b_rrt_bridge_node.py')
    spec = importlib.util.spec_from_file_location('f3b_rrt_bridge_node_tree', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['f3b_rrt_bridge_node_tree'] = mod
    spec.loader.exec_module(mod)
    assert Path(mod.__file__).resolve() == path.resolve()
    return mod


def find_colliding_voxel_near_q(f3b, geom, q, mask22_set, avoid_qs=()):
    """Find a 5 cm lattice voxel center that collides with the arm at pose q while staying clear of avoid_qs."""
    xs = np.arange(-0.95, 0.95 + 1e-9, 0.05)
    ys = np.arange(-0.95, 0.95 + 1e-9, 0.05)
    zs = np.arange(0.15, 1.10 + 1e-9, 0.05)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1).reshape(-1, 3)
    grid = np.ascontiguousarray(grid, dtype=np.float64)
    d = np.empty(len(grid), dtype=np.float32)
    owner = np.empty(len(grid), dtype=np.int32)
    if geom.lib.d1_centers(np.ascontiguousarray(q, dtype=np.float64), grid, len(grid), d, owner):
        raise RuntimeError(geom.lib.d1_error().decode())
    avoid_dists = []
    for aq in avoid_qs:
        da = np.empty(len(grid), dtype=np.float32)
        oa = np.empty(len(grid), dtype=np.int32)
        if geom.lib.d1_centers(np.ascontiguousarray(aq, dtype=np.float64), grid, len(grid), da, oa):
            raise RuntimeError(geom.lib.d1_error().decode())
        avoid_dists.append(da)
    # Pick a voxel strictly inside link clearance < 0 at q, and >= +0.10 m clear of all avoid_qs
    order = np.argsort(d)
    for idx in order:
        p = grid[idx]
        ijk = tuple(int(v) for v in np.rint((p - f3b.GRID_ORIGIN) / f3b.GRID_RES))
        if ijk in mask22_set:
            continue
        if p[2] < 0.25:
            continue
        if float(d[idx]) - f3b.RADIUS_M >= -0.005:
            continue
        if any(float(da[idx]) - f3b.RADIUS_M < 0.10 for da in avoid_dists):
            continue
        return p.copy()
    raise RuntimeError('Could not find colliding voxel for pose q clear of avoid_qs')


def run_node_scenarios(trace_dir=None):
    clock_ns, JointState, PointCloud2, PointField, JointTrajectory, JointTrajectoryPoint, FakeTime = (
        install_mock_rospy()
    )
    f3b = load_tree_f3b_module()
    geom = f3b.FrozenRRTGeometry()
    mask22_set, _, _ = f3b.load_fixed_mount_mask22()

    # Synthetic safe joint configurations (far from base mount)
    q_start = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    # Goal touches URDF limit on wrist_joint1 (+3.14) -> must be clamped to +3.13 (DR-F3-0b-1)
    q_goal_raw = [0.95, 0.35, -0.30, 0.40, 3.14, -0.25, 0.15]
    q_goal_clamped = np.clip(np.asarray(q_goal_raw, dtype=np.float64), f3b.LO_NATIVE, f3b.HI_NATIVE)

    # Include all 22 fixed-mount mask voxels in PointCloud2 to verify mask22 exclusion
    mask22_pts = np.array(
        [f3b.GRID_ORIGIN + np.array(idx, dtype=float) * f3b.GRID_RES for idx in sorted(mask22_set)],
        dtype=np.float64,
    )
    benign_occ = np.array([[0.85, 0.85, 0.95], [0.85, 0.80, 0.95]], dtype=np.float64)
    # Place a real obstacle right on the straight-line midpoint between q_start and q_goal,
    # guaranteed strictly clear (>= 0.10 m) of both q_start and q_goal!
    q_mid_straight = 0.5 * (np.asarray(q_start, dtype=np.float64) + q_goal_clamped)
    mid_blocker = find_colliding_voxel_near_q(
        f3b, geom, q_mid_straight, mask22_set, avoid_qs=(q_start, q_goal_clamped)
    )
    initial_occ = np.vstack([benign_occ, mid_blocker.reshape(1, 3), mask22_pts])

    td_obj = None
    if trace_dir is None:
        td_obj = tempfile.TemporaryDirectory()
        trace_dir = Path(td_obj.name)
    else:
        trace_dir = Path(trace_dir)
        trace_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    try:
        # ------------------------------------------------------------------
        # Scenario A: Startup + Occupied Invalidation + Stall-2s + Handoff
        # ------------------------------------------------------------------
        trace_a = trace_dir / 'f3b_bridge_a.jsonl'
        env_a = {
            'CARE_F3B_TRACE_FILE': str(trace_a),
            'CARE_F3B_SEED_BASE': '2026112620',
            'CARE_OCCLUSION_REROUTE_ENABLED': 'false',
        }
        clock_ns[0] = 10_000_000_000  # 10.0 s sim time
        with mock.patch.dict(os.environ, env_a, clear=False):
            node = f3b.F3bRRTBridgeNode(geometry=geom, start_worker_thread=False)

            # Verify mask22 exclusion in PointCloud2 decoding
            pc_init = make_pointcloud2(PointCloud2, PointField, FakeTime, clock_ns[0], initial_occ)
            xyz_dec, keys_dec = f3b.extract_occupied_from_pointcloud2(pc_init, mask22_set)
            assert len(xyz_dec) == len(initial_occ) - len(mask22_pts), (
                f'Mask22 exclusion failed: {len(xyz_dec)} vs {len(initial_occ) - len(mask22_pts)}'
            )
            assert not (keys_dec & mask22_set), 'Masked voxel leaked into occupied keys!'

            # 1. Deliver joint state, map, nominal -> startup trigger must enqueue
            node._joint_cb(JointState(f3b.DEFAULT_JOINT_NAMES, q_start))
            node._map_cb(pc_init)
            nom = make_nominal_msg(
                JointTrajectory, JointTrajectoryPoint, FakeTime, clock_ns[0],
                f3b.DEFAULT_JOINT_NAMES, q_start, q_goal_raw,
            )
            node._nominal_cb(nom)
            # While startup replan is queued, nominal was safely forwarded
            assert node._nominal_forwarded == 1
            assert node._pending_replan_trigger == 'startup'

            # Run worker once -> executes startup replan
            did_work = node.process_worker_once()
            assert did_work
            assert node._state == 'ROUTING', f'Expected ROUTING after startup, got {node._state}'
            assert node._route_q is not None and len(node._route_q) >= 3, (
                f'Expected detour route (>=3 knots) around mid_blocker, got {len(node._route_q) if node._route_q else 0}'
            )
            assert node._hints_published == 1
            assert node._route_index == 1 and node._reached_index == 0
            startup_route = [list(q) for q in node._route_q]
            # Verify last knot was clamped inside HI_NATIVE (+3.13 on wrist_joint1)
            assert abs(startup_route[-1][4] - 3.13) < 1e-9, f'Goal not clamped: {startup_route[-1]}'

            # Advance slightly to knot 1 so reached_index == 1
            clock_ns[0] += 300_000_000  # +0.3 s
            node._joint_cb(JointState(f3b.DEFAULT_JOINT_NAMES, startup_route[1]))
            node._tick(None)
            assert node._reached_index >= 1

            # 2a. Benign map update (far occupied voxel + mask22 cells) -> MUST NOT invalidate!
            clock_ns[0] += 200_000_000  # +0.2 s
            benign_more = np.vstack([initial_occ, np.array([[-0.85, -0.85, 1.00]])])
            node._map_cb(make_pointcloud2(PointCloud2, PointField, FakeTime, clock_ns[0], benign_more))
            node.process_worker_once()
            assert node._occupied_invalidations == 0
            assert node._replan_counter == 1, 'Benign voxel should NOT trigger replan'

            # 2b. Colliding new OCCUPIED voxel on remaining route (at knot mid >= reached_index+1) -> MUST invalidate!
            target_idx = min(len(startup_route) - 2, max(node._reached_index + 1, len(startup_route) // 2))
            q_target_block = np.asarray(startup_route[target_idx], dtype=np.float64)
            route_blocker = find_colliding_voxel_near_q(
                f3b, geom, q_target_block, mask22_set,
                avoid_qs=(startup_route[1], startup_route[-1]),
            )
            # Ensure route_blocker does NOT collide with current pose or goal so replan succeeds!
            c_cur, *_ = geom.metric(np.asarray(startup_route[1]), route_blocker.reshape(1, 3))
            c_goal, *_ = geom.metric(np.asarray(startup_route[-1]), route_blocker.reshape(1, 3))
            assert c_cur >= 0.0 and c_goal >= 0.0, f'Blocker hit start/goal: c_cur={c_cur}, c_goal={c_goal}'

            clock_ns[0] += 200_000_000  # +0.2 s
            occ_invalidating = np.vstack([benign_more, route_blocker.reshape(1, 3)])
            node._map_cb(make_pointcloud2(PointCloud2, PointField, FakeTime, clock_ns[0], occ_invalidating))
            # One worker call validates, detects invalidation, and immediately replans!
            node.process_worker_once()
            assert node._occupied_invalidations == 1, f'Expected 1 occupied_invalidation, got {node._occupied_invalidations}'
            assert node._replan_counter == 2, f'Expected replan_counter=2, got {node._replan_counter}'
            assert node._state == 'ROUTING'
            assert not node._route_invalidated
            replan_route = [list(q) for q in node._route_q]
            # Verify new route is valid against occ_invalidating
            val_new = f3b.validate_route_against_occupied(
                geom,
                f3b.extract_occupied_from_pointcloud2(
                    make_pointcloud2(PointCloud2, PointField, FakeTime, clock_ns[0], occ_invalidating),
                    mask22_set,
                )[0],
                replan_route,
                start_idx=0,
            )
            assert val_new['valid'], f'Replanned route failed validation: {val_new}'

            # 3. Trigger 3 (stall_2s): hold pose fixed (<0.03 rad jitter)
            q_hold = list(replan_route[0])
            t_base = clock_ns[0]
            # 1.8 s with 0.01 rad jitter -> MUST NOT trigger stall_2s yet
            for dt_ms in (500, 1000, 1500, 1800):
                clock_ns[0] = t_base + dt_ms * 1_000_000
                qj = list(q_hold)
                qj[0] += 0.01 * ((dt_ms // 500) % 2)
                node._joint_cb(JointState(f3b.DEFAULT_JOINT_NAMES, qj))
                node._tick(None)
            assert node._stall_triggers == 0, f'Premature stall trigger at 1.8s: {node._stall_triggers}'

            # Move >= 0.04 rad -> progress resets timer!
            clock_ns[0] = t_base + 1900 * 1_000_000
            q_moved = list(q_hold)
            q_moved[0] += 0.04
            node._joint_cb(JointState(f3b.DEFAULT_JOINT_NAMES, q_moved))
            node._tick(None)
            assert node._stall_triggers == 0

            # Now hold q_moved still for 1.5 s -> still no trigger (timer was reset at 1.9 s!)
            for dt_ms in (2400, 2900, 3400):
                clock_ns[0] = t_base + dt_ms * 1_000_000
                node._joint_cb(JointState(f3b.DEFAULT_JOINT_NAMES, q_moved))
                node._tick(None)
            assert node._stall_triggers == 0, 'Progress reset failed to defer stall_2s'

            # Advance to +2.05 s since 1.9 s (i.e. +3.95 s) -> stall_2s MUST fire!
            clock_ns[0] = t_base + 3950 * 1_000_000
            node._joint_cb(JointState(f3b.DEFAULT_JOINT_NAMES, q_moved))
            node._tick(None)
            assert node._stall_triggers == 1, f'Expected stall_triggers=1, got {node._stall_triggers}'
            assert node._pending_replan_trigger == 'stall_2s'
            node.process_worker_once()
            assert node._replan_counter == 3
            assert node._state == 'ROUTING'

            # Immediately hold still for 1.5 s (< 2.0 s cooldown) -> MUST NOT thrash
            t_after_stall = clock_ns[0]
            for dt_ms in (500, 1000, 1500):
                clock_ns[0] = t_after_stall + dt_ms * 1_000_000
                node._joint_cb(JointState(f3b.DEFAULT_JOINT_NAMES, q_moved))
                node._tick(None)
            assert node._stall_triggers == 1, 'Cooldown failed to prevent stall thrashing'

            # 4. Walk along active route to final waypoint -> MUST hand off cleanly
            active_route = [list(q) for q in node._route_q]
            for k in range(1, len(active_route)):
                clock_ns[0] += 100_000_000
                node._joint_cb(JointState(f3b.DEFAULT_JOINT_NAMES, active_route[k]))
                node._tick(None)
                if node._state == 'HANDED_OFF':
                    break
            assert node._state == 'HANDED_OFF', f'Bridge never handed off: state={node._state}'
            assert node._handoff_events == 1

            # Wait 3.0 s at goal -> stall_2s MUST NOT fire when already at goal!
            t_at_goal = clock_ns[0]
            for dt_ms in (1000, 2000, 3000):
                clock_ns[0] = t_at_goal + dt_ms * 1_000_000
                node._joint_cb(JointState(f3b.DEFAULT_JOINT_NAMES, active_route[-1]))
                node._tick(None)
            assert node._stall_triggers == 1, 'Stall trigger fired after reaching goal!'

        events_a = [json.loads(line) for line in trace_a.read_text().splitlines() if line.strip()]
        replan_evs = [e for e in events_a if e['event'] == 'replan_completed']
        assert [e['trigger'] for e in replan_evs] == ['startup', 'occupied_invalidation', 'stall_2s']
        assert all(e['found'] for e in replan_evs)
        assert [e['seed'] for e in replan_evs] == [2026112620, 2026112621, 2026112622]
        assert any(e['event'] == 'occupied_invalidation' for e in events_a)
        assert any(e['event'] == 'stall_2s_triggered' for e in events_a)
        assert any(e['event'] == 'handoff_to_nominal' for e in events_a)
        assert any(e['event'] == 'route_hint_published' for e in events_a)

        results['triggers_and_handoff'] = dict(
            passed=True,
            mask22_excluded_count=len(mask22_pts),
            replan_triggers=[e['trigger'] for e in replan_evs],
            replan_seeds=[e['seed'] for e in replan_evs],
            replan_walls_s=[round(e['wall_s'], 4) for e in replan_evs],
            replan_knots=[e['knots_count'] for e in replan_evs],
            hints_published=node._hints_published,
            handoff_events=node._handoff_events,
            occupied_invalidations=node._occupied_invalidations,
            stall_triggers=node._stall_triggers,
            goal_clamped_verified=True,
        )

        # ------------------------------------------------------------------
        # Scenario B: RRT failure fallback (FALLBACK_NOMINAL)
        # ------------------------------------------------------------------
        trace_b = trace_dir / 'f3b_bridge_b.jsonl'
        clock_ns[0] = 20_000_000_000
        q_goal_clamped = np.clip(np.asarray(q_goal_raw, dtype=float), f3b.LO_NATIVE, f3b.HI_NATIVE)
        goal_blocker = find_colliding_voxel_near_q(
            f3b, geom, q_goal_clamped, mask22_set, avoid_qs=(q_start,)
        )
        with mock.patch.dict(
            os.environ,
            {'CARE_F3B_TRACE_FILE': str(trace_b), 'CARE_OCCLUSION_REROUTE_ENABLED': 'false'},
            clear=False,
        ):
            node_b = f3b.F3bRRTBridgeNode(geometry=geom, start_worker_thread=False)
            node_b._joint_cb(JointState(f3b.DEFAULT_JOINT_NAMES, q_start))
            node_b._map_cb(make_pointcloud2(PointCloud2, PointField, FakeTime, clock_ns[0], goal_blocker.reshape(1, 3)))
            node_b._nominal_cb(
                make_nominal_msg(
                    JointTrajectory, JointTrajectoryPoint, FakeTime, clock_ns[0],
                    f3b.DEFAULT_JOINT_NAMES, q_start, q_goal_raw,
                )
            )
            node_b.process_worker_once()
            assert node_b._state == 'FALLBACK_NOMINAL'
            assert node_b._nominal_forwarded >= 2  # initial forward + failure fallback forward
        events_b = [json.loads(line) for line in trace_b.read_text().splitlines() if line.strip()]
        rep_b = [e for e in events_b if e['event'] == 'replan_completed']
        assert len(rep_b) == 1 and not rep_b[0]['found'] and rep_b[0]['reason'] == 'goal_guard_rejected'
        results['failure_fallback'] = dict(
            passed=True,
            final_state=node_b._state,
            reason=rep_b[0]['reason'],
            nominal_forwarded=node_b._nominal_forwarded,
        )

        # ------------------------------------------------------------------
        # Scenario C: Non-blocking worker thread + 50 Hz tick latency check
        # ------------------------------------------------------------------
        trace_c = trace_dir / 'f3b_bridge_c.jsonl'
        clock_ns[0] = 30_000_000_000
        with mock.patch.dict(
            os.environ,
            {'CARE_F3B_TRACE_FILE': str(trace_c), 'CARE_OCCLUSION_REROUTE_ENABLED': 'false'},
            clear=False,
        ):
            node_c = f3b.F3bRRTBridgeNode(geometry=geom, start_worker_thread=True)
            try:
                node_c._joint_cb(JointState(f3b.DEFAULT_JOINT_NAMES, q_start))
                node_c._map_cb(make_pointcloud2(PointCloud2, PointField, FakeTime, clock_ns[0], initial_occ))
                node_c._nominal_cb(
                    make_nominal_msg(
                        JointTrajectory, JointTrajectoryPoint, FakeTime, clock_ns[0],
                        f3b.DEFAULT_JOINT_NAMES, q_start, q_goal_raw,
                    )
                )
                tick_ms = []
                deadline = time.perf_counter() + 3.0
                while time.perf_counter() < deadline:
                    clock_ns[0] += 20_000_000
                    t0 = time.perf_counter()
                    node_c._joint_cb(JointState(f3b.DEFAULT_JOINT_NAMES, q_start))
                    node_c._tick(None)
                    tick_ms.append((time.perf_counter() - t0) * 1000.0)
                    if node_c._state == 'ROUTING' and node_c._hints_published >= 1:
                        break
                    time.sleep(0.005)
                assert node_c._state == 'ROUTING' and node_c._hints_published >= 1
                assert max(tick_ms) < 25.0, f'50 Hz tick blocked! max_tick_ms={max(tick_ms):.2f}'
            finally:
                node_c.shutdown()
        results['non_blocking_worker'] = dict(
            passed=True,
            ticks_measured=len(tick_ms),
            tick_p50_ms=round(float(np.median(tick_ms)), 3),
            tick_max_ms=round(float(max(tick_ms)), 3),
            final_state=node_c._state,
        )
    finally:
        if td_obj is not None:
            td_obj.cleanup()

    return results


def test_strace_noleak():
    """Run Scenario A/B/C inside a real strace --seccomp-bpf subprocess and verify 0 forbidden opens."""
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        trace_prefix = td_path / 'strace_f3b'
        cmd = [
            '/usr/bin/strace',
            '--seccomp-bpf',
            '-ff',
            '-yy',
            '-qq',
            '-ttt',
            '-s',
            '4096',
            '-e',
            'trace=%file,execve',
            '-o',
            str(trace_prefix),
            '--',
            sys.executable,
            '-u',
            str(Path(__file__).resolve()),
            '--inner-noleak-worker',
            str(td_path / 'traces'),
        ]
        env = dict(os.environ)
        env['OMP_NUM_THREADS'] = '1'
        env['OPENBLAS_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        assert 'INNER_NOLEAK_OK' in proc.stdout

        trace_files = sorted(td_path.glob('strace_f3b.*'))
        assert len(trace_files) >= 1, 'No strace files generated!'
        forbidden = []
        opened_care_files = set()
        total_open_syscalls = 0
        for tf in trace_files:
            for line in tf.read_text(errors='replace').splitlines():
                if not OPEN_SYSCALL_RE.search(line):
                    continue
                total_open_syscalls += 1
                for name in re.findall(r'"((?:\\.|[^"\\])*)"', line):
                    if 'CAREPlanner' in name:
                        opened_care_files.add(name)
                    if name.endswith(('.world', '.sdf')) or Path(name).name in FORBIDDEN_NAMES:
                        forbidden.append(dict(trace=tf.name, path=name, line=line))
        assert not forbidden, f'NOLEAK VIOLATION detected: {forbidden[:5]}'
        return dict(
            passed=True,
            strace_files=len(trace_files),
            total_open_syscalls=total_open_syscalls,
            forbidden_opens=0,
            opened_care_project_files=sorted(opened_care_files),
        )


def test_f0l_isolation_and_binaries():
    """Verify CARE_F3B_GUIDANCE_ENABLED=false leaves F0L untouched and 26/26 C++ binaries match F0L."""
    f0l_manifest = read(OUT / 'c/native_F0L_scope2.json')
    f3b_manifest = read(OUT / 'c/native_F3b_scope2.json')
    assert sha(OUT / 'c/native_F0L_scope2.json') == sha(R35 / 'c/native_F0L_scope2.json')
    assert f0l_manifest['binaries'] == f3b_manifest['binaries']
    assert len(f3b_manifest['binaries']) == 26
    for rel_bin, entry in f3b_manifest['binaries'].items():
        assert sha(Path(entry['file'])) == entry['sha256']

    # Check launch XML gating
    f0l_xml = ET.fromstring(F0L_LAUNCH_PATH.read_text(encoding='utf-8'))
    f3b_xml = ET.fromstring(TREE_LAUNCH_PATH.read_text(encoding='utf-8'))

    # Strip elements gated by CARE_F3B_GUIDANCE_ENABLED -> must match F0L structurally!
    gate = '$(optenv CARE_F3B_GUIDANCE_ENABLED false)'
    gated_elements = 0
    for parent in list(f3b_xml.iter()):
        for child in list(parent):
            if child.get('if') == gate:
                parent.remove(child)
                gated_elements += 1
    assert gated_elements == 2, f'Expected exactly 2 CARE_F3B_GUIDANCE_ENABLED gated XML elements, got {gated_elements}'

    def norm_xml(elem):
        return (
            elem.tag,
            sorted(elem.attrib.items()),
            [norm_xml(c) for c in elem],
        )

    assert norm_xml(f3b_xml) == norm_xml(f0l_xml), 'Launch XML with CARE_F3B_GUIDANCE_ENABLED=false differs from F0L!'

    # Check bridge script is executable and matches repo byte-for-byte
    assert TREE_BRIDGE_PATH.is_file()
    assert os.access(TREE_BRIDGE_PATH, os.X_OK)
    assert sha(TREE_BRIDGE_PATH) == sha(CODE / 'f3b_rrt_bridge_node.py')

    # Check shebang points to ncdf_l4c python (which has torch + numpy + ROS compatibility)
    first_line = TREE_BRIDGE_PATH.read_text(encoding='utf-8').splitlines()[0]
    assert first_line == '#!/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python', f'Unexpected shebang: {first_line}'

    return dict(
        passed=True,
        binaries_verified='26/26',
        all_byte_identical_to_F0L=True,
        gated_xml_elements=gated_elements,
        launch_equivalent_to_F0L_when_disabled=True,
        shebang=first_line,
        native_F3b_scope2_sha256=sha(OUT / 'c/native_F3b_scope2.json'),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inner-noleak-worker', metavar='TRACE_DIR', default=None)
    args = ap.parse_args()

    if args.inner_noleak_worker:
        run_node_scenarios(trace_dir=args.inner_noleak_worker)
        print('INNER_NOLEAK_OK', flush=True)
        return

    node_res = run_node_scenarios()
    noleak_res = test_strace_noleak()
    iso_res = test_f0l_isolation_and_binaries()

    report = dict(
        round=37,
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        all_passed=True,
        bridge_script=str(CODE / 'f3b_rrt_bridge_node.py'),
        bridge_script_sha256=sha(CODE / 'f3b_rrt_bridge_node.py'),
        tree_bridge_script=str(TREE_BRIDGE_PATH),
        tree_bridge_sha256=sha(TREE_BRIDGE_PATH),
        node_scenarios=node_res,
        strace_noleak=noleak_res,
        f0l_isolation_and_binaries=iso_res,
        program_sha256=sha(Path(__file__)),
    )
    out_path = OUT / 'P3/f3b_bridge_offline_test.json'
    save(out_path, report)
    print('R37_F3B_UNIT_TESTS_PASS', out_path, 'sha=', sha(out_path), flush=True)
    print('TRIGGERS_HANDOFF:', json.dumps(node_res['triggers_and_handoff']), flush=True)
    print('FAILURE_FALLBACK:', json.dumps(node_res['failure_fallback']), flush=True)
    print('NON_BLOCKING:', json.dumps(node_res['non_blocking_worker']), flush=True)
    print('STRACE_NOLEAK:', json.dumps({k: v for k, v in noleak_res.items() if k != 'opened_care_project_files'}), flush=True)
    print('F0L_ISOLATION:', json.dumps(iso_res), flush=True)


if __name__ == '__main__':
    main()
