"""Offline unit tests for Round 37 P1 KM-R bridge fix (4th approved fix):
1. Replay against actual c642r36rhkr019e1retry2 physics.bin (both L-inf and L2 comparison + full KMRRouteBridgeNode).
2. Synthetic trajectories across all 8 formal KM-R routes + 2-knot edge case + off-route overshoot case.
3. Rule 7 NOLEAK verification (route file opened/read exactly once in __init__, 0 runtime reads).
4. Per-window gcdf_occupied_rejection_stats verification (matching H1 <=0.01 rad terminal L2 clustering).
"""
import builtins
import importlib.util
import io
import json
import os
import sys
import tempfile
import time
import types
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

CODE = Path(__file__).resolve().parent
for _p in reversed((
    CODE,
    CODE.parent / 'viscdf_round36',
    CODE.parent / 'viscdf_round35',
    CODE.parent / 'viscdf_round34',
    CODE.parent / 'viscdf_round32',
    CODE.parent / 'viscdf_round32/harness',
)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common37 import OUT, R35, R36, beijing_now, read, save, sha
from kmr_qualification37 import gcdf_occupied_rejection_stats


def install_mock_rospy():
    """Install minimal in-memory rospy & ROS message stubs for offline node testing."""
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
        def __init__(self, topic, msg_type, cb, queue_size=1):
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
    rospy_mod.logerr_throttle = lambda *a, **k: None
    rospy_mod.init_node = lambda *a, **k: None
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

    return clock_ns, JointState, JointTrajectory, JointTrajectoryPoint, FakeTime


def load_r37_bridge_module():
    path = CODE / 'kmr_route_bridge_node.py'
    spec = importlib.util.spec_from_file_location('kmr_route_bridge_node_r37', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['kmr_route_bridge_node_r37'] = mod
    spec.loader.exec_module(mod)
    assert Path(mod.__file__).resolve() == path.resolve()
    return mod


def test_rehearsal_physics_replay():
    from window_score import PHYSICS
    clock_ns, JointState, JointTrajectory, JointTrajectoryPoint, FakeTime = install_mock_rospy()
    bridge_mod = load_r37_bridge_module()

    rh_dir = R36 / 'windows/c642r36rhkr019e1retry2'
    res = read(rh_dir / 'result.json')
    arm_ns = int(res['clock']['arm_clock_ns'])
    cut_ns = int(res['clock']['cutoff_ros_ns'])
    phy = np.memmap(rh_dir / 'physics.bin', dtype=PHYSICS, mode='r')
    act = phy[(phy['ns'] >= arm_ns) & (phy['ns'] <= cut_ns)]
    qs = act['states'][:, :7]
    ts = act['ns']

    route_path = R36 / 'KMR/routes/4.json'
    route_doc = read(route_path)
    route_q = route_doc['route_q']

    # 1. Compare L-inf vs L2 on actual 20 ms ticks of c642r36rhkr019e1retry2
    metric_compare = {}
    for metric in ('linf', 'l2'):
        reached_idx = 0
        route_idx = 1
        hints = 0
        handoff_sim_s = None
        handoff_reason = None
        handoff_dist = None
        last_pub_s = -1e9
        wp_history = []
        for k in range(0, len(qs), 20):  # 50 Hz = 20 ms
            sim_s = (int(ts[k]) - arm_ns) * 1e-9
            q = qs[k].tolist()
            step = bridge_mod.compute_waypoint_step(
                q, route_q, reached_idx, route_idx, hints,
                waypoint_tol_rad=0.15, handoff_tol_rad=0.15, metric=metric,
            )
            if k == 0:
                assert step['closest_index'] == 0, f'{metric}: t=0 closest_index != 0: {step}'
                assert step['new_route_index'] == 1, f'{metric}: t=0 route_index != 1: {step}'
                assert not step['should_handoff'], f'{metric}: t=0 handed off prematurely'
            assert step['new_reached_index'] >= reached_idx
            assert step['new_route_index'] >= route_idx
            reached_idx = step['new_reached_index']
            route_idx = step['new_route_index']
            if step['should_handoff']:
                handoff_sim_s = sim_s
                handoff_reason = step['handoff_reason']
                handoff_dist = step['dist_to_final_linf']
                break
            if k == 0 or step['advanced'] or (sim_s - last_pub_s >= 0.75):
                hints += 1
                last_pub_s = sim_s
                wp_history.append((round(sim_s, 3), reached_idx, route_idx))
        assert hints > 0 and handoff_sim_s is not None, f'{metric} failed to hand off on c642r36rhkr019e1retry2'
        metric_compare[metric] = dict(
            hints_published=hints,
            handoff_sim_s=round(handoff_sim_s, 4),
            handoff_reason=handoff_reason,
            handoff_dist_linf_rad=round(handoff_dist, 6),
            wp_history=wp_history,
        )

    # 2. Full KMRRouteBridgeNode replay + Rule 7 NOLEAK read-count instrumentation
    with tempfile.TemporaryDirectory() as td:
        trace_file = Path(td) / 'kmr_bridge.jsonl'
        route_resolved = str(route_path.resolve())
        open_log = []
        orig_read_bytes = Path.read_bytes
        orig_open = builtins.open

        def tracked_read_bytes(self_path):
            if str(self_path.resolve()) == route_resolved:
                open_log.append(('read_bytes', clock_ns[0], str(self_path)))
            return orig_read_bytes(self_path)

        def tracked_open(file, *args, **kwargs):
            try:
                rp = str(Path(file).resolve())
                if rp == route_resolved or str(file).endswith(('.world', '.sdf')):
                    open_log.append(('open', clock_ns[0], str(file)))
            except Exception:
                pass
            return orig_open(file, *args, **kwargs)

        clock_ns[0] = 7_697_000_000  # Pre-arm init time (matching R36 trace)
        env_patch = {
            'CARE_KMR_ROUTE_FILE': str(route_path),
            'CARE_KMR_TRACE_FILE': str(trace_file),
            'CARE_OCCLUSION_REROUTE_ENABLED': 'false',
        }
        with mock.patch.dict(os.environ, env_patch, clear=False), \
             mock.patch.object(Path, 'read_bytes', tracked_read_bytes), \
             mock.patch.object(builtins, 'open', tracked_open):
            node = bridge_mod.KMRRouteBridgeNode()
            init_opens = list(open_log)
            assert len(init_opens) == 1, f'Expected 1 init route read, got {init_opens}'

            # Deliver initial joint state at arm_ns
            clock_ns[0] = arm_ns
            node._joint_cb(JointState(bridge_mod.DEFAULT_JOINT_NAMES, qs[0].tolist()))

            # Deliver initial nominal trajectory at arm_ns + 60 ms (matching R36 trace 20.647s)
            clock_ns[0] = arm_ns + 60_000_000
            nom = JointTrajectory()
            nom.header.frame_id = 'base_link'
            nom.header.stamp = FakeTime(clock_ns[0])
            nom.joint_names = list(bridge_mod.DEFAULT_JOINT_NAMES)
            pt0 = JointTrajectoryPoint()
            pt0.positions = route_doc['q_start']
            pt1 = JointTrajectoryPoint()
            pt1.positions = route_doc['q_goal']
            nom.points = [pt0, pt1]
            node._nominal_cb(nom)

            assert node._state == 'ROUTING'
            assert node._hints_published == 1
            assert node._route_index == 1
            assert node._reached_index == 0

            # Replay 20 ms ticks across first 5 seconds of actual physics.bin
            for k in range(60, 5000, 20):
                clock_ns[0] = int(ts[k])
                node._joint_cb(JointState(bridge_mod.DEFAULT_JOINT_NAMES, qs[k].tolist()))
                node._tick(None)
                if k == 2000:
                    # Also verify nominal forwarding after handoff
                    nom2 = JointTrajectory()
                    nom2.header.frame_id = 'base_link'
                    nom2.header.stamp = FakeTime(clock_ns[0])
                    nom2.joint_names = list(bridge_mod.DEFAULT_JOINT_NAMES)
                    nom2.points = [pt0, pt1]
                    node._nominal_cb(nom2)

            runtime_opens = open_log[len(init_opens):]
            assert len(runtime_opens) == 0, f'Rule 7 runtime opens detected: {runtime_opens}'
            assert node._state == 'HANDED_OFF', f'Bridge never handed off: state={node._state}'
            assert node._hints_published >= 1
            assert node._handoff_ros_ns is not None
            assert node._nominal_forwarded >= 2  # 1 at handoff + 1 post-handoff nominal

        trace_events = [json.loads(line) for line in trace_file.read_text().splitlines() if line.strip()]
        hints_ev = [e for e in trace_events if e['event'] == 'route_hint_published']
        handoff_ev = [e for e in trace_events if e['event'] == 'handoff_to_nominal']
        assert len(hints_ev) == node._hints_published and len(hints_ev) > 0
        assert len(handoff_ev) == 1

        node_replay = dict(
            state_final=node._state,
            hints_published=node._hints_published,
            waypoint_sequence=[e['waypoint_index'] for e in hints_ev],
            reached_sequence=[e['reached_index'] for e in hints_ev],
            handoff_events=len(handoff_ev),
            handoff_sim_s=round((handoff_ev[0]['handoff_ros_ns'] - arm_ns) * 1e-9, 4),
            handoff_reason=handoff_ev[0]['handoff_reason'],
            handoff_dist_linf_rad=round(handoff_ev[0]['distance_linf_rad'], 6),
            nominal_forwarded_total=node._nominal_forwarded,
            rule7_init_route_reads=len(init_opens),
            rule7_runtime_route_reads=len(runtime_opens),
        )

    return dict(metric_compare=metric_compare, full_node_replay=node_replay)


def test_all_formal_routes_and_edge_cases():
    bridge_mod = sys.modules['kmr_route_bridge_node_r37']

    sel = read(R36 / 'KMR/route_selection.json')
    results = []
    for info in sel['formal_routes']:
        rdoc = read(Path(info['route_file']))
        rq = np.asarray(rdoc['route_q'], dtype=float)
        last_idx = len(rq) - 1

        # Build a unit vector strictly orthogonal to the final segment so the 0.18 rad offset
        # is a true transverse tracking error (not a backward shift toward rq[-2]).
        tangent = rq[-1] - rq[-2]
        tangent = tangent / max(float(np.linalg.norm(tangent)), 1e-12)
        basis = np.zeros(7)
        basis[int(np.argmin(np.abs(tangent)))] = 1.0
        orth = basis - float(np.dot(basis, tangent)) * tangent
        orth = orth / float(np.linalg.norm(orth))

        # Test both clean tracking (along route) and off-route perturbation (0.18 rad transverse > 0.15 tol)
        for mode_name, offset in (('clean', 0.0), ('perturbed_0.18rad_transverse', 0.18)):
            reached_idx = 0
            route_idx = 1
            hints = 0
            handoff_step = None
            handoff_reason = None
            # Build dense interpolated trajectory from knot 0 to last_idx
            samples = []
            for seg in range(last_idx):
                for alpha in np.linspace(0.0, 1.0, 5, endpoint=(seg == last_idx - 1)):
                    q = (1.0 - alpha) * rq[seg] + alpha * rq[seg + 1]
                    if seg > 0 or alpha > 0.0:
                        q = q + offset * orth
                    samples.append(q)

            for s_i, q in enumerate(samples):
                step = bridge_mod.compute_waypoint_step(
                    q.tolist(), rdoc['route_q'], reached_idx, route_idx, hints,
                    waypoint_tol_rad=0.15, handoff_tol_rad=0.15, metric='l2',
                )
                if s_i == 0:
                    assert step['closest_index'] == 0, f"{info['layout']} {mode_name}: t=0 closest != 0"
                    assert not step['should_handoff'], f"{info['layout']} {mode_name}: t=0 handoff"
                assert step['new_reached_index'] >= reached_idx
                assert step['new_route_index'] >= route_idx
                reached_idx = step['new_reached_index']
                route_idx = step['new_route_index']
                if step['should_handoff']:
                    handoff_step = s_i
                    handoff_reason = step['handoff_reason']
                    break
                if s_i == 0 or step['advanced']:
                    hints += 1

            assert hints >= 1 and handoff_step is not None, (
                f"Layout {info['layout']} ({mode_name}) failed: hints={hints}, handoff={handoff_step}"
            )
            results.append(
                dict(
                    layout=info['layout'],
                    name=info['name'],
                    knots=len(rq),
                    mode=mode_name,
                    hints_published=hints,
                    handoff_sample=handoff_step,
                    total_samples=len(samples),
                    handoff_reason=handoff_reason,
                )
            )

    # Edge case: minimal 2-knot route [q_start, q_end]
    short_route = [[0.0] * 7, [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    s0 = bridge_mod.compute_waypoint_step([0.0] * 7, short_route, 0, 1, 0)
    assert s0['closest_index'] == 0 and s0['new_reached_index'] == 0 and s0['new_route_index'] == 1
    assert not s0['should_handoff']
    # Still at q_start after hint 1 published -> MUST NOT hand off yet!
    s1 = bridge_mod.compute_waypoint_step([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], short_route, 0, 1, 1)
    assert s1['closest_index'] == 0 and not s1['should_handoff']
    # Halfway+ toward q_end -> closest becomes 1 == last_idx -> hands off!
    s2 = bridge_mod.compute_waypoint_step([0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], short_route, 0, 1, 1)
    assert s2['closest_index'] == 1 and s2['should_handoff'] and s2['handoff_reason'] == 'reached_last_waypoint'

    return dict(formal_route_checks=results, short_2knot_edge_case_passed=True)


def test_gcdf_occupied_metric_parity_with_h1():
    """Verify gcdf_occupied_rejection_stats matches H1's deduplication on an actual R35 KM window."""
    h1 = read(R36 / 'H1/h1_complete.json')
    # Pick layout 1061 (1 window in R35 KM, full 60 s in H1)
    row_1061 = next(d for d in h1['deduplication_table'] if d['layout'] == 1061)
    rep_tag = row_1061['clusters'][0]['rep_tag']
    zp = R35 / 'paper_windows/round35' / f'{rep_tag}.zip'
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        with zipfile.ZipFile(zp) as z:
            res = json.loads(z.read('window/result.json'))
            arm_ns = int(res['clock']['arm_clock_ns'])
            cut_ns = int(res['clock']['cutoff_ros_ns'])
            (td_path / 'verification_outcome.csv').write_bytes(z.read('native/verification_outcome.csv'))
            (td_path / 'raw_candidate_trajectory.csv').write_bytes(z.read('native/raw_candidate_trajectory.csv'))
        stats = gcdf_occupied_rejection_stats(td_path, arm_ns, cut_ns)
    assert stats['gcdf_occupied_count'] == row_1061['total_rejections'], (
        f"Count mismatch vs H1 on {rep_tag}: {stats['gcdf_occupied_count']} != {row_1061['total_rejections']}"
    )
    assert stats['distinct_rejected_candidates'] == row_1061['distinct_candidates_cc_l2'], (
        f"Distinct mismatch vs H1 on {rep_tag}: {stats['distinct_rejected_candidates']} != {row_1061['distinct_candidates_cc_l2']}"
    )
    assert stats['cluster_sizes'] == row_1061['proposal_counts']
    return dict(
        verified_tag=rep_tag,
        layout=1061,
        gcdf_occupied_count=stats['gcdf_occupied_count'],
        distinct_rejected_candidates=stats['distinct_rejected_candidates'],
        cluster_sizes=stats['cluster_sizes'],
        exact_match_with_H1=True,
    )


def main():
    replay_res = test_rehearsal_physics_replay()
    formal_res = test_all_formal_routes_and_edge_cases()
    gcdf_res = test_gcdf_occupied_metric_parity_with_h1()
    report = dict(
        round=37,
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        all_passed=True,
        bridge_script=str(CODE / 'kmr_route_bridge_node.py'),
        bridge_script_sha256=sha(CODE / 'kmr_route_bridge_node.py'),
        rehearsal_physics_replay=replay_res,
        formal_routes_and_edge_cases=formal_res,
        gcdf_occupied_metric_parity=gcdf_res,
        program_sha256=sha(Path(__file__)),
    )
    out_path = OUT / 'P1/kmr_bridge_offline_test.json'
    save(out_path, report)
    print('R37_KMR_UNIT_TESTS_PASS', out_path, 'sha=', sha(out_path), flush=True)
    print('REPLAY_COMPARE:', json.dumps(replay_res['metric_compare']), flush=True)
    print('FULL_NODE_REPLAY:', json.dumps(replay_res['full_node_replay']), flush=True)
    print('GCDF_METRIC_PARITY:', json.dumps(gcdf_res), flush=True)


if __name__ == '__main__':
    main()
