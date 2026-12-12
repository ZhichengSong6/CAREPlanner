#!/usr/bin/env python3
"""Diagnostic-only KM-R route bridge node (F0L-KMR, Round 37 4th approved fix).

Reads CARE_KMR_ROUTE_FILE exactly once inside __init__ before runtime/arming,
publishes receding waypoint segments of the certified/truncated route onto
/care_planner/task_trajectory, and hands off transparently to
/care_planner/nominal_task_trajectory (or /care_planner/task_trajectory when
occlusion reroute is disabled) upon reaching the truncation waypoint or
advancing to the last route waypoint.

Round 37 4th approved fix:
  1. Monotonic nearest-waypoint advancement (idx >= reached_index, joint-space L2)
     so waypoint tracking never stalls if the arm passes a waypoint outside a
     strict sphere or has single-joint offset, while keeping the published target
     ahead of the arm.
  2. Handoff triggers (after >= 1 route hint has been published) as soon as
     L-inf(q, route_q[last_idx]) <= 0.15 rad OR reached_index >= last_idx.

Never opens any scene, world, or route file during runtime, never modifies the
map, and never bypasses any safety verifier or controller.
"""
import copy
import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path

import rospy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

DEFAULT_JOINT_NAMES = (
    'joint1',
    'joint2',
    'joint3',
    'joint4',
    'wrist_joint1',
    'wrist_joint2',
    'wrist_joint3',
)
NATIVE_LIMITS = (
    (-3.13, 3.13),
    (-2.29, 2.29),
    (-3.13, 3.13),
    (-2.64, 2.64),
    (-3.13, 3.13),
    (-3.13, 3.13),
    (-1.19, 1.19),
)


def _linf(a, b):
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def _l2(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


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
    """Pure deterministic waypoint-advancement and handoff decision (unit-testable).

    Returns a dict with:
      - closest_index: nearest waypoint index in [reached_index, last_index]
      - new_reached_index: max(reached_index, closest_index) (monotonic)
      - new_route_index: active target waypoint index in [1, last_index] (monotonic)
      - advanced: True if reached_index or route_index increased
      - dist_to_final_linf: L-inf distance to route_q[last_index]
      - should_handoff: True iff hints_published >= 1 and (dist_to_final <= handoff_tol_rad or new_reached_index >= last_index)
      - handoff_reason: 'within_handoff_tol' | 'reached_last_waypoint' | None
    """
    last_index = len(route_q) - 1
    dist_fn = _linf if metric == 'linf' else _l2

    # 1. Nearest waypoint not earlier than already reached index (monotonic).
    closest_index = min(
        range(reached_index, last_index + 1),
        key=lambda idx: (dist_fn(q, route_q[idx]), idx),
    )
    new_reached_index = max(reached_index, closest_index)

    # 2. Keep active target waypoint ahead of reached_index, monotonic, and outside waypoint_tol_rad.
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


class KMRRouteBridgeNode:
    def __init__(self):
        self._lock = threading.RLock()
        self._trace_lock = threading.Lock()

        route_env = os.environ.get('CARE_KMR_ROUTE_FILE', '').strip()
        if not route_env:
            raise RuntimeError('CARE_KMR_ROUTE_FILE must be set for F0L-KMR bridge')
        route_path = Path(route_env)

        # Qualification Rule 7: read route file EXACTLY ONCE inside __init__ before runtime.
        raw_bytes = route_path.read_bytes()
        self._init_route_read_wall_ns = time.time_ns()
        self._init_route_read_ros_ns = rospy.Time.now().to_nsec()
        self._route_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        route_doc = json.loads(raw_bytes.decode('utf-8'))
        del raw_bytes

        self._layout = route_doc.get('layout')
        self._route_rule = route_doc.get('rule', 'unknown')
        self._truncated = bool(route_doc.get('truncated', False))
        self._joint_names = tuple(route_doc.get('joint_names', DEFAULT_JOINT_NAMES))
        if self._joint_names != DEFAULT_JOINT_NAMES:
            raise RuntimeError(f'Unexpected KMR route joint_names: {self._joint_names}')

        knots = route_doc.get('route_q', [])
        if len(knots) < 2:
            raise RuntimeError('KMR route must contain at least 2 knots')
        self._route_q = []
        for idx, q in enumerate(knots):
            if len(q) != 7 or not all(math.isfinite(float(v)) for v in q):
                raise RuntimeError(f'Non-finite or invalid DOF in KMR route knot {idx}')
            qf = [float(v) for v in q]
            for j, (v, (lo, hi)) in enumerate(zip(qf, NATIVE_LIMITS)):
                if v < lo - 1e-9 or v > hi + 1e-9:
                    raise RuntimeError(
                        f'KMR route knot {idx} joint {self._joint_names[j]}={v:.6f} '
                        f'outside native limit [{lo}, {hi}]'
                    )
            self._route_q.append(qf)
        del route_doc

        # Round 37 P1 4th approved fix: 0.15 rad L-inf tolerances and monotonic nearest-waypoint tracking.
        self._waypoint_tol_rad = float(rospy.get_param('~waypoint_advance_tolerance_rad', 0.15))
        self._handoff_tol_rad = float(rospy.get_param('~handoff_tolerance_rad', 0.15))
        self._ref_speed_rad_s = float(rospy.get_param('~reference_speed_rad_s', 0.50))
        self._republish_period_s = float(rospy.get_param('~republish_period_s', 0.75))
        self._joint_state_timeout_s = float(rospy.get_param('~joint_state_timeout_s', 0.25))

        trace_env = os.environ.get('CARE_KMR_TRACE_FILE', '').strip()
        if trace_env:
            self._trace_path = Path(trace_env)
        else:
            audit_dir = os.environ.get('CARE_VISCDF_AUDIT_DIR', '/tmp')
            self._trace_path = Path(audit_dir) / 'kmr_bridge.jsonl'
        self._trace_path.parent.mkdir(parents=True, exist_ok=True)

        self._state = 'WAITING_NOMINAL'
        self._active_mode = 'UNKNOWN'
        self._goal_revision = 0
        self._goal_key = None
        self._reached_index = 0
        self._route_index = 1
        self._latest_q = None
        self._latest_q_ros_s = -math.inf
        self._latest_nominal = None
        self._hints_published = 0
        self._nominal_forwarded = 0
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

        self._trace(
            'init_route_loaded',
            route_file=str(route_path),
            route_sha256=self._route_sha256,
            layout=self._layout,
            rule=self._route_rule,
            truncated=self._truncated,
            knots=len(self._route_q),
            init_route_read_wall_ns=self._init_route_read_wall_ns,
            init_route_read_ros_ns=self._init_route_read_ros_ns,
            waypoint_advance_tol_rad=self._waypoint_tol_rad,
            handoff_tol_rad=self._handoff_tol_rad,
            reference_speed_rad_s=self._ref_speed_rad_s,
            republish_period_s=self._republish_period_s,
            bridge_fix_revision='r37_fix4_monotonic_nearest_l2_handoff_linf_015',
            init_done_wall_ns=time.time_ns(),
        )

        # Register ROS subscribers and timer ONLY AFTER route file read is complete.
        self._subs = [
            rospy.Subscriber('/care_arm/joint_states', JointState, self._joint_cb, queue_size=1),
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
            '[kmr_route_bridge] initialized layout=%s knots=%d truncated=%s sha=%s fix=r37_fix4',
            self._layout,
            len(self._route_q),
            self._truncated,
            self._route_sha256[:12],
        )

    def _trace(self, event, **fields):
        now_ros = rospy.Time.now()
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
        now_s = rospy.Time.now().to_sec()
        with self._lock:
            self._latest_q = q
            self._latest_q_ros_s = now_s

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
        action = None
        forward_msg = None
        with self._lock:
            self._latest_nominal = copy.deepcopy(msg)
            if self._state == 'WAITING_NOMINAL':
                self._state = 'ROUTING'
                action = 'start_routing'
            elif self._state == 'HANDED_OFF':
                self._nominal_forwarded += 1
                action = 'forward_nominal'
                forward_msg = msg
                fwd_count = self._nominal_forwarded
        if action == 'start_routing':
            self._trace(
                'routing_started',
                nominal_stamp_ns=int(msg.header.stamp.to_nsec()),
                nominal_points=len(msg.points),
            )
            self._maybe_step(force_publish=True, reason='initial_nominal_received')
        elif action == 'forward_nominal':
            pub = self._nominal_handoff_pub if self._occlusion_reroute_active else self._task_pub
            pub.publish(forward_msg)
            self._trace(
                'nominal_forwarded',
                nominal_stamp_ns=int(forward_msg.header.stamp.to_nsec()),
                nominal_points=len(forward_msg.points),
                nominal_forwarded_count=fwd_count,
                handoff_topic='/care_planner/nominal_task_trajectory' if self._occlusion_reroute_active else '/care_planner/task_trajectory',
            )

    def _build_route_trajectory(self, measured_q, start_index, stamp):
        # LocalSparseSCPPlanner with CARE_ROLLING_TASK_OBSERVATION=true replaces
        # intermediate points with a straight quintic to points.back(); targeting
        # the active waypoint ensures every detour waypoint is followed in order.
        knots = [measured_q, self._route_q[start_index]]
        msg = JointTrajectory()
        msg.header.frame_id = 'base_link'
        msg.header.stamp = stamp
        msg.joint_names = list(self._joint_names)
        elapsed = 0.0
        for k, q in enumerate(knots):
            if k > 0:
                step = _linf(q, knots[k - 1])
                elapsed += max(0.05, step / max(self._ref_speed_rad_s, 1e-3))
            pt = JointTrajectoryPoint()
            pt.positions = list(q)
            pt.velocities = [0.0] * 7
            pt.accelerations = [0.0] * 7
            pt.time_from_start = rospy.Duration.from_sec(elapsed)
            msg.points.append(pt)
        return msg

    def _tick(self, _event):
        try:
            self._maybe_step(force_publish=False, reason='periodic')
        except Exception as exc:
            rospy.logerr_throttle(1.0, '[kmr_route_bridge] tick error: %s', exc)
            self._trace('runtime_error', error=repr(exc))

    def _maybe_step(self, force_publish=False, reason='periodic'):
        now = rospy.Time.now()
        now_s = now.to_sec()
        publish_msg = None
        handoff_msg = None
        handoff_info = None
        hint_info = None

        with self._lock:
            if self._state != 'ROUTING':
                return
            if self._latest_q is None:
                return
            age = now_s - self._latest_q_ros_s
            if not (0.0 <= age <= self._joint_state_timeout_s) and not force_publish:
                return
            q = list(self._latest_q)

            last_index = len(self._route_q) - 1
            step = compute_waypoint_step(
                q=q,
                route_q=self._route_q,
                reached_index=self._reached_index,
                route_index=self._route_index,
                hints_published=self._hints_published,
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
                self._handoff_ros_ns = int(now.to_nsec())
                self._handoff_sim_s = float(now_s)
                handoff_msg = copy.deepcopy(self._latest_nominal)
                if handoff_msg is not None:
                    handoff_msg.header.stamp = now
                    self._nominal_forwarded += 1
                handoff_info = dict(
                    waypoint_index=last_index,
                    reached_index=self._reached_index,
                    closest_index=step['closest_index'],
                    handoff_reason=step['handoff_reason'],
                    distance_linf_rad=float(dist_to_final),
                    handoff_ros_ns=self._handoff_ros_ns,
                    handoff_sim_s=self._handoff_sim_s,
                    hints_published=self._hints_published,
                    nominal_forwarded_count=self._nominal_forwarded,
                    nominal_stamp_ns=None if handoff_msg is None else int(handoff_msg.header.stamp.to_nsec()),
                    repair_interruptions=self._repair_interruptions,
                    truncated=self._truncated,
                )
            elif force_publish or advanced or (now_s - self._last_publish_ros_s >= self._republish_period_s):
                publish_msg = self._build_route_trajectory(q, self._route_index, now)
                self._hints_published += 1
                self._last_publish_ros_s = now_s
                hint_info = dict(
                    hints_published=self._hints_published,
                    waypoint_index=self._route_index,
                    reached_index=self._reached_index,
                    closest_index=step['closest_index'],
                    remaining_knots=len(self._route_q) - self._route_index,
                    distance_to_current_rad=float(_linf(q, self._route_q[self._route_index])),
                    distance_to_final_rad=float(dist_to_final),
                    reference_stamp_ns=int(now.to_nsec()),
                    points=len(publish_msg.points),
                    duration_s=float(publish_msg.points[-1].time_from_start.to_sec()),
                    reason='waypoint_advanced' if advanced else reason,
                )

        if handoff_info is not None:
            self._trace(
                'truncation_waypoint_reached',
                waypoint_index=handoff_info['waypoint_index'],
                reached_index=handoff_info['reached_index'],
                closest_index=handoff_info['closest_index'],
                handoff_reason=handoff_info['handoff_reason'],
                distance_linf_rad=handoff_info['distance_linf_rad'],
                hints_published=handoff_info['hints_published'],
                truncated=handoff_info['truncated'],
            )
            if handoff_msg is not None:
                pub = self._nominal_handoff_pub if self._occlusion_reroute_active else self._task_pub
                pub.publish(handoff_msg)
            self._trace('handoff_to_nominal', **handoff_info)
            rospy.loginfo(
                '[kmr_route_bridge] HANDED_OFF at sim_s=%.3f hints=%d dist=%.4f rad reason=%s',
                handoff_info['handoff_sim_s'],
                handoff_info['hints_published'],
                handoff_info['distance_linf_rad'],
                handoff_info['handoff_reason'],
            )
        elif publish_msg is not None:
            self._task_pub.publish(publish_msg)
            self._trace('route_hint_published', **hint_info)


def main():
    rospy.init_node('receding_horizon_kmr_route_bridge', anonymous=False)
    KMRRouteBridgeNode()
    rospy.spin()


if __name__ == '__main__':
    main()
