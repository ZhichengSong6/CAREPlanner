#!/usr/bin/env python3
"""Maintain one planning request ahead of the signed motion prefix while a physical goal is active."""

import os
import threading
import time
import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Header, String
from trajectory_msgs.msg import JointTrajectory
from care_velocity_controller.msg import CommandStatus
from egocentric_arm_planner.msg import CandidateTransfer
from candidate_admission import payload_sha256, read_candidate_lease
from urdf_parser_py.urdf import URDF
from compute_ee_workspace_bounds import (
    find_chain_joints,
    get_joint_origin_transform,
    joint_motion_transform,
)
from tf.transformations import quaternion_matrix
from request_invariant import (
    NS,
    FRESH_NS,
    RequestDeadline,
    Successors,
    actuator_ready,
    qualify,
    tokens,
)

TOPIC = "/care_planner/local_planner"
SIGNED = "/care_planner/committed_trajectory"


class Node:
    def __init__(self):
        self.lock = threading.RLock()
        self.deadline = RequestDeadline()
        self.signed = Successors()
        self.goal = None
        self.revision = 0
        self.controller = None
        self.pose = None
        self.planner = None
        self.tracker = None
        self.last_state = None
        self.last_event_ns = 0
        self.event_sequence = 0
        model = URDF.from_xml_string(rospy.get_param("/robot_description"))
        self.base = rospy.get_param("~base_frame", "base_link")
        self.chain = [
            (j, get_joint_origin_transform(j))
            for j in find_chain_joints(
                model, self.base, rospy.get_param("~ee_frame", "EE_link")
            )
        ]
        self.recovery_enabled = os.getenv("CARE_REQUEST_INVARIANT_RECOVERY") == "true"
        topic = rospy.get_param("~request_topic", TOPIC + "/replan_request")
        self.request = rospy.Publisher(
            topic + "/invariant" if self.recovery_enabled else topic,
            Header if self.recovery_enabled else Bool,
            queue_size=2,
        )
        if os.getenv('CARE_REQUEST_TRANSPORT_FIX') == 'true':
            if not self.recovery_enabled:
                raise RuntimeError('Header recovery transport requires CARE_REQUEST_INVARIANT_RECOVERY=true')
            expected=rospy.resolve_name(topic+'/invariant')
            deadline=time.monotonic()+2.
            owners=[]
            while time.monotonic()<deadline:
                code,_,graph=rospy.get_master().getSystemState()
                owners=dict(graph[0]).get(expected,[]) if code==1 else []
                if owners==[rospy.get_name()]:break
                time.sleep(.01)
            if owners!=[rospy.get_name()]:
                raise RuntimeError('Header recovery topic requires exactly this one publisher: '+repr(owners))
            rospy.loginfo('[REQUEST_TRANSPORT_FIX] topic=%s type=std_msgs/Header publishers=1 node=%s',
                          expected,rospy.get_name())
        self.record = rospy.Publisher(
            TOPIC + "/request_invariant", String, queue_size=100
        )
        self.subs = [
            rospy.Subscriber(
                "/care_planner/ee_target_pose",
                PoseStamped,
                self.target_cb,
                queue_size=5,
            ),
            rospy.Subscriber(
                "/care_arm/joint_states", JointState, self.joint_cb, queue_size=6
            ),
            rospy.Subscriber(
                "/care_arm/arm_group_velocity_controller/state",
                CommandStatus,
                self.controller_cb,
                queue_size=10,
            ),
            rospy.Subscriber(
                TOPIC + "/request_invariant_state",
                String,
                self.planner_cb,
                queue_size=20,
            ),
            rospy.Subscriber(
                "/care_planner/execution/tracker_summary",
                String,
                self.tracker_cb,
                queue_size=20,
            ),
            rospy.Subscriber(
                "/care_planner/verification_outcome",
                String,
                self.verdict_cb,
                queue_size=50,
            ),
            rospy.Subscriber(
                rospy.get_param(
                    "~admission_topic", TOPIC + "/candidate_trajectory/admission_status"
                ),
                String,
                self.admission_cb,
                queue_size=50,
            ),
            rospy.Subscriber(
                rospy.get_param(
                    "~transfer_topic", TOPIC + "/candidate_trajectory/transfer"
                ),
                CandidateTransfer,
                self.transfer_cb,
                queue_size=50,
            ),
            rospy.Subscriber(
                rospy.get_param("~committed_topic", SIGNED),
                JointTrajectory,
                self.trajectory_cb,
                queue_size=20,
            ),
        ]
        self.timer = rospy.Timer(rospy.Duration(0.01), self.tick, reset=True)

    def target_cb(self, m):
        p = m.pose.position
        q = m.pose.orientation
        pos = np.array([p.x, p.y, p.z])
        quat = np.array([q.x, q.y, q.z, q.w])
        if (
            m.header.frame_id != self.base
            or not np.isfinite(np.r_[pos, quat]).all()
            or np.linalg.norm(quat) < 1e-9
        ):
            return
        g = quaternion_matrix(quat)
        g[:3, 3] = pos
        with self.lock:
            if self.goal is None or not np.allclose(g, self.goal, atol=1e-10, rtol=0):
                self.revision += 1
            self.goal = g

    def joint_cb(self, m):
        if len(m.name) != len(m.position):
            return
        values = dict(zip(m.name, m.position))
        pose = np.eye(4)
        try:
            for j, origin in self.chain:
                a = 0 if j.type == "fixed" else values[j.name]
                pose = pose @ origin @ joint_motion_transform(j, a)
        except (ValueError, KeyError):
            return
        if np.isfinite(pose).all():
            with self.lock:
                self.pose = (m.header.stamp.to_nsec(), pose)

    def controller_cb(self, m):
        with self.lock:
            self.controller = (m.header.stamp.to_nsec(), m.mode, m.clock_fault)

    def planner_cb(self, m):
        v = tokens(m.data)
        try:
            row = (int(v["ros_ns"]), v["running"] == "1" or v["requested"] == "1")
        except (KeyError, ValueError):
            return
        with self.lock:
            self.planner = row

    def tracker_cb(self, m):
        v = tokens(m.data)
        if not v.get("sample_ros_ns", "").isdigit():
            return
        with self.lock:
            self.tracker = (int(v["sample_ros_ns"]), v)
            self.signed.tracker(v)

    def trajectory_cb(self, m):
        if len(m.points) < 2:
            return
        qi = np.array([p.positions for p in m.points])
        if qi.ndim != 2 or qi.shape[1] != 7 or not np.isfinite(qi).all():
            return
        v = np.nan_to_num(
            np.array(
                [
                    p.velocities if len(p.velocities) == 7 else [0.0] * 7
                    for p in m.points
                ]
            )
        )
        moving = np.any(np.abs(np.diff(qi, axis=0)) > 1e-10, axis=1) | np.any(
            np.maximum(abs(v[:-1]), abs(v[1:])) > 1e-9, axis=1
        )
        last = (
            m.points[np.flatnonzero(moving)[-1] + 1].time_from_start.to_sec()
            if np.any(moving)
            else 0.0
        )
        with self.lock:
            self.signed.trajectory(
                m.header.stamp.to_nsec(), rospy.Time.now().to_nsec(), last
            )

    def verdict_cb(self, m):
        with self.lock:
            self.signed.verdict(rospy.Time.now().to_nsec(), tokens(m.data))

    def transfer_cb(self, m):
        if m.action not in ('offer', 'deliver', 'cancel'):
            return
        try:
            _, issued, end = read_candidate_lease(m)
        except ValueError:
            return
        if issued is not None and payload_sha256(m.trajectory, m.planned_prefix_context) != m.payload_sha256:
            return
        with self.lock:
            now = rospy.Time.now().to_nsec()
            if issued is not None and issued > now:
                return
            self.signed.transfer(
                now,
                m.action,
                m.session,
                m.sequence,
                m.trajectory.header.stamp.to_nsec(),
                m.remaining_budget_s,
                end,
            )

    def admission_cb(self, m):
        with self.lock:
            self.signed.admission(tokens(m.data))

    def tick(self, _):
        now = rospy.Time.now().to_nsec()
        with self.lock:
            if self.goal is None:
                return
            ready = actuator_ready(now, *self.controller) if self.controller else None
            t = self.tracker
            after = (
                self.signed.after_brake(now, t[1])
                if t and 0 <= now - t[0] <= FRESH_NS
                else None
            )
            outside = None
            if self.pose and 0 <= now - self.pose[0] <= FRESH_NS:
                g = self.pose[1]
                distance = np.linalg.norm(g[:3, 3] - self.goal[:3, 3])
                cos = (np.trace(g[:3, :3].T @ self.goal[:3, :3]) - 1.0) / 2
                outside = bool(
                    distance > 0.02 or np.arccos(np.clip(cos, -1.0, 1.0)) > 0.2
                )
            busy = None
            review = self.signed.reviewing(now)
            if self.planner and 0 <= now - self.planner[0] <= FRESH_NS:
                busy = True if self.planner[1] else review
            elif review is True:
                busy = True
            eligible = qualify(ready, after, outside)
            event = self.deadline.sample(now, self.revision, eligible, busy)
            owner = t[1].get("execution_stamp_ns", "0") if t else "unknown"
            state = (self.revision, ready, after, outside, busy, eligible, owner)
            if (
                event
                or state != self.last_state
                or now - self.last_event_ns >= 100_000_000
            ):
                self.event_sequence += 1
                self.last_event_ns = now
                record = (
                    "event=%s ros_ns=%s goal=%s actuator_ready=%s signed_after_brake=%s outside_goal=%s processing=%s eligible=%s violations=%s early_requests=%s unconfirmed_deadlines=%s tracker_owner=%s live_audits=%s seq=%s"
                    % (
                        event or "gate",
                        now,
                        self.revision,
                        ready,
                        after,
                        outside,
                        busy,
                        eligible,
                        self.deadline.violations,
                        self.deadline.early_requests,
                        self.deadline.unconfirmed_deadlines,
                        owner,
                        len(self.signed.candidates),
                        self.event_sequence,
                    )
                )
                self.record.publish(String(data=record))
            self.last_state = state
            if event:
                if self.recovery_enabled:
                    self.request.publish(Header(seq=self.event_sequence, stamp=rospy.Time(
                        now // NS, now % NS)))
                else:
                    self.request.publish(Bool(data=True))


if __name__ == "__main__":
    if os.getenv("CARE_REQUEST_INVARIANT") == "true":
        rospy.init_node("care_request_invariant")
        node = Node()
        rospy.spin()
