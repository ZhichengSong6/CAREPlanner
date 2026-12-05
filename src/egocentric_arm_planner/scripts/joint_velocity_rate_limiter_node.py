#!/usr/bin/env python3
"""Final low-level joint-velocity envelope for CAREPlanner.

TrajectoryExecutionManager produces the desired tracking velocity.  This node is
an actuator-side rate limiter: it enforces the same per-joint velocity and
acceleration limits used by the planner before publishing the command to the
robot.  It contains no planning or VBC logic.
"""

import math
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint_position_envelope import cap_velocity
from shared_stop_latch import SharedStopLatch, NOMINAL, BRAKE, SUPPRESSED
import command_audit
import tb2_epoch
from tb2_inline_monitor import InlineMonitor
import threading

import numpy as np
import rospy
from std_msgs.msg import Bool, Float64MultiArray, String
from sensor_msgs.msg import JointState


class JointVelocityRateLimiter:
    def __init__(self):
        self._lock = threading.Lock()
        self._output_latch = SharedStopLatch()
        self._brake_channel = None
        if self._output_latch.enabled:
            from tb1_brake_channel import BrakeChannel
            self._brake_channel = BrakeChannel(os.environ['CARE_STOP_LATCH_FILE'])
        self._stopping = False

        self.rate = float(rospy.get_param("~rate", 100.0))
        self.input_topic = str(rospy.get_param(
            "~input_topic", "/care_planner/execution/tracker_velocity_desired"))
        self.output_topic = str(rospy.get_param(
            "~output_topic", "/care_arm/arm_group_velocity_controller/command"))
        self.summary_topic = str(rospy.get_param(
            "~summary_topic", "/care_planner/execution/rate_limiter_summary"))
        self.input_timeout = float(rospy.get_param("~input_timeout", 0.10))
        self.vbc_hold_topic = str(rospy.get_param(
            "~vbc_safety_hold_topic", "/care_planner/execution/predicted_vbc_verification_hold"))
        self.gcdf_hold_topic = str(rospy.get_param(
            "~external_safety_hold_topic", "/care_planner/execution_gcdf/hard_hold"))

        self.joint_names = list(rospy.get_param("~joint_names", []))
        if not self.joint_names:
            raise RuntimeError("~joint_names is required")
        self.dof = len(self.joint_names)

        vel_cfg = rospy.get_param("~mpc/joint_velocity_limits", {})
        acc_cfg = rospy.get_param("~mpc/joint_acceleration_limits", {})
        self.velocity_limits = self._joint_vector(
            vel_cfg, "mpc/joint_velocity_limits", fallback=2.0)
        self.acceleration_limits = self._joint_vector(
            acc_cfg, "mpc/joint_acceleration_limits", fallback=4.0)

        if self.rate <= 0.0:
            raise RuntimeError("~rate must be positive")
        if self.input_timeout <= 0.0:
            raise RuntimeError("~input_timeout must be positive")
        if np.any(self.velocity_limits <= 0.0):
            raise RuntimeError("velocity limits must be positive")
        if np.any(self.acceleration_limits <= 0.0):
            raise RuntimeError("acceleration limits must be positive")

        self._position_envelope = os.environ.get('CARE_POSITION_LIMIT_ENVELOPE', 'false') == 'true'
        limits = rospy.get_param('~mpc/joint_position_limits', {})
        margin = float(rospy.get_param('~mpc/joint_position_margin', 0.01))
        self._position_lower = np.asarray([float(limits[j]['lower'])+margin for j in self.joint_names])
        self._position_upper = np.asarray([float(limits[j]['upper'])-margin for j in self.joint_names])
        self._position = None
        self._position_stamp = None
        self._position_limited_cycles = 0
        self._position_infeasible_cycles = 0
        self._position_unavailable_cycles = 0
        if self._position_envelope:
            self._position_sub = rospy.Subscriber('/care_arm/joint_states', JointState, self._position_cb, queue_size=1, tcp_nodelay=True)

        self._desired = np.zeros(self.dof, dtype=np.float64)
        self._tb2_seen_epoch = None
        self._tb2_desired_owner = 0
        self._tb2_desired_kind = 3
        self._tb2_monitor = InlineMonitor(self.joint_names)
        if self._tb2_monitor.enabled:self._tb2_monitor.seed_zero(0,[0.]*7)
        self._last_output = np.zeros(self.dof, dtype=np.float64)
        self._desired_received = None
        self._last_tick = None
        self._input_count = 0
        self._output_count = 0
        self._limited_cycle_count = 0
        self._max_accel_ratio = 0.0
        self._last_status = "waiting_input"
        self._vbc_hold = False
        self._gcdf_hold = False
        self._held_input_count = 0

        self.pub = rospy.Publisher(
            self.output_topic, Float64MultiArray, queue_size=1)
        self.stamped_output_topic = str(rospy.get_param("~stamped_output_topic", "")) or self.output_topic+'_stamped'
        self.stamped_pub = (rospy.Publisher(self.stamped_output_topic, JointState, queue_size=1)
                            if self.stamped_output_topic else None)
        self.summary_pub = rospy.Publisher(
            self.summary_topic, String, queue_size=1, latch=True)
        self.sub = rospy.Subscriber(
            self.input_topic, Float64MultiArray, self._desired_cb, queue_size=1)
        self.vbc_hold_sub = rospy.Subscriber(
            self.vbc_hold_topic, Bool, self._vbc_hold_cb, queue_size=1, tcp_nodelay=True)
        self.gcdf_hold_sub = rospy.Subscriber(
            self.gcdf_hold_topic, Bool, self._gcdf_hold_cb, queue_size=1, tcp_nodelay=True)
        self.timer = rospy.Timer(
            rospy.Duration(1.0 / self.rate), self._timer_cb)
        rospy.on_shutdown(self._on_shutdown)

        rospy.logwarn(
            "[joint_velocity_rate_limiter] desired=%s actuator=%s rate=%.1fHz "
            "vel=%s accel=%s",
            self.input_topic, self.output_topic, self.rate,
            np.array2string(self.velocity_limits, precision=3),
            np.array2string(self.acceleration_limits, precision=3))
        self._publish_summary("waiting_input", 0.0, 0.0)

    def _joint_vector(self, cfg, name, fallback):
        if isinstance(cfg, (int, float)):
            return np.full(self.dof, float(cfg), dtype=np.float64)
        if isinstance(cfg, (list, tuple)):
            if len(cfg) != self.dof:
                raise RuntimeError("{} must have {} entries".format(name, self.dof))
            return np.asarray(cfg, dtype=np.float64)
        if isinstance(cfg, dict):
            return np.asarray(
                [float(cfg.get(j, fallback)) for j in self.joint_names],
                dtype=np.float64)
        return np.full(self.dof, float(fallback), dtype=np.float64)

    def _position_cb(self, msg):
        index = {name:i for i,name in enumerate(msg.name)}
        if any(j not in index or index[j] >= len(msg.position) for j in self.joint_names):
            return
        position = np.asarray([msg.position[index[j]] for j in self.joint_names], dtype=float)
        if not np.all(np.isfinite(position)):
            return
        with self._lock:
            self._position = position
            self._position_stamp = msg.header.stamp if msg.header.stamp.to_sec() > 0 else rospy.Time.now()

    def _desired_cb(self, msg):
        if msg is None or len(msg.data) != self.dof:
            rospy.logwarn_throttle(
                1.0, "[joint_velocity_rate_limiter] malformed desired command")
            return
        desired = np.asarray(msg.data, dtype=np.float64)
        if not np.all(np.isfinite(desired)):
            rospy.logwarn_throttle(
                1.0, "[joint_velocity_rate_limiter] non-finite desired command")
            return
        with self._lock, self._output_latch.guard() as stop:
            if tb2_epoch.enabled():
                epoch=tb2_epoch.epoch()
                if self._tb2_seen_epoch != epoch[2]:
                    self._desired_received=None;self._desired=np.zeros(self.dof);self._last_output=np.zeros(self.dof)
                    self._tb2_seen_epoch=epoch[2]
                if not tb2_epoch.command_authorized(msg,epoch):
                    self._desired_received=None;self._desired=np.zeros(self.dof)
                    if stop is not None:stop.record(3,SUPPRESSED,rospy.Time.now().to_nsec())
                    return
                self._tb2_desired_owner=int(msg.layout.dim[0].label.split(':')[2])
                self._tb2_desired_kind=int(msg.layout.dim[0].label.split(':')[3])
            self._input_count += 1
            if stop is not None and stop.latched:
                self._desired = np.zeros(self.dof, dtype=np.float64)
                self._desired_received = None
                self._held_input_count += 1
                stop.record(3,SUPPRESSED,rospy.Time.now().to_nsec())
                return
            if self._vbc_hold or self._gcdf_hold:
                self._held_input_count += 1
                return
            self._desired = desired
            self._desired_received = rospy.Time.now()
            command_audit.record(command_audit.begin(), self._desired_received.to_nsec(), 5, 8, 0, desired)

    def _set_hold(self, attribute, requested):
        with self._lock:
            if getattr(self, attribute) == bool(requested):
                return
            setattr(self, attribute, bool(requested))
            # Neither entry nor release may reuse a pre-hold desired command.
            # A fresh tracker callback is required once BOTH holds release.
            self._desired_received = None
            self._desired = np.zeros(self.dof, dtype=np.float64)

    def _vbc_hold_cb(self, msg):
        self._set_hold('_vbc_hold', msg.data)

    def _gcdf_hold_cb(self, msg):
        self._set_hold('_gcdf_hold', msg.data)

    def _on_shutdown(self):
        self._stopping = True
        self.timer.shutdown()

    def _shutdown_requested(self):
        # on_shutdown runs before rospy closes publishers. Also cover the
        # interval before our hook runs, when is_shutdown() is still false.
        return self._stopping or rospy.core.is_shutdown_requested() or rospy.is_shutdown()

    def _timer_cb(self, _event):
        if self._shutdown_requested():
            return
        cycle_begin = command_audit.begin()
        # Passive actual callback-boundary clock; stage13 retains total cost.
        if cycle_begin:
            command_audit.record(cycle_begin, rospy.Time.now().to_nsec(), 17, 0, 0, [0.] * 7)
        try:
            self._timer_tick(_event)
        except rospy.ROSException:
            # Timer.shutdown does not join an in-flight callback. A topic may
            # close between the entry check and publish; runtime errors still
            # propagate. Never wait on a callback/RPC from the shutdown hook.
            if not self._shutdown_requested():
                raise
        finally:
            if cycle_begin:
                command_audit.record(cycle_begin, rospy.Time.now().to_nsec(), 13, 0, 0, [0.] * 7)

    def _timer_tick(self, _event):
        now = rospy.Time.now()
        with self._lock, self._output_latch.guard() as stop:
            if tb2_epoch.enabled():
                epoch=tb2_epoch.epoch()
                if self._tb2_seen_epoch != epoch[2]:
                    self._desired_received=None;self._desired=np.zeros(self.dof);self._last_output=np.zeros(self.dof)
                    self._tb2_seen_epoch=epoch[2]
            shared_stop = stop is not None and stop.latched
            if shared_stop:
                self._desired = np.zeros(self.dof, dtype=np.float64)
                self._desired_received = None
            desired = self._desired.copy()
            received = self._desired_received
            last = self._last_output.copy()
            last_tick = self._last_tick
            if last_tick is None:
                dt = 1.0 / self.rate
            else:
                dt = max(1e-4, min(2.0 / self.rate, (now - last_tick).to_sec()))

            fresh = received is not None and 0.0 <= (now - received).to_sec() <= self.input_timeout
            if shared_stop or self._vbc_hold or self._gcdf_hold:
                desired = np.zeros(self.dof, dtype=np.float64)
                status = ("shared_stop_ramp_to_zero" if shared_stop else
                          "vbc_hold_ramp_to_zero" if self._vbc_hold else "gcdf_hold_ramp_to_zero")
            elif not fresh:
                desired = np.zeros(self.dof, dtype=np.float64)
                status = "stale_ramp_to_zero" if received is not None else "waiting_input"
            else:
                status = "tracking"

            desired = np.clip(desired, -self.velocity_limits, self.velocity_limits)
            max_delta = self.acceleration_limits * dt
            raw_delta = desired - last
            limited_delta = np.clip(raw_delta, -max_delta, max_delta)
            output = np.clip(last + limited_delta, -self.velocity_limits, self.velocity_limits)
            if self._position_envelope:
                age = (now-self._position_stamp).to_sec() if self._position_stamp is not None else float('inf')
                if self._position is not None and 0 <= age <= self.input_timeout:
                    changed = infeasible = False
                    for j in range(self.dof):
                        output[j], detail = cap_velocity(float(output[j]), float(last[j]), float(self._position[j]),
                            float(self._position_lower[j]), float(self._position_upper[j]),
                            float(self.acceleration_limits[j]), float(self.velocity_limits[j]), dt, age+2.0/self.rate)
                        changed |= detail['limited']
                        infeasible |= detail['infeasible']
                    self._position_limited_cycles += int(changed)
                    self._position_infeasible_cycles += int(infeasible)
                    if changed: status += '_position_envelope'
                else:
                    self._position_unavailable_cycles += 1
            if self._tb2_monitor.enabled and not shared_stop:
                if not self._tb2_monitor.propose(stop,now.to_nsec(),output):
                    shared_stop=True;fresh=False;self._desired_received=None;self._desired=np.zeros(self.dof)
                    output=last+np.clip(-last,-max_delta,max_delta)
                    status='tb2_monitor_ramp_to_zero'
            limited = bool(np.any(np.abs(raw_delta - limited_delta) > 1e-10))
            accel = np.abs(output - last) / max(dt, 1e-9)
            ratio = float(np.max(accel / self.acceleration_limits)) if self.dof else 0.0
            msg = Float64MultiArray()
            msg.data = output.astype(float).tolist()
            if tb2_epoch.enabled():
                tb2_epoch.tag(msg,tb2_epoch.epoch(),self._tb2_desired_owner,
                              BRAKE if shared_stop or self._vbc_hold or self._gcdf_hold or not fresh else self._tb2_desired_kind)
            if self._shutdown_requested():
                return
            # Serialize publication with hold callbacks: an accepted hold cannot
            # be followed by an output computed from an older nonzero request.
            if self._brake_channel is not None:
                self._brake_channel.publish(stop, now.to_nsec(), msg.data)
            audit_begin = command_audit.begin()
            self.pub.publish(msg)
            self._tb2_monitor.issued(now.to_nsec(),msg.data)
            command_audit.record(audit_begin, now.to_nsec(), 3,
                BRAKE if shared_stop or self._vbc_hold or self._gcdf_hold or not fresh else self._tb2_desired_kind if tb2_epoch.enabled() else 8,
                self._tb2_desired_owner if tb2_epoch.enabled() else 0, msg.data)
            if self.stamped_pub is not None:
                stamped = JointState()
                stamped.header.stamp = now
                stamped.header.seq = self._output_count + 1
                stamped.name = self.joint_names
                stamped.velocity = msg.data
                self.stamped_pub.publish(stamped)
            if stop is not None:
                stop.record(3,BRAKE if shared_stop or self._vbc_hold or self._gcdf_hold or not fresh else self._tb2_desired_kind if tb2_epoch.enabled() else NOMINAL,
                            now.to_nsec(),msg.data)
            self._last_output = output
            self._last_tick = now
            self._output_count += 1
            if limited:
                self._limited_cycle_count += 1
                status += "_limited"
            self._max_accel_ratio = max(self._max_accel_ratio, ratio)
            self._last_status = status
            max_accel_ratio = self._max_accel_ratio

        self._publish_summary(status, dt, max_accel_ratio)

    def _publish_summary(self, status, dt, max_accel_ratio):
        with self._lock:
            text = (
                "status={} input_count={} output_count={} limited_cycle_count={} "
                "dt_s={:.6f} max_accel_ratio={:.6f} "
                "vbc_hold={} gcdf_hold={} held_input_count={} position_envelope={} position_limited_cycles={} position_infeasible_cycles={} position_unavailable_cycles={}"
            ).format(
                status,
                self._input_count,
                self._output_count,
                self._limited_cycle_count,
                float(dt),
                float(max_accel_ratio),
                int(self._vbc_hold), int(self._gcdf_hold), self._held_input_count,
                int(self._position_envelope), self._position_limited_cycles, self._position_infeasible_cycles, self._position_unavailable_cycles,
            )
        if self._shutdown_requested():
            return
        try:
            self.summary_pub.publish(String(data=text))
        except rospy.ROSException:
            if not self._shutdown_requested():
                raise


def main():
    rospy.init_node("joint_velocity_rate_limiter")
    JointVelocityRateLimiter()
    rospy.spin()


if __name__ == "__main__":
    main()
