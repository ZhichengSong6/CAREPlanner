#!/usr/bin/env python3
"""Online CAREPlanner visibility waypoint generator.

Modes:
  blocker_aware_acquisition (C4.9)
      C4.8 safe-prefix execution plus recursive earliest-blocker scheduling.

  visibility_acquisition (C4.7/C4.8)
      REPAIR abandons nominal deadlines and persists goals until actual seen.

  accumulated_multi_deadline (C4.6 baseline)
  deadline_sequential (C4.5 baseline)
  shared_persistent (C4.4 baseline)
"""

import os
import math
import sys
import time

import numpy as np

# The CUDA-enabled VisCDF conda environment intentionally owns NumPy/Torch,
# while ROS Noetic's pure-Python dependencies (for example rospkg and
# catkin_pkg) live in the system dist-packages directory.  Append, rather than
# prepend, that directory so enabling CUDA does not shadow conda binary wheels.
_SYSTEM_DIST_PACKAGES = "/usr/lib/python3/dist-packages"
if (_SYSTEM_DIST_PACKAGES not in sys.path
        and os.path.isdir(_SYSTEM_DIST_PACKAGES)):
    sys.path.append(_SYSTEM_DIST_PACKAGES)

import rospy
import torch

from evaluate_direct_vs_projection_ascent import model_value_and_grad_q
from vbc_deadline_waypoint_rolling_impl import RollingVbcDeadlineWaypointNode
from vbc_deadline_waypoint_rolling_persistent_impl import PersistentRollingVbcDeadlineWaypointNode
from vbc_deadline_waypoint_sequential_impl import DeadlineSequentialRollingVbcWaypointNode
from vbc_multi_deadline_obligation_impl import AccumulatedMultiDeadlineWaypointNode
from vbc_visibility_acquisition_impl import VisibilityAcquisitionWaypointNode
from vbc_fixed_visibility_diagnostic_impl import FixedVisibilityDiagnosticWaypointNode
from vbc_blocker_aware_acquisition_impl import BlockerAwareVisibilityAcquisitionWaypointNode


def _env_bool(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _env_float(name, default):
    raw = os.environ.get(name)
    return float(default) if raw is None else float(raw)


class _OnlineRuntimeMixin:
    def _run_model_warmup(self):
        from random_view_search import enabled as random_view_enabled
        if random_view_enabled():
            from contextlib import nullcontext
            from std_msgs.msg import Float64MultiArray
            with getattr(self,'_schedule_publish_lock',nullcontext()):
                with self._lock:no_target=self._q_vis is None
                if no_target:self.waypoint_pub.publish(Float64MultiArray())
            rospy.logwarn('[vbc_waypoint_online] ONLINE WARMUP READY: AV-R uses native geometry; VisCDF calls=0')
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        tic = time.perf_counter()
        with torch.enable_grad():
            x = torch.zeros((8, 3), device=self.device, dtype=torch.float32)
            q_center = 0.5 * (self.q_min + self.q_max)
            q = q_center.reshape(1, -1).repeat(8, 1)
            for _ in range(2):
                model_value_and_grad_q(x, q, self.model)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        union_ms = (time.perf_counter() - tic) * 1000.0
        branch_ms = math.nan
        if (getattr(self, "per_sensor_hybrid_enabled", False) and
                getattr(self, "_per_sensor_runtime", None) is not None):
            branch_ms = float(self._per_sensor_runtime.warmup())
        # A neutral startup sample makes the real q topic observable before a
        # task creates an obligation. All q consumers reject a non-seven-value
        # sample. Do not replace a target that was already generated.
        from contextlib import nullcontext
        from std_msgs.msg import Float64MultiArray
        with getattr(self, '_schedule_publish_lock', nullcontext()):
            with self._lock:
                no_target = self._q_vis is None
            if no_target:
                self.waypoint_pub.publish(Float64MultiArray())
        rospy.logwarn(
            "[vbc_waypoint_online] ONLINE WARMUP READY: r1_union=%.2f ms "
            "per_sensor=%s device=%s batch=8 passes=2",
            union_ms,
            ("{:.2f}ms".format(branch_ms)
             if math.isfinite(branch_ms) else "disabled"),
            str(self.device))

    def _selection_active_callback(self, msg):
        RollingVbcDeadlineWaypointNode._selection_active_callback(self, msg)
        if msg is not None and not bool(msg.data):
            rospy.loginfo_throttle(
                0.5, "[vbc_waypoint_online] steering inactive; mode-specific memory retained")

    def _generate_active_set_waypoint(
            self, points_xyz, trajectory, sweep_time_s, trajectory_received):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        tic = time.perf_counter()
        result = super()._generate_active_set_waypoint(
            points_xyz, trajectory, sweep_time_s, trajectory_received)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        result["generation_compute_ms"] = float((time.perf_counter() - tic) * 1000.0)
        result["generation_device"] = str(self.device)
        result["oracle_diagnostics_enabled"] = bool(self.enable_oracle_diagnostics)
        return result


class OnlinePersistentWaypointNode(_OnlineRuntimeMixin, PersistentRollingVbcDeadlineWaypointNode):
    def __init__(self):
        super().__init__(); self._run_model_warmup()


class OnlineDeadlineSequentialWaypointNode(_OnlineRuntimeMixin, DeadlineSequentialRollingVbcWaypointNode):
    def __init__(self):
        super().__init__(); self._run_model_warmup()


class OnlineAccumulatedMultiDeadlineWaypointNode(_OnlineRuntimeMixin, AccumulatedMultiDeadlineWaypointNode):
    def __init__(self):
        self._c46_ready = False
        super().__init__()
        self._c46_ready = True
        self._publish_schedule()
        self._run_model_warmup()

    def _process_new_active_set(self) -> None:
        if not self._c46_ready:
            return
        with self._obligation_lock:
            serial = self._raw_active_set_serial
            if serial == self._processed_active_set_serial:
                return
            raw = self._raw_active_set.copy()
        if raw.shape[0] == 0:
            with self._obligation_lock:
                self._processed_active_set_serial = max(self._processed_active_set_serial, serial)
            return
        with self._lock:
            sweep = self._sweep_time_s
            trajectory, trajectory_received, trajectory_source = self._preferred_trajectory_locked()
        if sweep is None or trajectory is None or self._latest_measured_q is None:
            return
        all_regions_handled = True
        for region in self._cluster_regions(raw):
            with self._obligation_lock:
                matched = self._match_existing(region)
                if matched is not None:
                    matched["last_seen_ros_s"] = rospy.Time.now().to_sec()
                    matched["points"] = np.asarray(region["points"], dtype=np.float64).copy()
                    matched["keys"] = tuple(region["keys"])
                    matched["centroid"] = np.asarray(region["centroid"], dtype=np.float64).copy()
                    self._schedule_matched_obligations += 1
                    continue
                if len(self._obligations) >= self.max_obligations:
                    continue
            try:
                new_ob = self._generate_new_obligation(
                    region, trajectory, float(sweep), trajectory_received, trajectory_source)
            except Exception as exc:
                self._schedule_generation_failures += 1
                all_regions_handled = False
                rospy.logerr("[vbc_multi_deadline] generation failed; retry: %s", exc)
                continue
            with self._obligation_lock:
                matched = self._match_existing(region)
                if matched is None and len(self._obligations) < self.max_obligations:
                    self._obligations.append(new_ob)
                    self._schedule_new_obligations += 1
        if all_regions_handled:
            with self._obligation_lock:
                self._processed_active_set_serial = max(self._processed_active_set_serial, serial)
        self._publish_schedule()

    def _maybe_generate(self):
        if self._c46_ready:
            self._process_new_active_set(); self._publish_schedule()

    def _publish_state(self):
        if self._c46_ready:
            AccumulatedMultiDeadlineWaypointNode._publish_state(self)


class OnlineVisibilityAcquisitionWaypointNode(_OnlineRuntimeMixin, VisibilityAcquisitionWaypointNode):
    def __init__(self):
        self._c46_ready = False
        super().__init__()
        self._c46_ready = True
        self._publish_schedule()
        self._run_model_warmup()

    def _process_new_active_set(self):
        return OnlineAccumulatedMultiDeadlineWaypointNode._process_new_active_set(self)


class OnlineFixedVisibilityDiagnosticWaypointNode(
        _OnlineRuntimeMixin, FixedVisibilityDiagnosticWaypointNode):
    def __init__(self):
        super().__init__()
        self._run_model_warmup()


class OnlineBlockerAwareAcquisitionWaypointNode(
        _OnlineRuntimeMixin, BlockerAwareVisibilityAcquisitionWaypointNode):
    def __init__(self):
        super().__init__()
        self._run_model_warmup()


def _configure_runtime_mode(mode: str) -> None:
    # Diagnostic-only runtime override. Default behavior is unchanged unless the
    # caller explicitly exports PROGRESSIVE_SHARED_REPAIR_ENABLED. This lets us
    # compare C5.41 shared-O steering against strict one-obligation steering
    # without editing launch/config semantics.
    if "PROGRESSIVE_SHARED_REPAIR_ENABLED" in os.environ:
        rospy.set_param(
            "~progressive_shared_repair_enabled",
            _env_bool("PROGRESSIVE_SHARED_REPAIR_ENABLED", True))
        rospy.logwarn(
            "[vbc_waypoint_online] override progressive_shared_repair_enabled=%d",
            int(_env_bool("PROGRESSIVE_SHARED_REPAIR_ENABLED", True)))

    if "PROGRESSIVE_SHARED_PATH_ASSOCIATION_ONLY" in os.environ:
        rospy.set_param(
            "~progressive_shared_path_association_only",
            _env_bool("PROGRESSIVE_SHARED_PATH_ASSOCIATION_ONLY", True))
        rospy.logwarn(
            "[vbc_waypoint_online] override progressive_shared_path_association_only=%d",
            int(_env_bool("PROGRESSIVE_SHARED_PATH_ASSOCIATION_ONLY", True)))

    # C5.44 A/B hook: keep the active obligation's q_vis fixed while its
    # VBC-reported safety point union is refreshed. The default is enabled in
    # blocker-aware mode; an explicit environment override is useful for a
    # controlled regression without changing the launch/config files.
    if "ACTIVE_QVIS_TARGET_LOCK_ENABLED" in os.environ:
        rospy.set_param(
            "~active_qvis_target_lock_enabled",
            _env_bool("ACTIVE_QVIS_TARGET_LOCK_ENABLED", True))
        rospy.logwarn(
            "[vbc_waypoint_online] override active_qvis_target_lock_enabled=%d",
            int(_env_bool("ACTIVE_QVIS_TARGET_LOCK_ENABLED", True)))

    mpc_prefix = "/velocity_qp_mpc_waypoint_node/mpc/visibility_waypoint"
    multi = mode == "accumulated_multi_deadline"
    rospy.set_param(mpc_prefix + "/multi_deadline_enabled", bool(multi))
    rospy.set_param(mpc_prefix + "/schedule_topic",
                    "/care_planner/active_sensing/visibility_waypoint_schedule")
    rospy.set_param(mpc_prefix + "/max_repair_waypoints", 8)

    acquisition = mode in (
        "visibility_acquisition",
        "blocker_aware_acquisition",
        "fixed_visibility_diagnostic",
    )
    manager_prefix = "/c4_4_verified_regime_manager"
    # Research receding-horizon policy: resume certified task prefixes after
    # a safe sensing move; unresolved regions stay UNKNOWN and final VBC still
    # checks every executable prefix. No acquisition-complete event is forged.
    opportunistic = _env_bool("CARE_RESEARCH_OPPORTUNISTIC_PROBE", False)
    rospy.set_param(manager_prefix + "/repair_completion_gate_enabled", bool(acquisition))
    rospy.set_param(manager_prefix + "/repair_completion_topic",
                    "/care_planner/active_sensing/visibility_acquisition_complete")

    prefix_default = _env_bool("C4_REPAIR_PREFIX_VERIFY", False)
    repair_prefix_enabled = bool(rospy.get_param(
        "~repair_prefix_verification_enabled", prefix_default))
    repair_prefix_s = float(rospy.get_param(
        "~repair_execution_prefix_s", _env_float("C4_REPAIR_PREFIX_S", 0.15)))
    repair_brake_dt_s = float(rospy.get_param(
        "~repair_brake_dt_s", _env_float("C4_REPAIR_BRAKE_DT_S", 0.05)))
    repair_hold_s = float(rospy.get_param(
        "~repair_hold_s", _env_float("C4_REPAIR_HOLD_S", 0.10)))

    continuity_prefix = "/optimized_trajectory_continuity"
    rospy.set_param(continuity_prefix + "/repair_prefix_verification_enabled", repair_prefix_enabled)
    rospy.set_param(continuity_prefix + "/repair_execution_prefix_s", repair_prefix_s)
    rospy.set_param(continuity_prefix + "/repair_brake_dt_s", repair_brake_dt_s)
    rospy.set_param(continuity_prefix + "/repair_hold_s", repair_hold_s)
    rospy.set_param(continuity_prefix + "/repair_active_topic",
                    "/care_planner/execution/predicted_vbc_recovery_triggered")

    rospy.logwarn(
        "[vbc_waypoint_online] runtime mode=%s multi=%d completion_gate=%d prefix_verify=%d",
        mode, int(multi), int(acquisition), int(repair_prefix_enabled))


def main():
    from bounded_tcpros import install_observation_tcp_admission
    install_observation_tcp_admission()
    rospy.init_node("vbc_deadline_waypoint_rolling")
    if not rospy.has_param("~use_active_set"):
        rospy.set_param("~use_active_set", True)
    mode = str(rospy.get_param(
        "~region_schedule_mode", "accumulated_multi_deadline")).strip().lower()
    valid = (
        "blocker_aware_acquisition",
        "visibility_acquisition",
        "fixed_visibility_diagnostic",
        "accumulated_multi_deadline",
        "deadline_sequential",
        "shared_persistent",
    )
    if mode not in valid:
        raise ValueError("~region_schedule_mode must be one of: " + ", ".join(valid))
    _configure_runtime_mode(mode)

    if mode == "blocker_aware_acquisition":
        rospy.logwarn("[vbc_waypoint_online] C4.9 region_schedule_mode=blocker_aware_acquisition")
        OnlineBlockerAwareAcquisitionWaypointNode()
    elif mode == "fixed_visibility_diagnostic":
        rospy.logwarn(
            "[vbc_waypoint_online] DIAGNOSTIC region_schedule_mode="
            "fixed_visibility_diagnostic")
        OnlineFixedVisibilityDiagnosticWaypointNode()
    elif mode == "visibility_acquisition":
        rospy.logwarn("[vbc_waypoint_online] C4.7/C4.8 region_schedule_mode=visibility_acquisition")
        OnlineVisibilityAcquisitionWaypointNode()
    elif mode == "accumulated_multi_deadline":
        OnlineAccumulatedMultiDeadlineWaypointNode()
    elif mode == "deadline_sequential":
        OnlineDeadlineSequentialWaypointNode()
    else:
        OnlinePersistentWaypointNode()
    rospy.spin()


if __name__ == "__main__":
    main()
