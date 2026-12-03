#!/usr/bin/env python3
"""C4.3 rolling VBC waypoint generator with optional all-point active-set steering.

Legacy rolling mode keeps the validated single-target projection/root/ascent path.
C4.3 temporal-layer mode additionally subscribes to the full active point set
published by the selector. The active set is the union of all spatial regions in
the earliest unsafe temporal risk layer. A shared learned field

    F(q) = min_i f_theta(x_i, q)

is used for steering. Projection/root/ascent is attempted on F. If a common
zero-level set cannot be reached within the validated projection budget, the
node publishes a best-effort max-min ascent waypoint instead of blocking the
Recovery episode. Analytic visibility remains diagnostic only; global VBC is
still the safety truth.
"""

from __future__ import annotations

import json
import os
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rospy
import torch
from geometry_msgs.msg import PointStamped, Point
from care_confidence_map.srv import QueryConfidenceSnapshot, QueryConfidenceSnapshotRequest
from std_msgs.msg import Bool, Float64, Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectory

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from vbc_deadline_waypoint_node import (  # noqa: E402
    VbcDeadlineWaypointNode,
    _finite,
    _fmt,
    _vector_msg,
)
from evaluate_direct_vs_projection_ascent import (  # noqa: E402
    learned_ascent_step,
    learned_projection_step,
    model_value_and_grad_q,
)
from per_sensor_visibility_runtime import PerSensorVisibilityRuntime  # noqa: E402
from observation_task_rejoin import task_rejoin_context  # noqa: E402
from observation_corridor_cost import BoundedCorridorQuery, body_path_probes, snapshot_cost
from candidate_replacement_runtime import (  # noqa: E402
    high_witness_sensor_preference,
)


class RollingVbcDeadlineWaypointNode(VbcDeadlineWaypointNode):
    def __init__(self) -> None:
        self._selection_active = False
        self._predicted_trajectory = None
        self._predicted_trajectory_received = None
        self._rolling_trajectory_source = "bootstrap"
        self.predicted_trajectory_timeout = 0.20
        self.target_cell_resolution = 0.05
        self._target_cell_key = None

        self.use_active_set = False
        self.active_set_points_topic = (
            "/care_planner/trajectory_risk/vbc_active_set_points")
        self._active_set_xyz = None
        self._active_set_key = None
        self._active_set_received = None
        self.shared_fallback_ascent_steps = 8
        self._shared_min_f = math.nan
        self._shared_solution_mode = "single_target"

        # One R1 instance supplies both the union projector and sensor branches.
        self.per_sensor_hybrid_enabled = False
        self._per_sensor_runtime = None

        super().__init__()
        self._native_view_client=None
        if os.environ.get('CARE_NATIVE_VIEW_SELECTION')=='true':
            from native_view_selection import NativeViewClient
            self._native_view_client=NativeViewClient(mode=os.environ.get('CARE_NATIVE_VIEW_MODE','legacy'))

        self.selection_active_topic = str(rospy.get_param(
            "~selection_active_topic",
            "/care_planner/active_sensing/target_selection_active"))
        self.predicted_trajectory_topic = str(rospy.get_param(
            "~predicted_trajectory_topic",
            "/care_planner/mpc/predicted_trajectory"))
        self.predicted_trajectory_timeout = float(rospy.get_param(
            "~predicted_trajectory_timeout", 0.20))
        self.target_cell_resolution = float(rospy.get_param(
            "~target_cell_resolution", 0.05))
        self.use_active_set = bool(rospy.get_param("~use_active_set", False))
        self.active_set_points_topic = str(rospy.get_param(
            "~active_set_points_topic",
            "/care_planner/trajectory_risk/vbc_active_set_points"))
        self.shared_fallback_ascent_steps = int(rospy.get_param(
            "~shared_fallback_ascent_steps", 8))

        self.per_sensor_hybrid_enabled = bool(rospy.get_param(
            "~per_sensor_hybrid_enabled", False))
        default_per_sensor_checkpoint = self.checkpoint_path
        self.per_sensor_checkpoint_path = Path(rospy.get_param(
            "~per_sensor_checkpoint",
            str(default_per_sensor_checkpoint))).expanduser().resolve()
        self.per_sensor_self_filter_urdf = Path(rospy.get_param(
            "~per_sensor_self_filter_urdf",
            str(Path(self.urdf_path).with_name(
                "Arm_with_self_filter_collision.urdf")))).expanduser().resolve()
        self.per_sensor_branch_ascent_steps = int(rospy.get_param(
            "~per_sensor_branch_ascent_steps", self.ascent_steps))
        self.per_sensor_branch_step_size = float(rospy.get_param(
            "~per_sensor_branch_step_size", 0.05))
        self.per_sensor_branch_max_step_norm = float(rospy.get_param(
            "~per_sensor_branch_max_step_norm", 0.25))
        self.per_sensor_max_branch_attempts = int(rospy.get_param(
            "~per_sensor_max_branch_attempts", 4))
        self.per_sensor_min_conservative_g = float(rospy.get_param(
            "~per_sensor_min_conservative_g", 0.0))
        self.per_sensor_replacement_min_conservative_g = float(rospy.get_param(
            "~per_sensor_replacement_min_conservative_g", -0.02))
        self.per_sensor_require_primitive_los = bool(rospy.get_param(
            "~per_sensor_require_primitive_los", True))
        self.per_sensor_allow_nominal_proposals = bool(rospy.get_param(
            '~per_sensor_allow_nominal_proposals', False))
        self.per_sensor_high_witness_priority_enabled = bool(rospy.get_param(
            "~per_sensor_high_witness_priority_enabled", False))
        self.per_sensor_high_witness_z_min = float(rospy.get_param(
            "~per_sensor_high_witness_z_min", 0.85))
        self.task_rejoin_enabled = bool(rospy.get_param('~task_rejoin_enabled', True))
        self.task_rejoin_limits_namespace = str(rospy.get_param(
            '~task_rejoin_limits_namespace', '/local_sparse_scp_planner_node/mpc'))
        self._corridor_query=BoundedCorridorQuery(rospy.ServiceProxy(
            self.confidence_query_service+'_snapshot',QueryConfidenceSnapshot,persistent=False))
        self._task_rejoin_clock=None;self._task_rejoin_clock_rate=1.

        if self.predicted_trajectory_timeout <= 0.0:
            raise ValueError("~predicted_trajectory_timeout must be positive")
        if self.target_cell_resolution <= 0.0:
            raise ValueError("~target_cell_resolution must be positive")
        if self.shared_fallback_ascent_steps < 1:
            raise ValueError("~shared_fallback_ascent_steps must be >= 1")
        if not math.isfinite(self.per_sensor_high_witness_z_min):
            raise ValueError("~per_sensor_high_witness_z_min must be finite")
        if (not math.isfinite(self.per_sensor_replacement_min_conservative_g) or
                not -0.02 <= self.per_sensor_replacement_min_conservative_g <= 0.0):
            raise ValueError("~per_sensor_replacement_min_conservative_g must be in [-0.02,0]")

        if self.per_sensor_hybrid_enabled:
            if self.per_sensor_checkpoint_path != self.checkpoint_path:
                raise ValueError("Union and sensor branches must use the same R1 checkpoint")
            if not self.per_sensor_checkpoint_path.is_file():
                raise FileNotFoundError(
                    "per-sensor checkpoint not found: {}".format(
                        self.per_sensor_checkpoint_path))
            if not self.per_sensor_self_filter_urdf.is_file():
                raise FileNotFoundError(
                    "per-sensor self-filter URDF not found: {}".format(
                        self.per_sensor_self_filter_urdf))
            self._per_sensor_runtime = PerSensorVisibilityRuntime(
                checkpoint_path=str(self.per_sensor_checkpoint_path),
                reference_urdf_path=str(self.urdf_path),
                self_filter_urdf_path=str(self.per_sensor_self_filter_urdf),
                device=self.device,
                q_min=self.q_min_list,
                q_max=self.q_max_list,
                projection_iters=self.projection_iters,
                projection_damping=self.projection_damping,
                projection_epsilon_f=self.projection_epsilon_f,
                projection_max_step_norm=self.projection_max_step_norm,
                root_refine_iters=self.root_refine_iters,
                root_tolerance_f=self.root_tolerance_f,
                branch_ascent_steps=self.per_sensor_branch_ascent_steps,
                branch_step_size=self.per_sensor_branch_step_size,
                branch_max_step_norm=self.per_sensor_branch_max_step_norm,
                branch_fallback_ascent_steps=self.shared_fallback_ascent_steps,
                max_branch_attempts=self.per_sensor_max_branch_attempts,
                min_conservative_g=self.per_sensor_min_conservative_g,
                require_primitive_los=self.per_sensor_require_primitive_los,
                allow_nominal_proposals=self.per_sensor_allow_nominal_proposals,
                r1_bundle=(self.r1_sensor_model, self.r1_checkpoint),
            )
            assert self._per_sensor_runtime.model.full_model is self.model.full_model
            rospy.logwarn("[vbc_waypoint_rolling] R1 SHARED INSTANCE: union and sensors use one loaded model")
            rospy.logwarn(
                "[vbc_waypoint_rolling] PER-SENSOR HYBRID ENABLED "
                "checkpoint=%s solver=projection_root_ascent "
                "proj=%d root=%d ascent=%d attempts=%d primitive_los=%d "
                "high_witness_priority=%d high_witness_z_min=%.3f",
                self.per_sensor_checkpoint_path,
                self.projection_iters,
                self.root_refine_iters,
                self.per_sensor_branch_ascent_steps,
                self.per_sensor_max_branch_attempts,
                int(self.per_sensor_require_primitive_los),
                int(self.per_sensor_high_witness_priority_enabled),
                self.per_sensor_high_witness_z_min)
        else:
            rospy.loginfo(
                "[vbc_waypoint_rolling] per-sensor hybrid disabled; "
                "R1 union-only projection enabled")

        self.selection_active_sub = rospy.Subscriber(
            self.selection_active_topic, Bool,
            self._selection_active_callback, queue_size=1)
        self.predicted_trajectory_sub = rospy.Subscriber(
            self.predicted_trajectory_topic, JointTrajectory,
            self._predicted_trajectory_callback, queue_size=1)
        self.active_set_sub = None
        if self.use_active_set:
            self.active_set_sub = rospy.Subscriber(
                self.active_set_points_topic, Float64MultiArray,
                self._active_set_callback, queue_size=1)

        rospy.logwarn(
            "[vbc_waypoint_rolling] C4.3 mode: selection_active=%s "
            "predicted=%s timeout=%.3fs target_cell=%.3fm active_set=%d topic=%s",
            self.selection_active_topic,
            self.predicted_trajectory_topic,
            self.predicted_trajectory_timeout,
            self.target_cell_resolution,
            int(self.use_active_set),
            self.active_set_points_topic)

    def _maybe_apply_per_sensor_hybrid(self, points_np, result):
        # Observe every invocation, including shared/refinement calls which may
        # not materialize a new obligation. The original API/result are intact.
        try:
            return self._apply_per_sensor_hybrid_impl(points_np, result)
        finally:
            trace = getattr(self, "_trace_observation", None)
            if callable(trace) and self.per_sensor_hybrid_enabled:
                trace("hybrid_call", points=np.asarray(points_np).tolist(),
                      q_zero=result.get("q_zero"),
                      branch_seed_q=result.get("q_deadline_nominal"),
                      hybrid=result.get("per_sensor_hybrid", {}))

    def _task_rejoin_context(self, branch_seed):
        if not getattr(self, 'task_rejoin_enabled', False):
            return None
        with self._lock:
            trajectory = self._trajectory
        if trajectory is None or not trajectory.points:
            return None
        try:
            mapping = self._trajectory_mapping(trajectory)
            q_task = [trajectory.points[-1].positions[j] for j in mapping]
            ns = self.task_rejoin_limits_namespace
            v = rospy.get_param(ns+'/joint_velocity_limits')
            a = rospy.get_param(ns+'/joint_acceleration_limits')
            names = ['joint1', 'joint2', 'joint3', 'joint4',
                     'wrist_joint1', 'wrist_joint2', 'wrist_joint3']
            context=task_rejoin_context(branch_seed, q_task,
                [v[n] for n in names], [a[n] for n in names],
                dict(topic=self.trajectory_topic, stamp_ns=trajectory.header.stamp.to_nsec()))
            from observation_research_trace import completion_context
            completion = completion_context()
            if completion is not None:
                context['completion'] = completion
            if getattr(self,'_corridor_query',None) is not None and getattr(self,'_per_sensor_runtime',None) is not None:
                pair=(rospy.Time.now().to_sec(),time.monotonic());old=self._task_rejoin_clock
                if old is not None and pair[1]-old[1]>.1 and pair[0]>old[0]:
                    rate=(pair[0]-old[0])/(pair[1]-old[1])
                    if .05<=rate<=2.:self._task_rejoin_clock_rate=rate
                self._task_rejoin_clock=pair
                context['ros_per_wall_s']=self._task_rejoin_clock_rate
                context['corridor_evaluator']=self._task_corridor_preview
                context['paired_corridor_evaluator']=self._task_legacy_corridor_pair
                context['corridor_pair_kind']='legacy_common_snapshot'
                if self._native_view_client is not None:context['prefix_corridor_evaluator']=self._native_prefix_corridors
            if os.environ.get('CARE_TASK_CORRIDOR','legacy')=='reference_pair' and context is not None:
                from observation_task_corridor import bounded_task_reference
                try:
                    context['upcoming_task_reference']=bounded_task_reference(
                        [[point.positions[j] for j in mapping] for point in trajectory.points],
                        [point.time_from_start.to_sec() for point in trajectory.points],
                        branch_seed,context['source'])
                except (ValueError,TypeError,IndexError) as exc:
                    context['upcoming_task_reference_error']=str(exc)
                # Missing optional reference drops this feature symmetrically;
                # keep the original travel/pose context and candidate budget.
                context['paired_corridor_evaluator']=self._task_reference_corridor_pair
                context['corridor_pair_kind']='reference_pair'
            return context
        except (KeyError, ValueError, TypeError, IndexError):
            return None

    def _native_prefix_corridors(self,response):
        runtime=self._per_sensor_runtime;legs=[]
        for row in response['candidate_results']:
            samples=row.get('samples',[]);probes=set()
            prior=response['q_start']
            for k in sorted(set(np.linspace(0,len(samples)-1,min(4,len(samples)),dtype=int))):
                q=samples[k]['q'];probes.update(body_path_probes(runtime,prior,q));prior=q
            probes=sorted(probes)
            if len(probes)>96:probes=[probes[k] for k in np.linspace(0,len(probes)-1,96,dtype=int)]
            legs.append(probes)
        points=sorted(set(p for leg in legs for p in leg))
        if not points:return None
        req=QueryConfidenceSnapshotRequest();req.horizon_s=0.;req.minimum_confidence=float(getattr(self,'seen_threshold',.6))
        req.points=[Point(*p) for p in points];reply=self._corridor_query(req)
        costs=[snapshot_cost(reply,points,leg,[],rospy.Time.now().to_nsec(),req.minimum_confidence) for leg in legs]
        return costs if all(c.get('status')=='valid' for c in costs) else None

    def _task_reference_corridor_pair(self, candidates, context):
        from observation_task_corridor import paired_corridor_costs
        threshold=float(getattr(self,'seen_threshold',.6))
        started=time.monotonic()
        deadline=started+max(0.,float(context.get('paired_remaining_s',0.)))
        def query(points):
            if time.monotonic()>=deadline or getattr(self,'_corridor_query',None) is None:
                return None
            request=QueryConfidenceSnapshotRequest();request.horizon_s=0.
            request.minimum_confidence=threshold;request.points=[Point(*p) for p in points]
            return self._corridor_query(request)
        if time.monotonic()>=deadline:
            return [dict(status='unavailable',reason='existing_comparison_budget') for _ in candidates]
        result=paired_corridor_costs(self._per_sensor_runtime,candidates,context,query,
            lambda:rospy.Time.now().to_nsec(),threshold)
        if time.monotonic()>deadline:
            result=[dict(status='unavailable',reason='existing_comparison_budget') for _ in candidates]
        for row in result:row['wall_ms']=1000.*(time.monotonic()-started)
        return result

    def _task_legacy_corridor_pair(self, candidates, context):
        from observation_corridor_cost import paired_legacy_corridor_costs
        started=time.monotonic()
        deadline=started+max(0.,float(context.get('paired_remaining_s',0.)))
        def query(points):
            if time.monotonic()>=deadline:return None
            req=QueryConfidenceSnapshotRequest();req.horizon_s=0.
            req.minimum_confidence=float(getattr(self,'seen_threshold',.6))
            req.points=[Point(*p) for p in points]
            return self._corridor_query(req)
        costs=paired_legacy_corridor_costs(self._per_sensor_runtime,candidates,context,
            query,lambda:rospy.Time.now().to_nsec(),float(getattr(self,'seen_threshold',.6)))
        if time.monotonic()>deadline:
            costs=[dict(status='unavailable',reason='existing_comparison_budget') for _ in candidates]
        for cost in costs:cost['wall_ms']=1000.*(time.monotonic()-started)
        return costs

    def _task_corridor_preview(self,q,context):
        tic=time.monotonic();runtime=self._per_sensor_runtime
        budget=context.get('_search_budget')
        if budget is not None:budget.check('legacy_corridor_start')
        approach=body_path_probes(runtime,context['q_start'],q,budget=budget)
        rejoin=body_path_probes(runtime,q,context['q_task'],budget=budget)
        points=sorted(set(approach+rejoin))
        req=QueryConfidenceSnapshotRequest();req.horizon_s=0.
        req.minimum_confidence=float(getattr(self,'seen_threshold',.6))
        req.points=[Point(*p) for p in points]
        if budget is not None:budget.check('legacy_corridor_rpc_start')
        response=self._corridor_query(req)
        if budget is not None:budget.check('legacy_corridor_rpc_end')
        result=snapshot_cost(response,points,approach,rejoin,rospy.Time.now().to_nsec(),req.minimum_confidence)
        result['wall_ms']=1000.*(time.monotonic()-tic)
        return result

    def _apply_per_sensor_hybrid_impl(
            self, points_np: np.ndarray, result: Dict[str, object]):
        """Refine the shared R1 union proposal using its sensor outputs.

        Sensor ranking and solving both start at q_deadline_nominal (the
        measured-q seed in Phase-E). The R1 union q_vis is the fallback.
        Legacy scalar-named trace fields below now refer to that union output.
        """
        # Scalar/fallback q_vis is a seven-joint target.  A successful
        # per-sensor branch replaces this with that sensor's kinematic mask.
        result["q_vis_joint_mask"] = [1.0] * 7
        if not self.per_sensor_hybrid_enabled:
            return result
        if self._per_sensor_runtime is None:
            rospy.logerr_throttle(
                1.0,
                "[vbc_waypoint_rolling] per-sensor hybrid enabled but runtime "
                "helper is unavailable; preserving R1 union q_vis")
            result["per_sensor_hybrid"] = dict(enabled=True, accepted=False,
                runtime_error="runtime_unavailable", compute_ms=0.0,
                scalar_q_vis_preserved=True)
            result["per_sensor_hybrid_used"] = False
            return result

        q_zero = np.asarray(result["q_zero"], dtype=np.float64).reshape(7)
        branch_seed = np.asarray(
            result["q_deadline_nominal"], dtype=np.float64).reshape(7)
        scalar_q_vis = np.asarray(
            result["q_vis"], dtype=np.float64).reshape(7).copy()
        hybrid_tic = time.perf_counter()
        try:
            replacement = getattr(self, '_candidate_replacement_override', None)
            options = {} if replacement is None else {'replacement': replacement}
            if replacement is None:
                rejoin = self._task_rejoin_context(branch_seed)
                if rejoin is not None:
                    options['task_rejoin'] = rejoin
            preferred = high_witness_sensor_preference(
                points_np,
                getattr(self, 'per_sensor_high_witness_priority_enabled', False),
                getattr(self, 'per_sensor_high_witness_z_min', .85))
            if replacement is not None and replacement.get('preferred_sensor_ids'):
                preferred = [int(sensor_id) for sensor_id in
                             replacement['preferred_sensor_ids']]
                preference_reason = replacement.get(
                    'preference_reason', 'replacement_high_witness')
            else:
                preference_reason = 'all_points_above_z_threshold'
            if preferred:
                options['preferred_sensor_ids'] = preferred
                options['preference_reason'] = preference_reason
            generation_tic = time.monotonic()
            hybrid = self._per_sensor_runtime.generate(
                points_np,
                q_zero,
                branch_seed_row=branch_seed, **options)
            if replacement is not None and os.environ.get('CARE_OBSERVATION_ACTION_PROGRESS') == 'true':
                from observation_replacement_selection import select_replacement
                hybrid = select_replacement(self._per_sensor_runtime, points_np, q_zero,
                    branch_seed, hybrid, options, self._task_rejoin_context(branch_seed),
                    time.monotonic()-generation_tic)
        except Exception as exc:
            rospy.logerr(
                "[vbc_waypoint_rolling] per-sensor branch generation failed; "
                "preserving R1 union q_vis: %s", exc)
            result["per_sensor_hybrid"] = {
                "enabled": True,
                "accepted": False,
                "runtime_error": str(exc),
                "compute_ms": 1000.0 * (time.perf_counter() - hybrid_tic),
                "scalar_q_vis_preserved": True,
            }
            result["per_sensor_hybrid_used"] = False
            return result

        if self._native_view_client is not None:
            from native_view_selection import select_native
            native_context=self._task_rejoin_context(branch_seed)
            if native_context is not None:
                with self._frontier_lock:
                    escalated=bool(self.frontier_vbc_escalation_enabled and
                        self._frontier_feedback_failures>=self.frontier_vbc_escalation_after)
                native_context['preview_guidance']=dict(
                    step_limit=self.frontier_escalated_step_inf if escalated else self.frontier_step_inf,
                    drive_enabled=self.rolling_guidance_mode=='drive')
            hybrid=select_native(self._per_sensor_runtime,points_np,hybrid,
                native_context,self._native_view_client)
        result["per_sensor_hybrid"] = hybrid
        result["per_sensor_hybrid_used"] = bool(hybrid["accepted"])
        result["per_sensor_scalar_q_vis_before_branch"] = (
            scalar_q_vis.astype(float).tolist())

        if not hybrid["accepted"]:
            rospy.logwarn(
                "[vbc_waypoint_rolling] per-sensor branches all rejected "
                "(ranking=%s rejected=%s); preserving R1 union q_vis",
                hybrid.get("ranking"), hybrid.get("rejected_sensor_ids"))
            return result

        q_vis_np = np.asarray(
            hybrid["selected_q_vis"], dtype=np.float64).reshape(7)
        x = torch.tensor(
            np.asarray(points_np, dtype=np.float64).reshape(-1, 3),
            device=self.device, dtype=torch.float32)
        q_vis = torch.tensor(
            q_vis_np.reshape(1, 7),
            device=self.device, dtype=torch.float32)

        # Overall diagnostic values come from the same R1 model's union head.
        final_values = self._per_point_values(x, q_vis)
        result["q_vis"] = q_vis_np.astype(float).tolist()
        result["final_f_min"] = float(np.min(final_values))
        result["final_f_mean"] = float(np.mean(final_values))
        result["final_f_per_point"] = final_values.tolist()
        result["shared_learned_all_positive"] = bool(
            result["final_f_min"] >= 0.0)
        result["final_oracle_diagnostic"] = self._oracle_diag_set(x, q_vis)
        q_nominal = np.asarray(
            result["q_deadline_nominal"], dtype=np.float64).reshape(7)
        result["distance_qvis_from_nominal"] = float(
            np.linalg.norm(q_vis_np - q_nominal))
        sid = int(hybrid["selected_sensor_id"])
        joint_mask = np.asarray(
            hybrid["selected_joint_mask"], dtype=np.float64).reshape(7)
        if (not np.all(np.isfinite(joint_mask)) or
                np.any(joint_mask < 0.0) or np.any(joint_mask > 1.0)):
            raise ValueError("per-sensor branch returned invalid joint mask")
        result["q_vis_joint_mask"] = joint_mask.astype(float).tolist()
        result["per_sensor_selected_sensor_id"] = sid
        result["per_sensor_selected_sensor_frame"] = str(
            hybrid["selected_sensor_frame"])
        result["per_sensor_selected_rank"] = int(hybrid["selected_rank"])
        result["shared_solution_mode"] = (
            str(result.get("shared_solution_mode", "scalar"))
            + "+per_sensor_branch_S{}".format(sid))

        rospy.logwarn(
            "[vbc_waypoint_rolling] PER-SENSOR BRANCH ACCEPTED S%d rank=%d "
            "rejected=%s branch_ms=%.2f q_vis=%s joint_mask=%s",
            sid, int(hybrid["selected_rank"]),
            hybrid.get("rejected_sensor_ids"),
            float(hybrid.get("compute_ms", math.nan)),
            _fmt(q_vis_np, 5),
            "".join("1" if v > 0.5 else "0" for v in joint_mask))
        return result

    def _cell_key(self, xyz):
        scaled = np.rint(
            np.asarray(xyz, dtype=np.float64) / self.target_cell_resolution)
        return tuple(int(v) for v in scaled.tolist())

    def _active_set_callback(self, msg: Float64MultiArray) -> None:
        if msg is None:
            return
        values = np.asarray(list(msg.data), dtype=np.float64)
        if values.size == 0:
            points = np.zeros((0, 3), dtype=np.float64)
        elif values.size % 3 != 0:
            rospy.logwarn_throttle(
                1.0,
                "[vbc_waypoint_rolling] active-set message length %d is not divisible by 3",
                int(values.size))
            return
        else:
            points = values.reshape(-1, 3)
            if not _finite(points):
                return

        by_key = {}
        for point in points:
            by_key[self._cell_key(point)] = point.copy()
        ordered_keys = tuple(sorted(by_key.keys()))
        ordered_points = (
            np.asarray([by_key[k] for k in ordered_keys], dtype=np.float64)
            if ordered_keys else np.zeros((0, 3), dtype=np.float64))

        with self._lock:
            changed = self._active_set_key != ordered_keys
            self._active_set_xyz = ordered_points
            self._active_set_key = ordered_keys
            self._active_set_received = rospy.Time.now()
            if not self.use_active_set:
                return
            if not ordered_keys:
                self._generation_success = False
                self._generation_key = None
                self._q_zero = None
                self._q_vis = None
                self._deadline_abs_s = None
                self._deadline_from_start_s = None
                self._sweep_time_s = None
                self._shared_min_f = math.nan
                self._shared_solution_mode = "active_set_empty"
                self._summary = "active_set_empty"
            elif changed:
                self._generation_success = False
                self._generation_key = None
                self._q_zero = None
                self._q_vis = None
                self._deadline_abs_s = None
                self._deadline_from_start_s = None
                self._sweep_time_s = None
                self._shared_min_f = math.nan
                self._shared_solution_mode = "waiting_generation"
                self._summary = "new_active_set_waiting_sweep"
                rospy.logwarn(
                    "[vbc_waypoint_rolling] new active set: %d cells",
                    len(ordered_keys))

    def _selection_active_callback(self, msg: Bool) -> None:
        if msg is None:
            return
        active = bool(msg.data)
        with self._lock:
            was_active = self._selection_active
            self._selection_active = active
            if not active:
                self._generation_success = False
                self._generation_key = None
                self._summary = "selection_inactive"
            elif not was_active:
                self._seen_latched = False
                self._generation_key = None
                self._summary = "selection_active_waiting_pair"

    def _predicted_trajectory_callback(self, msg: JointTrajectory) -> None:
        if msg is None or not msg.points:
            return
        with self._lock:
            self._predicted_trajectory = msg
            self._predicted_trajectory_received = rospy.Time.now()

    def _target_callback(self, msg: PointStamped) -> None:
        if msg is None:
            return
        xyz = self._target_array(msg)
        if not _finite(xyz):
            return
        key = self._cell_key(xyz)

        with self._lock:
            changed_cell = self._target_cell_key != key
            self._target = msg
            self._target_xyz = xyz
            self._target_cell_key = key

            if self.use_active_set:
                return

            if changed_cell:
                self._seen_latched = False
                self._generation_success = False
                self._generation_key = None
                self._q_zero = None
                self._q_vis = None
                self._deadline_abs_s = None
                self._deadline_from_start_s = None
                self._sweep_time_s = None
                self._summary = "new_rolling_target_cell_waiting_sweep"
                rospy.logwarn(
                    "[vbc_waypoint_rolling] new target cell=%s x*=%s",
                    key, _fmt(xyz, 6))

    def _preferred_trajectory_locked(self):
        now = rospy.Time.now()
        if (self._predicted_trajectory is not None and
                self._predicted_trajectory_received is not None):
            age = (now - self._predicted_trajectory_received).to_sec()
            if 0.0 <= age <= self.predicted_trajectory_timeout:
                return (
                    self._predicted_trajectory,
                    self._predicted_trajectory_received,
                    "predicted")
        return self._trajectory, self._trajectory_received, "bootstrap"

    def _per_point_values(self, x: torch.Tensor, q: torch.Tensor):
        with torch.no_grad():
            q_batch = q.expand(x.shape[0], -1)
            inputs = torch.cat([x, q_batch], dim=-1)
            values = self.model(inputs).reshape(-1)
        return values.detach().cpu().numpy().astype(float)

    def _oracle_diag_set(self, x: torch.Tensor, q: torch.Tensor):
        if self.conservative_oracle is None or self.nominal_oracle is None:
            return {
                "g_conservative_min": None,
                "g_nominal_fov_min": None,
                "conservative_visible_fraction": None,
                "nominal_visible_fraction": None,
            }
        g_cons = []
        g_nom = []
        for i in range(x.shape[0]):
            diag = self._oracle_diag(x[i:i + 1], q)
            g_cons.append(float(diag["g_conservative"]))
            g_nom.append(float(diag["g_nominal_fov"]))
        return {
            "g_conservative_min": min(g_cons) if g_cons else None,
            "g_nominal_fov_min": min(g_nom) if g_nom else None,
            "conservative_visible_fraction": (
                float(np.mean(np.asarray(g_cons) >= 0.0)) if g_cons else None),
            "nominal_visible_fraction": (
                float(np.mean(np.asarray(g_nom) >= 0.0)) if g_nom else None),
        }

    @property
    def local_observation_directions(self):
        return getattr(getattr(self, '_task_route', None), 'local_observation_directions', False)

    def _local_r1_view(self, points, q0, excluded=()):
        runtime = self._per_sensor_runtime
        xyz = points.detach().cpu().numpy()
        measured = q0[0].detach().cpu().numpy().astype(np.float64)
        began = time.perf_counter()
        order, derivative = runtime.rank_local_branches(points, q0)
        ranked = time.perf_counter()
        eligible = [int(sid) for sid in order if int(sid) not in excluded]
        if not eligible:
            return None
        margins = {sid: runtime._fov_objective(xyz, measured, sid) for sid in eligible}
        heads = dict.fromkeys([max(eligible, key=lambda sid: (margins[sid], -sid)), *eligible[:2]])
        initial_geometry = time.perf_counter()
        gradient_ms = 0.
        candidates = []
        for i,sid in enumerate(heads):
            grad_start = time.perf_counter()
            score, gradient = derivative(sid, i+1 < len(heads))
            gradient_ms += 1000.*(time.perf_counter()-grad_start)
            scale = np.max(np.abs(gradient))
            if not np.isfinite(scale) or scale <= 1e-6:
                continue
            target, _ = self._clamp(q0.new_tensor((measured + (.05/scale)*gradient).reshape(1, 7)))
            target = target[0].detach().cpu().numpy().astype(np.float64)
            if np.max(np.abs(target-measured)) <= 1e-6:
                continue
            margin = runtime._fov_objective(xyz, target, sid)
            if np.isfinite(margin):
                candidates.append(dict(sensor_id=sid, q=target.tolist(),
                    start_margin_m=float(margins[sid]), target_margin_m=float(margin),
                    r1_value=float(score)))
        if not candidates:
            return None
        repair = getattr(self, '_lv2_repair', None)
        if repair is not None:
            for candidate in candidates:
                candidate['lv2_prediction'] = repair.proposal(candidate['q'], xyz)
            if os.getenv('CARE_REPAIR_VIS_PARITY')=='true':
                self._trace_observation('lv3_candidate_pool',points=xyz.tolist(),candidates=candidates,
                    candidate_count=len(candidates),accepted=sum(bool(c['lv2_prediction']['accepted']) for c in candidates))
            candidates = [c for c in candidates if c['lv2_prediction']['accepted']]
            if not candidates:
                self._trace_observation('lv2_no_observable_view', reason='bounded_local_candidate_pool_exhausted')
                return None
        best = max(candidates, key=lambda row: 2.*row['target_margin_m']-row['start_margin_m'])
        sid = best['sensor_id']
        frame = runtime.sensor_chains[sid][-1].child
        mask = runtime.sensor_masks[sid].detach().cpu().numpy().astype(float).tolist()
        q_vis = q0.new_tensor([best['q']])
        candidates_ready = time.perf_counter()
        f_min = float(np.min(self._per_point_values(points, q_vis)))
        stage_ms = dict(rank=1000.*(ranked-began), start_fov=1000.*(initial_geometry-ranked),
            heads_gradient=gradient_ms, target_and_fov=1000.*(candidates_ready-initial_geometry)-gradient_ms,
            union=1000.*(time.perf_counter()-candidates_ready))
        return dict(q_vis=best['q'], q_zero=measured.tolist(), q_vis_joint_mask=mask,
            final_f_min=f_min, shared_solution_mode='stopped_view_local_r1',
            per_sensor_hybrid_used=True, per_sensor_selected_sensor_id=sid,
            per_sensor_selected_sensor_frame=frame,
            per_sensor_selected_rank=int(list(order).index(sid))+1,
            per_sensor_hybrid=dict(enabled=True, proposal_kind='local_r1_direction',
                selected_sensor_id=sid, candidates=candidates, stage_ms=stage_ms))

    def _generate_active_set_waypoint(
            self, points_xyz, trajectory, sweep_time_s, trajectory_received):
        if os.getenv('CARE_FIXED_REFERENCE_REPLAY')=='true':
            raise ValueError('fixed_reference_replay_owns_motion_no_view_generation')
        generation_wall_start = time.perf_counter()
        generation_cpu_start = time.process_time()
        points_np = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        if points_np.shape[0] < 1 or not _finite(points_np):
            raise ValueError("active set must contain finite xyz points")

        deadline_from_start = max(0.0, sweep_time_s - self.safety_margin_s)
        q_nom_np = self._sample_trajectory(trajectory, deadline_from_start)
        if not _finite(q_nom_np):
            raise ValueError("non-finite nominal deadline configuration")

        if trajectory.header.stamp.to_sec() > 0.0:
            epoch_s = trajectory.header.stamp.to_sec()
            epoch_source = "trajectory_header"
        elif trajectory_received is not None:
            epoch_s = trajectory_received.to_sec()
            epoch_source = "trajectory_receive_time_fallback"
        else:
            epoch_s = rospy.Time.now().to_sec()
            epoch_source = "now_fallback"
        deadline_abs_s = epoch_s + deadline_from_start

        x = torch.tensor(
            points_np, device=self.device, dtype=torch.float32)
        q0 = torch.tensor(
            q_nom_np.reshape(1, 7), device=self.device, dtype=torch.float32)
        q0, initial_clamped = self._clamp(q0)
        global_observer=getattr(self,'_global_observer',None)
        if global_observer is not None:
            state=getattr(self,'_activation_measured_state',None)
            now_ros=rospy.Time.now().to_sec()
            if state is None or not 0.<=now_ros-state[2]<=.15:
                raise ValueError('global observer requires fresh measured joint state')
            measured=np.asarray(state[0],dtype=float)
            if measured.shape!=(7,) or not np.isfinite(measured).all():
                raise ValueError('global observer requires seven finite measured positions')
            local=global_observer.proposal(measured,points_np,state_stamp=state[2])
            local['deadline_absolute_ros_s']=deadline_abs_s
            local['per_sensor_hybrid']['compute_ms']=1000.*(time.perf_counter()-generation_wall_start)
            return local
        if self.local_observation_directions:
            state = self._activation_measured_state
            now_ros = rospy.Time.now().to_sec() if state is not None else None
            clock = getattr(self, '_r1_joint_clock', None)
            if clock is not None:
                stamp = state[2] if state is not None else None
                evidence = clock.at_generation(stamp, now_ros if now_ros is not None else rospy.Time.now().to_sec(),
                                               time.monotonic())
                self._trace_observation('r1_joint_freshness', **evidence)
            if state is None or not 0. <= now_ros - state[2] <= .15:
                raise ValueError('local R1 direction requires a fresh joint state')
            measured = np.asarray(state[0], dtype=np.float64)
            if measured.shape != (7,) or not np.isfinite(measured).all():
                raise ValueError('local R1 direction requires seven finite joint positions')
            q0, _ = self._clamp(x.new_tensor(measured.reshape(1, 7)))
            retry = getattr(self, '_candidate_replacement_override', None) or {}
            local = self._local_r1_view(x, q0, retry.get('excluded', ()))
            if local is None:
                if retry:
                    from proposal_contract import local_contract_enabled
                    if local_contract_enabled():
                        return dict(per_sensor_hybrid=dict(proposal_kind='local_r1_direction',
                                                          candidates=[]))
                raise ValueError('no local R1 observation direction for this blocker')
            elapsed_ms = 1000. * (time.perf_counter() - generation_wall_start)
            local['deadline_absolute_ros_s'] = deadline_abs_s
            local['per_sensor_hybrid']['compute_ms'] = elapsed_ms
            self._trace_observation('local_r1_observation_direction', points=points_np.tolist(),
                sensor=local['per_sensor_selected_sensor_id'], compute_ms=elapsed_ms,
                stage_ms=local['per_sensor_hybrid'].get('stage_ms', {}))
            return local
        if (os.environ.get('CARE_STOPPED_VIEW_OBJECTIVE') == 'true' and
                self._per_sensor_runtime is not None and
                getattr(self, '_seed_override', None) is not None and
                getattr(self, '_candidate_replacement_override', None) is None):
            local = self._local_r1_view(x, q0)
            if local is not None:
                local['deadline_absolute_ros_s'] = deadline_abs_s
                local['per_sensor_hybrid']['compute_ms'] = (
                    1000.*(time.perf_counter()-generation_wall_start))
                return local
        q = q0.clone()

        f_current, grad_current = self._learned(x, q)
        best_q = q.clone()
        best_f = float(f_current)
        projection_history = [{
            "iter": 0,
            "f_min": float(f_current),
            "grad_norm": float(torch.linalg.vector_norm(grad_current[0]).item()),
            "q": q[0].detach().cpu().numpy().astype(float).tolist(),
        }]
        root_history = []
        q_zero = None
        f_zero = math.nan
        root_source = "none"

        if f_current >= 0.0:
            q_zero = q.clone()
            f_zero = float(f_current)
            root_source = "initial_shared_positive"
        elif abs(f_current) <= self.projection_epsilon_f:
            q_zero = q.clone()
            f_zero = float(f_current)
            root_source = "initial_shared_tolerance"

        for iteration in range(1, self.projection_iters + 1):
            if q_zero is not None:
                break
            f_tensor, grad_tensor, _ = model_value_and_grad_q(x, q, self.model)
            q_next, diag = learned_projection_step(
                q=q,
                f=f_tensor,
                grad=grad_tensor,
                damping=self.projection_damping,
                max_step_norm=self.projection_max_step_norm,
                eps=self.math_eps)
            q_next, joint_clamped = self._clamp(q_next)
            f_next, grad_next = self._learned(x, q_next)
            if f_next > best_f:
                best_f = float(f_next)
                best_q = q_next.clone()
            projection_history.append({
                "iter": iteration,
                "f_min": float(f_next),
                "grad_norm": float(torch.linalg.vector_norm(grad_next[0]).item()),
                "raw_step_norm": float(diag["raw_step_norm"][0].item()),
                "applied_step_norm": float(diag["applied_step_norm"][0].item()),
                "algorithm_step_clipped": bool(diag["clipped"][0].item()),
                "joint_limit_clamped": joint_clamped,
                "q": q_next[0].detach().cpu().numpy().astype(float).tolist(),
            })

            if f_current * f_next <= 0.0 and f_current != f_next:
                q_zero, f_zero, root_history = self._refine_root_bisection(
                    x, q, f_current, q_next, f_next)
                root_source = "shared_sign_crossing_bisection"
                break
            if abs(f_next) <= self.projection_epsilon_f:
                q_zero = q_next.detach()
                f_zero = float(f_next)
                root_source = "shared_projection_tolerance"
                break

            q = q_next.detach()
            f_current = float(f_next)

        ascent_history = []
        if q_zero is not None:
            q_vis = q_zero.clone()
            for step in range(1, self.ascent_steps + 1):
                _, grad_tensor, _ = model_value_and_grad_q(
                    x, q_vis, self.model)
                q_next, diag = learned_ascent_step(
                    q=q_vis,
                    grad=grad_tensor,
                    step_size=self.ascent_step_size,
                    max_step_norm=self.ascent_max_step_norm,
                    eps=self.math_eps)
                q_next, joint_clamped = self._clamp(q_next)
                q_vis = q_next.detach()
                f_vis, grad_vis = self._learned(x, q_vis)
                ascent_history.append({
                    "step": step,
                    "f_min": float(f_vis),
                    "grad_norm": float(torch.linalg.vector_norm(grad_vis[0]).item()),
                    "applied_step_norm": float(diag["applied_step_norm"][0].item()),
                    "joint_limit_clamped": joint_clamped,
                    "q": q_vis[0].detach().cpu().numpy().astype(float).tolist(),
                })
            solution_mode = "shared_projection_root_ascent"
        else:
            q_vis = best_q.clone()
            best_shared_q = q_vis.clone()
            best_shared_f = best_f
            for step in range(1, self.shared_fallback_ascent_steps + 1):
                _, grad_tensor, _ = model_value_and_grad_q(
                    x, q_vis, self.model)
                q_next, diag = learned_ascent_step(
                    q=q_vis,
                    grad=grad_tensor,
                    step_size=self.ascent_step_size,
                    max_step_norm=self.ascent_max_step_norm,
                    eps=self.math_eps)
                q_next, joint_clamped = self._clamp(q_next)
                f_next, grad_next = self._learned(x, q_next)
                ascent_history.append({
                    "step": step,
                    "f_min": float(f_next),
                    "grad_norm": float(torch.linalg.vector_norm(grad_next[0]).item()),
                    "applied_step_norm": float(diag["applied_step_norm"][0].item()),
                    "joint_limit_clamped": joint_clamped,
                    "q": q_next[0].detach().cpu().numpy().astype(float).tolist(),
                    "fallback": True,
                })
                q_vis = q_next.detach()
                if f_next > best_shared_f:
                    best_shared_f = float(f_next)
                    best_shared_q = q_vis.clone()
            q_vis = best_shared_q
            q_zero = best_q.clone()
            f_zero = float(best_f)
            root_source = "shared_root_not_found"
            solution_mode = "best_effort_max_min_ascent"

        initial_values = self._per_point_values(x, q0)
        final_values = self._per_point_values(x, q_vis)
        f_final = float(np.min(final_values))
        initial_diag = self._oracle_diag_set(x, q0)
        final_diag = self._oracle_diag_set(x, q_vis)

        result = {
            "active_set_points_xyz": points_np.tolist(),
            "active_set_size": int(points_np.shape[0]),
            "active_set_centroid_xyz": np.mean(points_np, axis=0).astype(float).tolist(),
            "nominal_sweep_time_s": float(sweep_time_s),
            "safety_margin_s": self.safety_margin_s,
            "deadline_from_start_s": deadline_from_start,
            "deadline_absolute_ros_s": deadline_abs_s,
            "deadline_epoch_source": epoch_source,
            "q_deadline_nominal": q0[0].detach().cpu().numpy().astype(float).tolist(),
            "q_deadline_initial_clamped": initial_clamped,
            "initial_f_min": float(np.min(initial_values)),
            "initial_f_mean": float(np.mean(initial_values)),
            "initial_f_per_point": initial_values.tolist(),
            "initial_oracle_diagnostic": initial_diag,
            "projection_root_source": root_source,
            "projection_zero_f": float(f_zero),
            "q_zero": q_zero[0].detach().cpu().numpy().astype(float).tolist(),
            "q_vis": q_vis[0].detach().cpu().numpy().astype(float).tolist(),
            "final_f_min": f_final,
            "final_f_mean": float(np.mean(final_values)),
            "final_f_per_point": final_values.tolist(),
            "shared_solution_mode": solution_mode,
            "shared_learned_all_positive": bool(f_final >= 0.0),
            "final_oracle_diagnostic": final_diag,
            "distance_qzero_from_nominal": float(
                torch.linalg.vector_norm(q_zero - q0).item()),
            "distance_qvis_from_nominal": float(
                torch.linalg.vector_norm(q_vis - q0).item()),
            "projection_history": projection_history,
            "root_refinement_history": root_history,
            "ascent_history": ascent_history,
            "config": {
                "projection_iters": self.projection_iters,
                "projection_damping": self.projection_damping,
                "projection_epsilon_f": self.projection_epsilon_f,
                "projection_max_step_norm": self.projection_max_step_norm,
                "root_refine_iters": self.root_refine_iters,
                "root_tolerance_f": self.root_tolerance_f,
                "ascent_steps": self.ascent_steps,
                "ascent_step_size": self.ascent_step_size,
                "ascent_max_step_norm": self.ascent_max_step_norm,
                "shared_fallback_ascent_steps": self.shared_fallback_ascent_steps,
            },
        }
        hybrid_wall_start = time.perf_counter()
        hybrid_cpu_start = time.process_time()
        result = self._maybe_apply_per_sensor_hybrid(points_np, result)
        ended_wall, ended_cpu = time.perf_counter(), time.process_time()
        timing = dict(
            total_wall_ms=1000.*(ended_wall-generation_wall_start),
            total_process_cpu_ms=1000.*(ended_cpu-generation_cpu_start),
            union_and_diagnostics_wall_ms=1000.*(hybrid_wall_start-generation_wall_start),
            union_and_diagnostics_process_cpu_ms=1000.*(hybrid_cpu_start-generation_cpu_start),
            hybrid_pipeline_wall_ms=1000.*(ended_wall-hybrid_wall_start),
            hybrid_pipeline_process_cpu_ms=1000.*(ended_cpu-hybrid_cpu_start),
            qualification='Sequential full-generator phases. Process CPU includes all process threads; neither phase certifies motion.')
        result['generation_timing'] = timing
        if isinstance(result.get('per_sensor_hybrid'), dict):
            result['per_sensor_hybrid']['pipeline_timing'] = timing
        return result

    def _maybe_generate(self) -> None:
        with self._lock:
            selection_active = self._selection_active
            target = self._target
            target_xyz = (
                None if self._target_xyz is None else self._target_xyz.copy())
            target_cell_key = self._target_cell_key
            sweep = self._sweep_time_s
            old_key = self._generation_key
            active_set_xyz = (
                None if self._active_set_xyz is None
                else self._active_set_xyz.copy())
            active_set_key = self._active_set_key
            trajectory, trajectory_received, trajectory_source = (
                self._preferred_trajectory_locked())

        if not selection_active or trajectory is None or sweep is None:
            return

        if self.use_active_set:
            if (active_set_xyz is None or active_set_key is None or
                    len(active_set_key) == 0):
                return
            key = ("rolling_active_set", active_set_key)
            if old_key == key:
                return
            try:
                result = self._generate_active_set_waypoint(
                    active_set_xyz, trajectory, sweep, trajectory_received)
            except Exception as exc:
                with self._lock:
                    self._generation_key = key
                    self._generation_success = False
                    self._summary = (
                        "shared_generation_failed:" +
                        str(exc).replace(" ", "_"))
                rospy.logerr(
                    "[vbc_waypoint_rolling] shared generation failed: %s", exc)
                return

            q_zero = np.asarray(result["q_zero"], dtype=np.float64)
            q_vis = np.asarray(result["q_vis"], dtype=np.float64)
            deadline_abs = float(result["deadline_absolute_ros_s"])
            deadline_from_start = float(result["deadline_from_start_s"])
            result["rolling_trajectory_source"] = trajectory_source
            result["rolling_active_set_cell_keys"] = [
                list(k) for k in active_set_key]
            result["rolling_active_set_cell_resolution"] = (
                self.target_cell_resolution)

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = self.output_root / f"vbc_visibility_waypoint_{stamp}.json"
            path.write_text(json.dumps(result, indent=2, allow_nan=True))

            with self._lock:
                self._generation_key = key
                self._q_zero = q_zero
                self._q_vis = q_vis
                self._deadline_abs_s = deadline_abs
                self._deadline_from_start_s = deadline_from_start
                self._generation_success = True
                self._rolling_trajectory_source = trajectory_source
                self._shared_min_f = float(result["final_f_min"])
                self._shared_solution_mode = str(result["shared_solution_mode"])
                self._summary = "ready_shared_active_set"

            self.zero_pub.publish(_vector_msg(q_zero))
            self.waypoint_pub.publish(_vector_msg(q_vis))
            dmsg = Float64()
            dmsg.data = deadline_abs
            self.deadline_pub.publish(dmsg)
            rospy.logwarn(
                "[vbc_waypoint_rolling] SHARED WAYPOINT READY source=%s "
                "points=%d sweep=%.3f min_f=%+.5f mode=%s q_vis=%s",
                trajectory_source,
                int(result["active_set_size"]),
                sweep,
                float(result["final_f_min"]),
                result["shared_solution_mode"],
                _fmt(q_vis, 5))
            rospy.logwarn(
                "[vbc_waypoint_rolling] saved shared generation trace: %s",
                path)
            return

        if (target is None or target_xyz is None or target_cell_key is None):
            return
        key = ("rolling_cell", target_cell_key)
        if old_key == key:
            return
        try:
            result = self._generate_waypoint(
                target, trajectory, sweep, trajectory_received)
        except Exception as exc:
            with self._lock:
                self._generation_key = key
                self._generation_success = False
                self._summary = (
                    "generation_failed:" + str(exc).replace(" ", "_"))
            rospy.logerr(
                "[vbc_waypoint_rolling] generation failed: %s", exc)
            return

        q_zero = np.asarray(result["q_zero"], dtype=np.float64)
        q_vis = np.asarray(result["q_vis"], dtype=np.float64)
        deadline_abs = float(result["deadline_absolute_ros_s"])
        deadline_from_start = float(result["deadline_from_start_s"])
        result["rolling_trajectory_source"] = trajectory_source
        result["rolling_target_cell_key"] = list(target_cell_key)
        result["rolling_target_cell_resolution"] = self.target_cell_resolution
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = self.output_root / f"vbc_visibility_waypoint_{stamp}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=True))

        with self._lock:
            self._generation_key = key
            self._q_zero = q_zero
            self._q_vis = q_vis
            self._deadline_abs_s = deadline_abs
            self._deadline_from_start_s = deadline_from_start
            self._generation_success = True
            self._rolling_trajectory_source = trajectory_source
            self._shared_min_f = math.nan
            self._shared_solution_mode = "single_target"
            self._summary = "ready"

        self.zero_pub.publish(_vector_msg(q_zero))
        self.waypoint_pub.publish(_vector_msg(q_vis))
        dmsg = Float64()
        dmsg.data = deadline_abs
        self.deadline_pub.publish(dmsg)
        rospy.logwarn(
            "[vbc_waypoint_rolling] WAYPOINT READY source=%s cell=%s "
            "x*=%s sweep=%.3f q_vis=%s",
            trajectory_source,
            target_cell_key,
            _fmt(result["target_xyz"], 6),
            sweep,
            _fmt(q_vis, 5))
        rospy.logwarn(
            "[vbc_waypoint_rolling] saved generation trace: %s", path)

    def _publish_state(self) -> None:
        with self._lock:
            selection_active = self._selection_active
            target = self._target
            generation_success = self._generation_success
            q_vis = None if self._q_vis is None else self._q_vis.copy()
            deadline_abs = self._deadline_abs_s
            deadline_from_start = self._deadline_from_start_s
            seen = self._seen_latched
            summary_reason = self._summary
            trajectory_source = self._rolling_trajectory_source
            target_cell_key = self._target_cell_key
            active_set_size = (
                0 if self._active_set_xyz is None
                else int(self._active_set_xyz.shape[0]))
            shared_min_f = self._shared_min_f
            shared_solution_mode = self._shared_solution_mode

        if not selection_active:
            amsg = Bool()
            amsg.data = False
            self.active_pub.publish(amsg)
            msg = self._summary_message(
                selection_active=False,
                active=False,
                seen=False if self.use_active_set else seen,
                ready=False,
                confidence=math.nan,
                current_visibility=math.nan,
                inside=False,
                deadline_from_start=deadline_from_start,
                deadline_abs=deadline_abs,
                reason=summary_reason,
                trajectory_source=trajectory_source,
                target_cell_key=target_cell_key,
                active_set_size=active_set_size,
                shared_min_f=shared_min_f,
                shared_solution_mode=shared_solution_mode)
            self.summary_pub.publish(msg)
            return

        if self.use_active_set:
            active = bool(
                generation_success and q_vis is not None and
                deadline_abs is not None and active_set_size > 0)
            amsg = Bool()
            amsg.data = active
            self.active_pub.publish(amsg)
            if q_vis is not None:
                self.waypoint_pub.publish(_vector_msg(q_vis))
            if deadline_abs is not None:
                dmsg = Float64()
                dmsg.data = float(deadline_abs)
                self.deadline_pub.publish(dmsg)
            msg = self._summary_message(
                selection_active=True,
                active=active,
                seen=False,
                ready=generation_success,
                confidence=math.nan,
                current_visibility=math.nan,
                inside=False,
                deadline_from_start=deadline_from_start,
                deadline_abs=deadline_abs,
                reason=summary_reason,
                trajectory_source=trajectory_source,
                target_cell_key=target_cell_key,
                active_set_size=active_set_size,
                shared_min_f=shared_min_f,
                shared_solution_mode=shared_solution_mode)
            self.summary_pub.publish(msg)
            rospy.loginfo_throttle(
                0.5, "[vbc_waypoint_rolling] %s", msg.data)
            return

        confidence = math.nan
        current_visibility = math.nan
        inside = False
        if target is not None:
            response = self._query_confidence(target)
            if response is not None:
                confidence, current_visibility, inside = response
                if (inside and confidence >= self.seen_threshold and not seen):
                    with self._lock:
                        self._seen_latched = True
                    seen = True
                    rospy.logwarn(
                        "[vbc_waypoint_rolling] target CONFIRMED SEEN -> "
                        "waypoint objective OFF: confidence=%.4f",
                        confidence)

        active = bool(
            selection_active and generation_success and q_vis is not None and
            deadline_abs is not None and not seen)
        amsg = Bool()
        amsg.data = active
        self.active_pub.publish(amsg)
        if q_vis is not None:
            self.waypoint_pub.publish(_vector_msg(q_vis))
        if deadline_abs is not None:
            dmsg = Float64()
            dmsg.data = float(deadline_abs)
            self.deadline_pub.publish(dmsg)

        msg = self._summary_message(
            selection_active=selection_active,
            active=active,
            seen=seen,
            ready=generation_success,
            confidence=confidence,
            current_visibility=current_visibility,
            inside=inside,
            deadline_from_start=deadline_from_start,
            deadline_abs=deadline_abs,
            reason=summary_reason,
            trajectory_source=trajectory_source,
            target_cell_key=target_cell_key,
            active_set_size=0,
            shared_min_f=math.nan,
            shared_solution_mode="single_target")
        self.summary_pub.publish(msg)
        rospy.loginfo_throttle(
            0.5, "[vbc_waypoint_rolling] %s", msg.data)

    @staticmethod
    def _summary_message(
            selection_active, active, seen, ready, confidence,
            current_visibility, inside, deadline_from_start, deadline_abs,
            reason, trajectory_source, target_cell_key,
            active_set_size=0, shared_min_f=math.nan,
            shared_solution_mode="single_target"):
        now = rospy.Time.now().to_sec()
        remaining = math.nan if deadline_abs is None else deadline_abs - now
        cell = (
            "none" if target_cell_key is None
            else "[{},{},{}]".format(*target_cell_key))
        msg = String()
        msg.data = (
            f"active={int(active)} seen={int(seen)} ready={int(ready)} "
            f"selection_active={int(selection_active)} target_cell={cell} "
            f"active_set_size={int(active_set_size)} "
            f"shared_min_f={shared_min_f:.6f} "
            f"shared_solution_mode={shared_solution_mode} "
            f"confidence={confidence:.4f} "
            f"current_visibility={current_visibility:.4f} "
            f"inside_map={int(inside)} "
            f"deadline_from_start="
            f"{deadline_from_start if deadline_from_start is not None else math.nan:.6f} "
            f"deadline_remaining={remaining:.6f} "
            f"trajectory_source={trajectory_source} reason={reason}"
        )
        return msg


def main() -> None:
    rospy.init_node("vbc_deadline_waypoint_rolling")
    try:
        RollingVbcDeadlineWaypointNode()
    except Exception as exc:
        rospy.logfatal(
            "[vbc_waypoint_rolling] initialization failed: %s", exc)
        raise
    rospy.spin()


if __name__ == "__main__":
    main()
