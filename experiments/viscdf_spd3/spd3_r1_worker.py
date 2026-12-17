#!/usr/bin/env python3
"""SPD-3 R1 Replay Worker supporting 3 arms:
  - arm1_no_bg: pure offline viewpoint generation + real map RPCs
  - arm2_same_proc_bg: exact OcclusionReroute.map_cb + RouteProposer.propose in SAME process
  - arm3_sep_proc_bg: triggers identical map_cb + RouteProposer.propose in SEPARATE process
Records exact per-call [start_mono_ns, end_mono_ns] for py-spy --gil alignment.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_SYS_DIST = "/usr/lib/python3/dist-packages"
if _SYS_DIST not in sys.path and os.path.isdir(_SYS_DIST):
    sys.path.append(_SYS_DIST)

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
sys.path.insert(0, str(FROZEN_TREE / "src/care_visibility_cdf/scripts"))
sys.path.insert(0, str(FROZEN_TREE / "src/care_collision_cdf/scripts"))

import rospy
import torch
from geometry_msgs.msg import Point
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from care_confidence_map.srv import (
    QueryConfidence,
    QueryConfidenceRequest,
    QueryConfidenceSnapshot,
    QueryConfidenceSnapshotRequest,
)

from candidate_replacement_runtime import high_witness_sensor_preference
from observation_corridor_cost import BoundedCorridorQuery, body_path_probes, paired_legacy_corridor_costs, snapshot_cost
from observation_task_rejoin import task_rejoin_context
from occupied_occlusion import RouteProposer
from per_sensor_visibility_runtime import PerSensorVisibilityRuntime

# Resolve frozen libknown_ground.so from native_F3ap_scope2.json (9d209126...) without touching frozen tree
import ctypes as _ct
_FROZEN_KNOWN_GROUND_SO = str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libknown_ground.so")
_orig_cdll = _ct.CDLL


def _patched_cdll(name, *args, **kwargs):
    if isinstance(name, str) and name.endswith("libknown_ground.so") and not os.path.exists(name):
        name = _FROZEN_KNOWN_GROUND_SO
    return _orig_cdll(name, *args, **kwargs)


_ct.CDLL = _patched_cdll

DEFAULT_Q_MIN = [-2.617, -1.570, -2.094, -2.094, -3.141, -1.570, -3.141]
DEFAULT_Q_MAX = [2.617, 1.570, 2.094, 2.094, 3.141, 1.570, 3.141]


def find_r1_checkpoint() -> Path:
    p0 = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_spd1/P0/p0_facts.json"
    if p0.is_file():
        cp = Path(json.loads(p0.read_text())["checkpoint_path"])
        if cp.is_file():
            return cp
    d1_pt = next((ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_spd2/D1").glob("c642*/projector_traces/*.json"))
    return Path(json.loads(d1_pt.read_text())["per_sensor_hybrid"]["config"]["checkpoint"])


class InProcessBgReroute:
    """Exact OcclusionReroute.map_cb + RouteProposer.propose running inside the SAME Python process."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.occupied = np.empty((0, 3), dtype=float)
        self.busy = False
        self.gen = 0
        self.map_msgs = 0
        self.routes_started = 0
        self.q_min = np.asarray(DEFAULT_Q_MIN, dtype=float)
        self.q_max = np.asarray(DEFAULT_Q_MAX, dtype=float)
        self.proposer = RouteProposer(
            FROZEN_TREE,
            FROZEN_TREE / "src/arm_description/urdf/Arm.urdf",
            torch.device("cpu"),
            occupied_resolution=0.05,
            occupied_margin=0.0,
        )
        self.sub = rospy.Subscriber(
            "/care_planner/confidence_map/points",
            PointCloud2,
            self.map_cb,
            queue_size=1,
            buff_size=8 * 1024 * 1024,
        )

    def map_cb(self, msg: PointCloud2) -> None:
        if msg.header.frame_id != "base_link" or msg.height != 1:
            return
        fields = {f.name: f for f in msg.fields}
        names = ["x", "y", "z", "occupancy", "hit_count", "hit_sensor_mask"]
        if any(n not in fields for n in names):
            return
        formats = {7: "f4", 6: "u4"}
        byte = ">" if msg.is_bigendian else "<"
        try:
            dtype = np.dtype(
                dict(
                    names=names,
                    formats=[byte + formats[fields[n].datatype] for n in names],
                    offsets=[fields[n].offset for n in names],
                    itemsize=msg.point_step,
                )
            )
            a = np.frombuffer(msg.data, dtype=dtype, count=msg.width)
            mask = (a["occupancy"] > 0.5) & (a["hit_count"] > 0) & (a["hit_sensor_mask"] > 0)
            occupied = np.column_stack([a[n][mask] for n in names[:3]]).astype(float)
            if not np.isfinite(occupied).all():
                return
        except (ValueError, KeyError, TypeError):
            return
        with self.lock:
            self.occupied = occupied
            self.map_msgs += 1

    def _run_route(self, start: np.ndarray, goal: np.ndarray, occ: np.ndarray, gen: int) -> None:
        try:
            self.proposer.propose(start, goal, self.q_min, self.q_max, occ, [], gen, wall_budget=1.5)
        except Exception:
            pass
        finally:
            with self.lock:
                self.busy = False

    def trigger(self, q_start, q_task) -> None:
        start = np.asarray(q_start, dtype=float).reshape(7)
        goal = np.asarray(q_task, dtype=float).reshape(7)
        with self.lock:
            if self.busy:
                return
            self.busy = True
            self.gen += 1
            gen = self.gen
            occ = self.occupied.copy()
            if occ.shape[0] == 0:
                occ = np.asarray([[0.35, 0.0, 0.45]], dtype=float)
            self.routes_started += 1
        threading.Thread(target=self._run_route, args=(start, goal, occ, gen), daemon=True).start()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("arm1_no_bg", "arm2_same_proc_bg", "arm3_sep_proc_bg"), required=True)
    ap.add_argument("--calls-json", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    os.environ["CARE_TASK_FIRST_RESEARCH"] = "true"
    os.environ["CARE_COMPLETION_PRUNE_ENABLED"] = "true"
    os.environ["CARE_TASK_POSE_RANKING"] = "true"
    os.environ["CARE_REPAIR_UNKNOWN_SOFT"] = "true"
    os.environ["CARE_VISCDF_AUDIT_LOG"] = "false"
    os.environ["CARE_AV_RANDOM_VIEW"] = "false"
    os.environ["CARE_AV_ANALYTIC_SCORE"] = "false"
    os.environ["CARE_VISCDF_ONLY_VIEW_SEARCH"] = "false"

    rospy.init_node("spd3_r1_worker", anonymous=True)
    calls_in: List[Dict[str, Any]] = json.loads(Path(args.calls_json).read_text())

    ckpt = find_r1_checkpoint()
    ref_urdf = FROZEN_TREE / "src/arm_description/urdf/Arm.urdf"
    sf_urdf = FROZEN_TREE / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"

    runtime = PerSensorVisibilityRuntime(
        checkpoint_path=str(ckpt),
        reference_urdf_path=str(ref_urdf),
        self_filter_urdf_path=str(sf_urdf),
        device=torch.device("cpu"),
        q_min=DEFAULT_Q_MIN,
        q_max=DEFAULT_Q_MAX,
        projection_iters=10,
        projection_damping=0.5,
        projection_epsilon_f=0.03,
        projection_max_step_norm=0.25,
        root_refine_iters=12,
        root_tolerance_f=0.002,
        branch_ascent_steps=1,
        branch_step_size=0.05,
        branch_max_step_norm=0.25,
        branch_fallback_ascent_steps=8,
        max_branch_attempts=4,
        min_conservative_g=0.0,
        require_primitive_los=True,
        allow_nominal_proposals=False,
    )
    runtime.warmup()

    inproc_bg = InProcessBgReroute() if args.arm == "arm2_same_proc_bg" else None
    trig_pub = rospy.Publisher("/spd3_r1/trigger_build_route", String, queue_size=16) if args.arm == "arm3_sep_proc_bg" else None

    rospy.wait_for_service("/care_planner/confidence_map/query_snapshot", timeout=20.0)
    rospy.wait_for_service("/care_planner/confidence_map/query", timeout=20.0)
    raw_snap_proxy = rospy.ServiceProxy("/care_planner/confidence_map/query_snapshot", QueryConfidenceSnapshot, persistent=False)
    raw_conf_proxy = rospy.ServiceProxy("/care_planner/confidence_map/query", QueryConfidence, persistent=False)
    corridor_query = BoundedCorridorQuery(raw_snap_proxy, timeout_s=0.02)

    def task_corridor_preview(q, context):
        tic = time.monotonic()
        approach = body_path_probes(runtime, context["q_start"], q)
        rejoin = body_path_probes(runtime, q, context["q_task"])
        points = sorted(set(approach + rejoin))
        req = QueryConfidenceSnapshotRequest()
        req.horizon_s = 0.0
        req.minimum_confidence = 0.5
        req.points = [Point(*p) for p in points]
        resp = corridor_query(req)
        res = snapshot_cost(resp, points, approach, rejoin, rospy.Time.now().to_nsec(), 0.5)
        res["wall_ms"] = 1000.0 * (time.monotonic() - tic)
        return res

    def task_legacy_corridor_pair(candidates, context):
        started = time.monotonic()
        deadline = started + max(0.0, float(context.get("paired_remaining_s", 0.0)))

        def query(points):
            if time.monotonic() >= deadline:
                return None
            req = QueryConfidenceSnapshotRequest()
            req.horizon_s = 0.0
            req.minimum_confidence = 0.5
            req.points = [Point(*p) for p in points]
            return corridor_query(req)

        costs = paired_legacy_corridor_costs(
            runtime, candidates, context, query, lambda: rospy.Time.now().to_nsec(), 0.5
        )
        if time.monotonic() > deadline:
            costs = [dict(status="unavailable", reason="existing_comparison_budget") for _ in candidates]
        for cost in costs:
            cost["wall_ms"] = 1000.0 * (time.monotonic() - started)
        return costs

    t_wait0 = time.monotonic()
    while not rospy.is_shutdown() and rospy.Time.now().to_sec() <= 0.0:
        if time.monotonic() - t_wait0 > 15.0:
            break
        time.sleep(0.01)

    results: List[Dict[str, Any]] = []
    for idx, item in enumerate(calls_in):
        target_ros = float(item["start_ros_s"])
        tw = time.monotonic()
        while not rospy.is_shutdown() and rospy.Time.now().to_sec() < target_ros:
            if time.monotonic() - tw > 25.0:
                break
            time.sleep(0.005)

        pts_np = np.asarray(item["points"], dtype=np.float64).reshape(-1, 3)
        q_zero = np.asarray(item["q_zero"], dtype=np.float64).reshape(7)
        branch_seed = np.asarray(item["branch_seed_q"], dtype=np.float64).reshape(7)

        # Trigger background build_route simultaneously with the viewpoint call (Arm 2 in-proc, Arm 3 sep-proc)
        if inproc_bg is not None:
            inproc_bg.trigger(item["q_start"], item["q_task"])
            time.sleep(0.005)  # let background thread enter RouteProposer.propose
        elif trig_pub is not None:
            trig_pub.publish(String(data=json.dumps({"q_start": item["q_start"], "q_task": item["q_task"]})))
            time.sleep(0.005)

        start_mono_ns = time.monotonic_ns()
        t_call0 = time.perf_counter()

        qreq = QueryConfidenceRequest()
        qreq.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in pts_np]
        try:
            raw_conf_proxy(qreq)
        except Exception:
            pass

        ns = "/local_sparse_scp_planner_node/mpc"
        names = ["joint1", "joint2", "joint3", "joint4", "wrist_joint1", "wrist_joint2", "wrist_joint3"]
        v_map = rospy.get_param(ns + "/joint_velocity_limits")
        a_map = rospy.get_param(ns + "/joint_acceleration_limits")

        rejoin = task_rejoin_context(
            item["q_start"], item["q_task"], [v_map[n] for n in names], [a_map[n] for n in names]
        )
        rejoin["ros_per_wall_s"] = float(item.get("ros_per_wall_s", 1.0))
        if item.get("completion"):
            rejoin["completion"] = dict(item["completion"])
        rejoin["corridor_evaluator"] = task_corridor_preview
        rejoin["paired_corridor_evaluator"] = task_legacy_corridor_pair
        rejoin["corridor_pair_kind"] = "legacy_common_snapshot"

        gen_opts: Dict[str, Any] = {"task_rejoin": rejoin}
        preferred = high_witness_sensor_preference(pts_np, True, 0.85)
        if preferred:
            gen_opts["preferred_sensor_ids"] = preferred
            gen_opts["preference_reason"] = "all_points_above_z_threshold"
        hybrid = runtime.generate(pts_np, q_zero, branch_seed_row=branch_seed, **gen_opts)

        call_wall_s = time.perf_counter() - t_call0
        end_mono_ns = time.monotonic_ns()

        results.append({
            "call_idx": idx,
            "start_mono_ns": start_mono_ns,
            "end_mono_ns": end_mono_ns,
            "wall_s": round(call_wall_s, 4),
            "hybrid_ms": round(float(hybrid.get("compute_ms", 0.0)), 2),
            "selected_sid": int(hybrid.get("selected_sensor_id", -1)),
            "selected_q_vis": hybrid.get("selected_q_vis"),
        })

    # Wait briefly for any in-flight route thread before exiting cleanly
    if inproc_bg is not None:
        t_end_wait = time.monotonic()
        while inproc_bg.busy and time.monotonic() - t_end_wait < 2.0:
            time.sleep(0.05)

    meta_out = {
        "arm": args.arm,
        "main_thread_ident": threading.main_thread().ident,
        "main_thread_native_id": getattr(threading.main_thread(), "native_id", None),
        "bg_map_msgs": inproc_bg.map_msgs if inproc_bg is not None else None,
        "bg_routes_started": inproc_bg.routes_started if inproc_bg is not None else None,
        "calls": results,
    }
    Path(args.out_json).write_text(json.dumps(meta_out, indent=2) + "\n")


if __name__ == "__main__":
    main()
