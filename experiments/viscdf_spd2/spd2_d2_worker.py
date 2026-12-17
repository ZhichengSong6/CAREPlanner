#!/usr/bin/env python3
"""SPD-2 D2 Replay Worker (runs in ncdf_l4c conda env against real C++ confidence_map_node + rosbag ToF).
Zero edits to frozen F3a' code. Measures offline wall latency, real RPC count & RTT, and final viewpoint match rate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Match frozen vbc_deadline_waypoint_online_node.py sys.path ordering
_SYS_DIST = "/usr/lib/python3/dist-packages"
if _SYS_DIST not in sys.path and os.path.isdir(_SYS_DIST):
    sys.path.append(_SYS_DIST)

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
VIS_SCRIPTS = FROZEN_TREE / "src/care_visibility_cdf/scripts"
sys.path.insert(0, str(VIS_SCRIPTS))

import rospy
import torch
from geometry_msgs.msg import Point
from care_confidence_map.srv import (
    QueryConfidence,
    QueryConfidenceRequest,
    QueryConfidenceSnapshot,
    QueryConfidenceSnapshotRequest,
)

from observation_corridor_cost import BoundedCorridorQuery, body_path_probes, paired_legacy_corridor_costs, snapshot_cost
from observation_task_rejoin import task_rejoin_context
from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
from candidate_replacement_runtime import high_witness_sensor_preference

DEFAULT_Q_MIN = [-2.617, -1.570, -2.094, -2.094, -3.141, -1.570, -3.141]
DEFAULT_Q_MAX = [2.617, 1.570, 2.094, 2.094, 3.141, 1.570, 3.141]
CHECKPOINT = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round20/r1_hierarchical9_v1/checkpoint.pt"
# Locate exact R1 checkpoint if path differs
if not CHECKPOINT.is_file():
    for cand in sorted(ROOT.glob("outputs/**/checkpoint*.pt")):
        if "r1" in str(cand).lower() or "v1" in str(cand).lower():
            CHECKPOINT = cand
            break


def find_r1_checkpoint() -> Path:
    # Read exact path from SPD-1 P0 parity or frozen F3a' manifest / projector_trace
    d1_pt = next((ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_spd2/D1").glob("c642*/projector_traces/*.json"))
    d = json.loads(d1_pt.read_text())
    cp = Path(d["per_sensor_hybrid"]["config"]["checkpoint"])
    if cp.is_file():
        return cp
    # fallback to SPD-1 registered checkpoint path
    p0 = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_spd1/P0/p0_facts.json"
    if p0.is_file():
        return Path(json.loads(p0.read_text())["checkpoint_path"])
    return CHECKPOINT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls-json", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    # Exact frozen online env flags (verified in D0 / Q1)
    os.environ["CARE_TASK_FIRST_RESEARCH"] = "true"
    os.environ["CARE_COMPLETION_PRUNE_ENABLED"] = "true"
    os.environ["CARE_TASK_POSE_RANKING"] = "true"
    os.environ["CARE_REPAIR_UNKNOWN_SOFT"] = "true"
    os.environ["CARE_VISCDF_AUDIT_LOG"] = "false"
    os.environ["CARE_AV_RANDOM_VIEW"] = "false"
    os.environ["CARE_AV_ANALYTIC_SCORE"] = "false"
    os.environ["CARE_VISCDF_ONLY_VIEW_SEARCH"] = "false"

    rospy.init_node("spd2_d2_replay_worker", anonymous=True)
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

    # Wait for real confidence_map_node services
    rospy.wait_for_service("/care_planner/confidence_map/query_snapshot", timeout=20.0)
    rospy.wait_for_service("/care_planner/confidence_map/query", timeout=20.0)

    raw_snap_proxy = rospy.ServiceProxy("/care_planner/confidence_map/query_snapshot", QueryConfidenceSnapshot, persistent=False)
    raw_conf_proxy = rospy.ServiceProxy("/care_planner/confidence_map/query", QueryConfidence, persistent=False)

    # Track per-call RPC counts & RTTs without modifying BoundedCorridorQuery semantics
    rpc_log: List[Dict[str, Any]] = []

    def timed_snap_proxy(req):
        t0 = time.perf_counter()
        ok = False
        err = None
        res = None
        try:
            res = raw_snap_proxy(req)
            ok = bool(res is not None and getattr(res, "valid", False))
            return res
        except Exception as exc:
            err = str(exc)
            raise
        finally:
            dt_ms = 1000.0 * (time.perf_counter() - t0)
            rpc_log.append({"kind": "query_snapshot", "rtt_ms": dt_ms, "n_pts": len(req.points), "ok": ok, "err": err})

    corridor_query = BoundedCorridorQuery(timed_snap_proxy, timeout_s=0.02)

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

    # Wait until /clock starts advancing from rosbag play
    t_wait0 = time.monotonic()
    while not rospy.is_shutdown() and rospy.Time.now().to_sec() <= 0.0:
        if time.monotonic() - t_wait0 > 15.0:
            break
        time.sleep(0.01)

    results: List[Dict[str, Any]] = []
    for idx, item in enumerate(calls_in):
        target_ros = float(item["start_ros_s"])
        # Wait until rosbag clock reaches target_ros (bounded wait so we never hang if bag ends slightly early)
        tw = time.monotonic()
        while not rospy.is_shutdown() and rospy.Time.now().to_sec() < target_ros:
            if time.monotonic() - tw > 25.0:
                break
            time.sleep(0.005)

        rpc_log.clear()
        pts_np = np.asarray(item["points"], dtype=np.float64).reshape(-1, 3)
        q_zero = np.asarray(item["q_zero"], dtype=np.float64).reshape(7)
        branch_seed = np.asarray(item["branch_seed_q"], dtype=np.float64).reshape(7)

        t_call0 = time.perf_counter()

        # 1) Faithful pre-generation _query_region_seen synchronous RPC (vbc_blocker_aware_acquisition_impl.py:3477)
        t_q0 = time.perf_counter()
        qreq = QueryConfidenceRequest()
        qreq.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in pts_np]
        try:
            qres = raw_conf_proxy(qreq)
            q_ok = bool(qres is not None)
        except Exception:
            q_ok = False
        rpc_log.append({"kind": "query_confidence", "rtt_ms": 1000.0 * (time.perf_counter() - t_q0), "n_pts": len(pts_np), "ok": q_ok})

        # 2) Faithful 2x rospy.get_param XML-RPC inside _task_rejoin_context (vbc_deadline_waypoint_rolling_impl.py:255-256)
        ns = "/local_sparse_scp_planner_node/mpc"
        names = ["joint1", "joint2", "joint3", "joint4", "wrist_joint1", "wrist_joint2", "wrist_joint3"]
        t_p0 = time.perf_counter()
        v_map = rospy.get_param(ns + "/joint_velocity_limits")
        rpc_log.append({"kind": "get_param", "rtt_ms": 1000.0 * (time.perf_counter() - t_p0), "ok": True})
        t_p1 = time.perf_counter()
        a_map = rospy.get_param(ns + "/joint_acceleration_limits")
        rpc_log.append({"kind": "get_param", "rtt_ms": 1000.0 * (time.perf_counter() - t_p1), "ok": True})

        rejoin = task_rejoin_context(
            item["q_start"],
            item["q_task"],
            [v_map[n] for n in names],
            [a_map[n] for n in names],
        )
        rejoin["ros_per_wall_s"] = float(item.get("ros_per_wall_s", 1.0))
        if item.get("completion"):
            rejoin["completion"] = dict(item["completion"])
        rejoin["corridor_evaluator"] = task_corridor_preview
        rejoin["paired_corridor_evaluator"] = task_legacy_corridor_pair
        rejoin["corridor_pair_kind"] = "legacy_common_snapshot"

        # 3) Exact frozen PerSensorVisibilityRuntime.generate() with exact online high_witness_sensor_preference
        gen_opts: Dict[str, Any] = {"task_rejoin": rejoin}
        preferred = high_witness_sensor_preference(pts_np, True, 0.85)
        if preferred:
            gen_opts["preferred_sensor_ids"] = preferred
            gen_opts["preference_reason"] = "all_points_above_z_threshold"
        hybrid = runtime.generate(pts_np, q_zero, branch_seed_row=branch_seed, **gen_opts)
        call_wall_s = time.perf_counter() - t_call0

        # Wait up to 30ms for any in-flight BoundedCorridorQuery daemon thread to log its RTT
        time.sleep(0.03)
        rpcs_snap = [r for r in rpc_log if r["kind"] == "query_snapshot"]
        rpcs_conf = [r for r in rpc_log if r["kind"] == "query_confidence"]
        rpcs_param = [r for r in rpc_log if r["kind"] == "get_param"]

        off_q = hybrid.get("selected_q_vis")
        off_sid = int(hybrid.get("selected_sensor_id", -1))
        on_q = item.get("online_selected_q_vis")
        on_sid = item.get("online_selected_sensor_id")

        dq_inf = None
        q_match = None
        if off_q is not None and on_q is not None and len(on_q) == 7:
            dq_inf = float(np.max(np.abs(np.asarray(off_q) - np.asarray(on_q))))
            q_match = bool(dq_inf <= 1e-3 and (on_sid is None or off_sid == int(on_sid)))
        elif off_q is None and on_q is None:
            dq_inf = 0.0
            q_match = True
        else:
            q_match = False

        atts = hybrid.get("attempts") or []
        app_ms_sum = sum(float(a.get("approach_visibility_order_ms") or 0.0) for a in atts)
        br_ms_sum = sum(float(a.get("branch_latency_ms") or 0.0) for a in atts)
        tr = hybrid.get("task_rejoin") or {}
        pair_costs = (tr.get("task_corridor_pair") or {}).get("costs") or []
        pair_ms = float(pair_costs[0].get("wall_ms") or 0.0) if pair_costs else 0.0

        results.append({
            "call_idx": idx,
            "start_ros_s": target_ros,
            "replay_ros_s": round(rospy.Time.now().to_sec(), 3),
            "online_wall_s": item["online_wall_s"],
            "offline_wall_s": round(call_wall_s, 4),
            "offline_hybrid_ms": round(float(hybrid.get("compute_ms", 0.0)), 2),
            "offline_branch_sum_ms": round(br_ms_sum, 2),
            "offline_approach_order_sum_ms": round(app_ms_sum, 2),
            "offline_pair_corridor_ms": round(pair_ms, 2),
            "n_attempts": len(atts),
            "online_sid": on_sid,
            "offline_sid": off_sid,
            "dq_inf_rad": round(dq_inf, 7) if dq_inf is not None else None,
            "final_viewpoint_match": q_match,
            "rpc_total_count": len(rpc_log),
            "rpc_snapshot_count": len(rpcs_snap),
            "rpc_snapshot_rtts_ms": [round(r["rtt_ms"], 3) for r in rpcs_snap],
            "rpc_confidence_rtts_ms": [round(r["rtt_ms"], 3) for r in rpcs_conf],
            "rpc_get_param_rtts_ms": [round(r["rtt_ms"], 3) for r in rpcs_param],
            "corridor_valid_count": sum(1 for r in rpcs_snap if r["ok"]),
        })
        print(
            f"  D2 call {idx:2d}: on={item['online_wall_s']:.3f}s off={call_wall_s:.3f}s (hyb={hybrid.get('compute_ms',0):.0f}ms app={app_ms_sum:.0f}ms) "
            f"rpcs={len(rpc_log)} snap_rtt={[round(r['rtt_ms'],1) for r in rpcs_snap]} conf_rtt={[round(r['rtt_ms'],1) for r in rpcs_conf]} "
            f"match={q_match} (dq={dq_inf})",
            flush=True,
        )

    Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
