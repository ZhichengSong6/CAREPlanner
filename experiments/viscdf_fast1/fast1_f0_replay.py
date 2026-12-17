#!/usr/bin/env python3
"""FAST-1 F0: Exact baseline replay of Frozen F3a' on 28 D1 + 340 R39 = 368 calls.
  - Simulated 1:1 ROS clock (start_ros_s + elapsed wall) + exact online env vars
    (CARE_SIM_CLOCK_DEADLINES=true, CARE_VISCDF_AUDIT_LOG=true, OMP=2, etc.)
  - Runs BOTH Stage 1 (exact union projection from vbc_deadline_waypoint_rolling_impl.py)
    AND Stage 2 (exact PerSensorVisibilityRuntime.generate) with recorded corridor responses.
  - Verifies V1 workload consistency against D1 online calls_w2.json n_queries (>= 90% exact match).
  - Replays all 368 calls twice (uninstrumented) for 100% repeat consistency & p50/p95 latency.
  - Runs a 3rd instrumented pass for exact 6-bucket stage breakdown
    (fwd_bwd / fk / ray_los / corridor / audit_rec / other).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import torch

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_FAST1 = STUDY / "viscdf_fast1"
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
CHECKPOINT = ROOT / "src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt"
REF_URDF = FROZEN_TREE / "src/arm_description/urdf/Arm.urdf"
SELF_URDF = FROZEN_TREE / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"

DEFAULT_Q_MIN = [-3.14, -2.30, -3.14, -2.65, -3.14, -3.14, -1.20]
DEFAULT_Q_MAX = [3.14, 2.30, 3.14, 2.65, 3.14, 3.14, 1.20]
V_LIM = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
A_LIM = [3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 6.0]


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    return s[int(k)] if f == c else s[f] * (c - k) + s[c] * (k - f)


class _Stamp:
    def __init__(self, nsec: int) -> None:
        self._ns = int(nsec)

    def to_nsec(self) -> int:
        return self._ns


class _FakeReq:
    def __init__(self, points: List[tuple]) -> None:
        self.horizon_s = 0.0
        self.minimum_confidence = 0.6
        self.points = points


def make_recorded_snapshot_stub(now_ns_fn: Callable[[], int], unknown_frac: float = 0.25):
    def _query(req):
        n = len(req.points)
        n_unk = int(round(n * unknown_frac))
        conf = [0.1] * n_unk + [0.9] * max(0, n - n_unk)
        occ = [0.0] * n
        inside = bytes([1] * n)
        return SimpleNamespace(
            valid=True,
            clock_fault=False,
            frame="base_link",
            instance="fast1_recorded_stub",
            epoch=1,
            revision=1,
            resolution=0.05,
            snapshot_stamp=_Stamp(now_ns_fn()),
            inside_map=inside,
            confidence_now=conf,
            occupancy=occ,
        )
    return _query


def load_368_calls() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load 28 D1 calls (with online n_queries & recorded corridor frac) and 340 R39 calls."""
    d1_calls: List[Dict[str, Any]] = []
    idx = 0
    for tag in sorted(p.name for p in (STUDY / "viscdf_spd2/D2").glob("c642*")):
        w2_raw = json.loads((STUDY / "viscdf_spd2/D1" / tag / "calls_w2.json").read_text())
        w2_list = w2_raw.get("calls", w2_raw) if isinstance(w2_raw, dict) else w2_raw
        d2_list = json.loads((STUDY / "viscdf_spd2/D2" / tag / "d2_calls_in.json").read_text())
        pt_files = sorted((STUDY / "viscdf_spd2/D1" / tag / "projector_traces").glob("*.json"))
        # Map projector_traces by matching points centroid or order
        pt_objs = [json.loads(pf.read_text()) for pf in pt_files]
        pt_cursor = 0
        for c_in in d2_list:
            w = w2_list[c_in["w2_idx"]]
            unk_frac = 0.25
            high_wit_enabled = False
            pt_sel_sid = None
            pt_n_br = None
            if c_in["source"] == "projector_trace" and pt_cursor < len(pt_objs):
                pt = pt_objs[pt_cursor]
                pt_cursor += 1
                ps = pt.get("per_sensor_hybrid") or {}
                pt_sel_sid = ps.get("selected_sensor_id")
                pt_n_br = len(ps.get("attempts") or [])
                sp = ps.get("sensor_priority") or {}
                high_wit_enabled = bool(sp.get("enabled", False))
                tr = ps.get("task_rejoin") or {}
                flc = (tr.get("task_corridor_pair") or {}).get("first_legacy_cost") or {}
                cp = flc.get("corridor_preview") or {}
                ap = cp.get("approach") or {}
                if ap.get("probes"):
                    unk_frac = float(ap.get("unknown", 0)) / float(ap["probes"])
            ext_occ_blocked = {
                int(sid)
                for sid, rsn in zip(w.get("filter_sensors") or [], w.get("filter_reject_reasons") or [])
                if rsn == "external_occupied_occlusion"
            }
            d1_calls.append({
                "dataset": "D1",
                "call_uid": f"D1_{idx:02d}_{tag[-8:]}_w{c_in['w2_idx']}",
                "source": c_in["source"],
                "kind": w.get("kind", "primary"),
                "points_xyz": c_in["points"],
                "q_seed": c_in["branch_seed_q"],
                "q_start": c_in["q_start"],
                "q_task": c_in["q_task"],
                "start_ros_s": float(c_in.get("start_ros_s", 18.0)),
                "ros_per_wall_s": float(c_in.get("ros_per_wall_s", 1.0)),
                "completion": c_in.get("completion"),
                "online_n_queries": int(w["n_queries"]) if w.get("n_queries") is not None else None,
                "online_gen_queries": (
                    int(w["n_union_queries"]) + int(w["n_branch_queries"]) + int(bool(w.get("ended_at_470")))
                    if (w.get("n_union_queries") is not None and w.get("n_branch_queries") is not None)
                    else None
                ),
                "online_sel_sid": pt_sel_sid if pt_sel_sid is not None else c_in.get("online_selected_sensor_id"),
                "online_n_branches": pt_n_br,
                "unk_frac": unk_frac,
                "high_witness_enabled": high_wit_enabled,
                "ext_occ_blocked": sorted(ext_occ_blocked),
            })
            idx += 1

    r39_raw = json.loads((STUDY / "viscdf_spd1/P2/r39_f3ap_340_calls.json").read_text())["calls"]
    r39_calls: List[Dict[str, Any]] = []
    for c in r39_raw:
        r39_calls.append({
            "dataset": "R39",
            "call_uid": f"R39_{c['global_idx']:03d}_{c['tag'][-8:]}_c{c['call_idx']}",
            "source": "r39_audit",
            "kind": c["kind"],
            "points_xyz": c["points_xyz"],
            "q_seed": c["q_seed"],
            "q_start": c["q_seed"],
            "q_task": c["q_task"],
            "start_ros_s": 18.5,
            "ros_per_wall_s": 1.0,
            "completion": {
                "approach_scale": 1.0, "rejoin_scale": 1.0,
                "acquisition_wall_s": 0.15, "return_overhead_wall_s": 0.5,
                "tail_ros_s": 0.3, "hold_ros_s": 0.1,
                "start_ros_s": 18.0, "deadline_ros_s": 78.0, "measured_ros_s": 18.5,
                "profile_id": "task_first_uncalibrated_proxy_v1", "arm_token": "fast1_replay",
            },
            "online_n_queries": int(c["n_queries"]) if c.get("n_queries") is not None else None,
            "online_sel_sid": c.get("online_sel_sensor"),
            "online_n_branches": None,
            "unk_frac": 0.25,
            "high_witness_enabled": False,
        })
    return d1_calls, r39_calls


def build_frozen_stage1_runner(union_model, q_min_t: torch.Tensor, q_max_t: torch.Tensor, device: torch.device, model_value_and_grad_q, learned_projection_step, learned_ascent_step):
    """Exact mirror of vbc_deadline_waypoint_rolling_impl.py lines 696-827 + node._refine_root_bisection."""
    def clamp(q: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        out = torch.maximum(torch.minimum(q, q_max_t[None, :]), q_min_t[None, :])
        return out, bool(torch.any(torch.abs(out - q) > 1e-9).item())

    def learned(x: torch.Tensor, q: torch.Tensor):
        f, grad, _ = model_value_and_grad_q(x, q, union_model)
        return float(f[0].item()), grad

    def per_point_values(x: torch.Tensor, q: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            q_batch = q.expand(x.shape[0], -1)
            inputs = torch.cat([x, q_batch], dim=-1)
            values = union_model(inputs).reshape(-1)
        return values.detach().cpu().numpy().astype(float)

    def refine_root_bisection(x: torch.Tensor, qa: torch.Tensor, fa: float, qb: torch.Tensor, fb: float):
        if fa == 0.0:
            return qa.clone(), fa, []
        if fb == 0.0:
            return qb.clone(), fb, []
        a, b = qa.clone(), qb.clone()
        f_a, f_b = float(fa), float(fb)
        best_q = a.clone() if abs(f_a) <= abs(f_b) else b.clone()
        best_f = f_a if abs(f_a) <= abs(f_b) else f_b
        history = []
        for iteration in range(1, 13):  # root_refine_iters=12
            mid = 0.5 * (a + b)
            f_mid, _ = learned(x, mid)
            history.append({"iter": iteration, "f": f_mid})
            if abs(f_mid) < abs(best_f):
                best_q, best_f = mid.clone(), f_mid
            if abs(f_mid) <= 0.002:
                return mid.detach(), f_mid, history
            if f_a * f_mid <= 0.0:
                b, f_b = mid, f_mid
            else:
                a, f_a = mid, f_mid
        return best_q.detach(), float(best_f), history

    def run_stage1(points_np: np.ndarray, q_nom_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        x = torch.tensor(points_np, device=device, dtype=torch.float32)
        q0 = torch.tensor(q_nom_np.reshape(1, 7), device=device, dtype=torch.float32)
        q0, initial_clamped = clamp(q0)
        q = q0.clone()

        f_current, grad_current = learned(x, q)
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
        if f_current >= 0.0:
            q_zero, f_zero = q.clone(), float(f_current)
        elif abs(f_current) <= 0.03:
            q_zero, f_zero = q.clone(), float(f_current)

        for iteration in range(1, 11):  # projection_iters=10
            if q_zero is not None:
                break
            f_tensor, grad_tensor, _ = model_value_and_grad_q(x, q, union_model)
            q_next, diag = learned_projection_step(
                q=q, f=f_tensor, grad=grad_tensor, damping=0.5, max_step_norm=0.25, eps=1e-8
            )
            q_next, joint_clamped = clamp(q_next)
            f_next, grad_next = learned(x, q_next)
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
                q_zero, f_zero, root_history = refine_root_bisection(x, q, f_current, q_next, f_next)
                break
            if abs(f_next) <= 0.03:
                q_zero, f_zero = q_next.detach(), float(f_next)
                break
            q = q_next.detach()
            f_current = float(f_next)

        ascent_history = []
        if q_zero is not None:
            q_vis = q_zero.clone()
            for step in range(1, 2):  # ascent_steps=1
                _, grad_tensor, _ = model_value_and_grad_q(x, q_vis, union_model)
                q_next, diag = learned_ascent_step(q=q_vis, grad=grad_tensor, step_size=0.05, max_step_norm=0.25, eps=1e-8)
                q_next, joint_clamped = clamp(q_next)
                q_vis = q_next.detach()
                f_vis, grad_vis = learned(x, q_vis)
                ascent_history.append({
                    "step": step,
                    "f_min": float(f_vis),
                    "grad_norm": float(torch.linalg.vector_norm(grad_vis[0]).item()),
                    "applied_step_norm": float(diag["applied_step_norm"][0].item()),
                    "joint_limit_clamped": joint_clamped,
                    "q": q_vis[0].detach().cpu().numpy().astype(float).tolist(),
                })
        else:
            q_vis = best_q.clone()
            best_shared_q = q_vis.clone()
            best_shared_f = best_f
            for step in range(1, 9):  # shared_fallback_ascent_steps=8
                _, grad_tensor, _ = model_value_and_grad_q(x, q_vis, union_model)
                q_next, diag = learned_ascent_step(q=q_vis, grad=grad_tensor, step_size=0.05, max_step_norm=0.25, eps=1e-8)
                q_next, joint_clamped = clamp(q_next)
                f_next, grad_next = learned(x, q_next)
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

        _ = per_point_values(x, q0)
        _ = per_point_values(x, q_vis)
        q_zero_np = q_zero[0].detach().cpu().numpy().astype(np.float64)
        q_vis_np = q_vis[0].detach().cpu().numpy().astype(np.float64)
        return q_zero_np, q_vis_np, {
            "proj_len": len(projection_history),
            "root_len": len(root_history),
            "asc_len": len(ascent_history),
        }

    return run_stage1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-scripts", default=str(FROZEN_TREE / "src/care_visibility_cdf/scripts"))
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--audit-dir", default="/tmp/fast1_f0_audit")
    args = ap.parse_args()

    # Exact online env vars
    audit_dir = Path(args.audit_dir)
    if audit_dir.exists():
        shutil.rmtree(audit_dir, ignore_errors=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    os.environ["CARE_SIM_CLOCK_DEADLINES"] = "true"
    os.environ["CARE_COMPLETION_PRUNE_ENABLED"] = "true"
    os.environ["CARE_TASK_FIRST_RESEARCH"] = "true"
    os.environ["CARE_TASK_POSE_RANKING"] = "true"
    os.environ["CARE_TASK_CORRIDOR"] = "legacy"
    os.environ["CARE_REPAIR_UNKNOWN_SOFT"] = "true"
    os.environ["CARE_VISCDF_AUDIT_LOG"] = "true"
    os.environ["CARE_VISCDF_AUDIT_DIR"] = str(audit_dir)
    os.environ["CARE_AV_RANDOM_VIEW"] = "false"
    os.environ["CARE_AV_ANALYTIC_SCORE"] = "false"
    os.environ["CARE_VISCDF_ONLY_VIEW_SEARCH"] = "false"
    os.environ["CARE_VISIBILITY_BACKEND"] = "r1"

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    sys.path.insert(0, str(args.src_scripts))
    if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
        sys.path.append("/usr/lib/python3/dist-packages")

    # Monkey-patch task_deadlines.task_now to use 1:1 simulated ROS clock
    import task_deadlines
    sim_clock_state = {"start_ros_s": 18.0, "call_t0": time.perf_counter()}

    def sim_ros_now_s() -> float:
        return sim_clock_state["start_ros_s"] + (time.perf_counter() - sim_clock_state["call_t0"])

    def sim_ros_now_ns() -> int:
        return int(sim_ros_now_s() * 1e9)

    task_deadlines.task_now = lambda ros_now=None: sim_ros_now_s() if ros_now is None else ros_now()

    import viscdf_query_audit
    # Patch QueryAudit.stamp to return simulated ROS clock without rospy.init_node
    viscdf_query_audit.QueryAudit.stamp = staticmethod(sim_ros_now_ns)

    from evaluate_direct_vs_projection_ascent import (
        learned_ascent_step,
        learned_projection_step,
        model_value_and_grad_q,
    )
    from r1_visibility_model import HierarchicalUnionView, load_r1_checkpoint
    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    from observation_task_rejoin import task_rejoin_context
    from observation_corridor_cost import (
        BoundedCorridorQuery,
        body_path_probes,
        paired_legacy_corridor_costs,
        snapshot_cost,
    )
    from candidate_replacement_runtime import high_witness_sensor_preference

    device = torch.device(args.device)
    r1_model, r1_ckpt = load_r1_checkpoint(str(CHECKPOINT), device)
    union_model = HierarchicalUnionView(r1_model.full_model).eval()
    # Attach audit logger to union_model if frozen node wraps it; let's check how online node wraps it!
    runtime = PerSensorVisibilityRuntime(
        checkpoint_path=str(CHECKPOINT),
        reference_urdf_path=str(REF_URDF),
        self_filter_urdf_path=str(SELF_URDF),
        device=device,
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
        allow_nominal_proposals=True,
        r1_bundle=(r1_model, r1_ckpt),
    )
    runtime.warmup()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    q_min_t = torch.tensor(DEFAULT_Q_MIN, device=device, dtype=torch.float32)
    q_max_t = torch.tensor(DEFAULT_Q_MAX, device=device, dtype=torch.float32)
    run_stage1 = build_frozen_stage1_runner(
        union_model, q_min_t, q_max_t, device,
        model_value_and_grad_q, learned_projection_step, learned_ascent_step,
    )

    d1_calls, r39_calls = load_368_calls()
    all_calls = d1_calls + r39_calls

    # Count exact model queries identically to online queries_*.jsonl via QueryAudit.sequence!
    qa_obj = getattr(r1_model.full_model, "_query_audit", None)
    assert qa_obj is not None, "Expected CARE_VISCDF_AUDIT_LOG=true to attach _query_audit"

    def cur_query_seq() -> int:
        return int(qa_obj.sequence)

    def execute_pass(calls_list: List[Dict[str, Any]], label: str) -> List[Dict[str, Any]]:
        rows = []
        for c in calls_list:
            pts_np = np.asarray(c["points_xyz"], dtype=np.float64).reshape(-1, 3)
            q_seed_np = np.asarray(c["q_seed"], dtype=np.float64).reshape(7)
            q_start_np = np.asarray(c["q_start"], dtype=np.float64).reshape(7)
            q_task_np = np.asarray(c["q_task"], dtype=np.float64).reshape(7)

            corridor_query = BoundedCorridorQuery(
                make_recorded_snapshot_stub(sim_ros_now_ns, c["unk_frac"]), timeout_s=0.02
            )

            def task_corridor_preview(q, context):
                tic = time.monotonic()
                approach = body_path_probes(runtime, context["q_start"], q)
                rejoin_leg = body_path_probes(runtime, q, context["q_task"])
                points = sorted(set(approach + rejoin_leg))
                resp = corridor_query(_FakeReq(points))
                res = snapshot_cost(resp, points, approach, rejoin_leg, sim_ros_now_ns(), 0.6)
                res["wall_ms"] = 1000.0 * (time.monotonic() - tic)
                return res

            def task_legacy_corridor_pair(candidates, context):
                started = time.monotonic()
                deadline = started + max(0.0, float(context.get("paired_remaining_s", 0.0)))
                def query(points):
                    if time.monotonic() >= deadline:
                        return None
                    return corridor_query(_FakeReq(points))
                costs = paired_legacy_corridor_costs(
                    runtime, candidates, context, query, sim_ros_now_ns, 0.6
                )
                if time.monotonic() > deadline:
                    costs = [dict(status="unavailable", reason="existing_comparison_budget") for _ in candidates]
                for cost in costs:
                    cost["wall_ms"] = 1000.0 * (time.monotonic() - started)
                return costs

            sim_clock_state["start_ros_s"] = float(c["start_ros_s"])
            sim_clock_state["call_t0"] = time.perf_counter()
            n0 = cur_query_seq()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            # Stage 1: exact union projection (same as vbc_deadline_waypoint_rolling_impl.py)
            if c["kind"] == "primary":
                q_zero_np, union_q_vis_np, s1_meta = run_stage1(pts_np, q_seed_np)
            else:
                q_zero_np, union_q_vis_np, s1_meta = q_seed_np.copy(), q_seed_np.copy(), {}
            n_stage1 = cur_query_seq() - n0

            # Stage 2: per-sensor hybrid
            rejoin = task_rejoin_context(q_start_np, q_task_np, V_LIM, A_LIM, dict(topic="replay", stamp_ns=sim_ros_now_ns()))
            rejoin["ros_per_wall_s"] = float(c.get("ros_per_wall_s", 1.0))
            if c.get("completion"):
                rejoin["completion"] = dict(c["completion"])
            rejoin["corridor_evaluator"] = task_corridor_preview
            rejoin["paired_corridor_evaluator"] = task_legacy_corridor_pair
            rejoin["corridor_pair_kind"] = "legacy_common_snapshot"

            opts: Dict[str, Any] = {"task_rejoin": rejoin}
            preferred = high_witness_sensor_preference(pts_np, bool(c.get("high_witness_enabled", False)), 0.85)
            if preferred:
                opts["preferred_sensor_ids"] = preferred
                opts["preference_reason"] = "all_points_above_z_threshold"

            blocked_set = set(c.get("ext_occ_blocked") or [])
            if blocked_set:
                runtime.external_occlusion_check = (
                    lambda _pts, _q, sid, _orig=None, _bs=blocked_set: {"available": True, "blocked": int(sid) in _bs}
                )
            else:
                runtime.external_occlusion_check = None

            hybrid = runtime.generate(pts_np, q_zero_np, branch_seed_row=q_seed_np, **opts)
            runtime.external_occlusion_check = None
            final_q = hybrid["selected_q_vis"] if hybrid.get("accepted") else union_q_vis_np.tolist()
            # Match online rolling_impl line 470: union diagnostic eval on accepted per-sensor branch (+1 selection query)
            if hybrid.get("accepted"):
                with torch.no_grad():
                    _x = torch.tensor(pts_np, device=device, dtype=torch.float32)
                    _qv = torch.tensor(np.asarray(final_q, dtype=np.float32).reshape(1, 7), device=device)
                    _ = union_model(torch.cat([_x, _qv.expand(_x.shape[0], -1)], dim=-1))
            n_total = cur_query_seq() - n0
            n_stage2 = n_total - n_stage1
            # End-of-call selected_pose_measurement audit (excluded from selection query count, included in wall time)
            viscdf_query_audit.selected(
                r1_model.full_model,
                c["call_uid"],
                c["call_uid"],
                final_q,
                pts_np,
                int(hybrid.get("selected_sensor_id", -1)),
                hybrid.get("selected_joint_mask"),
                hybrid.get("selected_filter_receipt"),
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            wall_s = time.perf_counter() - t0

            rows.append({
                "call_uid": c["call_uid"],
                "dataset": c["dataset"],
                "wall_s": round(wall_s, 6),
                "n_fwd_total": n_total,
                "n_fwd_s1": n_stage1,
                "n_fwd_s2": n_stage2,
                "online_n_queries": c.get("online_n_queries"),
                "online_gen_queries": c.get("online_gen_queries"),
                "accepted": bool(hybrid.get("accepted")),
                "selected_sensor_id": int(hybrid.get("selected_sensor_id", -1)),
                "n_branches": len(hybrid.get("attempts") or []),
                "final_q": [float(v) for v in final_q],
                "pruned": bool((hybrid.get("task_rejoin") or {}).get("alternative_pruned")),
            })
        ws = [r["wall_s"] for r in rows]
        print(f"[{label}] n={len(rows)} p50={pct(ws, 50)*1000:.2f}ms p95={pct(ws, 95)*1000:.2f}ms max={max(ws)*1000:.2f}ms", flush=True)
        return rows

    runs = [execute_pass(all_calls, f"run{ri+1}") for ri in range(args.repeats)]

    # Check V1 D1 28-call workload match (run1)
    d1_rows = [r for r in runs[0] if r["dataset"] == "D1"]
    exact_gen_matches = sum(1 for r in d1_rows if r["n_fwd_total"] == r["online_gen_queries"])
    exact_raw_matches = sum(1 for r in d1_rows if r["n_fwd_total"] == r["online_n_queries"])
    near_matches = sum(1 for r in d1_rows if r["online_n_queries"] is not None and abs(r["n_fwd_total"] - r["online_n_queries"]) <= 2)
    print(
        f"V1_WORKLOAD_D1 exact_gen={exact_gen_matches}/28 ({100.0*exact_gen_matches/28:.1f}%) "
        f"exact_raw={exact_raw_matches}/28 ({100.0*exact_raw_matches/28:.1f}%) within_2={near_matches}/28",
        flush=True,
    )
    for r in d1_rows:
        if r["n_fwd_total"] != r["online_gen_queries"] or r["n_fwd_total"] != r["online_n_queries"]:
            print(f"  DIFF {r['call_uid']}: replay={r['n_fwd_total']} (s1={r['n_fwd_s1']},s2={r['n_fwd_s2']}) online_gen={r['online_gen_queries']} online_raw={r['online_n_queries']} br={r['n_branches']} pr={r['pruned']}")

    # Repeat consistency between run1 and run2
    repeat_exact = None
    repeat_max_dq = 0.0
    if len(runs) >= 2:
        eq = 0
        for a, b in zip(runs[0], runs[1]):
            dq = float(np.max(np.abs(np.asarray(a["final_q"]) - np.asarray(b["final_q"]))))
            repeat_max_dq = max(repeat_max_dq, dq)
            if dq <= 1e-12 and a["selected_sensor_id"] == b["selected_sensor_id"]:
                eq += 1
        repeat_exact = round(100.0 * eq / len(runs[0]), 2)
        print(f"V1_REPEAT exact={eq}/{len(runs[0])} ({repeat_exact}%) max_dq={repeat_max_dq:.3e}", flush=True)

    # Optional 6-bucket stage profiling pass (separate from uninstrumented timing!)
    stage_pct = None
    stage_ms = None
    if args.profile:
        import validate_visibility_oracle as vvo
        import observation_corridor_cost as occ
        import per_sensor_visibility_runtime as psvr
        import evaluate_direct_vs_projection_ascent as edpa

        # Track non-overlapping wall time using an active-category stack!
        buckets = {"fwd_bwd": 0.0, "fk": 0.0, "ray_los": 0.0, "corridor": 0.0, "audit_rec": 0.0, "other": 0.0}
        stack: List[Tuple[str, float]] = []

        def enter(cat: str) -> float:
            now = time.perf_counter()
            if stack:
                prev_cat, prev_t = stack[-1]
                buckets[prev_cat] += (now - prev_t)
                stack[-1] = (prev_cat, now)
            stack.append((cat, now))
            return now

        def leave() -> None:
            now = time.perf_counter()
            cat, t0 = stack.pop()
            buckets[cat] += (now - t0)
            if stack:
                prev_cat, _ = stack[-1]
                stack[-1] = (prev_cat, now)

        def wrap(fn, cat: str):
            def _wrapped(*wargs, **wkwargs):
                enter(cat)
                try:
                    return fn(*wargs, **wkwargs)
                finally:
                    leave()
            return _wrapped

        # Patch all 5 categories cleanly
        orig_model_vg = edpa.model_value_and_grad_q
        orig_full_fwd_p = r1_model.full_model.forward
        orig_fk = vvo.fk_transform
        orig_cand_geom = runtime._candidate_geometry
        orig_app_ord = occ.approach_visibility_order
        orig_body_probes = occ.body_path_probes
        orig_snap_cost = occ.snapshot_cost
        orig_audit_rec = viscdf_query_audit.record if hasattr(viscdf_query_audit, "record") else None

        # Wrap all 4 PrivateTailCDF forward methods + branch_value_and_grad + model_value_and_grad_q
        fm = r1_model.full_model
        fm.forward = wrap(fm.forward, "fwd_bwd")
        fm.forward_union = wrap(fm.forward_union, "fwd_bwd")
        fm.forward_sensor = wrap(fm.forward_sensor, "fwd_bwd")
        fm.forward_sensors = wrap(fm.forward_sensors, "fwd_bwd")
        runtime.branch_value_and_grad = wrap(runtime.branch_value_and_grad, "fwd_bwd")
        # Re-bind stage1 with wrapped model_value_and_grad_q
        run_stage1 = build_frozen_stage1_runner(
            union_model, q_min_t, q_max_t, device,
            wrap(orig_model_vg, "fwd_bwd"), learned_projection_step, learned_ascent_step,
        )
        # Wrap FK everywhere it's imported
        w_fk = wrap(orig_fk, "fk")
        vvo.fk_transform = w_fk
        occ.fk_transform = w_fk
        psvr.fk_transform = w_fk
        # Wrap ray/LOS
        runtime._candidate_geometry = wrap(orig_cand_geom, "ray_los")
        w_app = wrap(orig_app_ord, "ray_los")
        occ.approach_visibility_order = w_app
        psvr.approach_visibility_order = w_app
        # Wrap corridor
        w_bp = wrap(orig_body_probes, "corridor")
        w_sc = wrap(orig_snap_cost, "corridor")
        occ.body_path_probes = w_bp
        occ.snapshot_cost = w_sc
        body_path_probes = w_bp  # noqa: F841
        snapshot_cost = w_sc     # noqa: F841
        # Wrap audit logger (QueryAudit.record & QueryAudit.selected)
        if hasattr(viscdf_query_audit, "QueryAudit"):
            if hasattr(viscdf_query_audit.QueryAudit, "record"):
                viscdf_query_audit.QueryAudit.record = wrap(viscdf_query_audit.QueryAudit.record, "audit_rec")
            if hasattr(viscdf_query_audit.QueryAudit, "selected"):
                viscdf_query_audit.QueryAudit.selected = wrap(viscdf_query_audit.QueryAudit.selected, "audit_rec")

        # Profile all 368 calls under 'other' root
        enter("other")
        t_prof0 = time.perf_counter()
        _ = execute_pass(all_calls, "profile")
        t_prof = time.perf_counter() - t_prof0
        leave()

        tot = sum(buckets.values())
        stage_pct = {k: round(100.0 * v / max(1e-9, tot), 1) for k, v in buckets.items()}
        stage_ms = {k: round(1000.0 * v / len(all_calls), 2) for k, v in buckets.items()}
        print(f"STAGE_PCT ({t_prof:.2f}s total): {stage_pct}", flush=True)
        print(f"STAGE_MS_PER_CALL: {stage_ms}", flush=True)

    ws1 = [r["wall_s"] for r in runs[0]]
    ws_d1 = [r["wall_s"] for r in d1_rows]
    ws_r39 = [r["wall_s"] for r in runs[0] if r["dataset"] == "R39"]
    out = {
        "analysis_status": "探索性 (exploratory)",
        "src_scripts": str(args.src_scripts),
        "device": args.device,
        "threads": args.threads,
        "n_calls": len(all_calls),
        "d1_workload_exact_gen": exact_gen_matches,
        "d1_workload_exact_gen_pct": round(100.0 * exact_gen_matches / 28.0, 1),
        "d1_workload_exact_raw": exact_raw_matches,
        "d1_workload_exact_raw_pct": round(100.0 * exact_raw_matches / 28.0, 1),
        "d1_workload_within_2": near_matches,
        "repeat_exact_pct": repeat_exact,
        "repeat_max_dq": repeat_max_dq,
        "all368_p50_ms": round(pct(ws1, 50) * 1000.0, 2),
        "all368_p95_ms": round(pct(ws1, 95) * 1000.0, 2),
        "d1_28_p50_ms": round(pct(ws_d1, 50) * 1000.0, 2),
        "d1_28_p95_ms": round(pct(ws_d1, 95) * 1000.0, 2),
        "r39_340_p50_ms": round(pct(ws_r39, 50) * 1000.0, 2),
        "r39_340_p95_ms": round(pct(ws_r39, 95) * 1000.0, 2),
        "stage_pct": stage_pct,
        "stage_ms_per_call": stage_ms,
        "run1": runs[0],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
    shutil.rmtree(audit_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
