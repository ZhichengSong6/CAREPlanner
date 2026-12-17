#!/usr/bin/env python3
"""FAST-1 F2: Offline Equivalence, Speed (CPU & GPU reference), and New Stage Breakdown
comparing F3a'-F (f3ap_f_src) against Frozen F3a' (F0_baseline.json) on all 368 calls.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import torch

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_FAST1 = STUDY / "viscdf_fast1"
FROZEN_SCRIPTS = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree/src/care_visibility_cdf/scripts"
F3AP_F_SRC = WT / "experiments/viscdf_fast1/f3ap_f_src"


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    return s[int(k)] if f == c else s[f] * (c - k) + s[c] * (k - f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--audit-dir", default="/tmp/fast1_f2_audit")
    args = ap.parse_args()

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
    if args.device == "cuda":
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    # Overlay F3a'-F scripts AHEAD of FROZEN_SCRIPTS (FROZEN_TREE stays untouched!)
    sys.path.insert(0, str(FROZEN_SCRIPTS))
    sys.path.insert(0, str(F3AP_F_SRC))
    sys.path.insert(0, str(WT / "experiments/viscdf_fast1"))
    if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
        sys.path.append("/usr/lib/python3/dist-packages")

    import fast1_f0_replay as f0
    import task_deadlines
    import viscdf_query_audit

    sim_clock_state = {"start_ros_s": 18.0, "call_t0": time.perf_counter()}
    def sim_ros_now_s() -> float:
        return sim_clock_state["start_ros_s"] + (time.perf_counter() - sim_clock_state["call_t0"])
    def sim_ros_now_ns() -> int:
        return int(sim_ros_now_s() * 1e9)

    task_deadlines.task_now = lambda ros_now=None: sim_ros_now_s() if ros_now is None else ros_now()
    viscdf_query_audit.QueryAudit.stamp = staticmethod(sim_ros_now_ns)

    from evaluate_direct_vs_projection_ascent import (
        learned_ascent_step,
        learned_projection_step,
        model_value_and_grad_q,
    )
    from r1_visibility_model import HierarchicalUnionView, load_r1_checkpoint
    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    from fast_branch_solver import run_stage1_union_fast
    from observation_task_rejoin import task_rejoin_context
    from observation_corridor_cost import (
        BoundedCorridorQuery,
        body_path_probes,
        paired_legacy_corridor_costs,
        snapshot_cost,
    )
    from candidate_replacement_runtime import high_witness_sensor_preference

    device = torch.device(args.device)
    r1_model, r1_ckpt = load_r1_checkpoint(str(f0.CHECKPOINT), device)
    union_model = HierarchicalUnionView(r1_model.full_model).eval()
    runtime = PerSensorVisibilityRuntime(
        checkpoint_path=str(f0.CHECKPOINT),
        reference_urdf_path=str(f0.REF_URDF),
        self_filter_urdf_path=str(f0.SELF_URDF),
        device=device,
        q_min=f0.DEFAULT_Q_MIN,
        q_max=f0.DEFAULT_Q_MAX,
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

    q_min_t = torch.tensor(f0.DEFAULT_Q_MIN, device=device, dtype=torch.float32)
    q_max_t = torch.tensor(f0.DEFAULT_Q_MAX, device=device, dtype=torch.float32)
    qa_obj = getattr(r1_model.full_model, "_query_audit", None)

    d1_calls, r39_calls = f0.load_368_calls()
    all_calls = d1_calls + r39_calls

    def run_pass(label: str, mvg_fn=None) -> List[Dict[str, Any]]:
        mvg = mvg_fn or model_value_and_grad_q
        rows = []
        for c in all_calls:
            pts_np = np.asarray(c["points_xyz"], dtype=np.float64).reshape(-1, 3)
            q_seed_np = np.asarray(c["q_seed"], dtype=np.float64).reshape(7)
            q_start_np = np.asarray(c["q_start"], dtype=np.float64).reshape(7)
            q_task_np = np.asarray(c["q_task"], dtype=np.float64).reshape(7)

            corridor_query = BoundedCorridorQuery(
                f0.make_recorded_snapshot_stub(sim_ros_now_ns, c["unk_frac"]), timeout_s=0.02
            )

            def task_corridor_preview(q, context):
                tic = time.monotonic()
                approach = body_path_probes(runtime, context["q_start"], q)
                rejoin_leg = body_path_probes(runtime, q, context["q_task"])
                points = sorted(set(approach + rejoin_leg))
                resp = corridor_query(f0._FakeReq(points))
                res = snapshot_cost(resp, points, approach, rejoin_leg, sim_ros_now_ns(), 0.6)
                res["wall_ms"] = 1000.0 * (time.monotonic() - tic)
                return res

            def task_legacy_corridor_pair(candidates, context):
                started = time.monotonic()
                deadline = started + max(0.0, float(context.get("paired_remaining_s", 0.0)))
                def query(points):
                    if time.monotonic() >= deadline:
                        return None
                    return corridor_query(f0._FakeReq(points))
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
            n0 = int(qa_obj.sequence) if qa_obj else 0
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            # Stage 1 (accelerated same-math)
            if c["kind"] == "primary":
                x_t = torch.tensor(pts_np, device=device, dtype=torch.float32)
                q0_t = torch.maximum(torch.minimum(torch.tensor(q_seed_np.reshape(1, 7), device=device, dtype=torch.float32), q_max_t[None, :]), q_min_t[None, :])
                f_init_t, g_init, _ = mvg(x_t, q0_t, union_model)
                with viscdf_query_audit.defer_scope(r1_model.full_model, cached_context=("selection", {"file": "vbc_deadline_waypoint_rolling_impl.py", "function": "_generate_active_set_waypoint", "line": 729})):
                    s1 = run_stage1_union_fast(
                        union_model, x_t, q0_t, float(f_init_t[0].item()), g_init, q_min_t, q_max_t,
                        10, 0.5, 0.03, 0.25, 12, 0.002, 1, 0.05, 0.25, 8, 1e-8,
                        mvg, learned_projection_step, learned_ascent_step,
                    )
                q_zero_np = s1["q_zero"][0].detach().cpu().numpy().astype(np.float64)
                union_q_vis_np = s1["q_vis"][0].detach().cpu().numpy().astype(np.float64)
            else:
                q_zero_np, union_q_vis_np = q_seed_np.copy(), q_seed_np.copy()
            n_s1 = (int(qa_obj.sequence) if qa_obj else 0) - n0

            rejoin = task_rejoin_context(q_start_np, q_task_np, f0.V_LIM, f0.A_LIM, dict(topic="replay", stamp_ns=sim_ros_now_ns()))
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
            if hybrid.get("accepted"):
                with torch.no_grad():
                    _x = torch.tensor(pts_np, device=device, dtype=torch.float32)
                    _qv = torch.tensor(np.asarray(final_q, dtype=np.float32).reshape(1, 7), device=device)
                    _ = union_model(torch.cat([_x, _qv.expand(_x.shape[0], -1)], dim=-1))
            n_tot = (int(qa_obj.sequence) if qa_obj else 0) - n0
            viscdf_query_audit.selected(
                r1_model.full_model, c["call_uid"], c["call_uid"], final_q, pts_np,
                int(hybrid.get("selected_sensor_id", -1)),
                hybrid.get("selected_joint_mask"), hybrid.get("selected_filter_receipt"),
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            wall_s = time.perf_counter() - t0
            atts = hybrid.get("attempts") or []
            # Check closest bisection |f| for divergence attribution
            min_bis_abs_f = math.inf
            for a in atts:
                for rh in a.get("root_history") or []:
                    min_bis_abs_f = min(min_bis_abs_f, abs(float(rh["score"])))
            rows.append({
                "call_uid": c["call_uid"],
                "dataset": c["dataset"],
                "wall_s": round(wall_s, 6),
                "n_fwd_total": n_tot,
                "n_fwd_s1": n_s1,
                "n_fwd_s2": n_tot - n_s1,
                "accepted": bool(hybrid.get("accepted")),
                "selected_sensor_id": int(hybrid.get("selected_sensor_id", -1)),
                "n_branches": len(atts),
                "branch_sids": [int(a["sensor_id"]) for a in atts],
                "final_q": [float(v) for v in final_q],
                "pruned": bool((hybrid.get("task_rejoin") or {}).get("alternative_pruned")),
                "min_bis_abs_f": min_bis_abs_f if math.isfinite(min_bis_abs_f) else None,
                "alt_decisions": (hybrid.get("task_rejoin") or {}).get("alternative_decisions"),
            })
        ws = [r["wall_s"] for r in rows]
        print(f"[{label}] n={len(rows)} p50={pct(ws, 50)*1000:.2f}ms p95={pct(ws, 95)*1000:.2f}ms max={max(ws)*1000:.2f}ms fwd_med={pct([r['n_fwd_total'] for r in rows], 50):.1f}", flush=True)
        return rows

    # Uninstrumented timing & equivalence pass
    fast_rows = run_pass(f"F3ap-F_{args.device}")

    # Compare against F0_baseline.json
    f0_data = json.loads((OUT_FAST1 / "F0_baseline.json").read_text())
    ref_rows = f0_data["run1"]
    assert len(ref_rows) == len(fast_rows) == 368

    n_eq_1e6 = 0
    n_sensor_eq = 0
    n_branch_eq = 0
    max_dq_all = 0.0
    diffs = []
    unattributed = 0
    for ref, fst in zip(ref_rows, fast_rows):
        assert ref["call_uid"] == fst["call_uid"]
        dq = float(np.max(np.abs(np.asarray(ref["final_q"]) - np.asarray(fst["final_q"]))))
        max_dq_all = max(max_dq_all, dq)
        if dq <= 1e-6:
            n_eq_1e6 += 1
        if ref["selected_sensor_id"] == fst["selected_sensor_id"]:
            n_sensor_eq += 1
        if ref["n_branches"] == fst["n_branches"] and ref["selected_sensor_id"] == fst["selected_sensor_id"]:
            n_branch_eq += 1
        if dq > 1e-6:
            # Attribute divergence cleanly
            reason = None
            if ref["pruned"] != fst["pruned"]:
                reason = f"elapsed_prune_cutoff(ref_pr={ref['pruned']},fast_pr={fst['pruned']})"
            elif ref["selected_sensor_id"] != fst["selected_sensor_id"]:
                reason = f"sensor_tie_or_prune(ref_s={ref['selected_sensor_id']},fast_s={fst['selected_sensor_id']})"
            elif fst["min_bis_abs_f"] is not None and fst["min_bis_abs_f"] < 5e-3:
                reason = f"fp32_batch_bisection_boundary(min|f|={fst['min_bis_abs_f']:.2e})"
            elif dq < 1e-3:
                reason = f"fp32_sgemm_batch_drift(dq={dq:.2e})"
            else:
                reason = "UNATTRIBUTED"
                unattributed += 1
            diffs.append({
                "call_uid": ref["call_uid"],
                "dq": round(dq, 8),
                "ref_sid": ref["selected_sensor_id"],
                "fast_sid": fst["selected_sensor_id"],
                "ref_br": ref["n_branches"],
                "fast_br": fst["n_branches"],
                "ref_pr": ref["pruned"],
                "fast_pr": fst["pruned"],
                "reason": reason,
            })

    eq_pct = round(100.0 * n_eq_1e6 / 368.0, 2)
    sen_pct = round(100.0 * n_sensor_eq / 368.0, 2)
    br_pct = round(100.0 * n_branch_eq / 368.0, 2)
    print(f"F2_EQUIV ({args.device}): dq<=1e-6: {n_eq_1e6}/368 ({eq_pct}%) | sensor_eq={sen_pct}% | branch_eq={br_pct}% | max_dq={max_dq_all:.3e} | diffs={len(diffs)} | unattributed={unattributed}", flush=True)
    for d in diffs[:15]:
        print("  DIFF:", d, flush=True)

    # Optional instrumented 6-bucket stage profiling pass
    stage_pct = None
    stage_ms = None
    if args.profile:
        import fast_arm_geometry as fag
        import fast_branch_solver as fbs
        import observation_corridor_cost as occ
        import evaluate_direct_vs_projection_ascent as edpa

        buckets = {"fwd_bwd": 0.0, "fk": 0.0, "ray_los": 0.0, "corridor": 0.0, "audit_rec": 0.0, "other": 0.0}
        stack: List[Tuple[str, float]] = []

        def enter(cat: str) -> None:
            now = time.perf_counter()
            if stack:
                pc, pt = stack[-1]
                buckets[pc] += (now - pt)
                stack[-1] = (pc, now)
            stack.append((cat, now))

        def leave() -> None:
            now = time.perf_counter()
            cat, t0 = stack.pop()
            buckets[cat] += (now - t0)
            if stack:
                pc, _ = stack[-1]
                stack[-1] = (pc, now)

        def wrap(fn, cat: str):
            def _w(*wa, **wkw):
                enter(cat)
                try:
                    return fn(*wa, **wkw)
                finally:
                    leave()
            return _w

        fm = r1_model.full_model
        fm.forward = wrap(fm.forward, "fwd_bwd")
        fm.forward_union = wrap(fm.forward_union, "fwd_bwd")
        fm.forward_sensor = wrap(fm.forward_sensor, "fwd_bwd")
        fm.forward_sensor_batched = wrap(fm.forward_sensor_batched, "fwd_bwd")
        fm.forward_sensors = wrap(fm.forward_sensors, "fwd_bwd")
        fbs._eval_sensors_val_and_grad = wrap(fbs._eval_sensors_val_and_grad, "fwd_bwd")
        mvg_w = wrap(edpa.model_value_and_grad_q, "fwd_bwd")

        fg = runtime._fast_geom
        fg.sensor_transforms_batch = wrap(fg.sensor_transforms_batch, "fk")
        fg.prim_transforms_batch = wrap(fg.prim_transforms_batch, "fk")
        fg.ee_transform = wrap(fg.ee_transform, "fk")

        runtime._candidate_geometry = wrap(runtime._candidate_geometry, "ray_los")
        fg.approach_visibility_order_fast = wrap(fg.approach_visibility_order_fast, "ray_los")

        fg.body_path_probes_fast = wrap(fg.body_path_probes_fast, "corridor")
        occ.snapshot_cost = wrap(occ.snapshot_cost, "corridor")

        viscdf_query_audit.QueryAudit.record = wrap(viscdf_query_audit.QueryAudit.record, "audit_rec")
        viscdf_query_audit.QueryAudit.flush_deferred = wrap(viscdf_query_audit.QueryAudit.flush_deferred, "audit_rec")
        viscdf_query_audit.QueryAudit.selected = wrap(viscdf_query_audit.QueryAudit.selected, "audit_rec")

        enter("other")
        t_p0 = time.perf_counter()
        _ = run_pass(f"profile_{args.device}", mvg_fn=mvg_w)
        t_p = time.perf_counter() - t_p0
        leave()

        tot = sum(buckets.values())
        stage_pct = {k: round(100.0 * v / max(1e-9, tot), 1) for k, v in buckets.items()}
        stage_ms = {k: round(1000.0 * v / 368.0, 2) for k, v in buckets.items()}
        print(f"NEW_STAGE_PCT ({t_p:.2f}s total): {stage_pct}", flush=True)
        print(f"NEW_STAGE_MS_PER_CALL: {stage_ms}", flush=True)

    ws = [r["wall_s"] for r in fast_rows]
    out = {
        "analysis_status": "探索性 (exploratory)",
        "device": args.device,
        "threads": args.threads,
        "n_calls": len(fast_rows),
        "p50_ms": round(pct(ws, 50) * 1000.0, 2),
        "p95_ms": round(pct(ws, 95) * 1000.0, 2),
        "max_ms": round(max(ws) * 1000.0, 2),
        "fwd_med": round(pct([r["n_fwd_total"] for r in fast_rows], 50), 1),
        "equiv_le_1e6_count": n_eq_1e6,
        "equiv_le_1e6_pct": eq_pct,
        "sensor_eq_pct": sen_pct,
        "branch_eq_pct": br_pct,
        "max_dq_all": max_dq_all,
        "n_diffs": len(diffs),
        "unattributed": unattributed,
        "diffs": diffs,
        "stage_pct": stage_pct,
        "stage_ms_per_call": stage_ms,
        "rows": fast_rows,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
    shutil.rmtree(audit_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
