#!/usr/bin/env python3
"""SPD-1 P2 replay worker: replays all 340 (or subset N) F3a' calls under one runtime config.

Strictly read-only on frozen F3a' (22cdd037...) source tree and V1 checkpoint.
Invoked with exact target python binary (ncdf_l4c or viscdf), env vars (OMP/MKL/NVIDIA_TF32_OVERRIDE),
and optional taskset pinning by spd1_p2_benchmark.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

FROZEN_ROOT = Path("/home/zhicheng/Project/CAREPlanner/.runtime_tmp/viscdf_round38/F3a_prime/tree/src")
FROZEN_SCRIPTS = FROZEN_ROOT / "care_visibility_cdf" / "scripts"
CHECKPOINT = Path("/home/zhicheng/Project/CAREPlanner/src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt")
REF_URDF = FROZEN_ROOT / "arm_description" / "urdf" / "Arm.urdf"
SELF_URDF = FROZEN_ROOT / "arm_description" / "urdf" / "Arm_with_self_filter_collision.urdf"

sys.path.insert(0, str(FROZEN_SCRIPTS))
if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
    sys.path.append("/usr/lib/python3/dist-packages")

os.environ["CARE_VISCDF_AUDIT_LOG"] = "false"
os.environ["CARE_AV_RANDOM_VIEW"] = "false"
os.environ["CARE_AV_ANALYTIC_SCORE"] = "false"
os.environ["CARE_VISCDF_ONLY_VIEW_SEARCH"] = "false"

from evaluate_direct_vs_projection_ascent import (  # noqa: E402
    learned_ascent_step,
    learned_projection_step,
    model_value_and_grad_q,
)
from r1_visibility_model import HierarchicalUnionView, load_r1_checkpoint  # noqa: E402
from per_sensor_visibility_runtime import PerSensorVisibilityRuntime  # noqa: E402
from observation_task_rejoin import task_rejoin_context  # noqa: E402
from candidate_replacement_runtime import high_witness_sensor_preference  # noqa: E402

DEFAULT_Q_MIN = [-3.14, -2.30, -3.14, -2.65, -3.14, -3.14, -1.20]
DEFAULT_Q_MAX = [3.14, 2.30, 3.14, 2.65, 3.14, 3.14, 1.20]
DEFAULT_VEL_LIMITS = [1.5, 1.5, 1.5, 1.5, 2.0, 2.0, 2.0]
DEFAULT_ACC_LIMITS = [3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0]


def clamp_q(q: torch.Tensor, q_min: torch.Tensor, q_max: torch.Tensor) -> torch.Tensor:
    return torch.maximum(torch.minimum(q, q_max[None, :]), q_min[None, :]).detach()


def run_union_stage(
    union_model: HierarchicalUnionView,
    points_np: np.ndarray,
    q_seed_np: np.ndarray,
    q_min: torch.Tensor,
    q_max: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    x = torch.tensor(points_np, device=device, dtype=torch.float32)
    q0 = clamp_q(torch.tensor(q_seed_np.reshape(1, 7), device=device, dtype=torch.float32), q_min, q_max)
    q = q0.clone()

    @torch.no_grad()
    def eval_vals(q_in: torch.Tensor) -> np.ndarray:
        qq = q_in.expand(x.shape[0], 7)
        return union_model(torch.cat([x, qq], dim=-1)).detach().cpu().numpy().reshape(-1)

    f_t, _ = model_value_and_grad_q(x, q, union_model)[:2]
    f_current = float(f_t[0].item())
    best_q = q.clone()
    best_f = f_current
    q_zero = None

    if f_current >= 0.0 or abs(f_current) <= 0.03:
        q_zero = q.clone()

    for _ in range(10):
        if q_zero is not None:
            break
        f_tensor, grad_tensor, _ = model_value_and_grad_q(x, q, union_model)
        q_next, _ = learned_projection_step(
            q=q, f=f_tensor, grad=grad_tensor, damping=0.5, max_step_norm=0.25, eps=1e-8
        )
        q_next = clamp_q(q_next, q_min, q_max)
        f_next_t, _, _ = model_value_and_grad_q(x, q_next, union_model)
        f_next = float(f_next_t[0].item())
        if f_next > best_f:
            best_f = f_next
            best_q = q_next.clone()
        if f_current * f_next <= 0.0 and f_current != f_next:
            qa, fa = q.clone(), f_current
            qb, fb = q_next.clone(), f_next
            q_mid = 0.5 * (qa + qb)
            for _ in range(12):
                q_mid = clamp_q(0.5 * (qa + qb), q_min, q_max)
                fm = float(np.min(eval_vals(q_mid)))
                if abs(fm) <= 0.002:
                    break
                if fa * fm <= 0.0:
                    qb, fb = q_mid, fm
                else:
                    qa, fa = q_mid, fm
            q_zero = q_mid.detach()
            break
        if abs(f_next) <= 0.03:
            q_zero = q_next.detach()
            break
        q = q_next.detach()
        f_current = f_next

    if q_zero is not None:
        q_vis = q_zero.clone()
        _, g_t, _ = model_value_and_grad_q(x, q_vis, union_model)
        q_next, _ = learned_ascent_step(q=q_vis, grad=g_t, step_size=0.05, max_step_norm=0.25, eps=1e-8)
        q_vis = clamp_q(q_next, q_min, q_max)
        model_value_and_grad_q(x, q_vis, union_model)
    else:
        q_vis = best_q.clone()
        best_sh_f = best_f
        for _ in range(8):
            _, g_t, _ = model_value_and_grad_q(x, q_vis, union_model)
            q_next, _ = learned_ascent_step(q=q_vis, grad=g_t, step_size=0.05, max_step_norm=0.25, eps=1e-8)
            q_next = clamp_q(q_next, q_min, q_max)
            fn_t, _, _ = model_value_and_grad_q(x, q_next, union_model)
            fn = float(fn_t[0].item())
            q_vis = q_next
            if fn > best_sh_f:
                best_sh_f = fn
        q_zero = best_q.clone()

    eval_vals(q0)
    eval_vals(q_vis)
    return q_zero[0].detach().cpu().numpy().astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls-json", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--config-name", required=True)
    ap.add_argument("--device", required=True, choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="0 = all calls; >0 = take stratified subset of size limit")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    device = torch.device(args.device)
    r1_model, r1_ckpt = load_r1_checkpoint(str(CHECKPOINT), device)
    union_model = HierarchicalUnionView(r1_model.full_model).eval()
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
        allow_nominal_proposals=False,
        r1_bundle=(r1_model, r1_ckpt),
    )
    runtime.warmup()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    q_min_t = torch.tensor(DEFAULT_Q_MIN, device=device, dtype=torch.float32)
    q_max_t = torch.tensor(DEFAULT_Q_MAX, device=device, dtype=torch.float32)

    data = json.loads(Path(args.calls_json).read_text())
    calls: List[Dict[str, Any]] = data["calls"]
    if args.limit > 0 and args.limit < len(calls):
        # Deterministic evenly spaced indices sorted by online_wall_s (covers p50..p95..max)
        order = sorted(range(len(calls)), key=lambda i: calls[i]["online_wall_s"])
        pick = [order[int(round(k * (len(order) - 1) / (args.limit - 1)))] for k in range(args.limit)]
        calls = [calls[i] for i in pick]

    results = []
    t_batch0 = time.perf_counter()
    for c in calls:
        points_np = np.asarray(c["points_xyz"], dtype=np.float64).reshape(-1, 3)
        q_seed_np = np.asarray(c["q_seed"], dtype=np.float64).reshape(7)
        q_task = c["q_task"]

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        if c["kind"] == "primary":
            q_zero_np = run_union_stage(union_model, points_np, q_seed_np, q_min_t, q_max_t, device)
        else:
            q_zero_np = q_seed_np.copy()

        options: Dict[str, Any] = {
            "task_rejoin": task_rejoin_context(
                q_seed_np, q_task, DEFAULT_VEL_LIMITS, DEFAULT_ACC_LIMITS,
                dict(topic="offline_replay", stamp_ns=0),
            )
        }
        preferred = high_witness_sensor_preference(points_np, True, 0.85)
        if preferred:
            options["preferred_sensor_ids"] = preferred
            options["preference_reason"] = "all_points_above_z_threshold"

        hybrid = runtime.generate(points_np, q_zero_np, branch_seed_row=q_seed_np, **options)

        final_union_min = math.nan
        if hybrid.get("accepted"):
            x_t = torch.tensor(points_np, device=device, dtype=torch.float32)
            qv_t = torch.tensor(np.asarray(hybrid["selected_q_vis"], dtype=np.float32).reshape(1, 7), device=device)
            with torch.no_grad():
                vals = union_model(torch.cat([x_t, qv_t.expand(x_t.shape[0], 7)], dim=-1)).detach().cpu().numpy().reshape(-1)
                final_union_min = float(np.min(vals))

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_s = time.perf_counter() - t0

        attempts = hybrid.get("attempts", [])
        first_acc = next((a for a in attempts if a["geometry"]["accepted"]), None)
        branches = [
            {
                "sensor_id": int(a["sensor_id"]),
                "q_candidate": [float(v) for v in a["q_candidate"]],
                "final_score": float(a["final_score"]),
                "accepted": bool(a["geometry"]["accepted"]),
                "reject_reason": str(a["geometry"]["reject_reason"]),
                "min_conservative_g": float(a["geometry"]["min_conservative_g"]),
            }
            for a in attempts
        ]
        sel_attempt = None
        if hybrid.get("accepted"):
            sel_sid = int(hybrid["selected_sensor_id"])
            sel_attempt = next((a for a in attempts if int(a["sensor_id"]) == sel_sid), None)

        results.append({
            "global_idx": c["global_idx"],
            "tag": c["tag"],
            "scene": c["scene"],
            "kind": c["kind"],
            "wall_s": round(wall_s, 6),
            "accepted": bool(hybrid.get("accepted")),
            "selected_sensor_id": int(hybrid.get("selected_sensor_id", -1)),
            "selected_q_vis": [float(v) for v in hybrid["selected_q_vis"]] if hybrid.get("selected_q_vis") is not None else None,
            "selected_final_score": float(sel_attempt["final_score"]) if sel_attempt else None,
            "final_union_min": final_union_min if math.isfinite(final_union_min) else None,
            "first_acc_sensor_id": int(first_acc["sensor_id"]) if first_acc else -1,
            "first_acc_q_vis": [float(v) for v in first_acc["q_candidate"]] if first_acc else None,
            "first_acc_score": float(first_acc["final_score"]) if first_acc else None,
            "branches": branches,
        })

    total_wall = time.perf_counter() - t_batch0
    walls = sorted(r["wall_s"] for r in results)
    def pct(p):
        k = (len(walls) - 1) * (p / 100.0)
        f, ce = math.floor(k), math.ceil(k)
        return walls[int(k)] if f == ce else walls[f] * (ce - k) + walls[ce] * (k - f)

    out_obj = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory)",
        "config_name": args.config_name,
        "python": sys.executable,
        "torch": torch.__version__,
        "device": args.device,
        "torch_num_threads": torch.get_num_threads(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "n_calls": len(results),
        "total_wall_s": round(total_wall, 3),
        "wall_p50_s": round(pct(50), 4),
        "wall_p95_s": round(pct(95), 4),
        "wall_max_s": round(max(walls), 4),
        "wall_mean_s": round(statistics.mean(walls), 4),
        "rows": results,
    }
    Path(args.out_json).write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"[{args.config_name}] n={len(results)} total={total_wall:.2f}s | p50={out_obj['wall_p50_s']:.4f}s p95={out_obj['wall_p95_s']:.4f}s max={out_obj['wall_max_s']:.4f}s")


if __name__ == "__main__":
    main()
