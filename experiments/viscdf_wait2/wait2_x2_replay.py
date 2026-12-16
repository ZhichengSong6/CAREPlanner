#!/usr/bin/env python3
"""WAIT-2 X2 offline replay profiler (post_unblinding_exploratory / 揭盲后探索性).

Strictly read-only on frozen F3a' source tree (22cdd037...) and Round 39 records.
Imports frozen PerSensorVisibilityRuntime & R1 model directly without Gazebo,
wrapping methods externally in this script for fine-grained wall-clock breakdown.
Run with: /home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python experiments/viscdf_wait2/wait2_x2_replay.py
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

FROZEN_ROOT = Path("/home/zhicheng/Project/CAREPlanner/.runtime_tmp/viscdf_round38/F3a_prime/tree/src")
FROZEN_SCRIPTS = FROZEN_ROOT / "care_visibility_cdf" / "scripts"
CHECKPOINT = Path("/home/zhicheng/Project/CAREPlanner/src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt")
REF_URDF = FROZEN_ROOT / "arm_description" / "urdf" / "Arm.urdf"
SELF_URDF = FROZEN_ROOT / "arm_description" / "urdf" / "Arm_with_self_filter_collision.urdf"

STUDY = Path("/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
OUT_DIR = STUDY / "viscdf_wait2"
SELECTED_20_PATH = OUT_DIR / "x2_selected_20_calls.json"
FROZEN_GOALS_PATH = STUDY / "viscdf_round41" / "P0" / "test_29_start_goal_frozen.json"

# Ensure frozen scripts and ROS pure-python packages (for urdf_parser_py if needed) are importable
sys.path.insert(0, str(FROZEN_SCRIPTS))
if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
    sys.path.append("/usr/lib/python3/dist-packages")

# Guarantee audit logging is disabled during read-only offline replay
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
# Native joint velocity/accel limits from arm MPC config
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
    timers: Dict[str, Any],
) -> Tuple[np.ndarray, int]:
    """Exact mirror of RollingVbcDeadlineWaypointNode._generate_active_set_waypoint lines 696-829."""
    projection_iters = 10
    projection_damping = 0.5
    projection_epsilon_f = 0.03
    projection_max_step_norm = 0.25
    root_refine_iters = 12
    root_tolerance_f = 0.002
    ascent_steps = 1
    ascent_step_size = 0.05
    ascent_max_step_norm = 0.25
    shared_fallback_ascent_steps = 8
    math_eps = 1e-8

    t_conv0 = time.perf_counter()
    x = torch.tensor(points_np, device=device, dtype=torch.float32)
    q0 = clamp_q(torch.tensor(q_seed_np.reshape(1, 7), device=device, dtype=torch.float32), q_min, q_max)
    q = q0.clone()
    timers["conv_s"] += time.perf_counter() - t_conv0

    def eval_val_grad(q_in: torch.Tensor):
        t0 = time.perf_counter()
        f_t, g_t, _ = model_value_and_grad_q(x, q_in, union_model)
        timers["nn_union_s"] += time.perf_counter() - t0
        timers["nn_union_calls"] += 1
        return f_t, g_t

    @torch.no_grad()
    def eval_vals(q_in: torch.Tensor) -> np.ndarray:
        t0 = time.perf_counter()
        qq = q_in.expand(x.shape[0], 7)
        vals = union_model(torch.cat([x, qq], dim=-1)).detach().cpu().numpy().reshape(-1)
        timers["nn_union_s"] += time.perf_counter() - t0
        timers["nn_union_calls"] += 1
        return vals

    f_t, g_t = eval_val_grad(q)
    f_current = float(f_t[0].item())
    best_q = q.clone()
    best_f = f_current
    q_zero = None
    union_iters = 0

    if f_current >= 0.0 or abs(f_current) <= projection_epsilon_f:
        q_zero = q.clone()

    for it in range(1, projection_iters + 1):
        if q_zero is not None:
            break
        union_iters += 1
        f_tensor, grad_tensor = eval_val_grad(q)
        q_next, _ = learned_projection_step(
            q=q, f=f_tensor, grad=grad_tensor,
            damping=projection_damping, max_step_norm=projection_max_step_norm, eps=math_eps,
        )
        q_next = clamp_q(q_next, q_min, q_max)
        f_next_t, _ = eval_val_grad(q_next)
        f_next = float(f_next_t[0].item())
        if f_next > best_f:
            best_f = f_next
            best_q = q_next.clone()
        if f_current * f_next <= 0.0 and f_current != f_next:
            # bisection
            qa, fa = q.clone(), f_current
            qb, fb = q_next.clone(), f_next
            q_mid = 0.5 * (qa + qb)
            for _ in range(root_refine_iters):
                q_mid = clamp_q(0.5 * (qa + qb), q_min, q_max)
                fm = float(np.min(eval_vals(q_mid)))
                if abs(fm) <= root_tolerance_f:
                    break
                if fa * fm <= 0.0:
                    qb, fb = q_mid, fm
                else:
                    qa, fa = q_mid, fm
            q_zero = q_mid.detach()
            break
        if abs(f_next) <= projection_epsilon_f:
            q_zero = q_next.detach()
            break
        q = q_next.detach()
        f_current = f_next

    if q_zero is not None:
        q_vis = q_zero.clone()
        for _ in range(ascent_steps):
            _, g_t = eval_val_grad(q_vis)
            q_next, _ = learned_ascent_step(
                q=q_vis, grad=g_t, step_size=ascent_step_size,
                max_step_norm=ascent_max_step_norm, eps=math_eps,
            )
            q_vis = clamp_q(q_next, q_min, q_max)
            eval_val_grad(q_vis)
    else:
        q_vis = best_q.clone()
        best_sh_f = best_f
        for _ in range(shared_fallback_ascent_steps):
            _, g_t = eval_val_grad(q_vis)
            q_next, _ = learned_ascent_step(
                q=q_vis, grad=g_t, step_size=ascent_step_size,
                max_step_norm=ascent_max_step_norm, eps=math_eps,
            )
            q_next = clamp_q(q_next, q_min, q_max)
            fn_t, _ = eval_val_grad(q_next)
            fn = float(fn_t[0].item())
            q_vis = q_next
            if fn > best_sh_f:
                best_sh_f = fn
        q_zero = best_q.clone()

    eval_vals(q0)
    eval_vals(q_vis)
    return q_zero[0].detach().cpu().numpy().astype(np.float64), union_iters


def replay_batch(
    calls: List[Dict[str, Any]],
    goals_by_scene: Dict[int, List[float]],
    num_threads: int,
    enable_task_rejoin: bool,
    label: str,
) -> Dict[str, Any]:
    torch.set_num_threads(num_threads)
    device = torch.device("cpu")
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

    # Warmup identical to online node
    runtime.warmup()
    q_min_t = torch.tensor(DEFAULT_Q_MIN, device=device, dtype=torch.float32)
    q_max_t = torch.tensor(DEFAULT_Q_MAX, device=device, dtype=torch.float32)

    # External timing wrappers (non-invasive monkey patch on this runtime instance only)
    active_timers: Dict[str, Any] = {}
    orig_head_values = runtime._head_values
    orig_bvg = runtime.branch_value_and_grad
    orig_cand_geom = runtime._candidate_geometry
    orig_app_geom = runtime._approach_order_geometry

    def wrap_head_values(points, q):
        t0 = time.perf_counter()
        out = orig_head_values(points, q)
        if active_timers:
            active_timers["nn_branch_s"] += time.perf_counter() - t0
            active_timers["nn_branch_calls"] += 1
        return out

    def wrap_bvg(points, q, sensor_id):
        t0 = time.perf_counter()
        out = orig_bvg(points, q, sensor_id)
        if active_timers:
            active_timers["nn_branch_s"] += time.perf_counter() - t0
            active_timers["nn_branch_calls"] += 1
        return out

    def wrap_cand_geom(points_xyz, q_row, sensor_id, minimum_conservative_g=None):
        t0 = time.perf_counter()
        out = orig_cand_geom(points_xyz, q_row, sensor_id, minimum_conservative_g=minimum_conservative_g)
        if active_timers:
            active_timers["verify_cand_s"] += time.perf_counter() - t0
            active_timers["verify_cand_calls"] += 1
        return out

    def wrap_app_geom(points_xyz, q_row, sensor_id):
        t0 = time.perf_counter()
        out = orig_app_geom(points_xyz, q_row, sensor_id)
        if active_timers:
            active_timers["verify_approach_s"] += time.perf_counter() - t0
            active_timers["verify_approach_calls"] += 1
        return out

    runtime._head_values = wrap_head_values
    runtime.branch_value_and_grad = wrap_bvg
    runtime._candidate_geometry = wrap_cand_geom
    runtime._approach_order_geometry = wrap_app_geom

    rows = []
    for i, c in enumerate(calls):
        points_np = np.asarray(c["points_xyz"], dtype=np.float64).reshape(-1, 3)
        q_seed_np = np.asarray(c["q_seed"], dtype=np.float64).reshape(7)
        q_task = goals_by_scene.get(int(c["scene"]))

        active_timers.clear()
        active_timers.update({
            "nn_union_s": 0.0,
            "nn_union_calls": 0,
            "nn_branch_s": 0.0,
            "nn_branch_calls": 0,
            "verify_cand_s": 0.0,
            "verify_cand_calls": 0,
            "verify_approach_s": 0.0,
            "verify_approach_calls": 0,
            "conv_s": 0.0,
        })

        t_all0 = time.perf_counter()
        q_zero_np, union_iters = run_union_stage(
            union_model, points_np, q_seed_np, q_min_t, q_max_t, device, active_timers
        )

        options: Dict[str, Any] = {}
        if enable_task_rejoin and q_task is not None:
            options["task_rejoin"] = task_rejoin_context(
                q_seed_np, q_task, DEFAULT_VEL_LIMITS, DEFAULT_ACC_LIMITS,
                dict(topic="offline_replay", stamp_ns=0),
            )
        preferred = high_witness_sensor_preference(points_np, True, 0.85)
        if preferred:
            options["preferred_sensor_ids"] = preferred
            options["preference_reason"] = "all_points_above_z_threshold"

        hybrid = runtime.generate(points_np, q_zero_np, branch_seed_row=q_seed_np, **options)

        # Final union eval (mirrors _apply_per_sensor_hybrid_impl line 470)
        if hybrid.get("accepted"):
            t_f0 = time.perf_counter()
            x_t = torch.tensor(points_np, device=device, dtype=torch.float32)
            qv_t = torch.tensor(np.asarray(hybrid["selected_q_vis"], dtype=np.float32).reshape(1, 7), device=device)
            with torch.no_grad():
                _ = union_model(torch.cat([x_t, qv_t.expand(x_t.shape[0], 7)], dim=-1)).cpu().numpy()
            active_timers["nn_union_s"] += time.perf_counter() - t_f0
            active_timers["nn_union_calls"] += 1

        t_total = time.perf_counter() - t_all0

        nn_total = active_timers["nn_union_s"] + active_timers["nn_branch_s"]
        verify_total = active_timers["verify_cand_s"] + active_timers["verify_approach_s"]
        other_total = max(0.0, t_total - nn_total - verify_total)

        attempts = hybrid.get("attempts", [])
        n_branches = len(attempts)
        branch_proj_iters = [max(0, len(a.get("projection_history", [])) - 1) for a in attempts]
        branch_root_iters = [len(a.get("root_history", [])) for a in attempts]
        branch_asc_iters = [len(a.get("ascent_history", [])) for a in attempts]
        total_branch_steps = sum(branch_proj_iters) + sum(branch_root_iters) + sum(branch_asc_iters)

        # Match against online selected viewpoint (and also first_accepted & filter receipts)
        rep_sensor = int(hybrid.get("selected_sensor_id", -1))
        rep_q = hybrid.get("selected_q_vis")
        onl_sensor = c.get("online_sel_sensor")
        onl_q = c.get("online_sel_q")

        q_diff = math.nan
        sensor_match = (rep_sensor == onl_sensor)
        if rep_q is not None and onl_q is not None and len(onl_q) == 7:
            q_diff = float(np.max(np.abs(np.asarray(rep_q) - np.asarray(onl_q))))

        # Also check match against online filter receipts (branch-level exact determinism!)
        onl_filters = c.get("filters_compact", [])
        branch_q_diffs = []
        for a in attempts:
            sid = int(a["sensor_id"])
            for f in onl_filters:
                if f["sensor_id"] == sid and len(f["q"]) == 7:
                    branch_q_diffs.append(float(np.max(np.abs(np.asarray(a["q_candidate"]) - np.asarray(f["q"])))))
                    break
        branch_exact_match = bool(branch_q_diffs and max(branch_q_diffs) < 1e-4)

        rejoin_info = hybrid.get("task_rejoin", {})
        stop_cond = f"{rejoin_info.get('selected_by', 'first')}(acc={sum(1 for a in attempts if a['geometry']['accepted'])}/{n_branches})"

        rows.append({
            "idx": i,
            "bucket": c["x2_bucket"],
            "tag": c["tag"],
            "scene": c["scene"],
            "call_idx": c["call_idx"],
            "batch_size": int(points_np.shape[0]),
            "online_wall_s": round(c["wall_dur_s"], 4),
            "online_sim_s": round(c["sim_dur_s"], 4),
            "online_model_wall_s": round(c["model_wall_s"], 4),
            "replay_wall_s": round(t_total, 4),
            "nn_s": round(nn_total, 4),
            "nn_union_s": round(active_timers["nn_union_s"], 4),
            "nn_branch_s": round(active_timers["nn_branch_s"], 4),
            "verify_s": round(verify_total, 4),
            "verify_cand_s": round(active_timers["verify_cand_s"], 4),
            "verify_approach_s": round(active_timers["verify_approach_s"], 4),
            "other_s": round(other_total, 4),
            "nn_calls_replay": active_timers["nn_union_calls"] + active_timers["nn_branch_calls"],
            "nn_calls_online": c["n_queries"],
            "union_iters": union_iters,
            "n_branches": n_branches,
            "branch_proj_iters": branch_proj_iters,
            "branch_total_steps": total_branch_steps,
            "seeds_x_iters": f"1u×{union_iters}+{n_branches}b×{total_branch_steps}",
            "stopping_cond": stop_cond,
            "online_sensor": onl_sensor,
            "replay_sensor": rep_sensor,
            "sensor_match": sensor_match,
            "max_q_diff_rad": round(q_diff, 6) if math.isfinite(q_diff) else None,
            "branch_exact_match": branch_exact_match,
            "viewpoint_match": bool(sensor_match and (math.isfinite(q_diff) and q_diff < 1e-3)),
            "online_over_replay_wall": round(c["wall_dur_s"] / max(t_total, 1e-6), 2),
            "online_over_replay_nn": round(c["model_wall_s"] / max(nn_total, 1e-6), 2),
        })

    return {
        "label": label,
        "torch_version": torch.__version__,
        "device": "cpu",
        "cuda_available": torch.cuda.is_available(),
        "num_threads": num_threads,
        "enable_task_rejoin": enable_task_rejoin,
        "n_calls": len(rows),
        "summary": {
            "online_wall_median_s": round(statistics.median(r["online_wall_s"] for r in rows), 4),
            "replay_wall_median_s": round(statistics.median(r["replay_wall_s"] for r in rows), 4),
            "replay_wall_mean_s": round(statistics.mean(r["replay_wall_s"] for r in rows), 4),
            "replay_nn_mean_s": round(statistics.mean(r["nn_s"] for r in rows), 4),
            "replay_verify_mean_s": round(statistics.mean(r["verify_s"] for r in rows), 4),
            "replay_verify_cand_mean_s": round(statistics.mean(r["verify_cand_s"] for r in rows), 4),
            "replay_verify_approach_mean_s": round(statistics.mean(r["verify_approach_s"] for r in rows), 4),
            "replay_other_mean_s": round(statistics.mean(r["other_s"] for r in rows), 4),
            "viewpoint_exact_match_count": sum(1 for r in rows if r["viewpoint_match"]),
            "branch_exact_match_count": sum(1 for r in rows if r["branch_exact_match"]),
            "median_online_over_replay_wall": round(statistics.median(r["online_over_replay_wall"] for r in rows), 2),
            "median_online_over_replay_nn": round(statistics.median(r["online_over_replay_nn"] for r in rows), 2),
            "p50_bucket_wall_ratio": round(statistics.median(r["online_over_replay_wall"] for r in rows if r["bucket"] == "p50"), 2),
            "p95_bucket_wall_ratio": round(statistics.median(r["online_over_replay_wall"] for r in rows if r["bucket"] == "p95"), 2),
            "max_bucket_wall_ratio": round(statistics.median(r["online_over_replay_wall"] for r in rows if r["bucket"] == "max"), 2),
            "p50_bucket_nn_ratio": round(statistics.median(r["online_over_replay_nn"] for r in rows if r["bucket"] == "p50"), 2),
            "p95_bucket_nn_ratio": round(statistics.median(r["online_over_replay_nn"] for r in rows if r["bucket"] == "p95"), 2),
            "max_bucket_nn_ratio": round(statistics.median(r["online_over_replay_nn"] for r in rows if r["bucket"] == "max"), 2),
        },
        "rows": rows,
    }


def main() -> None:
    calls = json.loads(SELECTED_20_PATH.read_text())
    fg = json.loads(FROZEN_GOALS_PATH.read_text())
    goals_by_scene = {}
    for sc in fg["scenes"]:
        idx = int(sc["scene_index"])
        gq = sc.get("q_goal_eval", sc.get("q_goal_raw"))
        if gq and len(gq) == 7:
            goals_by_scene[idx] = [float(x) for x in gq]
    print(f"Loaded {len(calls)} selected calls, {len(goals_by_scene)} frozen scene goals")

    default_threads = torch.get_num_threads()
    res_default = replay_batch(calls, goals_by_scene, num_threads=default_threads, enable_task_rejoin=True, label=f"default_threads_{default_threads}_rejoin_on")
    res_1thread = replay_batch(calls, goals_by_scene, num_threads=1, enable_task_rejoin=True, label="threads_1_rejoin_on")
    res_1thread_norejoin = replay_batch(calls, goals_by_scene, num_threads=1, enable_task_rejoin=False, label="threads_1_rejoin_off_early_stop")

    out = {
        "analysis_status": "post_unblinding_exploratory / 揭盲后探索性",
        "primary_replay_default_env": res_default,
        "x5_benchmark_threads_1": res_1thread,
        "x5_benchmark_threads_1_no_rejoin": res_1thread_norejoin,
    }
    (OUT_DIR / "X2_replay_20_calls.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print("\n=== PRIMARY REPLAY (default threads=", default_threads, ", rejoin=ON) ===")
    print(json.dumps(res_default["summary"], indent=2))
    for r in res_default["rows"]:
        print(
            f"  {r['bucket']:3s} | onl={r['online_wall_s']:6.3f}s (nn={r['online_model_wall_s']:5.3f}s) | "
            f"rep={r['replay_wall_s']:5.3f}s | {r['seeds_x_iters']:11s} | nn={r['nn_s']:5.3f}s | "
            f"ver={r['verify_s']:5.3f}s (cand={r['verify_cand_s']:.3f} app={r['verify_approach_s']:.3f}) | "
            f"oth={r['other_s']:5.3f}s | match={r['viewpoint_match']} (b={r['branch_exact_match']} S{r['online_sensor']}->S{r['replay_sensor']} dq={r['max_q_diff_rad']}) | x{r['online_over_replay_wall']}"
        )

    print("\n=== X5 BENCHMARK: threads=1, rejoin=ON ===")
    print(json.dumps(res_1thread["summary"], indent=2))
    print("\n=== X5 BENCHMARK: threads=1, rejoin=OFF (early-stop 1st accepted) ===")
    print(json.dumps(res_1thread_norejoin["summary"], indent=2))


if __name__ == "__main__":
    main()
