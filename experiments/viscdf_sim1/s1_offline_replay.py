#!/usr/bin/env python3
"""SIM-1 S1: Standalone Offline Replay of Online Recorded F3a'-F VisCDF Calls (0 Gazebo load).

Runs inside /home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python pinned to dedicated P-core 0
(HT sibling 1 idle) with single-threaded OMP/MKL/OPENBLAS/TORCH=1 using exact frozen F3a'-F
fast solver (experiments/viscdf_fast1/f3ap_f_src) to compute true standalone offline latency
for the EXACT SAME calls executed online across S1 tiers.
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
from typing import Any, Dict, List

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TORCH_NUM_THREADS"] = "1"
os.environ["TORCH_INTEROP_NUM_THREADS"] = "1"

import numpy as np
import torch

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
FROZEN_SCRIPTS = FROZEN_TREE / "src/care_visibility_cdf/scripts"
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
    ap.add_argument("--calls-json", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    try:
        os.sched_setaffinity(0, {0})
    except Exception:
        pass
    torch.set_num_threads(1)

    audit_dir = Path("/tmp/sim1_s1_offline_audit")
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
    os.environ["ROS_PACKAGE_PATH"] = f"{FROZEN_TREE / 'src'}:/opt/ros/noetic/share"

    sys.path.insert(0, str(FROZEN_SCRIPTS))
    sys.path.insert(0, str(F3AP_F_SRC))
    sys.path.insert(0, str(WT / "experiments/viscdf_fast1"))
    for sp in (str(ROOT / "devel/lib/python3/dist-packages"), "/opt/ros/noetic/lib/python3/dist-packages", "/usr/lib/python3/dist-packages"):
        if sp not in sys.path and os.path.isdir(sp):
            sys.path.append(sp)

    import fast1_f0_replay as f0
    import task_deadlines
    import viscdf_query_audit
    from evaluate_direct_vs_projection_ascent import (
        learned_ascent_step,
        learned_projection_step,
        model_value_and_grad_q,
    )
    from r1_visibility_model import HierarchicalUnionView, load_r1_checkpoint
    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    from observation_task_rejoin import task_rejoin_context
    from observation_corridor_cost import (
        body_path_probes,
        paired_legacy_corridor_costs,
        snapshot_cost,
    )

    sim_clock = {"t": 18.0, "t0": time.perf_counter()}

    def sim_now_s() -> float:
        return sim_clock["t"] + (time.perf_counter() - sim_clock["t0"])

    def sim_now_ns() -> int:
        return int(sim_now_s() * 1e9)

    import observation_task_rejoin as otr
    task_deadlines.task_now = lambda ros_now=None: sim_now_s() if ros_now is None else ros_now()
    otr.task_now = task_deadlines.task_now
    viscdf_query_audit.QueryAudit.stamp = staticmethod(sim_now_ns)

    device = torch.device("cpu")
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

    q_min_t = torch.tensor(f0.DEFAULT_Q_MIN, dtype=torch.float32, device=device)
    q_max_t = torch.tensor(f0.DEFAULT_Q_MAX, dtype=torch.float32, device=device)
    stage1_fn = f0.build_frozen_stage1_runner(
        union_model, q_min_t, q_max_t, device,
        model_value_and_grad_q, learned_projection_step, learned_ascent_step,
    )

    doc = json.loads(Path(args.calls_json).read_text())
    calls: List[Dict[str, Any]] = doc["calls"]
    corridor_query = f0.make_recorded_snapshot_stub(sim_now_ns, unknown_frac=0.25)

    def task_corridor_preview(q, context):
        tic = time.monotonic()
        approach = body_path_probes(runtime, context["q_start"], q)
        rejoin_leg = body_path_probes(runtime, q, context["q_task"])
        points = sorted(set(approach + rejoin_leg))
        resp = corridor_query(f0._FakeReq(points))
        res = snapshot_cost(resp, points, approach, rejoin_leg, sim_now_ns(), 0.6)
        res["wall_ms"] = 1000.0 * (time.monotonic() - tic)
        return res

    def task_legacy_corridor_pair(candidates, context):
        started = time.monotonic()
        deadline = started + max(0.0, float(context.get("paired_remaining_s", 0.0)))
        def query(points):
            if time.monotonic() >= deadline:
                return None
            return corridor_query(f0._FakeReq(points))
        costs = paired_legacy_corridor_costs(runtime, candidates, context, query, sim_now_ns, 0.6)
        if time.monotonic() > deadline:
            costs = [dict(status="unavailable", reason="existing_comparison_budget") for _ in candidates]
        for cost in costs:
            cost["wall_ms"] = 1000.0 * (time.monotonic() - started)
        return costs

    def run_call(c, idx: int) -> float:
        pts = np.asarray(c["points_xyz"], dtype=np.float64).reshape(-1, 3)
        q_seed = np.asarray(c["q_seed"], dtype=np.float64).reshape(7)
        q_task = np.asarray(c["q_task"], dtype=np.float64).reshape(7)
        sim_clock["t"] = float(c.get("start_ros_s", 18.0))
        t0 = time.perf_counter()
        sim_clock["t0"] = t0
        q_zero_np, union_q_vis_np, _ = stage1_fn(pts, q_seed)
        rejoin = task_rejoin_context(q_seed, q_task, f0.V_LIM, f0.A_LIM, dict(topic="replay", stamp_ns=sim_now_ns()))
        rejoin["ros_per_wall_s"] = 1.0
        rejoin["corridor_evaluator"] = task_corridor_preview
        rejoin["paired_corridor_evaluator"] = task_legacy_corridor_pair
        rejoin["corridor_pair_kind"] = "legacy_common_snapshot"
        hybrid = runtime.generate(pts, q_zero_np, branch_seed_row=q_seed, task_rejoin=rejoin)
        final_q = hybrid["selected_q_vis"] if hybrid.get("accepted") else union_q_vis_np.tolist()
        if hybrid.get("accepted"):
            with torch.no_grad():
                _x = torch.tensor(pts, device=device, dtype=torch.float32)
                _qv = torch.tensor(np.asarray(final_q, dtype=np.float32).reshape(1, 7), device=device)
                _ = union_model(torch.cat([_x, _qv.expand(_x.shape[0], -1)], dim=-1))
        viscdf_query_audit.selected(
            r1_model.full_model, f"s1_{idx}", f"s1_{idx}", final_q, pts,
            int(hybrid.get("selected_sensor_id", -1)), hybrid.get("selected_joint_mask"), hybrid.get("selected_filter_receipt"),
        )
        return time.perf_counter() - t0

    for i, wc in enumerate(calls[:min(3, len(calls))]):
        run_call(wc, i)

    out_rows = []
    for i, c in enumerate(calls):
        off_s = run_call(c, i)
        on_s = float(c["online_wall_s"])
        out_rows.append({
            "tier": c["tier"],
            "tag": c["tag"],
            "scene": c["scene"],
            "online_wall_s": round(on_s, 4),
            "offline_wall_s": round(off_s, 4),
            "ratio": round(on_s / max(1e-6, off_s), 3),
        })

    by_tier: Dict[str, dict] = {}
    for tier in sorted({r["tier"] for r in out_rows}):
        rs = [r for r in out_rows if r["tier"] == tier]
        ons = [r["online_wall_s"] for r in rs]
        offs = [r["offline_wall_s"] for r in rs]
        rats = [r["ratio"] for r in rs]
        on_p50 = pct(ons, 50)
        on_p95 = pct(ons, 95)
        off_p50 = pct(offs, 50)
        off_p95 = pct(offs, 95)
        by_tier[tier] = {
            "n_calls": len(rs),
            "online_p50_ms": round(on_p50 * 1000.0, 2),
            "online_p95_ms": round(on_p95 * 1000.0, 2),
            "offline_p50_ms": round(off_p50 * 1000.0, 2),
            "offline_p95_ms": round(off_p95 * 1000.0, 2),
            "ratio_p50": round(on_p50 / max(1e-6, off_p50), 3),
            "ratio_p95": round(on_p95 / max(1e-6, off_p95), 3),
            "per_call_ratio_p50": round(pct(rats, 50), 3),
            "per_call_ratio_p95": round(pct(rats, 95), 3),
        }

    shutil.rmtree(audit_dir, ignore_errors=True)
    Path(args.out_json).write_text(json.dumps({"by_tier": by_tier, "calls": out_rows}, indent=2) + "\n")
    for tier, d in by_tier.items():
        print(
            f"S1_OFFLINE_REPLAY {tier}: n={d['n_calls']} online={d['online_p50_ms']}/{d['online_p95_ms']}ms "
            f"offline={d['offline_p50_ms']}/{d['offline_p95_ms']}ms ratio_p50={d['ratio_p50']:.2f}x "
            f"per_call_p50/p95={d['per_call_ratio_p50']:.2f}x/{d['per_call_ratio_p95']:.2f}x",
            flush=True,
        )


if __name__ == "__main__":
    main()
