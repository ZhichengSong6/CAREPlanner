#!/usr/bin/env python3
"""FAST-1 F2 Loaded Replay Worker (same method as SPD-4b Group b: copied /proc/<viscdf_pid>/environ
+ rospy.init_node(anonymous=True) subscribing /clock + recorded RPC stubs, running F3a'-F Stage 1 + Stage 2).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import torch

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
FROZEN_SCRIPTS = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree/src/care_visibility_cdf/scripts"
F3AP_F_SRC = WT / "experiments/viscdf_fast1/f3ap_f_src"

sys.path.insert(0, str(FROZEN_SCRIPTS))
sys.path.insert(0, str(F3AP_F_SRC))
sys.path.insert(0, str(WT / "experiments/viscdf_fast1"))
for p in ("/opt/ros/noetic/lib/python3/dist-packages", "/usr/lib/python3/dist-packages"):
    if p not in sys.path and os.path.isdir(p):
        sys.path.append(p)

import rospy
import fast1_f0_replay as f0
import viscdf_query_audit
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop-file", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    rospy.init_node("fast1_f2_loaded_replay", anonymous=True, disable_signals=True)
    tw = time.monotonic()
    while not rospy.is_shutdown() and rospy.Time.now().to_sec() <= 0.0:
        if time.monotonic() - tw > 10.0:
            raise RuntimeError("/clock stayed 0.0 >10 s")
        time.sleep(0.02)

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
    q_min_t = torch.tensor(f0.DEFAULT_Q_MIN, dtype=torch.float32)
    q_max_t = torch.tensor(f0.DEFAULT_Q_MAX, dtype=torch.float32)
    qa_obj = getattr(r1_model.full_model, "_query_audit", None)

    d1_calls, _ = f0.load_368_calls()
    stop_p = Path(args.stop_file)
    walls: List[float] = []
    fwds: List[int] = []
    brs: List[int] = []
    pass_idx = 0

    while not stop_p.is_file() and not rospy.is_shutdown() and pass_idx < 6:
        pass_idx += 1
        for c in d1_calls:
            if stop_p.is_file() or rospy.is_shutdown():
                break
            pts_np = np.asarray(c["points_xyz"], dtype=np.float64).reshape(-1, 3)
            q_seed_np = np.asarray(c["q_seed"], dtype=np.float64).reshape(7)
            q_start_np = np.asarray(c["q_start"], dtype=np.float64).reshape(7)
            q_task_np = np.asarray(c["q_task"], dtype=np.float64).reshape(7)
            now_ns_fn = lambda: int(rospy.Time.now().to_nsec())
            cq = BoundedCorridorQuery(f0.make_recorded_snapshot_stub(now_ns_fn, c["unk_frac"]), timeout_s=0.02)

            def preview(q, ctx):
                tic = time.monotonic()
                ap = body_path_probes(runtime, ctx["q_start"], q)
                rj = body_path_probes(runtime, q, ctx["q_task"])
                ps = sorted(set(ap + rj))
                res = snapshot_cost(cq(f0._FakeReq(ps)), ps, ap, rj, now_ns_fn(), 0.6)
                res["wall_ms"] = 1000.0 * (time.monotonic() - tic)
                return res

            def pair(cands, ctx):
                started = time.monotonic()
                dl = started + max(0.0, float(ctx.get("paired_remaining_s", 0.0)))
                costs = paired_legacy_corridor_costs(
                    runtime, cands, ctx, lambda ps: None if time.monotonic() >= dl else cq(f0._FakeReq(ps)), now_ns_fn, 0.6
                )
                for co in costs:
                    co["wall_ms"] = 1000.0 * (time.monotonic() - started)
                return costs

            n0 = int(qa_obj.sequence) if qa_obj else 0
            t0 = time.perf_counter()

            x_t = torch.tensor(pts_np, dtype=torch.float32)
            q0_t = torch.maximum(torch.minimum(torch.tensor(q_seed_np.reshape(1, 7), dtype=torch.float32), q_max_t[None, :]), q_min_t[None, :])
            fi_t, gi, _ = model_value_and_grad_q(x_t, q0_t, union_model)
            with viscdf_query_audit.defer_scope(r1_model.full_model, cached_context=("selection", {"file": "vbc_deadline_waypoint_rolling_impl.py", "function": "_generate_active_set_waypoint", "line": 729})):
                s1 = run_stage1_union_fast(
                    union_model, x_t, q0_t, float(fi_t[0].item()), gi, q_min_t, q_max_t,
                    10, 0.5, 0.03, 0.25, 12, 0.002, 1, 0.05, 0.25, 8, 1e-8,
                    model_value_and_grad_q, learned_projection_step, learned_ascent_step,
                )
            qz_np = s1["q_zero"][0].detach().cpu().numpy().astype(np.float64)
            uv_np = s1["q_vis"][0].detach().cpu().numpy().astype(np.float64)

            rj = task_rejoin_context(q_start_np, q_task_np, f0.V_LIM, f0.A_LIM, dict(topic="replay", stamp_ns=now_ns_fn()))
            rj["ros_per_wall_s"] = float(c.get("ros_per_wall_s", 1.0))
            if c.get("completion"):
                rj["completion"] = dict(c["completion"])
            rj["corridor_evaluator"] = preview
            rj["paired_corridor_evaluator"] = pair
            rj["corridor_pair_kind"] = "legacy_common_snapshot"

            opts: Dict[str, Any] = {"task_rejoin": rj}
            pref = high_witness_sensor_preference(pts_np, bool(c.get("high_witness_enabled", False)), 0.85)
            if pref:
                opts["preferred_sensor_ids"] = pref
                opts["preference_reason"] = "all_points_above_z_threshold"
            bs = set(c.get("ext_occ_blocked") or [])
            runtime.external_occlusion_check = (lambda _p, _q, sid, _o=None, _bs=bs: {"available": True, "blocked": int(sid) in _bs}) if bs else None
            hyb = runtime.generate(pts_np, qz_np, branch_seed_row=q_seed_np, **opts)
            runtime.external_occlusion_check = None
            fq = hyb["selected_q_vis"] if hyb.get("accepted") else uv_np.tolist()
            if hyb.get("accepted"):
                with torch.no_grad():
                    _qv = torch.tensor(np.asarray(fq, dtype=np.float32).reshape(1, 7))
                    _ = union_model(torch.cat([x_t, _qv.expand(x_t.shape[0], -1)], dim=-1))
            viscdf_query_audit.selected(
                r1_model.full_model, c["call_uid"], c["call_uid"], fq, pts_np,
                int(hyb.get("selected_sensor_id", -1)), hyb.get("selected_joint_mask"), hyb.get("selected_filter_receipt"),
            )
            dt = time.perf_counter() - t0
            walls.append(round(dt, 6))
            fwds.append((int(qa_obj.sequence) if qa_obj else 0) - n0)
            brs.append(len(hyb.get("attempts") or []))

    Path(args.out_json).write_text(json.dumps({
        "n_calls": len(walls),
        "p50_ms": round(f0.pct(walls, 50) * 1000.0, 2) if walls else None,
        "p95_ms": round(f0.pct(walls, 95) * 1000.0, 2) if walls else None,
        "max_ms": round(max(walls) * 1000.0, 2) if walls else None,
        "fwd_med": round(f0.pct(fwds, 50), 1) if fwds else None,
        "br_med": round(f0.pct(brs, 50), 1) if brs else None,
        "walls_s": walls,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
