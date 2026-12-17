#!/usr/bin/env python3
"""FAST-1 F4 (Offline Estimation ONLY — NOT ADOPTED):
Evaluates two output-changing speedups on top of F3a'-F across all 368 calls:
  - B1: Replace 12-step sequential bisection with 1x 32-point batched grid + 2-step bisection refinement.
  - B2: 1-step projection (projection_iters=1 instead of 10).
Reports: p50/p95 speed, viewpoint change rate (>1e-6 rad), max|dq|, and ray-oracle target visibility rate vs Frozen F3a'.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import torch

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_FAST1 = STUDY / "viscdf_fast1"
FROZEN_SCRIPTS = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree/src/care_visibility_cdf/scripts"
F3AP_F_SRC = WT / "experiments/viscdf_fast1/f3ap_f_src"

sys.path.insert(0, str(FROZEN_SCRIPTS))
sys.path.insert(0, str(F3AP_F_SRC))
sys.path.insert(0, str(WT / "experiments/viscdf_fast1"))
if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
    sys.path.append("/usr/lib/python3/dist-packages")


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    return s[int(k)] if f == c else s[f] * (c - k) + s[c] * (k - f)


def oracle_visible_fraction(fg, rt, points_np: np.ndarray, q_row: List[float], sid: int) -> Tuple[float, bool]:
    """Ray-oracle target visibility fraction (nominal FOV >= 0 AND primitive LOS clear)."""
    Q1 = np.asarray(q_row, dtype=np.float64).reshape(1, 7)
    pT = fg.prim_transforms_batch(Q1)
    M = len(points_np)
    sids = [int(sid)] if int(sid) >= 0 else list(range(8))
    vis_any = np.zeros(M, dtype=bool)
    for s in sids:
        sT = fg.sensor_transforms_batch(Q1, s)
        nm, _ = fg.sensor_margins_batch(points_np, sT, rt.nom_hfov, rt.nom_vfov, rt.nom_z_min, rt.nom_z_max)
        occl, _ = fg.raycast_self_occlusion_batch(pT, sT, points_np, rt.ray_args, need_hit_detail=False)
        vis_any |= (nm[0] >= 0.0) & (~occl[0])
    frac = float(np.mean(vis_any))
    return frac, bool(np.all(vis_any))


@torch.no_grad()
def b1_grid32_refine_sensor(full_model, points: torch.Tensor, sid: int, qa: torch.Tensor, fa: float, qb: torch.Tensor, fb: float, tol: float):
    """32-point single-batch grid evaluation on (qa, qb) + 2 bisection refinement steps."""
    N = points.shape[0]
    alphas = torch.linspace(1.0 / 33.0, 32.0 / 33.0, 32, device=points.device, dtype=torch.float32).unsqueeze(1)
    qs = qa * (1.0 - alphas) + qb * alphas  # (32, 7)
    x_rep = points.repeat(32, 1)
    q_rep = qs.repeat_interleave(N, dim=0)
    preds = full_model.forward_sensor(torch.cat([x_rep, q_rep], dim=-1), int(sid)).view(32, N)
    fvals = preds.min(dim=1).values.detach().cpu().tolist()

    # Build full 34-point sequence [qa, qs[0..31], qb] and find first sign crossing
    all_q = [qa] + [qs[i : i + 1] for i in range(32)] + [qb]
    all_f = [float(fa)] + [float(v) for v in fvals] + [float(fb)]
    best_idx = min(range(len(all_f)), key=lambda i: abs(all_f[i]))
    best_q, best_f = all_q[best_idx].detach().clone(), all_f[best_idx]
    if abs(best_f) <= tol:
        return best_q, best_f

    lo, flo, hi, fhi = qa.clone(), float(fa), qb.clone(), float(fb)
    for i in range(len(all_f) - 1):
        if all_f[i] * all_f[i + 1] <= 0.0:
            lo, flo = all_q[i].detach().clone(), all_f[i]
            hi, fhi = all_q[i + 1].detach().clone(), all_f[i + 1]
            break

    # 2 bisection refinement steps
    for _ in range(2):
        mid = 0.5 * (lo + hi)
        inp = torch.cat([points, mid.expand(N, -1)], dim=-1)
        fm = float(torch.min(full_model.forward_sensor(inp, int(sid))).item())
        if abs(fm) < abs(best_f):
            best_q, best_f = mid.detach().clone(), fm
        if abs(fm) <= tol:
            return mid.detach(), fm
        if flo * fm <= 0.0:
            hi, fhi = mid.detach(), fm
        else:
            lo, flo = mid.detach(), fm
    return best_q, float(best_f)


@torch.no_grad()
def b1_grid32_refine_union(union_model, x: torch.Tensor, qa: torch.Tensor, fa: float, qb: torch.Tensor, fb: float, tol: float):
    N = x.shape[0]
    alphas = torch.linspace(1.0 / 33.0, 32.0 / 33.0, 32, device=x.device, dtype=torch.float32).unsqueeze(1)
    qs = qa * (1.0 - alphas) + qb * alphas
    x_rep = x.repeat(32, 1)
    q_rep = qs.repeat_interleave(N, dim=0)
    fvals = union_model(torch.cat([x_rep, q_rep], dim=-1)).view(32, N).min(dim=1).values.detach().cpu().tolist()

    all_q = [qa] + [qs[i : i + 1] for i in range(32)] + [qb]
    all_f = [float(fa)] + [float(v) for v in fvals] + [float(fb)]
    best_idx = min(range(len(all_f)), key=lambda i: abs(all_f[i]))
    best_q, best_f = all_q[best_idx].detach().clone(), all_f[best_idx]
    if abs(best_f) <= tol:
        return best_q, best_f

    lo, flo, hi, fhi = qa.clone(), float(fa), qb.clone(), float(fb)
    for i in range(len(all_f) - 1):
        if all_f[i] * all_f[i + 1] <= 0.0:
            lo, flo = all_q[i].detach().clone(), all_f[i]
            hi, fhi = all_q[i + 1].detach().clone(), all_f[i + 1]
            break

    for _ in range(2):
        mid = 0.5 * (lo + hi)
        fm = float(torch.min(union_model(torch.cat([x, mid.expand(N, -1)], dim=-1))).item())
        if abs(fm) < abs(best_f):
            best_q, best_f = mid.detach().clone(), fm
        if abs(fm) <= tol:
            return mid.detach(), fm
        if flo * fm <= 0.0:
            hi, fhi = mid.detach(), fm
        else:
            lo, flo = mid.detach(), fm
    return best_q, float(best_f)


def main() -> None:
    torch.set_num_threads(2)
    os.environ["CARE_SIM_CLOCK_DEADLINES"] = "true"
    os.environ["CARE_COMPLETION_PRUNE_ENABLED"] = "true"
    os.environ["CARE_TASK_FIRST_RESEARCH"] = "true"
    os.environ["CARE_TASK_POSE_RANKING"] = "true"
    os.environ["CARE_TASK_CORRIDOR"] = "legacy"
    os.environ["CARE_REPAIR_UNKNOWN_SOFT"] = "true"
    os.environ["CARE_VISCDF_AUDIT_LOG"] = "false"
    os.environ["CARE_AV_RANDOM_VIEW"] = "false"
    os.environ["CARE_AV_ANALYTIC_SCORE"] = "false"
    os.environ["CARE_VISCDF_ONLY_VIEW_SEARCH"] = "false"
    os.environ["CARE_VISIBILITY_BACKEND"] = "r1"

    import fast1_f0_replay as f0
    import task_deadlines
    import fast_branch_solver as fbs

    sim_clock = {"start_ros_s": 18.0, "call_t0": time.perf_counter()}
    def sim_ros_now_s() -> float:
        return sim_clock["start_ros_s"] + (time.perf_counter() - sim_clock["call_t0"])
    def sim_ros_now_ns() -> int:
        return int(sim_ros_now_s() * 1e9)
    task_deadlines.task_now = lambda ros_now=None: sim_ros_now_s() if ros_now is None else ros_now()

    from evaluate_direct_vs_projection_ascent import learned_ascent_step, learned_projection_step, model_value_and_grad_q
    from r1_visibility_model import HierarchicalUnionView, load_r1_checkpoint
    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    from observation_task_rejoin import task_rejoin_context
    from observation_corridor_cost import BoundedCorridorQuery, body_path_probes, paired_legacy_corridor_costs, snapshot_cost
    from candidate_replacement_runtime import high_witness_sensor_preference

    device = torch.device("cpu")
    r1_model, r1_ckpt = load_r1_checkpoint(str(f0.CHECKPOINT), device)
    union_model = HierarchicalUnionView(r1_model.full_model).eval()
    rt = PerSensorVisibilityRuntime(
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
    rt.warmup()
    fg = rt._fast_geom
    q_min_t = torch.tensor(f0.DEFAULT_Q_MIN, dtype=torch.float32)
    q_max_t = torch.tensor(f0.DEFAULT_Q_MAX, dtype=torch.float32)

    d1_calls, r39_calls = f0.load_368_calls()
    all_calls = d1_calls + r39_calls
    f0_ref = json.loads((OUT_FAST1 / "F0_baseline.json").read_text())["run1"]

    # Compute Frozen F3a' ray-oracle visibility rate across all 368 calls
    ref_vis_fracs = []
    ref_all_vis = 0
    for c, rr in zip(all_calls, f0_ref):
        pts = np.asarray(c["points_xyz"], dtype=np.float64).reshape(-1, 3)
        vf, av = oracle_visible_fraction(fg, rt, pts, rr["final_q"], rr["selected_sensor_id"])
        ref_vis_fracs.append(vf)
        ref_all_vis += int(av)
    ref_vis_mean = round(100.0 * float(np.mean(ref_vis_fracs)), 2)
    ref_all_vis_pct = round(100.0 * ref_all_vis / 368.0, 2)
    print(f"[Frozen F3a'] oracle_vis_pt={ref_vis_mean}% all_vis_calls={ref_all_vis_pct}%", flush=True)

    # Monkey-patchable B1 wrapper for fast_branch_solver (in memory ONLY!)
    orig_opt_batched = fbs.optimize_branches_batched
    orig_s1_fast = fbs.run_stage1_union_fast

    def make_b1_opt_batched():
        # Copy fast_branch_solver behavior with 32-pt grid + 2 bisection steps in Phase B
        def _opt_b1(runtime, points, q_start, sensor_ids, initial_scores=None):
            # Temporarily set root_refine_iters=0 so Phase B is skipped, then run b1_grid32 on brackets?
            # Cleaner: run exact optimize_branches_batched with custom root_refine hook via subclass!
            K = len(sensor_ids)
            full_model = runtime.model.full_model
            q_min, q_max = runtime.q_min, runtime.q_max
            q0_single, init_clamped_t = fbs._clamp_batch(q_start.detach().clone().reshape(1, 7), q_min, q_max)
            init_sc = [float(v) for v in initial_scores] if initial_scores is not None else fbs._eval_sensors_score_only(full_model, points, q0_single.repeat(K, 1), sensor_ids)
            st = []
            for k in range(K):
                s0 = init_sc[k]
                qz, fz, rs, rf = (q0_single.clone(), s0, "initial_branch_positive", False) if s0 >= 0.0 else (
                    (q0_single.clone(), s0, "initial_branch_tolerance", True) if abs(s0) <= runtime.projection_epsilon_f else (None, math.nan, "none", False)
                )
                st.append({
                    "sid": int(sensor_ids[k]), "q": q0_single.clone(), "f_cur": s0, "grad_cur": None,
                    "init_score": s0, "best_q": q0_single.clone(), "best_score": s0,
                    "q_zero": qz, "f_zero": fz, "root_src": rs, "root_found": rf,
                    "bracket": None, "proj_done": (qz is not None),
                })
            for iteration in range(1, runtime.projection_iters + 1):
                need_g = [k for k in range(K) if not st[k]["proj_done"] and st[k]["grad_cur"] is None]
                if need_g:
                    vg, gg = fbs._eval_sensors_val_and_grad(full_model, points, torch.cat([st[k]["q"] for k in need_g], 0), [st[k]["sid"] for k in need_g], runtime.sensor_masks)
                    for i, k in enumerate(need_g):
                        st[k]["f_cur"] = vg[i]; st[k]["grad_cur"] = gg[i:i+1]
                stepped = []
                for k in range(K):
                    if st[k]["proj_done"]: continue
                    qn, diag = fbs._proj_step_single(st[k]["q"], st[k]["f_cur"], st[k]["grad_cur"], q_min, q_max, runtime.projection_damping, runtime.projection_max_step_norm)
                    if diag["degenerate"]: st[k]["proj_done"] = True; continue
                    stepped.append((k, qn))
                if not stepped: break
                qsn = torch.cat([qn for _, qn in stepped], 0); sidsn = [st[k]["sid"] for k, _ in stepped]
                if iteration < runtime.projection_iters:
                    fns, gns = fbs._eval_sensors_val_and_grad(full_model, points, qsn, sidsn, runtime.sensor_masks)
                else:
                    fns = fbs._eval_sensors_score_only(full_model, points, qsn, sidsn); gns = None
                for i, (k, qn) in enumerate(stepped):
                    fn = fns[i]; fc = st[k]["f_cur"]
                    if fn > st[k]["best_score"]: st[k]["best_score"] = fn; st[k]["best_q"] = qn.clone()
                    if fc * fn <= 0.0 and fc != fn:
                        st[k]["bracket"] = (st[k]["q"].clone(), fc, qn.clone(), fn)
                        st[k]["root_found"] = True; st[k]["proj_done"] = True
                    elif abs(fn) <= runtime.projection_epsilon_f:
                        st[k]["q_zero"] = qn.detach(); st[k]["f_zero"] = fn; st[k]["root_found"] = True; st[k]["proj_done"] = True
                        st[k]["q"] = qn.detach(); st[k]["f_cur"] = fn; st[k]["grad_cur"] = gns[i:i+1] if gns is not None else None
                    else:
                        st[k]["q"] = qn.detach(); st[k]["f_cur"] = fn; st[k]["grad_cur"] = gns[i:i+1] if gns is not None else None
            # B1 Phase B: 32-pt batch grid + 2 bisection steps!
            for k in range(K):
                if st[k]["bracket"] is not None:
                    qa, fa, qb, fb = st[k]["bracket"]
                    qz, fz = b1_grid32_refine_sensor(full_model, points, st[k]["sid"], qa, fa, qb, fb, runtime.root_tolerance_f)
                    st[k]["q_zero"] = qz; st[k]["f_zero"] = fz; st[k]["grad_cur"] = None
            # Phase C: same batched ascent
            for k in range(K):
                if st[k]["q_zero"] is not None:
                    st[k]["asc_fallback"] = False; st[k]["asc_steps_max"] = runtime.branch_ascent_steps
                    st[k]["q_vis"] = st[k]["q_zero"].clone(); st[k]["f_vis"] = st[k]["f_zero"]
                    st[k]["asc_grad"] = st[k]["grad_cur"] if (st[k]["grad_cur"] is not None and torch.equal(st[k]["q_zero"], st[k]["q"])) else None
                else:
                    st[k]["asc_fallback"] = True; st[k]["asc_steps_max"] = runtime.branch_fallback_ascent_steps
                    st[k]["q_vis"] = st[k]["best_q"].clone(); st[k]["f_vis"] = st[k]["best_score"]
                    st[k]["best_sh_q"] = st[k]["q_vis"].clone(); st[k]["best_sh_f"] = st[k]["best_score"]
                    st[k]["asc_grad"] = st[k]["grad_cur"] if (st[k]["grad_cur"] is not None and torch.equal(st[k]["best_q"], st[k]["q"])) else None
                st[k]["asc_done"] = (st[k]["asc_steps_max"] <= 0)
            for step in range(1, max((s["asc_steps_max"] for s in st), default=0) + 1):
                live = [k for k in range(K) if not st[k]["asc_done"] and step <= st[k]["asc_steps_max"]]
                if not live: break
                need_g = [k for k in live if st[k]["asc_grad"] is None]
                if need_g:
                    _, gg = fbs._eval_sensors_val_and_grad(full_model, points, torch.cat([st[k]["q_vis"] for k in need_g], 0), [st[k]["sid"] for k in need_g], runtime.sensor_masks)
                    for i, k in enumerate(need_g): st[k]["asc_grad"] = gg[i:i+1]
                stepped = []
                for k in live:
                    qn, diag = fbs._ascent_step_single(st[k]["q_vis"], st[k]["asc_grad"], q_min, q_max, runtime.branch_step_size, runtime.branch_max_step_norm)
                    if diag["degenerate"]: st[k]["asc_done"] = True; continue
                    stepped.append((k, qn))
                if not stepped: break
                qsn = torch.cat([qn for _, qn in stepped], 0); sidsn = [st[k]["sid"] for k, _ in stepped]
                if any(step < st[k]["asc_steps_max"] for k, _ in stepped):
                    fns, gns = fbs._eval_sensors_val_and_grad(full_model, points, qsn, sidsn, runtime.sensor_masks)
                else:
                    fns = fbs._eval_sensors_score_only(full_model, points, qsn, sidsn); gns = None
                for i, (k, qn) in enumerate(stepped):
                    fn = fns[i]; st[k]["q_vis"] = qn.detach(); st[k]["f_vis"] = fn
                    st[k]["asc_grad"] = gns[i:i+1] if gns is not None else None
                    if st[k]["asc_fallback"] and fn > st[k]["best_sh_f"]:
                        st[k]["best_sh_f"] = fn; st[k]["best_sh_q"] = qn.detach().clone()
            out = []
            for s in st:
                qv = s["q_vis"] if not s["asc_fallback"] else s["best_sh_q"]
                out.append({
                    "sensor_id": s["sid"], "sensor_frame": fbs.DEFAULT_SENSOR_FRAMES[s["sid"]],
                    "initial_score": s["init_score"], "best_score": s["best_score"],
                    "final_score": s["f_vis"] if not s["asc_fallback"] else s["best_sh_f"],
                    "q_start": q0_single[0].detach().cpu().numpy().astype(float).tolist(),
                    "q_zero": (s["q_zero"] if s["q_zero"] is not None else s["best_q"])[0].detach().cpu().numpy().astype(float).tolist(),
                    "f_zero": float(s["f_zero"]),
                    "q_candidate": qv[0].detach().cpu().numpy().astype(float).tolist(),
                    "root_found": s["root_found"], "root_source": s["root_src"],
                    "solution_mode": "b1_grid32", "projection_history": [], "root_history": [], "ascent_history": [],
                })
            return out
        return _opt_b1

    def eval_variant(name: str, proj_iters: int, use_b1: bool) -> Dict[str, Any]:
        rt.projection_iters = proj_iters
        fbs.optimize_branches_batched = make_b1_opt_batched() if use_b1 else orig_opt_batched
        walls = []
        dqs = []
        changed = 0
        vis_fracs = []
        all_vis = 0
        for c, rr in zip(all_calls, f0_ref):
            pts = np.asarray(c["points_xyz"], dtype=np.float64).reshape(-1, 3)
            qs = np.asarray(c["q_seed"], dtype=np.float64).reshape(7)
            q_start = np.asarray(c["q_start"], dtype=np.float64).reshape(7)
            q_task = np.asarray(c["q_task"], dtype=np.float64).reshape(7)
            cq = BoundedCorridorQuery(f0.make_recorded_snapshot_stub(sim_ros_now_ns, c["unk_frac"]), timeout_s=0.02)

            def preview(q, ctx):
                ap = body_path_probes(rt, ctx["q_start"], q); rj = body_path_probes(rt, q, ctx["q_task"])
                ps = sorted(set(ap + rj))
                return snapshot_cost(cq(f0._FakeReq(ps)), ps, ap, rj, sim_ros_now_ns(), 0.6)

            def pair(cands, ctx):
                return paired_legacy_corridor_costs(rt, cands, ctx, lambda ps: cq(f0._FakeReq(ps)), sim_ros_now_ns, 0.6)

            sim_clock["start_ros_s"] = float(c["start_ros_s"]); sim_clock["call_t0"] = time.perf_counter()
            t0 = time.perf_counter()
            if c["kind"] == "primary":
                x_t = torch.tensor(pts, dtype=torch.float32)
                q0_t = torch.maximum(torch.minimum(torch.tensor(qs.reshape(1, 7), dtype=torch.float32), q_max_t[None, :]), q_min_t[None, :])
                fi_t, gi, _ = model_value_and_grad_q(x_t, q0_t, union_model)
                s1 = orig_s1_fast(
                    union_model, x_t, q0_t, float(fi_t[0].item()), gi, q_min_t, q_max_t,
                    proj_iters, 0.5, 0.03, 0.25, 2 if use_b1 else 12, 0.002, 1, 0.05, 0.25, 8, 1e-8,
                    model_value_and_grad_q, learned_projection_step, learned_ascent_step,
                )
                qz_np = s1["q_zero"][0].detach().cpu().numpy().astype(np.float64)
                uv_np = s1["q_vis"][0].detach().cpu().numpy().astype(np.float64)
            else:
                qz_np, uv_np = qs.copy(), qs.copy()

            rj = task_rejoin_context(q_start, q_task, f0.V_LIM, f0.A_LIM, dict(topic="replay", stamp_ns=sim_ros_now_ns()))
            rj["ros_per_wall_s"] = float(c.get("ros_per_wall_s", 1.0))
            if c.get("completion"): rj["completion"] = dict(c["completion"])
            rj["corridor_evaluator"] = preview; rj["paired_corridor_evaluator"] = pair; rj["corridor_pair_kind"] = "legacy_common_snapshot"
            opts = {"task_rejoin": rj}
            pref = high_witness_sensor_preference(pts, bool(c.get("high_witness_enabled", False)), 0.85)
            if pref: opts["preferred_sensor_ids"] = pref; opts["preference_reason"] = "all_points_above_z_threshold"
            bs = set(c.get("ext_occ_blocked") or [])
            rt.external_occlusion_check = (lambda _p, _q, sid, _o=None, _bs=bs: {"available": True, "blocked": int(sid) in _bs}) if bs else None
            hyb = rt.generate(pts, qz_np, branch_seed_row=qs, **opts)
            rt.external_occlusion_check = None
            fq = hyb["selected_q_vis"] if hyb.get("accepted") else uv_np.tolist()
            walls.append(time.perf_counter() - t0)

            dq = float(np.max(np.abs(np.asarray(fq) - np.asarray(rr["final_q"]))))
            dqs.append(dq)
            if dq > 1e-6:
                changed += 1
            vf, av = oracle_visible_fraction(fg, rt, pts, fq, int(hyb.get("selected_sensor_id", -1)))
            vis_fracs.append(vf)
            all_vis += int(av)

        fbs.optimize_branches_batched = orig_opt_batched
        rt.projection_iters = 10
        res = {
            "variant": name,
            "p50_ms": round(pct(walls, 50) * 1000.0, 2),
            "p95_ms": round(pct(walls, 95) * 1000.0, 2),
            "changed_count": changed,
            "changed_pct": round(100.0 * changed / 368.0, 2),
            "dq_p50_rad": round(pct(dqs, 50), 6),
            "dq_max_rad": round(max(dqs), 4),
            "oracle_vis_pt_pct": round(100.0 * float(np.mean(vis_fracs)), 2),
            "oracle_all_vis_calls_pct": round(100.0 * all_vis / 368.0, 2),
        }
        print(f"[{name}] p50/p95={res['p50_ms']}/{res['p95_ms']}ms | changed={res['changed_pct']}% | max|dq|={res['dq_max_rad']}rad | vis_pt={res['oracle_vis_pt_pct']}% (ref {ref_vis_mean}%) all_vis={res['oracle_all_vis_calls_pct']}% (ref {ref_all_vis_pct}%)", flush=True)
        return res

    b1_res = eval_variant("B1_grid32_ref2", proj_iters=10, use_b1=True)
    b2_res = eval_variant("B2_proj1step", proj_iters=1, use_b1=False)

    out = {
        "analysis_status": "探索性 (exploratory) | 离线估算，不采用",
        "frozen_ref": {"oracle_vis_pt_pct": ref_vis_mean, "oracle_all_vis_calls_pct": ref_all_vis_pct},
        "B1": b1_res,
        "B2": b2_res,
    }
    (OUT_FAST1 / "F4_b1_b2.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
