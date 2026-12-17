"""FAST-1 F1: Same-math accelerated Stage 1 (union) & Stage 2 (batched 2-branch) VisCDF solvers.

Preserves exact mathematical operations, tolerances, parameters, clamping, bisection,
and selection/pruning logic of frozen F3a' (22cdd037...) while eliminating:
  - Evaluating unused 7/8 sensor heads (uses PrivateTailCDF.forward_sensor / forward_sensor_batched)
  - Redundant duplicate evaluations on identical (points, q)
  - Unnecessary autograd backward passes during bisection & diagnostic evaluations
  - Per-iteration .tolist() / float() history materialization in tight loops
  - Separate early-trunk passes across top-2 independent branches (speculative 2-branch batching)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from validate_visibility_oracle import DEFAULT_SENSOR_FRAMES


def _clamp_batch(q: torch.Tensor, q_min: torch.Tensor, q_max: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    q_c = torch.maximum(torch.minimum(q, q_max[None, :]), q_min[None, :])
    changed = torch.any(torch.abs(q_c - q) > 1e-10, dim=-1)
    return q_c.detach(), changed


def _eval_sensors_val_and_grad(
    full_model,
    points: torch.Tensor,
    q_stack: torch.Tensor,
    sensor_ids: List[int],
    sensor_masks: torch.Tensor,
) -> Tuple[List[float], torch.Tensor]:
    """Batched value + chain-masked q-gradient for K independent (q_k, sensor_id_k) branches."""
    K = len(sensor_ids)
    N = points.shape[0]
    q_in = q_stack.detach().clone().reshape(K, 7)
    with torch.enable_grad():
        q_var = q_in.requires_grad_(True)
        if K == 1:
            inp = torch.cat([points, q_var.expand(N, -1)], dim=-1)
            pred = full_model.forward_sensor(inp, int(sensor_ids[0]))
            val = torch.min(pred)
            grad = torch.autograd.grad(
                val, q_var, grad_outputs=torch.ones_like(val),
                create_graph=False, retain_graph=False, only_inputs=True,
            )[0]
            vals = [float(val.detach().item())]
        else:
            x_rep = points.repeat(K, 1)
            q_rep = q_var.repeat_interleave(N, dim=0)
            inp = torch.cat([x_rep, q_rep], dim=-1)
            preds = full_model.forward_sensor_batched(inp, sensor_ids, N).view(K, N)
            mins = preds.min(dim=1).values
            grad = torch.autograd.grad(
                mins.sum(), q_var, create_graph=False, retain_graph=False, only_inputs=True,
            )[0]
            vals = [float(v) for v in mins.detach().cpu().tolist()]
    if not bool(torch.isfinite(grad).all().item()):
        raise RuntimeError("per-sensor model returned non-finite q gradient")
    masks = sensor_masks[sensor_ids]  # (K, 7)
    return vals, (grad.detach() * masks)


@torch.no_grad()
def _eval_sensors_score_only(
    full_model,
    points: torch.Tensor,
    q_stack: torch.Tensor,
    sensor_ids: List[int],
) -> List[float]:
    K = len(sensor_ids)
    N = points.shape[0]
    if K == 1:
        inp = torch.cat([points, q_stack.reshape(1, 7).expand(N, -1)], dim=-1)
        pred = full_model.forward_sensor(inp, int(sensor_ids[0]))
        return [float(torch.min(pred).item())]
    x_rep = points.repeat(K, 1)
    q_rep = q_stack.reshape(K, 7).repeat_interleave(N, dim=0)
    inp = torch.cat([x_rep, q_rep], dim=-1)
    preds = full_model.forward_sensor_batched(inp, sensor_ids, N).view(K, N)
    return [float(v) for v in preds.min(dim=1).values.detach().cpu().tolist()]


def _proj_step_single(
    q: torch.Tensor,
    score: float,
    grad: torch.Tensor,
    q_min: torch.Tensor,
    q_max: torch.Tensor,
    damping: float,
    max_step_norm: float,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    g = grad.reshape(1, 7)
    gn2 = torch.sum(g * g, dim=-1, keepdim=True)
    gn2_v = float(gn2[0, 0].item())
    if not math.isfinite(gn2_v) or gn2_v < 1e-12:
        return q.detach(), {
            "degenerate": True,
            "grad_norm": math.sqrt(max(0.0, gn2_v)),
            "raw_step_norm": math.nan,
            "applied_step_norm": 0.0,
            "clipped": False,
            "joint_limit_clamped": False,
        }
    raw_step = float(score) * g / torch.clamp(gn2, min=1e-8)
    raw_norm = float(torch.linalg.vector_norm(raw_step[0]).item())
    scale = min(1.0, max_step_norm / max(raw_norm, 1e-8))
    applied = damping * (raw_step * scale)
    q_next, jc = _clamp_batch(q - applied, q_min, q_max)
    return q_next, {
        "degenerate": False,
        "grad_norm": math.sqrt(gn2_v),
        "raw_step_norm": raw_norm,
        "applied_step_norm": float(torch.linalg.vector_norm(applied[0]).item()),
        "clipped": bool(raw_norm > max_step_norm),
        "joint_limit_clamped": bool(jc[0].item()),
    }


def _ascent_step_single(
    q: torch.Tensor,
    grad: torch.Tensor,
    q_min: torch.Tensor,
    q_max: torch.Tensor,
    step_size: float,
    max_step_norm: float,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    g = grad.reshape(1, 7)
    gn = float(torch.linalg.vector_norm(g[0]).item())
    if not math.isfinite(gn) or gn < 1e-8:
        return q.detach(), {
            "degenerate": True,
            "grad_norm": gn,
            "applied_step_norm": 0.0,
            "joint_limit_clamped": False,
        }
    raw = step_size * (g / gn)
    raw_norm = float(torch.linalg.vector_norm(raw[0]).item())
    scale = min(1.0, max_step_norm / max(raw_norm, 1e-8))
    applied = raw * scale
    q_next, jc = _clamp_batch(q + applied, q_min, q_max)
    return q_next, {
        "degenerate": False,
        "grad_norm": gn,
        "applied_step_norm": float(torch.linalg.vector_norm(applied[0]).item()),
        "joint_limit_clamped": bool(jc[0].item()),
    }


def optimize_branches_batched(
    runtime,
    points: torch.Tensor,
    q_start: torch.Tensor,
    sensor_ids: List[int],
    initial_scores: Optional[List[float]] = None,
) -> List[Dict[str, object]]:
    """Optimize 1 or 2 branches in lockstep via PrivateTailCDF.forward_sensor_batched.

    Exact same mathematical steps, clamping, bisection, ascent, and fallback logic
    as PerSensorVisibilityRuntime._optimize_branch(geometry_guided=False).
    """
    K = len(sensor_ids)
    full_model = runtime.model.full_model
    q_min, q_max = runtime.q_min, runtime.q_max
    q0_single, init_clamped_t = _clamp_batch(q_start.detach().clone().reshape(1, 7), q_min, q_max)
    init_clamped = bool(init_clamped_t[0].item())

    if initial_scores is None:
        init_sc = _eval_sensors_score_only(full_model, points, q0_single.repeat(K, 1), sensor_ids)
    else:
        init_sc = [float(v) for v in initial_scores]

    # Per-branch state
    st: List[Dict[str, Any]] = []
    for k in range(K):
        s0 = init_sc[k]
        q_zero = None
        f_zero = math.nan
        root_src = "none"
        root_found = False
        if s0 >= 0.0:
            q_zero, f_zero, root_src = q0_single.clone(), s0, "initial_branch_positive"
        elif abs(s0) <= runtime.projection_epsilon_f:
            q_zero, f_zero, root_src, root_found = q0_single.clone(), s0, "initial_branch_tolerance", True
        st.append({
            "sid": int(sensor_ids[k]),
            "q": q0_single.clone(),
            "f_cur": s0,
            "grad_cur": None,  # cached gradient at current q
            "init_score": s0,
            "best_q": q0_single.clone(),
            "best_score": s0,
            "q_zero": q_zero,
            "f_zero": f_zero,
            "root_src": root_src,
            "root_found": root_found,
            "bracket": None,  # (qa, fa, qb, fb) if sign crossing found
            "proj_done": (q_zero is not None),
            "proj_hist_raw": [(0, s0, math.nan, None, None, None, init_clamped, q0_single)],
            "root_hist_raw": [],
            "asc_hist_raw": [],
        })

    # Phase A: Batched projection iterations (up to runtime.projection_iters)
    for iteration in range(1, runtime.projection_iters + 1):
        need_grad = [k for k in range(K) if not st[k]["proj_done"] and st[k]["grad_cur"] is None]
        if need_grad:
            qs_g = torch.cat([st[k]["q"] for k in need_grad], dim=0)
            sids_g = [st[k]["sid"] for k in need_grad]
            vals_g, grads_g = _eval_sensors_val_and_grad(full_model, points, qs_g, sids_g, runtime.sensor_masks)
            for i, k in enumerate(need_grad):
                st[k]["f_cur"] = vals_g[i]
                st[k]["grad_cur"] = grads_g[i : i + 1]

        stepped: List[Tuple[int, torch.Tensor, Dict[str, Any]]] = []
        for k in range(K):
            if st[k]["proj_done"]:
                continue
            q_next, diag = _proj_step_single(
                st[k]["q"], st[k]["f_cur"], st[k]["grad_cur"],
                q_min, q_max, runtime.projection_damping, runtime.projection_max_step_norm,
            )
            if diag["degenerate"]:
                st[k]["root_src"] = "degenerate_projection_gradient"
                st[k]["proj_done"] = True
                continue
            stepped.append((k, q_next, diag))

        if not stepped:
            break

        # Evaluate f_next (and grad_next if not on last iter, to avoid redundant eval on iter+1!)
        qs_n = torch.cat([qn for _, qn, _ in stepped], dim=0)
        sids_n = [st[k]["sid"] for k, _, _ in stepped]
        if iteration < runtime.projection_iters:
            f_nexts, g_nexts = _eval_sensors_val_and_grad(full_model, points, qs_n, sids_n, runtime.sensor_masks)
        else:
            f_nexts = _eval_sensors_score_only(full_model, points, qs_n, sids_n)
            g_nexts = None

        for i, (k, q_next, diag) in enumerate(stepped):
            fn = f_nexts[i]
            fc = st[k]["f_cur"]
            if fn > st[k]["best_score"]:
                st[k]["best_score"] = fn
                st[k]["best_q"] = q_next.clone()
            st[k]["proj_hist_raw"].append((
                iteration, fn, diag["grad_norm"], diag["raw_step_norm"],
                diag["applied_step_norm"], diag["clipped"], diag["joint_limit_clamped"], q_next,
            ))
            if fc * fn <= 0.0 and fc != fn:
                st[k]["bracket"] = (st[k]["q"].clone(), fc, q_next.clone(), fn)
                st[k]["root_src"] = "branch_sign_crossing_bisection"
                st[k]["root_found"] = True
                st[k]["proj_done"] = True
            elif abs(fn) <= runtime.projection_epsilon_f:
                st[k]["q_zero"] = q_next.detach()
                st[k]["f_zero"] = fn
                st[k]["root_src"] = "branch_projection_tolerance"
                st[k]["root_found"] = True
                st[k]["proj_done"] = True
                st[k]["q"] = q_next.detach()
                st[k]["f_cur"] = fn
                st[k]["grad_cur"] = g_nexts[i : i + 1] if g_nexts is not None else None
            else:
                st[k]["q"] = q_next.detach()
                st[k]["f_cur"] = fn
                st[k]["grad_cur"] = g_nexts[i : i + 1] if g_nexts is not None else None

    # Phase B: Batched bisection root refinement (no grad, up to runtime.root_refine_iters)
    bis_active: List[Dict[str, Any]] = []
    for k in range(K):
        if st[k]["bracket"] is not None:
            qa, fa, qb, fb = st[k]["bracket"]
            if abs(fa) <= abs(fb):
                bq, bf = qa.clone(), fa
            else:
                bq, bf = qb.clone(), fb
            bis_active.append({
                "k": k, "lo": qa, "flo": fa, "hi": qb, "fhi": fb,
                "best_q": bq, "best_f": bf, "done": False,
            })

    if bis_active:
        for b_iter in range(1, runtime.root_refine_iters + 1):
            live = [b for b in bis_active if not b["done"]]
            if not live:
                break
            mids = [0.5 * (b["lo"] + b["hi"]) for b in live]
            q_m = torch.cat(mids, dim=0)
            sids_m = [st[b["k"]]["sid"] for b in live]
            fms = _eval_sensors_score_only(full_model, points, q_m, sids_m)
            for b, mid, fm in zip(live, mids, fms):
                k = b["k"]
                st[k]["root_hist_raw"].append((b_iter, fm, mid))
                if abs(fm) < abs(b["best_f"]):
                    b["best_q"], b["best_f"] = mid.detach().clone(), fm
                if abs(fm) <= runtime.root_tolerance_f:
                    st[k]["q_zero"] = mid.detach()
                    st[k]["f_zero"] = fm
                    st[k]["grad_cur"] = None
                    b["done"] = True
                elif b["flo"] * fm <= 0.0:
                    b["hi"], b["fhi"] = mid.detach(), fm
                else:
                    b["lo"], b["flo"] = mid.detach(), fm
        for b in bis_active:
            k = b["k"]
            if not b["done"]:
                st[k]["q_zero"] = b["best_q"].detach()
                st[k]["f_zero"] = float(b["best_f"])
                st[k]["grad_cur"] = None

    # Phase C: Batched ascent (root-found branches: branch_ascent_steps; fallback: branch_fallback_ascent_steps)
    for k in range(K):
        if st[k]["q_zero"] is not None:
            st[k]["asc_fallback"] = False
            st[k]["asc_steps_max"] = runtime.branch_ascent_steps
            st[k]["q_vis"] = st[k]["q_zero"].clone()
            st[k]["f_vis"] = st[k]["f_zero"]
            # Check if cached grad matches q_vis (only true if q_zero == st[k]["q"] and grad_cur is set)
            if st[k]["grad_cur"] is not None and torch.equal(st[k]["q_zero"], st[k]["q"]):
                st[k]["asc_grad"] = st[k]["grad_cur"]
            else:
                st[k]["asc_grad"] = None
            st[k]["asc_done"] = (runtime.branch_ascent_steps <= 0)
        else:
            st[k]["asc_fallback"] = True
            st[k]["asc_steps_max"] = runtime.branch_fallback_ascent_steps
            st[k]["q_vis"] = st[k]["best_q"].clone()
            st[k]["f_vis"] = st[k]["best_score"]
            st[k]["best_sh_q"] = st[k]["q_vis"].clone()
            st[k]["best_sh_f"] = st[k]["best_score"]
            st[k]["asc_grad"] = st[k]["grad_cur"] if (st[k]["grad_cur"] is not None and torch.equal(st[k]["best_q"], st[k]["q"])) else None
            st[k]["asc_done"] = (runtime.branch_fallback_ascent_steps <= 0)

    max_asc = max((st[k]["asc_steps_max"] for k in range(K)), default=0)
    for step in range(1, max_asc + 1):
        live = [k for k in range(K) if not st[k]["asc_done"] and step <= st[k]["asc_steps_max"]]
        if not live:
            break
        need_g = [k for k in live if st[k]["asc_grad"] is None]
        if need_g:
            qs_g = torch.cat([st[k]["q_vis"] for k in need_g], dim=0)
            sids_g = [st[k]["sid"] for k in need_g]
            _, grads_g = _eval_sensors_val_and_grad(full_model, points, qs_g, sids_g, runtime.sensor_masks)
            for i, k in enumerate(need_g):
                st[k]["asc_grad"] = grads_g[i : i + 1]

        stepped = []
        for k in live:
            q_next, diag = _ascent_step_single(
                st[k]["q_vis"], st[k]["asc_grad"],
                q_min, q_max, runtime.branch_step_size, runtime.branch_max_step_norm,
            )
            if diag["degenerate"]:
                st[k]["asc_done"] = True
                continue
            stepped.append((k, q_next, diag))

        if not stepped:
            break

        # Need grad for next ascent step only for branches continuing to step+1
        need_next_g = [i for i, (k, _, _) in enumerate(stepped) if step < st[k]["asc_steps_max"]]
        qs_n = torch.cat([qn for _, qn, _ in stepped], dim=0)
        sids_n = [st[k]["sid"] for k, _, _ in stepped]
        if need_next_g:
            # Evaluate val+grad for all stepped (typically K=1 or 2) to reuse grad cleanly
            f_nexts, g_nexts = _eval_sensors_val_and_grad(full_model, points, qs_n, sids_n, runtime.sensor_masks)
        else:
            f_nexts = _eval_sensors_score_only(full_model, points, qs_n, sids_n)
            g_nexts = None

        for i, (k, q_next, diag) in enumerate(stepped):
            fn = f_nexts[i]
            st[k]["q_vis"] = q_next.detach()
            st[k]["f_vis"] = fn
            st[k]["asc_grad"] = g_nexts[i : i + 1] if g_nexts is not None else None
            st[k]["asc_hist_raw"].append((
                step, fn, diag["grad_norm"], diag["applied_step_norm"],
                diag["joint_limit_clamped"], st[k]["asc_fallback"], q_next,
            ))
            if not st[k]["asc_fallback"]:
                st[k]["best_score"] = max(st[k]["best_score"], fn)
            else:
                if fn > st[k]["best_sh_f"]:
                    st[k]["best_sh_f"] = fn
                    st[k]["best_sh_q"] = q_next.detach().clone()

    # Build exact output dicts (materialize .tolist() only once outside loops!)
    out_list: List[Dict[str, object]] = []
    q0_list = q0_single[0].detach().cpu().numpy().astype(float).tolist()
    for k in range(K):
        s = st[k]
        if not s["asc_fallback"]:
            q_vis = s["q_vis"]
            final_score = s["f_vis"]
            q_zero = s["q_zero"]
            f_zero = s["f_zero"]
            sol_mode = "branch_projection_root_ascent"
        else:
            q_vis = s["best_sh_q"]
            final_score = s["best_sh_f"]
            s["best_score"] = max(s["best_score"], s["best_sh_f"])
            q_zero = s["best_q"]
            f_zero = s["best_score"] if math.isnan(s["f_zero"]) else s["f_zero"]
            if s["root_src"] == "none":
                s["root_src"] = "branch_root_not_found"
            sol_mode = "branch_best_effort_ascent"

        proj_hist = []
        for row in s["proj_hist_raw"]:
            it, sc, gn, rn, an, cl, jc, qt = row
            if it == 0:
                proj_hist.append({
                    "iter": 0, "score": float(sc), "grad_norm": math.nan,
                    "joint_limit_clamped": bool(jc), "q": q0_list,
                })
            else:
                proj_hist.append({
                    "iter": int(it), "objective": "learned_visibility", "score": float(sc),
                    "grad_norm": float(gn), "raw_step_norm": float(rn), "applied_step_norm": float(an),
                    "algorithm_step_clipped": bool(cl), "joint_limit_clamped": bool(jc),
                    "q": qt[0].detach().cpu().numpy().astype(float).tolist(),
                })
        root_hist = [
            {"iter": int(it), "score": float(fm), "q": qt[0].detach().cpu().numpy().astype(float).tolist()}
            for it, fm, qt in s["root_hist_raw"]
        ]
        asc_hist = [
            {
                "step": int(stp), "score": float(fn), "grad_norm": float(gn),
                "applied_step_norm": float(an), "joint_limit_clamped": bool(jc),
                "fallback": bool(fb), "objective": "learned_visibility",
                "q": qt[0].detach().cpu().numpy().astype(float).tolist(),
            }
            for stp, fn, gn, an, jc, fb, qt in s["asc_hist_raw"]
        ]
        out_list.append({
            "sensor_id": s["sid"],
            "sensor_frame": DEFAULT_SENSOR_FRAMES[s["sid"]],
            "initial_score": float(s["init_score"]),
            "best_score": float(s["best_score"]),
            "final_score": float(final_score),
            "q_start": q0_list,
            "q_zero": q_zero[0].detach().cpu().numpy().astype(float).tolist(),
            "f_zero": float(f_zero),
            "q_candidate": q_vis[0].detach().cpu().numpy().astype(float).tolist(),
            "root_found": bool(s["root_found"]),
            "root_source": str(s["root_src"]),
            "solution_mode": sol_mode,
            "projection_history": proj_hist,
            "root_history": root_hist,
            "ascent_history": asc_hist,
        })
    return out_list


def run_stage1_union_fast(
    union_model,
    x: torch.Tensor,
    q0: torch.Tensor,
    f_init: float,
    grad_init: torch.Tensor,
    q_min: torch.Tensor,
    q_max: torch.Tensor,
    projection_iters: int,
    projection_damping: float,
    projection_epsilon_f: float,
    projection_max_step_norm: float,
    root_refine_iters: int,
    root_tolerance_f: float,
    ascent_steps: int,
    ascent_step_size: float,
    ascent_max_step_norm: float,
    shared_fallback_ascent_steps: int,
    math_eps: float,
    model_value_and_grad_q,
    learned_projection_step,
    learned_ascent_step,
) -> Dict[str, Any]:
    """Same-math accelerated Stage 1 union projection:
      - Reuses (f, grad) from previous step (eliminates 2x duplicate evals per iter)
      - Uses @torch.no_grad() forward_union during bisection (no wasted backward)
      - Reuses initial/final per-point values without extra model passes
    """
    def clamp(qt: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        out = torch.maximum(torch.minimum(qt, q_max[None, :]), q_min[None, :])
        return out, bool(torch.any(torch.abs(out - qt) > 1e-9).item())

    @torch.no_grad()
    def union_per_point(qt: torch.Tensor) -> np.ndarray:
        vals = union_model(torch.cat([x, qt.expand(x.shape[0], -1)], dim=-1)).reshape(-1)
        return vals.detach().cpu().numpy().astype(float)

    q = q0.clone()
    f_current = float(f_init)
    grad_current = grad_init
    best_q = q.clone()
    best_f = f_current
    proj_raw = [(0, f_current, float(torch.linalg.vector_norm(grad_current[0]).item()), None, None, None, False, q)]
    root_history: List[Dict[str, Any]] = []
    q_zero = None
    f_zero = math.nan
    root_source = "none"

    if f_current >= 0.0:
        q_zero, f_zero, root_source = q.clone(), f_current, "initial_shared_positive"
    elif abs(f_current) <= projection_epsilon_f:
        q_zero, f_zero, root_source = q.clone(), f_current, "initial_shared_tolerance"

    for iteration in range(1, projection_iters + 1):
        if q_zero is not None:
            break
        f_tensor = torch.tensor([f_current], device=x.device, dtype=torch.float32)
        q_next, diag = learned_projection_step(
            q=q, f=f_tensor, grad=grad_current,
            damping=projection_damping, max_step_norm=projection_max_step_norm, eps=math_eps,
        )
        q_next, joint_clamped = clamp(q_next)
        f_next_t, grad_next, _ = model_value_and_grad_q(x, q_next, union_model)
        f_next = float(f_next_t[0].item())
        if f_next > best_f:
            best_f = f_next
            best_q = q_next.clone()
        proj_raw.append((
            iteration, f_next, float(torch.linalg.vector_norm(grad_next[0]).item()),
            float(diag["raw_step_norm"][0].item()), float(diag["applied_step_norm"][0].item()),
            bool(diag["clipped"][0].item()), joint_clamped, q_next,
        ))
        if f_current * f_next <= 0.0 and f_current != f_next:
            # Exact bisection under @torch.no_grad() (same f_mid, zero wasted backward!)
            a, b = q.clone(), q_next.clone()
            f_a, f_b = f_current, f_next
            bq = a.clone() if abs(f_a) <= abs(f_b) else b.clone()
            bf = f_a if abs(f_a) <= abs(f_b) else f_b
            q_zero, f_zero = bq.detach(), float(bf)
            for bi in range(1, root_refine_iters + 1):
                mid = 0.5 * (a + b)
                fm = float(np.min(union_per_point(mid)))
                root_history.append({"iter": bi, "f": fm})
                if abs(fm) < abs(bf):
                    bq, bf = mid.clone(), fm
                if abs(fm) <= root_tolerance_f:
                    q_zero, f_zero = mid.detach(), fm
                    break
                if f_a * fm <= 0.0:
                    b, f_b = mid, fm
                else:
                    a, f_a = mid, fm
            else:
                q_zero, f_zero = bq.detach(), float(bf)
            root_source = "shared_sign_crossing_bisection"
            grad_current = None
            break
        if abs(f_next) <= projection_epsilon_f:
            q_zero, f_zero, root_source = q_next.detach(), f_next, "shared_projection_tolerance"
            q = q_next.detach()
            grad_current = grad_next
            break
        q = q_next.detach()
        f_current = f_next
        grad_current = grad_next

    asc_raw = []
    final_vals = None
    if q_zero is not None:
        q_vis = q_zero.clone()
        g_cur = grad_current if (grad_current is not None and torch.equal(q_zero, q)) else None
        for step in range(1, ascent_steps + 1):
            if g_cur is None:
                _, g_cur, _ = model_value_and_grad_q(x, q_vis, union_model)
            q_next, diag = learned_ascent_step(
                q=q_vis, grad=g_cur, step_size=ascent_step_size,
                max_step_norm=ascent_max_step_norm, eps=math_eps,
            )
            q_next, joint_clamped = clamp(q_next)
            q_vis = q_next.detach()
            if step < ascent_steps:
                fv_t, g_cur, _ = model_value_and_grad_q(x, q_vis, union_model)
                f_vis = float(fv_t[0].item())
                gn_vis = float(torch.linalg.vector_norm(g_cur[0]).item())
            else:
                final_vals = union_per_point(q_vis)
                f_vis = float(np.min(final_vals))
                gn_vis = math.nan
                g_cur = None
            asc_raw.append((step, f_vis, gn_vis, float(diag["applied_step_norm"][0].item()), joint_clamped, False, q_vis))
        solution_mode = "shared_projection_root_ascent"
    else:
        q_vis = best_q.clone()
        best_shared_q = q_vis.clone()
        best_shared_f = best_f
        g_cur = grad_current if (grad_current is not None and torch.equal(best_q, q)) else None
        for step in range(1, shared_fallback_ascent_steps + 1):
            if g_cur is None:
                _, g_cur, _ = model_value_and_grad_q(x, q_vis, union_model)
            q_next, diag = learned_ascent_step(
                q=q_vis, grad=g_cur, step_size=ascent_step_size,
                max_step_norm=ascent_max_step_norm, eps=math_eps,
            )
            q_next, joint_clamped = clamp(q_next)
            if step < shared_fallback_ascent_steps:
                fn_t, g_cur, _ = model_value_and_grad_q(x, q_next, union_model)
                f_next = float(fn_t[0].item())
                gn_next = float(torch.linalg.vector_norm(g_cur[0]).item())
            else:
                vals_last = union_per_point(q_next)
                f_next = float(np.min(vals_last))
                gn_next = math.nan
                g_cur = None
            asc_raw.append((step, f_next, gn_next, float(diag["applied_step_norm"][0].item()), joint_clamped, True, q_next))
            q_vis = q_next.detach()
            if f_next > best_shared_f:
                best_shared_f = f_next
                best_shared_q = q_vis.clone()
        q_vis = best_shared_q
        q_zero = best_q.clone()
        f_zero = float(best_f)
        root_source = "shared_root_not_found"
        solution_mode = "best_effort_max_min_ascent"

    initial_values = union_per_point(q0)
    if final_vals is None:
        final_vals = union_per_point(q_vis)

    proj_hist = []
    for it, fm, gn, rn, an, cl, jc, qt in proj_raw:
        if it == 0:
            proj_hist.append({"iter": 0, "f_min": fm, "grad_norm": gn, "q": qt[0].detach().cpu().numpy().astype(float).tolist()})
        else:
            proj_hist.append({
                "iter": it, "f_min": fm, "grad_norm": gn, "raw_step_norm": rn,
                "applied_step_norm": an, "algorithm_step_clipped": cl,
                "joint_limit_clamped": jc, "q": qt[0].detach().cpu().numpy().astype(float).tolist(),
            })
    asc_hist = []
    for stp, fm, gn, an, jc, fb, qt in asc_raw:
        row = {
            "step": stp, "f_min": fm, "grad_norm": gn, "applied_step_norm": an,
            "joint_limit_clamped": jc, "q": qt[0].detach().cpu().numpy().astype(float).tolist(),
        }
        if fb:
            row["fallback"] = True
        asc_hist.append(row)

    return {
        "q_zero": q_zero,
        "f_zero": float(f_zero),
        "q_vis": q_vis,
        "root_source": root_source,
        "solution_mode": solution_mode,
        "projection_history": proj_hist,
        "root_history": root_history,
        "ascent_history": asc_hist,
        "initial_values": initial_values,
        "final_values": final_vals,
    }
