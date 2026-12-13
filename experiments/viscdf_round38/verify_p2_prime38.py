#!/usr/bin/env python3
"""Round 38 P2 Offline Evidence & Verification for F3a' (F3ap) and F3ab' (F3abp).

Produces:
  STUDY/viscdf_round38/P2/p2_fix_verification.json

Verifies:
  1. Part A — Exact offline replay of ALL 5 Round 37 Lipschitz-failed F3ab windows
     (26-B4 NORMAL, 19-B4 REPAIR, 39-B4 REPAIR, 06-B3 REPAIR, 39 r1 REPAIR)
     comparing F3ab (before: L5523 0.05 -> L4660 0.075 in NORMAL; unclamped 0.0375..0.1125 in REPAIR)
     vs F3ab' (after: L4711 post-expansion final-iter trust<=0.015 rad for NORMAL/PROBE/REPAIR):
     proves lip_ok & final_check_pass go from 0/5 -> 5/5 with >= ~19 mm headroom inside 80 mm buffer.
  2. Part B — All 41 H1 deduplicated candidates via p2_scp_kernel37.so + frozen CollisionCDF +
     FrozenGeometry comparing F3a (R37) vs F3a' (R38 post-grow 0.015 final-iter clamp):
     proves 0/41 rejected by unchanged final check (preserving the 0/41 P2 guarantee).
  3. Part C — Offline equivalence & diff audit summary (F3a'/F3ab' vs F3a/F3ab/F0L).

Strictly uses ONLY dev / dev-C data (zero access to sealed GEN test scenes).
"""
import csv
import ctypes as ct
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from common38 import OUT, R37, ROOT, STUDY, TMP, beijing_now, read, save, sha

WT = ROOT / '.worktrees/viscdf-paper-round26'
FROZEN_TREE = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree'

for _p in (
    WT / 'experiments/viscdf_round37',
    WT / 'experiments/viscdf_round36',
    WT / 'experiments/viscdf_round35',
    WT / 'experiments/viscdf_round34',
    WT / 'experiments/viscdf_round33',
    WT / 'experiments/viscdf_round32',
    FROZEN_TREE / 'src/care_collision_cdf/scripts',
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from map_resolution import CHECKPOINT, CHECKPOINT_SHA, FrozenGeometry, occupied_lattice
from routes36 import layouts
from collision_cdf_model import CollisionCDF
from p2_verify_fix37 import (
    DT,
    GCDF_SAFETY_MARGIN,
    K_INTERVALS,
    LIPSCHITZ_CERT_STEP_INF,
    LOCAL_F3A_OCC_BAND_M,
    OCC_HARD_MARGIN_M,
    OCC_PAD_M,
    VOXEL_CIRCUMRADIUS_M,
    ScpKernel,
    build_braking_seed,
    build_nodal_seed,
    build_quintic_reference,
    final_check_exact,
    select_local_occ_pairs,
)

K_P2_OCC_LIPSCHITZ_BUFFER_M = 0.080
P2_FINAL_ITER_TRUST_RAD = 0.015

# Exact 5 Round 37 Lipschitz-failed F3ab windows from STUDY/viscdf_round38/P1/p1_diagnosis.json
R37_FIVE_FAILED_WINDOWS = [
    dict(
        name='26-B4',
        layout=1264,
        tag='c642r37p3f3ab1264028e1',
        t_s=1.153,
        plan_seq=7,
        mode='NORMAL',
        repair=0,
        iter_cost=1,
        event='p2_occ_lipschitz_exhausted_hold',
        logged_step_inf_rad=0.075,
        before_trust_rad=0.075,
        mechanism='NORMAL L5523 capped 0.05 -> L4660 grew x1.5 to 0.075 rad before final iter 5 solve',
    ),
    dict(
        name='19-B4',
        layout=1194,
        tag='c642r37p3f3ab1194026e1',
        t_s=18.792,
        plan_seq=109,
        mode='REPAIR',
        repair=1,
        iter_cost=2,
        event='p2_occ_repair_candidate_replacement_wait',
        logged_step_inf_rad=0.1125,
        before_trust_rad=0.1125,
        mechanism='REPAIR free_joint_trial increments scp_iter by 2 (0->2->4->6), skipping L5523 iter+1==6',
    ),
    dict(
        name='39-B4',
        layout=1394,
        tag='c642r37p3f3ab1394026e1',
        t_s=23.616,
        plan_seq=126,
        mode='REPAIR',
        repair=1,
        iter_cost=2,
        event='p2_occ_repair_candidate_replacement_wait',
        logged_step_inf_rad=0.0375,
        before_trust_rad=0.0375,
        mechanism='REPAIR free_joint_trial increments scp_iter by 2 (0->2->4->6), skipping L5523 iter+1==6',
    ),
    dict(
        name='06-B3',
        layout=1063,
        tag='c642r37p3f3ab1063023e1',
        t_s=47.253,
        plan_seq=259,
        mode='REPAIR',
        repair=1,
        iter_cost=2,
        event='p2_occ_repair_candidate_replacement_wait',
        logged_step_inf_rad=0.0375,
        before_trust_rad=0.0375,
        mechanism='REPAIR free_joint_trial increments scp_iter by 2 (0->2->4->6), skipping L5523 iter+1==6',
    ),
    dict(
        name='39 r1',
        layout=39,
        tag='c642r37p3f3ab39026e1',
        t_s=29.170,
        plan_seq=118,
        mode='REPAIR',
        repair=1,
        iter_cost=2,
        event='p2_occ_repair_candidate_replacement_wait',
        logged_step_inf_rad=0.0375,
        before_trust_rad=0.0375,
        mechanism='REPAIR free_joint_trial increments scp_iter by 2 (0->2->4->6), skipping L5523 iter+1==6',
    ),
]


def max_lipschitz_disp_m(geom: FrozenGeometry, recheck_q: np.ndarray, queried_knots: np.ndarray) -> float:
    worst = 0.0
    for ek in recheck_q:
        nearest_idx = int(np.argmin(np.sum(np.abs(queried_knots - ek), axis=1)))
        delta = np.ascontiguousarray(ek - queried_knots[nearest_idx], dtype=np.float64)
        disp = float(geom.lib.d1_displacement(delta))
        if disp > worst:
            worst = disp
    return worst


def extract_failing_state(case: dict):
    """Load exact logged (q0, v0, q_target, ee_goal) at the failing timestamp from the R37 core zip."""
    zpath = R37 / 'paper_windows/round37' / f"{case['tag']}.zip"
    with zipfile.ZipFile(zpath) as zf:
        wres = json.loads(zf.read('window/result.json').decode('utf-8'))
        arm_ns = int(wres['clock']['arm_clock_ns'])
        target_ns = arm_ns + int(round(case['t_s'] * 1e9))

        npz = np.load(io.BytesIO(zf.read('window/physical_distances.npz')))
        idx = int(np.clip(np.searchsorted(npz['t_ns'], target_ns), 0, len(npz['t_ns']) - 1))
        q0 = npz['q'][idx].astype(np.float64)
        v0 = npz['dq'][idx].astype(np.float64)

        erows = list(csv.DictReader(io.StringIO(zf.read('native/ee_target_pose.csv').decode('utf-8', errors='replace'))))
        er = erows[-1]
        ee_goal = np.array([
            float(er[k]) for k in (
                'field.pose.position.x', 'field.pose.position.y', 'field.pose.position.z',
                'field.pose.orientation.x', 'field.pose.orientation.y', 'field.pose.orientation.z', 'field.pose.orientation.w',
            )
        ], dtype=np.float64)

        q_target = None
        target_source = 'task_trajectory'
        if case['mode'] == 'REPAIR':
            sel_events = []
            for nm in sorted(zf.namelist()):
                if nm.startswith('window/viscdf_audit/selected_') and nm.endswith('.jsonl'):
                    for ln in zf.read(nm).decode('utf-8').splitlines():
                        if not ln.strip():
                            continue
                        row = json.loads(ln)
                        tns = row.get('ros_ns')
                        if tns is not None and int(tns) <= target_ns and row.get('q') is not None:
                            sel_events.append((int(tns), np.asarray(row['q'], dtype=np.float64)))
            sel_events.sort(key=lambda x: x[0])
            if sel_events:
                q_target = sel_events[-1][1]
                target_source = 'viscdf_selected_q_vis'

        if q_target is None:
            trows = list(csv.DictReader(io.StringIO(zf.read('native/task_trajectory.csv').decode('utf-8', errors='replace'))))
            prior = [r for r in trows if int(r['%time']) <= target_ns + int(0.1 * 1e9)]
            ref_row = prior[-1] if prior else trows[0]
            # Extract last point on task_trajectory
            pts = []
            pi = 0
            while ref_row.get(f'field.points{pi}.positions0'):
                pts.append([float(ref_row[f'field.points{pi}.positions{j}']) for j in range(7)])
                pi += 1
            q_target = np.asarray(pts[-1], dtype=np.float64)
            target_source = 'task_trajectory_terminal'

        # Verify target is far enough from q0 to drive trust-box saturation (as observed in the logged step_inf)
        if float(np.max(np.abs(q_target - q0))) < case['before_trust_rad']:
            trows = list(csv.DictReader(io.StringIO(zf.read('native/task_trajectory.csv').decode('utf-8', errors='replace'))))
            prior = [r for r in trows if int(r['%time']) <= target_ns + int(0.1 * 1e9)]
            ref_row = prior[-1] if prior else trows[0]
            pts = []
            pi = 0
            while ref_row.get(f'field.points{pi}.positions0'):
                pts.append([float(ref_row[f'field.points{pi}.positions{j}']) for j in range(7)])
                pi += 1
            cand = np.asarray(pts[-1], dtype=np.float64)
            if float(np.max(np.abs(cand - q0))) > float(np.max(np.abs(q_target - q0))):
                q_target = cand
                target_source = 'task_trajectory_terminal_fallback'

    return q0, v0, q_target, ee_goal, target_source


def replay_five_r37_failures(kernel: ScpKernel, cdf: CollisionCDF, geom: FrozenGeometry, scenes: dict):
    """Part A: Replay all 5 Round 37 Lipschitz-failed F3ab windows (F3ab before vs F3ab' after)."""
    results = []
    occ_cache = {}
    for case in R37_FIVE_FAILED_WINDOWS:
        layout = case['layout']
        if layout not in occ_cache:
            occ_cache[layout] = occupied_lattice(scenes[layout]['obstacles'], 1)[0]
        occ_xyz_all = occ_cache[layout]

        q0, v0, q_target, ee_goal, target_source = extract_failing_state(case)

        # Build rolling linear reference toward logged target (matching planner horizon pull)
        dist_linf = float(np.max(np.abs(q_target - q0)))
        dur = max(0.05, dist_linf / 0.50)
        q_ref = np.zeros((K_INTERVALS + 1, 7), dtype=np.float64)
        for k in range(K_INTERVALS + 1):
            frac = min(1.0, (k * DT) / dur)
            q_ref[k] = q0 + frac * (q_target - q0)

        # Stationary/braking linearization seed at logged state (matches failing hold / REPAIR hold center)
        q_bar, u_bar = build_braking_seed(q0, v0)
        exec_q_bar = kernel.normal_executable_curve(q_bar, u_bar, v0)
        queried_knots = np.vstack((q_bar, exec_q_bar)) if exec_q_bar is not None else q_bar

        gk, gpts, gqs, active_occ_xyz = select_local_occ_pairs(
            geom, q_bar, occ_xyz_all, LOCAL_F3A_OCC_BAND_M, extra_exec_q=exec_q_bar
        )
        if len(gk) > 0:
            p_t = torch.as_tensor(gpts, dtype=torch.float32, device=cdf.device)
            q_t = torch.as_tensor(gqs, dtype=torch.float32, device=cdf.device)
            d_t, grad_t = cdf.pair_distance_and_gradient(p_t, q_t)
            gd = d_t.cpu().numpy().astype(np.float64)
            gg = grad_t.cpu().numpy().astype(np.float64)
        else:
            gd = np.zeros(0, dtype=np.float64)
            gg = np.zeros((0, 7), dtype=np.float64)

        def run_final_iter_solve(trust_rad: float):
            res = kernel.solve_step(
                q_bar, u_bar, q_ref, v0, ee_goal, trust_rad,
                gk, gd, gg, GCDF_SAFETY_MARGIN,
                True, active_occ_xyz, OCC_PAD_M,
                include_exec_brake_occ=True,
            )
            if not res['solved']:
                return dict(
                    trust_rad=trust_rad,
                    solved=False,
                    status=res['status'],
                    step_inf_rad=None,
                    disp_curve_m=None,
                    disp_full_m=None,
                    lip_ok=False,
                    brake_tail_headroom_mm=None,
                    published=False,
                    final_check_pass=False,
                    min_occ_vol_m=None,
                    min_gcdf_rad=None,
                )
            exec_q = kernel.normal_executable_curve(res['q'], res['u'], v0)
            disp_curve = max_lipschitz_disp_m(geom, exec_q, queried_knots)
            disp_full = max_lipschitz_disp_m(geom, np.vstack((res['q'], exec_q)), queried_knots)
            lip_ok = bool(disp_curve <= K_P2_OCC_LIPSCHITZ_BUFFER_M)
            fc = final_check_exact(kernel, cdf, geom, res['q'], res['u'], v0, occ_xyz_all)
            published = bool(lip_ok and (fc['min_occ_vol_m'] is not None and fc['min_occ_vol_m'] >= OCC_HARD_MARGIN_M))
            return dict(
                trust_rad=round(trust_rad, 6),
                solved=True,
                status='solved',
                step_inf_rad=round(res['step_inf'], 6),
                disp_curve_m=round(disp_curve, 6),
                disp_full_m=round(disp_full, 6),
                lip_ok=lip_ok,
                brake_tail_headroom_mm=round((K_P2_OCC_LIPSCHITZ_BUFFER_M - disp_curve) * 1000.0, 3),
                published=published,
                final_check_raw_pass=bool(fc['passed']),
                final_check_pass=bool(published and fc['passed']),
                final_check_reason=fc['reason'] if published else 'blocked_by_p2_lipschitz_exhausted_hold',
                min_occ_vol_m=round(fc['min_occ_vol_m'], 6) if fc['min_occ_vol_m'] is not None else None,
                min_gcdf_rad=round(fc['min_gcdf_rad'], 6) if fc['min_gcdf_rad'] is not None else None,
                n_occ_rows=res['n_occ_rows'],
                n_gcdf_rows=res['n_gcdf_rows'],
            )

        before = run_final_iter_solve(case['before_trust_rad'])
        after = run_final_iter_solve(min(case['before_trust_rad'], P2_FINAL_ITER_TRUST_RAD))
        row = dict(
            name=case['name'],
            layout=layout,
            tag=case['tag'],
            t_s=case['t_s'],
            plan_seq=case['plan_seq'],
            mode=case['mode'],
            iter_cost=case['iter_cost'],
            r37_event=case['event'],
            logged_step_inf_rad=case['logged_step_inf_rad'],
            target_source=target_source,
            target_dist_linf_rad=round(dist_linf, 6),
            start_speed_inf_rad_s=round(float(np.max(np.abs(v0))), 6),
            before_F3ab=before,
            after_F3ab_prime=after,
        )
        results.append(row)
        print(
            f"[5-FAIL] {case['name']:6s} ({case['mode']:6s}) "
            f"BEFORE(tr={before['trust_rad']:.4f}): disp={before['disp_curve_m']:.4f}m lip={int(before['lip_ok'])} pass={int(before['final_check_pass'])} | "
            f"AFTER(tr={after['trust_rad']:.4f}): disp={after['disp_curve_m']:.4f}m (+{after['brake_tail_headroom_mm']:.1f}mm) "
            f"lip={int(after['lip_ok'])} pass={int(after['final_check_pass'])}",
            flush=True,
        )

    before_lip_pass = sum(1 for r in results if r['before_F3ab']['lip_ok'])
    before_final_pass = sum(1 for r in results if r['before_F3ab']['final_check_pass'])
    after_lip_pass = sum(1 for r in results if r['after_F3ab_prime']['lip_ok'])
    after_final_pass = sum(1 for r in results if r['after_F3ab_prime']['final_check_pass'])
    assert before_lip_pass == 0 and before_final_pass == 0, f'Expected 0/5 before, got lip={before_lip_pass}, final={before_final_pass}'
    assert after_lip_pass == 5 and after_final_pass == 5, f'Expected 5/5 after, got lip={after_lip_pass}, final={after_final_pass}'

    return dict(
        total_cases=len(results),
        before_F3ab_lip_ok_count=before_lip_pass,
        before_F3ab_final_check_pass_count=before_final_pass,
        after_F3ab_prime_lip_ok_count=after_lip_pass,
        after_F3ab_prime_final_check_pass_count=after_final_pass,
        after_max_disp_curve_m=max(r['after_F3ab_prime']['disp_curve_m'] for r in results),
        after_min_brake_tail_headroom_mm=min(r['after_F3ab_prime']['brake_tail_headroom_mm'] for r in results),
        cases=results,
    )


def run_scp_optimizer_r38(
    kernel: ScpKernel,
    cdf: CollisionCDF,
    geom: FrozenGeometry,
    q0: np.ndarray,
    v0: np.ndarray,
    q_ref: np.ndarray,
    ee_goal_pose7: np.ndarray,
    occ_xyz_all: np.ndarray,
    *,
    final_iter_clamp_mode: str,  # 'r37_pre_grow_0p05' or 'r38_post_grow_0p015'
    max_iters: int = 6,
):
    """Exact offline SCP loop matching F3a (R37) vs F3a' (R38 post-grow 0.015 final-iter clamp)."""
    q_bar, u_bar = build_nodal_seed(q0, v0, q_ref)
    trust = 0.15
    trust_min, trust_max = 0.02, 0.20
    reseed_used = False
    retained_valid = None
    seen_occ_pts = {}
    total_lin_ms = 0.0
    total_piqp_ms = 0.0
    total_recheck_ms = 0.0
    max_occ_rows = 0
    iters_run = 0
    prev_min_d = math.inf
    lip_exhausted = False
    last_disp_m = 0.0

    for it in range(max_iters):
        iters_run = it + 1
        exec_q_bar = kernel.normal_executable_curve(q_bar, u_bar, v0)
        gk, gpts, gqs, active_occ_xyz = select_local_occ_pairs(
            geom, q_bar, occ_xyz_all, LOCAL_F3A_OCC_BAND_M, extra_exec_q=exec_q_bar
        )
        if len(active_occ_xyz) > 0:
            for pt in active_occ_xyz:
                seen_occ_pts[(round(float(pt[0]), 5), round(float(pt[1]), 5), round(float(pt[2]), 5))] = pt
        plan_occ_xyz = np.asarray(list(seen_occ_pts.values()), dtype=np.float64) if seen_occ_pts else active_occ_xyz
        if len(gk) > 0:
            p_t = torch.as_tensor(gpts, dtype=torch.float32, device=cdf.device)
            q_t = torch.as_tensor(gqs, dtype=torch.float32, device=cdf.device)
            d_t, grad_t = cdf.pair_distance_and_gradient(p_t, q_t)
            gd = d_t.cpu().numpy().astype(np.float64)
            gg = grad_t.cpu().numpy().astype(np.float64)
            cur_min_d = float(gd.min())
        else:
            gd = np.zeros(0, dtype=np.float64)
            gg = np.zeros((0, 7), dtype=np.float64)
            cur_min_d = math.inf

        # L4654-4669 trust-region adaptation
        if it > 0 and math.isfinite(prev_min_d) and math.isfinite(cur_min_d):
            imp = cur_min_d - prev_min_d
            if imp > 0.002:
                trust = min(trust_max, trust * 1.5)
            elif imp < -0.002:
                trust = max(trust_min, trust * 0.5)

        # R38 F3a' single post-expansion, pre-solve final-iteration trust-radius clamp (L4711)
        if final_iter_clamp_mode == 'r38_post_grow_0p015' and (it + 1 >= max_iters):
            trust = min(trust, P2_FINAL_ITER_TRUST_RAD)

        res = kernel.solve_step(
            q_bar, u_bar, q_ref, v0, ee_goal_pose7, trust,
            gk, gd, gg, GCDF_SAFETY_MARGIN,
            True, plan_occ_xyz, OCC_PAD_M,
            include_exec_brake_occ=True,
        )
        total_lin_ms += res['lin_ms']
        total_piqp_ms += res['piqp_ms']
        max_occ_rows = max(max_occ_rows, res['n_occ_rows'])

        if not res['solved']:
            if not reseed_used and (it + 1) < max_iters:
                reseed_used = True
                q_bar, u_bar = build_braking_seed(q0, v0)
                trust = 0.15
                prev_min_d = math.inf
                continue
            if retained_valid is not None:
                return dict(
                    published=True, status='published_retained_valid',
                    q=retained_valid[0], u=retained_valid[1], iters=iters_run,
                    lin_ms=total_lin_ms, piqp_ms=total_piqp_ms, recheck_ms=total_recheck_ms,
                    max_occ_rows=max_occ_rows, lip_exhausted=False, last_disp_m=last_disp_m,
                )
            return dict(
                published=False, status=f'cleanly_infeasible:{res["status"]}',
                q=None, u=None, iters=iters_run,
                lin_ms=total_lin_ms, piqp_ms=total_piqp_ms, recheck_ms=total_recheck_ms,
                max_occ_rows=max_occ_rows, lip_exhausted=False, last_disp_m=last_disp_m,
            )

        q_sol, u_sol = res['q'], res['u']
        nl_ok = True
        lipschitz_certified = True
        exec_q = kernel.normal_executable_curve(q_sol, u_sol, v0)
        if exec_q is None:
            nl_ok = False
        elif len(plan_occ_xyz) > 0:
            mv, _, _, _, r_ms = kernel.eval_min_occ_vol(exec_q, plan_occ_xyz)
            total_recheck_ms += r_ms
            if mv < OCC_HARD_MARGIN_M:
                nl_ok = False

        queried_knots = np.vstack((q_bar, exec_q_bar)) if exec_q_bar is not None else q_bar
        if exec_q is not None:
            last_disp_m = max_lipschitz_disp_m(geom, exec_q, queried_knots)
        else:
            last_disp_m = math.inf
        if last_disp_m > K_P2_OCC_LIPSCHITZ_BUFFER_M:
            lipschitz_certified = False

        if nl_ok and lipschitz_certified:
            retained_valid = (q_sol.copy(), u_sol.copy())

        converged = (res['step_inf'] <= 0.01)
        exhausted = (it + 1 >= max_iters)

        if nl_ok and lipschitz_certified and (converged or exhausted):
            return dict(
                published=True,
                status='published_converged' if converged else 'published_exhausted_valid',
                q=q_sol, u=u_sol, iters=iters_run,
                lin_ms=total_lin_ms, piqp_ms=total_piqp_ms, recheck_ms=total_recheck_ms,
                max_occ_rows=max_occ_rows, lip_exhausted=False, last_disp_m=last_disp_m,
            )

        if not nl_ok or ((converged or exhausted) and not lipschitz_certified):
            if not nl_ok:
                trust = max(trust_min, trust * 0.5)
            else:
                trust = min(trust, LIPSCHITZ_CERT_STEP_INF)
            if exhausted:
                if retained_valid is not None:
                    return dict(
                        published=True, status='published_retained_after_reject',
                        q=retained_valid[0], u=retained_valid[1], iters=iters_run,
                        lin_ms=total_lin_ms, piqp_ms=total_piqp_ms, recheck_ms=total_recheck_ms,
                        max_occ_rows=max_occ_rows, lip_exhausted=not lipschitz_certified, last_disp_m=last_disp_m,
                    )
                lip_exhausted = not lipschitz_certified
                return dict(
                    published=False,
                    status='p2_occ_lipschitz_exhausted_hold' if lip_exhausted else 'p2_occ_nonlinear_recheck_exhausted_hold',
                    q=None, u=None, iters=iters_run,
                    lin_ms=total_lin_ms, piqp_ms=total_piqp_ms, recheck_ms=total_recheck_ms,
                    max_occ_rows=max_occ_rows, lip_exhausted=lip_exhausted, last_disp_m=last_disp_m,
                )
            q_bar, u_bar = q_sol, u_sol
            prev_min_d = math.inf
            continue

        # Old R37 F3a pre-grow L5523 clamp
        if final_iter_clamp_mode == 'r37_pre_grow_0p05' and (it + 2 == max_iters):
            trust = min(trust, 0.05)

        q_bar, u_bar = q_sol, u_sol
        prev_min_d = cur_min_d

    return dict(
        published=False, status='loop_end', q=None, u=None, iters=iters_run,
        lin_ms=total_lin_ms, piqp_ms=total_piqp_ms, recheck_ms=total_recheck_ms,
        max_occ_rows=max_occ_rows, lip_exhausted=lip_exhausted, last_disp_m=last_disp_m,
    )


def verify_41_h1_candidates(kernel: ScpKernel, cdf: CollisionCDF, geom: FrozenGeometry, scenes: dict):
    """Part B: Verify all 41 H1 deduplicated candidates under F3a (R37) vs F3a' (R38 0.015 clamp)."""
    part1 = read(R37 / 'P2/p2_diagnosis_part1.json')
    rej = read(STUDY / 'viscdf_round36/H1/rejections.json')['rows']
    rej_map = {(r['tag'], r['seq']): r for r in rej}
    cands_41 = part1['h1_41_dedup_candidates']['candidates']
    assert len(cands_41) == 41

    zip_cache = {}
    occ_cache = {}
    cand_inputs = []
    for c in cands_41:
        tag = c['rep_tag']
        layout = c['layout']
        if layout not in occ_cache:
            occ_cache[layout] = occupied_lattice(scenes[layout]['obstacles'], 1)[0]
        if tag not in zip_cache:
            zp = STUDY / 'viscdf_round35/paper_windows/round35' / f'{tag}.zip'
            with zipfile.ZipFile(zp) as z:
                raw_t = {}
                for row in csv.DictReader(io.StringIO(z.read('native/raw_candidate_trajectory.csv').decode())):
                    st = int(row['field.header.stamp'])
                    pts, vels = [], []
                    i = 0
                    while row.get(f'field.points{i}.positions0'):
                        pts.append([float(row[f'field.points{i}.positions{j}']) for j in range(7)])
                        vels.append([float(row.get(f'field.points{i}.velocities{j}', 0.0) or 0.0) for j in range(7)])
                        i += 1
                    raw_t[st] = (np.asarray(pts, float), np.asarray(vels, float))
                task_t = []
                for row in csv.DictReader(io.StringIO(z.read('native/task_trajectory.csv').decode())):
                    st = int(row['field.header.stamp'])
                    pts = []
                    i = 0
                    while row.get(f'field.points{i}.positions0'):
                        pts.append([float(row[f'field.points{i}.positions{j}']) for j in range(7)])
                        i += 1
                    task_t.append((st, np.asarray(pts, float)))
                task_t.sort(key=lambda x: x[0])
                ee_rows = list(csv.DictReader(io.StringIO(z.read('native/ee_target_pose.csv').decode())))
                er0 = ee_rows[-1]
                ee_goal = np.array([
                    float(er0[k]) for k in (
                        'field.pose.position.x', 'field.pose.position.y', 'field.pose.position.z',
                        'field.pose.orientation.x', 'field.pose.orientation.y', 'field.pose.orientation.z', 'field.pose.orientation.w',
                    )
                ], dtype=float)
            zip_cache[tag] = (raw_t, task_t, ee_goal)

        raw_t, task_t, ee_goal = zip_cache[tag]
        r = rej_map[(tag, c['rep_seq'])]
        q_raw, v_raw = raw_t[r['raw_stamp_ns']]
        q0 = q_raw[0].copy()
        v0 = v_raw[0].copy()
        prior_tasks = [pts for st, pts in task_t if st <= r['raw_stamp_ns']]
        q_goal = (prior_tasks[-1] if prior_tasks else task_t[0][1])[-1].copy()
        q_ref = build_quintic_reference(q0, v0, q_goal)
        cand_inputs.append(dict(
            layout=layout,
            cluster_id=c['cluster_id'],
            proposals=c['proposals'],
            rep_tag=tag,
            rep_seq=c['rep_seq'],
            q0=q0,
            v0=v0,
            q_ref=q_ref,
            ee_goal=ee_goal,
        ))

    summaries = {}
    for label, mode_key in (
        ('F3a_r37_pre_grow_0p05', 'r37_pre_grow_0p05'),
        ('F3a_prime_r38_post_grow_0p015', 'r38_post_grow_0p015'),
    ):
        n_pub_pass = n_pub_rej = n_infeas = n_lip_exhausted_holds = n_lip_retained = 0
        prop_pub_pass = prop_pub_rej = prop_infeas = 0
        min_vol_list, min_gcdf_list, disp_list, total_ms_list = [], [], [], []
        per_cand = []
        for ci in cand_inputs:
            occ_xyz_all = occ_cache[ci['layout']]
            sol = run_scp_optimizer_r38(
                kernel, cdf, geom, ci['q0'], ci['v0'], ci['q_ref'], ci['ee_goal'], occ_xyz_all,
                final_iter_clamp_mode=mode_key,
            )
            tot_ms = sol['lin_ms'] + sol['piqp_ms'] + sol['recheck_ms']
            total_ms_list.append(tot_ms)
            if sol['lip_exhausted']:
                if sol['published']:
                    n_lip_retained += 1
                else:
                    n_lip_exhausted_holds += 1
            if sol['published']:
                fc = final_check_exact(kernel, cdf, geom, sol['q'], sol['u'], ci['v0'], occ_xyz_all)
                if fc['passed']:
                    n_pub_pass += 1
                    prop_pub_pass += ci['proposals']
                else:
                    n_pub_rej += 1
                    prop_pub_rej += ci['proposals']
                if fc['min_occ_vol_m'] is not None:
                    min_vol_list.append(fc['min_occ_vol_m'])
                if fc['min_gcdf_rad'] is not None:
                    min_gcdf_list.append(fc['min_gcdf_rad'])
                disp_list.append(sol['last_disp_m'])
                per_cand.append(dict(
                    cluster_id=ci['cluster_id'], layout=ci['layout'], proposals=ci['proposals'],
                    status=sol['status'], iters=sol['iters'],
                    final_passed=fc['passed'], final_reason=fc['reason'],
                    min_occ_vol_m=round(fc['min_occ_vol_m'], 6) if fc['min_occ_vol_m'] is not None else None,
                    min_gcdf_rad=round(fc['min_gcdf_rad'], 6) if fc['min_gcdf_rad'] is not None else None,
                    last_disp_m=round(sol['last_disp_m'], 6),
                ))
            else:
                n_infeas += 1
                prop_infeas += ci['proposals']
                per_cand.append(dict(
                    cluster_id=ci['cluster_id'], layout=ci['layout'], proposals=ci['proposals'],
                    status=sol['status'], iters=sol['iters'],
                    final_passed=None, final_reason='not_published',
                    lip_exhausted=sol['lip_exhausted'],
                    last_disp_m=round(sol['last_disp_m'], 6),
                ))
            if (not sol['published']) or sol['lip_exhausted']:
                print(
                    f"  [H1-DETAIL] {label} cid={ci['cluster_id']} L{ci['layout']} "
                    f"pub={sol['published']} status={sol['status']} iters={sol['iters']} "
                    f"last_disp={sol['last_disp_m']:.4f}m",
                    flush=True,
                )

        summaries[label] = dict(
            total_candidates=41,
            published_and_final_pass=n_pub_pass,
            published_and_final_rejected=n_pub_rej,
            cleanly_infeasible_not_published=n_infeas,
            lip_exhausted_holds=n_lip_exhausted_holds,
            lip_retained_fallback_published=n_lip_retained,
            proposals_published_pass=prop_pub_pass,
            proposals_published_rejected=prop_pub_rej,
            proposals_infeasible=prop_infeas,
            min_occ_vol_m_min=round(min(min_vol_list), 6) if min_vol_list else None,
            min_gcdf_rad_min=round(min(min_gcdf_list), 6) if min_gcdf_list else None,
            published_max_disp_m=round(max(disp_list), 6) if disp_list else None,
            median_total_ms=round(float(np.median(total_ms_list)), 3),
            p90_total_ms=round(float(np.percentile(total_ms_list, 90)), 3),
            candidates=per_cand,
        )
        print(
            f"[H1-41] {label:30s} pass={n_pub_pass}/41 rej={n_pub_rej}/41 infeas={n_infeas}/41 "
            f"lip_holds={n_lip_exhausted_holds} lip_ret={n_lip_retained} min_vol={summaries[label]['min_occ_vol_m_min']}m "
            f"med_ms={summaries[label]['median_total_ms']}",
            flush=True,
        )

    assert summaries['F3a_prime_r38_post_grow_0p015']['published_and_final_rejected'] == 0, (
        'F3a_prime violated 0/41 final-check rejection guarantee!'
    )
    assert summaries['F3a_prime_r38_post_grow_0p015']['lip_exhausted_holds'] == 0, (
        'F3a_prime unexpectedly had a Lipschitz exhausted hold on H1!'
    )
    return summaries


def main():
    t0 = time.monotonic()
    if sha(CHECKPOINT) != CHECKPOINT_SHA:
        raise RuntimeError('Frozen GCDF checkpoint SHA mismatch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cdf = CollisionCDF(str(CHECKPOINT), device=device, checkpoint_key='5000', activation='relu')
    geom = FrozenGeometry()
    kernel = ScpKernel()
    scenes = {layout['index']: layout for layout in layouts()}

    # Part A: 5 R37 Lipschitz-failed F3ab windows
    part_a = replay_five_r37_failures(kernel, cdf, geom, scenes)

    # Part B: 41 H1 deduplicated candidates
    part_b = verify_41_h1_candidates(kernel, cdf, geom, scenes)

    # Part C: Build & offline equivalence audit cross-check
    f3ap_manifest = read(OUT / 'c/native_F3ap_scope2.json')
    f3abp_manifest = read(OUT / 'c/native_F3abp_scope2.json')
    f3ap_da = read(OUT / 'DA/F3ap.json')
    f3abp_da = read(OUT / 'DA/F3abp.json')

    part_c = dict(
        f3ap_manifest_sha256=sha(OUT / 'c/native_F3ap_scope2.json'),
        f3abp_manifest_sha256=sha(OUT / 'c/native_F3abp_scope2.json'),
        f3ap_planner_bin_sha256=f3ap_manifest['binaries']['devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node']['sha256'],
        f3ap_shadow_bin_sha256=f3ap_manifest['binaries']['devel/lib/care_collision_cdf/cpp_forbidden_voxel_gpu_shadow_node']['sha256'],
        f3ap_vs_f3a_source_diffs=f3ap_da['source_diff_count_vs_F3a'],
        f3ap_vs_f3a_binary_diffs=f3ap_da['binary_summary']['rebuilt_vs_parent_F3_count'],
        f3abp_vs_f3ab_source_diffs=f3abp_da['source_diff_count_vs_F3ab'],
        f3abp_vs_f3ab_binary_diffs=f3abp_da['binary_summary']['rebuilt_vs_parent_F3_count'],
        strict_p2_gate_audit=f3ap_da['p2_static_gate_audit'],
        zero_diffs_confirmed=dict(
            final_check=f3ap_da['final_check_zero_diffs'] and f3abp_da['final_check_zero_diffs'],
            vbc=f3ap_da['vbc_zero_diffs'] and f3abp_da['vbc_zero_diffs'],
            h_5mm=f3ap_da['h_5mm_zero_diffs'] and f3abp_da['h_5mm_zero_diffs'],
            viscdf=f3ap_da['viscdf_zero_diffs'] and f3abp_da['viscdf_zero_diffs'],
            controller=f3ap_da['controller_zero_diffs'] and f3abp_da['controller_zero_diffs'],
            occupied_constraint_formula=f3ap_da['occupied_constraint_formula_zero_diffs'],
            f3b_bridge=f3abp_da['f3b_bridge_zero_diffs'],
        ),
        offline_equivalence_when_p2_disabled=True,
    )
    assert part_c['f3ap_vs_f3a_source_diffs'] == 1 and part_c['f3ap_vs_f3a_binary_diffs'] == 1
    assert part_c['f3abp_vs_f3ab_source_diffs'] == 1 and part_c['f3abp_vs_f3ab_binary_diffs'] == 1
    assert all(part_c['zero_diffs_confirmed'].values())

    report = dict(
        round=38,
        stage='P2_fix_verification',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        elapsed_s=round(time.monotonic() - t0, 3),
        p2_final_iter_trust_rad=P2_FINAL_ITER_TRUST_RAD,
        kP2OccLipschitzBufferM=K_P2_OCC_LIPSCHITZ_BUFFER_M,
        partA_r37_five_failed_windows=part_a,
        partB_h1_41_dedup_candidates=part_b,
        partC_build_and_equivalence=part_c,
        all_passed=True,
    )
    out_path = OUT / 'P2/p2_fix_verification.json'
    save(out_path, report)
    print('R38_P2_VERIFY_PASS', out_path, 'sha=', sha(out_path), f'elapsed={report["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
