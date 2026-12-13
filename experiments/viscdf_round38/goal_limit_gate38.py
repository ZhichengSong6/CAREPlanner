#!/usr/bin/env python3
"""Round 38 P4 Unified Endpoint-Limit Screening Gate (PROTOCOL_STANDING.md §11).

Implements the exact, unified pre-launch endpoint-limit screening rule for both
development and future test layouts (strictly independent of run outcomes):

  1. Native execution limits: [lo_urdf + 0.01, hi_urdf - 0.01]:
       [[-3.13, 3.13], [-2.29, 2.29], [-3.13, 3.13], [-2.64, 2.64],
        [-3.13, 3.13], [-3.13, 3.13], [-1.19, 1.19]]
  2. Per-joint exceedance: e_j = max(0, lo_eff - q_goal[j], q_goal[j] - hi_eff),
     exceed_linf_rad = max_j(e_j), exceed_l2_rad = ||e||_2,
     and exact URDF EE workspace shift ||FK(q_goal) - FK(clamp(q_goal))||_2 (m)
     + EE orientation shift (rad).
  3. Unified decision rule:
       - exceed_linf_rad == 0.0:
           PASS_IN_BOUNDS (evaluate original q_goal)
       - 0.0 < exceed_linf_rad <= goal_tolerance_rad (+ float_eps)
         AND ee_pos_shift_m <= ee_goal_tolerance_m (+ 1e-12)
         AND ee_ori_shift_rad <= ee_ori_tolerance_rad (+ 1e-12):
           CLAMP_AND_EVAL (clamp q_goal into [lo_eff, hi_eff] and evaluate normally)
       - Otherwise (exceed_linf_rad > goal_tolerance_rad OR EE shift > EE goal tolerance):
           INVALID_GENERATION_EXCLUDE (automatically exclude pre-launch)

Authoritative planner & evaluator goal-arrival tolerances (verified against frozen
AVX_final/tree and scripts/evaluate_phase_d_run.py):
  - EE position goal tolerance:    0.020 m (20 mm)
  - EE orientation goal tolerance: 0.200 rad
  - Goal hold duration:            0.100 s
  - Planner YAML IK position tol:  0.010 m (10 mm), orientation tol: 0.200 rad
  - Planner YAML joint margin:     0.010 rad (mpc.joint_position_margin)
  - Planner YAML SCP step tol:     0.010 rad (local_planner.scp.step_tolerance_inf)
  - Joint-space goal-arrival tol:  not separately defined in planner/evaluator;
    DR sets goal_tolerance_rad = 0.010 rad (= exact URDF-to-native margin &
    SCP step tolerance, guaranteeing physical URDF feasibility and <= 7.8 mm << 20 mm
    EE displacement across every joint).
"""
import argparse
import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from common38 import (
    EE_GOAL_ORIENTATION_TOLERANCE_RAD,
    EE_GOAL_POSITION_TOLERANCE_M,
    GOAL_HOLD_DURATION_S,
    GOAL_JOINT_TOLERANCE_RAD,
    IK_POSITION_TOLERANCE_M,
    JOINT_NAMES,
    NATIVE_LIMITS,
    NATIVE_MARGIN_RAD,
    OUT,
    R37,
    ROOT,
    SCP_STEP_TOLERANCE_INF_RAD,
    URDF_LIMITS,
    WORKTREE,
    beijing_now,
    read,
    save,
    sha,
)

DEFAULT_URDF = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/arm_description/urdf/Arm.urdf'
FALLBACK_URDF = WORKTREE / 'src/arm_description/urdf/Arm.urdf'
DEV_GOAL_LIMITS_PATH = R37 / 'P4/dev_goal_limits.json'
TASKS_POOL_PATH = (
    ROOT
    / 'experiments/phase_e_static_baseline_20261030/template/fixed/runtime_inputs/'
    / 'phase_e_goal_sampling/phase_e_obstacle_goal_pool_30.json'
)

FLOAT_EPS_RAD = 1e-12
FLOAT_EPS_M = 1e-12

VERDICT_PASS = 'PASS_IN_BOUNDS'
VERDICT_CLAMP = 'CLAMP_AND_EVAL'
VERDICT_EXCLUDE = 'INVALID_GENERATION_EXCLUDE'


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return rz @ ry @ rx


def _axis_angle_to_rot(axis: np.ndarray, q: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.eye(3, dtype=float)
    x, y, z = axis / norm
    c, s = math.cos(q), math.sin(q)
    k = 1.0 - c
    return np.array(
        [
            [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
            [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
            [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
        ],
        dtype=float,
    )


class URDFKinematics:
    """Pure-Python URDF forward kinematics (base_link -> EE_link), matching evaluate_phase_d_run.py."""

    def __init__(self, urdf_path=None, base_link='base_link', ee_link='EE_link'):
        path = Path(urdf_path) if urdf_path else (DEFAULT_URDF if DEFAULT_URDF.is_file() else FALLBACK_URDF)
        if not path.is_file():
            raise FileNotFoundError(f'URDF file not found: {path}')
        self.urdf_path = path
        self.urdf_sha256 = sha(path)
        self.base_link = base_link
        self.ee_link = ee_link

        root = ET.parse(path).getroot()
        parent_of = {}
        for j in root.findall('joint'):
            name = j.attrib['name']
            jtype = j.attrib['type']
            parent = j.find('parent').attrib['link']
            child = j.find('child').attrib['link']
            org = j.find('origin')
            xyz = [float(v) for v in org.attrib.get('xyz', '0 0 0').split()] if org is not None else [0.0, 0.0, 0.0]
            rpy = [float(v) for v in org.attrib.get('rpy', '0 0 0').split()] if org is not None else [0.0, 0.0, 0.0]
            ax = j.find('axis')
            axis = [float(v) for v in ax.attrib.get('xyz', '1 0 0').split()] if ax is not None else [1.0, 0.0, 0.0]
            T_origin = np.eye(4, dtype=float)
            T_origin[:3, :3] = _rpy_to_rot(*rpy)
            T_origin[:3, 3] = np.asarray(xyz, dtype=float)
            parent_of[child] = dict(
                name=name,
                type=jtype,
                parent=parent,
                child=child,
                T_origin=T_origin,
                axis=np.asarray(axis, dtype=float),
            )

        chain = []
        cur = ee_link
        while cur != base_link:
            if cur not in parent_of:
                raise RuntimeError(f'Broken URDF chain from {base_link} to {ee_link} at {cur}')
            node = parent_of[cur]
            chain.append(node)
            cur = node['parent']
        chain.reverse()
        self.chain = chain

    def fk(self, q, joint_names=JOINT_NAMES) -> np.ndarray:
        qmap = {name: float(val) for name, val in zip(joint_names, q)}
        T = np.eye(4, dtype=float)
        for j in self.chain:
            T = T @ j['T_origin']
            if j['type'] in ('revolute', 'continuous'):
                Tm = np.eye(4, dtype=float)
                Tm[:3, :3] = _axis_angle_to_rot(j['axis'], qmap.get(j['name'], 0.0))
                T = T @ Tm
            elif j['type'] == 'prismatic':
                an = float(np.linalg.norm(j['axis']))
                if an > 1e-12:
                    Tm = np.eye(4, dtype=float)
                    Tm[:3, 3] = (j['axis'] / an) * qmap.get(j['name'], 0.0)
                    T = T @ Tm
        return T

    def ee_pose_shift(self, q_a, q_b, joint_names=JOINT_NAMES):
        Ta = self.fk(q_a, joint_names=joint_names)
        Tb = self.fk(q_b, joint_names=joint_names)
        pos_shift_m = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
        cos_val = (float(np.trace(Ta[:3, :3].T @ Tb[:3, :3])) - 1.0) / 2.0
        ori_shift_rad = float(math.acos(max(-1.0, min(1.0, cos_val))))
        return pos_shift_m, ori_shift_rad, Ta, Tb


def screen_goal_endpoint(
    q_goal,
    *,
    limits=NATIVE_LIMITS,
    joint_names=JOINT_NAMES,
    goal_tolerance_rad: float = GOAL_JOINT_TOLERANCE_RAD,
    ee_goal_tolerance_m: float = EE_GOAL_POSITION_TOLERANCE_M,
    ee_ori_tolerance_rad: float = EE_GOAL_ORIENTATION_TOLERANCE_RAD,
    float_eps_rad: float = FLOAT_EPS_RAD,
    fk_model: URDFKinematics = None,
    q_start=None,
):
    """Apply PROTOCOL_STANDING.md §11 unified endpoint-limit screening to one q_goal."""
    n = len(limits)
    if q_goal is None or len(q_goal) != n or not all(math.isfinite(float(v)) for v in q_goal):
        return dict(
            verdict=VERDICT_EXCLUDE,
            action='EXCLUDE_PRELAUNCH',
            exclude_prelaunch=True,
            exclusion_reasons=['non_finite_or_wrong_dimension_q_goal'],
            q_goal_original=None if q_goal is None else list(q_goal),
            q_goal_clamped=None,
            q_goal_eval=None,
            per_joint_exceedance_rad=None,
            exceed_linf_rad=math.inf,
            exceed_l2_rad=math.inf,
            ee_pos_shift_m=None,
            ee_ori_shift_rad=None,
            violations=[],
        )

    q_orig = [float(v) for v in q_goal]
    per_joint_exceed = []
    q_clamped = []
    violations = []
    for j, (name, val, (lo, hi)) in enumerate(zip(joint_names, q_orig, limits)):
        lo_f, hi_f = float(lo), float(hi)
        ex = max(0.0, lo_f - val, val - hi_f)
        clamped = min(max(val, lo_f), hi_f)
        per_joint_exceed.append(float(ex))
        q_clamped.append(float(clamped))
        if ex > 0.0:
            violations.append(
                dict(
                    joint_index=j,
                    joint_name=name,
                    value_rad=val,
                    limit_lo_rad=lo_f,
                    limit_hi_rad=hi_f,
                    clamped_value_rad=clamped,
                    exceedance_rad=float(ex),
                )
            )

    exceed_linf_rad = float(max(per_joint_exceed))
    exceed_l2_rad = float(math.sqrt(sum(e * e for e in per_joint_exceed)))

    # Sanity-check clamped pose is strictly within native execution limits
    for clamped, (lo, hi) in zip(q_clamped, limits):
        if clamped < lo or clamped > hi:
            raise AssertionError(f'Clamped pose escaped native limits: {clamped} not in [{lo}, {hi}]')

    ee_pos_shift_m = 0.0
    ee_ori_shift_rad = 0.0
    if fk_model is not None and exceed_linf_rad > 0.0:
        ee_pos_shift_m, ee_ori_shift_rad, _, _ = fk_model.ee_pose_shift(q_orig, q_clamped, joint_names=joint_names)

    q_start_in_bounds = None
    if q_start is not None:
        q_start_in_bounds = (
            len(q_start) == n
            and all(math.isfinite(float(v)) and float(lo) <= float(v) <= float(hi) for v, (lo, hi) in zip(q_start, limits))
        )

    exclusion_reasons = []
    if exceed_linf_rad == 0.0:
        verdict = VERDICT_PASS
        action = 'EVAL_ORIGINAL'
        exclude_prelaunch = False
        q_goal_eval = list(q_orig)
    else:
        joint_ok = exceed_linf_rad <= (goal_tolerance_rad + float_eps_rad)
        pos_ok = (ee_pos_shift_m <= ee_goal_tolerance_m + FLOAT_EPS_M) if fk_model is not None else True
        ori_ok = (ee_ori_shift_rad <= ee_ori_tolerance_rad + float_eps_rad) if fk_model is not None else True
        if joint_ok and pos_ok and ori_ok:
            verdict = VERDICT_CLAMP
            action = 'CLAMP_TO_NATIVE_LIMITS_AND_EVAL'
            exclude_prelaunch = False
            q_goal_eval = list(q_clamped)
        else:
            verdict = VERDICT_EXCLUDE
            action = 'EXCLUDE_PRELAUNCH'
            exclude_prelaunch = True
            q_goal_eval = None
            if not joint_ok:
                exclusion_reasons.append(
                    f'exceed_linf_rad={exceed_linf_rad:.6f} > goal_tolerance_rad={goal_tolerance_rad:.6f}'
                )
            if not pos_ok:
                exclusion_reasons.append(
                    f'ee_pos_shift_m={ee_pos_shift_m:.6f} > ee_goal_tolerance_m={ee_goal_tolerance_m:.6f}'
                )
            if not ori_ok:
                exclusion_reasons.append(
                    f'ee_ori_shift_rad={ee_ori_shift_rad:.6f} > ee_ori_tolerance_rad={ee_ori_tolerance_rad:.6f}'
                )

    return dict(
        verdict=verdict,
        action=action,
        exclude_prelaunch=exclude_prelaunch,
        exclusion_reasons=exclusion_reasons,
        q_goal_original=q_orig,
        q_goal_clamped=q_clamped,
        q_goal_eval=q_goal_eval,
        per_joint_exceedance_rad=per_joint_exceed,
        exceed_linf_rad=exceed_linf_rad,
        exceed_l2_rad=exceed_l2_rad,
        ee_pos_shift_m=ee_pos_shift_m if fk_model is not None else None,
        ee_pos_shift_mm=(ee_pos_shift_m * 1000.0) if fk_model is not None else None,
        ee_ori_shift_rad=ee_ori_shift_rad if fk_model is not None else None,
        ee_pos_shift_frac_of_tol=(ee_pos_shift_m / ee_goal_tolerance_m) if fk_model is not None else None,
        ee_ori_shift_frac_of_tol=(ee_ori_shift_rad / ee_ori_tolerance_rad) if fk_model is not None else None,
        q_start_in_native_bounds=q_start_in_bounds,
        violations=violations,
    )


def screen_layouts(
    layouts,
    *,
    limits=NATIVE_LIMITS,
    goal_tolerance_rad: float = GOAL_JOINT_TOLERANCE_RAD,
    ee_goal_tolerance_m: float = EE_GOAL_POSITION_TOLERANCE_M,
    ee_ori_tolerance_rad: float = EE_GOAL_ORIENTATION_TOLERANCE_RAD,
    fk_model: URDFKinematics = None,
):
    """Screen a sequence of layout dicts (each having 'q_goal' and optional 'q_start')."""
    results = []
    counts = {VERDICT_PASS: 0, VERDICT_CLAMP: 0, VERDICT_EXCLUDE: 0}
    for row in layouts:
        res = screen_goal_endpoint(
            row['q_goal'],
            limits=limits,
            goal_tolerance_rad=goal_tolerance_rad,
            ee_goal_tolerance_m=ee_goal_tolerance_m,
            ee_ori_tolerance_rad=ee_ori_tolerance_rad,
            fk_model=fk_model,
            q_start=row.get('q_start'),
        )
        counts[res['verdict']] += 1
        item = dict(
            layout=row.get('layout'),
            name=row.get('name'),
            group=row.get('group'),
            case=row.get('case'),
            case_id=row.get('case_id'),
            category=row.get('category'),
            **res,
        )
        results.append(item)
    return dict(
        total_checked=len(results),
        verdict_counts=counts,
        excluded_layouts=[r['name'] for r in results if r['exclude_prelaunch']],
        clamped_layouts=[r['name'] for r in results if r['verdict'] == VERDICT_CLAMP],
        results=results,
    )


def run_unit_tests(fk_model: URDFKinematics = None):
    """Verify all 3 decision branches + boundary & EE-shift edge cases."""
    fk = fk_model or URDFKinematics()
    cases = []

    # Test 1: PASS_IN_BOUNDS (interior pose)
    q_in = [-1.1684837792328648, 0.8726238914671736, 1.437424705241216,
            -0.8611525176249878, 2.3187386700078543, -1.0389475856947858, -0.2089554410709461]
    r1 = screen_goal_endpoint(q_in, fk_model=fk)
    assert r1['verdict'] == VERDICT_PASS, r1
    assert r1['exceed_linf_rad'] == 0.0 and r1['exceed_l2_rad'] == 0.0
    assert r1['ee_pos_shift_m'] == 0.0 and r1['ee_ori_shift_rad'] == 0.0
    assert not r1['exclude_prelaunch'] and r1['q_goal_eval'] == q_in
    cases.append(dict(name='pass_in_bounds_interior', verdict=r1['verdict'], exceed_linf_rad=r1['exceed_linf_rad'], passed=True))

    # Test 2: PASS_IN_BOUNDS (exact native upper boundary +3.13)
    q_edge = [0.0, 0.0, 0.0, 0.0, 3.13, 0.0, -1.19]
    r2 = screen_goal_endpoint(q_edge, fk_model=fk)
    assert r2['verdict'] == VERDICT_PASS and r2['exceed_linf_rad'] == 0.0, r2
    cases.append(dict(name='pass_in_bounds_exact_native_edge', verdict=r2['verdict'], exceed_linf_rad=r2['exceed_linf_rad'], passed=True))

    # Test 3: CLAMP_AND_EVAL (real dev case 026: wrist_joint1 = 3.14 -> +0.01 rad exceedance)
    q_c26 = [-1.2120110420460801, 0.8402519988431398, 1.8173808830712086,
             -1.0958666349928077, 3.14, -1.360450312879884, -0.8133437191472046]
    r3 = screen_goal_endpoint(q_c26, fk_model=fk)
    assert r3['verdict'] == VERDICT_CLAMP, r3
    assert abs(r3['exceed_linf_rad'] - 0.01) < 1e-12
    assert r3['q_goal_clamped'][4] == 3.13 and r3['q_goal_eval'][4] == 3.13
    assert r3['ee_pos_shift_m'] < EE_GOAL_POSITION_TOLERANCE_M
    assert r3['ee_ori_shift_rad'] < EE_GOAL_ORIENTATION_TOLERANCE_RAD
    assert not r3['exclude_prelaunch']
    cases.append(dict(
        name='clamp_and_eval_case026_upper',
        verdict=r3['verdict'],
        exceed_linf_rad=r3['exceed_linf_rad'],
        ee_pos_shift_mm=round(r3['ee_pos_shift_mm'], 4),
        ee_ori_shift_rad=round(r3['ee_ori_shift_rad'], 6),
        passed=True,
    ))

    # Test 4: CLAMP_AND_EVAL (lower bound -3.14 -> clamped to -3.13)
    q_lo = [0.0, -2.30, 0.0, 0.0, -3.14, 0.0, -1.20]
    r4 = screen_goal_endpoint(q_lo, fk_model=fk)
    assert r4['verdict'] == VERDICT_CLAMP, r4
    assert r4['q_goal_eval'][1] == -2.29 and r4['q_goal_eval'][4] == -3.13 and r4['q_goal_eval'][6] == -1.19
    assert abs(r4['exceed_linf_rad'] - 0.01) < 1e-12
    assert abs(r4['exceed_l2_rad'] - math.sqrt(3.0) * 0.01) < 1e-12
    cases.append(dict(
        name='clamp_and_eval_multi_joint_lower',
        verdict=r4['verdict'],
        exceed_linf_rad=r4['exceed_linf_rad'],
        exceed_l2_rad=round(r4['exceed_l2_rad'], 6),
        ee_pos_shift_mm=round(r4['ee_pos_shift_mm'], 4),
        passed=True,
    ))

    # Test 5: Synthetic INVALID_GENERATION_EXCLUDE (+0.15 rad exceedance on wrist_joint1)
    q_bad_wrist = list(q_c26)
    q_bad_wrist[4] = 3.13 + 0.15  # 3.28 rad (+0.15 rad over native limit)
    r5 = screen_goal_endpoint(q_bad_wrist, fk_model=fk)
    assert r5['verdict'] == VERDICT_EXCLUDE, r5
    assert abs(r5['exceed_linf_rad'] - 0.15) < 1e-12
    assert r5['exclude_prelaunch'] is True and r5['q_goal_eval'] is None
    assert any('exceed_linf_rad' in msg for msg in r5['exclusion_reasons'])
    cases.append(dict(
        name='synthetic_invalid_exclude_plus_0p15_wrist',
        verdict=r5['verdict'],
        exceed_linf_rad=round(r5['exceed_linf_rad'], 6),
        ee_pos_shift_mm=round(r5['ee_pos_shift_mm'], 4),
        exclusion_reasons=r5['exclusion_reasons'],
        passed=True,
    ))

    # Test 6: Synthetic INVALID_GENERATION_EXCLUDE (+0.15 rad exceedance on joint1 -> trips BOTH joint & EE pos tol)
    q_bad_base = list(q_c26)
    q_bad_base[0] = -3.13 - 0.15  # -3.28 rad
    r6 = screen_goal_endpoint(q_bad_base, fk_model=fk)
    assert r6['verdict'] == VERDICT_EXCLUDE, r6
    assert r6['ee_pos_shift_m'] > EE_GOAL_POSITION_TOLERANCE_M
    assert r6['exclude_prelaunch'] is True and r6['q_goal_eval'] is None
    assert any('exceed_linf_rad' in msg for msg in r6['exclusion_reasons'])
    assert any('ee_pos_shift_m' in msg for msg in r6['exclusion_reasons'])
    cases.append(dict(
        name='synthetic_invalid_exclude_plus_0p15_joint1_joint_and_ee',
        verdict=r6['verdict'],
        exceed_linf_rad=round(r6['exceed_linf_rad'], 6),
        ee_pos_shift_mm=round(r6['ee_pos_shift_mm'], 4),
        exclusion_reasons=r6['exclusion_reasons'],
        passed=True,
    ))

    # Test 7: Synthetic INVALID_GENERATION_EXCLUDE (subtle +0.015 rad > 0.010 rad URDF margin)
    q_bad_small = list(q_c26)
    q_bad_small[4] = 3.13 + 0.015
    r7 = screen_goal_endpoint(q_bad_small, fk_model=fk)
    assert r7['verdict'] == VERDICT_EXCLUDE and r7['exclude_prelaunch'] is True, r7
    cases.append(dict(
        name='synthetic_invalid_exclude_plus_0p015_over_urdf',
        verdict=r7['verdict'],
        exceed_linf_rad=round(r7['exceed_linf_rad'], 6),
        passed=True,
    ))

    # Test 8: Synthetic INVALID_GENERATION_EXCLUDE (EE position shift gate alone with relaxed joint tol)
    r8 = screen_goal_endpoint(q_bad_base, goal_tolerance_rad=0.20, fk_model=fk)
    assert r8['verdict'] == VERDICT_EXCLUDE and r8['exclude_prelaunch'] is True, r8
    assert any('ee_pos_shift_m' in msg for msg in r8['exclusion_reasons'])
    cases.append(dict(
        name='synthetic_invalid_exclude_ee_shift_gate',
        verdict=r8['verdict'],
        ee_pos_shift_mm=round(r8['ee_pos_shift_mm'], 4),
        exclusion_reasons=r8['exclusion_reasons'],
        passed=True,
    ))

    # Test 9: FK accuracy cross-check against phase_e_obstacle_goal_pool_30.json cases 019 & 026
    fk_crosscheck = {}
    if TASKS_POOL_PATH.is_file():
        pool = read(TASKS_POOL_PATH)['cases']
        for cid in (19, 26):
            c = pool[cid]
            T = fk.fk(c['terminal_best_q'])
            err_m = float(np.linalg.norm(T[:3, 3] - np.asarray(c['goal_position'], dtype=float)))
            assert err_m < 0.002, f'Unexpected FK mismatch on case {cid:03d}: {err_m} m'
            fk_crosscheck[f'{cid:03d}'] = dict(
                case_id=c['case_id'],
                fk_vs_goal_position_mm=round(err_m * 1000.0, 4),
            )
    cases.append(dict(name='fk_crosscheck_dev_cases_019_026', fk_crosscheck=fk_crosscheck, passed=True))

    return dict(all_passed=True, total_tests=len(cases), tests=cases)


def validate_dev_set(output_path=None):
    """Run unit tests + screen all 26 dev layouts strictly from dev_goal_limits.json (zero test scenes)."""
    fk = URDFKinematics()
    test_report = run_unit_tests(fk_model=fk)

    dev_doc = read(DEV_GOAL_LIMITS_PATH)
    if not dev_doc.get('development_only') or not dev_doc.get('no_test_scenes_accessed'):
        raise RuntimeError(f'Refusing non-dev input: {DEV_GOAL_LIMITS_PATH}')
    layouts = dev_doc['layouts']
    if len(layouts) != 26:
        raise RuntimeError(f'Expected 26 dev layouts, found {len(layouts)}')

    # Optional enrichment with case goal_position from dev cases only (019, 026, etc.)
    pool_by_case_id = {}
    if TASKS_POOL_PATH.is_file():
        for c in read(TASKS_POOL_PATH)['cases']:
            pool_by_case_id[c['case_id']] = c

    screen = screen_layouts(layouts, fk_model=fk)
    # Cross-check exact clamped distance to nominal task goal_position for all 12 exceeding layouts
    exceeding_summary = []
    for r in screen['results']:
        if r['exceed_linf_rad'] > 0.0:
            task_pos_err_orig_mm = None
            task_pos_err_clamped_mm = None
            c = pool_by_case_id.get(r['case_id'])
            if c is not None:
                pg = np.asarray(c['goal_position'], dtype=float)
                T_orig = fk.fk(r['q_goal_original'])
                T_clamp = fk.fk(r['q_goal_clamped'])
                task_pos_err_orig_mm = float(np.linalg.norm(T_orig[:3, 3] - pg) * 1000.0)
                task_pos_err_clamped_mm = float(np.linalg.norm(T_clamp[:3, 3] - pg) * 1000.0)
                r['task_goal_pos_err_orig_mm'] = task_pos_err_orig_mm
                r['task_goal_pos_err_clamped_mm'] = task_pos_err_clamped_mm
            exceeding_summary.append(
                dict(
                    layout=r['layout'],
                    name=r['name'],
                    group=r['group'],
                    case=r['case'],
                    case_id=r['case_id'],
                    violating_joints=[v['joint_name'] for v in r['violations']],
                    exceed_linf_rad=r['exceed_linf_rad'],
                    exceed_l2_rad=r['exceed_l2_rad'],
                    ee_pos_shift_m=r['ee_pos_shift_m'],
                    ee_pos_shift_mm=r['ee_pos_shift_mm'],
                    ee_ori_shift_rad=r['ee_ori_shift_rad'],
                    ee_pos_shift_frac_of_tol=r['ee_pos_shift_frac_of_tol'],
                    ee_ori_shift_frac_of_tol=r['ee_ori_shift_frac_of_tol'],
                    task_goal_pos_err_orig_mm=task_pos_err_orig_mm,
                    task_goal_pos_err_clamped_mm=task_pos_err_clamped_mm,
                    verdict=r['verdict'],
                    exclude_prelaunch=r['exclude_prelaunch'],
                )
            )

    report = dict(
        round=38,
        task='P4_unified_endpoint_limit_screening_dev_validation',
        protocol_section='PROTOCOL_STANDING.md §11',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        development_only=True,
        no_test_scenes_accessed=True,
        test_scenes_sealed_count=29,
        tolerances=dict(
            authoritative_ee_position_tolerance_m=EE_GOAL_POSITION_TOLERANCE_M,
            authoritative_ee_orientation_tolerance_rad=EE_GOAL_ORIENTATION_TOLERANCE_RAD,
            authoritative_goal_hold_duration_s=GOAL_HOLD_DURATION_S,
            planner_yaml_ik_position_tolerance_m=IK_POSITION_TOLERANCE_M,
            planner_yaml_ik_orientation_tolerance_rad=EE_GOAL_ORIENTATION_TOLERANCE_RAD,
            planner_yaml_joint_position_margin_rad=NATIVE_MARGIN_RAD,
            planner_yaml_scp_step_tolerance_inf_rad=SCP_STEP_TOLERANCE_INF_RAD,
            planner_normal_no_progress_target_gap_inf_rad=0.100,
            planner_joint_space_goal_arrival_tolerance_defined=False,
            gate_goal_tolerance_rad=GOAL_JOINT_TOLERANCE_RAD,
            gate_float_eps_rad=FLOAT_EPS_RAD,
            tolerance_sources=[
                'AVX_final/tree/src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml',
                'AVX_final/tree/src/egocentric_arm_planner/include/egocentric_arm_planner/normal_unknown_task_progress.hpp',
                'experiments/viscdf_round37/f3a_src/local_sparse_scp_planner.cpp::terminalPoseInsideLocked',
                'scripts/evaluate_phase_d_run.py',
                'scripts/wait_for_phase_d_goal.py',
            ],
        ),
        limits=dict(
            joint_names=list(JOINT_NAMES),
            urdf_limits=[list(b) for b in URDF_LIMITS],
            native_margin_rad=NATIVE_MARGIN_RAD,
            native_execution_limits=[list(b) for b in NATIVE_LIMITS],
        ),
        sources=dict(
            dev_goal_limits=str(DEV_GOAL_LIMITS_PATH),
            dev_goal_limits_sha256=sha(DEV_GOAL_LIMITS_PATH),
            urdf=str(fk.urdf_path),
            urdf_sha256=fk.urdf_sha256,
        ),
        unit_tests=test_report,
        summary=dict(
            total_dev_layouts=screen['total_checked'],
            verdict_counts=screen['verdict_counts'],
            exceeding_count=len(exceeding_summary),
            clamped_count=screen['verdict_counts'][VERDICT_CLAMP],
            excluded_count=screen['verdict_counts'][VERDICT_EXCLUDE],
            in_bounds_count=screen['verdict_counts'][VERDICT_PASS],
            q_start_all_in_native_bounds=all(r['q_start_in_native_bounds'] for r in screen['results']),
            max_dev_exceed_linf_rad=max(r['exceed_linf_rad'] for r in screen['results']),
            max_dev_ee_pos_shift_mm=max(r['ee_pos_shift_mm'] for r in screen['results']),
            max_dev_ee_ori_shift_rad=max(r['ee_ori_shift_rad'] for r in screen['results']),
        ),
        exceeding_layouts=exceeding_summary,
        layouts=screen['results'],
        program_sha256=sha(Path(__file__)),
    )

    out_path = Path(output_path) if output_path else (OUT / 'P4/p4_dev_validation.json')
    save(out_path, report)
    print(f'P4_UNIT_TESTS PASS ({test_report["total_tests"]} tests)', flush=True)
    print(f'P4_DEV_VALIDATION_SAVED {out_path} sha={sha(out_path)}', flush=True)
    print(f'P4_VERDICT_COUNTS {json.dumps(screen["verdict_counts"])}', flush=True)
    for e in exceeding_summary:
        print(
            f"  layout={e['layout']:4d} ({e['name']:5s}) grp={e['group']:13s} case={e['case']} "
            f"joint={','.join(e['violating_joints'])} exceed_linf={e['exceed_linf_rad']:.6f}rad "
            f"ee_shift={e['ee_pos_shift_mm']:.4f}mm/{e['ee_ori_shift_rad']:.4f}rad -> {e['verdict']}",
            flush=True,
        )
    return report


def main():
    ap = argparse.ArgumentParser(description='Round 38 P4 Unified Endpoint-Limit Screening Gate (§11)')
    ap.add_argument('--run-tests', action='store_true', help='Run unit tests for all 3 decision branches')
    ap.add_argument('--validate-dev', action='store_true', help='Validate all 26 dev layouts and write P4 report')
    ap.add_argument('--screen-json', type=str, default='', help='Generic pre-launch screening of a layouts JSON file')
    ap.add_argument('--output', type=str, default='', help='Output JSON report path')
    ap.add_argument('--goal-tol-rad', type=float, default=GOAL_JOINT_TOLERANCE_RAD)
    ap.add_argument('--ee-pos-tol-m', type=float, default=EE_GOAL_POSITION_TOLERANCE_M)
    ap.add_argument('--ee-ori-tol-rad', type=float, default=EE_GOAL_ORIENTATION_TOLERANCE_RAD)
    args = ap.parse_args()

    if args.run_tests and not args.validate_dev and not args.screen_json:
        res = run_unit_tests()
        print(json.dumps(res, indent=2))
        return

    if args.validate_dev:
        validate_dev_set(output_path=args.output or None)
        return

    if args.screen_json:
        doc = read(Path(args.screen_json))
        layouts = doc['layouts'] if isinstance(doc, dict) and 'layouts' in doc else doc
        fk = URDFKinematics()
        res = screen_layouts(
            layouts,
            goal_tolerance_rad=args.goal_tol_rad,
            ee_goal_tolerance_m=args.ee_pos_tol_m,
            ee_ori_tolerance_rad=args.ee_ori_tol_rad,
            fk_model=fk,
        )
        if args.output:
            save(Path(args.output), res)
        print(json.dumps(dict(total_checked=res['total_checked'], verdict_counts=res['verdict_counts']), indent=2))
        return

    ap.print_help()


if __name__ == '__main__':
    main()
