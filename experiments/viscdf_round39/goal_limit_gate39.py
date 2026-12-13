#!/usr/bin/env python3
"""Round 39 P1.2 Finalized & Locked Unified Endpoint-Limit Screening Gate (PROTOCOL_STANDING.md §11).

Deterministic specification (unified across dev and test sets, independent of run outcomes):
  1. Metric:
       - Joint-space L-inf exceedance over native execution limits [lo_urdf + 0.010, hi_urdf - 0.010] rad:
           exceed_linf = max_j max(0, lo_eff_j - q_goal_j, q_goal_j - hi_eff_j)
       - Exact URDF FK end-effector shift between q_goal and clamp(q_goal, [lo_eff, hi_eff]):
           ee_pos_shift_m <= 0.020 m, ee_ori_shift_rad <= 0.200 rad.
  2. Fixed thresholds:
       - Joint exceedance threshold: 0.010 rad (matches mpc.joint_position_margin = 0.010 rad,
         i.e. physically valid inside URDF [lo, hi]).
       - EE shift thresholds: 0.020 m (position), 0.200 rad (orientation).
  3. Floating-point tolerance: 1e-6 rad (1e-6 m / 1e-6 rad for EE shift):
       - exceed_linf <= 1e-6:
           PASS_IN_BOUNDS (no clamping needed; evaluate original q_goal)
       - 1e-6 < exceed_linf <= 0.010 + 1e-6
         AND ee_pos_shift_m <= 0.020 + 1e-6
         AND ee_ori_shift_rad <= 0.200 + 1e-6:
           CLAMP_AND_EVAL (clamp q_goal to [lo_eff, hi_eff], evaluate normally)
       - Otherwise:
           INVALID_GENERATION_EXCLUDE (excluded automatically pre-launch)
  4. Boundary determinism (3.14 vs 3.13):
       3.14 - 3.13 = 0.010000000000000231 <= 0.010001 -> deterministically CLAMP_AND_EVAL.
  5. Built-in TESTLOG hook:
       Any read of a sealed GEN test scene file via screen_scene_file() / screen_json_file()
       automatically logs Beijing timestamp + SHA-256 to STUDY/viscdf_round39/TESTLOG/test_file_access.jsonl.
"""
import argparse
import json
import math
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from common39 import (
    EE_GOAL_ORIENTATION_TOLERANCE_RAD,
    EE_GOAL_POSITION_TOLERANCE_M,
    GOAL_FLOAT_TOL_M,
    GOAL_FLOAT_TOL_RAD,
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
    SEALED_TEST_SCENES,
    STUDY,
    TESTLOG_PATH,
    URDF_LIMITS,
    WORKTREE,
    beijing_now,
    log_test_access,
    read,
    save,
    sha,
)

DEFAULT_URDF = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/arm_description/urdf/Arm.urdf'
FALLBACK_URDF = WORKTREE / 'src/arm_description/urdf/Arm.urdf'
DEV_GOAL_LIMITS_PATH = R37 / 'P4/dev_goal_limits.json'
GEN_ACCEPTED_DIR = STUDY / 'viscdf_round25/GEN_versions/v1_native50/accepted/GEN'
PREREG_LOCK_PATH = OUT / 'PREREG/prereg_lock.json'
TASKS_POOL_PATH = (
    ROOT
    / 'experiments/phase_e_static_baseline_20261030/template/fixed/runtime_inputs/'
    / 'phase_e_goal_sampling/phase_e_obstacle_goal_pool_30.json'
)

FLOAT_TOL_RAD = GOAL_FLOAT_TOL_RAD  # 1e-6 rad
FLOAT_TOL_M = GOAL_FLOAT_TOL_M      # 1e-6 m

VERDICT_PASS = 'PASS_IN_BOUNDS'
VERDICT_CLAMP = 'CLAMP_AND_EVAL'
VERDICT_EXCLUDE = 'INVALID_GENERATION_EXCLUDE'

SEALED_TEST_GEN_DIRS = frozenset(f'{i:02d}' for i in SEALED_TEST_SCENES)
GEN_PATH_RE = re.compile(r'/GEN/(\d{2})(?:/|$)')


def is_sealed_test_path(path) -> bool:
    """Pure string check (no stat/open) for whether path belongs to a sealed GEN test scene."""
    m = GEN_PATH_RE.search(str(path))
    return bool(m and m.group(1) in SEALED_TEST_GEN_DIRS)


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
    float_tol_rad: float = FLOAT_TOL_RAD,
    float_tol_m: float = FLOAT_TOL_M,
    fk_model: URDFKinematics = None,
    q_start=None,
):
    """Apply finalized PROTOCOL_STANDING.md §11 unified endpoint-limit screening to one q_goal."""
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
            ee_pos_shift_mm=None,
            ee_ori_shift_rad=None,
            ee_pos_shift_frac_of_tol=None,
            ee_ori_shift_frac_of_tol=None,
            q_start_in_native_bounds=None,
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
        if ex > float_tol_rad:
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
            and all(
                math.isfinite(float(v))
                and (float(lo) - float_tol_rad) <= float(v) <= (float(hi) + float_tol_rad)
                for v, (lo, hi) in zip(q_start, limits)
            )
        )

    exclusion_reasons = []
    if exceed_linf_rad <= float_tol_rad:
        verdict = VERDICT_PASS
        action = 'EVAL_ORIGINAL'
        exclude_prelaunch = False
        q_goal_eval = list(q_orig)
    else:
        joint_ok = exceed_linf_rad <= (goal_tolerance_rad + float_tol_rad)
        pos_ok = (ee_pos_shift_m <= ee_goal_tolerance_m + float_tol_m) if fk_model is not None else True
        ori_ok = (ee_ori_shift_rad <= ee_ori_tolerance_rad + float_tol_rad) if fk_model is not None else True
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
                    f'exceed_linf_rad={exceed_linf_rad:.9f} > goal_tolerance_rad+float_tol='
                    f'{goal_tolerance_rad + float_tol_rad:.9f}'
                )
            if not pos_ok:
                exclusion_reasons.append(
                    f'ee_pos_shift_m={ee_pos_shift_m:.9f} > ee_goal_tolerance_m+float_tol='
                    f'{ee_goal_tolerance_m + float_tol_m:.9f}'
                )
            if not ori_ok:
                exclusion_reasons.append(
                    f'ee_ori_shift_rad={ee_ori_shift_rad:.9f} > ee_ori_tolerance_rad+float_tol='
                    f'{ee_ori_tolerance_rad + float_tol_rad:.9f}'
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
    float_tol_rad: float = FLOAT_TOL_RAD,
    float_tol_m: float = FLOAT_TOL_M,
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
            float_tol_rad=float_tol_rad,
            float_tol_m=float_tol_m,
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


def read_with_testlog(path, *, is_test_file: bool = False, actor: str = 'goal_limit_gate39', purpose: str = 'endpoint_limit_gate', testlog_path=TESTLOG_PATH):
    """Read a JSON file, automatically appending to TESTLOG if it is a sealed test scene file."""
    p = Path(path)
    should_log = bool(is_test_file or is_sealed_test_path(p))
    file_digest = sha(p) if should_log else None
    if should_log:
        log_test_access(actor=actor, path=p, purpose=purpose, file_sha256=file_digest, log_path=testlog_path)
    return read(p), file_digest


def screen_json_file(
    path,
    *,
    is_test_set: bool = False,
    actor: str = 'goal_limit_gate39',
    purpose: str = 'p3_endpoint_limit_gate',
    goal_tolerance_rad: float = GOAL_JOINT_TOLERANCE_RAD,
    ee_goal_tolerance_m: float = EE_GOAL_POSITION_TOLERANCE_M,
    ee_ori_tolerance_rad: float = EE_GOAL_ORIENTATION_TOLERANCE_RAD,
    fk_model: URDFKinematics = None,
    testlog_path=TESTLOG_PATH,
):
    """Screen a layouts JSON file with automatic TESTLOG recording for any sealed test-file read."""
    doc, digest = read_with_testlog(
        path,
        is_test_file=is_test_set,
        actor=actor,
        purpose=purpose,
        testlog_path=testlog_path,
    )
    layouts = doc['layouts'] if isinstance(doc, dict) and 'layouts' in doc else doc
    fk = fk_model or URDFKinematics()
    res = screen_layouts(
        layouts,
        goal_tolerance_rad=goal_tolerance_rad,
        ee_goal_tolerance_m=ee_goal_tolerance_m,
        ee_ori_tolerance_rad=ee_ori_tolerance_rad,
        fk_model=fk,
    )
    res['source_path'] = str(Path(path))
    if digest is not None:
        res['source_sha256'] = digest
        res['testlog_recorded'] = True
    return res


def run_unit_tests(fk_model: URDFKinematics = None):
    """Verify all 3 decision branches, 1e-6 rad float-tolerance boundaries, EE shift gate, and TESTLOG hook."""
    fk = fk_model or URDFKinematics()
    cases = []

    # Test 1: PASS_IN_BOUNDS (interior pose)
    q_in = [
        -1.1684837792328648, 0.8726238914671736, 1.437424705241216,
        -0.8611525176249878, 2.3187386700078543, -1.0389475856947858, -0.2089554410709461,
    ]
    r1 = screen_goal_endpoint(q_in, fk_model=fk)
    assert r1['verdict'] == VERDICT_PASS and r1['exceed_linf_rad'] == 0.0 and r1['q_goal_eval'] == q_in, r1
    cases.append(dict(name='pass_in_bounds_interior', verdict=r1['verdict'], exceed_linf_rad=r1['exceed_linf_rad'], passed=True))

    # Test 2: PASS_IN_BOUNDS (exact native upper/lower edges +3.13, -1.19)
    q_edge = [0.0, 0.0, 0.0, 0.0, 3.13, 0.0, -1.19]
    r2 = screen_goal_endpoint(q_edge, fk_model=fk)
    assert r2['verdict'] == VERDICT_PASS and r2['exceed_linf_rad'] == 0.0, r2
    cases.append(dict(name='pass_in_bounds_exact_native_edge', verdict=r2['verdict'], exceed_linf_rad=r2['exceed_linf_rad'], passed=True))

    # Test 3: PASS_IN_BOUNDS (within 1e-6 rad float tolerance: +5e-7 rad)
    q_eps = [0.0, 0.0, 0.0, 0.0, 3.13 + 5e-7, 0.0, 0.0]
    r3 = screen_goal_endpoint(q_eps, fk_model=fk)
    assert r3['verdict'] == VERDICT_PASS and not r3['exclude_prelaunch'] and r3['q_goal_eval'] == q_eps, r3
    cases.append(dict(name='pass_in_bounds_within_1e6_tol_5e7', verdict=r3['verdict'], exceed_linf_rad=r3['exceed_linf_rad'], passed=True))

    # Test 4: CLAMP_AND_EVAL (real dev case 026: exact 3.14 vs 3.13 -> 0.010000000000000231 <= 0.010001)
    q_c26 = [
        -1.2120110420460801, 0.8402519988431398, 1.8173808830712086,
        -1.0958666349928077, 3.14, -1.360450312879884, -0.8133437191472046,
    ]
    r4 = screen_goal_endpoint(q_c26, fk_model=fk)
    assert r4['verdict'] == VERDICT_CLAMP, r4
    assert r4['exceed_linf_rad'] == (3.14 - 3.13)
    assert r4['q_goal_clamped'][4] == 3.13 and r4['q_goal_eval'][4] == 3.13
    assert r4['ee_pos_shift_m'] < EE_GOAL_POSITION_TOLERANCE_M
    assert r4['ee_ori_shift_rad'] < EE_GOAL_ORIENTATION_TOLERANCE_RAD
    assert not r4['exclude_prelaunch']
    cases.append(dict(
        name='clamp_and_eval_3p14_vs_3p13_ieee754',
        verdict=r4['verdict'],
        exceed_linf_rad=r4['exceed_linf_rad'],
        ee_pos_shift_mm=round(r4['ee_pos_shift_mm'], 4),
        ee_ori_shift_rad=round(r4['ee_ori_shift_rad'], 6),
        passed=True,
    ))

    # Test 5: CLAMP_AND_EVAL (exact 0.0100000 exceedance)
    q_b0 = list(q_c26)
    q_b0[4] = 3.13 + 0.0100000
    r5 = screen_goal_endpoint(q_b0, fk_model=fk)
    assert r5['verdict'] == VERDICT_CLAMP and not r5['exclude_prelaunch'], r5
    cases.append(dict(
        name='boundary_0p0100000_clamp_and_eval',
        verdict=r5['verdict'],
        exceed_linf_rad=r5['exceed_linf_rad'],
        passed=True,
    ))

    # Test 6: CLAMP_AND_EVAL (boundary 0.0100005 <= 0.010 + 1e-6)
    q_b1 = list(q_c26)
    q_b1[4] = 3.13 + 0.0100005
    r6 = screen_goal_endpoint(q_b1, fk_model=fk)
    assert r6['verdict'] == VERDICT_CLAMP and not r6['exclude_prelaunch'], r6
    cases.append(dict(
        name='boundary_0p0100005_clamp_and_eval',
        verdict=r6['verdict'],
        exceed_linf_rad=r6['exceed_linf_rad'],
        passed=True,
    ))

    # Test 7: INVALID_GENERATION_EXCLUDE (boundary 0.010002 > 0.010 + 1e-6)
    q_b2 = list(q_c26)
    q_b2[4] = 3.13 + 0.010002
    r7 = screen_goal_endpoint(q_b2, fk_model=fk)
    assert r7['verdict'] == VERDICT_EXCLUDE and r7['exclude_prelaunch'] is True and r7['q_goal_eval'] is None, r7
    cases.append(dict(
        name='boundary_0p010002_invalid_exclude',
        verdict=r7['verdict'],
        exceed_linf_rad=r7['exceed_linf_rad'],
        exclusion_reasons=r7['exclusion_reasons'],
        passed=True,
    ))

    # Test 8: INVALID_GENERATION_EXCLUDE (0.015 > 0.010 + 1e-6)
    q_b3 = list(q_c26)
    q_b3[4] = 3.13 + 0.015
    r8 = screen_goal_endpoint(q_b3, fk_model=fk)
    assert r8['verdict'] == VERDICT_EXCLUDE and r8['exclude_prelaunch'] is True and r8['q_goal_eval'] is None, r8
    cases.append(dict(
        name='boundary_0p015_invalid_exclude',
        verdict=r8['verdict'],
        exceed_linf_rad=round(r8['exceed_linf_rad'], 6),
        exclusion_reasons=r8['exclusion_reasons'],
        passed=True,
    ))

    # Test 9: CLAMP_AND_EVAL (multi-joint lower bound -2.30, -3.14, -1.20)
    q_lo = [0.0, -2.30, 0.0, 0.0, -3.14, 0.0, -1.20]
    r9 = screen_goal_endpoint(q_lo, fk_model=fk)
    assert r9['verdict'] == VERDICT_CLAMP, r9
    assert r9['q_goal_eval'][1] == -2.29 and r9['q_goal_eval'][4] == -3.13 and r9['q_goal_eval'][6] == -1.19
    cases.append(dict(
        name='clamp_and_eval_multi_joint_lower',
        verdict=r9['verdict'],
        exceed_linf_rad=r9['exceed_linf_rad'],
        ee_pos_shift_mm=round(r9['ee_pos_shift_mm'], 4),
        passed=True,
    ))

    # Test 10: INVALID_GENERATION_EXCLUDE (+0.15 rad on joint1 -> trips BOTH joint & EE pos tol)
    q_bad_base = list(q_c26)
    q_bad_base[0] = -3.13 - 0.15
    r10 = screen_goal_endpoint(q_bad_base, fk_model=fk)
    assert r10['verdict'] == VERDICT_EXCLUDE and r10['exclude_prelaunch'] is True, r10
    assert any('exceed_linf_rad' in msg for msg in r10['exclusion_reasons'])
    assert any('ee_pos_shift_m' in msg for msg in r10['exclusion_reasons'])
    cases.append(dict(
        name='invalid_exclude_plus_0p15_joint1_both_gates',
        verdict=r10['verdict'],
        exceed_linf_rad=round(r10['exceed_linf_rad'], 6),
        ee_pos_shift_mm=round(r10['ee_pos_shift_mm'], 4),
        passed=True,
    ))

    # Test 11: INVALID_GENERATION_EXCLUDE (EE position shift gate alone with relaxed joint tol)
    r11 = screen_goal_endpoint(q_bad_base, goal_tolerance_rad=0.20, fk_model=fk)
    assert r11['verdict'] == VERDICT_EXCLUDE and r11['exclude_prelaunch'] is True, r11
    assert any('ee_pos_shift_m' in msg for msg in r11['exclusion_reasons'])
    cases.append(dict(
        name='invalid_exclude_ee_shift_gate_alone',
        verdict=r11['verdict'],
        ee_pos_shift_mm=round(r11['ee_pos_shift_mm'], 4),
        passed=True,
    ))

    # Test 12: FK accuracy cross-check on dev cases 019 & 026
    fk_crosscheck = {}
    if TASKS_POOL_PATH.is_file():
        pool = read(TASKS_POOL_PATH)['cases']
        for cid in (19, 26):
            c = pool[cid]
            T = fk.fk(c['terminal_best_q'])
            err_m = float(np.linalg.norm(T[:3, 3] - np.asarray(c['goal_position'], dtype=float)))
            assert err_m < 0.002, f'Unexpected FK mismatch on case {cid:03d}: {err_m} m'
            fk_crosscheck[f'{cid:03d}'] = dict(case_id=c['case_id'], fk_vs_goal_position_mm=round(err_m * 1000.0, 4))
    cases.append(dict(name='fk_crosscheck_dev_cases_019_026', fk_crosscheck=fk_crosscheck, passed=True))

    # Test 13: TESTLOG logger hook verification (strictly on synthetic temp file; zero real test access)
    with tempfile.TemporaryDirectory(prefix='r39_testlog_unit_') as td:
        td_path = Path(td)
        fake_log = td_path / 'test_file_access.jsonl'
        fake_scene = td_path / 'GEN/01/synthetic_scene.json'
        save(fake_scene, dict(layouts=[dict(layout=1, name='01', q_goal=q_c26)]))
        assert is_sealed_test_path(fake_scene) is True
        assert is_sealed_test_path('/tmp/GEN/04/dev_scene.json') is False
        sres = screen_json_file(
            fake_scene,
            is_test_set=True,
            actor='unit_test',
            purpose='testlog_hook_verification',
            fk_model=fk,
            testlog_path=fake_log,
        )
        assert sres['verdict_counts'][VERDICT_CLAMP] == 1 and sres['testlog_recorded'] is True
        log_lines = [json.loads(ln) for ln in fake_log.read_text(encoding='utf-8').splitlines() if ln.strip()]
        assert len(log_lines) == 2 and log_lines[0]['kind'] == 'header' and log_lines[1]['kind'] == 'test_file_access'
        assert log_lines[1]['sha256'] == sha(fake_scene) and 'UTC+08:00' in log_lines[1]['beijing_time']
    cases.append(dict(name='testlog_hook_isolated_temp_verification', passed=True))

    return dict(all_passed=True, total_tests=len(cases), tests=cases)


def validate_dev_set(output_path=None):
    """Run unit tests + re-verify all 26 dev layouts strictly from dev_goal_limits.json (ZERO test scenes)."""
    fk = URDFKinematics()
    test_report = run_unit_tests(fk_model=fk)

    dev_doc = read(DEV_GOAL_LIMITS_PATH)
    if not dev_doc.get('development_only') or not dev_doc.get('no_test_scenes_accessed'):
        raise RuntimeError(f'Refusing non-dev input: {DEV_GOAL_LIMITS_PATH}')
    layouts = dev_doc['layouts']
    if len(layouts) != 26:
        raise RuntimeError(f'Expected 26 dev layouts, found {len(layouts)}')

    pool_by_case_id = {}
    if TASKS_POOL_PATH.is_file():
        for c in read(TASKS_POOL_PATH)['cases']:
            pool_by_case_id[c['case_id']] = c

    screen = screen_layouts(layouts, fk_model=fk)
    exceeding_summary = []
    for r in screen['results']:
        if r['exceed_linf_rad'] > FLOAT_TOL_RAD:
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

    assert screen['verdict_counts'] == {VERDICT_PASS: 14, VERDICT_CLAMP: 12, VERDICT_EXCLUDE: 0}, screen['verdict_counts']

    report = dict(
        round=39,
        task='P1_2_finalized_endpoint_limit_rule_dev_reverify',
        protocol_section='PROTOCOL_STANDING.md §11 (Round 39 P1.2 locked)',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        development_only=True,
        no_test_scenes_accessed=True,
        test_scenes_sealed_count=len(SEALED_TEST_SCENES),
        locked_rule=dict(
            metric='joint_space_linf_over_native_limits_AND_urdf_fk_ee_shift',
            joint_exceed_threshold_rad=GOAL_JOINT_TOLERANCE_RAD,
            ee_pos_shift_threshold_m=EE_GOAL_POSITION_TOLERANCE_M,
            ee_ori_shift_threshold_rad=EE_GOAL_ORIENTATION_TOLERANCE_RAD,
            float_tolerance_rad=FLOAT_TOL_RAD,
            float_tolerance_m=FLOAT_TOL_M,
            pass_in_bounds_condition='exceed_linf <= 1e-6 rad',
            clamp_and_eval_condition=(
                '1e-6 < exceed_linf <= 0.010 + 1e-6 rad AND ee_pos_shift <= 0.020 + 1e-6 m '
                'AND ee_ori_shift <= 0.200 + 1e-6 rad'
            ),
            exclude_condition='otherwise (automatic pre-launch exclusion, independent of run outcomes)',
            boundary_3p14_vs_3p13_exceed_rad=3.14 - 3.13,
            boundary_3p14_vs_3p13_verdict=VERDICT_CLAMP,
            unified_dev_and_test=True,
        ),
        tolerances=dict(
            authoritative_ee_position_tolerance_m=EE_GOAL_POSITION_TOLERANCE_M,
            authoritative_ee_orientation_tolerance_rad=EE_GOAL_ORIENTATION_TOLERANCE_RAD,
            authoritative_goal_hold_duration_s=GOAL_HOLD_DURATION_S,
            planner_yaml_ik_position_tolerance_m=IK_POSITION_TOLERANCE_M,
            planner_yaml_joint_position_margin_rad=NATIVE_MARGIN_RAD,
            planner_yaml_scp_step_tolerance_inf_rad=SCP_STEP_TOLERANCE_INF_RAD,
            gate_goal_tolerance_rad=GOAL_JOINT_TOLERANCE_RAD,
            gate_float_tol_rad=FLOAT_TOL_RAD,
            gate_float_tol_m=FLOAT_TOL_M,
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

    out_path = Path(output_path) if output_path else (OUT / 'P1/p1_goal_gate_dev_reverify.json')
    save(out_path, report)
    print(f'P1_2_UNIT_TESTS PASS ({test_report["total_tests"]} tests)', flush=True)
    print(f'P1_2_DEV_REVERIFY_SAVED {out_path} sha={sha(out_path)}', flush=True)
    print(f'P1_2_VERDICT_COUNTS {json.dumps(screen["verdict_counts"])}', flush=True)
    for e in exceeding_summary:
        print(
            f"  layout={e['layout']:4d} ({e['name']:5s}) grp={e['group']:13s} case={e['case']} "
            f"joint={','.join(e['violating_joints'])} exceed_linf={e['exceed_linf_rad']:.9f}rad "
            f"ee_shift={e['ee_pos_shift_mm']:.4f}mm/{e['ee_ori_shift_rad']:.4f}rad -> {e['verdict']}",
            flush=True,
        )
    return report


def _require_prereg_lock(lock_path=PREREG_LOCK_PATH):
    """Fail-closed guard: refuse any sealed test-scene access unless PREREG/prereg_lock.json is committed."""
    lp = Path(lock_path)
    if not lp.is_file():
        raise RuntimeError(f'PREREG LOCK MISSING: refusing test-scene access before {lp} exists!')
    lock = read(lp)
    locked_ns = int(lock.get('prereg_locked_wall_ns') or 0)
    if locked_ns <= 0 or lock.get('test_file_access_count_at_lock') != 0:
        raise RuntimeError(f'INVALID PREREG LOCK: {lock}')
    now_ns = time.time_ns()
    if now_ns <= locked_ns:
        raise RuntimeError(f'Clock ordering violation: now_ns={now_ns} <= prereg_locked_wall_ns={locked_ns}')
    return lock


def screen_test_29(output_path=None, *, actor='goal_limit_gate39', purpose='p3_endpoint_limit_gate', testlog_path=TESTLOG_PATH):
    """Screen all 29 sealed GEN test scenes under locked §11 rule AFTER prereg_lock.json, logging every file read."""
    lock = _require_prereg_lock()
    fk = URDFKinematics()
    pool_doc = read(TASKS_POOL_PATH)
    pool_by_case = {c['case_id']: c for c in pool_doc['cases']}

    layouts = []
    for scene_idx in SEALED_TEST_SCENES:
        scene_dir = GEN_ACCEPTED_DIR / f'{scene_idx:02d}'
        res_path = scene_dir / 'result.json'
        world_path = scene_dir / 'scene.world'
        if not res_path.is_file() or not world_path.is_file():
            raise FileNotFoundError(f'Missing sealed test scene files for GEN/{scene_idx:02d}: {res_path}, {world_path}')

        # Log EVERY test file read via common39.log_test_access()
        res_sha = sha(res_path)
        log_test_access(actor, res_path, f'{purpose}:read_result_json', file_sha256=res_sha, log_path=testlog_path)
        meta = read(res_path)

        world_sha = sha(world_path)
        log_test_access(actor, world_path, f'{purpose}:verify_scene_world', file_sha256=world_sha, log_path=testlog_path)
        if meta.get('scene_sha256') and meta['scene_sha256'] != world_sha:
            raise RuntimeError(f'GEN/{scene_idx:02d} world SHA mismatch: {world_sha} != {meta["scene_sha256"]}')
        if meta.get('split') != 'test':
            raise RuntimeError(f'GEN/{scene_idx:02d} unexpected split={meta.get("split")} (expected test)')

        case_num = str(meta['case']).zfill(3)
        case_id = f'phase_e_goal_{case_num}'
        task = pool_by_case[case_id]
        obstacles = [
            dict(
                center_m=[float(v) for v in ob['center_m']],
                size_m=[float(v) for v in ob['size_m']],
                name=ob.get('name', f'generated_box_{i:02d}'),
            )
            for i, ob in enumerate(meta.get('obstacles') or [])
        ]
        layouts.append(
            dict(
                layout=int(scene_idx),
                name=f'{scene_idx:02d}',
                group='sealed_test',
                case=case_num,
                case_id=case_id,
                category=meta.get('category'),
                split='test',
                world=str(world_path),
                world_sha256=world_sha,
                result_json=str(res_path),
                result_json_sha256=res_sha,
                obstacles=obstacles,
                q_start=[float(v) for v in task['initial_q']],
                q_goal=[float(v) for v in task['terminal_best_q']],
                goal_position=[float(v) for v in task['goal_position']],
                goal_orientation=[float(v) for v in task['goal_orientation']],
            )
        )

    screen = screen_layouts(layouts, fk_model=fk)
    enriched = []
    for meta_row, res_row in zip(layouts, screen['results']):
        merged = dict(meta_row)
        merged.update(res_row)
        merged['admitted'] = not res_row['exclude_prelaunch']
        enriched.append(merged)

    admitted_scenes = [r['layout'] for r in enriched if r['admitted']]
    excluded_scenes = [r['layout'] for r in enriched if not r['admitted']]
    clamped_scenes = [r['layout'] for r in enriched if r['verdict'] == VERDICT_CLAMP]

    report = dict(
        round=39,
        task='P3_GOALGATE_test_29_endpoint_limit_screening',
        protocol_section='PROTOCOL_STANDING.md §11 (Round 39 P1.2 locked)',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        prereg_lock_file=str(PREREG_LOCK_PATH),
        prereg_lock_sha256=sha(PREREG_LOCK_PATH),
        prereg_locked_wall_ns=int(lock['prereg_locked_wall_ns']),
        testlog_path=str(testlog_path),
        tasks_pool_path=str(TASKS_POOL_PATH),
        tasks_pool_sha256=sha(TASKS_POOL_PATH),
        urdf_path=str(fk.urdf_path),
        urdf_sha256=fk.urdf_sha256,
        total_test_scenes=len(enriched),
        verdict_counts=screen['verdict_counts'],
        admitted_count=len(admitted_scenes),
        excluded_count=len(excluded_scenes),
        clamped_count=len(clamped_scenes),
        in_bounds_count=screen['verdict_counts'][VERDICT_PASS],
        admitted_scenes=admitted_scenes,
        clamped_scenes=clamped_scenes,
        excluded_scenes=excluded_scenes,
        q_start_all_in_native_bounds=all(r['q_start_in_native_bounds'] for r in enriched),
        scenes=enriched,
        program_sha256=sha(Path(__file__)),
    )

    out_path = Path(output_path) if output_path else (OUT / 'GOALGATE/test_29_screening.json')
    save(out_path, report)
    print(
        f'GOALGATE_TEST_29_DONE total={report["total_test_scenes"]} '
        f'in_bounds={report["in_bounds_count"]} clamped={report["clamped_count"]} '
        f'excluded={report["excluded_count"]} admitted={report["admitted_count"]} '
        f'out={out_path} sha={sha(out_path)}',
        flush=True,
    )
    return report


def main():
    ap = argparse.ArgumentParser(description='Round 39 P1.2 Finalized Endpoint-Limit Screening Gate (§11)')
    ap.add_argument('--run-tests', action='store_true', help='Run unit tests including 1e-6 rad boundary & TESTLOG hook')
    ap.add_argument('--validate-dev', action='store_true', help='Re-verify all 26 dev layouts and write P1 report')
    ap.add_argument('--screen-test-29', action='store_true', help='Screen all 29 sealed GEN test scenes AFTER PREREG lock (writes GOALGATE/test_29_screening.json)')
    ap.add_argument('--screen-json', type=str, default='', help='Generic pre-launch screening of a layouts JSON file')
    ap.add_argument('--log-test-access', action='store_true', help='Record test-file access into TESTLOG/test_file_access.jsonl')
    ap.add_argument('--actor', type=str, default='goal_limit_gate39')
    ap.add_argument('--purpose', type=str, default='p3_endpoint_limit_gate')
    ap.add_argument('--output', type=str, default='', help='Output JSON report path')
    ap.add_argument('--goal-tol-rad', type=float, default=GOAL_JOINT_TOLERANCE_RAD)
    ap.add_argument('--ee-pos-tol-m', type=float, default=EE_GOAL_POSITION_TOLERANCE_M)
    ap.add_argument('--ee-ori-tol-rad', type=float, default=EE_GOAL_ORIENTATION_TOLERANCE_RAD)
    args = ap.parse_args()

    if args.run_tests and not args.validate_dev and not args.screen_json and not args.screen_test_29:
        res = run_unit_tests()
        print(json.dumps(res, indent=2))
        return

    if args.validate_dev:
        validate_dev_set(output_path=args.output or None)
        return

    if args.screen_test_29:
        screen_test_29(
            output_path=args.output or None,
            actor=args.actor,
            purpose=args.purpose,
        )
        return

    if args.screen_json:
        res = screen_json_file(
            args.screen_json,
            is_test_set=args.log_test_access,
            actor=args.actor,
            purpose=args.purpose,
            goal_tolerance_rad=args.goal_tol_rad,
            ee_goal_tolerance_m=args.ee_pos_tol_m,
            ee_ori_tolerance_rad=args.ee_ori_tol_rad,
        )
        if args.output:
            save(Path(args.output), res)
        print(json.dumps(dict(total_checked=res['total_checked'], verdict_counts=res['verdict_counts']), indent=2))
        return

    ap.print_help()


if __name__ == '__main__':
    main()
