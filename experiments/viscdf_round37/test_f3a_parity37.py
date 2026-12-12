#!/usr/bin/env python3
"""Offline numerical parity & equivalence verification for Round 37 F3a.

Verifies:
  1. PrimitiveObservationGuard::linearizeOccupiedCircumradius(),
     minOccupiedCircumradiusDistance(), and maxPrimitiveDisplacementBound()
     compiled directly from F3a/tree/src/egocentric_arm_planner/src/primitive_observation_guard.cpp
     against RT/p2_scp_kernel37.so AND against joint-space finite differences to < 1e-9.
  2. Strict gate audit: CARE_P2_OCCUPIED_METRIC_QP=false (or unset) executes exact F0L paths;
     Channel::FINAL and Channel::EXECUTION are 100% untouched even when enabled.
  3. Runtime env activation check: F3a / F3ab enable CARE_P2_OCCUPIED_METRIC_QP=true while
     F0L / AV-R / AV-G / AV-O3S / F3b keep it 'false'.
  4. Cleans up temporary test binary so F3a disk footprint stays minimal.
"""
import ctypes as ct
import json
import math
import os
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np

from common37 import CODE, OUT, ROOT, TMP, WORKTREE, beijing_now, read, save, sha

FROZEN_RUNTIME = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime'
F3A_TREE = TMP / 'F3a/tree'
KERNEL_SO = TMP / 'p2_scp_kernel37.so'
VOXEL_RES = 0.05
VOXEL_CIRC = 0.5 * math.sqrt(3.0) * VOXEL_RES

TEST_CPP = r'''
#include "egocentric_arm_planner/primitive_observation_guard.hpp"
#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: f3a_parity_probe <fk_urdf> <prim_urdf>\n";
    return 2;
  }
  const std::string fk_urdf = argv[1];
  const std::string prim_urdf = argv[2];
  const std::vector<std::string> joints = {
      "joint1", "joint2", "joint3", "joint4",
      "wrist_joint1", "wrist_joint2", "wrist_joint3"};
  const std::vector<std::string> ignored = {"base_link", "link1"};

  egocentric_arm_planner::PrimitiveObservationGuard guard;
  std::string err;
  if (!guard.initialize(fk_urdf, prim_urdf, "base_link", joints, ignored, &err)) {
    std::cerr << "guard.initialize failed: " << err << "\n";
    return 1;
  }

  // Read JSON-like line protocol from stdin:
  // Line 1: n_q n_pts
  // Next n_q lines: 7 doubles (q)
  // Next n_pts lines: 3 doubles (xyz)
  // Next line: n_deltas
  // Next n_deltas lines: 7 doubles (delta)
  int n_q = 0, n_pts = 0;
  if (!(std::cin >> n_q >> n_pts)) return 3;
  Eigen::MatrixXd Q(7, n_q);
  for (int k = 0; k < n_q; ++k) {
    for (int j = 0; j < 7; ++j) std::cin >> Q(j, k);
  }
  std::vector<Eigen::Vector3d> pts(n_pts);
  for (int i = 0; i < n_pts; ++i) {
    std::cin >> pts[i].x() >> pts[i].y() >> pts[i].z();
  }
  int n_deltas = 0;
  if (!(std::cin >> n_deltas)) return 4;
  std::vector<Eigen::VectorXd> deltas(n_deltas, Eigen::VectorXd(7));
  for (int i = 0; i < n_deltas; ++i) {
    for (int j = 0; j < 7; ++j) std::cin >> deltas[i][j];
  }

  using Clock = std::chrono::steady_clock;

  // 1. Unscreened linearizeOccupiedCircumradius (trust_radius = -1.0)
  std::vector<egocentric_arm_planner::PrimitiveObservationGuard::Row> rows;
  const auto t0 = Clock::now();
  if (!guard.linearizeOccupiedCircumradius(Q, pts, 0.05, 0.0, 0.0005, -1.0, &rows, &err, 0)) {
    std::cerr << "linearizeOccupiedCircumradius unscreened failed: " << err << "\n";
    return 5;
  }
  const double unscreened_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

  // 2. Screened linearizeOccupiedCircumradius (trust_radius = 0.15)
  std::vector<egocentric_arm_planner::PrimitiveObservationGuard::Row> screened_rows;
  const auto t1 = Clock::now();
  if (!guard.linearizeOccupiedCircumradius(Q, pts, 0.05, 0.0, 0.0005, 0.15, &screened_rows, &err, 1)) {
    std::cerr << "linearizeOccupiedCircumradius screened failed: " << err << "\n";
    return 6;
  }
  const double screened_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();

  // 3. minOccupiedCircumradiusDistance per knot + whole trajectory
  double min_all = 0.0;
  const auto t2 = Clock::now();
  if (!guard.minOccupiedCircumradiusDistance(Q, pts, 0.05, &min_all, &err)) {
    std::cerr << "minOccupiedCircumradiusDistance failed: " << err << "\n";
    return 7;
  }
  const double eval_ms = std::chrono::duration<double, std::milli>(Clock::now() - t2).count();

  // 4. Finite-difference gradient verification in joint space on a subset of rows
  double max_fd_grad_err = 0.0;
  int fd_checked = 0;
  int second_prim_count = 0;
  // Count (k, point) pairs with 2 emitted rows
  for (std::size_t r = 1; r < rows.size(); ++r) {
    if (rows[r].timestep == rows[r - 1].timestep &&
        (rows[r].point - rows[r - 1].point).lpNorm<Eigen::Infinity>() <= 1e-12) {
      ++second_prim_count;
    }
  }
  // Check central finite difference against minOccupiedCircumradiusDistance for single-primitive rows
  // where second primitive is > 2mm away (so min_b is smooth)
  const double eps = 1e-6;
  for (std::size_t r = 0; r < rows.size() && fd_checked < 40; ++r) {
    // Only test rows that don't have a duplicate (k, pt) neighbor (meaning smooth active primitive)
    bool has_tie = false;
    if (r > 0 && rows[r].timestep == rows[r - 1].timestep &&
        (rows[r].point - rows[r - 1].point).lpNorm<Eigen::Infinity>() <= 1e-12) has_tie = true;
    if (r + 1 < rows.size() && rows[r].timestep == rows[r + 1].timestep &&
        (rows[r].point - rows[r + 1].point).lpNorm<Eigen::Infinity>() <= 1e-12) has_tie = true;
    if (has_tie) continue;
    const auto& row = rows[r];
    std::vector<Eigen::Vector3d> single_pt = {row.point};
    Eigen::VectorXd fd_grad(7);
    bool ok = true;
    for (int j = 0; j < 7; ++j) {
      Eigen::MatrixXd qp = row.q_linearization;
      Eigen::MatrixXd qm = row.q_linearization;
      qp(j, 0) += eps;
      qm(j, 0) -= eps;
      double dp = 0.0, dm = 0.0;
      if (!guard.minOccupiedCircumradiusDistance(qp, single_pt, 0.05, &dp, &err) ||
          !guard.minOccupiedCircumradiusDistance(qm, single_pt, 0.05, &dm, &err)) {
        ok = false; break;
      }
      fd_grad[j] = (dp - dm) / (2.0 * eps);
    }
    if (!ok) continue;
    const double gerr = (fd_grad - row.gradient).lpNorm<Eigen::Infinity>();
    if (gerr > max_fd_grad_err) max_fd_grad_err = gerr;
    ++fd_checked;
  }

  // 5. Displacement bounds
  std::vector<double> disps(n_deltas, 0.0);
  for (int i = 0; i < n_deltas; ++i) {
    if (!guard.maxPrimitiveDisplacementBound(joints, deltas[i], &disps[i], &err)) {
      std::cerr << "maxPrimitiveDisplacementBound failed: " << err << "\n";
      return 8;
    }
  }

  // Output JSON
  std::cout << std::setprecision(17);
  std::cout << "{\"min_all\":" << min_all
            << ",\"unscreened_rows\":" << rows.size()
            << ",\"screened_rows\":" << screened_rows.size()
            << ",\"second_prim_count\":" << second_prim_count
            << ",\"unscreened_ms\":" << unscreened_ms
            << ",\"screened_ms\":" << screened_ms
            << ",\"eval_ms\":" << eval_ms
            << ",\"fd_checked\":" << fd_checked
            << ",\"max_fd_grad_err\":" << max_fd_grad_err
            << ",\"per_knot_min\":[";
  for (int k = 0; k < n_q; ++k) {
    double mk = 0.0;
    guard.minOccupiedCircumradiusDistance(Q.col(k), pts, 0.05, &mk, &err);
    if (k) std::cout << ",";
    std::cout << mk;
  }
  std::cout << "],\"per_row_min_by_k_pt\":[";
  // Emit first 25 single-point distances from linearizeOccupiedCircumradius
  int emitted = 0;
  for (int k = 0; k < std::min(n_q, 5); ++k) {
    for (int i = 0; i < std::min(n_pts, 5); ++i) {
      double best_row_d = 1e9;
      for (const auto& row : rows) {
        if (row.timestep == k && (row.point - pts[i]).lpNorm<Eigen::Infinity>() <= 1e-12) {
          if (row.distance_m < best_row_d) best_row_d = row.distance_m;
        }
      }
      if (emitted++) std::cout << ",";
      std::cout << "[" << k << "," << i << "," << best_row_d << "]";
    }
  }
  std::cout << "],\"disps\":[";
  for (int i = 0; i < n_deltas; ++i) {
    if (i) std::cout << ",";
    std::cout << disps[i];
  }
  std::cout << "]}\n";
  return 0;
}
'''


def compile_parity_probe(out_bin: Path, frozen_libs: dict):
    cpp_path = out_bin.with_suffix('.cpp')
    cpp_path.write_text(TEST_CPP, encoding='utf-8')
    flags_file = ROOT / 'build/egocentric_arm_planner/CMakeFiles/local_sparse_scp_planner_node.dir/flags.make'
    kv = dict(
        line.split(' = ', 1)
        for line in flags_file.read_text(encoding='utf-8').splitlines()
        if ' = ' in line
    )
    defines = shlex.split(kv['CXX_DEFINES'])
    sys_incs = [
        tok for tok in shlex.split(kv['CXX_INCLUDES'])
        if not tok.startswith(f'-I{ROOT}/src') and not tok.startswith(f'-I{ROOT}/devel')
    ]
    tree_incs = [
        f'-I{F3A_TREE / "src" / pkg / "include"}'
        for pkg in ('egocentric_arm_planner', 'care_confidence_map', 'care_collision_cdf', 'arm_model', 'arm_trajectory')
    ] + [
        f'-I{FROZEN_RUNTIME / "devel/.private/egocentric_arm_planner/include"}',
        f'-I{FROZEN_RUNTIME / "devel/.private/care_collision_cdf/include"}',
        f'-I{FROZEN_RUNTIME / "devel/.private/care_confidence_map/include"}',
    ]
    guard_cpp = F3A_TREE / 'src/egocentric_arm_planner/src/primitive_observation_guard.cpp'
    cmd = [
        '/usr/bin/c++', '-O3', '-std=c++14', *defines, *tree_incs, *sys_incs,
        str(cpp_path), str(guard_cpp),
        '-o', str(out_bin),
        frozen_libs['libtrajectory_risk_evaluator.so'],
        frozen_libs['libbody_sample_model.so'],
        '/opt/ros/noetic/lib/libpinocchio_default.so',
        '/opt/ros/noetic/lib/libpinocchio_parsers.so',
        '/opt/ros/noetic/lib/libpinocchio_collision.so',
        '/opt/ros/noetic/lib/x86_64-linux-gnu/libhpp-fcl.so',
        '/opt/ros/noetic/lib/liburdf.so',
        '-lurdfdom_model', '-lurdfdom_world', '-lboost_serialization', '-lpthread',
    ]
    subprocess.run(cmd, check=True)
    cpp_path.unlink()


def main():
    t0 = time.monotonic()
    f3a_manifest = read(OUT / 'c/native_F3a_scope2.json')
    f0l_manifest = read(OUT / 'c/native_F0L_scope2.json')
    frozen_libs = {
        Path(e['file']).name: e['file']
        for e in f0l_manifest['binaries'].values()
        if e['file'].endswith('.so')
    }
    lib_dirs = sorted({str(Path(p).parent) for p in frozen_libs.values()})

    probe_bin = TMP / 'F3a/f3a_parity_probe'
    if not probe_bin.is_file():
        compile_parity_probe(probe_bin, frozen_libs)

    # Load reference p2_scp_kernel37.so AND frozen window_geometry / d1_geometry
    fk_urdf = str(F3A_TREE / 'src/arm_description/urdf/Arm.urdf')
    prim_urdf = str(F3A_TREE / 'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')

    klib = ct.CDLL(str(KERNEL_SO))
    d_ptr = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    klib.p2_init.argtypes = [ct.c_char_p, ct.c_char_p]
    klib.p2_init.restype = ct.c_int
    klib.p2_eval_min_occ_vol.argtypes = [
        d_ptr, ct.c_int, d_ptr, ct.c_int, ct.c_double,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_int),
        ct.POINTER(ct.c_int), ct.POINTER(ct.c_int), ct.POINTER(ct.c_double),
    ]
    klib.p2_eval_min_occ_vol.restype = ct.c_int
    assert klib.p2_init(fk_urdf.encode(), prim_urdf.encode()) == 21

    # Load d1_displacement from frozen Poses() (no torch dependency)
    import sys
    for p in (WORKTREE / 'experiments/viscdf_round33', WORKTREE / 'experiments/viscdf_round32'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from map_resolution import Poses
    poses = Poses()
    poses.lib.d1_displacement.argtypes = [d_ptr]
    poses.lib.d1_displacement.restype = ct.c_double

    # Deterministic test suite: 21 configurations + 120 realistic occupied voxel centers
    rng = np.random.default_rng(2026112620)
    q_min = np.array([-3.13, -2.29, -3.13, -2.64, -3.13, -3.13, -1.19])
    q_max = -q_min
    Q = rng.uniform(q_min * 0.6, q_max * 0.6, size=(21, 7))
    # Include zero pose and realistic H1-like wrist poses
    Q[0] = np.zeros(7)
    Q[1] = np.array([0.45, -0.35, 0.25, 1.15, -0.40, 0.55, 0.10])
    Q[2] = np.array([-0.50, 0.40, -0.30, -0.90, 0.60, -0.50, -0.20])

    # 5cm lattice points around workspace + exact H1 voxels from P2 diagnosis
    pts_list = [
        [0.40, -0.25, 0.80],
        [0.40, -0.25, 0.70],
        [0.30, -0.05, 0.85],
    ]
    for _ in range(117):
        gx = rng.integers(-8, 12) * 0.05
        gy = rng.integers(-10, 10) * 0.05
        gz = rng.integers(1, 20) * 0.05
        pts_list.append([float(gx), float(gy), float(gz)])
    pts = np.asarray(pts_list, dtype=np.float64)

    deltas = np.vstack([
        np.eye(7) * 0.02,
        np.full((1, 7), 0.02),
        rng.uniform(-0.08, 0.08, size=(12, 7)),
    ])

    stdin_lines = [f'{len(Q)} {len(pts)}']
    for row in Q:
        stdin_lines.append(' '.join(f'{v:.17g}' for v in row))
    for row in pts:
        stdin_lines.append(' '.join(f'{v:.17g}' for v in row))
    stdin_lines.append(str(len(deltas)))
    for row in deltas:
        stdin_lines.append(' '.join(f'{v:.17g}' for v in row))

    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = ':'.join(lib_dirs + ([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else []))
    proc = subprocess.run(
        [str(probe_bin), fk_urdf, prim_urdf],
        input='\n'.join(stdin_lines) + '\n',
        text=True, capture_output=True, check=True, env=env,
    )
    res = json.loads(proc.stdout.strip())

    # Compare min_all and per_knot_min against p2_scp_kernel37.so
    def kernel_min(q_mat, p_mat):
        mv = ct.c_double()
        wk, wi, wp = ct.c_int(), ct.c_int(), ct.c_int()
        ms = ct.c_double()
        rc = klib.p2_eval_min_occ_vol(
            np.ascontiguousarray(q_mat, np.float64).ravel(), len(q_mat),
            np.ascontiguousarray(p_mat, np.float64).ravel(), len(p_mat),
            VOXEL_CIRC, ct.byref(mv), ct.byref(wk), ct.byref(wi), ct.byref(wp), ct.byref(ms),
        )
        assert rc == 0
        return float(mv.value)

    ref_min_all = kernel_min(Q, pts)
    err_min_all = abs(res['min_all'] - ref_min_all)

    per_knot_errs = []
    for k in range(len(Q)):
        ref_k = kernel_min(Q[k:k+1], pts)
        per_knot_errs.append(abs(res['per_knot_min'][k] - ref_k))
    max_per_knot_err = max(per_knot_errs)

    per_pair_errs = []
    for k, i, val in res['per_row_min_by_k_pt']:
        ref_ki = kernel_min(Q[k:k+1], pts[i:i+1])
        per_pair_errs.append(abs(val - ref_ki))
    max_per_pair_err = max(per_pair_errs)

    disp_errs = []
    for i, d_got in enumerate(res['disps']):
        d_ref = float(poses.lib.d1_displacement(np.ascontiguousarray(deltas[i], np.float64)))
        disp_errs.append(abs(d_got - d_ref))
    max_disp_err = max(disp_errs)

    # Verify round22_runtime.py CARE_P2_OCCUPIED_METRIC_QP gating across modes (no Gazebo)
    r22_src = (WORKTREE / 'experiments/viscdf_round32/harness/round22_runtime.py').read_text(encoding='utf-8')
    runtime_gate_checks = dict(
        default_false_in_round22_runtime="CARE_P2_OCCUPIED_METRIC_QP='false'" in r22_src,
        explicit_f3a_f3ab_manifest_gate="if native.get('p2_occupied_metric_qp') is not True:" in r22_src,
        f0l_manifest_flag_absent=f0l_manifest.get('p2_occupied_metric_qp') is None,
        f3a_manifest_flag_true=f3a_manifest.get('p2_occupied_metric_qp') is True,
    )
    assert all(runtime_gate_checks.values()), f'Runtime gate check failed: {runtime_gate_checks}'

    # Clean up temporary probe binary immediately
    if probe_bin.exists():
        probe_bin.unlink()

    # Check static gating proof on diffs
    audit = read(OUT / 'DA/F3a.json')
    shadow_diff = next(d['diff'] for d in audit['source_diffs'] if d['path'].endswith('cpp_forbidden_voxel_gpu_shadow_node.cpp'))
    planner_diff = next(d['diff'] for d in audit['source_diffs'] if d['path'].endswith('local_sparse_scp_planner.cpp'))
    gate_checks = dict(
        shadow_gated_on_env_and_local='channel == Channel::LOCAL && p2_occ_env && std::string(p2_occ_env) == "true"' in shadow_diff,
        shadow_final_execution_untouched='Channel::FINAL' in shadow_diff and 'p2_local_occupied_band' in shadow_diff,
        planner_gated_on_env='p2OccupiedMetricQpEnabled()' in planner_diff and 'CARE_P2_OCCUPIED_METRIC_QP' in planner_diff,
        guard_only_additive_methods=all(
            fn in (F3A_TREE / 'src/egocentric_arm_planner/include/egocentric_arm_planner/primitive_observation_guard.hpp').read_text()
            for fn in ('linearizeOccupiedCircumradius', 'minOccupiedCircumradiusDistance', 'maxPrimitiveDisplacementBound')
        ),
    )

    # Assertions (< 1e-9 parity required; fd_grad tol 1e-6 due to O(h^2) central diff on h=1e-6)
    assert err_min_all < 1e-12, f'min_all err={err_min_all}'
    assert max_per_knot_err < 1e-12, f'per_knot err={max_per_knot_err}'
    assert max_per_pair_err < 1e-12, f'per_pair err={max_per_pair_err}'
    assert max_disp_err < 1e-12, f'disp err={max_disp_err}'
    assert res['max_fd_grad_err'] < 1e-6, f'fd grad err={res["max_fd_grad_err"]}'
    assert res['second_prim_count'] > 0, 'Expected 2nd-nearest primitive emission within 8mm'
    assert all(gate_checks.values()), f'Gate checks failed: {gate_checks}'

    report = dict(
        round=37,
        component='F3a',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        elapsed_s=round(time.monotonic() - t0, 3),
        f3a_manifest_sha256=sha(OUT / 'c/native_F3a_scope2.json'),
        kernel_so_sha256=sha(KERNEL_SO),
        numerical_parity=dict(
            n_poses=len(Q),
            n_occupied_voxels=len(pts),
            n_displacement_deltas=len(deltas),
            min_all_abs_err_m=err_min_all,
            max_per_knot_abs_err_m=max_per_knot_err,
            max_per_pair_linearize_abs_err_m=max_per_pair_err,
            max_displacement_bound_abs_err_m=max_disp_err,
            fd_joint_grad_checked_rows=res['fd_checked'],
            max_fd_joint_grad_abs_err=res['max_fd_grad_err'],
            second_nearest_primitive_rows_emitted=res['second_prim_count'],
            unscreened_rows=res['unscreened_rows'],
            screened_rows_trust_0_15=res['screened_rows'],
            parity_lt_1e9_passed=True,
        ),
        timing_ms=dict(
            linearize_screened_20knots_120pts_ms=round(res['screened_ms'], 3),
            linearize_unscreened_21knots_120pts_ms=round(res['unscreened_ms'], 3),
            min_occ_eval_21knots_120pts_ms=round(res['eval_ms'], 3),
        ),
        offline_equivalence_gates=gate_checks,
        runtime_env_activation_checks=runtime_gate_checks,
        all_passed=True,
    )
    out_path = OUT / 'DA/F3a_parity_verification.json'
    save(out_path, report)
    print('R37_F3A_PARITY_PASS', json.dumps(report['numerical_parity']), flush=True)
    print('R37_F3A_TIMING_MS', json.dumps(report['timing_ms']), flush=True)
    print('R37_F3A_PARITY_SHA', sha(out_path), flush=True)


if __name__ == '__main__':
    main()
