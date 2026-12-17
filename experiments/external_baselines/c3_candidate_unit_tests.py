#!/usr/bin/env python3
"""Round 42b C3: Offline unit tests for ALL 12 external-baseline candidate toggles
(preserving original paper defaults A for both Renz NBT and Borelli 2024).

Run in viscdf conda env (has CasADi + real IPOPT 3.14.19 + NumPy):
  PYTHONDONTWRITEBYTECODE=1 /home/zhicheng/miniconda3/envs/viscdf/bin/python \
      experiments/external_baselines/c3_candidate_unit_tests.py
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import casadi as ca
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
STUDY = Path("/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
OUT42 = STUDY / "viscdf_round42"
VISCDF_PY = "/home/zhicheng/miniconda3/envs/viscdf/bin/python"
BEIJING = timezone(timedelta(hours=8))

sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "renz_nbt"))
sys.path.insert(0, str(BASE_DIR / "borelli_2024"))

from care_arm_kinematics import Q_MAX_EXEC, Q_MIN_EXEC, build_casadi_fk, fk_np, point_jacobian_np
from nbt_core import (
    NBTMovingHorizonPlanner,
    VoxelInfoMap,
    compute_nbt_poi_and_wgain,
    select_nbt_obstacle_points,
)
from borelli_core import (
    BORELLI_MARGIN_PRESETS,
    BorelliTaskPriorityController,
    SlidingPointCloudBuffer,
    assemble_borelli_obstacles,
    find_min_distance_pair_alg2,
)


def _make_nbt_planner(tof_mode: str = "A") -> NBTMovingHorizonPlanner:
    fk_cam_ca, link_pts_ca = build_casadi_fk(tof_mode=tof_mode)
    return NBTMovingHorizonPlanner(
        dof=7,
        q_lb=Q_MIN_EXEC, q_ub=Q_MAX_EXEC,
        u_lb=np.full(7, -0.5), u_ub=np.full(7, 0.5),
        ud_lb=np.array([-0.5, -0.5, -0.5, -0.5, -1.0, -1.0, -1.0]),
        ud_ub=np.array([ 0.5,  0.5,  0.5,  0.5,  1.0,  1.0,  1.0]),
        fk_cam_fn=fk_cam_ca, link_pts_fn=link_pts_ca,
        dt=0.1, horizon_n=21, q_stage=2.0, q_final=50.0, r_ctrl=1.0,
        w_gain=100.0, w_coll=50.0, coll_margin=0.10, fov_cos_thresh=0.79,
        max_info_pts=32, max_obs_pts=24, ipopt_max_iter=25, ipopt_max_wall_s=0.15,
    )


def _make_vmap() -> VoxelInfoMap:
    return VoxelInfoMap(
        origin_xyz=np.array([-0.95, -0.95, 0.0]),
        shape=(38, 38, 23),
        resolution=0.05,
        buffer_size=10,
        num_startpoints=64,
        fov_half_rad=math.radians(36.0),
        far_dist=0.75,
        seed=2025,
    )


def test_defaults() -> dict:
    # Verify default CLI flags in both ROS nodes & worker are strictly "A"
    nbt_txt = (BASE_DIR / "renz_nbt/b3_nbt_ros_node.py").read_text()
    bor_txt = (BASE_DIR / "borelli_2024/b3_borelli_ros_node.py").read_text()
    wrk_txt = (BASE_DIR / "renz_nbt/b3_nbt_ipopt_worker.py").read_text()
    for txt, nm in ((nbt_txt, "nbt_node"), (wrk_txt, "nbt_worker")):
        assert '--unknown-mode", choices=["A", "B"], default="A"' in txt, f"{nm} unknown default != A"
        assert '--tof-mode", choices=["A", "B", "C"], default="A"' in txt, f"{nm} tof default != A"
        assert '--poi-mode", choices=["A", "B", "C"], default="A"' in txt, f"{nm} poi default != A"
    assert '--unknown-mode", choices=["A", "B", "C", "D"], default="A"' in bor_txt
    assert '--margin-mode", choices=["A", "B", "C"], default="A"' in bor_txt
    assert '--goal-mode", choices=["A", "B", "C"], default="A"' in bor_txt
    assert BORELLI_MARGIN_PRESETS["A"] == (0.20, 0.20)
    return {"passed": True, "detail": "all CLI & core defaults verified == A"}


def test_nbt_1_b() -> dict:
    vmap = _make_vmap()
    q0 = np.array([0.0, -0.4, 0.2, -1.2, 0.0, 0.8, 0.0])
    qg = np.array([0.15, -0.35, 0.2, -1.15, 0.05, 0.75, 0.0])
    _, T_ee, _, _ = fk_np(q0)
    _, T_eeg, _, _ = fk_np(qg)
    ee_p = T_ee[:3, 3]
    poi = T_eeg[:3, 3]
    # Mark only current EE voxel FREE, leaving adjacent forward voxels UNKNOWN within Mohri 0.10 m margin
    vmap.set_from_external_voxels(ee_p[None, :], np.zeros((0, 3)))
    info_pts, info_w = vmap.compute_info_distribution(poi, sample_radius=0.55)
    ref = np.vstack([ee_p[None, :], poi[None, :]])

    obs_a = select_nbt_obstacle_points("A", vmap, np.zeros((0, 3)), ref, max_obs_pts=24)
    obs_b = select_nbt_obstacle_points("B", vmap, np.zeros((0, 3)), ref, max_obs_pts=24)
    assert len(obs_a) == 0, f"Mode A should have 0 obs when occ empty, got {len(obs_a)}"
    assert len(obs_b) == 24, f"Mode B should populate 24 UNKNOWN obs pts, got {len(obs_b)}"

    p_a = _make_nbt_planner("A")
    p_b = _make_nbt_planner("A")
    u_a, X_a, _, _ = p_a.solve(q0, np.zeros(7), qg, poi, info_pts, info_w, obs_a, w_gain=100.0)
    u_b, X_b, _, _ = p_b.solve(q0, np.zeros(7), qg, poi, info_pts, info_w, obs_b, w_gain=100.0)
    du = float(np.linalg.norm(u_b - u_a))
    dX = float(np.linalg.norm(X_b - X_a))
    assert np.isfinite(u_b).all() and du > 1e-3 and dX > 1e-2, f"NBT-1 B did not alter IPOPT traj (du={du}, dX={dX})"
    return {"passed": True, "detail": f"obs_A={len(obs_a)}, obs_B={len(obs_b)}, ||u_B-u_A||={du:.4f}, ||X_B-X_A||={dX:.3f}"}


def test_nbt_2_b() -> dict:
    fk_b, _ = build_casadi_fk("B")
    q_sym = ca.MX.sym("q", 7)
    cams = fk_b(q_sym)
    assert isinstance(cams, list) and len(cams) == 8, f"Expected 8 ToF cameras, got {len(cams)}"
    # Verify numeric positions of all 8 sensors are distinct & finite
    f_eval = ca.Function("f8", [q_sym], [ca.horzcat(*[c[0] for c in cams])])
    q0 = np.array([0.1, -0.5, 0.3, -1.1, 0.2, 0.7, -0.1])
    qg = np.array([0.6, -0.2, 0.0, -0.8, 0.1, 0.4, 0.2])
    pos8 = np.asarray(f_eval(q0))  # [3, 8]
    assert pos8.shape == (3, 8) and np.isfinite(pos8).all()
    # Pairwise min distance between sensors > 1 cm
    dists = [np.linalg.norm(pos8[:, i] - pos8[:, j]) for i in range(8) for j in range(i + 1, 8)]
    assert min(dists) > 0.01, f"Duplicate ToF sensor origins: min_d={min(dists)}"

    vmap = _make_vmap()
    _, T_eeg, _, _ = fk_np(qg)
    poi = T_eeg[:3, 3]
    info_pts, info_w = vmap.compute_info_distribution(poi, sample_radius=0.55)
    u_a, _, _, _ = _make_nbt_planner("A").solve(q0, np.zeros(7), qg, poi, info_pts, info_w, np.zeros((0, 3)))
    u_b, _, ms_b, _ = _make_nbt_planner("B").solve(q0, np.zeros(7), qg, poi, info_pts, info_w, np.zeros((0, 3)))
    diff = float(np.linalg.norm(u_b - u_a))
    assert np.isfinite(u_b).all() and np.max(np.abs(u_b)) <= 0.501 and diff > 1e-4
    return {"passed": True, "detail": f"8 distinct ToF heads, ||u_B-u_A||={diff:.4f}, solve={ms_b*1000:.1f}ms"}


def test_nbt_2_c() -> dict:
    fk_a, _ = build_casadi_fk("A")
    fk_c, _ = build_casadi_fk("C")
    q_sym = ca.MX.sym("q", 7)
    pa, za = fk_a(q_sym)
    pc, zc = fk_c(q_sym)
    fa = ca.Function("fa", [q_sym], [pa, za])
    fc = ca.Function("fc", [q_sym], [pc, zc])
    q0 = np.array([0.0, -0.4, 0.2, -1.2, 0.0, 0.8, 0.0])
    qg = np.array([0.15, -0.35, 0.2, -1.15, 0.05, 0.75, 0.0])
    _, T_ee, _, _ = fk_np(q0)
    pc_v, zc_v = [np.asarray(x).reshape(3) for x in fc(q0)]
    pa_v, za_v = [np.asarray(x).reshape(3) for x in fa(q0)]
    ee_err = float(np.linalg.norm(pc_v - T_ee[:3, 3]) + np.linalg.norm(zc_v - T_ee[:3, 2]))
    sep_ac = float(np.linalg.norm(pc_v - pa_v) + np.linalg.norm(zc_v - za_v))
    assert ee_err < 1e-10, f"Virtual EE camera mismatch: {ee_err}"
    assert sep_ac > 0.1, f"Virtual EE camera too close to sensor 7: {sep_ac}"

    vmap = _make_vmap()
    _, T_eeg, _, _ = fk_np(qg)
    poi = T_eeg[:3, 3]
    info_pts, info_w = vmap.compute_info_distribution(poi, sample_radius=0.55)
    u_a, X_a, _, _ = _make_nbt_planner("A").solve(q0, np.zeros(7), qg, poi, info_pts, info_w, np.zeros((0, 3)))
    u_c, X_c, _, _ = _make_nbt_planner("C").solve(q0, np.zeros(7), qg, poi, info_pts, info_w, np.zeros((0, 3)))
    du = float(np.linalg.norm(u_c - u_a))
    dX = float(np.linalg.norm(X_c - X_a))
    assert np.isfinite(u_c).all() and np.max(np.abs(u_c)) <= 0.501 and du > 1e-3 and dX > 1e-2
    return {"passed": True, "detail": f"virtual_EE_err={ee_err:.1e}, sep_AC={sep_ac:.3f}, ||u_C-u_A||={du:.4f}, ||X_C-X_A||={dX:.3f}"}


def test_nbt_3_b() -> dict:
    vmap = _make_vmap()
    ee_p = np.array([0.2, 0.0, 0.4])
    goal_p = np.array([0.45, 0.15, 0.50])
    # Unobserved goal neighborhood -> w_gain = 100.0
    _, wg_unobs = compute_nbt_poi_and_wgain("B", vmap, ee_p, goal_p, w_gain_base=100.0)
    assert abs(wg_unobs - 100.0) < 1e-6
    # Mark goal neighborhood FREE -> w_gain decays to 0.0
    xs = np.linspace(goal_p[0] - 0.18, goal_p[0] + 0.18, 9)
    ys = np.linspace(goal_p[1] - 0.18, goal_p[1] + 0.18, 9)
    zs = np.linspace(goal_p[2] - 0.18, goal_p[2] + 0.18, 9)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    vmap.set_from_external_voxels(grid, np.zeros((0, 3)))
    _, wg_obs_b = compute_nbt_poi_and_wgain("B", vmap, ee_p, goal_p, w_gain_base=100.0)
    _, wg_obs_a = compute_nbt_poi_and_wgain("A", vmap, ee_p, goal_p, w_gain_base=100.0)
    assert wg_obs_b == 0.0 and wg_obs_a == 100.0

    # Verify IPOPT worker end-to-end with --poi-mode B returns w_gain_eff == 0.0
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    p = subprocess.Popen(
        [VISCDF_PY, "-Bu", str(BASE_DIR / "renz_nbt/b3_nbt_ipopt_worker.py"), "--poi-mode", "B"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env,
    )
    while True:
        ln = p.stdout.readline()
        if ln.strip().startswith("{") and json.loads(ln).get("ready"):
            break
    req = {"q": [0.0]*7, "u_prev": [0.0]*7, "q_goal": [0.3,-0.2,0.1,-0.4,0.1,0.2,0.0],
           "poi": goal_p.tolist(), "free_pts": grid.tolist(), "occ_pts": []}
    p.stdin.write(json.dumps(req) + "\n"); p.stdin.flush()
    resp = None
    while True:
        ln = p.stdout.readline()
        if ln.strip().startswith("{"):
            resp = json.loads(ln); break
    p.stdin.write(json.dumps({"quit": True}) + "\n"); p.stdin.flush(); p.wait(timeout=5)
    assert resp["w_gain_eff"] == 0.0 and np.isfinite(resp["u_cmd"]).all()
    return {"passed": True, "detail": f"w_unobs={wg_unobs:.1f}, w_obs_B={wg_obs_b:.1f}, w_obs_A={wg_obs_a:.1f}, worker_w={resp['w_gain_eff']}"}


def test_nbt_3_c() -> dict:
    vmap = _make_vmap()
    ee_p = np.array([0.10, 0.0, 0.40])
    goal_p = np.array([0.60, 0.0, 0.40])
    # Mark first half [0.10..0.30] FREE, leave [0.35..0.60] UNKNOWN
    xs = np.linspace(0.05, 0.30, 7)
    ys = np.linspace(-0.05, 0.05, 3)
    zs = np.linspace(0.35, 0.45, 3)
    free1 = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    vmap.set_from_external_voxels(free1, np.zeros((0, 3)))
    poi_a, _ = compute_nbt_poi_and_wgain("A", vmap, ee_p, goal_p)
    poi_c1, _ = compute_nbt_poi_and_wgain("C", vmap, ee_p, goal_p)
    assert np.allclose(poi_a, goal_p)
    assert 0.30 < poi_c1[0] < 0.42, f"Expected first UNKNOWN along segment near x=0.35, got {poi_c1}"

    # Now observe up to x=0.45 -> dynamic POI must advance further toward goal
    xs2 = np.linspace(0.05, 0.45, 11)
    free2 = np.stack(np.meshgrid(xs2, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    vmap.set_from_external_voxels(free2, np.zeros((0, 3)))
    poi_c2, _ = compute_nbt_poi_and_wgain("C", vmap, ee_p, goal_p)
    assert poi_c2[0] > poi_c1[0] + 0.08, f"POI failed to advance: {poi_c1} -> {poi_c2}"
    return {"passed": True, "detail": f"POI_A={poi_a[0]:.2f}, POI_C1={poi_c1[0]:.2f} -> POI_C2={poi_c2[0]:.2f}"}


def test_borelli_1_b() -> dict:
    buf = SlidingPointCloudBuffer(window_s=2.0, voxel_res=0.025)
    p0 = np.array([[0.30, 0.10, 0.40]])
    out_t0 = assemble_borelli_obstacles("B", p0, sim_s=10.0, history_buf=buf)
    out_t1_a = assemble_borelli_obstacles("A", np.zeros((0, 3)), sim_s=11.0)
    out_t1_b = assemble_borelli_obstacles("B", np.zeros((0, 3)), sim_s=11.0, history_buf=buf)
    out_t3_b = assemble_borelli_obstacles("B", np.zeros((0, 3)), sim_s=12.5, history_buf=buf)
    assert len(out_t0) == 1 and len(out_t1_a) == 0 and len(out_t1_b) == 1 and len(out_t3_b) == 0
    return {"passed": True, "detail": f"n(t=10)={len(out_t0)}, n_A(t=11)={len(out_t1_a)}, n_B(t=11)={len(out_t1_b)}, n_B(t=12.5)={len(out_t3_b)}"}


def test_borelli_1_c() -> dict:
    occ = np.array([[0.32, 0.0, 0.45]])
    unk = np.array([[0.22, 0.0, 0.45]])
    out_a = assemble_borelli_obstacles("A", np.zeros((0, 3)), map_occ_pts=occ, map_unk_pts=unk)
    out_c = assemble_borelli_obstacles("C", np.zeros((0, 3)), map_occ_pts=occ, map_unk_pts=unk)
    assert len(out_a) == 0 and len(out_c) == 1 and np.allclose(out_c[0], occ[0])
    return {"passed": True, "detail": f"n_A={len(out_a)}, n_C={len(out_c)} (OCCUPIED only, UNKNOWN excluded)"}


def test_borelli_1_d() -> dict:
    q = np.array([0.0, -0.4, 0.2, -1.2, 0.0, 0.8, 0.0])
    qg = np.array([0.4, -0.2, 0.1, -0.9, 0.1, 0.5, 0.0])
    frames, T_ee, _, caps = fk_np(q)
    _, T_eeg, _, _ = fk_np(qg)
    # Place an UNKNOWN voxel 0.08 m from wrist EE, zero OCCUPIED & zero ToF hits
    unk = (T_ee[:3, 3] + np.array([0.08, 0.0, 0.0]))[None, :]
    out_c = assemble_borelli_obstacles("C", np.zeros((0, 3)), map_occ_pts=np.zeros((0, 3)), map_unk_pts=unk)
    out_d = assemble_borelli_obstacles("D", np.zeros((0, 3)), map_occ_pts=np.zeros((0, 3)), map_unk_pts=unk)
    assert len(out_c) == 0 and len(out_d) == 1

    d_d, mpr, ampl, lidx = find_min_distance_pair_alg2(out_d, caps)
    Jmp = point_jacobian_np(frames, lidx, mpr)[:3, :]
    Jee = point_jacobian_np(frames, 6, T_ee[:3, 3])
    ctrl = BorelliTaskPriorityController(dof=7, margin_mode="B")
    qd_d, act_d = ctrl.step(d_d, mpr, ampl, Jmp, T_ee[:3, 3], T_ee[:3, :3], T_eeg[:3, 3], T_eeg[:3, :3], Jee)
    u_rep = (mpr - ampl) / max(1e-9, np.linalg.norm(mpr - ampl))
    v_rep = float(u_rep @ (Jmp @ qd_d))
    assert act_d > 0.5 and v_rep > 0.0, f"Borelli-1 D failed to repel from UNKNOWN: act={act_d}, v_rep={v_rep}"
    return {"passed": True, "detail": f"n_C=0, n_D=1, d={d_d:.3f}m, act={act_d:.3f}, v_rep={v_rep:.4f}m/s>0"}


def test_borelli_2_b() -> dict:
    c_a = BorelliTaskPriorityController(dof=7, margin_mode="A")
    c_b = BorelliTaskPriorityController(dof=7, margin_mode="B")
    assert (c_b.d_min, c_b.delta) == (0.05, 0.10)
    q = np.array([0.0, -0.4, 0.2, -1.2, 0.0, 0.8, 0.0])
    frames, T_ee, _, _ = fk_np(q)
    Jee = point_jacobian_np(frames, 6, T_ee[:3, 3])
    Jmp = Jee[:3, :]
    mpr = T_ee[:3, 3]
    # At d=0.18 m: A active (1.0), B inactive (0.0)
    _, act_a18 = c_a.step(0.18, mpr, mpr + np.array([0.18, 0, 0]), Jmp, mpr, T_ee[:3, :3], mpr, T_ee[:3, :3], Jee)
    _, act_b18 = c_b.step(0.18, mpr, mpr + np.array([0.18, 0, 0]), Jmp, mpr, T_ee[:3, :3], mpr, T_ee[:3, :3], Jee)
    # At d=0.10 m: B mid-band (0.5)
    _, act_b10 = c_b.step(0.10, mpr, mpr + np.array([0.10, 0, 0]), Jmp, mpr, T_ee[:3, :3], mpr, T_ee[:3, :3], Jee)
    assert act_a18 == 1.0 and act_b18 == 0.0 and abs(act_b10 - 0.5) < 1e-6
    return {"passed": True, "detail": f"d_min/Delta=0.05/0.10, act@0.18m(A={act_a18},B={act_b18}), act_B@0.10m={act_b10:.2f}"}


def test_borelli_2_c() -> dict:
    c_b = BorelliTaskPriorityController(dof=7, margin_mode="B")
    c_c = BorelliTaskPriorityController(dof=7, margin_mode="C")
    assert (c_c.d_min, c_c.delta) == (0.02, 0.06)
    q = np.array([0.0, -0.4, 0.2, -1.2, 0.0, 0.8, 0.0])
    frames, T_ee, _, _ = fk_np(q)
    Jee = point_jacobian_np(frames, 6, T_ee[:3, 3])
    Jmp = Jee[:3, :]
    mpr = T_ee[:3, 3]
    _, act_b10 = c_b.step(0.10, mpr, mpr + np.array([0.10, 0, 0]), Jmp, mpr, T_ee[:3, :3], mpr, T_ee[:3, :3], Jee)
    _, act_c10 = c_c.step(0.10, mpr, mpr + np.array([0.10, 0, 0]), Jmp, mpr, T_ee[:3, :3], mpr, T_ee[:3, :3], Jee)
    _, act_c05 = c_c.step(0.05, mpr, mpr + np.array([0.05, 0, 0]), Jmp, mpr, T_ee[:3, :3], mpr, T_ee[:3, :3], Jee)
    _, act_c015 = c_c.step(0.015, mpr, mpr + np.array([0.015, 0, 0]), Jmp, mpr, T_ee[:3, :3], mpr, T_ee[:3, :3], Jee)
    assert abs(act_b10 - 0.5) < 1e-6 and act_c10 == 0.0 and abs(act_c05 - 0.5) < 1e-6 and act_c015 == 1.0
    return {"passed": True, "detail": f"d_min/Delta=0.02/0.06, act@0.10m(B={act_b10:.2f},C={act_c10:.2f}), act_C@0.05m={act_c05:.2f}, @0.015m={act_c015:.1f}"}


def test_borelli_3_b() -> dict:
    q = np.array([0.2, -0.5, 0.3, -1.2, 0.1, 0.7, -0.1])
    frames, T_ee, _, _ = fk_np(q)
    Jee = point_jacobian_np(frames, 6, T_ee[:3, 3])
    # Construct a pure null-space joint goal q_goal = q + 0.3 * n_hat where Jee @ n_hat == 0
    _, _, Vt = np.linalg.svd(Jee)
    n_hat = Vt[-1]  # 7th right singular vector in exact null space of 6x7 Jee
    q_goal = q + 0.30 * n_hat
    # EE pose target equals current EE pose -> Priority 2 error is zero, only Priority 3 null-space acts
    c_a = BorelliTaskPriorityController(dof=7, goal_mode="A")
    c_b = BorelliTaskPriorityController(dof=7, goal_mode="B")
    qd_a, _ = c_a.step(float("inf"), None, None, None, T_ee[:3, 3], T_ee[:3, :3], T_ee[:3, 3], T_ee[:3, :3], Jee, q_cur=q, q_goal=q_goal)
    qd_b, _ = c_b.step(float("inf"), None, None, None, T_ee[:3, 3], T_ee[:3, :3], T_ee[:3, 3], T_ee[:3, :3], Jee, q_cur=q, q_goal=q_goal)
    ee_leak = float(np.linalg.norm(Jee @ qd_b))
    align = float(np.dot(qd_b, n_hat))
    assert np.linalg.norm(qd_a) < 1e-8 and align > 0.20 and ee_leak < 1e-3
    return {"passed": True, "detail": f"||qd_A||={np.linalg.norm(qd_a):.1e}, qd_B·n_hat={align:.4f}, ||Jee·qd_B||={ee_leak:.1e}"}


def test_borelli_3_c() -> dict:
    q = np.array([0.2, -0.5, 0.3, -1.2, 0.1, 0.7, -0.1])
    qg = np.array([0.6, -0.1, 0.0, -0.8, 0.4, 0.3, 0.2])
    frames, T_ee, _, _ = fk_np(q)
    _, T_eeg, _, _ = fk_np(qg)
    Jee = point_jacobian_np(frames, 6, T_ee[:3, 3])
    c_c = BorelliTaskPriorityController(dof=7, margin_mode="B", goal_mode="C")
    # Free space: Priority 2 = direct 7-DoF joint error
    qd_free, act0 = c_c.step(float("inf"), None, None, None, T_ee[:3, 3], T_ee[:3, :3], T_eeg[:3, 3], T_eeg[:3, :3], Jee, q_cur=q, q_goal=qg)
    dq = qg - q
    cos_sim = float(np.dot(qd_free, dq) / (np.linalg.norm(qd_free) * np.linalg.norm(dq)))
    assert act0 == 0.0 and cos_sim > 0.9999
    # Active obstacle: Priority 1 avoidance still strictly respected
    mpr = T_ee[:3, 3]
    ampl = mpr + np.array([0.04, 0.0, 0.0])
    Jmp = Jee[:3, :]
    qd_obs, act1 = c_c.step(0.04, mpr, ampl, Jmp, mpr, T_ee[:3, :3], T_eeg[:3, 3], T_eeg[:3, :3], Jee, q_cur=q, q_goal=qg)
    u_rep = (mpr - ampl) / np.linalg.norm(mpr - ampl)
    v_rep = float(u_rep @ (Jmp @ qd_obs))
    assert act1 == 1.0 and v_rep > 0.0
    return {"passed": True, "detail": f"free_cos={cos_sim:.6f}, active_act={act1:.1f}, v_rep={v_rep:.4f}m/s>0"}


def main() -> None:
    tests = [
        ("Defaults (A)", test_defaults),
        ("NBT-1 B (--unknown-mode B)", test_nbt_1_b),
        ("NBT-2 B (--tof-mode B)", test_nbt_2_b),
        ("NBT-2 C (--tof-mode C)", test_nbt_2_c),
        ("NBT-3 B (--poi-mode B)", test_nbt_3_b),
        ("NBT-3 C (--poi-mode C)", test_nbt_3_c),
        ("Borelli-1 B (--unknown-mode B)", test_borelli_1_b),
        ("Borelli-1 C (--unknown-mode C)", test_borelli_1_c),
        ("Borelli-1 D (--unknown-mode D)", test_borelli_1_d),
        ("Borelli-2 B (--margin-mode B)", test_borelli_2_b),
        ("Borelli-2 C (--margin-mode C)", test_borelli_2_c),
        ("Borelli-3 B (--goal-mode B)", test_borelli_3_b),
        ("Borelli-3 C (--goal-mode C)", test_borelli_3_c),
    ]
    results = []
    all_ok = True
    for name, fn in tests:
        try:
            r = fn()
            ok = bool(r.get("passed"))
            detail = r.get("detail", "")
        except Exception as exc:
            ok = False
            detail = f"{type(exc).__name__}: {exc}"
        all_ok = all_ok and ok
        results.append({"toggle": name, "passed": ok, "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:34s} | {detail}", flush=True)

    OUT42.mkdir(parents=True, exist_ok=True)
    doc = {
        "round": "42b",
        "stage": "C3",
        "generated_beijing": datetime.now(BEIJING).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "all_passed": all_ok,
        "total_tests": len(results),
        "passed_count": sum(1 for r in results if r["passed"]),
        "results": results,
    }
    (OUT42 / "C3_unit_tests.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nC3_UNIT_TESTS_DONE passed={doc['passed_count']}/{doc['total_tests']} all_passed={all_ok}", flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
