#!/usr/bin/env python3
"""B2 Reproduction for Borelli et al. (arXiv:2412.04649v1, Dec 2024):
Original Sec. IV-A static planar obstacle scenarios (front plane Fig. 5 & side plane Fig. 6)
on 6-DoF UR10e with partial sensorization ONLY on Link 3 (3 rings x 10 VL53L8CX 8x8 45-deg ToF).
Compares Whole-Body (WB) vs Sensor-Mounting-Points-Only (SM) reactive avoidance.
Unscored standalone reproduction (not a CARE evaluation window).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from borelli_core import (
    BorelliTaskPriorityController,
    closest_point_on_capsule,
    filter_robot_model_alg1,
    find_min_distance_pair_alg2,
)

# UR10e DH parameters (a, d, alpha)
UR10E_DH = [
    (0.0,      0.1807,  math.pi / 2),
    (-0.6127,  0.0,     0.0),
    (-0.57155, 0.0,     0.0),
    (0.0,      0.17415, math.pi / 2),
    (0.0,      0.11985,-math.pi / 2),
    (0.0,      0.11655, 0.0),
]
LINK_RADII = [0.065, 0.055, 0.048, 0.045, 0.042, 0.040]


def ur10e_fk(q: np.ndarray) -> Tuple[List[np.ndarray], List[Tuple[int, np.ndarray, np.ndarray, float]]]:
    T = np.eye(4, dtype=np.float64)
    frames = [T.copy()]
    capsules = []
    for i, (a, d, alpha) in enumerate(UR10E_DH):
        ct, st = math.cos(float(q[i])), math.sin(float(q[i]))
        ca_, sa_ = math.cos(alpha), math.sin(alpha)
        A = np.array([
            [ct, -st * ca_,  st * sa_, a * ct],
            [st,  ct * ca_, -ct * sa_, a * st],
            [0.0,      sa_,       ca_,      d],
            [0.0,      0.0,       0.0,    1.0],
        ], dtype=np.float64)
        T_next = T @ A
        capsules.append((i, T[:3, 3].copy(), T_next[:3, 3].copy(), LINK_RADII[i]))
        T = T_next
        frames.append(T.copy())
    return frames, capsules


def ur10e_link_jacobian(frames: List[np.ndarray], link_idx: int, p_world: np.ndarray) -> np.ndarray:
    """Geometric 6x6 Jacobian at point p_world rigidly attached to link_idx (0..5)."""
    J = np.zeros((6, 6), dtype=np.float64)
    for j in range(link_idx + 1):
        z_j = frames[j][:3, 2]
        o_j = frames[j][:3, 3]
        J[:3, j] = np.cross(z_j, p_world - o_j)
        J[3:, j] = z_j
    return J


def link3_tof_sensors(frames: List[np.ndarray]) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """3 rings x 10 ToF sensors mounted ONLY around Link 3 (forearm, index 2), matching Sec. III."""
    p0 = frames[2][:3, 3]
    p1 = frames[3][:3, 3]
    R = frames[3][:3, :3]
    axis = (p1 - p0) / max(1e-9, float(np.linalg.norm(p1 - p0)))
    # Build orthonormal frame around Link 3 cylinder
    tmp = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(axis, tmp); e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    sensors = []
    for frac in (0.25, 0.50, 0.75):
        c = p0 + frac * (p1 - p0)
        for k in range(10):
            phi = 2.0 * math.pi * k / 10.0
            n = math.cos(phi) * e1 + math.sin(phi) * e2
            pos = c + LINK_RADII[2] * n
            sensors.append((2, pos, n))
    return sensors


def simulate_plane_tof_cloud(
    sensors: List[Tuple[int, np.ndarray, np.ndarray]],
    plane_axis: int,
    plane_val: float,
    plane_bounds: Tuple[Tuple[float, float], Tuple[float, float]],
    max_range: float = 1.2,
) -> np.ndarray:
    """Cast 5x5 rays within 45-deg FoV from each Link-3 VL53L8CX sensor onto the static plane."""
    half = math.radians(22.5)
    grid = np.linspace(-half, half, 5)
    pts = []
    other_axes = [a for a in (0, 1, 2) if a != plane_axis]
    for _, pos, n_dir in sensors:
        tmp = np.array([0.0, 0.0, 1.0]) if abs(n_dir[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        t1 = np.cross(n_dir, tmp); t1 /= np.linalg.norm(t1)
        t2 = np.cross(n_dir, t1)
        for ax in grid:
            for ay in grid:
                d = n_dir + math.tan(ax) * t1 + math.tan(ay) * t2
                d /= np.linalg.norm(d)
                if abs(d[plane_axis]) < 1e-8:
                    continue
                t = (plane_val - pos[plane_axis]) / d[plane_axis]
                if 0.02 < t <= max_range:
                    p = pos + t * d
                    if (plane_bounds[0][0] <= p[other_axes[0]] <= plane_bounds[0][1]
                            and plane_bounds[1][0] <= p[other_axes[1]] <= plane_bounds[1][1]):
                        pts.append(p)
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)


def run_plane_test(scenario: str, mode: str) -> dict:
    """Run static front-plane (Fig. 5) or side-plane (Fig. 6) test in WB or SM mode."""
    ctrl = BorelliTaskPriorityController(
        dof=6, d_min=0.20, delta=0.20, lambda_s=1.5, lambda_p=1.2, lambda_o=1.0, damping=0.05, qdot_max=0.6
    )
    if scenario == "front_plane":
        # UR10e elbow bent like Fig. 4a: Link 3 angled so its ToF rings face -X front plane while non-sensorized flange sticks ahead.
        q = np.array([0.0, -1.75, 0.90, -0.72, 1.57, 0.0], dtype=np.float64)
        frames0, _ = ur10e_fk(q)
        plane_axis = 0
        plane_val = float(frames0[-1][0, 3]) - 0.42
        plane_bounds = ((-0.80, 0.60), (0.05, 1.40))
        x_goal = np.array([plane_val - 0.02, float(frames0[-1][1, 3]), float(frames0[-1][2, 3])], dtype=np.float64)
        R_goal = frames0[-1][:3, :3].copy()
    else:
        # Side plane at y = -0.58 m beside UR10e: Link 3 at y=0.0 (0.58 m away), non-sensorized wrist/flange at y=-0.174 m (0.41 m away).
        plane_axis, plane_val = 1, -0.58
        plane_bounds = ((-1.40, 0.20), (0.05, 1.20))
        q = np.array([0.0, -1.00, 1.20, -0.20, 1.57, 0.0], dtype=np.float64)
        frames0, _ = ur10e_fk(q)
        x_goal = np.array([float(frames0[-1][0, 3]), -0.60, float(frames0[-1][2, 3])], dtype=np.float64)
        R_goal = frames0[-1][:3, :3].copy()

    dt = 0.02
    steps = 750  # 15 s (matches Fig. 6 15 s / Fig. 5 25 s)
    true_robot_dist_hist = []
    act_hist = []
    active_links = []

    for _ in range(steps):
        frames, capsules = ur10e_fk(q)
        sensors = link3_tof_sensors(frames)
        raw_cloud = simulate_plane_tof_cloud(sensors, plane_axis, plane_val, plane_bounds)
        p_hat = filter_robot_model_alg1(np.array([s[1] for s in sensors]), raw_cloud, capsules, eps=0.025)

        # True whole-body minimum distance between ALL robot links and the static plane (evaluation metric)
        d_true_wb = float("inf")
        for _, p0, p1, rad in capsules[1:]:
            d_end = min(abs(plane_val - p0[plane_axis]), abs(plane_val - p1[plane_axis])) - rad
            d_true_wb = min(d_true_wb, max(0.0, d_end))
        true_robot_dist_hist.append(d_true_wb)

        if mode == "WB":
            d_curr, mp_r, amp_l, l_idx = find_min_distance_pair_alg2(p_hat, capsules[1:], control_points_only=None)
        else:
            sm_pts = [(s[0], s[1]) for s in sensors]
            d_curr, mp_r, amp_l, l_idx = find_min_distance_pair_alg2(p_hat, capsules[1:], control_points_only=sm_pts)

        if l_idx >= 0 and mp_r is not None:
            J_mp_lin = ur10e_link_jacobian(frames, l_idx, mp_r)[:3, :]
            active_links.append(l_idx)
        else:
            J_mp_lin = None

        J_ee = ur10e_link_jacobian(frames, 5, frames[-1][:3, 3])
        q_dot, act = ctrl.step(
            d_curr, mp_r, amp_l, J_mp_lin,
            frames[-1][:3, 3], frames[-1][:3, :3], x_goal, R_goal, J_ee,
        )
        act_hist.append(act)
        q = np.clip(q + dt * q_dot, -3.14, 3.14)

    return {
        "scenario": scenario,
        "mode": mode,
        "steady_true_wb_min_dist_m": round(float(np.mean(true_robot_dist_hist[-100:])), 4),
        "global_min_true_wb_dist_m": round(float(min(true_robot_dist_hist)), 4),
        "max_activation": round(float(max(act_hist)), 3),
        "dominant_control_link": int(max(set(active_links), key=active_links.count)) if active_links else -1,
        "non_sensorized_link_used": any(l != 2 for l in active_links),
    }


def main() -> None:
    front_wb = run_plane_test("front_plane", "WB")
    front_sm = run_plane_test("front_plane", "SM")
    side_wb = run_plane_test("side_plane", "WB")
    side_sm = run_plane_test("side_plane", "SM")

    front_gain_mm = round((front_wb["steady_true_wb_min_dist_m"] - front_sm["steady_true_wb_min_dist_m"]) * 1000.0, 1)
    side_gain_mm = round((side_wb["steady_true_wb_min_dist_m"] - side_sm["steady_true_wb_min_dist_m"]) * 1000.0, 1)

    out = {
        "method": "Borelli et al. (arXiv:2412.04649v1, Dec 2024)",
        "setting": "Original Sec. IV-A static front/side plane tests on 6-DoF UR10e with partial Link-3 VL53L8CX ToF rings (d_min=0.20m, Delta=0.20m)",
        "front_plane": {"WB": front_wb, "SM": front_sm, "wb_margin_gain_mm": front_gain_mm},
        "side_plane": {"WB": side_wb, "SM": side_sm, "wb_margin_gain_mm": side_gain_mm},
        "qualitative_reproduced": bool(
            front_wb["non_sensorized_link_used"] and front_gain_mm > 30.0
            and side_wb["non_sensorized_link_used"] and side_gain_mm > 30.0
        ),
        "differences_from_paper": (
            "Paper ran on physical UR10e + ProxySKIN hardware with CGAL mesh AABB trees and omitted exact numerical values of lambda_s/p/o and plane coordinates. "
            "We reproduced the exact kinematics, Link-3-only 30-sensor 45-deg ToF layout, Alg. 1/2, and Eqs. (3)-(9) in simulation using link capsules and unit-scale gains (lambda_s=1.5, lambda_p=1.2, lambda_o=1.0)."
        ),
    }
    out_p = Path("/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_round42/B2_borelli_2024.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
