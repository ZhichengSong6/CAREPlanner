#!/usr/bin/env python3
"""Faithful Borelli et al. (arXiv:2412.04649v1, Dec 2024) core module:
"Generating Whole-Body Avoidance Motion through Localized Proximity Sensing".

Implements Sections II-A, II-B, and II-C directly from the paper:
  - Alg. 1 (Sec. II-A, Eq. 1): Robot model self-hit filtering via ray-segment/primitive intersection.
  - Alg. 2 (Sec. II-B, Eq. 2): Global minimum distance point pair (mp_r, Amp_l, link l, d_curr)
    across ALL robot links (both sensorized and non-sensorized) against filtered obstacle cloud P_hat.
  - Two-level Task-Priority Velocity Control (Sec. II-C, Eqs. 3-9, Simetti [35] / Albini [10, 36]):
      Priority 1 (Safety / Obstacle Avoidance):
        x_dot_bar_1 = x_dot_o + lambda_s * (d_min + Delta - d_curr)     (Eq. 3)
        a(d) = 1 (d<d_min), smooth sigmoid s(d) (d_min<=d<=d_min+Delta), 0 (d>d_min+Delta) (Eq. 4)
        0_J_{mp/0} = 0_S_{mp/l} * 0_J_{l/0}                             (Eqs. 5-6)
        projected along repulsive unit normal u = (mp_r - Amp_l) / d_curr
      Priority 2 (Goal-Reaching in Null Space of Priority 1):
        x_dot_bar_p = lambda_p * (x_goal - x_ee)                        (Eq. 7)
        x_dot_bar_o = lambda_o * n * theta                              (Eq. 8)
        0_J_{e/0} = [0_J_L; 0_J_A]                                      (Eq. 9)
      Activation-weighted damped task-priority resolution (Simetti [35]):
        q_dot = q_dot_1 + N_1 * q_dot_2
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np


def smooth_sigmoid_activation(d: float, d_min: float, delta: float) -> float:
    """Piecewise C1 smooth activation a(d) matching Eq. (4) of Borelli 2024."""
    if d <= d_min:
        return 1.0
    if d >= d_min + delta:
        return 0.0
    u = (d - d_min) / max(1e-9, delta)
    # Smooth C2 quintic/cosine transition from 1 at d_min to 0 at d_min + delta
    return 0.5 * (1.0 + math.cos(math.pi * u))


def rotation_error_axis_angle(R_cur: np.ndarray, R_goal: np.ndarray) -> np.ndarray:
    """Axis-angle orientation error n*theta in base frame (Eq. 8)."""
    R_err = R_goal @ R_cur.T
    tr = float(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-6:
        return np.zeros(3, dtype=np.float64)
    axis = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ], dtype=np.float64) / (2.0 * math.sin(theta))
    return axis * theta


def closest_point_on_capsule(
    pts: np.ndarray, p0: np.ndarray, p1: np.ndarray, radius: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized closest point on capsule surface (p0, p1, radius) to each point in pts [N,3].
    Returns (dists [N], surf_pts [N,3], normals [N,3] pointing from obstacle to robot surface).
    """
    seg = p1 - p0
    seg_len2 = float(np.dot(seg, seg))
    if seg_len2 < 1e-12:
        t = np.zeros(len(pts), dtype=np.float64)
    else:
        t = np.clip(np.dot(pts - p0[None, :], seg) / seg_len2, 0.0, 1.0)
    axis_pts = p0[None, :] + t[:, None] * seg[None, :]
    diff = axis_pts - pts  # obstacle -> robot axis
    axis_dist = np.linalg.norm(diff, axis=1)
    normals = diff / np.maximum(1e-9, axis_dist[:, None])
    surf_pts = axis_pts - normals * radius
    surf_dist = np.maximum(0.0, axis_dist - radius)
    return surf_dist, surf_pts, normals


def filter_robot_model_alg1(
    sensor_origins: np.ndarray,
    raw_points: np.ndarray,
    link_capsules: List[Tuple[int, np.ndarray, np.ndarray, float]],
    eps: float = 0.025,
    z_floor_min: float = 0.02,
) -> np.ndarray:
    """Algorithm 1 (Sec. II-A): remove points hitting robot links (dist to robot <= eps) or floor."""
    if len(raw_points) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    pts = np.asarray(raw_points, dtype=np.float64).reshape(-1, 3)
    keep = np.isfinite(pts).all(axis=1) & (pts[:, 2] > z_floor_min)
    pts = pts[keep]
    if len(pts) == 0:
        return pts
    # Discard points lying within eps of any robot link surface (equivalent to ray-mesh self-hit check)
    min_d = np.full(len(pts), np.inf, dtype=np.float64)
    for _, p0, p1, rad in link_capsules:
        d, _, _ = closest_point_on_capsule(pts, p0, p1, rad)
        min_d = np.minimum(min_d, d)
    return pts[min_d > eps]


def find_min_distance_pair_alg2(
    filtered_pts: np.ndarray,
    link_capsules: List[Tuple[int, np.ndarray, np.ndarray, float]],
    control_points_only: Optional[List[Tuple[int, np.ndarray]]] = None,
) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray], int]:
    """Algorithm 2 (Sec. II-B): find global closest pair (mp_r, Amp_l, link_idx) over all links
    (WB mode) or over sensor mounting points only (SM baseline mode).
    """
    if len(filtered_pts) == 0:
        return float("inf"), None, None, -1
    best_d = float("inf")
    best_mp_r = None
    best_amp_l = None
    best_link = -1

    if control_points_only is not None:
        # SM baseline: only sensor mounting points act as control points
        for link_idx, sp in control_points_only:
            diffs = filtered_pts - sp[None, :]
            dists = np.linalg.norm(diffs, axis=1)
            j = int(np.argmin(dists))
            if dists[j] < best_d:
                best_d = float(dists[j])
                best_mp_r = sp.copy()
                best_amp_l = filtered_pts[j].copy()
                best_link = int(link_idx)
        return best_d, best_mp_r, best_amp_l, best_link

    # WB (Borelli 2024): every link surface (sensorized AND non-sensorized)
    for link_idx, p0, p1, rad in link_capsules:
        dists, surf_pts, _ = closest_point_on_capsule(filtered_pts, p0, p1, rad)
        j = int(np.argmin(dists))
        if dists[j] < best_d:
            best_d = float(dists[j])
            best_mp_r = surf_pts[j].copy()
            best_amp_l = filtered_pts[j].copy()
            best_link = int(link_idx)
    return best_d, best_mp_r, best_amp_l, best_link


class BorelliTaskPriorityController:
    """Two-level hierarchical task-priority velocity controller (Borelli 2024 Sec. II-C, Eqs. 3-9)."""

    def __init__(
        self,
        dof: int,
        d_min: float = 0.20,
        delta: float = 0.20,
        lambda_s: float = 1.5,
        lambda_p: float = 1.2,
        lambda_o: float = 1.0,
        damping: float = 0.05,
        qdot_max: float = 0.6,
    ) -> None:
        self.dof = int(dof)
        self.d_min = float(d_min)
        self.delta = float(delta)
        self.lambda_s = float(lambda_s)
        self.lambda_p = float(lambda_p)
        self.lambda_o = float(lambda_o)
        self.damping = float(damping)
        self.qdot_max = float(qdot_max)

    @staticmethod
    def rigid_body_point_jacobian(
        J_link_6xN: np.ndarray, p_link: np.ndarray, p_mp: np.ndarray
    ) -> np.ndarray:
        """Eqs. (5)-(6): 0_J_{mp/0} = 0_S_{mp/l_mp} * 0_J_{l_mp/0} (linear part 3xN)."""
        r = p_mp - p_link
        # v_mp = v_link + omega x r = v_link - [r]_x omega = v_link + [r]_x^T omega
        skew_T = np.array([
            [0.0,  r[2], -r[1]],
            [-r[2], 0.0,  r[0]],
            [r[1], -r[0], 0.0],
        ], dtype=np.float64)
        return J_link_6xN[:3, :] + skew_T @ J_link_6xN[3:, :]

    def step(
        self,
        d_curr: float,
        mp_r: Optional[np.ndarray],
        amp_l: Optional[np.ndarray],
        J_mp_lin: Optional[np.ndarray],
        x_ee: np.ndarray,
        R_ee: np.ndarray,
        x_goal: np.ndarray,
        R_goal: np.ndarray,
        J_ee_6xN: np.ndarray,
        x_dot_o: float = 0.0,
    ) -> Tuple[np.ndarray, float]:
        """Compute joint velocity command q_dot [dof] and safety activation a(d_curr)."""
        # Priority 2 reference rate (Eqs. 7-8)
        e_p = x_goal - x_ee
        e_o = rotation_error_axis_angle(R_ee, R_goal)
        v_p = self.lambda_p * e_p
        v_o = self.lambda_o * e_o
        # Bound task velocity magnitude smoothly
        vp_n = float(np.linalg.norm(v_p))
        if vp_n > 0.35:
            v_p *= 0.35 / vp_n
        vo_n = float(np.linalg.norm(v_o))
        if vo_n > 0.60:
            v_o *= 0.60 / vo_n
        x_dot_2 = np.concatenate([v_p, v_o])

        # Priority 1 safety task activation (Eq. 4)
        act = smooth_sigmoid_activation(d_curr, self.d_min, self.delta) if (mp_r is not None and amp_l is not None and J_mp_lin is not None) else 0.0

        I_n = np.eye(self.dof, dtype=np.float64)
        if act > 1e-6:
            diff = mp_r - amp_l
            norm = float(np.linalg.norm(diff))
            u = diff / max(1e-9, norm)  # unit normal pointing away from obstacle
            # Scalar distance Jacobian J_1 = u^T * J_mp_lin (1 x dof)
            J1 = (u @ J_mp_lin).reshape(1, self.dof)
            # Eq. (3): x_dot_bar_1 = x_dot_o + lambda_s * (d_min + Delta - d_curr)
            x_dot_1 = x_dot_o + self.lambda_s * (self.d_min + self.delta - d_curr)
            # Simetti [35] activation-regularized damped pseudoinverse for continuous task insertion
            denom = float(J1 @ J1.T) + (self.damping ** 2) + (1.0 - act) * 0.25
            J1_pinv = (act * J1.T) / denom  # [dof, 1]
            q_dot_1 = (J1_pinv * x_dot_1).reshape(self.dof)
            N1 = I_n - J1_pinv @ J1
        else:
            q_dot_1 = np.zeros(self.dof, dtype=np.float64)
            N1 = I_n

        # Solve Priority 2 in null space N1: min || J2 (q_dot_1 + N1 z) - x_dot_2 ||^2 + mu^2 ||z||^2
        J2_bar = J_ee_6xN @ N1
        rhs = x_dot_2 - J_ee_6xN @ q_dot_1
        A = J2_bar @ J2_bar.T + (self.damping ** 2) * np.eye(6, dtype=np.float64)
        z = J2_bar.T @ np.linalg.solve(A, rhs)
        q_dot = q_dot_1 + N1 @ z

        # Joint velocity saturation preserving direction
        max_abs = float(np.max(np.abs(q_dot)))
        if max_abs > self.qdot_max:
            q_dot *= self.qdot_max / max_abs
        return q_dot, float(act)
