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

from collections import deque
import math
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

BORELLI_MARGIN_PRESETS: Dict[str, Tuple[float, float]] = {
    "A": (0.20, 0.20),  # Paper default (Fig. 7)
    "B": (0.05, 0.10),  # Compact layout
    "C": (0.02, 0.06),  # Near mainline margin
}


class SlidingPointCloudBuffer:
    """Short-horizon (default 2.0 s) sliding-window buffer for Borelli-1 B."""

    def __init__(self, window_s: float = 2.0, voxel_res: float = 0.025) -> None:
        self.window_s = float(window_s)
        self.voxel_res = float(voxel_res)
        self._frames: Deque[Tuple[float, np.ndarray]] = deque()

    def update(self, sim_s: float, pts: np.ndarray) -> np.ndarray:
        t_now = float(sim_s)
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3) if len(pts) else np.zeros((0, 3), dtype=np.float64)
        if len(arr):
            self._frames.append((t_now, arr.copy()))
        cutoff = t_now - self.window_s
        while self._frames and self._frames[0][0] < cutoff:
            self._frames.popleft()
        if not self._frames:
            return np.zeros((0, 3), dtype=np.float64)
        merged = np.vstack([f[1] for f in self._frames])
        if self.voxel_res > 0.0 and len(merged) > 1:
            keys = np.floor(merged / self.voxel_res).astype(np.int64)
            _, uniq_idx = np.unique(keys, axis=0, return_index=True)
            merged = merged[np.sort(uniq_idx)]
        return merged


def assemble_borelli_obstacles(
    unknown_mode: str,
    pts_inst_filtered: np.ndarray,
    sim_s: float = 0.0,
    history_buf: Optional[SlidingPointCloudBuffer] = None,
    map_occ_pts: Optional[np.ndarray] = None,
    map_unk_pts: Optional[np.ndarray] = None,
    z_floor_min: float = 0.03,
) -> np.ndarray:
    """Assemble obstacle point set P_hat according to Borelli-1 mode (A/B/C/D).

    A (default): instantaneous filtered ToF cloud P_hat only.
    B: 2 s sliding-window point-cloud history over filtered ToF clouds.
    C: voxel map OCCUPIED centers (+ instantaneous filtered ToF cloud), NO UNKNOWN.
    D: voxel map UNKNOWN centers + OCCUPIED centers (+ instantaneous filtered ToF cloud).
    """
    mode = str(unknown_mode).upper()
    inst = (
        np.asarray(pts_inst_filtered, dtype=np.float64).reshape(-1, 3)
        if pts_inst_filtered is not None and len(pts_inst_filtered)
        else np.zeros((0, 3), dtype=np.float64)
    )
    if mode == "A":
        return inst
    if mode == "B":
        if history_buf is None:
            return inst
        return history_buf.update(sim_s, inst)
    parts = [inst] if len(inst) else []
    if mode in ("C", "D"):
        if map_occ_pts is not None and len(map_occ_pts):
            occ = np.asarray(map_occ_pts, dtype=np.float64).reshape(-1, 3)
            occ = occ[np.isfinite(occ).all(axis=1) & (occ[:, 2] > z_floor_min)]
            if len(occ):
                parts.append(occ)
    if mode == "D":
        if map_unk_pts is not None and len(map_unk_pts):
            unk = np.asarray(map_unk_pts, dtype=np.float64).reshape(-1, 3)
            unk = unk[np.isfinite(unk).all(axis=1) & (unk[:, 2] > z_floor_min)]
            if len(unk):
                parts.append(unk)
    if mode not in ("A", "B", "C", "D"):
        raise ValueError(f"Unknown Borelli-1 unknown_mode: {unknown_mode!r}")
    return np.vstack(parts) if parts else np.zeros((0, 3), dtype=np.float64)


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
        lambda_j: float = 1.0,
        damping: float = 0.05,
        qdot_max: float = 0.6,
        margin_mode: Optional[str] = None,
        goal_mode: str = "A",
    ) -> None:
        self.dof = int(dof)
        if margin_mode is not None:
            mm = str(margin_mode).upper()
            if mm not in BORELLI_MARGIN_PRESETS:
                raise ValueError(f"Unknown Borelli-2 margin_mode: {margin_mode!r}")
            d_min, delta = BORELLI_MARGIN_PRESETS[mm]
        self.d_min = float(d_min)
        self.delta = float(delta)
        self.lambda_s = float(lambda_s)
        self.lambda_p = float(lambda_p)
        self.lambda_o = float(lambda_o)
        self.lambda_j = float(lambda_j)
        self.damping = float(damping)
        self.qdot_max = float(qdot_max)
        gm = str(goal_mode).upper()
        if gm not in ("A", "B", "C"):
            raise ValueError(f"Unknown Borelli-3 goal_mode: {goal_mode!r}")
        self.goal_mode = gm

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
        q_cur: Optional[np.ndarray] = None,
        q_goal: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """Compute joint velocity command q_dot [dof] and safety activation a(d_curr).

        Supports Borelli-3 goal_mode:
          A (default): 2-level priority (Priority 1 avoidance > Priority 2 6-DoF EE pose).
          B: 3-level priority (Priority 1 avoidance > Priority 2 6-DoF EE pose > Priority 3 null-space joint q_goal).
          C: 2-level priority (Priority 1 avoidance > Priority 2 direct 7-DoF joint error lambda_j*(q_goal - q)).
        """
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

        if self.goal_mode == "C":
            if q_cur is None or q_goal is None:
                raise ValueError("Borelli-3 goal_mode='C' requires q_cur and q_goal")
            q_dot_2_des = self.lambda_j * (np.asarray(q_goal, dtype=np.float64) - np.asarray(q_cur, dtype=np.float64))
            q_dot = q_dot_1 + N1 @ q_dot_2_des
        else:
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

            # Solve Priority 2 in null space N1: min || J2 (q_dot_1 + N1 z) - x_dot_2 ||^2 + mu^2 ||z||^2
            J2_bar = J_ee_6xN @ N1
            rhs = x_dot_2 - J_ee_6xN @ q_dot_1
            A = J2_bar @ J2_bar.T + (self.damping ** 2) * np.eye(6, dtype=np.float64)
            J2_bar_pinv = J2_bar.T @ np.linalg.inv(A)
            z = J2_bar_pinv @ rhs
            q_dot = q_dot_1 + N1 @ z

            if self.goal_mode == "B" and q_cur is not None and q_goal is not None:
                # Priority 3: null-space joint posture tracking toward q_goal_eval
                N12 = N1 @ (I_n - J2_bar_pinv @ J2_bar)
                q_dot_3_des = self.lambda_j * (np.asarray(q_goal, dtype=np.float64) - np.asarray(q_cur, dtype=np.float64))
                q_dot = q_dot + N12 @ q_dot_3_des

        # Joint velocity saturation preserving direction
        max_abs = float(np.max(np.abs(q_dot)))
        if max_abs > self.qdot_max:
            q_dot *= self.qdot_max / max_abs
        return q_dot, float(act)
