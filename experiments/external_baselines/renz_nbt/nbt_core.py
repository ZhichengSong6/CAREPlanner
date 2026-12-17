#!/usr/bin/env python3
"""Faithful Renz NBT (ICRA 2025, rst-tu-dortmund/mhp4hri @ 09925546) core module.

Implements the exact upstream formulation:
  1. UFOMapInfoDistribution: 3D occupancy voxel grid (UNKNOWN/FREE/OCCUPIED) +
     exact infoGainKernel raycast formula (ufomapGPU.cu:64-88: unknown +1, free +occ,
     occupied +(1-occ) & stop; ray score = info_val/steps; viewpoint score = mean over rays)
     with random reachable startpoint sampling around poi_world and FIFO buffer_size=10
     linear time-decay weights (RobotInformationGainTimeDecrease).
  2. NBTMovingHorizonPlanner: Real IPOPT (CasADi/IPOPT 3.14.19) StructuredOptimalControlProblem:
     - ParallelIntegratorSystem: x_{k+1} = x_k + dt * u_k, dt=0.1, n=21 (default_controller.yaml)
     - URQuadraticCostJointSpace: Q_stage=2.0, Q_final=50.0, R=1.0
     - URCollisionPotentialMohri (extended=True): w * ((min(d, margin)/margin) - 1)^2, w=50.0, margin=0.10
     - URInformationGainTimeDecrease: w_gain / (factor * gain + eps), w_gain=100.0, p=2 IDW,
       cos_angle >= 0.79 FOV gate (Azure Kinect 37.5 deg half-angle)
     - Bounds: u_lb/u_ub, acceleration constraints ud_lb/ud_ub, IPOPT iter=30, max_wall_time=0.08,
       limited-memory BFGS, warm start.
"""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

import casadi as ca
import numpy as np


class VoxelInfoMap:
    """3D probabilistic voxel map implementing upstream UFOMap infoGainKernel semantics."""

    UNKNOWN = 0
    FREE = 1
    OCCUPIED = 2

    def __init__(
        self,
        origin_xyz: np.ndarray,
        shape: Tuple[int, int, int],
        resolution: float = 0.05,
        buffer_size: int = 10,
        num_startpoints: int = 120,
        fov_half_rad: float = math.radians(37.5),
        far_dist: float = 3.8,
        seed: int = 42,
    ) -> None:
        self.origin = np.asarray(origin_xyz, dtype=np.float64).reshape(3)
        self.shape = tuple(int(x) for x in shape)
        self.res = float(resolution)
        self.buffer_size = int(buffer_size)
        self.num_startpoints = int(num_startpoints)
        self.fov_half_rad = float(fov_half_rad)
        self.far_dist = float(far_dist)
        self.rng = np.random.default_rng(seed)
        # Occupancy probability: 0.5 = UNKNOWN, <0.5 = FREE (0.15), >0.5 = OCCUPIED (0.90)
        self.state = np.zeros(self.shape, dtype=np.uint8)
        self.occ = np.full(self.shape, 0.5, dtype=np.float32)
        self._info_buffer: deque = deque(maxlen=self.buffer_size)
        # Unit ray bundle in camera frame (+Z optical axis)
        ang = np.linspace(-self.fov_half_rad, self.fov_half_rad, 5)
        dirs = []
        for ax in ang:
            for ay in ang:
                d = np.array([math.tan(ax), math.tan(ay), 1.0], dtype=np.float64)
                dirs.append(d / np.linalg.norm(d))
        self._local_rays = np.asarray(dirs, dtype=np.float64)  # [25, 3]

    def world_to_idx(self, pts: np.ndarray) -> np.ndarray:
        return np.floor((pts - self.origin[None, :]) / self.res).astype(np.int32)

    def idx_to_world(self, idx: np.ndarray) -> np.ndarray:
        return self.origin[None, :] + (idx.astype(np.float64) + 0.5) * self.res

    def integrate_ray_endpoints(self, sensor_pos: np.ndarray, endpoints: np.ndarray, hit_mask: np.ndarray) -> None:
        """Mark voxels along each ray FREE up to endpoint, and OCCUPIED at hit endpoints."""
        s = np.asarray(sensor_pos, dtype=np.float64).reshape(3)
        ep = np.asarray(endpoints, dtype=np.float64).reshape(-1, 3)
        hm = np.asarray(hit_mask, dtype=bool).reshape(-1)
        nx, ny, nz = self.shape
        step_len = self.res * 0.75
        for p, is_hit in zip(ep, hm):
            vec = p - s
            dist = float(np.linalg.norm(vec))
            if dist < 1e-6:
                continue
            n_steps = max(1, int(dist / step_len))
            ts = np.linspace(0.0, max(0.0, dist - (self.res if is_hit else 0.0)), n_steps)
            pts = s[None, :] + (vec / dist)[None, :] * ts[:, None]
            ijk = np.floor((pts - self.origin[None, :]) / self.res).astype(np.int32)
            valid = (
                (ijk[:, 0] >= 0) & (ijk[:, 0] < nx) &
                (ijk[:, 1] >= 0) & (ijk[:, 1] < ny) &
                (ijk[:, 2] >= 0) & (ijk[:, 2] < nz)
            )
            ijk = ijk[valid]
            if len(ijk):
                self.state[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = self.FREE
                self.occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = 0.10
            if is_hit:
                hi = np.floor((p - self.origin) / self.res).astype(np.int32)
                if 0 <= hi[0] < nx and 0 <= hi[1] < ny and 0 <= hi[2] < nz:
                    self.state[hi[0], hi[1], hi[2]] = self.OCCUPIED
                    self.occ[hi[0], hi[1], hi[2]] = 0.95

    def set_from_external_voxels(self, free_pts: np.ndarray, occ_pts: np.ndarray) -> None:
        """Load current online voxel centers (NOLEAK: only observed FREE/OCCUPIED cells)."""
        self.state.fill(self.UNKNOWN)
        self.occ.fill(0.5)
        nx, ny, nz = self.shape
        for pts, st, ov in ((free_pts, self.FREE, 0.10), (occ_pts, self.OCCUPIED, 0.95)):
            if pts is None or len(pts) == 0:
                continue
            ijk = np.floor((pts - self.origin[None, :]) / self.res).astype(np.int32)
            valid = (
                (ijk[:, 0] >= 0) & (ijk[:, 0] < nx) &
                (ijk[:, 1] >= 0) & (ijk[:, 1] < ny) &
                (ijk[:, 2] >= 0) & (ijk[:, 2] < nz)
            )
            ijk = ijk[valid]
            if len(ijk):
                self.state[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = st
                self.occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = ov

    def compute_info_distribution(
        self,
        poi_world: np.ndarray,
        sample_radius: float = 0.8,
        robot_base: Optional[np.ndarray] = None,
        reachability: float = 1.2,
        ground_z: float = 0.05,
        ray_range: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Upstream Server::calculateStartPoints + infoGainKernel raycast.
        Returns (pts [M,3], intensities [M]) pushed into the FIFO time-decay buffer.
        """
        poi = np.asarray(poi_world, dtype=np.float64).reshape(3)
        base = np.zeros(3) if robot_base is None else np.asarray(robot_base, dtype=np.float64).reshape(3)
        max_r = self.far_dist if ray_range is None else float(ray_range)

        # Uniform-in-ball sampling around POI (matches server.cpp:1122-1148)
        n_cand = self.num_startpoints * 8
        rx = self.rng.normal(size=(n_cand, 3))
        rx /= np.maximum(1e-9, np.linalg.norm(rx, axis=1, keepdims=True))
        ru = (self.rng.random(n_cand) ** (1.0 / 3.0)) * sample_radius
        cand = poi[None, :] + rx * ru[:, None]
        d_base = np.linalg.norm(cand - base[None, :], axis=1)
        keep = (cand[:, 2] > ground_z) & (d_base < reachability) & (np.linalg.norm(cand - poi[None, :], axis=1) > 0.10)
        starts = cand[keep][: self.num_startpoints]
        if len(starts) == 0:
            starts = cand[: max(8, self.num_startpoints // 4)]

        # Vectorized ray march implementing ufomapGPU.cu:60-88 exactly:
        # unknown: +1.0, free: +occ, occupied: +(1-occ) and stop ray; ray_gain = info_val / steps
        nx, ny, nz = self.shape
        n_steps = max(4, int(min(max_r, sample_radius * 1.5) / self.res))
        ts = (np.arange(1, n_steps + 1, dtype=np.float64) * self.res)[None, None, :]  # [1, 1, S]

        # Build camera orientation pointing from each startpoint toward POI
        z_cam = poi[None, :] - starts
        z_cam /= np.maximum(1e-9, np.linalg.norm(z_cam, axis=1, keepdims=True))
        up = np.array([0.0, 0.0, 1.0])
        x_cam = np.cross(up[None, :], z_cam)
        x_norm = np.linalg.norm(x_cam, axis=1, keepdims=True)
        alt = np.cross(np.array([1.0, 0.0, 0.0])[None, :], z_cam)
        x_cam = np.where(x_norm > 1e-5, x_cam / np.maximum(1e-9, x_norm), alt / np.maximum(1e-9, np.linalg.norm(alt, axis=1, keepdims=True)))
        y_cam = np.cross(z_cam, x_cam)
        # World ray directions [M, R, 3]
        R_mats = np.stack([x_cam, y_cam, z_cam], axis=-1)  # [M, 3, 3]
        ray_dirs = np.einsum("mij,rj->mri", R_mats, self._local_rays)  # [M, R, 3]

        # Ray sample points [M, R, S, 3]
        pts = starts[:, None, None, :] + ray_dirs[:, :, None, :] * ts[:, :, :, None]
        ijk = np.floor((pts - self.origin[None, None, None, :]) / self.res).astype(np.int32)
        in_b = (
            (ijk[..., 0] >= 0) & (ijk[..., 0] < nx) &
            (ijk[..., 1] >= 0) & (ijk[..., 1] < ny) &
            (ijk[..., 2] >= 0) & (ijk[..., 2] < nz)
        )
        i0 = np.clip(ijk[..., 0], 0, nx - 1)
        i1 = np.clip(ijk[..., 1], 0, ny - 1)
        i2 = np.clip(ijk[..., 2], 0, nz - 1)
        st = np.where(in_b, self.state[i0, i1, i2], self.UNKNOWN)
        ov = np.where(in_b, self.occ[i0, i1, i2], 0.5)

        is_occ = st == self.OCCUPIED
        # First occupied hit stops the ray (inclusive of hit cell)
        occ_cum = np.cumsum(is_occ, axis=-1)
        alive = (occ_cum == 0) | (is_occ & (occ_cum == 1))
        cell_gain = np.where(st == self.UNKNOWN, 1.0, np.where(st == self.FREE, ov, 1.0 - ov))
        step_cnt = np.maximum(1, np.sum(alive, axis=-1))
        ray_gain = np.sum(cell_gain * alive, axis=-1) / step_cnt
        intensities = np.mean(ray_gain, axis=-1).astype(np.float64)

        self._info_buffer.append((starts.astype(np.float64), intensities))
        return starts, intensities

    def get_time_weighted_pcl(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return concatenated (points [P,3], time_weighted_intensity [P]) matching RobotInformationGainTimeDecrease."""
        if not self._info_buffer:
            return np.zeros((0, 3)), np.zeros((0,))
        B = len(self._info_buffer)
        pts_list, w_list = [], []
        for idx, (pts, inten) in enumerate(self._info_buffer):
            tw = 1.0 / float(B - idx)  # newest frame has weight 1.0, oldest 1/B
            pts_list.append(pts)
            w_list.append(inten * tw)
        return np.vstack(pts_list), np.concatenate(w_list)

    def observed_fraction_in_box(self, lo: np.ndarray, hi: np.ndarray) -> float:
        i_lo = np.clip(np.floor((lo - self.origin) / self.res).astype(int), 0, np.array(self.shape) - 1)
        i_hi = np.clip(np.ceil((hi - self.origin) / self.res).astype(int), 1, np.array(self.shape))
        sub = self.state[i_lo[0]:i_hi[0], i_lo[1]:i_hi[1], i_lo[2]:i_hi[2]]
        if sub.size == 0:
            return 0.0
        return float(np.mean(sub != self.UNKNOWN))

    def get_unknown_obstacle_points(
        self,
        ref_pts: np.ndarray,
        max_pts: int = 16,
        min_z: float = 0.08,
        max_dist: float = 0.55,
    ) -> np.ndarray:
        """Return nearest UNKNOWN voxel centers to ref_pts [K,3] for NBT-1 B."""
        refs = np.asarray(ref_pts, dtype=np.float64).reshape(-1, 3)
        if len(refs) == 0 or max_pts <= 0:
            return np.zeros((0, 3), dtype=np.float64)
        lo = np.min(refs, axis=0) - max_dist
        hi = np.max(refs, axis=0) + max_dist
        lo[2] = max(lo[2], min_z)
        i_lo = np.clip(np.floor((lo - self.origin) / self.res).astype(int), 0, np.array(self.shape) - 1)
        i_hi = np.clip(np.ceil((hi - self.origin) / self.res).astype(int), 1, np.array(self.shape))
        sub = self.state[i_lo[0]:i_hi[0], i_lo[1]:i_hi[1], i_lo[2]:i_hi[2]]
        unk_rel = np.argwhere(sub == self.UNKNOWN)
        if len(unk_rel) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        unk_ijk = unk_rel + i_lo[None, :]
        centers = self.idx_to_world(unk_ijk)
        centers = centers[centers[:, 2] >= min_z]
        if len(centers) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        # Min distance from each UNKNOWN center to any reference point
        d2 = np.min(np.sum((centers[:, None, :] - refs[None, :, :]) ** 2, axis=-1), axis=1)
        keep = d2 <= (max_dist ** 2)
        centers = centers[keep]
        d2 = d2[keep]
        if len(centers) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        order = np.argsort(d2)[:max_pts]
        return centers[order]


def select_nbt_obstacle_points(
    unknown_mode: str,
    vmap: VoxelInfoMap,
    occ_pts: np.ndarray,
    ref_pts: np.ndarray,
    max_obs_pts: int = 24,
) -> np.ndarray:
    """NBT-1 candidate switch:
      A (default): OCCUPIED voxels only (UNKNOWN is info-gain only).
      B: OCCUPIED + nearest UNKNOWN voxel centers both enter Mohri collision potential.
    """
    mode = str(unknown_mode).upper()
    occ = np.asarray(occ_pts, dtype=np.float64).reshape(-1, 3) if len(occ_pts) else np.zeros((0, 3), dtype=np.float64)
    refs = np.asarray(ref_pts, dtype=np.float64).reshape(-1, 3)
    if mode == "A":
        if len(occ) > max_obs_pts and len(refs) > 0:
            d = np.min(np.linalg.norm(occ[:, None, :] - refs[None, :, :], axis=-1), axis=1)
            return occ[np.argsort(d)[:max_obs_pts]]
        return occ[:max_obs_pts]
    if mode == "B":
        # Reserve up to half the slots for OCCUPIED (or all if fewer) and fill remainder with nearest UNKNOWN
        n_occ_cap = max_obs_pts // 2
        if len(occ) > n_occ_cap and len(refs) > 0:
            d = np.min(np.linalg.norm(occ[:, None, :] - refs[None, :, :], axis=-1), axis=1)
            occ_sel = occ[np.argsort(d)[:n_occ_cap]]
        else:
            occ_sel = occ
        n_unk_cap = max(0, max_obs_pts - len(occ_sel))
        unk_sel = vmap.get_unknown_obstacle_points(refs, max_pts=n_unk_cap)
        if len(occ_sel) and len(unk_sel):
            return np.vstack([occ_sel, unk_sel])
        return unk_sel if len(unk_sel) else occ_sel
    raise ValueError(f"Unknown NBT-1 unknown_mode: {unknown_mode!r}")


def compute_nbt_poi_and_wgain(
    poi_mode: str,
    vmap: VoxelInfoMap,
    ee_pos: np.ndarray,
    goal_ee_pos: np.ndarray,
    w_gain_base: float = 100.0,
    goal_box_half: float = 0.15,
    obs_thresh: float = 0.80,
    lookahead_m: float = 0.25,
) -> Tuple[np.ndarray, float]:
    """NBT-3 candidate switch:
      A (default): fixed POI = EE(q_goal_eval), constant w_gain = w_gain_base.
      B: decay w_gain -> 0 once goal neighborhood observed fraction >= obs_thresh.
      C: dynamic POI advancing along EE(q) -> EE(q_goal) segment (first UNKNOWN or lookahead).
    """
    mode = str(poi_mode).upper()
    ee = np.asarray(ee_pos, dtype=np.float64).reshape(3)
    goal = np.asarray(goal_ee_pos, dtype=np.float64).reshape(3)
    if mode == "A":
        return goal.copy(), float(w_gain_base)
    if mode == "B":
        frac = vmap.observed_fraction_in_box(goal - goal_box_half, goal + goal_box_half)
        scale = max(0.0, 1.0 - frac / max(1e-6, obs_thresh))
        return goal.copy(), float(w_gain_base * scale)
    if mode == "C":
        vec = goal - ee
        dist = float(np.linalg.norm(vec))
        if dist < 1e-4:
            return goal.copy(), float(w_gain_base)
        n_steps = max(2, int(math.ceil(dist / max(1e-3, vmap.res))))
        ts = np.linspace(0.0, 1.0, n_steps + 1)[1:]
        seg_pts = ee[None, :] + ts[:, None] * vec[None, :]
        ijk = vmap.world_to_idx(seg_pts)
        nx, ny, nz = vmap.shape
        for pt, (ix, iy, iz) in zip(seg_pts, ijk):
            if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
                if vmap.state[ix, iy, iz] == VoxelInfoMap.UNKNOWN:
                    return pt.copy(), float(w_gain_base)
        # All voxels along segment are observed: advance lookahead point along segment toward goal
        step = min(dist, lookahead_m)
        return (ee + (vec / dist) * step).copy(), float(w_gain_base)
    raise ValueError(f"Unknown NBT-3 poi_mode: {poi_mode!r}")


class NBTMovingHorizonPlanner:
    """CasADi + real IPOPT 3.14.19 Moving Horizon OCP matching default_controller.yaml."""

    def __init__(
        self,
        dof: int,
        q_lb: np.ndarray,
        q_ub: np.ndarray,
        u_lb: np.ndarray,
        u_ub: np.ndarray,
        ud_lb: np.ndarray,
        ud_ub: np.ndarray,
        fk_cam_fn: Callable[[ca.MX], Tuple[ca.MX, ca.MX]],
        link_pts_fn: Callable[[ca.MX], List[Tuple[ca.MX, float]]],
        dt: float = 0.1,
        horizon_n: int = 21,
        q_stage: float = 2.0,
        q_final: float = 50.0,
        r_ctrl: float = 1.0,
        w_gain: float = 100.0,
        w_coll: float = 50.0,
        coll_margin: float = 0.10,
        fov_cos_thresh: float = 0.79,
        max_info_pts: int = 48,
        max_obs_pts: int = 24,
        ipopt_max_iter: int = 30,
        ipopt_max_wall_s: float = 0.08,
    ) -> None:
        self.dof = int(dof)
        self.dt = float(dt)
        self.n = int(horizon_n)
        self.u_lb = np.asarray(u_lb, dtype=np.float64)
        self.u_ub = np.asarray(u_ub, dtype=np.float64)
        self.q_lb = np.asarray(q_lb, dtype=np.float64)
        self.q_ub = np.asarray(q_ub, dtype=np.float64)
        self.ud_lb = np.asarray(ud_lb, dtype=np.float64)
        self.ud_ub = np.asarray(ud_ub, dtype=np.float64)
        self.max_info_pts = int(max_info_pts)
        self.max_obs_pts = int(max_obs_pts)

        # Decision variables: X [dof, n], U [dof, n-1]
        X = ca.MX.sym("X", self.dof, self.n)
        U = ca.MX.sym("U", self.dof, self.n - 1)
        # Parameters
        p_x0 = ca.MX.sym("x0", self.dof)
        p_u_prev = ca.MX.sym("u_prev", self.dof)
        p_xgoal = ca.MX.sym("xgoal", self.dof)
        p_poi = ca.MX.sym("poi", 3)
        p_wgain = ca.MX.sym("wgain", 1)
        p_info_pts = ca.MX.sym("info_pts", 3, self.max_info_pts)
        p_info_w = ca.MX.sym("info_w", self.max_info_pts)
        p_obs_pts = ca.MX.sym("obs_pts", 3, self.max_obs_pts)
        p_obs_active = ca.MX.sym("obs_active", self.max_obs_pts)

        cost = ca.MX(0.0)
        g_list = []
        lbg = []
        ubg = []

        # Initial state equality
        g_list.append(X[:, 0] - p_x0)
        lbg.extend([0.0] * self.dof)
        ubg.extend([0.0] * self.dof)

        # ForwardDiffCollocation + LeftSum stage cost
        eps_gain = 1e-3
        # Evaluate info & collision every 2nd knot for real-time 80ms IPOPT budget (smoothness preserved by dt=0.1 dynamics)
        for k in range(self.n - 1):
            xk = X[:, k]
            uk = U[:, k]
            # ParallelIntegratorSystem dynamics
            g_list.append(X[:, k + 1] - (xk + self.dt * uk))
            lbg.extend([0.0] * self.dof)
            ubg.extend([0.0] * self.dof)
            # Acceleration constraint
            u_prev_k = p_u_prev if k == 0 else U[:, k - 1]
            g_list.append((uk - u_prev_k) / self.dt)
            lbg.extend(self.ud_lb.tolist())
            ubg.extend(self.ud_ub.tolist())

            # URQuadraticCostJointSpace (stage)
            dx = xk - p_xgoal
            cost += self.dt * (q_stage * ca.dot(dx, dx) + r_ctrl * ca.dot(uk, uk))

            if k % 2 == 0:
                # URInformationGainTimeDecrease (supports single camera A/C or multi-camera 8-ToF B)
                cam_out = fk_cam_fn(xk)
                if isinstance(cam_out, list):
                    cam_list = cam_out
                else:
                    cam_list = [cam_out]
                total_fg = ca.MX(0.0)
                for cam_p, cam_z in cam_list:
                    to_poi = p_poi - cam_p
                    cos_ang = ca.dot(to_poi, cam_z) / (ca.sqrt(ca.dot(to_poi, to_poi) + 1e-8) * ca.sqrt(ca.dot(cam_z, cam_z) + 1e-8))
                    # Smooth approximation of step(cos >= 0.79) * cos for IPOPT C1 differentiability
                    gate = 0.5 * (1.0 + ca.tanh(6.0 * (cos_ang - fov_cos_thresh)))
                    factor = gate * ca.fmax(0.0, cos_ang)
                    # p=2 IDW over info_pts
                    diff_info = p_info_pts - ca.repmat(cam_p, 1, self.max_info_pts)
                    d2 = ca.sum1(diff_info * diff_info) + 1e-4  # [1, M]
                    inv_d2 = (1.0 / d2).T * (p_info_w > 0)
                    idw_w = inv_d2 / (ca.sum1(inv_d2) + 1e-8)
                    gain = ca.dot(idw_w, p_info_w)
                    total_fg = total_fg + factor * gain
                cost += self.dt * (p_wgain / (total_fg + eps_gain))

                # URCollisionPotentialMohri (extended=True): w * ((min(d, margin)/margin) - 1)^2
                link_spheres = link_pts_fn(xk)
                for sp_center, sp_rad in link_spheres:
                    diff_o = p_obs_pts - ca.repmat(sp_center, 1, self.max_obs_pts)
                    dist_o = ca.sqrt(ca.sum1(diff_o * diff_o) + 1e-6).T - sp_rad
                    clamped = ca.fmin(dist_o, coll_margin)
                    pen = ((clamped / coll_margin) - 1.0) ** 2
                    cost += self.dt * w_coll * ca.dot(p_obs_active, pen)

        # Final stage cost (URFinalStageCost Q=50.0)
        dx_f = X[:, self.n - 1] - p_xgoal
        cost += q_final * ca.dot(dx_f, dx_f)

        z = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        p = ca.vertcat(
            p_x0, p_u_prev, p_xgoal, p_poi, p_wgain,
            ca.reshape(p_info_pts, -1, 1), p_info_w,
            ca.reshape(p_obs_pts, -1, 1), p_obs_active,
        )
        self.lbz = np.concatenate([
            np.tile(self.q_lb, self.n),
            np.tile(self.u_lb, self.n - 1),
        ])
        self.ubz = np.concatenate([
            np.tile(self.q_ub, self.n),
            np.tile(self.u_ub, self.n - 1),
        ])
        self.lbg = np.asarray(lbg, dtype=np.float64)
        self.ubg = np.asarray(ubg, dtype=np.float64)

        opts = {
            "print_time": 0,
            "ipopt.print_level": 0,
            "ipopt.max_iter": int(ipopt_max_iter),
            "ipopt.max_cpu_time": float(ipopt_max_wall_s),
            "ipopt.hessian_approximation": "limited-memory",
            "ipopt.mu_strategy": "adaptive",
            "ipopt.warm_start_init_point": "yes",
            "ipopt.tol": 1e-2,
            "ipopt.acceptable_tol": 0.5,
        }
        self.solver = ca.nlpsol("nbt_ipopt", "ipopt", {"x": z, "p": p, "f": cost, "g": ca.vertcat(*g_list)}, opts)
        self._last_z: Optional[np.ndarray] = None
        self._w_gain_default = float(w_gain)

    def solve(
        self,
        q_curr: np.ndarray,
        u_prev: np.ndarray,
        q_goal: np.ndarray,
        poi_world: np.ndarray,
        info_pts: np.ndarray,
        info_w: np.ndarray,
        obs_pts: np.ndarray,
        w_gain: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, str]:
        """Solve 1 MHP cycle; return (u_cmd [dof], X_pred [n, dof], solve_s, status)."""
        t0 = time.perf_counter()
        q0 = np.asarray(q_curr, dtype=np.float64).reshape(self.dof)
        up = np.asarray(u_prev, dtype=np.float64).reshape(self.dof)
        qg = np.asarray(q_goal, dtype=np.float64).reshape(self.dof)
        poi = np.asarray(poi_world, dtype=np.float64).reshape(3)
        wg = self._w_gain_default if w_gain is None else float(w_gain)

        # Pack top-K info points by weight
        ip_pad = np.zeros((3, self.max_info_pts), dtype=np.float64)
        iw_pad = np.zeros(self.max_info_pts, dtype=np.float64)
        if len(info_pts) > 0:
            order = np.argsort(-info_w)[: self.max_info_pts]
            k_i = len(order)
            ip_pad[:, :k_i] = info_pts[order].T
            iw_pad[:k_i] = np.maximum(0.0, info_w[order])

        # Pack nearest-K obstacle points
        op_pad = np.full((3, self.max_obs_pts), 10.0, dtype=np.float64)
        oa_pad = np.zeros(self.max_obs_pts, dtype=np.float64)
        if len(obs_pts) > 0:
            k_o = min(len(obs_pts), self.max_obs_pts)
            op_pad[:, :k_o] = obs_pts[:k_o].T
            oa_pad[:k_o] = 1.0

        p_vec = np.concatenate([
            q0, up, qg, poi, [wg],
            ip_pad.reshape(-1, order="F"), iw_pad,
            op_pad.reshape(-1, order="F"), oa_pad,
        ])

        if self._last_z is None:
            alphas = np.linspace(0.0, 0.35, self.n)[:, None]
            X_init = (1.0 - alphas) * q0[None, :] + alphas * qg[None, :]
            U_init = np.zeros((self.n - 1, self.dof))
            z0 = np.concatenate([X_init.T.reshape(-1, order="F"), U_init.T.reshape(-1, order="F")])
        else:
            # Shift warm-start by 1 step
            nX = self.dof * self.n
            X_prev = self._last_z[:nX].reshape((self.dof, self.n), order="F")
            U_prev = self._last_z[nX:].reshape((self.dof, self.n - 1), order="F")
            X_sh = np.hstack([q0[:, None], X_prev[:, 2:], X_prev[:, -1:]])
            U_sh = np.hstack([U_prev[:, 1:], U_prev[:, -1:]])
            z0 = np.concatenate([X_sh.reshape(-1, order="F"), U_sh.reshape(-1, order="F")])
        z0 = np.clip(z0, self.lbz, self.ubz)

        sol = self.solver(x0=z0, lbx=self.lbz, ubx=self.ubz, lbg=self.lbg, ubg=self.ubg, p=p_vec)
        z_opt = np.asarray(sol["x"], dtype=np.float64).reshape(-1)
        self._last_z = z_opt
        nX = self.dof * self.n
        X_opt = z_opt[:nX].reshape((self.dof, self.n), order="F").T
        U_opt = z_opt[nX:].reshape((self.dof, self.n - 1), order="F").T
        status = str(self.solver.stats().get("return_status", "unknown"))
        return U_opt[0].copy(), X_opt.copy(), time.perf_counter() - t0, status
