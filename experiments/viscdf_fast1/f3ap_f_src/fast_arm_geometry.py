"""FAST-1 F1: Vectorized float64 arm kinematics, FOV margin, self-occlusion raycaster,
approach-visibility-order, and body-path-probes.

Exact same float64 mathematics and tolerances as:
  - validate_visibility_oracle.py (fk_transform, sensor_margin)
  - check_visibility_self_occlusion.py (raycast_self_occlusion)
  - observation_corridor_cost.py (approach_visibility_order, body_path_probes)
Zero new dependencies (pure NumPy float64 + stdlib math).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from validate_visibility_oracle import (
    DEFAULT_JOINT_NAMES,
    DEFAULT_SENSOR_FRAMES,
    joint_origin_transform,
)


def _compile_chain(chain_joints, joint_index_map: Dict[str, int]) -> Dict[str, Any]:
    """Collapse consecutive fixed transforms and store active joint steps cleanly."""
    # Represent chain as: T = pre_0 @ R(q[j0]) @ pre_1 @ R(q[j1]) @ ... @ post
    # Exact same product order as fk_transform!
    steps: List[Tuple[np.ndarray, int, np.ndarray, str]] = []
    acc = np.eye(4, dtype=np.float64)
    for joint in chain_joints:
        acc = acc @ joint_origin_transform(joint).astype(np.float64)
        jtype = str(joint.type)
        if jtype in ("revolute", "continuous", "prismatic") and joint.name in joint_index_map:
            axis = np.asarray(joint.axis if joint.axis is not None else [1.0, 0.0, 0.0], dtype=np.float64)
            n = float(np.linalg.norm(axis))
            unit_axis = (axis / n) if n >= 1e-12 else np.zeros(3, dtype=np.float64)
            steps.append((acc.copy(), int(joint_index_map[joint.name]), unit_axis, jtype))
            acc = np.eye(4, dtype=np.float64)
    return {"steps": steps, "post": acc}


def _eval_compiled_chain_batch(compiled: Dict[str, Any], Q: np.ndarray) -> np.ndarray:
    """Evaluate a compiled chain on Q of shape (B, 7) -> (B, 4, 4) float64."""
    B = Q.shape[0]
    T = np.broadcast_to(np.eye(4, dtype=np.float64), (B, 4, 4)).copy()
    for pre, jidx, axis, jtype in compiled["steps"]:
        # T = T @ pre
        T = T @ pre
        q = Q[:, jidx]
        if jtype in ("revolute", "continuous"):
            if np.dot(axis, axis) > 0.0:
                ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
                c = np.cos(q)
                s = np.sin(q)
                omc = 1.0 - c
                R = np.empty((B, 3, 3), dtype=np.float64)
                R[:, 0, 0] = c + ax * ax * omc
                R[:, 0, 1] = ax * ay * omc - az * s
                R[:, 0, 2] = ax * az * omc + ay * s
                R[:, 1, 0] = ay * ax * omc + az * s
                R[:, 1, 1] = c + ay * ay * omc
                R[:, 1, 2] = ay * az * omc - ax * s
                R[:, 2, 0] = az * ax * omc - ay * s
                R[:, 2, 1] = az * ay * omc + ax * s
                R[:, 2, 2] = c + az * az * omc
                T[:, :3, :3] = np.matmul(T[:, :3, :3], R)
        elif jtype == "prismatic":
            if np.dot(axis, axis) > 0.0:
                disp = q[:, None] * axis[None, :]  # (B, 3)
                T[:, :3, 3] = T[:, :3, 3] + np.einsum("bij,bj->bi", T[:, :3, :3], disp)
    post = compiled["post"]
    if not np.array_equal(post, np.eye(4, dtype=np.float64)):
        T = T @ post
    return T


def invert_rigid_batch(T: np.ndarray) -> np.ndarray:
    """Exact inverse of rigid transforms T (..., 4, 4) -> (..., 4, 4) in float64."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = np.swapaxes(R, -1, -2)
    inv_t = -np.einsum("...ij,...j->...i", Rt, t)
    out = np.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = inv_t
    out[..., 3, 3] = 1.0
    return out


class FastArmGeometry:
    """Pre-compiled float64 kinematics, FOV margin, raycast, and probe accelerator."""

    def __init__(self, runtime) -> None:
        self.runtime = runtime
        jmap = {name: i for i, name in enumerate(DEFAULT_JOINT_NAMES)}

        # Compile 8 sensor chains & task EE chain
        self.sensor_chains_c = [_compile_chain(ch, jmap) for ch in runtime.sensor_chains]
        self.ee_chain_c = _compile_chain(runtime.task_ee_chain, jmap)

        # Deduplicate collision link chains so each unique link FK is evaluated ONCE per pose!
        self.unique_links: List[str] = []
        self.link_chains_c: List[Dict[str, Any]] = []
        link_to_idx: Dict[str, int] = {}

        # Compile all collision primitives (both for raycast and for approach/corridor probes)
        self.n_prims = len(runtime.primitives)
        self.prim_link_idx: List[int] = []
        self.prim_origin = np.zeros((self.n_prims, 4, 4), dtype=np.float64)
        self.prim_types: List[str] = []
        self.prim_links: List[str] = []
        self.prim_names: List[str] = []
        self.prim_box_half = np.zeros((self.n_prims, 3), dtype=np.float64)
        self.prim_cyl_rad = np.zeros(self.n_prims, dtype=np.float64)
        self.prim_cyl_hlen = np.zeros(self.n_prims, dtype=np.float64)
        self.prim_sph_rad = np.zeros(self.n_prims, dtype=np.float64)
        self.prim_local_probes = np.zeros((self.n_prims, 7, 3), dtype=np.float64)

        ignore_links = set(getattr(runtime.ray_args, "ignore_links", ()))
        self.ray_active_mask = np.zeros(self.n_prims, dtype=bool)
        self.body_active_mask = np.zeros(self.n_prims, dtype=bool)

        for pi, (prim, chain) in enumerate(zip(runtime.primitives, runtime.collision_chains)):
            lk = str(prim["link"])
            if lk not in link_to_idx:
                link_to_idx[lk] = len(self.unique_links)
                self.unique_links.append(lk)
                self.link_chains_c.append(_compile_chain(chain, jmap))
            self.prim_link_idx.append(link_to_idx[lk])
            self.prim_origin[pi] = np.asarray(prim["origin"], dtype=np.float64)
            pt = str(prim["type"])
            self.prim_types.append(pt)
            self.prim_links.append(lk)
            self.prim_names.append(str(prim["name"]))
            g = prim["geometry"]
            if pt == "box":
                hs = 0.5 * np.asarray(g.size, dtype=np.float64)
                self.prim_box_half[pi] = hs
                half = hs
            elif pt == "cylinder":
                self.prim_cyl_rad[pi] = float(g.radius)
                self.prim_cyl_hlen[pi] = 0.5 * float(g.length)
                half = np.array([float(g.radius), float(g.radius), 0.5 * float(g.length)], dtype=np.float64)
            else:  # sphere
                r = float(g.radius)
                self.prim_sph_rad[pi] = r
                half = np.array([r, r, r], dtype=np.float64)

            # 7 local body probe points: origin + +-half along x,y,z (exact match to body_path_probes)
            loc = np.zeros((7, 3), dtype=np.float64)
            loc[1, 0] = half[0]
            loc[2, 0] = -half[0]
            loc[3, 1] = half[1]
            loc[4, 1] = -half[1]
            loc[5, 2] = half[2]
            loc[6, 2] = -half[2]
            self.prim_local_probes[pi] = loc

            self.ray_active_mask[pi] = (lk not in ignore_links)
            self.body_active_mask[pi] = (lk not in ("base_link", "link1"))

        self.prim_link_idx_arr = np.asarray(self.prim_link_idx, dtype=np.int64)
        self.ray_indices = np.nonzero(self.ray_active_mask)[0]
        self.ray_box_idx = np.asarray([i for i in self.ray_indices if self.prim_types[i] == "box"], dtype=np.int64)
        self.ray_cyl_idx = np.asarray([i for i in self.ray_indices if self.prim_types[i] == "cylinder"], dtype=np.int64)
        self.ray_sph_idx = np.asarray([i for i in self.ray_indices if self.prim_types[i] == "sphere"], dtype=np.int64)

        self.body_indices = np.nonzero(self.body_active_mask)[0]
        self.body_box_idx = np.asarray([i for i in self.body_indices if self.prim_types[i] == "box"], dtype=np.int64)
        self.body_cyl_idx = np.asarray([i for i in self.body_indices if self.prim_types[i] == "cylinder"], dtype=np.int64)
        self.body_sph_idx = np.asarray([i for i in self.body_indices if self.prim_types[i] == "sphere"], dtype=np.int64)

        # Precompute FOV plane constants (exact float64)
        self._fov_cache: Dict[Tuple[float, float, float, float], Tuple[float, float, float, float, float, float]] = {}

    def _fov_consts(self, hfov: float, vfov: float, z_min: float, z_max: float):
        key = (float(hfov), float(vfov), float(z_min), float(z_max))
        c = self._fov_cache.get(key)
        if c is None:
            ax = math.tan(math.radians(hfov) * 0.5)
            ay = math.tan(math.radians(vfov) * 0.5)
            nx = math.sqrt(1.0 + ax * ax)
            ny = math.sqrt(1.0 + ay * ay)
            c = (ax, ay, nx, ny, float(z_min), float(z_max))
            self._fov_cache[key] = c
        return c

    def sensor_transforms_batch(self, Q: np.ndarray, sensor_id: int) -> np.ndarray:
        """Q: (B, 7) -> (B, 4, 4)."""
        return _eval_compiled_chain_batch(self.sensor_chains_c[int(sensor_id)], Q)

    def ee_transform(self, q: np.ndarray) -> np.ndarray:
        return _eval_compiled_chain_batch(self.ee_chain_c, np.asarray(q, dtype=np.float64).reshape(1, 7))[0]

    def prim_transforms_batch(self, Q: np.ndarray) -> np.ndarray:
        """Q: (B, 7) -> (B, P, 4, 4) collision primitive transforms in base_link."""
        B = Q.shape[0]
        L = len(self.unique_links)
        link_T = np.empty((B, L, 4, 4), dtype=np.float64)
        for li, cc in enumerate(self.link_chains_c):
            link_T[:, li] = _eval_compiled_chain_batch(cc, Q)
        # Gather per-primitive link transform and post-multiply primitive origin
        return np.matmul(link_T[:, self.prim_link_idx_arr], self.prim_origin[None, :, :, :])

    def sensor_margins_batch(
        self,
        points: np.ndarray,
        sensor_T: np.ndarray,
        hfov: float,
        vfov: float,
        z_min: float,
        z_max: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """points: (M, 3), sensor_T: (B, 4, 4) -> (min_margins (B, M), active_planes (B, M))."""
        ax, ay, nx, ny, zmin, zmax = self._fov_consts(hfov, vfov, z_min, z_max)
        R = sensor_T[:, :3, :3]  # (B, 3, 3)
        t = sensor_T[:, :3, 3]   # (B, 3)
        # p_sensor = (p - t) @ R  (since R^T @ (p - t) = (p - t) @ R)
        diff = points[None, :, :] - t[:, None, :]  # (B, M, 3)
        ps = np.einsum("bmi,bij->bmj", diff, R)    # (B, M, 3)
        x = ps[:, :, 0]
        y = ps[:, :, 1]
        z = ps[:, :, 2]
        margins = np.stack([
            (x + z * ax) / nx,
            (-x + z * ax) / nx,
            (y + z * ay) / ny,
            (-y + z * ay) / ny,
            z - zmin,
            zmax - z,
        ], axis=-1)  # (B, M, 6)
        planes = np.argmin(margins, axis=-1)
        min_m = np.take_along_axis(margins, planes[..., None], axis=-1)[..., 0]
        return min_m, planes

    def raycast_self_occlusion_batch(
        self,
        prim_T: np.ndarray,
        sensor_T: np.ndarray,
        points: np.ndarray,
        args,
        need_hit_detail: bool = True,
    ) -> Tuple[np.ndarray, Optional[List[List[Optional[Dict[str, Any]]]]]]:
        """Vectorized float64 self-occlusion raycast across B poses and M points.
        prim_T: (B, P, 4, 4), sensor_T: (B, 4, 4), points: (M, 3).
        Returns: occluded (B, M) bool, and optional hit details [B][M] matching check_visibility_self_occlusion.py.
        """
        B = sensor_T.shape[0]
        M = points.shape[0]
        sensor_origin = sensor_T[:, :3, 3]  # (B, 3)
        vec = points[None, :, :] - sensor_origin[:, None, :]  # (B, M, 3)
        length = np.linalg.norm(vec, axis=-1)  # (B, M)
        valid_len = length >= args.min_ray_length
        safe_len = np.where(valid_len, length, 1.0)
        direction = vec / safe_len[:, :, None]  # (B, M, 3)
        start = sensor_origin[:, None, :] + args.ray_start_offset * direction  # (B, M, 3)
        end = points[None, :, :] - args.point_end_offset * direction           # (B, M, 3)
        seg_len = np.linalg.norm(end - start, axis=-1)  # (B, M)
        valid_ray = valid_len & (seg_len >= args.min_ray_length)

        # Track best hit distance (B, M) and winning primitive index (B, M)
        best_dist = np.full((B, M), np.inf, dtype=np.float64)
        best_prim = np.full((B, M), -1, dtype=np.int64)
        ignore_inside = bool(args.ignore_start_inside)
        min_hit_d = float(args.min_hit_distance)
        ray_start_off = float(args.ray_start_offset)

        def _update_hits(prim_indices: np.ndarray, t_vals: np.ndarray) -> None:
            # t_vals: (B, M, K) with nan or inf where no hit
            ok = (
                valid_ray[:, :, None]
                & np.isfinite(t_vals)
                & (t_vals >= -1e-9)
                & (t_vals <= 1.0 + 1e-9)
            )
            if not np.any(ok):
                return
            t_clip = np.clip(np.where(ok, t_vals, 0.0), 0.0, 1.0)
            dist = t_clip * seg_len[:, :, None] + ray_start_off
            ok &= (dist >= min_hit_d)
            dist_masked = np.where(ok, dist, np.inf)
            # Find min over K (tie-break by smallest index matching original primitive loop order!)
            k_min = np.argmin(dist_masked, axis=-1)  # (B, M)
            d_min = np.take_along_axis(dist_masked, k_min[:, :, None], axis=-1)[:, :, 0]
            p_win = prim_indices[k_min]
            # Strict < matches `best is None or distance < best["distance"]` (with prim order tie-break)
            better = d_min < best_dist
            # Note: across different geometry groups (box/cyl/sph), break exact ties by smaller prim index
            tie_better = (d_min == best_dist) & np.isfinite(d_min) & (p_win < best_prim)
            upd = better | tie_better
            best_dist[upd] = d_min[upd]
            best_prim[upd] = p_win[upd]

        # Transform start & end to local frames of active primitives: p_loc = (p - t_p) @ R_p
        # 1. Boxes
        if len(self.ray_box_idx) > 0:
            idx = self.ray_box_idx
            pT_sub = prim_T[:, idx]  # (B, K, 4, 4)
            R = pT_sub[:, :, :3, :3]
            tp = pT_sub[:, :, :3, 3]
            hs = self.prim_box_half[idx]  # (K, 3)
            p0 = np.einsum("bmki,bkij->bmkj", start[:, :, None, :] - tp[:, None, :, :], R)
            p1 = np.einsum("bmki,bkij->bmkj", end[:, :, None, :] - tp[:, None, :, :], R)
            d = p1 - p0
            inside = np.all((p0 >= -hs[None, None, :, :] - 1e-10) & (p0 <= hs[None, None, :, :] + 1e-10), axis=-1)
            t_min = np.zeros(p0.shape[:3], dtype=np.float64)
            t_max = np.ones(p0.shape[:3], dtype=np.float64)
            miss = inside if ignore_inside else np.zeros(p0.shape[:3], dtype=bool)
            for ax in range(3):
                da = d[..., ax]
                p0a = p0[..., ax]
                hsa = hs[None, None, :, ax]
                par = np.abs(da) < 1e-12
                miss |= par & ((p0a < -hsa) | (p0a > hsa))
                safe_d = np.where(par, 1.0, da)
                inv_d = 1.0 / safe_d
                t1 = (-hsa - p0a) * inv_d
                t2 = (hsa - p0a) * inv_d
                lo = np.minimum(t1, t2)
                hi = np.maximum(t1, t2)
                t_min = np.where(par, t_min, np.maximum(t_min, lo))
                t_max = np.where(par, t_max, np.minimum(t_max, hi))
                miss |= (t_min > t_max)
            t_hit = np.where(miss, np.nan, t_min)
            _update_hits(idx, t_hit)

        # 2. Cylinders
        if len(self.ray_cyl_idx) > 0:
            idx = self.ray_cyl_idx
            pT_sub = prim_T[:, idx]
            R = pT_sub[:, :, :3, :3]
            tp = pT_sub[:, :, :3, 3]
            rad = self.prim_cyl_rad[idx][None, None, :]     # (1, 1, K)
            hlen = self.prim_cyl_hlen[idx][None, None, :]   # (1, 1, K)
            p0 = np.einsum("bmki,bkij->bmkj", start[:, :, None, :] - tp[:, None, :, :], R)
            p1 = np.einsum("bmki,bkij->bmkj", end[:, :, None, :] - tp[:, None, :, :], R)
            d = p1 - p0
            inside = ((p0[..., 0] ** 2 + p0[..., 1] ** 2) <= (rad + 1e-10) ** 2) & (np.abs(p0[..., 2]) <= hlen + 1e-10)
            t_best = np.full(p0.shape[:3], np.inf, dtype=np.float64)

            # Side surface
            a = d[..., 0] ** 2 + d[..., 1] ** 2
            b = 2.0 * (p0[..., 0] * d[..., 0] + p0[..., 1] * d[..., 1])
            c = p0[..., 0] ** 2 + p0[..., 1] ** 2 - rad ** 2
            disc = b * b - 4.0 * a * c
            ok_side = (np.abs(a) > 1e-12) & (disc >= 0.0)
            sq = np.sqrt(np.maximum(disc, 0.0))
            safe_2a = np.where(ok_side, 2.0 * a, 1.0)
            for sgn in (-1.0, 1.0):
                t = (-b + sgn * sq) / safe_2a
                z = p0[..., 2] + t * d[..., 2]
                good = ok_side & (t >= 0.0) & (t <= 1.0) & (z >= -hlen) & (z <= hlen)
                t_best = np.where(good, np.minimum(t_best, t), t_best)

            # End caps
            ok_cap = np.abs(d[..., 2]) > 1e-12
            safe_dz = np.where(ok_cap, d[..., 2], 1.0)
            for zc in (-hlen, hlen):
                t = (zc - p0[..., 2]) / safe_dz
                x = p0[..., 0] + t * d[..., 0]
                y = p0[..., 1] + t * d[..., 1]
                good = ok_cap & (t >= 0.0) & (t <= 1.0) & ((x * x + y * y) <= rad * rad)
                t_best = np.where(good, np.minimum(t_best, t), t_best)

            if ignore_inside:
                t_best = np.where(inside, np.nan, t_best)
            t_best = np.where(np.isfinite(t_best), t_best, np.nan)
            _update_hits(idx, t_best)

        # 3. Spheres
        if len(self.ray_sph_idx) > 0:
            idx = self.ray_sph_idx
            pT_sub = prim_T[:, idx]
            R = pT_sub[:, :, :3, :3]
            tp = pT_sub[:, :, :3, 3]
            rad = self.prim_sph_rad[idx][None, None, :]
            p0 = np.einsum("bmki,bkij->bmkj", start[:, :, None, :] - tp[:, None, :, :], R)
            p1 = np.einsum("bmki,bkij->bmkj", end[:, :, None, :] - tp[:, None, :, :], R)
            d = p1 - p0
            inside = np.sum(p0 * p0, axis=-1) <= (rad + 1e-10) ** 2
            a = np.sum(d * d, axis=-1)
            b = 2.0 * np.sum(p0 * d, axis=-1)
            c = np.sum(p0 * p0, axis=-1) - rad * rad
            disc = b * b - 4.0 * a * c
            ok_s = (a >= 1e-12) & (disc >= 0.0)
            sq = np.sqrt(np.maximum(disc, 0.0))
            safe_2a = np.where(ok_s, 2.0 * a, 1.0)
            t_best = np.full(p0.shape[:3], np.inf, dtype=np.float64)
            for sgn in (-1.0, 1.0):
                t = (-b + sgn * sq) / safe_2a
                good = ok_s & (t >= 0.0) & (t <= 1.0)
                t_best = np.where(good, np.minimum(t_best, t), t_best)
            if ignore_inside:
                t_best = np.where(inside, np.nan, t_best)
            t_best = np.where(np.isfinite(t_best), t_best, np.nan)
            _update_hits(idx, t_best)

        occluded = np.isfinite(best_dist)
        if not need_hit_detail:
            return occluded, None

        details: List[List[Optional[Dict[str, Any]]]] = []
        for bi in range(B):
            row: List[Optional[Dict[str, Any]]] = []
            for mi in range(M):
                if occluded[bi, mi]:
                    pi = int(best_prim[bi, mi])
                    row.append({
                        "distance": float(best_dist[bi, mi]),
                        "link": self.prim_links[pi],
                        "collision": self.prim_names[pi],
                        "type": self.prim_types[pi],
                    })
                else:
                    row.append(None)
            details.append(row)
        return occluded, details

    def body_path_probes_fast(self, q_start: np.ndarray, q_end: np.ndarray, resolution: float = 0.05, limit: int = 96) -> List[Tuple[float, float, float]]:
        """Exact vectorized replacement for observation_corridor_cost.body_path_probes."""
        Q = np.linspace(np.asarray(q_start, dtype=np.float64), np.asarray(q_end, dtype=np.float64), 4)
        prim_T = self.prim_transforms_batch(Q)[:, self.body_indices]  # (4, K, 4, 4)
        R = prim_T[:, :, :3, :3]  # (4, K, 3, 3)
        t = prim_T[:, :, :3, 3]   # (4, K, 3)
        loc = self.prim_local_probes[self.body_indices]  # (K, 7, 3)
        # world = R @ loc + t -> (4, K, 7, 3)
        world = np.einsum("bkij,klj->bkli", R, loc) + t[:, :, None, :]
        if not np.all(np.isfinite(world)):
            raise ValueError("nonfinite path preview")
        cells = np.rint(world.reshape(-1, 3) / resolution).astype(np.int64)
        uniq = np.unique(cells, axis=0)
        if len(uniq) > limit:
            pick = np.linspace(0, len(uniq) - 1, limit, dtype=int)
            uniq = uniq[pick]
        scaled = uniq.astype(np.float64) * resolution
        return [tuple(row) for row in scaled.tolist()]

    def approach_visibility_order_fast(
        self, points_xyz, q_start, q_end, sensor_id: int
    ) -> Dict[str, Any]:
        """Exact vectorized replacement for observation_corridor_cost.approach_visibility_order."""
        points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        start = np.asarray(q_start, dtype=np.float64).reshape(7)
        end = np.asarray(q_end, dtype=np.float64).reshape(7)
        if not len(points) or not np.all(np.isfinite(points)) or not np.all(np.isfinite([start, end])):
            return dict(status="unavailable")

        Q = np.linspace(start, end, 17)  # (17, 7)
        prim_T = self.prim_transforms_batch(Q)  # (17, P, 4, 4)
        sensor_T = self.sensor_transforms_batch(Q, int(sensor_id))  # (17, 4, 4)

        # 1. Vectorized body primitive SDF for all 17 poses x M points
        M = len(points)
        dist_all = np.full((17, M), np.inf, dtype=np.float64)
        if len(self.body_box_idx) > 0:
            idx = self.body_box_idx
            pT_sub = prim_T[:, idx]
            R = pT_sub[:, :, :3, :3]
            tp = pT_sub[:, :, :3, 3]
            hs = self.prim_box_half[idx][None, None, :, :]
            loc = np.einsum("bmki,bkij->bmkj", points[None, :, None, :] - tp[:, None, :, :], R)
            gaps = np.abs(loc) - hs
            d = np.linalg.norm(np.maximum(gaps, 0.0), axis=-1) + np.minimum(np.max(gaps, axis=-1), 0.0)
            dist_all = np.minimum(dist_all, np.min(d, axis=-1))
        if len(self.body_cyl_idx) > 0:
            idx = self.body_cyl_idx
            pT_sub = prim_T[:, idx]
            R = pT_sub[:, :, :3, :3]
            tp = pT_sub[:, :, :3, 3]
            rad = self.prim_cyl_rad[idx][None, None, :]
            hlen = self.prim_cyl_hlen[idx][None, None, :]
            loc = np.einsum("bmki,bkij->bmkj", points[None, :, None, :] - tp[:, None, :, :], R)
            g0 = np.linalg.norm(loc[..., :2], axis=-1) - rad
            g1 = np.abs(loc[..., 2]) - hlen
            gaps = np.stack([g0, g1], axis=-1)
            d = np.linalg.norm(np.maximum(gaps, 0.0), axis=-1) + np.minimum(np.max(gaps, axis=-1), 0.0)
            dist_all = np.minimum(dist_all, np.min(d, axis=-1))
        if len(self.body_sph_idx) > 0:
            idx = self.body_sph_idx
            pT_sub = prim_T[:, idx]
            R = pT_sub[:, :, :3, :3]
            tp = pT_sub[:, :, :3, 3]
            rad = self.prim_sph_rad[idx][None, None, :]
            loc = np.einsum("bmki,bkij->bmkj", points[None, :, None, :] - tp[:, None, :, :], R)
            d = np.linalg.norm(loc, axis=-1) - rad
            dist_all = np.minimum(dist_all, np.min(d, axis=-1))

        minimum = np.min(dist_all, axis=0)
        if not np.all(np.isfinite(minimum)):
            return dict(status="unavailable")

        # 2. Vectorized nominal FOV margin + primitive LOS for all 17 poses x M points
        rt = self.runtime
        nom_m, _ = self.sensor_margins_batch(points, sensor_T, rt.nom_hfov, rt.nom_vfov, rt.nom_z_min, rt.nom_z_max)
        if rt.require_primitive_los:
            occl, _ = self.raycast_self_occlusion_batch(prim_T, sensor_T, points, rt.ray_args, need_hit_detail=False)
        else:
            occl = np.zeros((17, M), dtype=bool)

        vis_mat = (nom_m >= 0.0) & (~occl)  # (17, M)
        seen = np.zeros(M, dtype=bool)
        first_seen: List[Optional[int]] = [None] * M
        first_entry: List[Optional[int]] = [None] * M
        for k in range(17):
            for j in range(M):
                if not seen[j] and dist_all[k, j] < 0.01 and first_entry[j] is None:
                    first_entry[j] = k
                if vis_mat[k, j]:
                    seen[j] = True
                    if first_seen[j] is None:
                        first_seen[j] = k

        return dict(
            status="valid",
            samples=17,
            requires_detour=any(x is not None for x in first_entry),
            first_nominal_visible_sample=first_seen,
            first_unseen_below_execution_floor_sample=first_entry,
            minimum_body_distance_m=minimum.tolist(),
            execution_floor_m=0.01,
        )
