#!/usr/bin/env python3
"""Round 45b A3: Unsaturated 3D Signed Distance Field over the Union of UNKNOWN Voxels.

Motivation (A3):
  window_geometry.so measures min_{v in UNKNOWN} primitive.signedDistance(center(v)),
  which geometrically saturates at the link's own half-thickness (-45.00 mm for link3 box /
  link2 cylinder) regardless of how deep the robot penetrates into an UNKNOWN region.

Unsaturated Definition:
  At each live map snapshot g (38x38x23, 5 cm grid, origin [-0.95, -0.95, 0.0], 22 FIXED_MOUNT
  cells excluded from UNKNOWN):
    U = (g == 0) with FIXED_MOUNT set to False.
    sdf_grid = + (edt(~U) - 0.5) * 0.05   outside U  (meters, > 0)
               - (edt(U)  - 0.5) * 0.05   inside  U  (meters, < 0, continuous across face boundary = 0)
  For each evaluated joint configuration q, we transform the exact dense URDF surface sample points
  (dense_urdf_surface_points(FROZEN_URDF) over MOVING_LINKS, identical to R40 P3 / R43 scorer) into
  world coordinates and trilinearly interpolate sdf_grid, taking the minimum across all surface points.
  Positive -> clearance to UNKNOWN union surface; Negative -> unsaturated penetration depth into
  the UNKNOWN union (can smoothly reach -100 mm, -250 mm, -400 mm, etc. with zero link-radius saturation).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
FIXED_MOUNT_JSON = STUDY / "612_round11/b/phase_e_fixed_mount_voxels.json"

GRID_ORIGIN = np.array([-0.95, -0.95, 0.0], dtype=np.float64)
GRID_RES = 0.05
GRID_SHAPE = (38, 38, 23)

_CTX = None
_FM_MASK_3D = None


def _get_ctx():
    global _CTX, _FM_MASK_3D
    if _CTX is None:
        for d in ("viscdf_round39", "viscdf_round38", "viscdf_round37", "viscdf_round36", "viscdf_round35", "viscdf_round34", "viscdf_round33", "viscdf_round32"):
            p = str(WT / "experiments" / d)
            if p not in sys.path:
                sys.path.insert(0, p)
        import a1_safety_forensics39 as sf
        import p5_amendment_safety_metrics39 as sm
        fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
        urdf_pts = sm.dense_urdf_surface_points(sf.FROZEN_URDF)
        # Keep every link's exact URDF surface points (subsample lightly if >400/link for speed? Keep full! ~2000 pts total is <0.1ms!)
        _CTX = (fk, urdf_pts, sf.MOVING_LINKS)
        fm = json.loads(FIXED_MOUNT_JSON.read_text())
        mask = np.zeros(GRID_SHAPE, dtype=bool)
        for v in fm["voxels"]:
            i, j, k = v["index"]
            mask[int(i), int(j), int(k)] = True
        _FM_MASK_3D = mask
    return _CTX, _FM_MASK_3D


def build_unknown_union_sdf_grid(flat_grid_uint8: np.ndarray) -> np.ndarray:
    """Compute continuous 3D SDF (meters) of the union of all UNKNOWN voxels (excluding 22 FIXED_MOUNT)."""
    _, fm_mask = _get_ctx()
    g3 = np.asarray(flat_grid_uint8, dtype=np.uint8).reshape(GRID_SHAPE)
    unk = (g3 == 0) & (~fm_mask)
    if not np.any(unk):
        return np.full(GRID_SHAPE, 2.0, dtype=np.float64)
    if np.all(unk):
        return np.full(GRID_SHAPE, -1.0, dtype=np.float64)
    d_out = distance_transform_edt(~unk)
    d_in = distance_transform_edt(unk)
    # Shift by 0.5 voxels so the zero-level set sits cleanly on the shared cube faces between UNKNOWN and non-UNKNOWN
    sdf = np.where(unk, -(d_in - 0.5) * GRID_RES, (d_out - 0.5) * GRID_RES)
    return sdf


def trilinear_sample_sdf(sdf_grid: np.ndarray, pts_world: np.ndarray) -> np.ndarray:
    """Fast vectorized trilinear interpolation of 3D SDF grid at world points (N, 3)."""
    coords = (pts_world - GRID_ORIGIN[None, :]) / GRID_RES
    # Clamp strictly to valid grid domain [0, shape-1]
    c0 = np.clip(coords[:, 0], 0.0, GRID_SHAPE[0] - 1.000001)
    c1 = np.clip(coords[:, 1], 0.0, GRID_SHAPE[1] - 1.000001)
    c2 = np.clip(coords[:, 2], 0.0, GRID_SHAPE[2] - 1.000001)
    i0 = np.floor(c0).astype(np.int32)
    j0 = np.floor(c1).astype(np.int32)
    k0 = np.floor(c2).astype(np.int32)
    fx = c0 - i0
    fy = c1 - j0
    fz = c2 - k0
    i1 = i0 + 1
    j1 = j0 + 1
    k1 = k0 + 1

    v000 = sdf_grid[i0, j0, k0]
    v001 = sdf_grid[i0, j0, k1]
    v010 = sdf_grid[i0, j1, k0]
    v011 = sdf_grid[i0, j1, k1]
    v100 = sdf_grid[i1, j0, k0]
    v101 = sdf_grid[i1, j0, k1]
    v110 = sdf_grid[i1, j1, k0]
    v111 = sdf_grid[i1, j1, k1]

    c00 = v000 * (1.0 - fz) + v001 * fz
    c01 = v010 * (1.0 - fz) + v011 * fz
    c10 = v100 * (1.0 - fz) + v101 * fz
    c11 = v110 * (1.0 - fz) + v111 * fz
    cx0 = c00 * (1.0 - fy) + c01 * fy
    cx1 = c10 * (1.0 - fy) + c11 * fy
    return cx0 * (1.0 - fx) + cx1 * fx


def eval_pose_unk_union_sdf_m(q: np.ndarray, sdf_grid: np.ndarray) -> float:
    """Minimum signed distance (m) from all moving-link URDF surface points to the UNKNOWN union."""
    (fk, urdf_pts, moving_links), _ = _get_ctx()
    best = 1e9
    for lk in moving_links:
        T = fk.link_pose(lk, q)
        pw = urdf_pts[lk] @ T[:3, :3].T + T[:3, 3]
        vals = trilinear_sample_sdf(sdf_grid, pw)
        m = float(np.min(vals))
        if m < best:
            best = m
    return best


def compute_trajectory_unk_union_sdf_mm(
    t_w: np.ndarray,
    q_w: np.ndarray,
    t_m: np.ndarray,
    g_m: np.ndarray,
    stride: int = 5,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute (start_sdf_mm, min_sdf_mm) over an armed trajectory using live map snapshots (t_m, g_m).

    Evaluates at stride=5 (~50 ms on 100 Hz joint_states) and caches each map snapshot's 3D EDT SDF
    so a full 60 s window takes < 0.4 s total.
    """
    if len(t_w) == 0 or len(t_m) == 0:
        return None, None
    ks = np.arange(0, len(t_w), max(1, int(stride)))
    if ks[-1] != len(t_w) - 1:
        ks = np.append(ks, len(t_w) - 1)
    map_idx = np.clip(np.searchsorted(t_m, t_w[ks], side="right") - 1, 0, len(t_m) - 1)

    sdf_cache = {}
    vals = []
    for k_pos, mi in zip(ks, map_idx):
        mi_i = int(mi)
        sdf = sdf_cache.get(mi_i)
        if sdf is None:
            sdf = build_unknown_union_sdf_grid(g_m[mi_i])
            sdf_cache[mi_i] = sdf
        vals.append(eval_pose_unk_union_sdf_m(q_w[int(k_pos)], sdf))
    return round(float(vals[0]) * 1000.0, 2), round(float(min(vals)) * 1000.0, 2)


if __name__ == "__main__":
    # Quick synthetic self-test verifying unsaturated penetration depth below -45 mm!
    g = np.zeros(GRID_SHAPE, dtype=np.uint8)
    # Mark only a small corner FREE so arm penetrates deeply into UNKNOWN
    g[0:4, 0:4, 0:4] = 1
    sdf = build_unknown_union_sdf_grid(g.reshape(-1))
    d = eval_pose_unk_union_sdf_m(np.zeros(7), sdf)
    print(f"SELF_TEST deep_unknown_sdf_mm={d*1000.0:.2f}mm (must be << -45mm)")
    assert d * 1000.0 < -100.0, f"Expected unsaturated depth < -100mm, got {d*1000.0}"
    print("UNK_UNION_SDF_SELF_TEST_PASS")
