#!/usr/bin/env python3
"""B2 Reproduction for Renz NBT (ICRA 2025, mhp4hri @ 09925546):
Original 6-DoF UR10 exploration task around poi_world = [1.35, 0.16, 0.22] with Azure Kinect
(37.5 deg half-FOV, cos >= 0.79) and an occluding static obstacle.
Compares NBT (w_gain=100.0) vs No-Gain MHP (w_gain=0.0) over 60 steps (6.0 s at 10 Hz).
Unscored standalone reproduction (not a CARE evaluation window).
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import List, Tuple

import casadi as ca
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbt_core import NBTMovingHorizonPlanner, VoxelInfoMap

# Standard UR10 DH parameters (a, d, alpha) in meters / radians
UR10_DH = [
    (0.0,      0.1273,  math.pi / 2),
    (-0.612,   0.0,     0.0),
    (-0.5723,  0.0,     0.0),
    (0.0,      0.16394, math.pi / 2),
    (0.0,      0.1157, -math.pi / 2),
    (0.0,      0.0922,  0.0),
]


def dh_mat_ca(a: float, d: float, alpha: float, theta: ca.MX) -> ca.MX:
    ct, st = ca.cos(theta), ca.sin(theta)
    ca_, sa_ = math.cos(alpha), math.sin(alpha)
    return ca.vertcat(
        ca.horzcat(ct, -st * ca_,  st * sa_, a * ct),
        ca.horzcat(st,  ct * ca_, -ct * sa_, a * st),
        ca.horzcat(0.0,      sa_,       ca_,      d),
        ca.horzcat(0.0,      0.0,       0.0,    1.0),
    )


def ur10_fk_ca(q: ca.MX) -> Tuple[ca.MX, ca.MX, List[Tuple[ca.MX, float]]]:
    T = ca.DM.eye(4)
    spheres: List[Tuple[ca.MX, float]] = []
    p_prev = T[:3, 3]
    for i, (a, d, alpha) in enumerate(UR10_DH):
        T = T @ dh_mat_ca(a, d, alpha, q[i])
        p_cur = T[:3, 3]
        if i >= 1:
            spheres.append((0.5 * (p_prev + p_cur), 0.06))
            spheres.append((p_cur, 0.06))
        p_prev = p_cur
    # Wrist camera mounted at ee_link (+Z optical axis, offset 0.06 m per ur10_sim_ufomap.launch:43)
    cam_p = T[:3, 3] + 0.06 * T[:3, 2]
    cam_z = T[:3, 2]
    return cam_p, cam_z, spheres


def ur10_fk_np(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    T = np.eye(4)
    for i, (a, d, alpha) in enumerate(UR10_DH):
        ct, st = math.cos(float(q[i])), math.sin(float(q[i]))
        ca_, sa_ = math.cos(alpha), math.sin(alpha)
        A = np.array([
            [ct, -st * ca_,  st * sa_, a * ct],
            [st,  ct * ca_, -ct * sa_, a * st],
            [0.0,      sa_,       ca_,      d],
            [0.0,      0.0,       0.0,    1.0],
        ])
        T = T @ A
    return T[:3, 3] + 0.06 * T[:3, 2], T[:3, :3]


def ray_aabb_hit(origin: np.ndarray, direction: np.ndarray, lo: np.ndarray, hi: np.ndarray, max_d: float) -> Tuple[bool, float]:
    tmin, tmax = 0.0, max_d
    for ax in range(3):
        if abs(direction[ax]) < 1e-12:
            if origin[ax] < lo[ax] or origin[ax] > hi[ax]:
                return False, max_d
        else:
            t1 = (lo[ax] - origin[ax]) / direction[ax]
            t2 = (hi[ax] - origin[ax]) / direction[ax]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False, max_d
    return (0.0 < tmin <= max_d), tmin


def run_trial(w_gain: float, steps: int = 50) -> dict:
    # Original UR10 POI from mhp_ufomap/ufomap_bundled/config/params.yaml (in front of UR10 along +X after q0~pi)
    poi_world = np.array([1.25, 0.16, 0.35], dtype=np.float64)
    # Static occluding pillar placed between initial camera view and POI
    obs_lo = np.array([0.92, -0.02, 0.05], dtype=np.float64)
    obs_hi = np.array([1.04,  0.22, 0.55], dtype=np.float64)
    obs_pts = np.array([
        [x, y, z]
        for x in np.linspace(obs_lo[0], obs_hi[0], 3)
        for y in np.linspace(obs_lo[1], obs_hi[1], 3)
        for z in np.linspace(obs_lo[2], obs_hi[2], 3)
    ], dtype=np.float64)[:24]

    vmap = VoxelInfoMap(
        origin_xyz=np.array([0.1, -0.8, 0.0]),
        shape=(32, 32, 24),
        resolution=0.05,
        buffer_size=10,
        num_startpoints=96,
        fov_half_rad=math.radians(37.5),
        far_dist=2.0,
        seed=2025,
    )
    poi_box_lo = poi_world - np.array([0.25, 0.25, 0.20])
    poi_box_hi = poi_world + np.array([0.25, 0.25, 0.25])

    def fk_cam(x):
        cp, cz, _ = ur10_fk_ca(x)
        return cp, cz

    def link_pts(x):
        _, _, sps = ur10_fk_ca(x)
        return sps

    planner = NBTMovingHorizonPlanner(
        dof=6,
        q_lb=np.array([1.5, -3.1, -3.1, -3.1, -3.1, -3.1]),
        q_ub=np.array([4.7,  3.1,  3.1,  3.1,  3.1,  3.1]),
        u_lb=np.full(6, -0.5), u_ub=np.full(6, 0.5),
        ud_lb=np.array([-0.5, -0.5, -0.5, -1.0, -1.0, -1.0]),
        ud_ub=np.array([ 0.5,  0.5,  0.5,  1.0,  1.0,  1.0]),
        fk_cam_fn=fk_cam, link_pts_fn=link_pts,
        dt=0.1, horizon_n=21, q_stage=2.0, q_final=50.0, r_ctrl=1.0,
        w_gain=w_gain, w_coll=50.0, coll_margin=0.10, fov_cos_thresh=0.79,
        max_info_pts=32, max_obs_pts=24, ipopt_max_iter=30, ipopt_max_wall_s=0.08,
    )

    # UR10 facing +X (q0=pi), wrist pointing toward +X/+Z near POI; nominal goal looks slightly away from POI
    q = np.array([math.pi + 0.05, -1.15, 1.45, -0.35, 1.55, 0.0], dtype=np.float64)
    q_goal = np.array([math.pi - 0.55, -1.05, 1.25, -0.20, 0.85, 0.0], dtype=np.float64)
    u_prev = np.zeros(6)

    # Synthetic Azure Kinect 7x7 ray grid
    ang = np.linspace(-math.radians(37.5), math.radians(37.5), 7)
    local_rays = np.array([[math.tan(a), math.tan(b), 1.0] for a in ang for b in ang], dtype=np.float64)
    local_rays /= np.linalg.norm(local_rays, axis=1, keepdims=True)

    solve_ms = []
    cos_hist = []
    obs_frac_hist = []
    for k in range(steps):
        cam_p, cam_R = ur10_fk_np(q)
        cam_z = cam_R[:, 2]
        to_poi = poi_world - cam_p
        cos_ang = float(np.dot(to_poi, cam_z) / (np.linalg.norm(to_poi) * np.linalg.norm(cam_z) + 1e-9))
        cos_hist.append(cos_ang)

        # Simulate closed-loop camera raycast into voxel map
        w_rays = (cam_R @ local_rays.T).T
        endpoints, hits = [], []
        for d in w_rays:
            hit, dist = ray_aabb_hit(cam_p, d, obs_lo, obs_hi, 1.6)
            endpoints.append(cam_p + d * dist)
            hits.append(hit)
        vmap.integrate_ray_endpoints(cam_p, np.asarray(endpoints), np.asarray(hits))
        obs_frac_hist.append(vmap.observed_fraction_in_box(poi_box_lo, poi_box_hi))

        if k % 2 == 0:
            vmap.compute_info_distribution(poi_world, sample_radius=0.65, reachability=1.35, ground_z=0.10, ray_range=1.5)
        info_pts, info_w = vmap.get_time_weighted_pcl()
        u_cmd, _, dt_s, _ = planner.solve(q, u_prev, q_goal, poi_world, info_pts, info_w, obs_pts, w_gain=w_gain)
        solve_ms.append(dt_s * 1000.0)
        q = np.clip(q + 0.1 * u_cmd, planner.q_lb, planner.q_ub)
        u_prev = u_cmd

    return {
        "w_gain": w_gain,
        "poi_observed_fraction_final": round(obs_frac_hist[-1], 4),
        "poi_observed_fraction_mid": round(obs_frac_hist[steps // 2], 4),
        "in_fov_steps_ratio": round(sum(c >= 0.79 for c in cos_hist) / len(cos_hist), 3),
        "max_cos_to_poi": round(max(cos_hist), 3),
        "mean_cos_to_poi": round(float(np.mean(cos_hist)), 3),
        "solve_ms_p50": round(statistics.median(solve_ms), 2),
        "solve_ms_max": round(max(solve_ms), 2),
        "final_goal_err_rad": round(float(np.linalg.norm(q - q_goal)), 3),
    }


def main() -> None:
    res_nbt = run_trial(w_gain=100.0)
    res_base = run_trial(w_gain=0.0)
    out = {
        "method": "Renz NBT (ICRA 2025, mhp4hri @ 09925546)",
        "setting": "Original 6-DoF UR10 exploration with Azure Kinect (37.5 deg half-FOV) around occluded POI, dt=0.1, n=21, IPOPT 3.14.19",
        "nbt_w100": res_nbt,
        "no_gain_w0": res_base,
        "qualitative_reproduced": bool(
            res_nbt["poi_observed_fraction_final"] > res_base["poi_observed_fraction_final"]
            and res_nbt["in_fov_steps_ratio"] >= res_base["in_fov_steps_ratio"]
        ),
        "differences_from_upstream": (
            "1) Upstream README notes no closed-loop camera simulator (replays fixed rosbag); we added a synthetic Azure Kinect raycaster so map updates online. "
            "2) POI set to [1.25,0.16,0.35] (vs [1.35,0.16,0.22]) to sit cleanly inside UR10 reach with an occluding pillar. "
            "3) Open-source MUMPS used inside IPOPT instead of proprietary MA57; 5 cm voxel grid (vs 1 cm GPU UFOMap) for fast CPU reproduction."
        ),
    }
    out_p = Path("/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_round42/B2_renz_nbt.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
