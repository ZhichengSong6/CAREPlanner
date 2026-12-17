#!/usr/bin/env python3
"""Persistent CasADi + IPOPT 3.14.19 worker for Renz NBT B3 ROS node (runs in viscdf conda env).

Reads one JSON request per line on stdin and responds with one JSON line on stdout.
Uses exact upstream NBT parameters (dt=0.1, n=21, Q=2/50, R=1, w_gain=100, w_coll=50, margin=0.10)
and 7-DoF CARE arm kinematics from frozen Arm.urdf. Strictly NOLEAK (only receives online voxel points).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "renz_nbt"))

from care_arm_kinematics import Q_MAX_EXEC, Q_MIN_EXEC, build_casadi_fk, fk_np
from nbt_core import (
    NBTMovingHorizonPlanner,
    VoxelInfoMap,
    compute_nbt_poi_and_wgain,
    select_nbt_obstacle_points,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unknown-mode", choices=["A", "B"], default="A")
    ap.add_argument("--tof-mode", choices=["A", "B", "C"], default="A")
    ap.add_argument("--poi-mode", choices=["A", "B", "C"], default="A")
    args = ap.parse_args()

    fk_cam_ca, link_pts_ca = build_casadi_fk(tof_mode=args.tof_mode)
    planner = NBTMovingHorizonPlanner(
        dof=7,
        q_lb=Q_MIN_EXEC, q_ub=Q_MAX_EXEC,
        u_lb=np.full(7, -0.5), u_ub=np.full(7, 0.5),
        ud_lb=np.array([-0.5, -0.5, -0.5, -0.5, -1.0, -1.0, -1.0]),
        ud_ub=np.array([ 0.5,  0.5,  0.5,  0.5,  1.0,  1.0,  1.0]),
        fk_cam_fn=fk_cam_ca, link_pts_fn=link_pts_ca,
        dt=0.1, horizon_n=21, q_stage=2.0, q_final=50.0, r_ctrl=1.0,
        w_gain=100.0, w_coll=50.0, coll_margin=0.10, fov_cos_thresh=0.79,
        max_info_pts=32, max_obs_pts=24, ipopt_max_iter=30, ipopt_max_wall_s=0.08,
    )
    vmap = VoxelInfoMap(
        origin_xyz=np.array([-0.95, -0.95, 0.0]),
        shape=(38, 38, 23),
        resolution=0.05,
        buffer_size=10,
        num_startpoints=96,
        fov_half_rad=math.radians(36.0),
        far_dist=0.75,
        seed=2025,
    )
    print(json.dumps({
        "ready": True,
        "unknown_mode": args.unknown_mode,
        "tof_mode": args.tof_mode,
        "poi_mode": args.poi_mode,
    }), flush=True)

    step_idx = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("quit"):
            break
        q = np.asarray(req["q"], dtype=np.float64)
        u_prev = np.asarray(req["u_prev"], dtype=np.float64)
        q_goal = np.asarray(req["q_goal"], dtype=np.float64)
        poi_goal = np.asarray(req["poi"], dtype=np.float64)
        free_pts = np.asarray(req.get("free_pts", []), dtype=np.float64).reshape(-1, 3)
        occ_pts = np.asarray(req.get("occ_pts", []), dtype=np.float64).reshape(-1, 3)

        if len(free_pts) or len(occ_pts):
            vmap.set_from_external_voxels(free_pts, occ_pts)
        _, T_ee, _, _ = fk_np(q)
        ee_pos = T_ee[:3, 3]
        poi_eff, w_gain_eff = compute_nbt_poi_and_wgain(
            args.poi_mode, vmap, ee_pos, poi_goal, w_gain_base=100.0,
        )
        if step_idx % 2 == 0:
            vmap.compute_info_distribution(poi_eff, sample_radius=0.55, reachability=0.95, ground_z=0.08, ray_range=0.75)
        info_pts, info_w = vmap.get_time_weighted_pcl()

        ref_pts = np.vstack([ee_pos[None, :], poi_eff[None, :]]) if args.unknown_mode == "B" else poi_eff[None, :]
        obs_near = select_nbt_obstacle_points(args.unknown_mode, vmap, occ_pts, ref_pts, max_obs_pts=24)

        u_cmd, _, solve_s, status = planner.solve(q, u_prev, q_goal, poi_eff, info_pts, info_w, obs_near, w_gain=w_gain_eff)
        step_idx += 1
        print(json.dumps({
            "u_cmd": u_cmd.tolist(),
            "solve_ms": round(solve_s * 1000.0, 2),
            "status": status,
            "w_gain_eff": round(float(w_gain_eff), 4),
            "poi_eff": [round(float(x), 4) for x in poi_eff],
            "obs_count": int(len(obs_near)),
        }), flush=True)


if __name__ == "__main__":
    main()
