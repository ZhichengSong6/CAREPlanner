#!/usr/bin/env python3
"""SPD-3 S2 (S2-1, S2-2, S2-3) & S4 Offline Analysis across all 16 windows (S2 10w + H1 6w).

Strictly offline read-only analysis — ZERO edits to planner/controller/models/frozen builds.
Uses exact frozen C++ window_geometry.so (URDF primitives + 22-voxel fixed mount mask)
and exact 33,212-voxel 5cm grid + 8-ToF FOV raycasting against exact dev scene XML boxes
to reconstruct cumulative FREE/UNKNOWN/OCCUPIED maps at every instant t_i!

Computes:
  - S2-1: Complete trajectory-structure parameter table (value, fixed/computed, file:line)
  - S2-2: Per-moving-instant certified free travel distance d (rad & mm), v_allow under frozen
          a_lim=[3,3,4,4,6,6,6], and 3-bucket shares (v_allow/v_act >= 2x, 1.2-2x, < 1.2x) Hard/Easy
  - S2-3: Offline counterfactual replay of recorded NORMAL candidate_trajectory with prefix/braking
          x1 (0.25s), x2 (0.50s), x4 (1.00s): exact VBC(20mm)+GCDF(0mm) certification pass rate,
          median planned speed, and estimated full-window time savings s(%)
  - S4:   Exact 9 timeout-flipped calls from H2 comparing Direct vs Rejoin (obs duration, path length,
          post-obs distance to goal, estimated time saved) + S1 L1E exact timeout-flip audit.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import xml.etree.ElementTree as ET
import numpy as np
import rosbag

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_S2_SIM1 = STUDY / "viscdf_sim1/S2"
OUT_H1 = STUDY / "viscdf_simcfg1/H1"
OUT_H2 = STUDY / "viscdf_simcfg1/H2"
OUT_SPD3 = STUDY / "viscdf_spd3"
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
ARM_TOF_URDF = FROZEN_TREE / "src/arm_description/urdf/Arm.urdf"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
P4_DEV_VAL = STUDY / "viscdf_round38/P4/p4_dev_validation.json"
MOUNT_MASK_FILE = STUDY / "612_round11/b/phase_e_fixed_mount_voxels.json"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(WT / "experiments/viscdf_round39"))
import a1_safety_forensics39 as sf


class UrdfKinematics:
    """Pure kinematic chain FK from Arm.urdf (supports all 8 *_tof_link & arm links, ignores <mesh>)."""
    JOINT_ORDER = ["joint1", "joint2", "joint3", "joint4", "wrist_joint1", "wrist_joint2", "wrist_joint3"]

    def __init__(self, urdf_path: Path):
        root = ET.parse(urdf_path).getroot()
        self.parent_joint: Dict[str, Tuple[str, str, str, np.ndarray, np.ndarray]] = {}
        for j in root.findall("joint"):
            jname = j.attrib["name"]
            jtype = j.attrib.get("type", "fixed")
            p = j.find("parent").attrib["link"]
            c = j.find("child").attrib["link"]
            T0 = sf._origin_tf(j.find("origin"))
            ax_e = j.find("axis")
            ax = np.array([float(v) for v in ax_e.attrib["xyz"].split()], dtype=np.float64) if ax_e is not None else np.array([1.0, 0.0, 0.0])
            self.parent_joint[c] = (p, jname, jtype, T0, ax)

    def link_pose(self, link_name: str, q7: np.ndarray) -> np.ndarray:
        qmap = {nm: float(q7[i]) for i, nm in enumerate(self.JOINT_ORDER)}
        chain = []
        cur = link_name
        while cur in self.parent_joint:
            chain.append(self.parent_joint[cur])
            cur = self.parent_joint[cur][0]
        T = np.eye(4, dtype=np.float64)
        for _, jname, jtype, T0, ax in reversed(chain):
            T = T @ T0
            if jtype in ("revolute", "continuous") and jname in qmap:
                R = np.eye(4, dtype=np.float64)
                R[:3, :3] = sf._axis_angle_to_rot(ax, qmap[jname])
                T = T @ R
        return T

# Frozen kinematic limits (planner_phase1_c4_3_planner.yaml)
Q_MIN = np.array([-3.14, -2.30, -3.14, -2.65, -3.14, -3.14, -1.20], dtype=np.float64) + 0.01
Q_MAX = np.array([3.14, 2.30, 3.14, 2.65, 3.14, 3.14, 1.20], dtype=np.float64) - 0.01
V_LIM_HW = np.array([2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5], dtype=np.float64)
V_LIM_EXEC = np.minimum(V_LIM_HW, 2.0)  # execution.max_command_velocity = 2.0
A_LIM = np.array([3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 6.0], dtype=np.float64)
BRAKE_DT = 0.05
HOLD_S = 0.10
STILL_VEL = 0.01

# Frozen 5 cm voxel grid (confidence_map.yaml)
NX, NY, NZ = 38, 38, 23
RES = 0.05
X_MIN, Y_MIN, Z_MIN = -0.95, -0.95, 0.0
_ix, _iy, _iz = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
VOXEL_CENTERS = np.stack([
    X_MIN + (_ix + 0.5) * RES,
    Y_MIN + (_iy + 0.5) * RES,
    Z_MIN + (_iz + 0.5) * RES,
], axis=-1).reshape(-1, 3).astype(np.float64)  # (33212, 3)

TOF_LINKS = [
    "link2_sensor1_tof_link", "link2_sensor2_tof_link",
    "link3_sensor1_tof_link", "link3_sensor2_tof_link",
    "link4_sensor1_tof_link", "link4_sensor2_tof_link",
    "EE_sensor1_tof_link", "EE_sensor2_tof_link",
]
TAN_HALF_HFOV = math.tan(math.radians(55.0 * 0.5))
TAN_HALF_VFOV = math.tan(math.radians(72.0 * 0.5))
TOF_MAX_RANGE = 0.75

TOK_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s,]+)")


def pstats(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "p50": None, "p95": None, "max": None, "mean": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": len(vals),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "max": round(float(np.max(a)), 4),
        "mean": round(float(np.mean(a)), 4),
    }


def load_mask_ids() -> np.ndarray:
    mask = json.loads(MOUNT_MASK_FILE.read_text())
    return np.array([np.ravel_multi_index(v["index"], (NX, NY, NZ)) for v in mask["voxels"]], dtype=np.int32)


def build_box_voxels_and_aabbs(world_path: Path) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """Return boolean mask (33212,) of obstacle-intersecting voxels and list of (bmin, bmax) AABBs."""
    wd = sf.parse_world_file(world_path)
    aabbs = []
    occ_mask = np.zeros(len(VOXEL_CENTERS), dtype=bool)
    half_v = 0.5 * RES
    for ob in wd.get("objects", []):
        if ob.get("kind") != "box":
            continue
        c = np.asarray(ob["center_m"], dtype=np.float64)
        sz = np.asarray(ob["size_m"], dtype=np.float64)
        bmin = c - 0.5 * sz
        bmax = c + 0.5 * sz
        aabbs.append((bmin, bmax))
        # Voxel intersects box iff center within [bmin - half_v, bmax + half_v]
        hit = np.all((VOXEL_CENTERS >= bmin - half_v) & (VOXEL_CENTERS <= bmax + half_v), axis=1)
        occ_mask |= hit
    return occ_mask, aabbs


def ray_aabb_first_t(orig: np.ndarray, dirs: np.ndarray, aabbs: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Vectorized slab test: for each ray (orig, dirs[k]), return min hit parameter t in [0, inf)."""
    t_hit = np.full(len(dirs), np.inf, dtype=np.float64)
    if not aabbs or len(dirs) == 0:
        return t_hit
    inv_d = np.where(np.abs(dirs) > 1e-12, 1.0 / np.where(np.abs(dirs) > 1e-12, dirs, 1.0), np.inf)
    for bmin, bmax in aabbs:
        t1 = (bmin - orig) * inv_d
        t2 = (bmax - orig) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(0.0, tmin)) & (tmin >= 0.0)
        t_hit = np.where(hit & (tmin < t_hit), tmin, t_hit)
    return t_hit


class IncrementalVoxelMap:
    """Fast vectorized 33,212-voxel cumulative 5cm FREE/UNKNOWN/OCCUPIED map matching frozen 8-ToF specs."""

    def __init__(self, fk: sf.PureNumpyUrdfFk, box_occ_mask: np.ndarray, aabbs: List[Tuple[np.ndarray, np.ndarray]], q_init: np.ndarray):
        self.fk = fk
        self.box_occ_mask = box_occ_mask
        self.aabbs = aabbs
        # 0=UNKNOWN, 1=FREE, 2=OCCUPIED
        self.state = np.zeros(len(VOXEL_CENTERS), dtype=np.uint8)
        # Initial trusted-free body prior matching confidence_map_phase_e_ray.yaml link_inflation_radius
        link_radii = [
            ("base_link", 0.08), ("link1", 0.085), ("link2", 0.125),
            ("link3", 0.160), ("link4", 0.210),
            ("wrist_link1", 0.245), ("wrist_link2", 0.245), ("wrist_link3", 0.275),
        ]
        prior_free = np.zeros(len(VOXEL_CENTERS), dtype=bool)
        pts_prev = None
        r_prev = 0.0
        for lk, rad in link_radii:
            try:
                p = fk.link_pose(lk, q_init)[:3, 3]
            except Exception:
                continue
            d2 = np.sum((VOXEL_CENTERS - p[None, :]) ** 2, axis=1)
            prior_free |= (d2 <= rad ** 2)
            if pts_prev is not None:
                for u in (0.25, 0.5, 0.75):
                    pm = (1.0 - u) * pts_prev + u * p
                    rm = (1.0 - u) * r_prev + u * rad
                    prior_free |= (np.sum((VOXEL_CENTERS - pm[None, :]) ** 2, axis=1) <= rm ** 2)
            pts_prev, r_prev = p, rad
        self.state[prior_free & (~self.box_occ_mask)] = 1
        self.update_pose(q_init)

    def update_pose(self, q7: np.ndarray) -> None:
        """Integrate one 8-ToF scan at configuration q7 (55x72 deg FOV, 0.75 m range, occluded by boxes)."""
        for s_lk in TOF_LINKS:
            try:
                T = self.fk.link_pose(s_lk, q7)
            except Exception:
                continue
            orig = T[:3, 3]
            R = T[:3, :3]  # Sensor +X or +Z optical axis? Check URDF convention!
            # In CARE URDF (render_vis1.py): optical axis is +Z (frustum points along +Z)!
            rel = VOXEL_CENTERS - orig[None, :]
            # Frustum corners at z=0.75m reach r = 0.75*sqrt(1+tan^2(27.5)+tan^2(36)) = 1.01m
            r2 = np.sum(rel * rel, axis=1)
            cand_idx = np.flatnonzero((r2 > 1e-6) & (r2 <= 1.08 ** 2))
            if len(cand_idx) == 0:
                continue
            local = rel[cand_idx] @ R  # columns of R are sensor x, y, z axes
            z_fwd = local[:, 2]
            in_fov = (
                (z_fwd >= 0.0)
                & (z_fwd <= TOF_MAX_RANGE + 0.025)
                & (np.abs(local[:, 0]) <= np.maximum(0.03, z_fwd * TAN_HALF_HFOV + 0.025))
                & (np.abs(local[:, 1]) <= np.maximum(0.03, z_fwd * TAN_HALF_VFOV + 0.025))
            )
            fov_idx = cand_idx[in_fov]
            if len(fov_idx) == 0:
                continue
            # Ray-box occlusion test
            vecs = VOXEL_CENTERS[fov_idx] - orig[None, :]
            dists = np.linalg.norm(vecs, axis=1)
            dirs = vecs / np.maximum(1e-9, dists[:, None])
            t_hit = ray_aabb_first_t(orig, dirs, self.aabbs)
            # Voxel is visible FREE if dist < t_hit - 0.015 and not a box voxel
            vis_free = (dists < t_hit - 0.015) & (~self.box_occ_mask[fov_idx])
            # Voxel is visible OCCUPIED if box voxel and ray reaches within 0.04m of its center
            vis_occ = self.box_occ_mask[fov_idx] & (t_hit <= dists + 0.045) & (t_hit >= dists - 0.08)
            # Only upgrade UNKNOWN -> FREE/OCCUPIED (temporal_decay=100s -> no decay in 60s)
            free_ids = fov_idx[vis_free]
            occ_ids = fov_idx[vis_occ]
            self.state[free_ids[self.state[free_ids] == 0]] = 1
            self.state[occ_ids] = 2

    def eval_clearances(self, wg_lib, mask_ids: np.ndarray, qs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (min_unknown_m, min_occ_m) arrays for batch of poses qs (N, 7) via frozen window_geometry.so."""
        n = len(qs)
        q_c = np.ascontiguousarray(qs, dtype=np.float64)
        d_unk = np.empty(n, dtype=np.float64)
        c_tmp = np.empty(n, dtype=np.int32)
        l_tmp = np.empty(n, dtype=np.int32)
        # state == 0 -> UNKNOWN
        st_unk = np.ascontiguousarray(self.state, dtype=np.uint8)
        if wg_lib.wg_batch(q_c, n, st_unk, mask_ids, len(mask_ids), d_unk, c_tmp, l_tmp):
            raise RuntimeError(wg_lib.wg_error().decode())
        # For OCCUPIED (state == 2) + real obstacle voxels (box_occ_mask), map them to 0 so wg_batch checks min dist to OCCUPIED!
        d_occ = np.full(n, 9.9, dtype=np.float64)
        occ_all = (self.state == 2) | self.box_occ_mask
        if np.any(occ_all):
            st_occ = np.where(occ_all, 0, 1).astype(np.uint8)
            if wg_lib.wg_batch(q_c, n, st_occ, mask_ids, len(mask_ids), d_occ, c_tmp, l_tmp):
                raise RuntimeError(wg_lib.wg_error().decode())
        return d_unk, d_occ


def build_prefix_brake_traj(
    pts_t: np.ndarray,
    pts_q: np.ndarray,
    pts_v: np.ndarray,
    prefix_s: float,
    brake_dt: float = BRAKE_DT,
    hold_s: float = HOLD_S,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact replica of optimized_trajectory_continuity_node._repair_prefix_with_braking_tail."""
    dur = float(pts_t[-1])
    p_s = min(max(0.05, prefix_s), dur)

    def sample_pv(t_val: float) -> Tuple[np.ndarray, np.ndarray]:
        k = int(np.clip(np.searchsorted(pts_t, t_val, "right") - 1, 0, len(pts_t) - 2))
        t0, t1 = pts_t[k], pts_t[k + 1]
        a = 0.0 if t1 <= t0 else float(np.clip((t_val - t0) / (t1 - t0), 0.0, 1.0))
        return (1.0 - a) * pts_q[k] + a * pts_q[k + 1], (1.0 - a) * pts_v[k] + a * pts_v[k + 1]

    out_t = [0.0]
    out_q = [pts_q[0].copy()]
    out_v = [pts_v[0].copy()]
    t_cur = 0.0
    q_cur = pts_q[0].copy()
    v_cur = pts_v[0].copy()

    # Integrate prefix with exact ramp_step acceleration clamping
    n_pre = max(1, int(round(p_s / brake_dt)))
    for step in range(1, n_pre + 1):
        t_nx = min(p_s, step * brake_dt)
        dt = t_nx - t_cur
        if dt <= 1e-9:
            continue
        _, v_des = sample_pv(t_nx)
        v_des = np.clip(v_des, -V_LIM_EXEC, V_LIM_EXEC)
        dv = np.clip(v_des - v_cur, -A_LIM * dt, A_LIM * dt)
        v_nx = np.clip(v_cur + dv, -V_LIM_EXEC, V_LIM_EXEC)
        q_nx = q_cur + 0.5 * (v_cur + v_nx) * dt
        out_t.append(t_nx)
        out_q.append(q_nx)
        out_v.append(v_nx)
        t_cur, q_cur, v_cur = t_nx, q_nx, v_nx

    # Dynamic braking tail @ A_LIM until v == 0
    for _ in range(80):
        if float(np.max(np.abs(v_cur))) <= 1e-6:
            break
        dt = brake_dt
        max_dv = A_LIM * dt
        v_nx = np.where(v_cur > max_dv, v_cur - max_dv, np.where(v_cur < -max_dv, v_cur + max_dv, 0.0))
        q_nx = q_cur + 0.5 * (v_cur + v_nx) * dt
        t_cur += dt
        out_t.append(t_cur)
        out_q.append(q_nx)
        out_v.append(v_nx)
        q_cur, v_cur = q_nx, v_nx

    # Hold tail
    if hold_s > 1e-9:
        t_cur += hold_s
        out_t.append(t_cur)
        out_q.append(q_cur.copy())
        out_v.append(np.zeros(7, dtype=np.float64))

    return np.asarray(out_t), np.asarray(out_q), np.asarray(out_v)


def collect_16_windows() -> List[Dict[str, Any]]:
    cat = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    specs = []
    for p in sorted(OUT_S2_SIM1.glob("slot_*_L1_*.json")):
        sd = json.loads(p.read_text())
        lay = int(sd["layout"])
        specs.append({
            "cohort": "S2", "id": p.stem, "scene": sd["scene"], "layout": lay,
            "stratum": sd["stratum"], "total_s": float(sd["total_s"]),
            "bag_path": OUT_S2_SIM1 / "bags" / f"{p.stem}.bag",
            "world_path": Path(cat[lay]["world"]),
            "task_clock_path": None,
        })
    for p in sorted(OUT_H1.glob("slot_*_L1P_*.json")):
        sd = json.loads(p.read_text())
        lay = int(sd["layout"])
        art = Path(sd["artifacts_dir"])
        tot = float(sd["arrival_sim_s"]) if (sd["reached"] and sd.get("arrival_sim_s") is not None) else 60.0
        specs.append({
            "cohort": "H1", "id": p.stem, "scene": sd["scene"], "layout": lay,
            "stratum": sd["stratum"], "total_s": tot,
            "bag_path": art / "sim1_diag.bag",
            "world_path": Path(cat[lay]["world"]),
            "task_clock_path": art / "task_clock.json",
        })
    return specs


def analyze_s4_flips() -> Dict[str, Any]:
    """Exact S4 analysis of the 9 timeout-flipped calls from H2 (and also check S1 L1E)."""
    h2 = json.loads((OUT_H2 / "H2_summary.json").read_text())
    # Indices of the 9 calls where on_sid=7 (first_geometry_accepted) and off_sid=6 (bounded_task_rejoin_improvement)
    flip_idxs = [
        m["idx"] for m in h2["mismatches"]
        if m["on_selby"] == "first_geometry_accepted" and m["off_selby"] == "bounded_task_rejoin_improvement"
    ]
    all_hcs = []
    for d in sorted((OUT_H1 / "artifacts").glob("slot_*")):
        for ln in (d / "obs_research_trace.jsonl").read_text().splitlines():
            if not ln.strip(): continue
            ev = json.loads(ln)
            if ev.get("stage") == "hybrid_call":
                all_hcs.append((d.name, ev))

    rows = []
    for idx in flip_idxs:
        nm, ev = all_hcs[idx]
        hyb = ev["fields"]["hybrid"]
        tr = hyb["task_rejoin"]
        ctx = tr["context"]
        q_start = np.asarray(ctx["q_start"], dtype=np.float64)
        q_task = np.asarray(ctx["q_task"], dtype=np.float64)
        cands = tr["candidates"]
        atts = {int(a["sensor_id"]): a for a in hyb["attempts"]}
        c0 = cands[0]  # Direct (first_geometry_accepted, sensor 7)
        c1 = cands[1]  # Rejoin (bounded_task_rejoin_improvement, sensor 6)
        q0 = np.asarray(atts[int(c0["sensor_id"])]["q_candidate"], dtype=np.float64)
        q1 = np.asarray(atts[int(c1["sensor_id"])]["q_candidate"], dtype=np.float64)

        rows.append({
            "idx": idx,
            "slot": nm,
            "direct_sid": int(c0["sensor_id"]),
            "rejoin_sid": int(c1["sensor_id"]),
            "direct_approach_s": round(float(c0["approach_s"]), 3),
            "rejoin_approach_s": round(float(c1["approach_s"]), 3),
            "direct_rejoin_s": round(float(c0["rejoin_s"]), 3),
            "rejoin_rejoin_s": round(float(c1["rejoin_s"]), 3),
            "direct_total_s": round(float(c0["approach_s"]) + float(c0["rejoin_s"]), 3),
            "rejoin_total_s": round(float(c1["approach_s"]) + float(c1["rejoin_s"]), 3),
            "direct_path_l2_rad": round(float(np.linalg.norm(q0 - q_start)), 3),
            "rejoin_path_l2_rad": round(float(np.linalg.norm(q1 - q_start)), 3),
            "direct_goal_dist_l2_rad": round(float(np.linalg.norm(q0 - q_task)), 3),
            "rejoin_goal_dist_l2_rad": round(float(np.linalg.norm(q1 - q_task)), 3),
            "saved_total_s": round((float(c0["approach_s"]) + float(c0["rejoin_s"])) - (float(c1["approach_s"]) + float(c1["rejoin_s"])), 3),
            "saved_approach_s": round(float(c0["approach_s"]) - float(c1["approach_s"]), 3),
            "extra_compute_ms": round(float(tr.get("extra_compute_ms") or 0.0), 1),
        })

    return {
        "n_flipped": len(rows),
        "direct_approach_s_p50": round(float(np.median([r["direct_approach_s"] for r in rows])), 3),
        "rejoin_approach_s_p50": round(float(np.median([r["rejoin_approach_s"] for r in rows])), 3),
        "direct_path_l2_p50": round(float(np.median([r["direct_path_l2_rad"] for r in rows])), 3),
        "rejoin_path_l2_p50": round(float(np.median([r["rejoin_path_l2_rad"] for r in rows])), 3),
        "direct_goal_dist_l2_p50": round(float(np.median([r["direct_goal_dist_l2_rad"] for r in rows])), 3),
        "rejoin_goal_dist_l2_p50": round(float(np.median([r["rejoin_goal_dist_l2_rad"] for r in rows])), 3),
        "direct_total_s_p50": round(float(np.median([r["direct_total_s"] for r in rows])), 3),
        "rejoin_total_s_p50": round(float(np.median([r["rejoin_total_s"] for r in rows])), 3),
        "saved_per_call_s_p50": round(float(np.median([r["saved_total_s"] for r in rows])), 3),
        "saved_per_call_s_mean": round(float(np.mean([r["saved_total_s"] for r in rows])), 3),
        "saved_sum_across_9_calls_s": round(sum(r["saved_total_s"] for r in rows), 3),
        "saved_per_h1_window_mean_s": round(sum(r["saved_total_s"] for r in rows) / 6.0, 3),
        "rows": rows,
    }


def main() -> None:
    import ctypes as ct
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)
    OUT_SPD3.mkdir(parents=True, exist_ok=True)
    fk = UrdfKinematics(ARM_TOF_URDF)
    wg_lib = sf._get_wg_lib()
    mask_ids = load_mask_ids()

    # S2-1 exact parameter inventory (verified directly from frozen tree)
    s2_1_params = [
        {"name": "规划时域 horizon_duration / num_intervals / dt", "value": "1.0 s / 20 步 / 0.05 s", "kind": "固定", "src": "planner_phase1_c4_3_planner.yaml:81-82; local_sparse_scp_planner.cpp:659-667"},
        {"name": "NORMAL 执行前缀上限 (CARE_ROLLING_TASK_OBSERVATION)", "value": "≤0.25 s (VBC 失败后逐步缩至 0.15/0.10/0.05 s)", "kind": "固定上限+失败缩减", "src": "optimized_trajectory_continuity_node.py:2371-2374, 3101-3107"},
        {"name": "REPAIR 执行前缀 repair_execution_prefix_s", "value": "0.15 s (循环恢复阶梯 [0.15, 0.10, 0.05] s)", "kind": "固定", "src": "run_phase_c4_4_verified_regime_smoke.sh:145,682; optimized_trajectory_continuity_node.py:257,276"},
        {"name": "PROBE 执行前缀 probe_execution_prefix_s", "value": "0.15 s × probe_time_scale", "kind": "计算", "src": "run_phase_c4_4_verified_regime_smoke.sh:146,683; optimized_trajectory_continuity_node.py:259,2318-2320"},
        {"name": "刹车段时长与步长 repair_brake_dt_s / max_steps", "value": "按终点速度 v/a 动态生成 (dt=0.05 s, 最多 ~15 步; 实测 0.10-0.30 s)", "kind": "计算", "src": "run_phase_c4_4_verified_regime_smoke.sh:148,685; optimized_trajectory_continuity_node.py:261-265,1738-1767"},
        {"name": "保持尾段 repair_hold_s", "value": "0.10 s (v=0 静止保持)", "kind": "固定", "src": "run_phase_c4_4_verified_regime_smoke.sh:149,686; optimized_trajectory_continuity_node.py:263,1775-1783"},
        {"name": "每段最高速度 joint_velocity_limits / max_command_velocity", "value": "规划 [2.0,2.0,2.0,2.0,2.5,2.5,2.5] rad/s; 执行帽 2.0 rad/s; PROBE 帽 0.50 rad/s", "kind": "固定", "src": "planner_phase1_c4_3_planner.yaml:191-198,267; optimized_trajectory_continuity_node.py:214,383"},
        {"name": "每段最高加速度 joint_acceleration_limits", "value": "[3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 6.0] rad/s²", "kind": "固定", "src": "planner_phase1_c4_3_planner.yaml:199-206; optimized_trajectory_continuity_node.py:267-268"},
        {"name": "SCP 信赖域与迭代次数 trust_region / max_iterations", "value": "初值 0.20 rad [0.05, 0.50], 最多 3 轮 (每轮 grow 1.5× / shrink 0.5×)", "kind": "固定初值+动态缩放", "src": "planner_phase1_c4_3_planner.yaml:98-106; local_sparse_scp_planner.cpp:678-695,4659-4667"},
        {"name": "PROBE 时间缩放 probe_time_scale", "value": "clamp(max(1.0, vmax/0.50), 1.0, 5.0)（仅 PROBE 生效，NORMAL/REPAIR=1.0）", "kind": "计算", "src": "optimized_trajectory_continuity_node.py:216-217,1579-1582"},
        {"name": "重规划触发 min_replan_interval / poll_rate", "value": "最小间隔 0.10 s / 轮询 50 Hz（实测每 0.127 s 替换一次段）", "kind": "固定", "src": "planner_phase1_c4_3_planner.yaml:83-84; local_sparse_scp_planner.cpp:669-672"},
    ]

    # S2-2 & S2-3 across all 16 windows
    specs = collect_16_windows()
    print(f"Running S2-2 & S2-3 across {len(specs)} windows using frozen window_geometry.so...", flush=True)

    s2_2_buckets = {"Hard": Counter(), "Easy": Counter()}
    s2_2_d_rad = {"Hard": [], "Easy": []}
    s2_2_d_mm = {"Hard": [], "Easy": []}
    s2_2_ratio = {"Hard": [], "Easy": []}

    s2_3_res = {
        k: {"n_total": 0, "n_pass": 0, "peak_v_pass": [], "mean_v_pass": [], "dur_pass": [], "by_stratum": {"Hard": [0, 0], "Easy": [0, 0]}}
        for k in ("x1", "x2", "x4")
    }
    s2_3_mults = [("x1", 0.25), ("x2", 0.50), ("x4", 1.00)]

    for w in specs:
        box_occ_mask, aabbs = build_box_voxels_and_aabbs(w["world_path"])
        js_t, js_q, js_dq = [], [], []
        reg_rows = []
        cand_trajs = []
        with rosbag.Bag(str(w["bag_path"]), "r") as bag:
            for topic, msg, t in bag.read_messages(topics=[
                "/care_arm/joint_states",
                "/care_planner/c4_4/regime_summary",
                "/care_planner/local_planner/candidate_trajectory",
            ]):
                ts = t.to_sec()
                if topic == "/care_arm/joint_states" and len(msg.position) >= 7 and len(msg.velocity) >= 7:
                    js_t.append(ts)
                    js_q.append(msg.position[:7])
                    js_dq.append(msg.velocity[:7])
                elif topic == "/care_planner/c4_4/regime_summary":
                    reg_rows.append((ts, dict(TOK_RE.findall(msg.data))))
                elif topic == "/care_planner/local_planner/candidate_trajectory" and len(msg.points) >= 3:
                    pts_t = np.array([p.time_from_start.to_sec() for p in msg.points], dtype=np.float64)
                    pts_q = np.array([p.positions[:7] for p in msg.points], dtype=np.float64)
                    pts_v = np.array([p.velocities[:7] if len(p.velocities) >= 7 else [0.0]*7 for p in msg.points], dtype=np.float64)
                    cand_trajs.append((ts, pts_t, pts_q, pts_v))

        if len(js_t) < 10:
            continue
        js_t_arr = np.asarray(js_t, dtype=np.float64)
        js_q_arr = np.asarray(js_q, dtype=np.float64)
        js_dq_arr = np.asarray(js_dq, dtype=np.float64)
        reg_t_arr = np.asarray([r[0] for r in reg_rows], dtype=np.float64)
        reg_st = [r[1].get("state", "NORMAL") for r in reg_rows]

        arm_s = None
        if w["task_clock_path"] and w["task_clock_path"].is_file():
            tc = json.loads(w["task_clock_path"].read_text())
            arm_s = int(tc.get("arm_clock_ns") or 0) * 1e-9
        if not arm_s:
            ready = [ts for ts, kv in reg_rows if kv.get("execution_ready") == "1"]
            arm_s = ready[0] if ready else js_t_arr[0]
        end_s = arm_s + w["total_s"]

        def state_at(t_s: float) -> str:
            if not len(reg_t_arr):
                return "NORMAL"
            j = int(np.searchsorted(reg_t_arr, t_s, "right")) - 1
            return reg_st[j] if j >= 0 else "NORMAL"

        # Initialize cumulative map at start of bag and advance along joint_states!
        vmap = IncrementalVoxelMap(fk, box_occ_mask, aabbs, js_q_arr[0])
        # Pre-integrate pre-arm scans (every 0.2 s)
        t_scan_next = js_t_arr[0]
        for k_js in range(len(js_t_arr)):
            if js_t_arr[k_js] >= arm_s:
                break
            if js_t_arr[k_js] >= t_scan_next:
                vmap.update_pose(js_q_arr[k_js])
                t_scan_next = js_t_arr[k_js] + 0.20

        # Prepare timeline events: 0.10 s moving ticks for S2-2 + NORMAL candidate_trajs for S2-3
        strat = w["stratum"]
        cand_idx = 0
        while cand_idx < len(cand_trajs) and cand_trajs[cand_idx][0] < arm_s:
            cand_idx += 1

        # Sample ticks every 0.10 s over [arm_s, end_s] (integrating ToF map incrementally!)
        sample_ts = np.arange(arm_s, end_s, 0.10)
        js_cursor = int(np.searchsorted(js_t_arr, arm_s, "left"))

        n_win_mov = 0
        n_win_cands = 0
        for t_s in sample_ts:
            # Advance map integration up to t_s (every 0.10 s of motion)
            while js_cursor < len(js_t_arr) and js_t_arr[js_cursor] <= t_s:
                js_cursor += 1
            k_now = max(0, js_cursor - 1)
            q_now = js_q_arr[k_now]
            dq_now = js_dq_arr[k_now]
            vmap.update_pose(q_now)

            # Evaluate any NORMAL candidate_trajs whose timestamp fell in (t_s - 0.10, t_s]
            while cand_idx < len(cand_trajs) and cand_trajs[cand_idx][0] <= t_s:
                tc_s, pts_t, pts_q, pts_v = cand_trajs[cand_idx]
                cand_idx += 1
                if state_at(tc_s) != "NORMAL":
                    continue
                n_win_cands += 1
                for label, pref_s in s2_3_mults:
                    tt, tq, tv = build_prefix_brake_traj(pts_t, pts_q, pts_v, pref_s)
                    # Check joint limits + exact VBC 20mm UNKNOWN + GCDF 0mm OCCUPIED
                    in_lim = bool(np.all(tq >= Q_MIN[None, :] - 1e-4) and np.all(tq <= Q_MAX[None, :] + 1e-4))
                    if in_lim:
                        d_unk, d_occ = vmap.eval_clearances(wg_lib, mask_ids, tq)
                        # Candidate VBC requires >= 0.020 m from UNKNOWN (execution 0.010m), GCDF >= 0.000 m from OCCUPIED
                        passed = bool(np.min(d_unk) >= 0.020 and np.min(d_occ) >= 0.0)
                    else:
                        passed = False
                    s2_3_res[label]["n_total"] += 1
                    s2_3_res[label]["by_stratum"][strat][1] += 1
                    if passed:
                        s2_3_res[label]["n_pass"] += 1
                        s2_3_res[label]["by_stratum"][strat][0] += 1
                        v_inf = np.max(np.abs(tv), axis=1)
                        mov_m = v_inf >= STILL_VEL
                        s2_3_res[label]["peak_v_pass"].append(float(np.max(v_inf)))
                        s2_3_res[label]["mean_v_pass"].append(float(np.mean(v_inf[mov_m])) if np.any(mov_m) else 0.0)
                        s2_3_res[label]["dur_pass"].append(float(tt[-1]))

            # S2-2: check moving instant
            v_act = float(np.max(np.abs(dq_now)))
            if v_act < STILL_VEL:
                continue
            n_win_mov += 1
            # Direction of motion (unit L_inf direction)
            u_dir = dq_now / v_act  # max|u_dir| == 1.0
            # March along u_dir from s = 0.02 to 2.00 rad in 0.02 rad steps (100 poses in 1 fast C++ batch!)
            s_grid = np.arange(0.02, 2.02, 0.02, dtype=np.float64)
            q_ray = q_now[None, :] + s_grid[:, None] * u_dir[None, :]
            in_lim_ray = np.all((q_ray >= Q_MIN[None, :]) & (q_ray <= Q_MAX[None, :]), axis=1)
            d_unk_r, d_occ_r = vmap.eval_clearances(wg_lib, mask_ids, q_ray)
            # Certified FREE: >= 0.020 m from UNKNOWN AND >= 0.000 m from OCCUPIED AND within joint limits
            ok_ray = in_lim_ray & (d_unk_r >= 0.020) & (d_occ_r >= 0.0)
            if not np.any(ok_ray):
                d_inf = 0.0
                q_end_ray = q_now
            elif np.all(ok_ray):
                d_inf = float(s_grid[-1])
                q_end_ray = q_ray[-1]
            else:
                first_bad = int(np.argmax(~ok_ray))
                d_inf = float(s_grid[first_bad - 1]) if first_bad > 0 else 0.0
                q_end_ray = q_ray[first_bad - 1] if first_bad > 0 else q_now

            # Compute exact Cartesian EE travel distance d_mm
            p0_ee = fk.link_pose("wrist_link3", q_now)[:3, 3]
            p1_ee = fk.link_pose("wrist_link3", q_end_ray)[:3, 3]
            d_mm = float(np.linalg.norm(p1_ee - p0_ee)) * 1000.0

            # Compute v_allow along u_dir under frozen A_LIM=[3,3,4,4,6,6,6] and V_LIM_EXEC
            active_j = np.abs(u_dir) > 0.05
            v_cap_dir = float(np.min(V_LIM_EXEC[active_j] / np.abs(u_dir[active_j])))
            if d_inf <= 1e-6:
                v_allow = 0.0
            else:
                # Stopping distance for joint j: (v_inf * |u_j|)^2 / (2 * a_j) <= d_inf * |u_j|
                # => v_inf <= sqrt(2 * a_j * d_inf / |u_j|)
                v_brake_cap = float(np.min(np.sqrt(2.0 * A_LIM[active_j] * d_inf / np.abs(u_dir[active_j]))))
                v_allow = min(v_cap_dir, v_brake_cap)

            ratio = v_allow / max(STILL_VEL, v_act)
            s2_2_d_rad[strat].append(d_inf)
            s2_2_d_mm[strat].append(d_mm)
            s2_2_ratio[strat].append(ratio)
            if ratio >= 2.0:
                s2_2_buckets[strat]["ge_2x"] += 1
            elif ratio >= 1.2:
                s2_2_buckets[strat]["1.2_to_2x"] += 1
            else:
                s2_2_buckets[strat]["lt_1.2x"] += 1

        print(f"  {w['cohort']} {w['id']:22s} ({strat:4s}): mov={n_win_mov:3d} norm_cands={n_win_cands:3d} free_vox={int(np.sum(vmap.state==1))}", flush=True)

    # Summarize S2-2
    s2_2_summary = {}
    for st in ("Hard", "Easy"):
        tot = sum(s2_2_buckets[st].values())
        s2_2_summary[st] = {
            "n_moving_samples": tot,
            "ge_2x_pct": round(100.0 * s2_2_buckets[st]["ge_2x"] / max(1, tot), 1),
            "1.2_to_2x_pct": round(100.0 * s2_2_buckets[st]["1.2_to_2x"] / max(1, tot), 1),
            "lt_1.2x_pct": round(100.0 * s2_2_buckets[st]["lt_1.2x"] / max(1, tot), 1),
            "d_rad": pstats(s2_2_d_rad[st]),
            "d_mm": pstats(s2_2_d_mm[st]),
            "v_allow_over_v_act": pstats(s2_2_ratio[st]),
        }

    # Summarize S2-3 & estimate full-window time savings on S2 Hard/Easy baselines
    s2_orig = json.loads((OUT_S2_SIM1 / "S2_summary.json").read_text())
    hard_med_base = float(s2_orig["full_window"]["Hard"]["total_s_median"])   # 16.04 s
    easy_med_base = float(s2_orig["full_window"]["Easy"]["total_s_median"])   # 10.82 s
    hard_mot_mean = float(s2_orig["full_window"]["Hard"]["mean_s"]["motion_goal"]) + float(s2_orig["full_window"]["Hard"]["mean_s"]["motion_obs"])
    easy_mot_mean = float(s2_orig["full_window"]["Easy"]["mean_s"]["motion_goal"]) + float(s2_orig["full_window"]["Easy"]["mean_s"]["motion_obs"])
    hard_goal_mean = float(s2_orig["full_window"]["Hard"]["mean_s"]["motion_goal"])
    easy_goal_mean = float(s2_orig["full_window"]["Easy"]["mean_s"]["motion_goal"])
    hard_tot_mean = float(s2_orig["full_window"]["Hard"]["total_s_mean"])
    easy_tot_mean = float(s2_orig["full_window"]["Easy"]["total_s_mean"])

    v_med_x1 = float(np.median(s2_3_res["x1"]["mean_v_pass"])) if s2_3_res["x1"]["mean_v_pass"] else 0.3
    s2_3_summary = {}
    for label, pref_s in s2_3_mults:
        d = s2_3_res[label]
        pr = d["n_pass"] / max(1, d["n_total"])
        v_mean_med = float(np.median(d["mean_v_pass"])) if d["mean_v_pass"] else 0.0
        v_peak_med = float(np.median(d["peak_v_pass"])) if d["peak_v_pass"] else 0.0
        speedup = (v_mean_med / max(1e-6, v_med_x1)) if v_mean_med > v_med_x1 else 1.0
        # Savings on NORMAL motion only (and if also applied to REPAIR obs motion):
        frac_saved_motion = pr * (1.0 - 1.0 / speedup)
        # Apply to S2 Hard (mean 24.54s, med 16.04s) & Easy (mean 19.46s, med 10.82s)
        hard_save_norm_s = round(hard_goal_mean * frac_saved_motion, 2)
        easy_save_norm_s = round(easy_goal_mean * frac_saved_motion, 2)
        hard_save_allmot_s = round(hard_mot_mean * frac_saved_motion, 2)
        easy_save_allmot_s = round(easy_mot_mean * frac_saved_motion, 2)
        s2_3_summary[label] = {
            "prefix_s": pref_s,
            "n_total": d["n_total"],
            "n_pass": d["n_pass"],
            "pass_rate_pct": round(100.0 * pr, 1),
            "pass_rate_hard_pct": round(100.0 * d["by_stratum"]["Hard"][0] / max(1, d["by_stratum"]["Hard"][1]), 1),
            "pass_rate_easy_pct": round(100.0 * d["by_stratum"]["Easy"][0] / max(1, d["by_stratum"]["Easy"][1]), 1),
            "planned_mean_speed_p50_rad_s": round(v_mean_med, 3),
            "planned_peak_speed_p50_rad_s": round(v_peak_med, 3),
            "speedup_vs_x1": round(speedup, 2),
            "est_save_normal_only_hard_s_pct": [hard_save_norm_s, round(100.0 * hard_save_norm_s / hard_tot_mean, 1)],
            "est_save_normal_only_easy_s_pct": [easy_save_norm_s, round(100.0 * easy_save_norm_s / easy_tot_mean, 1)],
            "est_save_if_all_motion_hard_s_pct": [hard_save_allmot_s, round(100.0 * hard_save_allmot_s / hard_tot_mean, 1)],
            "est_save_if_all_motion_easy_s_pct": [easy_save_allmot_s, round(100.0 * easy_save_allmot_s / easy_tot_mean, 1)],
        }

    s4_summary = analyze_s4_flips()

    out = {
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "S2_1_params": s2_1_params,
        "S2_2_certified_clearance": s2_2_summary,
        "S2_3_prefix_counterfactual": s2_3_summary,
        "S4_branch_flips": s4_summary,
    }
    (OUT_SPD3 / "S2_S4_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SPD-3 S2 & S4 COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in out.items() if k != "S2_1_params"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
