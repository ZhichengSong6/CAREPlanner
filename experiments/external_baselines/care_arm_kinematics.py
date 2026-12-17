#!/usr/bin/env python3
"""Exact 7-DoF CARE arm kinematics parsed from frozen Arm.urdf (read-only).

Supports both NumPy (for Borelli 2024 whole-body Jacobians/capsules) and CasADi
symbolic expressions (for Renz NBT IPOPT 3.14.19 OCP).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple

import numpy as np

FROZEN_URDF = Path(
    "/home/zhicheng/Project/CAREPlanner/.runtime_tmp/viscdf_round38/F3a_prime/tree/src/arm_description/urdf/Arm.urdf"
)
JOINT_NAMES = [
    "joint1", "joint2", "joint3", "joint4",
    "wrist_joint1", "wrist_joint2", "wrist_joint3",
]
# Native execution limits: [urdf_lo + 0.010, urdf_hi - 0.010]
Q_MIN_EXEC = np.array([-3.13, -2.29, -3.13, -2.64, -3.13, -3.13, -1.19], dtype=np.float64)
Q_MAX_EXEC = np.array([ 3.13,  2.29,  3.13,  2.64,  3.13,  3.13,  1.19], dtype=np.float64)
LINK_RADII = [0.055, 0.050, 0.048, 0.045, 0.042, 0.040, 0.038]


def _rpy_matrix_np(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _fixed_tf_np(xyz: List[float], rpy: List[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _rpy_matrix_np(rpy[0], rpy[1], rpy[2])
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def _parse_chain(urdf_path: Path = FROZEN_URDF):
    root = ET.parse(urdf_path).getroot()
    joints_by_name = {}
    joints_by_child = {}
    for j in root.findall("joint"):
        nm = j.attrib["name"]
        o = j.find("origin")
        xyz = [float(v) for v in (o.attrib.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.attrib.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        ax = j.find("axis")
        axis = [float(v) for v in (ax.attrib.get("xyz", "0 0 1") if ax is not None else "0 0 1").split()]
        info = {"name": nm, "parent": j.find("parent").attrib["link"], "child": j.find("child").attrib["link"],
                "xyz": xyz, "rpy": rpy, "axis": axis, "T0": _fixed_tf_np(xyz, rpy)}
        joints_by_name[nm] = info
        joints_by_child[info["child"]] = info

    rev_chain = [joints_by_name[jn] for jn in JOINT_NAMES]
    T_ee_rel = joints_by_child["EE_link"]["T0"]
    # Chain wrist_link3 -> EE_sensor2_link -> EE_sensor2_tof_link (single EE ToF default A)
    T_cam_rel = joints_by_child["EE_sensor2_link"]["T0"] @ joints_by_child["EE_sensor2_tof_link"]["T0"]
    # All 8 link-mounted ToF sensors: (rev_joint_idx_0based, T_rel_from_that_joint_frame)
    # link2 -> joint idx 1, link3 -> joint idx 2, link4 -> joint idx 3, wrist_link3 -> joint idx 6
    tof_specs = [
        (1, "link2_sensor1_link", "link2_sensor1_tof_link"),
        (1, "link2_sensor2_link", "link2_sensor2_tof_link"),
        (2, "link3_sensor1_link", "link3_sensor1_tof_link"),
        (2, "link3_sensor2_link", "link3_sensor2_tof_link"),
        (3, "link4_sensor1_link", "link4_sensor1_tof_link"),
        (3, "link4_sensor2_link", "link4_sensor2_tof_link"),
        (6, "EE_sensor1_link", "EE_sensor1_tof_link"),
        (6, "EE_sensor2_link", "EE_sensor2_tof_link"),
    ]
    all_8_tof_rel = [
        (j_idx, joints_by_child[s_lnk]["T0"] @ joints_by_child[tof_lnk]["T0"])
        for j_idx, s_lnk, tof_lnk in tof_specs
    ]
    return rev_chain, T_ee_rel, T_cam_rel, all_8_tof_rel


_REV_CHAIN, _T_EE_REL, _T_CAM_REL, _ALL_8_TOF_REL = _parse_chain()


def fk_np(q: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, List[Tuple[int, np.ndarray, np.ndarray, float]]]:
    """Return (joint_frames[0..7], T_ee, T_cam_s7, link_capsules[0..6]) in base_link frame."""
    q = np.asarray(q, dtype=np.float64).reshape(7)
    T = np.eye(4, dtype=np.float64)
    frames = [T.copy()]
    capsules = []
    for i, jinfo in enumerate(_REV_CHAIN):
        T_pre = T @ jinfo["T0"]
        c, s = math.cos(float(q[i])), math.sin(float(q[i]))
        Rz = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        T_next = T_pre @ Rz
        if i > 0:
            capsules.append((i - 1, T[:3, 3].copy(), T_next[:3, 3].copy(), LINK_RADII[i - 1]))
        T = T_next
        frames.append(T.copy())
    T_ee = T @ _T_EE_REL
    capsules.append((6, T[:3, 3].copy(), T_ee[:3, 3].copy(), LINK_RADII[6]))
    T_cam = T @ _T_CAM_REL
    return frames, T_ee, T_cam, capsules


def point_jacobian_np(frames: List[np.ndarray], link_idx: int, p_world: np.ndarray) -> np.ndarray:
    """Geometric 6x7 Jacobian at p_world rigidly attached to moving link_idx (0..6)."""
    J = np.zeros((6, 7), dtype=np.float64)
    for j in range(min(7, link_idx + 1)):
        # Frame frames[j+1] has its Z axis aligned with joint j's rotation axis
        z_j = frames[j + 1][:3, 2]
        o_j = frames[j + 1][:3, 3]
        J[:3, j] = np.cross(z_j, p_world - o_j)
        J[3:, j] = z_j
    return J


def build_casadi_fk(tof_mode: str = "A"):
    """Return (fk_cam_ca, link_pts_ca) symbolic functions for Renz NBT IPOPT OCP.

    tof_mode:
      A (default): single end-effector ToF (EE_sensor2_tof_link, sensor 7) -> (cam_p, cam_z).
      B: all 8 link-mounted ToF sensors from frozen Arm.urdf -> list of 8 (cam_p, cam_z).
      C: 8-ToF voxel map + virtual EE camera at EE_link -> (ee_p, ee_z).
    """
    import casadi as ca

    mode = str(tof_mode).upper()
    if mode not in ("A", "B", "C"):
        raise ValueError(f"Unknown NBT-2 tof_mode: {tof_mode!r}")

    def _fk_all(q):
        T = ca.DM.eye(4)
        spheres = []
        joint_Ts = []
        p_prev = T[:3, 3]
        for i, jinfo in enumerate(_REV_CHAIN):
            T_pre = T @ ca.DM(jinfo["T0"])
            c, s = ca.cos(q[i]), ca.sin(q[i])
            Rz = ca.vertcat(
                ca.horzcat(c, -s, 0.0, 0.0),
                ca.horzcat(s,  c, 0.0, 0.0),
                ca.horzcat(0.0, 0.0, 1.0, 0.0),
                ca.horzcat(0.0, 0.0, 0.0, 1.0),
            )
            T = T_pre @ Rz
            joint_Ts.append(T)
            p_cur = T[:3, 3]
            if i >= 1:
                spheres.append((0.5 * (p_prev + p_cur), LINK_RADII[i - 1]))
                spheres.append((p_cur, LINK_RADII[i]))
            p_prev = p_cur
        T_ee = T @ ca.DM(_T_EE_REL)
        spheres.append((T_ee[:3, 3], LINK_RADII[6]))
        T_cam = T @ ca.DM(_T_CAM_REL)
        return T_cam, T_ee, joint_Ts, spheres

    def fk_cam_ca(q):
        T_cam, T_ee, joint_Ts, _ = _fk_all(q)
        if mode == "A":
            return T_cam[:3, 3], T_cam[:3, 2]
        if mode == "C":
            return T_ee[:3, 3], T_ee[:3, 2]
        cams = []
        for j_idx, T_rel in _ALL_8_TOF_REL:
            Ts = joint_Ts[j_idx] @ ca.DM(T_rel)
            cams.append((Ts[:3, 3], Ts[:3, 2]))
        return cams

    def link_pts_ca(q):
        _, _, _, sps = _fk_all(q)
        return sps

    return fk_cam_ca, link_pts_ca
