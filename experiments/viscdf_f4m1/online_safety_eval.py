#!/usr/bin/env python3
"""Q0 Verified Online Safety Measurement Module for F4M-1.

Reuses the exact Round 32 / Round 39 / Round 44 online measurement chain:
  - Online 38x38x23 uint8 voxel grids (0=UNKNOWN, 1=FREE, 2=OCCUPIED) from:
      1) /care_planner/diagnostics/tracking_evidence in rosbag
         (exact match to viscdf_round32/window_score.py:18-32 native_grids), OR
      2) float_map.{lz4blocks,retained.dblocks} + float_map.{versions,tracking}.jsonl
         (exact match to viscdf_round32/window_score.py:77-98 & round19_snapshots.py:20-64).
  - Exact 1 kHz Gazebo pre/post joint states & contacts from physics.bin
    (exact match to viscdf_round32/window_score.py:59-67,105).
  - Exact primitive-to-voxel-center signed distance via frozen window_geometry.so::wg_batch
    (viscdf_round23/window_geometry.cpp:10-34) with the 22-cell fixed-mount mask
    (phase_e_fixed_mount_voxels.json).

Computes three safety metrics over [arm_ns, cutoff_ns]:
  1) min_unknown_center_mm (h, contract threshold >= 5.0 mm) + worst frame details
  2) min_occupied_center_mm (distance to OCCUPIED voxel centers, state == 2)
  3) contacts (moving_contact_frames from physics.bin['contacts'])
"""
from __future__ import annotations

import ctypes as ct
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rosbag

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
MASK_FILE = STUDY / "612_round11/b/phase_e_fixed_mount_voxels.json"
WG_LIB_PATH = ROOT / ".runtime_tmp/viscdf_round22/Fplus_build/native/window_geometry.so"
RISK_EVAL_SO = ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"
FROZEN_URDF = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree/src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
ONLINE_SCRIPTS = ROOT / ".worktrees/online-planner-612/experiments/online_handoff_612"

PHYSICS_DTYPE = np.dtype([("ns", "<i8"), ("states", "<f8", 28), ("contacts", "<u4")])
LINKS = ["link1", "link2", "link3", "link4", "wrist_link1", "wrist_link2", "wrist_link3"]

_WG_LIB = None
_MASK_IDS = None


def get_mask_ids() -> np.ndarray:
    global _MASK_IDS
    if _MASK_IDS is None:
        mask = json.loads(MASK_FILE.read_text())
        ids = np.array([np.ravel_multi_index(v["index"], (38, 38, 23)) for v in mask["voxels"]], dtype=np.int32)
        if len(set(ids.tolist())) != 22:
            raise RuntimeError(f"Expected 22 unique fixed-mount mask cells, got {len(set(ids.tolist()))}")
        _MASK_IDS = ids
    return _MASK_IDS


def get_wg_lib() -> ct.CDLL:
    global _WG_LIB
    if _WG_LIB is None:
        ct.CDLL(str(RISK_EVAL_SO), mode=ct.RTLD_GLOBAL)
        lib = ct.CDLL(str(WG_LIB_PATH))
        lib.wg_error.restype = ct.c_char_p
        arr_f = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        arr_u = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        arr_i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        lib.wg_init.argtypes = [ct.c_char_p]
        lib.wg_batch.argtypes = [arr_f, ct.c_int, arr_u, arr_i, ct.c_int, arr_f, arr_i, arr_i]
        if lib.wg_init(str(FROZEN_URDF).encode()):
            raise RuntimeError(lib.wg_error().decode())
        _WG_LIB = lib
    return _WG_LIB


def load_grids_from_bag(bag_path: Path) -> List[Tuple[int, np.ndarray, int]]:
    """Load exact online 38x38x23 uint8 grids from /care_planner/diagnostics/tracking_evidence.

    Exact match to viscdf_round32/window_score.py:18-32 native_grids(bag).
    Returns sorted list of (stamp_ns, flat_uint8_33212, map_version).
    """
    rows: List[Tuple[int, np.ndarray, int]] = []
    with rosbag.Bag(str(bag_path), "r") as bag:
        for _, m, _ in bag.read_messages(topics=["/care_planner/diagnostics/tracking_evidence"]):
            fields = {f.name: f for f in m.fields}
            field = fields["state"]
            if (m.height, m.width, field.count) != (38, 38, 23):
                raise RuntimeError(f"Unexpected tracking_evidence grid shape: {(m.height, m.width, field.count)}")
            state = np.ndarray(
                (38, 38, 23), np.uint8, buffer=m.data, offset=field.offset,
                strides=(m.row_step, m.point_step, 1),
            ).copy().reshape(-1)
            version = 0
            if "care_snapshot_version" in fields:
                words = np.frombuffer(m.data, dtype="<u4", count=2, offset=fields["care_snapshot_version"].offset)
                version = int(words[0]) + (int(words[1]) << 32)
            rows.append((int(m.header.stamp.to_nsec()), state, version))
    rows.sort(key=lambda r: r[0])
    return rows


def load_grids_from_float_map(wdir: Path) -> List[Tuple[int, np.ndarray, int]]:
    """Load exact online 38x38x23 uint8 grids from float_map.{lz4blocks,retained.dblocks}.

    Matches viscdf_round32/window_score.py:77-98 & round19_snapshots.py:20-64.
    Pairs float_map.tracking.jsonl (map_stamp_ns, map_version, snapshot_key) with
    float_map.versions.jsonl (snapshot_key -> sha256) and decoded 57+33212*135 float payloads.
    """
    if str(ONLINE_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(ONLINE_SCRIPTS))
    from round19_snapshots import backing, blob

    prefix = wdir / "float_map"
    full_container, full_index = backing(prefix)
    idx_rows = [json.loads(l) for l in Path(full_index).read_text().splitlines() if l.strip()]
    by_sha = {r["sha256"]: r for r in idx_rows}
    ver_rows = [json.loads(l) for l in (wdir / "float_map.versions.jsonl").read_text().splitlines() if l.strip()]
    key2ver = {r["snapshot_key"]: r for r in ver_rows}
    trk_path = wdir / "float_map.tracking.jsonl"
    trk_rows = [json.loads(l) for l in trk_path.read_text().splitlines() if l.strip()] if trk_path.is_file() else []

    grid_cache: Dict[str, np.ndarray] = {}

    def decode_grid(sha256: str) -> Optional[np.ndarray]:
        if sha256 in grid_cache:
            return grid_cache[sha256]
        rec = by_sha.get(sha256)
        if rec is None:
            return None
        payload = blob(full_container, int(rec["offset"]), sha256)
        if len(payload) != 57 + 33212 * 135:
            raise RuntimeError(f"Unexpected float_map payload length {len(payload)}")
        conf = np.ndarray((33212,), "<f4", buffer=payload, offset=57 + 12, strides=(135,))
        boot = np.ndarray((33212,), "<f4", buffer=payload, offset=57 + 16, strides=(135,))
        occ = np.ndarray((33212,), "<f4", buffer=payload, offset=57 + 28, strides=(135,))
        g = np.zeros(33212, dtype=np.uint8)
        is_occ = occ > 0.5
        is_free = (~is_occ) & (np.maximum(conf, boot) > 0.5)
        g[is_free] = 1
        g[is_occ] = 2
        grid_cache[sha256] = g
        return g

    rows: List[Tuple[int, np.ndarray, int]] = []
    if trk_rows:
        for tr in trk_rows:
            vr = key2ver.get(tr["snapshot_key"])
            if vr is None:
                continue
            g = decode_grid(vr["sha256"])
            if g is None:
                continue
            rows.append((int(tr["map_stamp_ns"]), g, int(tr.get("map_version", 0))))
    else:
        for vr in ver_rows:
            g = decode_grid(vr["sha256"])
            if g is None:
                continue
            rows.append((int(vr["ros_ns"]), g, int(vr.get("revision", 0))))
    rows.sort(key=lambda r: r[0])
    return rows


def evaluate_online_safety(
    physics_bin: Path,
    arm_ns: int,
    cutoff_ns: int,
    grids: List[Tuple[int, np.ndarray, int]],
    grid_source: str = "tracking_evidence",
    compute_occupied: bool = True,
    stride: int = 1,
) -> Dict[str, Any]:
    """Evaluate exact online UNKNOWN center min distance (h), OCCUPIED center min distance, and contacts.

    Exact match to viscdf_round32/window_score.py:58-105:
      - Uses 1 kHz pre/post states from physics.bin (every 0.5 ms when stride=1).
      - Pairs each state timestamp with the immediately preceding published online grid.
      - Calls frozen window_geometry.so::wg_batch with the 22-cell fixed-mount mask.
    """
    if not grids:
        raise RuntimeError("Empty online grids — cannot evaluate safety")
    lib = get_wg_lib()
    mask_ids = get_mask_ids()

    phy = np.memmap(physics_bin, mode="r", dtype=PHYSICS_DTYPE)
    m_phy = (phy["ns"] >= arm_ns) & (phy["ns"] <= cutoff_ns)
    phy_w = phy[m_phy].copy()
    if len(phy_w) == 0:
        raise RuntimeError(f"Empty physics.bin window in [{arm_ns}, {cutoff_ns}]")
    contacts = int(np.count_nonzero(phy_w["contacts"]))

    # Exact pre/post 1ms pairs matching window_score.py:63-65
    times = np.repeat(phy_w["ns"], 2)
    times[::2] -= 1_000_000
    q = phy_w["states"].reshape(-1, 14)[:, :7].copy()
    dq = phy_w["states"].reshape(-1, 14)[:, 7:].copy()
    valid = (times >= arm_ns) & (times <= cutoff_ns)
    times = times[valid]
    q = q[valid]
    dq = dq[valid]
    if stride > 1:
        times = times[::stride]
        q = q[::stride]
        dq = dq[::stride]

    stamps = np.array([g[0] for g in grids], dtype=np.int64)
    idx = np.searchsorted(stamps, times, "right") - 1
    if np.any(idx < 0):
        raise RuntimeError(
            f"Missing online map preceding armed physical state: first_phy={times[0]} < first_map={stamps[0]}"
        )

    n_q = len(q)
    dist_unk = np.empty(n_q, dtype=np.float64)
    cells_unk = np.empty(n_q, dtype=np.int32)
    links_unk = np.empty(n_q, dtype=np.int32)

    dist_occ = np.full(n_q, np.inf, dtype=np.float64)
    cells_occ = np.full(n_q, -1, dtype=np.int32)
    links_occ = np.full(n_q, -1, dtype=np.int32)

    bounds = np.r_[0, np.flatnonzero(np.diff(idx)) + 1, len(idx)]
    for left, right in zip(bounds[:-1], bounds[1:]):
        g = np.ascontiguousarray(grids[int(idx[left])][1], dtype=np.uint8)
        q_blk = np.ascontiguousarray(q[left:right], dtype=np.float64)
        n_blk = int(right - left)
        # 1) UNKNOWN center min distance (wg_batch checks states[id] == 0)
        if lib.wg_batch(q_blk, n_blk, g, mask_ids, len(mask_ids), dist_unk[left:right], cells_unk[left:right], links_unk[left:right]):
            raise RuntimeError(lib.wg_error().decode())
        # 2) OCCUPIED center min distance (state == 2 -> map to 0 for wg_batch)
        if compute_occupied and np.any(g == 2):
            g_occ = np.ascontiguousarray((g != 2).astype(np.uint8))
            if lib.wg_batch(q_blk, n_blk, g_occ, mask_ids, len(mask_ids), dist_occ[left:right], cells_occ[left:right], links_occ[left:right]):
                raise RuntimeError(lib.wg_error().decode())

    worst_u = int(np.argmin(dist_unk))
    min_unk_signed_m = float(dist_unk[worst_u])
    min_unk_clamped_m = max(0.0, min_unk_signed_m)
    w_cell = int(cells_unk[worst_u])
    w_link_idx = int(links_unk[worst_u])
    w_link = LINKS[w_link_idx] if 0 <= w_link_idx < len(LINKS) else f"link_{w_link_idx}"
    w_point = (np.array([-0.95, -0.95, 0.0]) + np.array(np.unravel_index(w_cell, (38, 38, 23))) * 0.05).tolist()

    # Check if worst_cell was EVER non-UNKNOWN before worst_sim_ns (for D1 forensics)
    worst_sim_ns = int(times[worst_u])
    cell_history: List[Tuple[int, int]] = []
    prev_st = -1
    for st_ns, g_arr, _ in grids:
        if st_ns > worst_sim_ns:
            break
        cur_st = int(g_arr[w_cell])
        if cur_st != prev_st:
            cell_history.append((int(st_ns), cur_st))
            prev_st = cur_st

    has_occ = bool(np.any(np.isfinite(dist_occ)))
    if has_occ:
        worst_o = int(np.argmin(dist_occ))
        min_occ_signed_mm = round(float(dist_occ[worst_o]) * 1000.0, 3)
        min_occ_clamped_mm = round(max(0.0, float(dist_occ[worst_o])) * 1000.0, 3)
        occ_link_idx = int(links_occ[worst_o])
        occ_link = LINKS[occ_link_idx] if 0 <= occ_link_idx < len(LINKS) else None
    else:
        min_occ_signed_mm = None
        min_occ_clamped_mm = None
        occ_link = None

    min_unk_signed_mm = round(min_unk_signed_m * 1000.0, 3)
    min_unk_clamped_mm = round(min_unk_clamped_m * 1000.0, 3)
    min_non_free_mm = min_unk_signed_mm if min_occ_signed_mm is None else round(min(min_unk_signed_mm, min_occ_signed_mm), 3)

    return {
        "grid_source": grid_source,
        "n_grids": len(grids),
        "n_eval_samples": n_q,
        "contacts": contacts,
        "min_unknown_center_mm": min_unk_signed_mm,
        "min_unknown_center_clamped_mm": min_unk_clamped_mm,
        "min_occupied_center_mm": min_occ_signed_mm,
        "min_occupied_center_clamped_mm": min_occ_clamped_mm,
        "min_non_free_mm": min_non_free_mm,
        "h_violation": bool(min_unk_signed_m < 0.005),
        "worst_unknown": {
            "sim_ns": worst_sim_ns,
            "rel_sim_s": round((worst_sim_ns - arm_ns) * 1e-9, 4),
            "link": w_link,
            "cell": w_cell,
            "point_m": [round(x, 4) for x in w_point],
            "q": [round(float(x), 5) for x in q[worst_u]],
            "dq": [round(float(x), 5) for x in dq[worst_u]],
            "v_inf_rad_s": round(float(np.max(np.abs(dq[worst_u]))), 4),
            "grid_index": int(idx[worst_u]),
            "grid_stamp_ns": int(grids[int(idx[worst_u])][0]),
            "grid_version": int(grids[int(idx[worst_u])][2]),
            "cell_state_history": cell_history,
        },
        "worst_occupied_link": occ_link,
    }


def evaluate_window_dir(
    wdir: Path,
    arm_ns: int,
    cutoff_ns: int,
    bag_path: Optional[Path] = None,
    compute_occupied: bool = True,
) -> Dict[str, Any]:
    """Prefer live /care_planner/diagnostics/tracking_evidence in bag; fallback to float_map."""
    physics_bin = wdir / "physics.bin"
    if not physics_bin.is_file():
        raise FileNotFoundError(f"Missing physics.bin in {wdir}")

    grids: List[Tuple[int, np.ndarray, int]] = []
    source = ""
    if bag_path is not None and bag_path.is_file():
        grids = load_grids_from_bag(bag_path)
        if grids:
            source = "tracking_evidence_bag"
    if not grids:
        grids = load_grids_from_float_map(wdir)
        if grids:
            source = "float_map_snapshots"
    if not grids:
        raise RuntimeError(f"No online map found in bag ({bag_path}) or float_map ({wdir})")
    return evaluate_online_safety(
        physics_bin=physics_bin,
        arm_ns=arm_ns,
        cutoff_ns=cutoff_ns,
        grids=grids,
        grid_source=source,
        compute_occupied=compute_occupied,
        stride=1,
    )
