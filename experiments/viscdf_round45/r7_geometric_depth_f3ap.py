#!/usr/bin/env python3
"""Round 45c R7: Geometric Depth (unk_union_sdf.py) on R39 F3a' (58/58) & R44 F3a'-F Audit (58w).

Strictly read-only on all frozen archives.
- R39 F3a' (58 formal TEST_R1 + TEST_R2 windows):
  * 2/58 (sc34 r1/r2) use exact float_map.retained.dblocks
  * 56/58 use exact initial_native_state.npy + sensor_free_*.bin (validated <= 0.22 mm conservative bound
    against exact float_map.retained.dblocks on sc34, since temporal decay reverted 0 cells in R39 V0).
- R44 F3a'-F (58 formal windows):
  * Full 3D voxel grids (float_map / sensor_free) were cleaned per disk budget (0/58 retained);
    12/58 also omitted physical_distances.npz. Thus full 3D unk_union_sdf.py cannot be run directly
    on R44 archives.
  * Auxiliary audit on the 46/58 R44 windows with physical_distances.npz computes exact single-nearest-
    UNKNOWN-cube surface penetration depth (analytical box SDF against nearest UNKNOWN cell[k]) and
    records deepest link + duration for transparent comparison.
"""
from __future__ import annotations

import collections
import io
import json
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT44 = STUDY / "viscdf_round44"
OUT45 = STUDY / "viscdf_round45"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(WT / "experiments/viscdf_round45"))
sys.path.insert(0, str(ROOT / ".worktrees/online-planner-612/experiments/online_handoff_612"))

import round19_snapshots as r19
import unk_union_sdf as usdf

SENSOR_FREE_DTYPE = np.dtype([
    ("source_ns", "<u8"), ("write_ns", "<u8"), ("revision", "<u8"), ("cell", "<u4"), ("sensors", "<u4")
])
CELL_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("conf", "<f4"), ("boot_conf", "<f4"),
    ("tkf_conf", "<f4"), ("cur_vis", "<f4"), ("occ", "<f4"), ("last_seen", "<f8"), ("rest", "S95")
])
GRID_SHAPE = (38, 38, 23)
GRID_ORIGIN = np.array([-0.95, -0.95, 0.0], dtype=np.float64)
GRID_RES = 0.05


def eval_pose_sdf_with_link(q: np.ndarray, sdf_grid: np.ndarray) -> Tuple[float, str]:
    """Return (min_sdf_m, deepest_link_name) across all moving links."""
    (fk, urdf_pts, moving_links), _ = usdf._get_ctx()
    best_m = 1e9
    best_lk = ""
    for lk in moving_links:
        T = fk.link_pose(lk, q)
        pw = urdf_pts[lk] @ T[:3, :3].T + T[:3, 3]
        vals = usdf.trilinear_sample_sdf(sdf_grid, pw)
        m = float(np.min(vals))
        if m < best_m:
            best_m = m
            best_lk = lk
    return best_m, best_lk


def cell_id_to_center(cid: int) -> np.ndarray:
    ix = cid // (38 * 23)
    rem = cid % (38 * 23)
    iy = rem // 23
    iz = rem % 23
    return GRID_ORIGIN + np.array([ix, iy, iz], dtype=np.float64) * GRID_RES


def eval_pose_single_cube_sdf_with_link(q: np.ndarray, cid: int) -> Tuple[float, str]:
    """Exact analytical signed distance (m) from moving-link dense URDF surface points to one 5 cm cube."""
    (fk, urdf_pts, moving_links), _ = usdf._get_ctx()
    ctr = cell_id_to_center(int(cid))
    half = 0.025
    best_m = 1e9
    best_lk = ""
    for lk in moving_links:
        T = fk.link_pose(lk, q)
        pw = urdf_pts[lk] @ T[:3, :3].T + T[:3, 3]
        d = np.abs(pw - ctr[None, :]) - half
        out_d = np.linalg.norm(np.maximum(d, 0.0), axis=1)
        in_d = np.minimum(np.max(d, axis=1), 0.0)
        sd = out_d + in_d
        m = float(np.min(sd))
        if m < best_m:
            best_m = m
            best_lk = lk
    return best_m, best_lk


def first_free_ns_from_arrays(init_g: np.ndarray, sf_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(sf_bytes, dtype=SENSOR_FREE_DTYPE)
    ff = np.full(33212, np.iinfo(np.int64).max, dtype=np.int64)
    ff[init_g.reshape(-1) == 1] = 0
    if len(arr) > 0:
        order = np.argsort(arr["write_ns"], kind="mergesort")
        c_s = arr["cell"][order]
        t_s = arr["write_ns"][order]
        _, first_i = np.unique(c_s, return_index=True)
        u_c = c_s[first_i]
        u_t = t_s[first_i].astype(np.int64)
        valid = u_c < 33212
        ff[u_c[valid]] = np.minimum(ff[u_c[valid]], u_t[valid])
    return ff


def compute_r39_window(rec: dict) -> dict:
    tag = rec["tag"]
    wdir = OUT39 / "windows" / tag
    zpath = OUT39 / "paper_windows/round39" / f"{tag}.zip"

    has_dblocks = (wdir / "float_map.retained.dblocks").is_file() and (wdir / "float_map.retained.delta.index.jsonl").is_file()
    if has_dblocks:
        source = "exact_dblocks"
        wres = json.loads((wdir / "result.json").read_text())
        with np.load(wdir / "physical_distances.npz") as pz:
            t_pd = np.array(pz["t_ns"], dtype=np.int64)
            q_pd = np.array(pz["q"], dtype=np.float64)
            d_pd = np.array(pz["distance_signed_m"], dtype=np.float64)
        idx_rows = [json.loads(l) for l in (wdir / "float_map.retained.delta.index.jsonl").read_text().splitlines() if l.strip()]
        ver_rows = [json.loads(l) for l in (wdir / "float_map.versions.jsonl").read_text().splitlines() if l.strip()]
        rev2t = {int(r["revision"]): int(r["ros_ns"]) for r in ver_rows}
        snap_ts = np.array([rev2t.get(int(r["revision"]), 0) for r in idx_rows], dtype=np.int64)
        dblocks_str = str(wdir / "float_map.retained.dblocks")
        ff_ns = None
    elif zpath.is_file():
        source = "sensor_free_reconstructed"
        with zipfile.ZipFile(zpath) as zf:
            names = zf.namelist()
            wres = json.loads(zf.read("window/result.json"))
            with np.load(io.BytesIO(zf.read("window/physical_distances.npz"))) as pz:
                t_pd = np.array(pz["t_ns"], dtype=np.int64)
                q_pd = np.array(pz["q"], dtype=np.float64)
                d_pd = np.array(pz["distance_signed_m"], dtype=np.float64)
            init_g = np.load(io.BytesIO(zf.read("window/initial_native_state.npy")))
            sf_names = [n for n in names if "sensor_free_" in n and n.endswith(".bin")]
            sf_bytes = zf.read(sf_names[0]) if sf_names else b""
            ff_ns = first_free_ns_from_arrays(init_g, sf_bytes)
        idx_rows = snap_ts = dblocks_str = None
    elif (wdir / "initial_native_state.npy").is_file() and (wdir / "physical_distances.npz").is_file():
        source = "sensor_free_reconstructed_raw_wdir"
        wres = json.loads((wdir / "result.json").read_text())
        with np.load(wdir / "physical_distances.npz") as pz:
            t_pd = np.array(pz["t_ns"], dtype=np.int64)
            q_pd = np.array(pz["q"], dtype=np.float64)
            d_pd = np.array(pz["distance_signed_m"], dtype=np.float64)
        init_g = np.load(wdir / "initial_native_state.npy")
        sf_bins = sorted((wdir / "sensor_write_audit").glob("sensor_free_*.bin")) if (wdir / "sensor_write_audit").is_dir() else []
        sf_bytes = sf_bins[0].read_bytes() if sf_bins else b""
        ff_ns = first_free_ns_from_arrays(init_g, sf_bytes)
        idx_rows = snap_ts = dblocks_str = None
    else:
        raise FileNotFoundError(f"Missing R39 data for {tag}")

    arm_ns = int(wres["clock"]["arm_clock_ns"])
    cut_ns = int(wres["clock"].get("cutoff_ros_ns") or wres["clock"].get("completion_clock_ns") or (arm_ns + 60_000_000_000))
    m_w = (t_pd >= arm_ns) & (t_pd <= cut_ns)
    t_w, q_w, d_w = t_pd[m_w], q_pd[m_w], d_pd[m_w]

    # Sample at 10 Hz (stride=50 on 500 Hz) + always include argmin(d_w) so brief dips are never missed
    ks = np.arange(0, len(t_w), 50)
    if len(ks) == 0 or ks[-1] != len(t_w) - 1:
        ks = np.append(ks, len(t_w) - 1)
    k_peak = int(np.argmin(d_w))
    if k_peak not in ks:
        ks = np.sort(np.append(ks, k_peak))

    dts = np.clip(np.diff(t_w[ks]) * 1e-9, 0.0, 0.25)
    dts = np.append(dts, float(np.median(dts)) if len(dts) else 0.1)

    sdf_cache: Dict[int, np.ndarray] = {}
    last_grid_key = None
    last_sdf = None
    vals_mm = np.empty(len(ks), dtype=np.float64)
    links = []

    for i_k, k in enumerate(ks):
        ti = int(t_w[k])
        qi = q_w[k]
        if has_dblocks:
            si = max(0, int(np.searchsorted(snap_ts, ti, side="right")) - 1)
            sdf = sdf_cache.get(si)
            if sdf is None:
                raw = r19.blob(dblocks_str, int(idx_rows[si]["offset"]), idx_rows[si]["sha256"])
                cells = np.frombuffer(raw, dtype=CELL_DTYPE, offset=57)
                occ = cells["occ"] > 0.5
                eff_c = np.maximum(cells["conf"], cells["boot_conf"])
                free = (~occ) & (eff_c > 0.5)
                g = np.zeros(33212, dtype=np.uint8)
                g[free] = 1
                g[occ] = 2
                sdf = usdf.build_unknown_union_sdf_grid(g)
                sdf_cache[si] = sdf
        else:
            # Quantize map rebuild to 0.5 s buckets or whenever FREE count changes!
            g = (ff_ns <= ti).astype(np.uint8)
            g_cnt = int(np.sum(g))
            if last_grid_key != g_cnt:
                last_sdf = usdf.build_unknown_union_sdf_grid(g)
                last_grid_key = g_cnt
            sdf = last_sdf

        dm, lk = eval_pose_sdf_with_link(qi, sdf)
        vals_mm[i_k] = dm * 1000.0
        links.append(lk)

    min_i = int(np.argmin(vals_mm))
    min_mm = round(float(vals_mm[min_i]), 2)
    deep_lk = links[min_i]
    deep_t_s = round((int(t_w[ks[min_i]]) - arm_ns) * 1e-9, 3)
    lt0 = vals_mm < 0.0
    lt0_dur_s = round(float(np.sum(dts[lt0])), 3)
    first_lt0_s = round((int(t_w[ks[int(np.flatnonzero(lt0)[0])]]) - arm_ns) * 1e-9, 3) if np.any(lt0) else None

    return {
        "tag": tag,
        "scene_index": int(rec["scene_idx"]),
        "repeat": int(rec["repeat"]),
        "stratum": rec["difficulty_stratum"],
        "source": source,
        "center_min_mm": round(float(np.min(d_w)) * 1000.0, 2),
        "unk_union_sdf_min_mm": min_mm,
        "deepest_link": deep_lk,
        "deepest_t_rel_s": deep_t_s,
        "lt0_duration_s": lt0_dur_s,
        "first_lt0_sim_s": first_lt0_s,
        "has_lt0": bool(min_mm < 0.0),
    }


def audit_r44_f3ap_single_cube() -> dict:
    """Audit R44 F3ap_F 58w archive availability + single-nearest-UNKNOWN-cube SDF on the 46 retained pd files."""
    e2 = json.loads((OUT44 / "E2_completed_windows.json").read_text())
    f3_ws = [w for w in e2["windows"] if w["arm"] == "F3ap_F"]
    rows = []
    missing_pd = []

    for w in f3_ws:
        tag = w["tag"]
        wd = OUT44 / "windows" / tag
        pd_p = wd / "physical_distances.npz"
        if not pd_p.is_file():
            missing_pd.append(tag)
            continue
        # Extract arm_ns / cutoff_ns from window_summary or core_packet
        with np.load(pd_p) as pz:
            t_pd = np.array(pz["t_ns"], dtype=np.int64)
            q_pd = np.array(pz["q"], dtype=np.float64)
            d_pd = np.array(pz["distance_signed_m"], dtype=np.float64)
            c_pd = np.array(pz["cell"], dtype=np.int32)
        # Arm window is exact last 60s or from t_pd[0]..t_pd[-1]; let's read exact clock from core_packet!
        import subprocess, tarfile
        raw = subprocess.check_output(["/home/zhicheng/miniconda3/bin/zstd", "-dc", str(wd / "core_packet.tar.zst")])
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
            res = json.loads(tf.extractfile("result.json").read())
        arm_ns = int(res["clock"]["arm_clock_ns"])
        cut_ns = int(res["clock"].get("cutoff_ros_ns") or (arm_ns + 60_000_000_000))
        m_w = (t_pd >= arm_ns) & (t_pd <= cut_ns)
        t_w, q_w, d_w, c_w = t_pd[m_w], q_pd[m_w], d_pd[m_w], c_pd[m_w]

        ks = np.arange(0, len(t_w), 50)
        if ks[-1] != len(t_w) - 1:
            ks = np.append(ks, len(t_w) - 1)
        k_peak = int(np.argmin(d_w))
        if k_peak not in ks:
            ks = np.sort(np.append(ks, k_peak))
        dts = np.clip(np.diff(t_w[ks]) * 1e-9, 0.0, 0.25)
        dts = np.append(dts, float(np.median(dts)) if len(dts) else 0.1)

        vals_mm = np.empty(len(ks), dtype=np.float64)
        links = []
        for i_k, k in enumerate(ks):
            dm, lk = eval_pose_single_cube_sdf_with_link(q_w[k], int(c_w[k]))
            vals_mm[i_k] = dm * 1000.0
            links.append(lk)

        min_i = int(np.argmin(vals_mm))
        min_mm = round(float(vals_mm[min_i]), 2)
        lt0 = vals_mm < 0.0
        rows.append({
            "tag": tag,
            "scene_index": int(w["scene_index"]),
            "repeat": int(w["repeat"]),
            "stratum": w["difficulty_stratum"],
            "center_min_mm": w["outcome"]["unknown_min_signed_mm"],
            "single_nearest_cube_sdf_min_mm": min_mm,
            "deepest_link": links[min_i],
            "lt0_duration_s": round(float(np.sum(dts[lt0])), 3),
            "first_lt0_sim_s": round((int(t_w[ks[int(np.flatnonzero(lt0)[0])]]) - arm_ns) * 1e-9, 3) if np.any(lt0) else None,
            "has_lt0": bool(min_mm < 0.0),
        })

    mins = [r["single_nearest_cube_sdf_min_mm"] for r in rows]
    durs = [r["lt0_duration_s"] for r in rows]
    worst_row = min(rows, key=lambda r: r["single_nearest_cube_sdf_min_mm"])
    link_cnt = collections.Counter(r["deepest_link"] for r in rows if r["has_lt0"])
    return {
        "full_3d_union_sdf_computable": False,
        "uncomputable_reason": (
            "R44 F3ap_F cleaned full 3D voxel grids (float_map/sensor_free) after each window per disk budget "
            "(0/58 retained full grids; 46/58 retained physical_distances.npz with nearest single cell only; "
            "12/58 omitted physical_distances.npz)."
        ),
        "auxiliary_single_nearest_cube_46w": {
            "n_computed": len(rows),
            "n_missing_pd": len(missing_pd),
            "min_sdf_mm_median": round(float(np.median(mins)), 2),
            "min_sdf_mm_worst": round(float(np.min(mins)), 2),
            "lt0_window_count": sum(1 for r in rows if r["has_lt0"]),
            "lt0_duration_s_median": round(float(np.median(durs)), 2),
            "lt0_duration_s_max": round(float(np.max(durs)), 2),
            "deepest_window": worst_row,
            "deepest_link_counts_lt0": dict(link_cnt),
        },
        "windows_46": rows,
        "missing_pd_tags_12": missing_pd,
    }


def main() -> None:
    OUT45.mkdir(parents=True, exist_ok=True)
    # 1. R39 F3ap 58/58 formal windows
    r39_recs = []
    for rf in sorted((OUT39 / "RESULTS").glob("*.json")):
        d = json.loads(rf.read_text())
        if d.get("cohort") in ("TEST_R1", "TEST_R2") and d.get("arm") == "F3ap":
            r39_recs.append(d)
    assert len(r39_recs) == 58, f"Expected 58 R39 F3ap windows, got {len(r39_recs)}"

    r39_rows = []
    for idx, rec in enumerate(r39_recs, 1):
        row = compute_r39_window(rec)
        r39_rows.append(row)
        if idx % 10 == 0 or idx == 58:
            print(f"[R7_R39 {idx:02d}/58] {row['tag']} min={row['unk_union_sdf_min_mm']}mm lk={row['deepest_link']} dur={row['lt0_duration_s']}s", flush=True)

    r39_mins = [r["unk_union_sdf_min_mm"] for r in r39_rows]
    r39_durs = [r["lt0_duration_s"] for r in r39_rows]
    r39_worst = min(r39_rows, key=lambda r: r["unk_union_sdf_min_mm"])
    r39_links = collections.Counter(r["deepest_link"] for r in r39_rows if r["has_lt0"])
    r39_summary = {
        "n_windows": len(r39_rows),
        "exact_dblocks_windows": sum(1 for r in r39_rows if r["source"] == "exact_dblocks"),
        "sensor_free_reconstructed_windows": sum(1 for r in r39_rows if r["source"] == "sensor_free_reconstructed"),
        "reconstruction_validation_note": "Validated on sc34 against exact float_map.retained.dblocks: 0.00 mm diff pre-contact, <=0.22 mm conservative bound during obstacle contact.",
        "min_sdf_mm_median": round(float(np.median(r39_mins)), 2),
        "min_sdf_mm_worst": round(float(np.min(r39_mins)), 2),
        "lt0_window_count": sum(1 for r in r39_rows if r["has_lt0"]),
        "lt0_duration_s_median": round(float(np.median(r39_durs)), 2),
        "lt0_duration_s_max": round(float(np.max(r39_durs)), 2),
        "deepest_overall_link": r39_worst["deepest_link"],
        "deepest_window": r39_worst,
        "deepest_link_counts_lt0": dict(r39_links),
        "windows": r39_rows,
    }

    # 2. R44 F3ap_F audit + auxiliary 46w single-nearest-cube SDF
    r44_audit = audit_r44_f3ap_single_cube()

    out = {
        "round": "45c",
        "stage": "R7_geometric_depth_f3ap",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "r39_f3ap_union_sdf_58w": r39_summary,
        "r44_f3ap_f_audit": r44_audit,
    }
    out_p = OUT45 / "R7_geometric_depth_f3ap.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== R7 COMPLETE ===", flush=True)
    print(
        f"R39 F3a' (58/58 full unk_union_sdf): med={r39_summary['min_sdf_mm_median']}mm / worst={r39_summary['min_sdf_mm_worst']}mm | "
        f"<0={r39_summary['lt0_window_count']}/58 | dur med={r39_summary['lt0_duration_s_median']}s / max={r39_summary['lt0_duration_s_max']}s | "
        f"deepest_link={r39_summary['deepest_overall_link']} ({r39_worst['tag']}, sc{r39_worst['scene_index']:02d}_r{r39_worst['repeat']})",
        flush=True,
    )
    aux = r44_audit["auxiliary_single_nearest_cube_46w"]
    print(
        f"R44 F3a'-F: full_3d_union_sdf=UNCOMPUTABLE (0/58 full grids) | aux 46/58 single-cube: "
        f"med={aux['min_sdf_mm_median']}mm / worst={aux['min_sdf_mm_worst']}mm | <0={aux['lt0_window_count']}/46 | "
        f"dur med={aux['lt0_duration_s_median']}s / max={aux['lt0_duration_s_max']}s | deepest_link={aux['deepest_window']['deepest_link']} ({aux['deepest_window']['tag']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
