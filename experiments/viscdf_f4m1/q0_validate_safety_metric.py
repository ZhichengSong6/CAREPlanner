#!/usr/bin/env python3
"""Q0 Offline Validation of Online Safety Measurement vs Historical Ground Truth & Old Approx Tool.

Validates online_safety_eval.py on:
  1. r39 F0L window 118 (c642r39t2f0l32003e2): BOTH tracking_evidence (native_original.zip) & float_map.retained.dblocks
  2. 2 retained full-float_map r39 F3a' windows (c642r39t1f3ap34021e1, c642r39t2f3ap34021e2)
  3. 4 clean contact-free r39 F3a' paper windows (c642r39t1f3ap00000e1, 01007e1, 02004e1, 03023e1)
Also runs the OLD approximate s2mod.IncrementalVoxelMap on the exact same windows to quantify
its error vs real online measurement and assess whether Step 1 slot 4 (-2.53 mm) could be a false alarm.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT_R26 = ROOT / ".worktrees/viscdf-paper-round26"
WT_F4M = ROOT / ".worktrees/viscdf-f4m-dev"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_F4M1 = STUDY / "viscdf_f4m1"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(WT_F4M / "experiments/viscdf_f4m1"))
import online_safety_eval as ose

sys.path.insert(0, str(WT_R26 / "experiments/viscdf_spd3"))
import s2_s4_offline_analysis as s2mod


def run_old_approx_on_physics(physics_bin: Path, world_path: Path, arm_ns: int, cutoff_ns: int) -> float:
    """Exact same approximate IncrementalVoxelMap evaluation that old f4m_l1e_runner.py used."""
    wg_lib = ose.get_wg_lib()
    mask_ids = ose.get_mask_ids()
    fk = s2mod.UrdfKinematics(s2mod.ARM_TOF_URDF)
    box_occ_mask, aabbs = s2mod.build_box_voxels_and_aabbs(world_path)

    phy = np.memmap(physics_bin, mode="r", dtype=ose.PHYSICS_DTYPE)
    # Emulate old runner: pre-arm updates at 5 Hz + armed updates & eval at 20 Hz (50 ms)
    t_s = phy["ns"] * 1e-9
    q_all = np.asarray(phy["states"][:, :7], dtype=np.float64)
    arm_s = arm_ns * 1e-9
    end_s = cutoff_ns * 1e-9

    vmap = s2mod.IncrementalVoxelMap(fk, box_occ_mask, aabbs, q_all[0])
    t_next = float(t_s[0])
    for k in range(len(t_s)):
        if t_s[k] >= arm_s:
            break
        if t_s[k] >= t_next:
            vmap.update_pose(q_all[k])
            t_next = float(t_s[k]) + 0.20

    min_unk_mm = 999.0
    sample_ts = np.arange(arm_s, end_s + 1e-6, 0.05)
    cur = int(np.searchsorted(t_s, arm_s, "left"))
    for ts_eval in sample_ts:
        while cur < len(t_s) and t_s[cur] <= ts_eval:
            cur += 1
        k_now = max(0, min(len(q_all) - 1, cur - 1))
        q_now = q_all[k_now]
        vmap.update_pose(q_now)
        du, _ = vmap.eval_clearances(wg_lib, mask_ids, q_now[None, :])
        min_unk_mm = min(min_unk_mm, float(du[0]) * 1000.0)
    return round(min_unk_mm, 3)


def validate_retained_dir_window(tag: str) -> dict:
    wdir = OUT39 / "windows" / tag
    res = json.loads((wdir / "result.json").read_text())
    prep = json.loads((wdir / "prepared.json").read_text())
    arm_ns = int(res["clock"]["arm_clock_ns"])
    cut_ns = int(arm_ns + 60_000_000_000)
    gt_mm = round(float(res["raw_min_signed_m"]) * 1000.0, 3)
    gt_clamped_mm = round(float(res["d_min_m"]) * 1000.0, 3)
    gt_cnt = int(res["moving_contact_frames"])

    # 1) Exact float_map evaluation
    fm_grids = ose.load_grids_from_float_map(wdir)
    fm_eval = ose.evaluate_online_safety(wdir / "physics.bin", arm_ns, cut_ns, fm_grids, grid_source="float_map_snapshots")

    # 2) Exact tracking_evidence bag evaluation (from native_original.zip)
    bag_eval = None
    nz = wdir / "native_original.zip"
    if nz.is_file():
        with zipfile.ZipFile(nz) as zf:
            if "run/geometry_observations.bag" in zf.namelist():
                with tempfile.TemporaryDirectory(prefix="q0_bag_") as td:
                    tb = Path(td) / "geometry_observations.bag"
                    with zf.open("run/geometry_observations.bag") as src, tb.open("wb") as dst:
                        while True:
                            chunk = src.read(4 << 20)
                            if not chunk:
                                break
                            dst.write(chunk)
                    b_grids = ose.load_grids_from_bag(tb)
                    bag_eval = ose.evaluate_online_safety(wdir / "physics.bin", arm_ns, cut_ns, b_grids, grid_source="tracking_evidence_bag")

    # 3) Old approximate tool
    world_path = Path(json.loads((wdir / "generated_scene_binding.json").read_text())["world"])
    approx_mm = run_old_approx_on_physics(wdir / "physics.bin", world_path, arm_ns, cut_ns)

    row = {
        "tag": tag,
        "stack": res.get("stack"),
        "source_type": "retained_full_float_map_and_bag",
        "gt_result_raw_mm": gt_mm,
        "gt_result_clamped_mm": gt_clamped_mm,
        "gt_contacts": gt_cnt,
        "float_map_unk_mm": fm_eval["min_unknown_center_mm"],
        "float_map_occ_mm": fm_eval["min_occupied_center_mm"],
        "float_map_contacts": fm_eval["contacts"],
        "float_map_diff_mm": round(abs(fm_eval["min_unknown_center_mm"] - gt_mm), 4),
        "bag_unk_mm": bag_eval["min_unknown_center_mm"] if bag_eval else None,
        "bag_occ_mm": bag_eval["min_occupied_center_mm"] if bag_eval else None,
        "bag_diff_mm": round(abs(bag_eval["min_unknown_center_mm"] - gt_mm), 4) if bag_eval else None,
        "approx_unk_mm": approx_mm,
        "approx_minus_online_mm": round(approx_mm - gt_mm, 3),
    }
    print(json.dumps(row), flush=True)
    return row


def validate_zip_window(tag: str) -> dict:
    wdir = OUT39 / "windows" / tag
    zpath = OUT39 / "paper_windows/round39" / f"{tag}.zip"
    res = json.loads((wdir / "result.json").read_text())
    arm_ns = int(res["clock"]["arm_clock_ns"])
    cut_ns = int(arm_ns + 60_000_000_000)
    gt_mm = round(float(res["raw_min_signed_m"]) * 1000.0, 3)
    gt_cnt = int(res["moving_contact_frames"])
    gsb_p = wdir / "generated_scene_binding.json"
    if gsb_p.is_file():
        world_path = Path(json.loads(gsb_p.read_text())["world"])
    else:
        prep = json.loads((wdir / "prepared.json").read_text())
        reg_p = Path(prep["environment"]["CARE_ROUND25_REGISTRATION_FILE"])
        world_path = Path(json.loads(reg_p.read_text())["rows"][prep["index"]]["generated_world"])

    with zipfile.ZipFile(zpath) as zf, tempfile.TemporaryDirectory(prefix="q0_zip_") as td:
        tdp = Path(td)
        phy_p = tdp / "physics.bin"
        phy_p.write_bytes(zf.read("window/physics.bin"))
        init_g = np.load(io.BytesIO(zf.read("window/initial_native_state.npy")))
        sf_names = [n for n in zf.namelist() if "sensor_free_" in n and n.endswith(".bin")]
        sf_bytes = zf.read(sf_names[0]) if sf_names else b""

        phy = np.memmap(phy_p, mode="r", dtype=ose.PHYSICS_DTYPE)
        phy_w = phy[(phy["ns"] >= arm_ns) & (phy["ns"] <= cut_ns)]
        grids = ose.load_grids_from_sensor_free(init_g, sf_bytes, phy_w["ns"])
        ev = ose.evaluate_online_safety(phy_p, arm_ns, cut_ns, grids, grid_source="sensor_free_reconstructed", compute_occupied=False)
        approx_mm = run_old_approx_on_physics(phy_p, world_path, arm_ns, cut_ns)

    row = {
        "tag": tag,
        "stack": res.get("stack"),
        "source_type": "paper_zip_sensor_free",
        "gt_result_raw_mm": gt_mm,
        "gt_contacts": gt_cnt,
        "online_unk_mm": ev["min_unknown_center_mm"],
        "online_contacts": ev["contacts"],
        "diff_mm": round(abs(ev["min_unknown_center_mm"] - gt_mm), 4),
        "approx_unk_mm": approx_mm,
        "approx_minus_online_mm": round(approx_mm - gt_mm, 3),
    }
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    OUT_F4M1.mkdir(parents=True, exist_ok=True)
    retained_tags = [
        "c642r39t2f0l32003e2",   # r39 F0L window 118 (overshoot: 4.567 mm exact / 4.63 mm live)
        "c642r39t1f3ap34021e1",  # r39 F3ap full float_map.lz4blocks + bag
        "c642r39t2f3ap34021e2",  # r39 F3ap full float_map.retained.dblocks + bag
        "c642r39t1cavo24026e1",  # r39 clean contact=0 full float_map + bag (near-h 7.12 mm)
        "c642r39t2cavr10007e2",  # r39 clean contact=0 full float_map + bag (9.84 mm)
    ]
    f3ap_zip_tags = [
        "c642r39t1f3ap00000e1",
        "c642r39t1f3ap01007e1",
        "c642r39t1f3ap02004e1",
        "c642r39t1f3ap03023e1",
    ]
    rows_full = [validate_retained_dir_window(t) for t in retained_tags]
    rows_zip = [validate_zip_window(t) for t in f3ap_zip_tags]

    approx_diffs = [r["approx_minus_online_mm"] for r in rows_full + rows_zip]
    abs_approx_diffs = [abs(x) for x in approx_diffs]
    full_bag_diffs = [r["bag_diff_mm"] for r in rows_full if r["bag_diff_mm"] is not None]
    full_fm_diffs = [r["float_map_diff_mm"] for r in rows_full]
    f3ap_diffs = [r["bag_diff_mm"] for r in rows_full if r["stack"] == "F3ap"] + [r["diff_mm"] for r in rows_zip]

    summary = {
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "r39_118": rows_full[0],
        "retained_full_windows": rows_full,
        "f3ap_zip_windows": rows_zip,
        "max_diff_tracking_evidence_mm": max(full_bag_diffs) if full_bag_diffs else None,
        "max_diff_float_map_mm": max(full_fm_diffs) if full_fm_diffs else None,
        "max_diff_f3ap_all_mm": max(f3ap_diffs) if f3ap_diffs else None,
        "all_le_0_1mm_pass": bool(
            (max(full_bag_diffs) <= 0.1 if full_bag_diffs else False)
            and max(full_fm_diffs) <= 0.1
            and max(f3ap_diffs) <= 0.1
        ),
        "approx_vs_online_signed_mm": approx_diffs,
        "approx_vs_online_abs_p50_mm": round(float(np.median(abs_approx_diffs)), 3),
        "approx_vs_online_abs_max_mm": round(float(np.max(abs_approx_diffs)), 3),
        "approx_vs_online_min_signed_mm": round(float(np.min(approx_diffs)), 3),
    }
    out_p = OUT_F4M1 / "Q0_validation_summary.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== Q0 VALIDATION SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
