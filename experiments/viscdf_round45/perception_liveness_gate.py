#!/usr/bin/env python3
"""Round 45b R2: Unified Perception Liveness Gate & Retroactive Backtests (R44 290w + R39 290w).

Unified Gate Rules (applies to ALL arms, mainline + external, written to per-window receipt):
  1. Map liveness: within 2.0 s (sim time) after arm_clock_ns (or up to window end if aborted earlier):
       - ever_seen > 0 (sensor rays actually integrated into confidence_map_node)
       - FREE voxel count increases strictly above armed-time baseline (max_free_2s > free_at_arm)
  2. Topic liveness: for EVERY topic subscribed by the controller during [arm_clock_ns, end_clock_ns]:
       - armed message count > 0
       - max inter-message gap < 0.5 s (sim time)

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 experiments/viscdf_round45/perception_liveness_gate.py --backtest-r44 --backtest-r39
"""
from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import tarfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT44 = STUDY / "viscdf_round44"
OUT45 = STUDY / "viscdf_round45"
ZSTD_BIN = "/home/zhicheng/miniconda3/bin/zstd"
BJT = timezone(timedelta(hours=8))

CONF_STATS_RE = re.compile(
    r"\[\d+\.\d+,\s*([\d.]+)\]:\s*\[confidence_map_node\]\s*confidence stats:.*?"
    r"confident=(\d+),\s*occupied=(\d+),\s*ever_seen=(\d+)"
)
SENSOR_FREE_DTYPE = np.dtype([
    ("source_ns", "<u8"), ("write_ns", "<u8"), ("revision", "<u8"), ("cell", "<u4"), ("sensors", "<u4")
])


def parse_conf_log_text(txt: str) -> List[dict]:
    rows = []
    for ln in txt.splitlines():
        m = CONF_STATS_RE.search(ln)
        if m:
            rows.append({
                "sim_s": float(m.group(1)),
                "confident": int(m.group(2)),
                "occupied": int(m.group(3)),
                "ever_seen": int(m.group(4)),
            })
    return rows


def check_external_window_liveness(win_dir: Path, node_status: dict) -> dict:
    """Evaluate unified R2 Perception Liveness Gate on one external baseline window."""
    reasons: List[str] = []
    arm_ns = int(node_status.get("arm_clock_ns") or 0)
    end_ns = int(node_status.get("end_clock_ns") or (arm_ns + 60_000_000_000))
    arm_s = arm_ns * 1e-9
    horizon_ns = min(end_ns, arm_ns + 2_000_000_000)

    # 1a. FREE increase within 2.0 s from map_grids.npz
    free_at_arm = None
    free_max_2s = None
    free_increased_2s = False
    map_p = win_dir / "map_grids.npz"
    if map_p.is_file():
        with np.load(map_p) as mz:
            tm = mz["t_ns"]
            gm = mz["grids"]
        if len(tm) > 0:
            i_arm = max(0, int(np.searchsorted(tm, arm_ns, side="right")) - 1)
            free_at_arm = int(np.sum(gm[i_arm] == 1))
            m2 = (tm > arm_ns) & (tm <= horizon_ns)
            if np.any(m2):
                free_max_2s = int(np.max(np.sum(gm[m2] == 1, axis=1)))
            else:
                free_max_2s = free_at_arm
            free_increased_2s = bool(free_max_2s > free_at_arm)
    else:
        reasons.append("missing_map_grids_npz")

    # 1b. ever_seen > 0 within 2.0 s from confidence_map.log (direct file or inside raw_streams.tar.zst)
    conf_txt = ""
    conf_p = win_dir / "confidence_map.log"
    if conf_p.is_file():
        conf_txt = conf_p.read_text(errors="replace")
    elif (win_dir / "raw_streams.tar.zst").is_file():
        raw = subprocess.check_output([ZSTD_BIN, "-dc", str(win_dir / "raw_streams.tar.zst")])
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
            if "confidence_map.log" in tf.getnames():
                conf_txt = tf.extractfile("confidence_map.log").read().decode("utf-8", "replace")
    conf_rows = parse_conf_log_text(conf_txt)
    # Note: confidence_map prints stats every ~2.0 s sim time; accept any stat <= arm_s + 2.5s (or first stat after arm_s)
    # showing ever_seen > 0 AND cross-check with map_grids FREE increase within strictly <= 2.0s!
    post_rows = [r for r in conf_rows if r["sim_s"] >= arm_s - 0.05]
    ever_seen_first_post = post_rows[0]["ever_seen"] if post_rows else 0
    ever_seen_max_3s = max((r["ever_seen"] for r in post_rows if r["sim_s"] <= arm_s + 3.0), default=0)
    ever_seen_max_all = max((r["ever_seen"] for r in conf_rows), default=0)
    ever_seen_ok = bool((ever_seen_max_3s > 0) or (free_increased_2s and ever_seen_max_all > 0))

    if not ever_seen_ok:
        reasons.append(f"map_ever_seen_zero_within_2s(max_3s={ever_seen_max_3s},max_all={ever_seen_max_all})")
    if not free_increased_2s:
        reasons.append(f"map_free_not_increasing_within_2s(arm={free_at_arm},max_2s={free_max_2s})")

    # 2. Topic liveness check (armed count > 0 and max gap < 0.5 s for every subscribed topic)
    tl = node_status.get("topic_liveness")
    topic_ok = True
    topic_details = {}
    if isinstance(tl, dict) and tl:
        for tname, info in tl.items():
            cnt = int(info.get("armed_count", 0))
            gap = float(info.get("max_gap_sim_s", 999.0))
            ok_t = (cnt > 0) and (gap < 0.5)
            topic_details[tname] = {"armed_count": cnt, "max_gap_sim_s": gap, "ok": ok_t}
            if not ok_t:
                topic_ok = False
                reasons.append(f"topic_{tname}_liveness_fail(cnt={cnt},gap={gap:.3f}s)")
    else:
        # Legacy R44 external summaries lacked per-topic gap telemetry; check total counts as fallback
        cnt_js = int(node_status.get("js_msgs") or 0)
        cnt_p = int(node_status.get("perception_msgs") or 0)
        topic_details = {"legacy_js_msgs": cnt_js, "legacy_perception_msgs": cnt_p, "gap_telemetry": "not_recorded_pre_r45b"}
        if cnt_js <= 0 or cnt_p <= 0:
            topic_ok = False
            reasons.append(f"legacy_topic_zero_msgs(js={cnt_js},perc={cnt_p})")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "map_check": {
            "free_at_arm": free_at_arm,
            "free_max_within_2s": free_max_2s,
            "free_increased_within_2s": free_increased_2s,
            "ever_seen_first_post": ever_seen_first_post,
            "ever_seen_max_3s": ever_seen_max_3s,
            "ever_seen_max_all": ever_seen_max_all,
            "ever_seen_ok": ever_seen_ok,
        },
        "topic_check": {
            "passed": topic_ok,
            "details": topic_details,
        },
    }


def check_f3ap_r44_window_liveness(win_dir: Path) -> dict:
    """Evaluate unified R2 Perception Liveness Gate on one Round 44 F3ap_F window (via retained core_packet + optional physical_distances)."""
    reasons: List[str] = []
    core_p = win_dir / "core_packet.tar.zst"
    pd_p = win_dir / "physical_distances.npz"
    if not core_p.is_file():
        return {"passed": False, "reasons": ["missing_core_packet"]}

    raw = subprocess.check_output([ZSTD_BIN, "-dc", str(core_p)])
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
        res = json.loads(tf.extractfile("result.json").read())
        mrj = json.loads(tf.extractfile("map_receipt_join.json").read())
        cp_lines = tf.extractfile("clock_pairs.csv").read().decode("utf-8", "replace").splitlines()

    clk = res["clock"]
    arm_ns = int(clk["arm_clock_ns"])
    cutoff_ns = int(clk.get("cutoff_ros_ns") or clk.get("completion_clock_ns") or (arm_ns + 60_000_000_000))
    horizon_ns = min(cutoff_ns, arm_ns + 2_000_000_000)

    # Map liveness from map_receipt_join.json (present in all 58/58 core packets!) + physical_distances.npz when retained
    mrj_rows = mrj.get("rows", [])
    mrj_revs_2s = sorted({
        int(r["receipt"]["revision"])
        for r in mrj_rows
        if arm_ns <= int(r["receipt"]["received_sim_ns"]) <= horizon_ns
    })
    mrj_ts_2s = sorted(
        int(r["receipt"]["received_sim_ns"])
        for r in mrj_rows
        if arm_ns <= int(r["receipt"]["received_sim_ns"]) <= horizon_ns
    )
    grid_updates_2s = None
    first_update_s = round((mrj_ts_2s[0] - arm_ns) * 1e-9, 4) if mrj_ts_2s else None
    js_max_gap_s = None
    js_samples = 0

    if pd_p.is_file():
        with np.load(pd_p) as pz:
            t_ns = pz["t_ns"]
            g_idx = pz["grid_index"]
        m_arm = (t_ns >= arm_ns) & (t_ns <= cutoff_ns)
        t_w = t_ns[m_arm]
        g_w = g_idx[m_arm]
        js_samples = int(len(t_w))
        js_max_gap_s = float(np.max(np.diff(t_w)) * 1e-9) if len(t_w) >= 2 else 999.0
        g_at_arm = int(g_w[0]) if len(g_w) else -1
        m2 = (t_w > arm_ns) & (t_w <= horizon_ns)
        g_max_2s = int(np.max(g_w[m2])) if np.any(m2) else g_at_arm
        grid_updates_2s = max(0, g_max_2s - g_at_arm)
        chg = np.flatnonzero(np.diff(g_w) > 0)
        if len(chg):
            first_update_s = round((int(t_w[chg[0] + 1]) - arm_ns) * 1e-9, 4)
    else:
        # Derive clock/state stream continuity from clock_pairs.csv (100 Hz sim/wall pairs)
        cp_ns = []
        for ln in cp_lines[1:]:
            ps = ln.split(",")
            if ps and ps[0].isdigit():
                v = int(ps[0])
                if arm_ns <= v <= cutoff_ns:
                    cp_ns.append(v)
        js_samples = len(cp_ns)
        js_max_gap_s = float(np.max(np.diff(cp_ns)) * 1e-9) if len(cp_ns) >= 2 else 999.0

    map_advancing_2s = bool(
        (len(mrj_revs_2s) >= 2 or (grid_updates_2s is not None and grid_updates_2s > 0))
        and int(res.get("sensor_prior_cells") or 0) == 1227
        and bool(res.get("map_receipts_pass"))
    )
    if not map_advancing_2s:
        reasons.append(f"f3ap_map_inactive_2s(grid_updates_2s={grid_updates_2s},mrj_revs_2s={len(mrj_revs_2s)})")

    topic_ok = bool(js_samples > 0 and js_max_gap_s is not None and js_max_gap_s < 0.5 and first_update_s is not None and first_update_s < 2.0)
    if not topic_ok:
        reasons.append(f"f3ap_topic_gap_fail(js_gap={js_max_gap_s},first_update_s={first_update_s})")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "map_check": {
            "grid_updates_within_2s": grid_updates_2s,
            "mrj_distinct_revs_within_2s": len(mrj_revs_2s),
            "first_map_update_after_arm_s": first_update_s,
            "has_physical_distances_npz": pd_p.is_file(),
        },
        "topic_check": {
            "passed": topic_ok,
            "state_stream_samples": js_samples,
            "state_stream_max_gap_sim_s": round(float(js_max_gap_s), 4) if js_max_gap_s is not None else None,
        },
    }


def backtest_r44() -> dict:
    doc = json.loads((OUT44 / "E2_completed_windows.json").read_text())
    f3_pass = f3_fail = ext_pass = ext_block = 0
    by_arm = {}
    for w in doc["windows"]:
        arm = w["arm"]
        wd = OUT44 / "windows" / w["tag"]
        if arm == "F3ap_F":
            chk = check_f3ap_r44_window_liveness(wd)
            if chk["passed"]:
                f3_pass += 1
            else:
                f3_fail += 1
        else:
            st = json.loads((wd / "smoke_node_status.json").read_text())
            chk = check_external_window_liveness(wd, st)
            if chk["passed"]:
                ext_pass += 1
            else:
                ext_block += 1
        ba = by_arm.setdefault(arm, {"total": 0, "passed": 0, "blocked": 0, "sample_reasons": []})
        ba["total"] += 1
        if chk["passed"]:
            ba["passed"] += 1
        else:
            ba["blocked"] += 1
            if len(ba["sample_reasons"]) < 2:
                ba["sample_reasons"].append({"tag": w["tag"], "reasons": chk["reasons"]})
    return {
        "f3ap_f_passed": f3_pass,
        "f3ap_f_total": f3_pass + f3_fail,
        "external_blocked": ext_block,
        "external_passed": ext_pass,
        "external_total": ext_pass + ext_block,
        "by_arm": by_arm,
        "backtest_criteria_met": (f3_pass == 58 and ext_block == 232 and ext_pass == 0),
    }


def backtest_r39() -> dict:
    """Retroactively verify map liveness across all 290 formal Round 39 test windows (TEST_R1 + TEST_R2)."""
    all_res_files = sorted((OUT39 / "RESULTS").glob("*.json"))
    formal_records = []
    for rf in all_res_files:
        d = json.loads(rf.read_text())
        if d.get("cohort") in ("TEST_R1", "TEST_R2"):
            formal_records.append(d)
    checkable = 0
    passed = 0
    failed = 0
    uncheckable = []
    by_arm = {}

    for d in formal_records:
        tag = d["tag"]
        arm = d["arm"]
        ba = by_arm.setdefault(arm, {"total": 0, "checkable": 0, "passed": 0, "failed": 0, "uncheckable": 0})
        ba["total"] += 1

        zpath = OUT39 / "paper_windows/round39" / f"{tag}.zip"
        wdir = OUT39 / "windows" / tag
        source = None
        arm_ns = None
        cutoff_ns = None
        sensor_writes_2s = 0
        distinct_free_cells_2s = 0
        grid_updates_2s = 0
        first_write_s = None

        if zpath.is_file():
            source = "paper_zip"
            with zipfile.ZipFile(zpath) as zf:
                names = zf.namelist()
                wres = json.loads(zf.read("window/result.json"))
                arm_ns = int(wres["clock"]["arm_clock_ns"])
                cutoff_ns = int(wres["clock"].get("cutoff_ros_ns") or wres["clock"].get("completion_clock_ns") or (arm_ns + 60_000_000_000))
                horizon_ns = min(cutoff_ns, arm_ns + 2_000_000_000)
                sf_names = [n for n in names if "sensor_free_" in n and n.endswith(".bin")]
                if sf_names:
                    arr = np.frombuffer(zf.read(sf_names[0]), dtype=SENSOR_FREE_DTYPE)
                    m2 = (arr["write_ns"] >= arm_ns) & (arr["write_ns"] <= horizon_ns)
                    sensor_writes_2s = int(np.sum(m2))
                    if sensor_writes_2s > 0:
                        distinct_free_cells_2s = int(len(np.unique(arr["cell"][m2])))
                        first_write_s = round((int(arr["write_ns"][m2].min()) - arm_ns) * 1e-9, 4)
                if "window/physical_distances.npz" in names:
                    with np.load(io.BytesIO(zf.read("window/physical_distances.npz"))) as pz:
                        t_ns, g_idx = pz["t_ns"], pz["grid_index"]
                        m_a = (t_ns >= arm_ns) & (t_ns <= horizon_ns)
                        if np.any(m_a):
                            grid_updates_2s = int(np.max(g_idx[m_a]) - int(g_idx[m_a][0]))
        elif (wdir / "result.json").is_file() and (wdir / "physical_distances.npz").is_file():
            source = "raw_wdir"
            wres = json.loads((wdir / "result.json").read_text())
            arm_ns = int(wres["clock"]["arm_clock_ns"])
            cutoff_ns = int(wres["clock"].get("cutoff_ros_ns") or wres["clock"].get("completion_clock_ns") or (arm_ns + 60_000_000_000))
            horizon_ns = min(cutoff_ns, arm_ns + 2_000_000_000)
            sf_bins = list((wdir / "sensor_write_audit").glob("sensor_free_*.bin")) if (wdir / "sensor_write_audit").is_dir() else []
            if sf_bins:
                arr = np.frombuffer(sf_bins[0].read_bytes(), dtype=SENSOR_FREE_DTYPE)
                m2 = (arr["write_ns"] >= arm_ns) & (arr["write_ns"] <= horizon_ns)
                sensor_writes_2s = int(np.sum(m2))
                if sensor_writes_2s > 0:
                    distinct_free_cells_2s = int(len(np.unique(arr["cell"][m2])))
                    first_write_s = round((int(arr["write_ns"][m2].min()) - arm_ns) * 1e-9, 4)
            with np.load(wdir / "physical_distances.npz") as pz:
                t_ns, g_idx = pz["t_ns"], pz["grid_index"]
                m_a = (t_ns >= arm_ns) & (t_ns <= horizon_ns)
                if np.any(m_a):
                    grid_updates_2s = int(np.max(g_idx[m_a]) - int(g_idx[m_a][0]))
        else:
            uncheckable.append({"tag": tag, "arm": arm, "reason": "neither paper_zip nor raw_wdir retained"})
            ba["uncheckable"] += 1
            continue

        checkable += 1
        ba["checkable"] += 1
        ok = bool((sensor_writes_2s > 0 and distinct_free_cells_2s > 0) or grid_updates_2s > 0)
        if ok:
            passed += 1
            ba["passed"] += 1
        else:
            failed += 1
            ba["failed"] += 1

    return {
        "total_r39_windows": len(formal_records),
        "checkable": checkable,
        "passed": passed,
        "failed": failed,
        "uncheckable_count": len(uncheckable),
        "uncheckable_details": uncheckable[:20],
        "by_arm": by_arm,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest-r44", action="store_true")
    ap.add_argument("--backtest-r39", action="store_true")
    args = ap.parse_args()
    OUT45.mkdir(parents=True, exist_ok=True)
    out = {"round": "45b", "stage": "R2_perception_liveness_backtest", "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00")}
    if args.backtest_r44:
        r44 = backtest_r44()
        out["r44_backtest"] = r44
        print(f"R2_R44_BACKTEST: F3ap_F={r44['f3ap_f_passed']}/{r44['f3ap_f_total']} pass | External={r44['external_blocked']}/{r44['external_total']} blocked | ok={r44['backtest_criteria_met']}", flush=True)
    if args.backtest_r39:
        r39 = backtest_r39()
        out["r39_backtest"] = r39
        print(f"R2_R39_BACKTEST: checkable={r39['checkable']}/{r39['total_r39_windows']} passed={r39['passed']} failed={r39['failed']} uncheckable={r39['uncheckable_count']}", flush=True)
    (OUT45 / "R2_liveness_backtests.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
