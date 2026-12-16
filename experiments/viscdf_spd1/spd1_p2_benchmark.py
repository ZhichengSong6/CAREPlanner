#!/usr/bin/env python3
"""SPD-1 P2 orchestrator: runs all 5 offline configs on all 340 F3a' calls and computes V1 parity.

Configs:
  1. CPU-12 (reference: ncdf_l4c, cpu, default 12 threads, unpinned)
  2. CPU-2-pin (ncdf_l4c, cpu, 2 threads, taskset -c 12,14)
  3. CPU-4-pin (ncdf_l4c, cpu, 4 threads, taskset -c 8,10,12,14)
  4. GPU+CPU2-pin (viscdf, cuda, NVIDIA_TF32_OVERRIDE=0, 2 threads, taskset -c 12,14)
  5. GPU+CPU4-pin (viscdf, cuda, NVIDIA_TF32_OVERRIDE=0, 4 threads, taskset -c 8,10,12,14)
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

WT = Path("/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26")
STUDY = Path("/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
OUT_P2 = STUDY / "viscdf_spd1" / "P2"
CALLS_JSON = OUT_P2 / "r39_f3ap_340_calls.json"
WORKER = WT / "experiments/viscdf_spd1/spd1_p2_replay_worker.py"

NCDF_PY = "/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python"
VISCDF_PY = "/home/zhicheng/miniconda3/envs/viscdf/bin/python"

CONFIGS = [
    dict(name="CPU-12", py=NCDF_PY, device="cpu", threads=12, cpu_list=None, tf32=None),
    dict(name="CPU-1-pin", py=NCDF_PY, device="cpu", threads=1, cpu_list="12,14", tf32=None),
    dict(name="CPU-2-pin", py=NCDF_PY, device="cpu", threads=2, cpu_list="12,14", tf32=None),
    dict(name="CPU-4-pin", py=NCDF_PY, device="cpu", threads=4, cpu_list="8,10,12,14", tf32=None),
    dict(name="GPU+CPU1-pin", py=VISCDF_PY, device="cuda", threads=1, cpu_list="12,14", tf32="0"),
    dict(name="GPU+CPU2-pin", py=VISCDF_PY, device="cuda", threads=2, cpu_list="12,14", tf32="0"),
    dict(name="GPU+CPU4-pin", py=VISCDF_PY, device="cuda", threads=4, cpu_list="8,10,12,14", tf32="0"),
]


def run_config(cfg: Dict[str, Any], out_json: Path, limit: int = 0) -> Dict[str, Any]:
    env = dict(os.environ)
    if cfg["threads"] and cfg["name"] != "CPU-12":
        t = str(cfg["threads"])
        env["OMP_NUM_THREADS"] = t
        env["MKL_NUM_THREADS"] = t
        env["OPENBLAS_NUM_THREADS"] = t
        env["NUMEXPR_NUM_THREADS"] = t
    else:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.pop(k, None)
    if cfg["tf32"] is not None:
        env["NVIDIA_TF32_OVERRIDE"] = cfg["tf32"]
    else:
        env.pop("NVIDIA_TF32_OVERRIDE", None)

    cmd: List[str] = []
    if cfg["cpu_list"]:
        cmd.extend(["taskset", "-c", cfg["cpu_list"]])
    cmd.extend([
        cfg["py"], str(WORKER),
        "--calls-json", str(CALLS_JSON),
        "--out-json", str(out_json),
        "--config-name", cfg["name"],
        "--device", cfg["device"],
        "--threads", str(cfg["threads"]),
    ])
    if limit > 0:
        cmd.extend(["--limit", str(limit)])
    subprocess.run(cmd, env=env, check=True)
    return json.loads(out_json.read_text())


def compare_against_ref(ref: Dict[str, Any], cand: Dict[str, Any]) -> Dict[str, Any]:
    ref_rows = {r["global_idx"]: r for r in ref["rows"]}
    cand_rows = {r["global_idx"]: r for r in cand["rows"]}
    idxs = sorted(ref_rows.keys())
    n = len(idxs)

    max_branch_dq = 0.0
    first_same = 0
    final_same = 0
    final_le_1e3 = 0
    diffs = []
    all_diffs_pass_fov_los = True

    for idx in idxs:
        rr = ref_rows[idx]
        cr = cand_rows[idx]

        # Compare matching attempted branches
        cb_by_sid = {b["sensor_id"]: b for b in cr["branches"]}
        for rb in rr["branches"]:
            cb = cb_by_sid.get(rb["sensor_id"])
            if cb is not None:
                dq = float(np.max(np.abs(np.asarray(rb["q_candidate"]) - np.asarray(cb["q_candidate"]))))
                if dq > max_branch_dq:
                    max_branch_dq = dq

        # First accepted branch parity (sensor same AND max|dq| <= 1e-3, or both none)
        if rr["first_acc_sensor_id"] == cr["first_acc_sensor_id"]:
            if rr["first_acc_q_vis"] is None and cr["first_acc_q_vis"] is None:
                first_same += 1
            elif rr["first_acc_q_vis"] is not None and cr["first_acc_q_vis"] is not None:
                dq1 = float(np.max(np.abs(np.asarray(rr["first_acc_q_vis"]) - np.asarray(cr["first_acc_q_vis"]))))
                if dq1 <= 1e-3:
                    first_same += 1

        # Final selected viewpoint parity
        if rr["selected_q_vis"] is None and cr["selected_q_vis"] is None:
            final_same += 1
            final_le_1e3 += 1
        elif rr["selected_q_vis"] is not None and cr["selected_q_vis"] is not None:
            dq_f = float(np.max(np.abs(np.asarray(rr["selected_q_vis"]) - np.asarray(cr["selected_q_vis"]))))
            l2_f = float(np.linalg.norm(np.asarray(rr["selected_q_vis"]) - np.asarray(cr["selected_q_vis"])))
            if dq_f <= 1e-3:
                final_le_1e3 += 1
                if rr["selected_sensor_id"] == cr["selected_sensor_id"]:
                    final_same += 1
                else:
                    # sensor differed despite small q diff (rare)
                    diffs.append({
                        "global_idx": idx, "tag": rr["tag"], "scene": rr["scene"],
                        "ref_sid": rr["selected_sensor_id"], "cand_sid": cr["selected_sensor_id"],
                        "linf_dq_rad": round(dq_f, 6), "l2_dq_rad": round(l2_f, 6),
                        "score_diff": round(abs((cr["selected_final_score"] or 0.0) - (rr["selected_final_score"] or 0.0)), 6),
                        "cand_accepted_fov_los": cr["accepted"],
                    })
            else:
                if not cr["accepted"]:
                    all_diffs_pass_fov_los = False
                diffs.append({
                    "global_idx": idx, "tag": rr["tag"], "scene": rr["scene"],
                    "ref_sid": rr["selected_sensor_id"], "cand_sid": cr["selected_sensor_id"],
                    "linf_dq_rad": round(dq_f, 6), "l2_dq_rad": round(l2_f, 6),
                    "score_diff": round(abs((cr["selected_final_score"] or 0.0) - (rr["selected_final_score"] or 0.0)), 6),
                    "union_min_diff": round(abs((cr["final_union_min"] or 0.0) - (rr["final_union_min"] or 0.0)), 6),
                    "cand_accepted_fov_los": cr["accepted"],
                })
        else:
            all_diffs_pass_fov_los = False
            diffs.append({
                "global_idx": idx, "tag": rr["tag"], "scene": rr["scene"],
                "ref_sid": rr["selected_sensor_id"], "cand_sid": cr["selected_sensor_id"],
                "linf_dq_rad": None, "l2_dq_rad": None, "score_diff": None,
                "cand_accepted_fov_los": cr["accepted"],
            })

    diff_dqs = [d["linf_dq_rad"] for d in diffs if d["linf_dq_rad"] is not None]
    diff_scores = [d["score_diff"] for d in diffs if d["score_diff"] is not None]

    return {
        "config_name": cand["config_name"],
        "n_calls": n,
        "wall_p50_s": cand["wall_p50_s"],
        "wall_p95_s": cand["wall_p95_s"],
        "wall_max_s": cand["wall_max_s"],
        "wall_mean_s": cand["wall_mean_s"],
        "max_branch_dq_rad": round(max_branch_dq, 7),
        "first_branch_same_pct": round(100.0 * first_same / n, 2),
        "final_same_pct": round(100.0 * final_same / n, 2),
        "final_le_1e3_pct": round(100.0 * final_le_1e3 / n, 2),
        "n_final_diffs": len(diffs),
        "all_diffs_pass_fov_los": all_diffs_pass_fov_los,
        "diff_linf_dq_max": round(max(diff_dqs), 6) if diff_dqs else 0.0,
        "diff_linf_dq_median": round(float(np.median(diff_dqs)), 6) if diff_dqs else 0.0,
        "diff_score_max": round(max(diff_scores), 6) if diff_scores else 0.0,
        "diff_score_median": round(float(np.median(diff_scores)), 6) if diff_scores else 0.0,
        "v1_pass": bool((100.0 * final_le_1e3 / n) >= 95.0 and all_diffs_pass_fov_los),
        "diffs": diffs[:25],
    }


def main() -> None:
    OUT_P2.mkdir(parents=True, exist_ok=True)
    raw_results = {}
    for cfg in CONFIGS:
        out_p = OUT_P2 / f"replay340_{cfg['name'].replace('+', '_')}.json"
        if out_p.is_file():
            raw_results[cfg["name"]] = json.loads(out_p.read_text())
            print(f"[REUSE] {cfg['name']} from {out_p.name}")
        else:
            raw_results[cfg["name"]] = run_config(cfg, out_p)

    ref = raw_results["CPU-12"]
    table = []
    for cfg in CONFIGS:
        name = cfg["name"]
        row = compare_against_ref(ref, raw_results[name])
        table.append(row)

    summary = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory)",
        "n_calls": ref["n_calls"],
        "reference": "CPU-12",
        "table": table,
    }
    (OUT_P2 / "P2_340_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print("\n=== P2 340-CALL OFFLINE TABLE ===")
    for r in table:
        print(
            f"  {r['config_name']:14s} | p50/p95/max={r['wall_p50_s']:.3f}/{r['wall_p95_s']:.3f}/{r['wall_max_s']:.3f}s | "
            f"max|dq|={r['max_branch_dq_rad']:.2e} | 1st={r['first_branch_same_pct']:6.2f}% | "
            f"final={r['final_same_pct']:6.2f}% (<=1e-3:{r['final_le_1e3_pct']:6.2f}%) | "
            f"diffs={r['n_final_diffs']} fov_ok={r['all_diffs_pass_fov_los']} d_dq={r['diff_linf_dq_max']:.4f} d_sc={r['diff_score_max']:.4f} | V1={r['v1_pass']}"
        )


if __name__ == "__main__":
    main()
