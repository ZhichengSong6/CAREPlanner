#!/usr/bin/env python3
"""Round 45b R4: Generate & seal NEW 5-arm x 58-window (290w) interleaved schedule for Round 46 formal comparison.

Does NOT launch any test windows. Uses new seed 2026121946 and R3-selected NBT-2C+3A.
"""
from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

STUDY = Path("/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
OUT45 = STUDY / "viscdf_round45"
FROZEN_29_P = STUDY / "viscdf_round41/P0/test_29_start_goal_frozen.json"
BJT = timezone(timedelta(hours=8))

SEED_R46 = 2026121946
SCHEDULE_NAME = "formal_5arm_290_r46"

ARMS = [
    ("F3ap_F", "f3ap_f", {"profile": "f3ap-fast-runtime", "full_window_60s": True}),
    ("NBT_2C3A", "renz_nbt", {"unknown_mode": "A", "tof_mode": "C", "poi_mode": "A", "full_window_60s": True}),
    ("Borelli_2A3A", "borelli_2024", {"unknown_mode": "A", "margin_mode": "A", "goal_mode": "A", "full_window_60s": True}),
    ("NBT_Contract_1B2C3A", "renz_nbt", {"unknown_mode": "B", "tof_mode": "C", "poi_mode": "A", "full_window_60s": True}),
    ("Borelli_Contract_1D2A3A", "borelli_2024", {"unknown_mode": "D", "margin_mode": "A", "goal_mode": "A", "full_window_60s": True}),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    f29 = json.loads(FROZEN_29_P.read_text())
    scenes = f29["scenes"]
    assert len(scenes) == 29, f"Expected 29 scenes, got {len(scenes)}"

    rng = random.Random(SEED_R46)
    jobs = []
    for rep in (1, 2):
        rep_jobs = []
        for sc in scenes:
            sid = int(sc["scene_index"])
            case = str(sc["case"])
            strat = str(sc["difficulty_stratum"])
            verdict = str(sc["goal_gate_verdict"])
            for arm_name, method, cfg in ARMS:
                rep_jobs.append({
                    "repeat": rep,
                    "scene_index": sid,
                    "case": case,
                    "difficulty_stratum": strat,
                    "arm": arm_name,
                    "method": method,
                    "config": dict(cfg),
                    "goal_gate_verdict": verdict,
                    "tag": f"r46_{SCHEDULE_NAME}_{arm_name.lower()}_sc{sid:02d}_r{rep}",
                })
        rng.shuffle(rep_jobs)
        jobs.extend(rep_jobs)

    for idx, j in enumerate(jobs, 1):
        j["slot"] = idx

    jobs_sha = hashlib.sha256(json.dumps(jobs, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    sched = {
        "schedule_name": SCHEDULE_NAME,
        "sealed_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "seed": SEED_R46,
        "arms": [a[0] for a in ARMS],
        "n_arms": len(ARMS),
        "n_scenes": len(scenes),
        "n_repeats": 2,
        "total_windows": len(jobs),
        "unified_termination_rule": "full_60s_sim_window_all_arms",
        "source_frozen_29_sha256": sha256_file(FROZEN_29_P),
        "jobs_sha256": jobs_sha,
        "runtime_estimate_hours": {
            "f3ap_f_58w_h": 4.96,
            "nbt_2c3a_58w_h": 2.89,
            "borelli_2a3a_58w_h": 2.81,
            "nbt_contract_1b2c3a_58w_h": 3.17,
            "borelli_contract_1d2a3a_58w_h": 3.53,
            "total_est_h": 17.36,
            "range_h": "16-19 h",
        },
        "disk_estimate_gb": {
            "baseline_disk_v2_gb": 86.16,
            "f3ap_f_58w_retained_gb": 0.45,
            "external_232w_compact_retained_gb": 0.58,
            "steady_end_gb": 87.19,
            "single_window_transient_gb": 3.80,
            "peak_est_gb": 90.99,
            "note": "Compact external retention keeps js_trace.npz + map_grids.npz + contacts.csv + confidence_map.log + liveness_receipt.json (~2.5 MB/w) and excludes 188 MB raw contacts.pbstream.",
        },
        "jobs": jobs,
    }
    sched_dir = OUT45 / "schedules"
    sched_dir.mkdir(parents=True, exist_ok=True)
    out_p = sched_dir / f"{SCHEDULE_NAME}_schedule.json"
    out_p.write_text(json.dumps(sched, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fsha = sha256_file(out_p)
    print(f"R46_SCHEDULE_SEALED path={out_p} windows={len(jobs)} seed={SEED_R46} sha256={fsha}", flush=True)


if __name__ == "__main__":
    main()
