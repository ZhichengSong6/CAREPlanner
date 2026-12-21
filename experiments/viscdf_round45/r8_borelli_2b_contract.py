#!/usr/bin/env python3
"""Round 45c R8: Borelli Contract Intermediate Margin (Bor-1D+2B+3A, d_min=0.05, delta=0.10) on 10 GEN-dev scenes.

Strictly 10 GEN-dev scenes ONLY (identical to R3 contract stage, ZERO test scenes, ZERO edits to frozen code).
Evaluates R8 selection rule across R3's Bor-1D+2A+3A, R8's Bor-1D+2B+3A, and R3's Bor-1D+2C+3A:
  - Filter to variants with 0/10 windows violating center-contract (UNKNOWN < 5 mm)
  - Pick highest arrival -> fewest contacts -> shortest median arrival time
  - Fallback to 2A if 2B violates center-contract.
"""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT45 = STUDY / "viscdf_round45"
R8_DIR = OUT45 / "R8_borelli_2b"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(WT / "experiments/viscdf_round43"))
sys.path.insert(0, str(WT / "experiments/viscdf_round45"))

import r43_dev_runner as r43
import r3_dev_reselection as r3


def bjt_now() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00")


def main() -> None:
    R8_DIR.mkdir(parents=True, exist_ok=True)
    # Redirect r3.R3_DIR to R8_DIR so windows and summaries stay cleanly isolated under R8_borelli_2b
    r3.R3_DIR = R8_DIR
    scenes = r43.load_10_gen_dev_scenes()
    layouts = sorted(scenes.keys())
    assert len(layouts) == 10, f"Expected 10 GEN-dev layouts, got {len(layouts)}"

    jobs = []
    for lay in layouts:
        jobs.append({
            "stage": "R8_2B",
            "tag": f"r45c_r8_bor_1d2b3a_sc{lay:02d}_r1",
            "combo": "Bor-1D+2B+3A",
            "method": "borelli_2024",
            "layout": lay,
            "scene": f"sc{lay:02d}",
            "repeat": 1,
            "difficulty": scenes[lay]["difficulty"],
            "config": {"unknown_mode": "D", "margin_mode": "B", "goal_mode": "A"},
        })
    rng = random.Random(2026122108)
    rng.shuffle(jobs)

    t0_str = bjt_now()
    print(f"=== Round 45c R8 Bor-1D+2B+3A Start ({t0_str}, 10 dev windows) ===", flush=True)
    rows = []
    for idx, job in enumerate(jobs, 1):
        res = r3.run_one_dev_window(job, scenes, window_s=60.0)
        rows.append(res)
        o = res["outcome"]
        lv = (res.get("liveness_gate") or {}).get("passed")
        print(
            f"[R8_2B {idx:02d}/10] Bor-1D+2B+3A sc{job['layout']:02d} r1 | "
            f"succ={o['success']} cont={o['contact']} stuck={o['stuck']} "
            f"unk5={o['unk_below_5mm']} unk_min={o['unknown_min_signed_mm']}mm "
            f"sdf_min={o['unk_union_sdf_min_mm']}mm live={'OK' if lv else 'FAIL'} "
            f"wall={res['total_wall_s']}s disk={r43.disk_v2_gb():.2f}GB",
            flush=True,
        )

    st_2b = r3.rank_combos_v2(rows, ["Bor-1D+2B+3A"])[0]
    r3_sum = json.loads((OUT45 / "R3_dev/R3_summary.json").read_text())
    r3_bor = {x["combo"]: x for x in r3_sum["contract_stats"] if x["combo"].startswith("Bor-1D+")}
    all_bor = {
        "Bor-1D+2A+3A": r3_bor["Bor-1D+2A+3A"],
        "Bor-1D+2B+3A": st_2b,
        "Bor-1D+2C+3A": r3_bor["Bor-1D+2C+3A"],
    }

    # Exact R8 selection rule:
    # Only variants with center unk_lt_5mm == 0 -> max success -> min contact -> min median arrival
    # Fallback to Bor-1D+2A+3A if 2B also fails center constraint.
    compliant = [v for v in all_bor.values() if int(v["unk_lt_5mm"]) == 0]
    if compliant:
        compliant.sort(
            key=lambda x: (
                -int(x["success"]),
                int(x["contact"]),
                float("inf") if x["median_arrival_s"] is None else float(x["median_arrival_s"]),
                x["combo"],
            )
        )
        selected = compliant[0]["combo"]
    else:
        selected = "Bor-1D+2A+3A"

    out = {
        "round": "45c",
        "stage": "R8_borelli_2b_contract",
        "started_beijing": t0_str,
        "finished_beijing": bjt_now(),
        "total_windows": len(rows),
        "liveness_passed": sum(1 for r in rows if (r.get("liveness_gate") or {}).get("passed")),
        "bor_2b_stats": st_2b,
        "all_borelli_contract_comparison": all_bor,
        "compliant_variants_unk5_eq_0": [v["combo"] for v in compliant],
        "selected_borelli_contract": selected,
        "disk_v2_end_gb": r43.disk_v2_gb(),
        "windows": rows,
    }
    out_p = R8_DIR / "R8_summary.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"=== R8 COMPLETE | Bor-1D+2B+3A: succ={st_2b['success']}/10 cont={st_2b['contact']}/10 "
        f"stuck={st_2b['stuck']}/10 unk5={st_2b['unk_lt_5mm']}/10 "
        f"sdf={st_2b['unk_union_sdf_min_mm_med']}/{st_2b['unk_union_sdf_min_mm_worst']}mm "
        f"| SELECTED={selected} | disk={out['disk_v2_end_gb']:.3f}GB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
