#!/usr/bin/env python3
"""SPD-1 P2 step 1: Extract all 340 F3a' viewpoint-generation calls from Round 39 records.

Reuses the exact call segmentation verified in WAIT-2 (wait2_x0_x1_x4.py) and attaches
frozen clamped q_task for each test scene from Round 41 P0 archive.
Read-only on Round 39 records; labeled 揭盲后探索性 (post_unblinding_exploratory).
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path

WT = Path("/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26")
STUDY = Path("/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
OUT_P2 = STUDY / "viscdf_spd1" / "P2"
FROZEN_GOALS = STUDY / "viscdf_round41/P0/test_29_start_goal_frozen.json"
R39_RAW_DIR = STUDY / "viscdf_round39/windows"

sys.path.insert(0, str(WT / "experiments/viscdf_wait2"))
import wait2_x0_x1_x4 as w2  # noqa: E402


def main() -> None:
    OUT_P2.mkdir(parents=True, exist_ok=True)
    fg = json.loads(FROZEN_GOALS.read_text())
    goals_by_scene = {
        int(sc["scene_index"]): [float(x) for x in sc["q_goal_eval"]]
        for sc in fg["scenes"]
    }

    target_rows = []
    for rep in (1, 2):
        reg = json.loads((R39_RAW_DIR / f"preregistration_TEST_R{rep}.json").read_text())
        for r in reg["rows"]:
            if r["user_stack"] == "F3ap":
                tag = f"c642{r['group']}{r['case']}e{r['repeat']}"
                target_rows.append({
                    "tag": tag,
                    "arm": "F3ap",
                    "scene": int(r["generated_scene_index"]),
                    "repeat": rep,
                    "stratum": r.get("difficulty_stratum", ""),
                })
    assert len(target_rows) == 58, len(target_rows)

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        wins = list(ex.map(w2.analyze_window, target_rows))

    all_calls = []
    kinds = {}
    for w in wins:
        sc = int(w["scene"])
        qt = goals_by_scene[sc]
        for c in w["calls"]:
            kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
            all_calls.append({
                "global_idx": len(all_calls),
                "tag": c["tag"],
                "scene": sc,
                "repeat": c["repeat"],
                "call_idx": c["call_idx"],
                "kind": c["kind"],
                "points_xyz": c["points_xyz"],
                "q_seed": c["q_seed"],
                "q_task": qt,
                "online_wall_s": c["wall_dur_s"],
                "online_sim_s": c["sim_dur_s"],
                "online_model_wall_s": c["model_wall_s"],
                "online_sel_sensor": c["online_sel_sensor"],
                "online_sel_q": c["online_sel_q"],
                "n_queries": c["n_queries"],
                "n_filters": c["n_filters"],
            })

    out_path = OUT_P2 / "r39_f3ap_340_calls.json"
    out_path.write_text(json.dumps({
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory)",
        "n_windows": len(wins),
        "n_calls": len(all_calls),
        "kinds": kinds,
        "calls": all_calls,
    }, indent=2) + "\n")
    print(f"Extracted {len(all_calls)} F3a' calls across {len(wins)} windows; kinds={kinds}; valid_pts={sum(1 for c in all_calls if c['points_xyz'] and len(c['q_seed'])==7)}")


if __name__ == "__main__":
    main()
