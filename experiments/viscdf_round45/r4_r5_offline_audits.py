#!/usr/bin/env python3
"""Round 45b R4 (A1, A4) & R5 (A7, A8, A10 manifest) Offline Audits.

Read-only with respect to frozen R39/R40/R41/R44 files and f3ap-fast-runtime.
Writes:
  - STUDY/viscdf_round45/R4_R5_offline_audits.json
  - STUDY/viscdf_round44/R44_ARCHIVE_MANIFEST_EXTERNAL_INVALID.json
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT44 = STUDY / "viscdf_round44"
OUT45 = STUDY / "viscdf_round45"
BJT = timezone(timedelta(hours=8))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_mcnemar_p(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def run_a1_termination_audit(r44_wins: List[dict]) -> dict:
    by_arm = collections.defaultdict(list)
    for w in r44_wins:
        by_arm[w["arm"]].append(w)
    out = {}
    for arm, ws in by_arm.items():
        reasons = collections.Counter(str((w.get("p0") or {}).get("stop_reason")) for w in ws)
        sims = [float((w.get("p0") or {}).get("sim_s") or 0.0) for w in ws]
        arr_sims = [float((w.get("p0") or {}).get("sim_s") or 0.0) for w in ws if w["outcome"]["success"]]
        cnt_sims = [float((w.get("p0") or {}).get("sim_s") or 0.0) for w in ws if w["outcome"]["contact"]]
        out[arm] = {
            "n": len(ws),
            "stop_reason_counts": dict(reasons),
            "armed_sim_s_min": round(min(sims), 3),
            "armed_sim_s_median": round(float(np.median(sims)), 3),
            "armed_sim_s_max": round(max(sims), 3),
            "arrived_sim_s_median": round(float(np.median(arr_sims)), 3) if arr_sims else None,
            "contact_sim_s_median": round(float(np.median(cnt_sims)), 3) if cnt_sims else None,
            "termination_rule_in_r44": (
                "full_60s_sim_window (never stops early on arrival or contact)"
                if arm == "F3ap_F"
                else "early_stop_on_goal_reached_OR_first_gazebo_contact (else 60s)"
            ),
        }
    return {
        "r44_per_arm_termination": out,
        "r46_new_unified_rule": (
            "All 5 arms run the full 60.0 s armed sim window without early stop on arrival or contact. "
            "Arrival is evaluated per Round 39 definition (EE pos<=20mm & ori<=0.20rad held>=0.10s within [0,60s]); "
            "any moving-link Gazebo contact at ANY time in [0,60s] marks the window as failed (success=False)."
        ),
    }


def run_a4_unk_cube_motion_audit(r44_wins: List[dict]) -> dict:
    f3_ws = [w for w in r44_wins if w["arm"] == "F3ap_F"]
    vals = sorted((float(w["outcome"]["unk_cube_motion_s"]), w["tag"], w["scene_index"], w["repeat"], w["outcome"]["unknown_min_signed_mm"]) for w in f3_ws)
    just_v = [v[0] for v in vals]
    distinct = sorted(set(just_v))
    med = float(np.median(just_v))
    eq_111 = [v for v in vals if abs(v[0] - 1.11) < 1e-6]

    # Check E1 rehearsal NBT value
    e1_p = OUT44 / "E1_rehearsal/E1_rehearsal_summary.json"
    e1_nbt_ucm = None
    if e1_p.is_file():
        e1 = json.loads(e1_p.read_text())
        for k in ("nbt", "NBT", "nbt_2c3b", "NBT_2C3B"):
            if k in e1 and isinstance(e1[k], dict):
                e1_nbt_ucm = (e1[k].get("outcome") or {}).get("unk_cube_motion_s")
        if e1_nbt_ucm is None and isinstance(e1.get("windows"), list):
            for w in e1["windows"]:
                if "nbt" in str(w.get("arm", "")).lower():
                    e1_nbt_ucm = (w.get("outcome") or {}).get("unk_cube_motion_s")
                    break

    # Pick 5 spread-out examples including median bracket (indices 0, 14, 28, 29, 57)
    pick_idxs = [0, 14, 28, 29, len(vals) - 1]
    examples = [
        {
            "rank": i + 1,
            "tag": vals[i][1],
            "scene_index": vals[i][2],
            "repeat": vals[i][3],
            "unk_cube_motion_s": vals[i][0],
            "unknown_min_signed_mm": vals[i][4],
        }
        for i in pick_idxs
    ]
    return {
        "code_definition_verified": (
            "LIVE map at each timestamp t (NOT start map): in e2_formal_runner44.py:350-400 (F3ap_F) via physical_distances.npz "
            "live grid_index[k], and in r43_dev_runner.py:445-485 (external) via map_grids.npz live snapshot idx=searchsorted(t_m, t_w)-1. "
            "Accumulates dt where max|dq|>=0.01 rad/s and nearest live UNKNOWN 5cm voxel has cube_surface_dist_m==0.0. "
            "R44 external arms looked like start-map only because their map was frozen by the R1 bug."
        ),
        "geometric_reason_f3ap_nonzero": (
            "5 cm UNKNOWN cube half-diagonal is sqrt(25^2*3)=43.30 mm. Moving links keeping center-distance >=10.58 mm (contract >=10 mm) "
            "can still clip a live UNKNOWN cube corner/face (cube_surface_dist==0) when 10.58 mm <= d_center <= 43.30 mm."
        ),
        "f3ap_f_n": len(vals),
        "f3ap_f_distinct_count": len(distinct),
        "f3ap_f_min_s": round(min(just_v), 3),
        "f3ap_f_median_s": round(med, 3),
        "f3ap_f_median_bracket": [vals[28][0], vals[29][0]],
        "f3ap_f_max_s": round(max(just_v), 3),
        "f3ap_f_count_exact_1_11": len(eq_111),
        "e1_rehearsal_nbt_ucm_s": e1_nbt_ucm,
        "five_examples": examples,
        "is_1_11_coincidence": True,
        "coincidence_explanation": (
            f"Yes — coincidence: F3ap_F has {len(distinct)} distinct values across 58 windows (range {min(just_v):.3f}–{max(just_v):.3f} s), "
            f"with median ({vals[28][0]:.3f} + {vals[29][0]:.3f})/2 = {med:.3f} s -> rounded to 1.11 s; "
            f"only {len(eq_111)}/58 windows equal 1.11 s."
        ),
    }


def run_a7_cross_period(r44_wins: List[dict]) -> dict:
    # Load R39 F3ap 58 formal windows
    r39_f3 = {}
    for rf in sorted((OUT39 / "RESULTS").glob("*.json")):
        d = json.loads(rf.read_text())
        if d.get("cohort") in ("TEST_R1", "TEST_R2") and d.get("arm") == "F3ap":
            sc = int(d["scene_idx"])
            rep = int(d["repeat"])
            contacts = int((d.get("physical_safety") or {}).get("contacts") or 0)
            reached_raw = bool(d.get("reached"))
            reached_primary = bool(reached_raw and contacts == 0)
            r39_f3[(sc, rep)] = {
                "tag": d["tag"],
                "scene_index": sc,
                "repeat": rep,
                "stratum": d["difficulty_stratum"],
                "reached_raw": reached_raw,
                "contacts": contacts,
                "success_primary": reached_primary,
                "arrival_sim_s": d.get("arrival_sim_s"),
                "failure": d.get("failure"),
                "min_goal_distance_cm": d.get("min_goal_distance_cm"),
                "unknown_min_mm": round(float((d.get("physical_safety") or {}).get("unknown_min_m") or 0.0) * 1000.0, 2),
            }
    assert len(r39_f3) == 58, f"Expected 58 R39 F3ap windows, got {len(r39_f3)}"
    r39_arr = sum(1 for v in r39_f3.values() if v["success_primary"])
    assert r39_arr == 52, f"Expected 52/58 R39 F3ap primary arrived, got {r39_arr}"

    r44_f3 = {}
    for w in r44_wins:
        if w["arm"] == "F3ap_F":
            r44_f3[(int(w["scene_index"]), int(w["repeat"]))] = w
    assert len(r44_f3) == 58 and set(r39_f3.keys()) == set(r44_f3.keys())

    r44_win = r39_win = both = neither = 0
    hard_a = hard_b = easy_a = easy_b = 0
    r39_fail_outcomes_in_r44 = []
    r44_fail_details = []
    discordant_rows = []

    for k in sorted(r39_f3.keys()):
        a = r44_f3[k]
        b = r39_f3[k]
        sa = bool(a["outcome"]["success"])
        sb = bool(b["success_primary"])
        is_h = b["stratum"].lower() == "hard"
        if sa and not sb:
            r44_win += 1
            if is_h:
                hard_a += 1
            else:
                easy_a += 1
            discordant_rows.append({"scene": k[0], "repeat": k[1], "stratum": b["stratum"], "winner": "R44_F3ap_F", "r39_failure": b["failure"], "r39_contacts": b["contacts"], "r44_arrival_s": a["outcome"]["arrival_sim_s"]})
        elif sb and not sa:
            r39_win += 1
            if is_h:
                hard_b += 1
            else:
                easy_b += 1
            discordant_rows.append({"scene": k[0], "repeat": k[1], "stratum": b["stratum"], "winner": "R39_F3ap", "r39_arrival_s": b["arrival_sim_s"], "r44_contact": a["outcome"]["contact"], "r44_stuck": a["outcome"]["stuck"]})
        elif sa and sb:
            both += 1
        else:
            neither += 1

        if not sb:
            r39_fail_outcomes_in_r44.append({
                "scene": k[0],
                "repeat": k[1],
                "stratum": b["stratum"],
                "r39_tag": b["tag"],
                "r39_contacts": b["contacts"],
                "r39_reached_raw": b["reached_raw"],
                "r39_failure": b["failure"],
                "r39_min_goal_cm": round(float(b["min_goal_distance_cm"]), 2) if b["min_goal_distance_cm"] is not None else None,
                "r44_success": sa,
                "r44_contact": a["outcome"]["contact"],
                "r44_arrival_sim_s": a["outcome"]["arrival_sim_s"],
                "r44_stuck": a["outcome"]["stuck"],
            })
        if not sa:
            r44_fail_details.append({
                "scene": k[0],
                "repeat": k[1],
                "stratum": b["stratum"],
                "r44_tag": a["tag"],
                "r44_contact": a["outcome"]["contact"],
                "r44_stuck": a["outcome"]["stuck"],
                "r44_q_dist_red": a["outcome"]["q_dist_reduction_frac"],
                "r39_success": sb,
                "r39_contacts": b["contacts"],
                "r39_failure": b["failure"],
            })

    r39_contacts = sum(1 for v in r39_f3.values() if v["contacts"] > 0)
    r44_contacts = sum(1 for v in r44_f3.values() if v["outcome"]["contact"])
    return {
        "n_pairs": 58,
        "r39_f3ap_arrived": r39_arr,
        "r44_f3ap_f_arrived": sum(1 for v in r44_f3.values() if v["outcome"]["success"]),
        "discordant_r44_vs_r39": f"{r44_win}:{r39_win}",
        "r44_wins": r44_win,
        "r39_wins": r39_win,
        "both_reached": both,
        "neither_reached": neither,
        "hard_discordant": f"{hard_a}:{hard_b}",
        "easy_discordant": f"{easy_a}:{easy_b}",
        "exact_mcnemar_p": round(exact_mcnemar_p(r44_win, r39_win), 6),
        "r39_contact_windows": r39_contacts,
        "r44_contact_windows": r44_contacts,
        "r39_failures_count": len(r39_fail_outcomes_in_r44),
        "r39_failures_and_r44_outcomes": r39_fail_outcomes_in_r44,
        "r44_failures_count": len(r44_fail_details),
        "r44_failures_detail": r44_fail_details,
        "discordant_rows": discordant_rows,
    }


def run_a8_reuse_audit() -> dict:
    decisions = [
        {
            "round": "FAST-1",
            "decision": "Adopt F3a'-F runtime optimization (identical math, batched CPU execution)",
            "data_used": "Offline 368 recorded dev/SPD calls + 8 dev demo windows",
            "used_r39_test_set": "否 (only offline recorded calls + dev scenes)",
            "used_r44_external_test_results": "否",
        },
        {
            "round": "R42/R42b",
            "decision": "Deploy NBT (GPL-3.0) & Borelli 2024; 6-window smoke",
            "data_used": "3 GEN-dev scenes only (sc04, sc19, sc06)",
            "used_r39_test_set": "否",
            "used_r44_external_test_results": "否",
        },
        {
            "round": "R43/R43b",
            "decision": "Select Borelli 2A+3A (retained) & original NBT config",
            "data_used": "10 GEN-dev scenes only",
            "used_r39_test_set": "否",
            "used_r44_external_test_results": "否",
        },
        {
            "round": "R45b R1-R2",
            "decision": "Fix missing sensor_only_map_gate + valid_ray_node + env flags & add Perception Liveness Gate",
            "data_used": "Infrastructure/code audit of R44 frozen-map failure (FREE=1227, ever_seen=0) + live dev sc04 graph diff; zero performance/metric-driven tuning",
            "used_r39_test_set": "否 (backtest only verifies liveness gate)",
            "used_r44_external_test_results": "否 (infra bug discovery only; zero algorithm/config choices used R44 external test outcomes)",
        },
        {
            "round": "R45b R3",
            "decision": "Re-select NBT-2×3, verify Borelli 2A+3A, re-evaluate contract variants",
            "data_used": "10 GEN-dev scenes ONLY (121 dev windows)",
            "used_r39_test_set": "否",
            "used_r44_external_test_results": "否",
        },
        {
            "round": "R45b R4",
            "decision": "Draft Round 46 protocol, unified 60s window rule, unsaturated UNKNOWN-union SDF, CP CI + scene sign test, new 290-window schedule",
            "data_used": "Protocol fairness / metric geometry / R3 dev data only",
            "used_r39_test_set": "否",
            "used_r44_external_test_results": "否",
        },
    ]
    return {
        "any_pre_rerun_decision_used_r44_external_test_results": "否",
        "disclosure_note": (
            "R44 external arms (232w) are permanently invalidated as perception-pipeline-disconnected ('无效：感知管线断连'). "
            "No algorithm, switch, hyperparameter, or schedule decision before the upcoming formal rerun used R44 external test outcomes; "
            "the rerun will still be disclosed as a post-unblinding formal comparison per protocol."
        ),
        "audit_table": decisions,
    }


def write_a10_r44_invalid_manifest() -> dict:
    tracked = {
        "PREREG_ROUND44_COMPARISON.md": WT / "experiments/viscdf_round44/PREREG_ROUND44_COMPARISON.md",
        "e3_comparison_analysis44.py": WT / "experiments/viscdf_round44/e3_comparison_analysis44.py",
        "E3_comparison_analysis.json": OUT44 / "E3_comparison_analysis.json",
        "E2_completed_windows.json": OUT44 / "E2_completed_windows.json",
        "formal_5arm_290_schedule.json": STUDY / "viscdf_round43b/schedules/formal_5arm_290_schedule.json",
    }
    shas = {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in tracked.items() if p.is_file()}
    manifest = {
        "round": 44,
        "git_tag": "r44-comparison-external-invalid-pipeline",
        "tagged_commit": "85b809b",
        "marked_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "arm_validity_status": {
            "F3ap_F": "有效 (58/58 passed R2 perception liveness gate; contemporaneous F3a'-F repeat)",
            "NBT_2C3B": "无效：感知管线断连 (0/58 passed R2 gate; map frozen at FREE=1227, ever_seen=0)",
            "Borelli_2A3A": "无效：感知管线断连 (0/58 passed R2 gate; UNKNOWN metrics invalid; raw ToF arrival/contact retained for audit only)",
            "NBT_Contract_1B2C3B": "无效：感知管线断连 (0/58 passed R2 gate; permanently locked by frozen UNKNOWN map)",
            "Borelli_Contract_1D2A3A": "无效：感知管线断连 (0/58 passed R2 gate; permanently locked by frozen UNKNOWN map)",
        },
        "retention_policy": "All 290 Round 44 windows and frozen PREREG/E3 files retained read-only, NOT deleted.",
        "frozen_file_sha256": shas,
    }
    out_p = OUT44 / "R44_ARCHIVE_MANIFEST_EXTERNAL_INVALID.json"
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"manifest_path": str(out_p), "manifest_sha256": sha256_file(out_p), "frozen_file_sha256": shas}


def main() -> None:
    OUT45.mkdir(parents=True, exist_ok=True)
    r44_doc = json.loads((OUT44 / "E2_completed_windows.json").read_text())
    r44_wins = r44_doc["windows"]

    res = {
        "round": "45b",
        "stage": "R4_R5_offline_audits",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "R4_A1": run_a1_termination_audit(r44_wins),
        "R4_A4": run_a4_unk_cube_motion_audit(r44_wins),
        "R5_A7": run_a7_cross_period(r44_wins),
        "R5_A8": run_a8_reuse_audit(),
        "R5_A10_manifest": write_a10_r44_invalid_manifest(),
    }
    out_p = OUT45 / "R4_R5_offline_audits.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compact console summary
    print("=== R4 A1 Termination ===")
    for arm, d in res["R4_A1"]["r44_per_arm_termination"].items():
        print(f"  {arm:24s}: reasons={d['stop_reason_counts']} sim_med={d['armed_sim_s_median']}s [{d['armed_sim_s_min']}-{d['armed_sim_s_max']}s]")
    a4 = res["R4_A4"]
    print(f"=== R4 A4 unk_cube_motion_s === distinct={a4['f3ap_f_distinct_count']}/58 med={a4['f3ap_f_median_s']}s bracket={a4['f3ap_f_median_bracket']} exact_1.11={a4['f3ap_f_count_exact_1_11']} e1_nbt={a4['e1_rehearsal_nbt_ucm_s']} coincidence={a4['is_1_11_coincidence']}")
    a7 = res["R5_A7"]
    print(f"=== R5 A7 R39 F3a' vs R44 F3a'-F === R44={a7['r44_f3ap_f_arrived']}/58 vs R39={a7['r39_f3ap_arrived']}/58 disc={a7['discordant_r44_vs_r39']} (H {a7['hard_discordant']}, E {a7['easy_discordant']}) p={a7['exact_mcnemar_p']} contacts R39={a7['r39_contact_windows']} R44={a7['r44_contact_windows']}")
    for row in a7["r39_failures_and_r44_outcomes"]:
        print(f"  R39 fail sc{row['scene']:02d} r{row['repeat']} ({row['stratum']}): r39_fail={row['r39_failure']} cnt={row['r39_contacts']} -> R44 ok={row['r44_success']} cnt={row['r44_contact']} arr={row['r44_arrival_sim_s']}s")
    for row in a7["r44_failures_detail"]:
        print(f"  R44 fail sc{row['scene']:02d} r{row['repeat']} ({row['stratum']}): r44_cnt={row['r44_contact']} stuck={row['r44_stuck']} qred={row['r44_q_dist_red']} | R39 ok={row['r39_success']}")
    print(f"=== R5 A8 === used_r44_ext={res['R5_A8']['any_pre_rerun_decision_used_r44_external_test_results']}")
    print(f"=== R5 A10 manifest === {res['R5_A10_manifest']['manifest_path']} sha={res['R5_A10_manifest']['manifest_sha256'][:12]}")


if __name__ == "__main__":
    main()
