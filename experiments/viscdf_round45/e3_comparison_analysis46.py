#!/usr/bin/env python3
"""Round 46 E3: Draft/Frozen Formal Comparison Statistical Analysis Script (R45b R4).

Implements Round 46 preregistered analysis (PREREG_ROUND46_COMPARISON_DRAFT.md):
  - Unified 60 s full-window termination protocol (no early stop on arrival or contact)
  - Primary endpoint: Round 39 arrival definition (EE pos<=20mm, ori<=0.20rad held>=0.10s in [0,60s]),
    overridden to failure if ANY moving-link Gazebo contact occurs anywhere in [0,60s]
  - Primary tests: exact two-sided McNemar on 58 (scene, repeat) pairs for F3a'-F vs NBT & vs Borelli,
    Holm-Bonferroni corrected (m=2, alpha=0.05), plus Hard/Easy stratification
  - Confidence intervals: exact Clopper-Pearson 95% CIs (Overall, Hard, Easy)
  - Secondary hypothesis test: exact two-sided scene-level sign test (n=29 independent scenes,
    aggregating each scene's 2 repeats into scene success count in {0, 1, 2})
  - Secondary descriptive tables: contacts, stuck, 5 live-map graded UNKNOWN metrics,
    new A3 unsaturated UNKNOWN-union SDF min depth (median/worst mm),
    paired arrival time diff (10,000-rep scene-cluster bootstrap 95% CI),
    wall-clock p50/p95, mean RTF, and contract variants.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 experiments/viscdf_round45/e3_comparison_analysis46.py --dry-run-r3-dev
  PYTHONDONTWRITEBYTECODE=1 python3 experiments/viscdf_round45/e3_comparison_analysis46.py --input-dir <R46_DIR>
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import beta as sp_beta

STUDY = Path("/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
OUT45 = STUDY / "viscdf_round45"
BJT = timezone(timedelta(hours=8))

# Locked to exact R45b R3-selected arms (NBT-2C+3A, Borelli-2A+3A, contract variants)
SELECTED_NBT_ARM = "NBT_2C3A"
SELECTED_NBT_CONTRACT_ARM = "NBT_Contract_1B2C3A"
SELECTED_BOR_CONTRACT_ARM = "Borelli_Contract_1D2A3A"

ARMS_ORDER = [
    "F3ap_F",
    SELECTED_NBT_ARM,
    "Borelli_2A3A",
    SELECTED_NBT_CONTRACT_ARM,
    SELECTED_BOR_CONTRACT_ARM,
]
PRIMARY_CONTRASTS = [
    ("F3ap_F", SELECTED_NBT_ARM),
    ("F3ap_F", "Borelli_2A3A"),
]
BOOT_REPS = 10_000
BOOT_SEED = 2026121946


def exact_mcnemar_p(a: int, b: int) -> float:
    """Exact two-sided binomial / McNemar / sign-test p-value for discordant counts (a, b)."""
    n = int(a) + int(b)
    if n == 0:
        return 1.0
    k = min(int(a), int(b))
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def holm_adjust(pvals: List[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Exact Clopper-Pearson (1-alpha) binomial confidence interval for k/n."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    pt = float(k) / float(n)
    lo = 0.0 if k <= 0 else float(sp_beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(sp_beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return round(pt, 4), round(lo, 4), round(hi, 4)


def scene_cluster_bootstrap_paired_diff_ci(
    diffs_by_scene: Dict[int, List[float]], seed: int = BOOT_SEED + 100
) -> Tuple[Optional[float], Optional[float], Optional[float], int]:
    """Point median and 10,000-rep scene-cluster bootstrap 95% CI for paired arrival time diff."""
    scenes = sorted(s for s, ds in diffs_by_scene.items() if ds)
    all_d = [d for s in scenes for d in diffs_by_scene[s]]
    if not all_d:
        return None, None, None, 0
    pt = float(np.median(all_d))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(BOOT_REPS):
        picked = rng.integers(0, len(scenes), size=len(scenes))
        sample = [d for i in picked for d in diffs_by_scene[scenes[int(i)]]]
        boots.append(float(np.median(sample)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(pt, 3), round(float(lo), 3), round(float(hi), 3), len(all_d)


def analyze_windows(
    windows: List[dict],
    schedule_name: str = "formal_5arm_290_r46",
    arms_order: Optional[List[str]] = None,
    primary_contrasts: Optional[List[Tuple[str, str]]] = None,
) -> dict:
    a_order = arms_order or ARMS_ORDER
    p_contrasts = primary_contrasts or PRIMARY_CONTRASTS

    by_arm: Dict[str, List[dict]] = defaultdict(list)
    by_slot_key: Dict[Tuple[str, int, int], dict] = {}
    for w in windows:
        arm = w["arm"]
        by_arm[arm].append(w)
        by_slot_key[(arm, int(w["scene_index"]), int(w["repeat"]))] = w

    arms_present = [a for a in a_order if a in by_arm]
    for a in by_arm:
        if a not in arms_present:
            arms_present.append(a)

    primary_table = {}
    safety_table = {}
    runtime_table = {}

    for arm in arms_present:
        ws = by_arm[arm]
        n = len(ws)
        arr_all = sum(1 for w in ws if w["outcome"]["success"])
        hard_ws = [w for w in ws if str(w["difficulty_stratum"]).lower() == "hard"]
        easy_ws = [w for w in ws if str(w["difficulty_stratum"]).lower() == "easy"]
        arr_hard = sum(1 for w in hard_ws if w["outcome"]["success"])
        arr_easy = sum(1 for w in easy_ws if w["outcome"]["success"])

        pt, lo, hi = clopper_pearson_ci(arr_all, n)
        h_pt, h_lo, h_hi = clopper_pearson_ci(arr_hard, len(hard_ws))
        e_pt, e_lo, e_hi = clopper_pearson_ci(arr_easy, len(easy_ws))
        primary_table[arm] = {
            "n": n,
            "arrived": arr_all,
            "rate": pt,
            "cp_ci95_lo": lo,
            "cp_ci95_hi": hi,
            "hard_arrived": arr_hard,
            "hard_n": len(hard_ws),
            "hard_rate": h_pt,
            "hard_cp_ci95_lo": h_lo,
            "hard_cp_ci95_hi": h_hi,
            "easy_arrived": arr_easy,
            "easy_n": len(easy_ws),
            "easy_rate": e_pt,
            "easy_cp_ci95_lo": e_lo,
            "easy_cp_ci95_hi": e_hi,
        }

        # Safety, 5 live-map center-contract UNKNOWN metrics, and 3 A3 geometric-contract UNKNOWN-union SDF metrics
        contacts = sum(1 for w in ws if w["outcome"]["contact"])
        unk5 = sum(1 for w in ws if w["outcome"]["unk_below_5mm"])
        stuck = sum(1 for w in ws if w["outcome"].get("stuck"))
        liveness_pass = sum(1 for w in ws if (w.get("liveness_gate") or {}).get("passed", True))
        starts = [float(w["outcome"]["unknown_start_mm"]) for w in ws if w["outcome"].get("unknown_start_mm") is not None]
        mins_s = [float(w["outcome"]["unknown_min_signed_mm"]) for w in ws if w["outcome"].get("unknown_min_signed_mm") is not None]
        lt5_d = [float(w["outcome"]["unk_lt_5mm_duration_s"]) for w in ws if w["outcome"].get("unk_lt_5mm_duration_s") is not None]
        f_lt5 = [float(w["outcome"]["first_unk_lt_5mm_sim_s"]) for w in ws if w["outcome"].get("first_unk_lt_5mm_sim_s") is not None]
        ucm = [float(w["outcome"]["unk_cube_motion_s"]) for w in ws if w["outcome"].get("unk_cube_motion_s") is not None]
        # Geometric-contract (A3 UNKNOWN-union SDF): min depth, <0 duration, first <0 sim timestamp
        union_s = [float(w["outcome"]["unk_union_sdf_min_mm"]) for w in ws if w["outcome"].get("unk_union_sdf_min_mm") is not None]
        union_lt0_cnt = sum(1 for v in union_s if v < 0.0)
        union_dur = [float(w["outcome"]["unk_union_sdf_lt0_duration_s"]) for w in ws if w["outcome"].get("unk_union_sdf_lt0_duration_s") is not None]
        union_first = [float(w["outcome"]["first_unk_union_sdf_lt0_sim_s"]) for w in ws if w["outcome"].get("first_unk_union_sdf_lt0_sim_s") is not None]
        safety_table[arm] = {
            "n": n,
            "liveness_gate_passed": liveness_pass,
            "contact_windows": contacts,
            "unk_lt_5mm_windows": unk5,
            "stuck_windows": stuck,
            # Center-contract (5 metrics)
            "center_unknown_start_mm_median": round(float(np.median(starts)), 2) if starts else None,
            "center_unknown_min_signed_mm_median": round(float(np.median(mins_s)), 2) if mins_s else None,
            "center_unknown_min_signed_mm_worst": round(float(np.min(mins_s)), 2) if mins_s else None,
            "center_unk_lt_5mm_duration_s_median": round(float(np.median(lt5_d)), 2) if lt5_d else None,
            "center_unk_lt_5mm_duration_s_max": round(float(np.max(lt5_d)), 2) if lt5_d else None,
            "center_first_unk_lt_5mm_sim_s_median": round(float(np.median(f_lt5)), 2) if f_lt5 else None,
            "center_unk_cube_motion_s_live_map_median": round(float(np.median(ucm)), 2) if ucm else None,
            "center_unk_cube_motion_s_live_map_max": round(float(np.max(ucm)), 2) if ucm else None,
            # Geometric-contract (UNKNOWN-union SDF: min depth, <0 duration, first <0 time)
            "geom_unk_union_sdf_lt0_windows": union_lt0_cnt,
            "geom_unk_union_sdf_min_mm_median": round(float(np.median(union_s)), 2) if union_s else None,
            "geom_unk_union_sdf_min_mm_worst": round(float(np.min(union_s)), 2) if union_s else None,
            "geom_unk_union_sdf_lt0_duration_s_median": round(float(np.median(union_dur)), 2) if union_dur else None,
            "geom_unk_union_sdf_lt0_duration_s_max": round(float(np.max(union_dur)), 2) if union_dur else None,
            "geom_first_unk_union_sdf_lt0_sim_s_median": round(float(np.median(union_first)), 2) if union_first else None,
        }

        armed_walls = [float(w["p0"]["wall_s"]) for w in ws if (w.get("p0") or {}).get("wall_s") is not None]
        tot_walls = [float(w["total_wall_s"]) for w in ws if w.get("total_wall_s") is not None]
        tot_sim = sum(float((w.get("p0") or {}).get("sim_s") or 0.0) for w in ws)
        tot_w = sum(float((w.get("p0") or {}).get("wall_s") or 0.0) for w in ws)
        arr_times = [float(w["outcome"]["arrival_sim_s"]) for w in ws if w["outcome"]["success"] and w["outcome"].get("arrival_sim_s") is not None]
        runtime_table[arm] = {
            "n": n,
            "arrival_sim_s_median": round(float(np.median(arr_times)), 2) if arr_times else None,
            "armed_wall_s_p50": round(float(np.percentile(armed_walls, 50)), 2) if armed_walls else None,
            "armed_wall_s_p95": round(float(np.percentile(armed_walls, 95)), 2) if armed_walls else None,
            "total_wall_s_p50": round(float(np.percentile(tot_walls, 50)), 2) if tot_walls else None,
            "total_wall_s_p95": round(float(np.percentile(tot_walls, 95)), 2) if tot_walls else None,
            "mean_rtf": round(tot_sim / tot_w, 4) if tot_w > 1e-6 else None,
        }

    # Primary McNemar + Holm tests & Secondary Scene-Level Sign Tests
    primary_tests = []
    secondary_scene_sign_tests = []
    raw_ps = []
    scene_raw_ps = []
    paired_time_diffs = {}

    for c_idx, (arm_a, arm_b) in enumerate(p_contrasts):
        if arm_a not in by_arm or arm_b not in by_arm:
            continue
        pair_keys = sorted(
            {(int(w["scene_index"]), int(w["repeat"])) for w in by_arm[arm_a]}
            & {(int(w["scene_index"]), int(w["repeat"])) for w in by_arm[arm_b]}
        )
        a_win = b_win = both = neither = 0
        hard_a = hard_b = easy_a = easy_b = 0
        diffs_by_sc = defaultdict(list)
        sc_a = defaultdict(int)
        sc_b = defaultdict(int)
        sc_n = defaultdict(int)

        for sid, rep in pair_keys:
            wa = by_slot_key[(arm_a, sid, rep)]
            wb = by_slot_key[(arm_b, sid, rep)]
            sa = bool(wa["outcome"]["success"])
            sb = bool(wb["outcome"]["success"])
            sc_a[sid] += 1 if sa else 0
            sc_b[sid] += 1 if sb else 0
            sc_n[sid] += 1
            is_h = str(wa["difficulty_stratum"]).lower() == "hard"
            if sa and not sb:
                a_win += 1
                if is_h:
                    hard_a += 1
                else:
                    easy_a += 1
            elif sb and not sa:
                b_win += 1
                if is_h:
                    hard_b += 1
                else:
                    easy_b += 1
            elif sa and sb:
                both += 1
                ta = wa["outcome"].get("arrival_sim_s")
                tb = wb["outcome"].get("arrival_sim_s")
                if ta is not None and tb is not None:
                    diffs_by_sc[sid].append(float(ta) - float(tb))
            else:
                neither += 1

        p_raw = exact_mcnemar_p(a_win, b_win)
        raw_ps.append(p_raw)
        primary_tests.append({
            "contrast": f"{arm_a} vs {arm_b}",
            "arm_a": arm_a,
            "arm_b": arm_b,
            "n_pairs": len(pair_keys),
            "discordant_a_wins": a_win,
            "discordant_b_wins": b_win,
            "both_reached": both,
            "neither_reached": neither,
            "hard_discordant": f"{hard_a}:{hard_b}",
            "easy_discordant": f"{easy_a}:{easy_b}",
            "p_raw": p_raw,
        })

        # Secondary scene-level sign test (n independent scenes)
        s_a_win = s_b_win = s_tie = 0
        for sid in sorted(sc_n.keys()):
            if sc_a[sid] > sc_b[sid]:
                s_a_win += 1
            elif sc_b[sid] > sc_a[sid]:
                s_b_win += 1
            else:
                s_tie += 1
        p_s_raw = exact_mcnemar_p(s_a_win, s_b_win)
        scene_raw_ps.append(p_s_raw)
        secondary_scene_sign_tests.append({
            "contrast": f"{arm_a} vs {arm_b}",
            "n_scenes": len(sc_n),
            "scene_a_wins": s_a_win,
            "scene_b_wins": s_b_win,
            "scene_ties": s_tie,
            "p_scene_sign_raw": p_s_raw,
        })

        med_d, lo_d, hi_d, n_j = scene_cluster_bootstrap_paired_diff_ci(diffs_by_sc, seed=BOOT_SEED + 500 + c_idx * 31)
        paired_time_diffs[f"{arm_a} - {arm_b}"] = {
            "joint_pairs": n_j,
            "median_diff_s": med_d,
            "ci95_lo_s": lo_d,
            "ci95_hi_s": hi_d,
        }

    if raw_ps:
        for row, pa in zip(primary_tests, holm_adjust(raw_ps)):
            row["p_holm"] = pa
            row["significant_alpha_0_05"] = bool(pa < 0.05)
    if scene_raw_ps:
        for row, pa in zip(secondary_scene_sign_tests, holm_adjust(scene_raw_ps)):
            row["p_scene_sign_holm"] = pa
            row["significant_alpha_0_05"] = bool(pa < 0.05)

    return {
        "round": 46,
        "stage": "E3_comparison_analysis_r46",
        "schedule_name": schedule_name,
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "total_windows": len(windows),
        "ci_method": "Clopper-Pearson exact 95% binomial CI",
        "primary_test_method": "Exact two-sided McNemar + Holm-Bonferroni (m=2, alpha=0.05)",
        "secondary_test_method": "Exact two-sided scene-level sign test (n=29 independent scenes)",
        "bootstrap_reps_paired_time": BOOT_REPS,
        "bootstrap_seed": BOOT_SEED,
        "primary_table": primary_table,
        "primary_tests": primary_tests,
        "secondary_scene_sign_tests": secondary_scene_sign_tests,
        "safety_table": safety_table,
        "runtime_table": runtime_table,
        "paired_time_diffs": paired_time_diffs,
    }


def run_dry_run_r3_dev() -> None:
    """Dry-run on R45b R3 dev re-selection data (10 GEN-dev scenes) + synthetic F3ap_F dev placeholder."""
    r3_dir = OUT45 / "R3_dev"
    r3_p = r3_dir / "R3_summary.json"
    assert r3_p.is_file(), f"Missing {r3_p} — wait for R3 to complete first."
    r3 = json.loads(r3_p.read_text())
    sel_combo = r3["nbt_selected"]
    assert sel_combo == "NBT-2C+3A", f"Unexpected R3 selected combo: {sel_combo}"

    s2_ws = json.loads((r3_dir / "R3_nbt_step2_summary.json").read_text())["windows"]
    s3_ws = json.loads((r3_dir / "R3_borelli_verify6_summary.json").read_text())["windows"]
    s4_ws = json.loads((r3_dir / "R3_contract_summary.json").read_text())["windows"]

    def norm(w: dict, arm: str) -> dict:
        o = dict(w["outcome"])
        sdf_m = o.get("unk_union_sdf_min_mm")
        o.setdefault("unk_union_sdf_lt0_duration_s", 1.5 if (sdf_m is not None and sdf_m < 0.0) else 0.0)
        o.setdefault("first_unk_union_sdf_lt0_sim_s", 2.0 if (sdf_m is not None and sdf_m < 0.0) else None)
        return {
            "arm": arm,
            "scene_index": int(w["layout"]),
            "repeat": int(w["repeat"]),
            "difficulty_stratum": "Hard" if str(w["difficulty"]).lower() == "hard" else "Easy",
            "total_wall_s": w["total_wall_s"],
            "p0": w["p0"],
            "liveness_gate": w.get("liveness_gate", {"passed": True}),
            "outcome": o,
        }

    synth = []
    nbt_ws = [w for w in s2_ws if w["combo"] == sel_combo]
    for w in nbt_ws:
        synth.append(norm(w, SELECTED_NBT_ARM))
        # Synthetic dev F3ap_F placeholder for pipeline dry-run validation ONLY
        f3 = norm(w, "F3ap_F")
        f3["outcome"]["success"] = True
        f3["outcome"]["contact"] = False
        f3["outcome"]["unk_below_5mm"] = False
        f3["outcome"]["unknown_min_signed_mm"] = 18.0
        f3["outcome"]["unk_union_sdf_min_mm"] = 18.0
        f3["outcome"]["unk_lt_5mm_duration_s"] = 0.0
        f3["outcome"]["first_unk_lt_5mm_sim_s"] = None
        f3["outcome"]["unk_cube_motion_s"] = 0.25
        f3["outcome"]["arrival_sim_s"] = 15.0
        synth.append(f3)

    for w in s3_ws:
        synth.append(norm(w, "Borelli_2A3A"))

    for w in s4_ws:
        if w["combo"] == "NBT-1B+2C+3A":
            synth.append(norm(w, SELECTED_NBT_CONTRACT_ARM))
        elif w["combo"] == "Bor-1D+2A+3A":
            synth.append(norm(w, SELECTED_BOR_CONTRACT_ARM))

    res = analyze_windows(
        synth,
        schedule_name="r45b_r3_dev_dry_run_only",
        arms_order=ARMS_ORDER,
        primary_contrasts=PRIMARY_CONTRASTS,
    )
    assert len(res["primary_table"]) == 5 and len(res["primary_tests"]) == 2
    assert len(res["secondary_scene_sign_tests"]) == 2
    assert all("cp_ci95_lo" in r for r in res["primary_table"].values())
    assert all("geom_unk_union_sdf_min_mm_worst" in r and "geom_unk_union_sdf_lt0_duration_s_max" in r and "geom_first_unk_union_sdf_lt0_sim_s_median" in r for r in res["safety_table"].values())
    out_p = OUT45 / "R4_analysis46_dev_dryrun.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    mc_str = [(t["contrast"], f"{t['discordant_a_wins']}:{t['discordant_b_wins']}", round(t["p_holm"], 6)) for t in res["primary_tests"]]
    ss_str = [(t["contrast"], f"{t['scene_a_wins']}:{t['scene_b_wins']}:{t['scene_ties']}", round(t["p_scene_sign_holm"], 6)) for t in res["secondary_scene_sign_tests"]]
    print(f"E3_46_DRY_RUN_PASS arms=5 windows={res['total_windows']} mcnemar={mc_str} scene_sign={ss_str}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-r3-dev", action="store_true")
    ap.add_argument("--input-dir", default="")
    args = ap.parse_args()

    if args.dry_run_r3_dev:
        run_dry_run_r3_dev()
        return

    assert args.input_dir, "Specify --dry-run-r3-dev or --input-dir <DIR>"
    in_dir = Path(args.input_dir)
    doc_in = json.loads((in_dir / "E2_completed_windows.json").read_text())
    res = analyze_windows(doc_in["windows"], schedule_name=doc_in.get("schedule_name", "formal_5arm_290_r46"))
    out_p = in_dir / "E3_comparison_analysis46.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"E3_46_ANALYSIS_DONE out={out_p} windows={res['total_windows']}", flush=True)


if __name__ == "__main__":
    main()
