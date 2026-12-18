#!/usr/bin/env python3
"""Round 44 E3: Frozen Formal Comparison Statistical Analysis Script.

Locked BEFORE E2 collection (recorded SHA in PREREG / report). DO NOT EDIT during E2.
Implements exact preregistered E0 analysis:
  - Primary endpoint: R39 primary definition (evaluate_phase_d_run.py + A3/A4 contact override)
  - Primary tests: exact two-sided McNemar on 58 (scene, repeat) pairs for F3a'-F vs NBT & vs Borelli,
    Holm-Bonferroni corrected (m=2, alpha=0.05), plus Hard/Easy stratification
  - 10,000-rep scene-cluster bootstrap 95% CIs (seed 2026121844)
  - Secondary descriptive tables: 5 graded UNKNOWN metrics, contacts, paired arrival time diff,
    wall-clock p50/p95, mean RTF, and contract variants.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 experiments/viscdf_round44/e3_comparison_analysis44.py --dry-run-dev
  PYTHONDONTWRITEBYTECODE=1 python3 experiments/viscdf_round44/e3_comparison_analysis44.py --input-dir <R44_DIR>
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

STUDY = Path("/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
OUT44_DEFAULT = STUDY / "viscdf_round44"
BJT = timezone(timedelta(hours=8))

ARMS_ORDER = [
    "F3ap_F",
    "NBT_2C3B",
    "Borelli_2A3A",
    "NBT_Contract_1B2C3B",
    "Borelli_Contract_1D2A3A",
]
PRIMARY_CONTRASTS = [
    ("F3ap_F", "NBT_2C3B"),
    ("F3ap_F", "Borelli_2A3A"),
]
BOOT_REPS = 10_000
BOOT_SEED = 2026121844


def exact_mcnemar_p(a: int, b: int) -> float:
    """Exact two-sided binomial / McNemar p-value for discordant pair counts (a, b)."""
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


def scene_cluster_bootstrap_rate_ci(by_scene: Dict[int, List[int]], seed: int = BOOT_SEED) -> Tuple[float, float, float]:
    """Point estimate and 10,000-rep scene-cluster bootstrap 95% CI for arrival rate."""
    scenes = sorted(by_scene.keys())
    if not scenes:
        return 0.0, 0.0, 0.0
    vals_all = [v for s in scenes for v in by_scene[s]]
    pt = float(np.mean(vals_all))
    # Precompute per-scene means/counts for fast vectorized bootstrap
    s_sums = np.array([sum(by_scene[s]) for s in scenes], dtype=np.float64)
    s_cnts = np.array([len(by_scene[s]) for s in scenes], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scenes), size=(BOOT_REPS, len(scenes)))
    rates = np.sum(s_sums[idx], axis=1) / np.sum(s_cnts[idx], axis=1)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return round(pt, 4), round(float(lo), 4), round(float(hi), 4)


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


def analyze_windows(windows: List[dict], schedule_name: str = "formal_5arm_290") -> dict:
    by_arm: Dict[str, List[dict]] = defaultdict(list)
    by_slot_key: Dict[Tuple[str, int, int], dict] = {}
    for w in windows:
        arm = w["arm"]
        by_arm[arm].append(w)
        by_slot_key[(arm, int(w["scene_index"]), int(w["repeat"]))] = w

    arms_present = [a for a in ARMS_ORDER if a in by_arm]
    primary_table = {}
    safety_table = {}
    runtime_table = {}

    for a_idx, arm in enumerate(arms_present):
        ws = by_arm[arm]
        n = len(ws)
        arr_all = sum(1 for w in ws if w["outcome"]["success"])
        hard_ws = [w for w in ws if str(w["difficulty_stratum"]).lower() == "hard"]
        easy_ws = [w for w in ws if str(w["difficulty_stratum"]).lower() == "easy"]
        arr_hard = sum(1 for w in hard_ws if w["outcome"]["success"])
        arr_easy = sum(1 for w in easy_ws if w["outcome"]["success"])
        by_sc = defaultdict(list)
        for w in ws:
            by_sc[int(w["scene_index"])].append(1 if w["outcome"]["success"] else 0)
        pt, lo, hi = scene_cluster_bootstrap_rate_ci(by_sc, seed=BOOT_SEED + a_idx * 17)
        primary_table[arm] = {
            "n": n,
            "arrived": arr_all,
            "rate": pt,
            "ci95_lo": lo,
            "ci95_hi": hi,
            "hard_arrived": arr_hard,
            "hard_n": len(hard_ws),
            "easy_arrived": arr_easy,
            "easy_n": len(easy_ws),
        }

        # Safety & 5 graded UNKNOWN metrics
        contacts = sum(1 for w in ws if w["outcome"]["contact"])
        unk5 = sum(1 for w in ws if w["outcome"]["unk_below_5mm"])
        stuck = sum(1 for w in ws if w["outcome"].get("stuck"))
        starts = [float(w["outcome"]["unknown_start_mm"]) for w in ws if w["outcome"].get("unknown_start_mm") is not None]
        mins_s = [float(w["outcome"]["unknown_min_signed_mm"]) for w in ws if w["outcome"].get("unknown_min_signed_mm") is not None]
        lt5_d = [float(w["outcome"]["unk_lt_5mm_duration_s"]) for w in ws if w["outcome"].get("unk_lt_5mm_duration_s") is not None]
        f_lt5 = [float(w["outcome"]["first_unk_lt_5mm_sim_s"]) for w in ws if w["outcome"].get("first_unk_lt_5mm_sim_s") is not None]
        ucm = [float(w["outcome"]["unk_cube_motion_s"]) for w in ws if w["outcome"].get("unk_cube_motion_s") is not None]
        safety_table[arm] = {
            "n": n,
            "contact_windows": contacts,
            "unk_lt_5mm_windows": unk5,
            "stuck_windows": stuck,
            "unknown_start_mm_median": round(float(np.median(starts)), 2) if starts else None,
            "unknown_min_signed_mm_median": round(float(np.median(mins_s)), 2) if mins_s else None,
            "unknown_min_signed_mm_worst": round(float(np.min(mins_s)), 2) if mins_s else None,
            "unk_lt_5mm_duration_s_median": round(float(np.median(lt5_d)), 2) if lt5_d else None,
            "unk_lt_5mm_duration_s_max": round(float(np.max(lt5_d)), 2) if lt5_d else None,
            "first_unk_lt_5mm_sim_s_median": round(float(np.median(f_lt5)), 2) if f_lt5 else None,
            "unk_cube_motion_s_median": round(float(np.median(ucm)), 2) if ucm else None,
            "unk_cube_motion_s_max": round(float(np.max(ucm)), 2) if ucm else None,
        }

        # Runtime & RTF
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

    # Primary McNemar + Holm tests & paired arrival-time diffs
    primary_tests = []
    raw_ps = []
    paired_time_diffs = {}
    for c_idx, (arm_a, arm_b) in enumerate(PRIMARY_CONTRASTS):
        if arm_a not in by_arm or arm_b not in by_arm:
            continue
        pair_keys = sorted(
            {(int(w["scene_index"]), int(w["repeat"])) for w in by_arm[arm_a]}
            & {(int(w["scene_index"]), int(w["repeat"])) for w in by_arm[arm_b]}
        )
        a_win = b_win = both = neither = 0
        hard_a = hard_b = easy_a = easy_b = 0
        diffs_by_sc = defaultdict(list)
        for sid, rep in pair_keys:
            wa = by_slot_key[(arm_a, sid, rep)]
            wb = by_slot_key[(arm_b, sid, rep)]
            sa = bool(wa["outcome"]["success"])
            sb = bool(wb["outcome"]["success"])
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
        med_d, lo_d, hi_d, n_j = scene_cluster_bootstrap_paired_diff_ci(diffs_by_sc, seed=BOOT_SEED + 500 + c_idx * 31)
        paired_time_diffs[f"{arm_a} - {arm_b}"] = {
            "joint_pairs": n_j,
            "median_diff_s": med_d,
            "ci95_lo_s": lo_d,
            "ci95_hi_s": hi_d,
        }

    if raw_ps:
        adj_ps = holm_adjust(raw_ps)
        for row, pa in zip(primary_tests, adj_ps):
            row["p_holm"] = pa
            row["significant_alpha_0_05"] = bool(pa < 0.05)

    return {
        "round": 44,
        "stage": "E3_comparison_analysis",
        "schedule_name": schedule_name,
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "total_windows": len(windows),
        "bootstrap_reps": BOOT_REPS,
        "bootstrap_seed": BOOT_SEED,
        "primary_table": primary_table,
        "primary_tests": primary_tests,
        "safety_table": safety_table,
        "runtime_table": runtime_table,
        "paired_time_diffs": paired_time_diffs,
    }


def run_dry_run_dev() -> None:
    """Dry-run E3 analysis script on R43/Q5 dev windows + synthetic F3ap_F dev rows before locking SHA."""
    out43 = STUDY / "viscdf_round43"
    out43b = STUDY / "viscdf_round43b"
    p1s2 = [w for w in json.loads((out43 / "P1_step2_summary.json").read_text())["windows"] if w["combo"] == "NBT-2C+3B"]
    p2s2 = [w for w in json.loads((out43 / "P2_step2_summary.json").read_text())["windows"] if w["combo"] == "Bor-2A+3A"]
    p3n = [w for w in json.loads((out43 / "P3_contract_summary.json").read_text())["windows"] if w["combo"] == "NBT-1B+2C+3B"]
    q5b = json.loads((out43b / "Q5_bor_1D_2A_3A_summary.json").read_text())["windows"]

    synth = []
    def norm(w, arm):
        o = dict(w["outcome"])
        o.setdefault("unknown_min_signed_mm", o.get("unknown_min_mm", 0.0))
        o.setdefault("unk_lt_5mm_duration_s", 1.0 if o.get("unk_below_5mm") else 0.0)
        o.setdefault("first_unk_lt_5mm_sim_s", 0.5 if o.get("unk_below_5mm") else None)
        o.setdefault("unk_cube_motion_s", 0.5 if o.get("unk_below_5mm") else 0.0)
        return {
            "arm": arm,
            "scene_index": int(w["layout"]),
            "repeat": int(w["repeat"]),
            "difficulty_stratum": "Hard" if w["difficulty"] == "hard" else "Easy",
            "total_wall_s": w["total_wall_s"],
            "p0": w["p0"],
            "outcome": o,
        }

    for w in p1s2:
        synth.append(norm(w, "NBT_2C3B"))
        # Synthetic F3ap_F dev placeholder for dry-run pipeline validation only (NOT real F3a'-F data)
        f3 = norm(w, "F3ap_F")
        f3["outcome"]["success"] = True
        f3["outcome"]["contact"] = False
        f3["outcome"]["unk_below_5mm"] = False
        f3["outcome"]["unknown_min_signed_mm"] = 18.0
        f3["outcome"]["unk_lt_5mm_duration_s"] = 0.0
        f3["outcome"]["first_unk_lt_5mm_sim_s"] = None
        f3["outcome"]["unk_cube_motion_s"] = 0.0
        f3["outcome"]["arrival_sim_s"] = 15.0
        synth.append(f3)
    for w in p2s2:
        synth.append(norm(w, "Borelli_2A3A"))
    for w in p3n:
        synth.append(norm(w, "NBT_Contract_1B2C3B"))
    for w in q5b:
        synth.append(norm(w, "Borelli_Contract_1D2A3A"))

    res = analyze_windows(synth, schedule_name="dev_dry_run_only")
    assert len(res["primary_table"]) == 5 and len(res["primary_tests"]) == 2
    assert all("p_holm" in t for t in res["primary_tests"])
    print(
        f"E3_DRY_RUN_PASS arms=5 windows={res['total_windows']} "
        f"tests={[ (t['contrast'], t['discordant_a_wins'], t['discordant_b_wins'], round(t['p_holm'], 6)) for t in res['primary_tests'] ]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-dev", action="store_true")
    ap.add_argument("--input-dir", default=str(OUT44_DEFAULT))
    args = ap.parse_args()

    if args.dry_run_dev:
        run_dry_run_dev()
        return

    in_dir = Path(args.input_dir)
    sched_p = in_dir / "E2_completed_windows.json"
    doc_in = json.loads(sched_p.read_text())
    windows = doc_in["windows"]
    res = analyze_windows(windows, schedule_name=doc_in.get("schedule_name", "formal_5arm_290"))
    out_p = in_dir / "E3_comparison_analysis.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"E3_ANALYSIS_DONE out={out_p} windows={res['total_windows']}", flush=True)
    for arm, r in res["primary_table"].items():
        print(f"  MAIN {arm:24s}: {r['arrived']}/{r['n']} (H {r['hard_arrived']}/{r['hard_n']}, E {r['easy_arrived']}/{r['easy_n']}) CI=[{r['ci95_lo']*100:.1f}%, {r['ci95_hi']*100:.1f}%]", flush=True)
    for t in res["primary_tests"]:
        print(f"  TEST {t['contrast']:26s}: {t['discordant_a_wins']}:{t['discordant_b_wins']} p={t['p_raw']:.6g} p_holm={t['p_holm']:.6g}", flush=True)


if __name__ == "__main__":
    main()
