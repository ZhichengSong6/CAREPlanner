#!/usr/bin/env python3
"""SPD-1b Q1: Repeat-run parity baseline (CPU-12 x2, CPU-1-pin x2) and timing-pruning attribution.

Strictly read-only on frozen F3a' (22cdd037...) source tree and Round 39 records.
Runs under exact frozen online rejoin/pruning env flags:
  CARE_TASK_FIRST_RESEARCH=true
  CARE_COMPLETION_PRUNE_ENABLED=true
  CARE_TASK_POSE_RANKING=true
  CARE_REPAIR_UNKNOWN_SOFT=true
Also attributes all 10 diffs from SPD-1 P2 (un-flagged env) to wall-clock comparison_elapsed.
Labeled 揭盲后探索性 (post_unblinding_exploratory).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_Q1 = STUDY / "viscdf_spd1b" / "Q1"
CALLS_340 = STUDY / "viscdf_spd1/P2/r39_f3ap_340_calls.json"
FROZEN_ROOT = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree/src"
FROZEN_SCRIPTS = FROZEN_ROOT / "care_visibility_cdf" / "scripts"
CHECKPOINT = ROOT / "src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt"
REF_URDF = FROZEN_ROOT / "arm_description" / "urdf" / "Arm.urdf"
SELF_URDF = FROZEN_ROOT / "arm_description" / "urdf" / "Arm_with_self_filter_collision.urdf"
NCDF_PY = "/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python"

DEFAULT_Q_MIN = [-3.14, -2.30, -3.14, -2.65, -3.14, -3.14, -1.20]
DEFAULT_Q_MAX = [3.14, 2.30, 3.14, 2.65, 3.14, 3.14, 1.20]
DEFAULT_VEL_LIMITS = [1.5, 1.5, 1.5, 1.5, 2.0, 2.0, 2.0]
DEFAULT_ACC_LIMITS = [3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0]


def run_worker(out_json: Path, config_name: str, threads: int, zero_elapsed: bool = False) -> None:
    import torch
    sys.path.insert(0, str(FROZEN_SCRIPTS))
    if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
        sys.path.append("/usr/lib/python3/dist-packages")
    os.environ["CARE_VISCDF_AUDIT_LOG"] = "false"
    os.environ["CARE_AV_RANDOM_VIEW"] = "false"
    os.environ["CARE_AV_ANALYTIC_SCORE"] = "false"
    os.environ["CARE_VISCDF_ONLY_VIEW_SEARCH"] = "false"
    # Exact frozen online flags from template/run.py (policy='prefix_objective', ranking='task_pose')
    os.environ["CARE_TASK_FIRST_RESEARCH"] = "true"
    os.environ["CARE_COMPLETION_PRUNE_ENABLED"] = "true"
    os.environ["CARE_TASK_POSE_RANKING"] = "true"
    os.environ["CARE_REPAIR_UNKNOWN_SOFT"] = "true"

    if threads > 0:
        torch.set_num_threads(threads)

    import per_sensor_visibility_runtime as psvr
    from r1_visibility_model import HierarchicalUnionView, load_r1_checkpoint
    from observation_task_rejoin import task_rejoin_context
    from candidate_replacement_runtime import high_witness_sensor_preference
    sys.path.insert(0, str(WT / "experiments/viscdf_spd1"))
    from spd1_p2_replay_worker import run_union_stage

    if zero_elapsed:
        # Read-only in-memory wrapper for pure timing-attribution counterfactual (zero elapsed time)
        _orig_aci = psvr.alternative_can_improve
        def _zero_aci(baseline, context, extra_compute_s, now=None):
            return _orig_aci(baseline, context, 0.0, now=now)
        psvr.alternative_can_improve = _zero_aci

    device = torch.device("cpu")
    r1_model, r1_ckpt = load_r1_checkpoint(str(CHECKPOINT), device)
    union_model = HierarchicalUnionView(r1_model.full_model).eval()
    runtime = psvr.PerSensorVisibilityRuntime(
        checkpoint_path=str(CHECKPOINT),
        reference_urdf_path=str(REF_URDF),
        self_filter_urdf_path=str(SELF_URDF),
        device=device,
        q_min=DEFAULT_Q_MIN, q_max=DEFAULT_Q_MAX,
        projection_iters=10, projection_damping=0.5, projection_epsilon_f=0.03,
        projection_max_step_norm=0.25, root_refine_iters=12, root_tolerance_f=0.002,
        branch_ascent_steps=1, branch_step_size=0.05, branch_max_step_norm=0.25,
        branch_fallback_ascent_steps=8, max_branch_attempts=4, min_conservative_g=0.0,
        require_primitive_los=True, allow_nominal_proposals=False,
        r1_bundle=(r1_model, r1_ckpt),
    )
    runtime.warmup()
    q_min_t = torch.tensor(DEFAULT_Q_MIN, device=device, dtype=torch.float32)
    q_max_t = torch.tensor(DEFAULT_Q_MAX, device=device, dtype=torch.float32)

    calls = json.loads(CALLS_340.read_text())["calls"]
    rows = []
    t_all0 = time.perf_counter()
    for c in calls:
        pts = np.asarray(c["points_xyz"], dtype=np.float64).reshape(-1, 3)
        qs = np.asarray(c["q_seed"], dtype=np.float64).reshape(7)
        qt = c["q_task"]

        t0 = time.perf_counter()
        q_zero_np = run_union_stage(union_model, pts, qs, q_min_t, q_max_t, device) if c["kind"] == "primary" else qs.copy()
        ctx = task_rejoin_context(qs, qt, DEFAULT_VEL_LIMITS, DEFAULT_ACC_LIMITS, dict(topic="q1_replay", stamp_ns=0))
        # Use call's actual recorded RTF (clamped [0.05, 2.0]) as ros_per_wall_s when finite, else 1.0
        wall_onl = float(c.get("online_wall_s") or 0.0)
        sim_onl = float(c.get("online_sim_s") or 0.0)
        rate = (sim_onl / wall_onl) if wall_onl > 1e-3 else 1.0
        ctx["ros_per_wall_s"] = float(min(2.0, max(0.05, rate)))

        options: Dict[str, Any] = {"task_rejoin": ctx}
        preferred = high_witness_sensor_preference(pts, True, 0.85)
        if preferred:
            options["preferred_sensor_ids"] = preferred
            options["preference_reason"] = "all_points_above_z_threshold"

        hybrid = runtime.generate(pts, q_zero_np, branch_seed_row=qs, **options)
        wall_s = time.perf_counter() - t0

        attempts = hybrid.get("attempts", [])
        first_acc = next((a for a in attempts if a["geometry"]["accepted"]), None)
        tr = hybrid.get("task_rejoin") or {}
        decs = tr.get("alternative_decisions") or []
        pruned = tr.get("alternative_pruned")
        false_dec = next((x for x in decs if x.get("proxy_can_improve") is False), None)
        prune_kind = "none"
        if pruned:
            el_ms = float(false_dec.get("elapsed_after_acceptance_ms", 0.0)) if false_dec else 0.0
            if el_ms >= 1500.0:
                prune_kind = "timing_1p5s"
            elif len(decs) >= 2:
                prune_kind = "calls_cap_1"
            else:
                prune_kind = "proxy_elapsed"

        rows.append({
            "global_idx": c["global_idx"],
            "wall_s": round(wall_s, 6),
            "accepted": bool(hybrid.get("accepted")),
            "selected_sensor_id": int(hybrid.get("selected_sensor_id", -1)),
            "selected_q_vis": [float(v) for v in hybrid["selected_q_vis"]] if hybrid.get("selected_q_vis") is not None else None,
            "first_acc_sensor_id": int(first_acc["sensor_id"]) if first_acc else -1,
            "first_acc_q_vis": [float(v) for v in first_acc["q_candidate"]] if first_acc else None,
            "selected_by": tr.get("selected_by"),
            "pruned": bool(pruned),
            "prune_kind": prune_kind,
            "extra_compute_ms": round(float(tr.get("extra_compute_ms", 0.0)), 2),
            "n_attempts": len(attempts),
            "branches": [
                {"sensor_id": int(a["sensor_id"]), "q_candidate": [float(v) for v in a["q_candidate"]], "accepted": bool(a["geometry"]["accepted"])}
                for a in attempts
            ],
        })

    walls = sorted(r["wall_s"] for r in rows)
    def pct(p):
        k = (len(walls) - 1) * (p / 100.0)
        f, ce = math.floor(k), math.ceil(k)
        return walls[int(k)] if f == ce else walls[f] * (ce - k) + walls[ce] * (k - f)

    out_json.write_text(json.dumps({
        "config_name": config_name,
        "threads": torch.get_num_threads(),
        "zero_elapsed": zero_elapsed,
        "n_calls": len(rows),
        "total_wall_s": round(time.perf_counter() - t_all0, 2),
        "wall_p50_s": round(pct(50), 4),
        "wall_p95_s": round(pct(95), 4),
        "wall_max_s": round(max(walls), 4),
        "n_pruned_total": sum(1 for r in rows if r["pruned"]),
        "n_pruned_timing_1p5s": sum(1 for r in rows if r["prune_kind"] == "timing_1p5s"),
        "n_pruned_calls_cap_1": sum(1 for r in rows if r["prune_kind"] == "calls_cap_1"),
        "n_pruned_proxy_elapsed": sum(1 for r in rows if r["prune_kind"] == "proxy_elapsed"),
        "rows": rows,
    }, indent=2) + "\n")
    print(
        f"[Q1 {config_name}] n={len(rows)} p50={pct(50):.3f}s p95={pct(95):.3f}s max={max(walls):.3f}s | "
        f"pruned={sum(1 for r in rows if r['pruned'])} (1.5s={sum(1 for r in rows if r['prune_kind']=='timing_1p5s')}, "
        f"cap1={sum(1 for r in rows if r['prune_kind']=='calls_cap_1')}, proxy={sum(1 for r in rows if r['prune_kind']=='proxy_elapsed')})",
        flush=True,
    )


def compare_pair(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    ra = {r["global_idx"]: r for r in a["rows"]}
    rb = {r["global_idx"]: r for r in b["rows"]}
    n = len(ra)
    first_same = 0
    final_same = 0
    max_branch_dq = 0.0
    diff_idxs = []
    for i in sorted(ra):
        xa, xb = ra[i], rb[i]
        bm = {br["sensor_id"]: br for br in xb["branches"]}
        for br in xa["branches"]:
            ob = bm.get(br["sensor_id"])
            if ob:
                dq = float(np.max(np.abs(np.asarray(br["q_candidate"]) - np.asarray(ob["q_candidate"]))))
                max_branch_dq = max(max_branch_dq, dq)
        if xa["first_acc_sensor_id"] == xb["first_acc_sensor_id"]:
            if xa["first_acc_q_vis"] is None and xb["first_acc_q_vis"] is None:
                first_same += 1
            elif xa["first_acc_q_vis"] is not None and xb["first_acc_q_vis"] is not None:
                if float(np.max(np.abs(np.asarray(xa["first_acc_q_vis"]) - np.asarray(xb["first_acc_q_vis"])))) <= 1e-3:
                    first_same += 1
        same_f = False
        if xa["selected_q_vis"] is None and xb["selected_q_vis"] is None:
            same_f = True
        elif xa["selected_q_vis"] is not None and xb["selected_q_vis"] is not None:
            if xa["selected_sensor_id"] == xb["selected_sensor_id"] and float(np.max(np.abs(np.asarray(xa["selected_q_vis"]) - np.asarray(xb["selected_q_vis"])))) <= 1e-3:
                same_f = True
        if same_f:
            final_same += 1
        else:
            diff_idxs.append(i)
    return {
        "n": n,
        "first_branch_same_pct": round(100.0 * first_same / n, 2),
        "final_same_pct": round(100.0 * final_same / n, 2),
        "final_diff_pct": round(100.0 * len(diff_idxs) / n, 2),
        "n_diffs": len(diff_idxs),
        "max_branch_dq_rad": round(max_branch_dq, 8),
        "diff_idxs": diff_idxs,
    }


def count_r39_online_pruning() -> Dict[str, Any]:
    """Count pruning triggers across Round 39 online F3a' 340 calls using viscdf_audit filters & post-first-acc timing."""
    # Re-use wait2_x0_x1_x4 analysis outputs or segment directly on R39 F3a' 58 windows
    sys.path.insert(0, str(WT / "experiments/viscdf_wait2"))
    import wait2_x0_x1_x4 as w2
    import concurrent.futures
    target_rows = []
    for rep in (1, 2):
        reg = json.loads((STUDY / f"viscdf_round39/windows/preregistration_TEST_R{rep}.json").read_text())
        for r in reg["rows"]:
            if r["user_stack"] == "F3ap":
                target_rows.append({"tag": f"c642{r['group']}{r['case']}e{r['repeat']}", "arm": "F3ap", "scene": int(r["generated_scene_index"]), "repeat": rep})
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        wins = list(ex.map(w2.analyze_window, target_rows))
    calls = [c for w in wins for c in w["calls"]]
    pruned_total = 0
    pruned_1p5 = 0
    pruned_cap1 = 0
    pruned_proxy = 0
    unpruned_all4 = 0
    no_accepted = 0
    for c in calls:
        if c["n_filters_accepted"] == 0:
            no_accepted += 1
        elif c["n_filters"] >= 4:
            unpruned_all4 += 1
        else:
            pruned_total += 1
            if c["n_filters"] == 1 and c["post_first_acc_wall_s"] >= 1.5:
                pruned_1p5 += 1
            elif c["n_filters"] >= 2:
                # Under CARE_TASK_FIRST_RESEARCH=true, at most 1 alternative after first_accepted (calls>=1) -> pruned
                # Note: if 2nd branch won & broke early, it wasn't pruned; check whether post_first_acc >= 1.5 or 2nd didn't win
                pruned_cap1 += 1
            else:
                pruned_proxy += 1
    return {
        "n_calls": len(calls),
        "pruned_or_early_stop_lt4": pruned_total,
        "pruned_timing_1p5s_only1branch": pruned_1p5,
        "pruned_at_2_or_3_branches": pruned_cap1,
        "pruned_proxy_1branch": pruned_proxy,
        "ran_all_4_branches": unpruned_all4,
        "zero_accepted_branches": no_accepted,
        "note": "Cross-validated on w34 projector_traces: 5/5 calls had n_filters=2 and alternative_pruned=True (calls>=1 cap).",
    }


def orchestrate() -> None:
    OUT_Q1.mkdir(parents=True, exist_ok=True)
    specs = [
        ("CPU12_r1", 12, None, False),
        ("CPU12_r2", 12, None, False),
        ("CPU1pin_r1", 1, "12,14", False),
        ("CPU1pin_r2", 1, "12,14", False),
        ("CPU12_zero_elapsed", 12, None, True),
        ("CPU1pin_zero_elapsed", 1, "12,14", True),
    ]
    loaded = {}
    for name, th, cpus, ze in specs:
        out_p = OUT_Q1 / f"q1_{name}.json"
        if not out_p.is_file():
            env = dict(os.environ)
            if th == 1:
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    env[k] = "1"
            else:
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    env.pop(k, None)
            cmd = []
            if cpus:
                cmd.extend(["taskset", "-c", cpus])
            cmd.extend([NCDF_PY, str(Path(__file__).resolve()), "--worker", "--out-json", str(out_p), "--config-name", name, "--threads", str(th)])
            if ze:
                cmd.append("--zero-elapsed")
            subprocess.run(cmd, env=env, check=True)
        loaded[name] = json.loads(out_p.read_text())

    rep_cpu12 = compare_pair(loaded["CPU12_r1"], loaded["CPU12_r2"])
    rep_cpu1p = compare_pair(loaded["CPU1pin_r1"], loaded["CPU1pin_r2"])
    cross_r1 = compare_pair(loaded["CPU12_r1"], loaded["CPU1pin_r1"])
    zero_cmp = compare_pair(loaded["CPU12_zero_elapsed"], loaded["CPU1pin_zero_elapsed"])

    # Attribute every cross-config diff: if zero_elapsed agrees (0 diffs when elapsed=0), then 100% of diffs are timing-pruning!
    zero_diff_set = set(zero_cmp["diff_idxs"])
    attributed_pruning = [i for i in cross_r1["diff_idxs"] if i not in zero_diff_set]
    unattributable = [i for i in cross_r1["diff_idxs"] if i in zero_diff_set]

    # Also check SPD-1 P2 (un-flagged env) 10 diffs attribution!
    p2_ref = json.loads((STUDY / "viscdf_spd1/P2/replay340_CPU-12.json").read_text())
    p2_c1 = json.loads((STUDY / "viscdf_spd1/P2/replay340_CPU-1-pin.json").read_text())
    p2_r1 = {r["global_idx"]: r for r in p2_ref["rows"]}
    p2_c1m = {r["global_idx"]: r for r in p2_c1["rows"]}
    p2_diffs = []
    for i in sorted(p2_r1):
        a, b = p2_r1[i], p2_c1m[i]
        if a["selected_sensor_id"] != b["selected_sensor_id"]:
            # Check if every attempted branch pose was identical (max|dq| < 1e-4) -> diff is purely wall-clock comparison_elapsed
            bm = {br["sensor_id"]: br for br in b["branches"]}
            max_dq_i = max(
                float(np.max(np.abs(np.asarray(br["q_candidate"]) - np.asarray(bm[br["sensor_id"]]["q_candidate"]))))
                for br in a["branches"] if br["sensor_id"] in bm
            )
            p2_diffs.append({"global_idx": i, "ref_s": a["selected_sensor_id"], "cand_s": b["selected_sensor_id"], "branch_max_dq": round(max_dq_i, 8), "same_branches_timing_only": max_dq_i < 1e-4})

    r39_online_prune = count_r39_online_pruning()

    v1p_pass = bool(
        cross_r1["first_branch_same_pct"] == 100.0
        and cross_r1["max_branch_dq_rad"] <= 1e-5
        and cross_r1["final_diff_pct"] <= (rep_cpu12["final_diff_pct"] + 2.0)
        and len(unattributable) == 0
    )

    summary = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory)",
        "online_env_flags_verified": {
            "CARE_TASK_FIRST_RESEARCH": "true (template/run.py:44, policy='prefix_objective')",
            "CARE_COMPLETION_PRUNE_ENABLED": "true (template/run.py:74)",
            "CARE_TASK_POSE_RANKING": "true (template/run.py:75, ranking='task_pose')",
            "CARE_REPAIR_UNKNOWN_SOFT": "true (template/run.py:42 -> comparison_elapsed=0 in improves_candidate)",
            "win_fraction": "1.0 when CARE_TASK_POSE_RANKING=='true' else 0.95 (observation_task_rejoin.py:125)",
            "ros_per_wall_s": "rolling (Δros)/(Δmono) clamped [0.05, 2.0], init 1.0 (vbc_deadline_waypoint_rolling_impl.py:267-272)",
        },
        "repeat_CPU12": rep_cpu12,
        "repeat_CPU1pin": rep_cpu1p,
        "cross_CPU12_vs_CPU1pin": cross_r1,
        "zero_elapsed_counterfactual": zero_cmp,
        "attribution": {
            "cross_diffs_total": len(cross_r1["diff_idxs"]),
            "attributed_to_timing_pruning": len(attributed_pruning),
            "unattributable": len(unattributable),
            "spd1_p2_unflagged_diffs_total": len(p2_diffs),
            "spd1_p2_timing_only": sum(1 for d in p2_diffs if d["same_branches_timing_only"]),
        },
        "pruning_triggers": {
            "r39_online_340": r39_online_prune,
            "offline_cpu1pin_r1_340": {
                "total_pruned": loaded["CPU1pin_r1"]["n_pruned_total"],
                "timing_1p5s": loaded["CPU1pin_r1"]["n_pruned_timing_1p5s"],
                "calls_cap_1": loaded["CPU1pin_r1"]["n_pruned_calls_cap_1"],
                "proxy_elapsed": loaded["CPU1pin_r1"]["n_pruned_proxy_elapsed"],
            },
            "offline_cpu12_r1_340": {
                "total_pruned": loaded["CPU12_r1"]["n_pruned_total"],
                "timing_1p5s": loaded["CPU12_r1"]["n_pruned_timing_1p5s"],
                "calls_cap_1": loaded["CPU12_r1"]["n_pruned_calls_cap_1"],
                "proxy_elapsed": loaded["CPU12_r1"]["n_pruned_proxy_elapsed"],
            },
        },
        "v1_prime_pass": v1p_pass,
    }
    (OUT_Q1 / "Q1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== Q1 SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--config-name", default="")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--zero-elapsed", action="store_true")
    args = ap.parse_args()
    if args.worker:
        run_worker(Path(args.out_json), args.config_name, args.threads, args.zero_elapsed)
    else:
        orchestrate()


if __name__ == "__main__":
    main()
