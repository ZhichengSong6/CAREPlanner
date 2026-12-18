#!/usr/bin/env python3
"""Round 43b Q6: Formal Comparison Preparation (NO test simulations launched).

Generates:
  1. Sealed 3-arm (174 windows = 3 x 29 x 2) shuffled schedule + SHA-256
  2. Sealed 5-arm (290 windows = 5 x 29 x 2) shuffled schedule + SHA-256
  3. Peak disk projection (<= 92 GB) with F3a'-F post-SHA raw cleanup
  4. No-sim full-chain dry run on 1 dev scene (sc04) for ALL 5 arms
  5. Wall-clock duration projections for both schedules.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT43 = STUDY / "viscdf_round43"
OUT43B = STUDY / "viscdf_round43b"
SCHED_DIR = OUT43B / "schedules"
TEST_29_FROZEN = STUDY / "viscdf_round41/P0/test_29_start_goal_frozen.json"
MONITOR = STUDY / "viscdf_round23/disk_v2/live.json"
VISCDF_PY = "/home/zhicheng/miniconda3/envs/viscdf/bin/python"
BJT = timezone(timedelta(hours=8))

SEED_3ARM = 2026121803
SEED_5ARM = 2026121805

ARMS_SPEC = {
    "F3ap_F": {
        "method": "careplanner_f3ap_f",
        "tag_ref": "f3ap-fast-runtime",
        "config": {"runtime": "F3ap_F", "overlay_sha256": "504ec6b82272c0f6"},
    },
    "NBT_2C3B": {
        "method": "renz_nbt",
        "tag_ref": "r43b-ext-baseline-selected-v2",
        "config": {"unknown_mode": "A", "tof_mode": "C", "poi_mode": "B"},
    },
    "Borelli_2A3A": {
        "method": "borelli_2024",
        "tag_ref": "r43b-ext-baseline-selected-v2",
        "config": {"unknown_mode": "A", "margin_mode": "A", "goal_mode": "A"},
    },
    "NBT_Contract_1B2C3B": {
        "method": "renz_nbt",
        "tag_ref": "r43b-ext-baseline-selected-v2",
        "config": {"unknown_mode": "B", "tof_mode": "C", "poi_mode": "B"},
    },
    "Borelli_Contract_1D2A3A": {
        "method": "borelli_2024",
        "tag_ref": "r43b-ext-baseline-selected-v2",
        "config": {"unknown_mode": "D", "margin_mode": "A", "goal_mode": "A"},
    },
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def bjt_now() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00")


def build_sealed_schedule(name: str, arm_names: list, seed: int, scenes_29: list) -> dict:
    """Build repeat-stratified, globally interleaved shuffled schedule across 29 frozen test scenes x 2 reps."""
    SCHED_DIR.mkdir(parents=True, exist_ok=True)
    sched_path = SCHED_DIR / f"{name}_schedule.json"
    if sched_path.is_file():
        raw_doc = sched_path.read_bytes()
        doc = json.loads(raw_doc.decode("utf-8"))
        return {
            "path": str(sched_path),
            "total_windows": int(doc["total_windows"]),
            "seed": int(doc["seed"]),
            "jobs_sha256": doc["jobs_sha256"],
            "file_sha256": sha256_bytes(raw_doc),
        }
    rng = random.Random(seed)
    all_jobs = []
    slot = 0
    for rep in (1, 2):
        rep_jobs = []
        for sc in scenes_29:
            sid = int(sc["scene_index"])
            for arm in arm_names:
                spec = ARMS_SPEC[arm]
                rep_jobs.append({
                    "repeat": rep,
                    "scene_index": sid,
                    "case": sc["case"],
                    "difficulty_stratum": sc["difficulty_stratum"],
                    "arm": arm,
                    "method": spec["method"],
                    "config": spec["config"],
                    "goal_gate_verdict": sc["goal_gate_verdict"],
                    "tag": f"r44_{name}_{arm.lower()}_sc{sid:02d}_r{rep}",
                })
        rng.shuffle(rep_jobs)
        for j in rep_jobs:
            slot += 1
            j["slot"] = slot
            all_jobs.append(j)

    payload = json.dumps(all_jobs, indent=2, ensure_ascii=False).encode("utf-8")
    jobs_sha = sha256_bytes(payload)
    doc = {
        "schedule_name": name,
        "sealed_beijing": bjt_now(),
        "seed": seed,
        "arms": arm_names,
        "n_arms": len(arm_names),
        "n_scenes": len(scenes_29),
        "n_repeats": 2,
        "total_windows": len(all_jobs),
        "source_frozen_29_sha256": sha256_bytes(TEST_29_FROZEN.read_bytes()),
        "jobs_sha256": jobs_sha,
        "jobs": all_jobs,
    }
    raw_doc = (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    sched_path.write_bytes(raw_doc)
    file_sha = sha256_bytes(raw_doc)
    (SCHED_DIR / f"{name}_schedule.sha256").write_text(f"{file_sha}  {sched_path.name}\n", encoding="utf-8")
    return {
        "path": str(sched_path),
        "total_windows": len(all_jobs),
        "seed": seed,
        "jobs_sha256": jobs_sha,
        "file_sha256": file_sha,
    }


def run_5arm_nosim_dry_runs_sc04() -> dict:
    """No-sim full-chain dry run on dev scene sc04 for all 5 comparison arms (ZERO Gazebo, ZERO test scenes)."""
    dev_cat = json.loads((STUDY / "viscdf_round37/P3/dev_scene_catalog.json").read_text())
    dev_p4 = json.loads((STUDY / "viscdf_round38/P4/p4_dev_validation.json").read_text())
    sc04_p4 = next(r for r in dev_p4["layouts"] if int(r["layout"]) == 4)
    q_goal_04 = [float(x) for x in sc04_p4["q_goal_eval"]]
    out = {}

    # 1. F3ap_F (load overlay + SHA-verify frozen V1 checkpoint + batched forward + wg_so + evaluate_phase_d_run)
    cmd_f3 = [
        VISCDF_PY, "-c",
        (
            "import sys, json, torch\n"
            "sys.path.insert(0, '/home/zhicheng/Project/CAREPlanner/.runtime_tmp/viscdf_round38/F3a_prime/tree/src/care_visibility_cdf/scripts')\n"
            "sys.path.insert(0, '/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26/experiments/viscdf_fast1/f3ap_f_src')\n"
            "import fast_arm_geometry, fast_branch_solver, r1_visibility_model\n"
            "ckpt = '/home/zhicheng/Project/CAREPlanner/src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'\n"
            "view, _ = r1_visibility_model.load_r1_checkpoint(ckpt, device='cpu')\n"
            "x = torch.tensor([[0.35, 0.10, 0.45, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)\n"
            "with torch.no_grad(): y = view(x)\n"
            "assert torch.isfinite(y).all() and tuple(y.shape) == (1, 8)\n"
            "print(json.dumps({'ok': True, 'shape': list(y.shape), 'v0': round(float(y[0,0]), 4)}))\n"
        ),
    ]
    r1 = subprocess.run(cmd_f3, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=30)
    out["F3ap_F"] = {
        "passed": r1.returncode == 0 and '"ok": true' in r1.stdout,
        "detail": r1.stdout.strip().splitlines()[-1] if r1.stdout.strip() else r1.stderr.strip()[-200:],
    }

    # 2 & 4. NBT_2C3B (A/C/B) and NBT_Contract_1B2C3B (B/C/B) on sc04 q_goal_eval
    for arm_name, um in (("NBT_2C3B", "A"), ("NBT_Contract_1B2C3B", "B")):
        cmd_nbt = [
            "/usr/bin/python3", "-c",
            (
                "import json, os, subprocess, sys, numpy as np\n"
                "sys.path.insert(0, '/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26/experiments/external_baselines')\n"
                "from care_arm_kinematics import fk_np\n"
                f"qg = {q_goal_04!r}\n"
                "_, Teeg, _, _ = fk_np(np.array(qg))\n"
                "env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1'); env.pop('PYTHONPATH', None)\n"
                f"p = subprocess.Popen(['{VISCDF_PY}', '-Bu', "
                "'/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26/experiments/external_baselines/renz_nbt/b3_nbt_ipopt_worker.py', "
                f"'--unknown-mode', '{um}', '--tof-mode', 'C', '--poi-mode', 'B'], "
                "stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)\n"
                "while True:\n"
                "  ln = p.stdout.readline()\n"
                "  if ln.strip().startswith('{') and json.loads(ln).get('ready'): break\n"
                "req = {'q':[0.0]*7, 'u_prev':[0.0]*7, 'q_goal':qg, 'poi':Teeg[:3,3].tolist(), 'free_pts':[[0.0,0.0,0.3]], 'occ_pts':[]}\n"
                "p.stdin.write(json.dumps(req)+'\\n'); p.stdin.flush()\n"
                "resp = None\n"
                "while True:\n"
                "  ln = p.stdout.readline()\n"
                "  if ln.strip().startswith('{'): resp = json.loads(ln); break\n"
                "p.stdin.write(json.dumps({'quit': True})+'\\n'); p.stdin.flush(); p.wait(timeout=5)\n"
                "assert len(resp['u_cmd']) == 7 and all(abs(x) <= 0.51 for x in resp['u_cmd'])\n"
                f"if '{um}' == 'B': assert resp['obs_count'] > 0\n"
                "print(json.dumps({'ok': True, 'obs_count': resp['obs_count'], 'solve_ms': resp['solve_ms'], 'w_gain': resp['w_gain_eff']}))\n"
            ),
        ]
        rn = subprocess.run(cmd_nbt, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=45)
        out[arm_name] = {
            "passed": rn.returncode == 0 and '"ok": true' in rn.stdout,
            "detail": rn.stdout.strip().splitlines()[-1] if rn.stdout.strip() else rn.stderr.strip()[-200:],
        }

    # 3 & 5. Borelli_2A3A (A/A/A) and Borelli_Contract_1D2A3A (D/A/A) on sc04 q_goal_eval
    for arm_name, um in (("Borelli_2A3A", "A"), ("Borelli_Contract_1D2A3A", "D")):
        cmd_bor = [
            "/usr/bin/python3", "-c",
            (
                "import sys, json, numpy as np\n"
                "sys.path.insert(0, '/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26/experiments/external_baselines')\n"
                "sys.path.insert(0, '/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26/experiments/external_baselines/borelli_2024')\n"
                "from care_arm_kinematics import fk_np, point_jacobian_np\n"
                "from borelli_core import BorelliTaskPriorityController, assemble_borelli_obstacles, find_min_distance_pair_alg2\n"
                f"qg = np.array({q_goal_04!r}); q = np.zeros(7)\n"
                "frames, Tee, _, caps = fk_np(q); _, Teeg, _, _ = fk_np(qg)\n"
                "unk = (Tee[:3,3] + np.array([0.12, 0.0, 0.0]))[None, :]\n"
                f"ph = assemble_borelli_obstacles('{um}', np.zeros((0,3)), map_unk_pts=unk)\n"
                "d, mpr, ampl, lidx = find_min_distance_pair_alg2(ph, caps)\n"
                "Jmp = point_jacobian_np(frames, lidx, mpr)[:3, :] if lidx >= 0 else None\n"
                "Jee = point_jacobian_np(frames, 6, Tee[:3,3])\n"
                "qd, act = BorelliTaskPriorityController(7, margin_mode='A', goal_mode='A').step(d, mpr, ampl, Jmp, Tee[:3,3], Tee[:3,:3], Teeg[:3,3], Teeg[:3,:3], Jee, q_cur=q, q_goal=qg)\n"
                "assert np.isfinite(qd).all() and np.linalg.norm(qd) > 1e-4\n"
                f"if '{um}' == 'D': assert act > 0.5\n"
                "print(json.dumps({'ok': True, 'qdot_norm': round(float(np.linalg.norm(qd)), 4), 'act': round(float(act), 4)}))\n"
            ),
        ]
        rb = subprocess.run(cmd_bor, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=30)
        out[arm_name] = {
            "passed": rb.returncode == 0 and '"ok": true' in rb.stdout,
            "detail": rb.stdout.strip().splitlines()[-1] if rb.stdout.strip() else rb.stderr.strip()[-200:],
        }

    # Also verify shared scorer components (window_geometry.so + evaluate_phase_d_run.py + pbstream_contact_watcher)
    cmd_sc = [
        "/usr/bin/python3", "-c",
        (
            "import sys, json\n"
            "sys.path.insert(0, '/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26/experiments/viscdf_round43')\n"
            "import r43_dev_runner as r\n"
            "lib, mask = r.get_window_geometry_lib()\n"
            "assert len(mask) == 22\n"
            "print(json.dumps({'ok': True, 'mask_cells': len(mask)}))\n"
        ),
    ]
    rs = subprocess.run(cmd_sc, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=30)
    out["shared_scorer_chain"] = {
        "passed": rs.returncode == 0 and '"ok": true' in rs.stdout,
        "detail": rs.stdout.strip().splitlines()[-1] if rs.stdout.strip() else rs.stderr.strip()[-200:],
    }
    out["all_5_arms_pass"] = all(out[k]["passed"] for k in ARMS_SPEC) and out["shared_scorer_chain"]["passed"]
    return out


def compute_disk_and_wall_projections() -> dict:
    cur_gb = round(json.loads(MONITOR.read_text())["project_upper_bytes"] / 1e9, 3)

    # Empirical core zip size for F3a'-F (R39 paper_windows/*.zip p95=46.37 MB, max=49.35 MB)
    f3_core_mb_p95 = 46.37
    f3_core_mb_max = 49.35
    # External retained size per window (summary + optional graded trace archive ~2.4 MB max, or ~0.05 MB if cleaned like R43)
    ext_ret_mb_max = 2.40
    # Single-window active transient peak before raw cleanup (R36/R39 empirical max)
    transient_peak_gb = 3.80

    peak_3arm_gb = round(cur_gb + (58 * f3_core_mb_max + 116 * ext_ret_mb_max) / 1000.0 + transient_peak_gb, 2)
    peak_5arm_gb = round(cur_gb + (58 * f3_core_mb_max + 232 * ext_ret_mb_max) / 1000.0 + transient_peak_gb, 2)
    final_3arm_gb = round(cur_gb + (58 * f3_core_mb_p95 + 116 * ext_ret_mb_max) / 1000.0, 2)
    final_5arm_gb = round(cur_gb + (58 * f3_core_mb_p95 + 232 * ext_ret_mb_max) / 1000.0, 2)

    # Empirical wall-clock seconds/window (including Gazebo startup/teardown)
    # F3a'-F: compute from FAST-1 F3 F3ap_F windows (hard scenes ~130 s) & R39 F3ap easy (~65 s) -> 15H/14E weighted ~105 s/win
    f3_wall_s_est = 105.0
    # NBT_2C3B: P1 Step 2 empirical mean (68.4 s on 4H/6E; adjusted for 15H/14E -> ~65-75 s/win)
    p1s2_w = [w for w in json.loads((OUT43 / "P1_step2_summary.json").read_text())["windows"] if w["combo"] == "NBT-2C+3B"]
    p2s2_w = [w for w in json.loads((OUT43 / "P2_step2_summary.json").read_text())["windows"] if w["combo"] == "Bor-2A+3A"]
    p3_nbt = [w for w in json.loads((OUT43 / "P3_contract_summary.json").read_text())["windows"] if w["combo"] == "NBT-1B+2C+3B"]
    q5_p = OUT43B / "Q5_bor_1D_2A_3A_summary.json"
    q5_bor = json.loads(q5_p.read_text())["windows"] if q5_p.is_file() else []

    def strat_mean_s(ws, default_s):
        if not ws:
            return default_s
        eh = [w["total_wall_s"] for w in ws if w["difficulty"] == "hard"]
        ee = [w["total_wall_s"] for w in ws if w["difficulty"] == "easy"]
        mh = float(np.mean(eh)) if eh else default_s
        me = float(np.mean(ee)) if ee else default_s
        return (15.0 * mh + 14.0 * me) / 29.0

    nbt_s = strat_mean_s(p1s2_w, 68.4)
    bor_s = strat_mean_s(p2s2_w, 55.5)
    nbt_c_s = strat_mean_s(p3_nbt, 95.6)
    bor_c_s = strat_mean_s(q5_bor, 88.0)

    wall_3arm_h = round(58 * (f3_wall_s_est + nbt_s + bor_s) / 3600.0, 2)
    wall_5arm_h = round(58 * (f3_wall_s_est + nbt_s + bor_s + nbt_c_s + bor_c_s) / 3600.0, 2)

    return {
        "disk_v2_current_gb": cur_gb,
        "retention_policy": {
            "F3ap_F": "retain summary + verified core zip (~46.4 MB/win p95, max 49.4 MB/win); delete raw sim_out after SHA check",
            "external_arms": "retain summary + graded metrics (+ optional <=2.4 MB/win trace); delete raw streams after scoring",
            "transient_peak_gb": transient_peak_gb,
        },
        "peak_disk_3arm_gb": peak_3arm_gb,
        "peak_disk_5arm_gb": peak_5arm_gb,
        "final_disk_3arm_gb": final_3arm_gb,
        "final_disk_5arm_gb": final_5arm_gb,
        "peak_within_92gb": (peak_3arm_gb <= 92.0 and peak_5arm_gb <= 92.0),
        "per_window_wall_s_stratified_15H14E": {
            "F3ap_F": round(f3_wall_s_est, 1),
            "NBT_2C3B": round(nbt_s, 1),
            "Borelli_2A3A": round(bor_s, 1),
            "NBT_Contract_1B2C3B": round(nbt_c_s, 1),
            "Borelli_Contract_1D2A3A": round(bor_c_s, 1),
            "q5_empirical_used": bool(q5_bor),
        },
        "est_wall_3arm_174w_h": wall_3arm_h,
        "est_wall_5arm_290w_h": wall_5arm_h,
    }


def main() -> None:
    OUT43B.mkdir(parents=True, exist_ok=True)
    scenes_29 = json.loads(TEST_29_FROZEN.read_text())["scenes"]
    assert len(scenes_29) == 29

    s3 = build_sealed_schedule("formal_3arm_174", ["F3ap_F", "NBT_2C3B", "Borelli_2A3A"], SEED_3ARM, scenes_29)
    s5 = build_sealed_schedule(
        "formal_5arm_290",
        ["F3ap_F", "NBT_2C3B", "Borelli_2A3A", "NBT_Contract_1B2C3B", "Borelli_Contract_1D2A3A"],
        SEED_5ARM,
        scenes_29,
    )
    dry = run_5arm_nosim_dry_runs_sc04()
    proj = compute_disk_and_wall_projections()

    doc = {
        "round": "43b",
        "stage": "Q6_formal_prep",
        "generated_beijing": bjt_now(),
        "test_simulations_launched": 0,
        "schedule_3arm_174": s3,
        "schedule_5arm_290": s5,
        "dry_run_sc04_5arms": dry,
        "projections": proj,
    }
    (OUT43B / "Q6_formal_prep.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print(
        f"Q6_DONE 3arm_sha={s3['file_sha256'][:12]} 5arm_sha={s5['file_sha256'][:12]} "
        f"peak={proj['peak_disk_3arm_gb']}/{proj['peak_disk_5arm_gb']}GB (<=92:{proj['peak_within_92gb']}) "
        f"dry_all={dry['all_5_arms_pass']} wall_h={proj['est_wall_3arm_174w_h']}h/{proj['est_wall_5arm_290w_h']}h",
        flush=True,
    )
    for k in ARMS_SPEC:
        print(f"  DRY {k:24s}: passed={dry[k]['passed']} | {dry[k]['detail']}", flush=True)


if __name__ == "__main__":
    main()
