#!/usr/bin/env python3
"""Round 45b R3: External Baseline Dev-Scene Re-Selection with Fixed Perception Pipeline & R2 Liveness Gate.

Strictly 10 GEN-dev scenes ONLY (ZERO test scenes!).
Enforces:
  - R1 fixed frozen sensor->map pipeline (sensor_only_map_gate.py + valid_ray_node.py + CARE_NO_RETURN_FREE=true
    + CARE_NO_RETURN_INTRINSICS=gazebo_square + frozen confidence_map_node & tof_fusion_self_filter_node)
  - R2 Perception Liveness Gate on EVERY window (ever_seen > 0 & FREE increases within 2s; all subscribed topics
    count > 0 & max gap < 0.5s). Any liveness/infra failure retries up to 2 times in same slot; halts if unrecovered.
  - Revised Round 43b tie-break: success DESC -> contact ASC -> median arrival sim_s ASC.
  - Inline computation of all 5 graded UNKNOWN metrics + NEW A3 unsaturated UNKNOWN-union SDF (unk_union_sdf_min_mm)
    BEFORE immediate raw cleanup so disk_v2 stays <= 92 GB.

Stages (121 dev windows total):
  1. NBT Step 1: 9 combos (NBT-1=A, 2{A,B,C} x 3{A,B,C}) x 5 Step-1 scenes = 45w
  2. NBT Step 2: Top-2 combos x 10 dev scenes x 2 reps = 40w -> select winning NBT-2?+3?
  3. Borelli 2A3A 6-window verification: sc04, sc06, sc17, sc19, sc26, sc39 (rep 1) vs R43 P2_step2
  4. Contract variants: NBT-1B+<selected>, Bor-1D+2A+3A, Bor-1D+2C+3A x 10 dev scenes = 30w
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT43 = STUDY / "viscdf_round43"
OUT45 = STUDY / "viscdf_round45"
R3_DIR = OUT45 / "R3_dev"
EXT_DIR = WT / "experiments/external_baselines"
CODE43 = WT / "experiments/viscdf_round43"
CODE45 = WT / "experiments/viscdf_round45"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(EXT_DIR))
sys.path.insert(0, str(CODE43))
sys.path.insert(0, str(CODE45))

import b3_smoke_runner as b3
import perception_liveness_gate as plg
import r43_dev_runner as r43
import unk_union_sdf as uusdf

STEP1_LAYOUTS = (4, 17, 6, 19, 26)
BORELLI_VERIFY_LAYOUTS = (4, 6, 17, 19, 26, 39)  # 3 Easy (4, 17, 39) + 3 Hard (6, 19, 26)
SHUFFLE_SEED = 2026121945
DISK_HARD_CAP_GB = 92.0


def bjt_now() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00")


def rank_combos_v2(rows: List[dict], combos_order: List[str]) -> List[dict]:
    """Revised Round 43b tie-break: 1. success DESC, 2. contact ASC, 3. median arrival_sim_s ASC."""
    by_c: Dict[str, List[dict]] = {c: [] for c in combos_order}
    for r in rows:
        by_c[r["combo"]].append(r)
    stats = []
    for c in combos_order:
        rs = by_c[c]
        n = len(rs)
        succ = sum(1 for r in rs if r["outcome"]["success"])
        cont = sum(1 for r in rs if r["outcome"]["contact"])
        stuck = sum(1 for r in rs if r["outcome"]["stuck"])
        unk5 = sum(1 for r in rs if r["outcome"]["unk_below_5mm"])
        arr_ts = [float(r["outcome"]["arrival_sim_s"]) for r in rs if r["outcome"]["success"] and r["outcome"].get("arrival_sim_s") is not None]
        med_arr = round(float(np.median(arr_ts)), 2) if arr_ts else None
        mins_s = [float(r["outcome"]["unknown_min_signed_mm"]) for r in rs if r["outcome"].get("unknown_min_signed_mm") is not None]
        u_sdfs = [float(r["outcome"]["unk_union_sdf_min_mm"]) for r in rs if r["outcome"].get("unk_union_sdf_min_mm") is not None]
        stats.append({
            "combo": c,
            "n": n,
            "success": succ,
            "contact": cont,
            "stuck": stuck,
            "unk_lt_5mm": unk5,
            "median_arrival_s": med_arr,
            "unknown_min_signed_mm_med": round(float(np.median(mins_s)), 2) if mins_s else None,
            "unknown_min_signed_mm_worst": round(float(np.min(mins_s)), 2) if mins_s else None,
            "unk_union_sdf_min_mm_med": round(float(np.median(u_sdfs)), 2) if u_sdfs else None,
            "unk_union_sdf_min_mm_worst": round(float(np.min(u_sdfs)), 2) if u_sdfs else None,
            "_sort_key": (-succ, cont, float("inf") if med_arr is None else med_arr, c),
        })
    stats.sort(key=lambda x: x["_sort_key"])
    for rank_i, st in enumerate(stats, 1):
        st["rank"] = rank_i
        st.pop("_sort_key", None)
    return stats


def run_one_dev_window(job: dict, scenes: Dict[int, dict], window_s: float = 60.0) -> dict:
    """Run one R3 dev window with fixed R1 pipeline, R2 liveness gate (max 2 retries), & A3 unsaturated SDF."""
    tag = job["tag"]
    method = job["method"]
    lay = int(job["layout"])
    scene = scenes[lay]
    cfg = job["config"]

    win_dir = R3_DIR / "windows" / tag
    sum_p = win_dir / "window_summary.json"
    if sum_p.is_file():
        prev = json.loads(sum_p.read_text())
        if prev.get("completed_valid") and (prev.get("liveness_gate") or {}).get("passed"):
            return prev

    retries_used = 0
    retry_reasons = []

    for attempt in (1, 2, 3):
        d_pre = r43.disk_v2_gb()
        if d_pre > DISK_HARD_CAP_GB:
            raise RuntimeError(f"HARD STOP: disk_v2={d_pre:.3f}GB > {DISK_HARD_CAP_GB} GB before {tag}")

        if win_dir.exists():
            shutil.rmtree(win_dir)
        win_dir.mkdir(parents=True, exist_ok=True)
        contact_dir = win_dir / "contacts"
        contact_dir.mkdir(parents=True, exist_ok=True)

        rec_script = R3_DIR / "r45_recorder.py"
        r43.write_r43_recorder_script(rec_script)
        gz_launch = r43.prepare_r43_gazebo_launch()
        setup_cmd, prior_yaml = b3.prepare_isolated_frozen_env()

        port_ros = 11361 + (abs(hash(f"{tag}_{attempt}")) % 40)
        port_gz = 11461 + (abs(hash(f"{tag}_{attempt}")) % 40)
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port_ros}"
        env["GAZEBO_MASTER_URI"] = f"http://127.0.0.1:{port_gz}"
        env["CARE_SIM_SEED"] = "2026112620"
        env["CARE_DIAGNOSTIC_PRIOR_CELL_FILTER"] = str(STUDY / "612_round14/matched_prior_1227.json")
        env["CARE_WORLD_CONTACT_DIRECTORY"] = str(contact_dir)
        env["ROS_LOG_DIR"] = f"/tmp/r45_r3_log_{tag}_a{attempt}"

        procs: List[subprocess.Popen] = []
        blocker = None
        t_total_0 = time.monotonic()

        try:
            p_core = subprocess.Popen(
                ["bash", "-lc", f"{setup_cmd} && exec roscore -p {port_ros}"],
                env=env, preexec_fn=os.setsid,
                stdout=(win_dir / "roscore.log").open("w"), stderr=subprocess.STDOUT,
            )
            procs.append(p_core)
            time.sleep(2.5)

            p_gz = subprocess.Popen(
                ["bash", "-lc",
                 f"{setup_cmd} && exec roslaunch '{gz_launch}' "
                 f"world_file:='{scene['world']}' gazebo_gui:=false enable_rgb:=false"],
                env=env, preexec_fn=os.setsid,
                stdout=(win_dir / "gazebo.log").open("w"), stderr=subprocess.STDOUT,
            )
            procs.append(p_gz)

            t_wait = time.monotonic()
            js_ready = False
            while time.monotonic() - t_wait < 45.0:
                rc = subprocess.run(
                    ["bash", "-lc", f"{setup_cmd} && timeout 2 rostopic echo -n 1 /care_arm/joint_states >/dev/null 2>&1"],
                    env=env,
                ).returncode
                if rc == 0:
                    js_ready = True
                    break
                time.sleep(1.0)
            if not js_ready:
                blocker = "gazebo_joint_states_timeout"
                raise RuntimeError(blocker)

            p_tof = subprocess.Popen(
                ["bash", "-lc", f"{setup_cmd} && exec roslaunch care_confidence_map tof_fusion_self_filter.launch"],
                env=env, preexec_fn=os.setsid,
                stdout=(win_dir / "tof_fusion.log").open("w"), stderr=subprocess.STDOUT,
            )
            procs.append(p_tof)

            p_map = subprocess.Popen(
                ["bash", "-lc",
                 f"{setup_cmd} && exec roslaunch care_confidence_map confidence_map.launch "
                 f"config_file:='{prior_yaml}' body_prior_geometry_backend:=primitive "
                 f"query_dedicated_queue:=true initialize_body_prior_once:=true"],
                env=env, preexec_fn=os.setsid,
                stdout=(win_dir / "confidence_map.log").open("w"), stderr=subprocess.STDOUT,
            )
            procs.append(p_map)

            p_lim = subprocess.Popen(
                ["bash", "-lc",
                 f"{setup_cmd} && rosparam load /tmp/b3_frozen_src/egocentric_arm_planner/config/planner_phase1_c4_3_planner.yaml /joint_velocity_rate_limiter && "
                 f"exec /usr/bin/python3 -Bu /tmp/b3_frozen_src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py "
                 f"__name:=joint_velocity_rate_limiter _rate:=100.0 "
                 f"_input_topic:=/care_planner/execution/tracker_velocity_desired "
                 f"_output_topic:=/care_arm/arm_group_velocity_controller/command _input_timeout:=0.25"],
                env=env, preexec_fn=os.setsid,
                stdout=(win_dir / "limiter.log").open("w"), stderr=subprocess.STDOUT,
            )
            procs.append(p_lim)

            # R1 fixed ray bridge
            arm_token = f"r45r3_{tag}_a{attempt}_{int(time.time_ns())}"
            env["CARE_BENCHMARK_ARM_TOKEN"] = arm_token
            procs.extend(b3.start_frozen_ray_bridge(setup_cmd, env, win_dir, arm_token))

            p_rec = subprocess.Popen(
                ["bash", "-lc", f"{setup_cmd} && exec /usr/bin/python3 -Bu '{rec_script}' '{win_dir}'"],
                env=env, preexec_fn=os.setsid,
                stdout=(win_dir / "recorder.log").open("w"), stderr=subprocess.STDOUT,
            )
            procs.append(p_rec)
            time.sleep(1.0)

            contact_csv = contact_dir / "contacts.csv"
            if method == "borelli_2024":
                node_script = EXT_DIR / "borelli_2024/b3_borelli_ros_node.py"
                extra = (
                    f"--unknown-mode {cfg['unknown_mode']} "
                    f"--margin-mode {cfg['margin_mode']} "
                    f"--goal-mode {cfg['goal_mode']} "
                    f"--contact-csv '{contact_csv}'"
                )
            else:
                node_script = EXT_DIR / "renz_nbt/b3_nbt_ros_node.py"
                extra = (
                    f"--unknown-mode {cfg['unknown_mode']} "
                    f"--tof-mode {cfg['tof_mode']} "
                    f"--poi-mode {cfg['poi_mode']} "
                    f"--contact-csv '{contact_csv}'"
                )

            p_node = subprocess.Popen(
                ["bash", "-lc",
                 f"{setup_cmd} && exec /usr/bin/python3 -Bu '{node_script}' "
                 f"--q-goal '{json.dumps(scene['q_goal_eval'])}' --out-dir '{win_dir}' --window-s {window_s} {extra}"],
                env=env, preexec_fn=os.setsid,
                stdout=(win_dir / "baseline_node.log").open("w"), stderr=subprocess.STDOUT,
            )
            procs.append(p_node)
            try:
                p_node.wait(timeout=max(120.0, window_s * 12.0))
            except subprocess.TimeoutExpired:
                blocker = "baseline_node_wall_timeout"
                b3.kill_pgrp(p_node)

            try:
                os.killpg(os.getpgid(p_rec.pid), signal.SIGINT)
                p_rec.wait(timeout=8.0)
            except Exception:
                b3.kill_pgrp(p_rec)
        except Exception as exc:
            if blocker is None:
                blocker = f"{type(exc).__name__}: {exc}"
        finally:
            for p in reversed(procs):
                b3.kill_pgrp(p)
            subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
            subprocess.run(["rm", "-rf", f"/tmp/r45_r3_log_{tag}_a{attempt}"])
            time.sleep(1.5)

        total_wall_s = round(time.monotonic() - t_total_0, 2)
        status_p = win_dir / "smoke_node_status.json"
        node_status = json.loads(status_p.read_text()) if status_p.is_file() else {}
        scored = r43.score_window_offline(win_dir, scene, node_status, window_s=window_s) if node_status else {
            "success": False, "reached_raw": False, "contact": False, "unk_below_5mm": False, "stuck": True,
        }

        # Compute A3 unsaturated UNKNOWN-union SDF BEFORE cleaning raw streams!
        sdf_start_mm = sdf_min_mm = None
        if node_status and (win_dir / "js_trace.npz").is_file() and (win_dir / "map_grids.npz").is_file():
            arm_ns = int(node_status.get("arm_clock_ns") or 0)
            end_ns = int(node_status.get("end_clock_ns") or (arm_ns + int(window_s * 1e9)))
            cutoff_ns = min(end_ns, arm_ns + int(window_s * 1e9))
            fc_s = scored.get("first_contact_sim_s")
            eff_hi = min(cutoff_ns, arm_ns + int(round(fc_s * 1e9))) if (scored.get("contact") and fc_s is not None) else cutoff_ns
            with np.load(win_dir / "js_trace.npz") as jz, np.load(win_dir / "map_grids.npz") as mz:
                t_all, q_all = jz["t_ns"], jz["q"]
                m_w = (t_all >= arm_ns) & (t_all <= eff_hi)
                sdf_start_mm, sdf_min_mm = uusdf.compute_trajectory_unk_union_sdf_mm(
                    t_all[m_w], q_all[m_w], mz["t_ns"], mz["grids"], stride=5
                )
        scored["unk_union_sdf_start_mm"] = sdf_start_mm
        scored["unk_union_sdf_min_mm"] = sdf_min_mm

        # Evaluate R2 Perception Liveness Gate BEFORE cleanup!
        liveness = plg.check_external_window_liveness(win_dir, node_status) if node_status else {"passed": False, "reasons": ["no_node_status"]}

        completed_valid = bool(
            blocker is None
            and node_status.get("stopped_cleanly")
            and scored.get("n_js_eval", 0) > 5
            and scored.get("n_maps", 0) > 0
            and liveness.get("passed")
        )

        # Clean raw streams immediately so disk_v2 stays ~85.9 GB <= 92 GB
        if contact_dir.exists():
            shutil.rmtree(contact_dir, ignore_errors=True)
        for fn in (
            "js_trace.npz", "map_grids.npz", "low_level_reference_state.csv",
            "gazebo.log", "tof_fusion.log", "confidence_map.log", "roscore.log",
            "limiter.log", "recorder.log", "baseline_node.log",
            "sensor_only_map_gate.log", "valid_interval_adapter.log",
            "sensor_gate_trace.jsonl", "valid_interval_rays.jsonl",
        ):
            (win_dir / fn).unlink(missing_ok=True)

        if completed_valid:
            summary = {
                "tag": tag,
                "stage": job["stage"],
                "method": method,
                "combo": job["combo"],
                "config": cfg,
                "layout": lay,
                "scene": scene["scene"],
                "difficulty": scene["difficulty"],
                "repeat": job.get("repeat", 1),
                "completed_valid": True,
                "attempt_used": attempt,
                "retries_used": retries_used,
                "retry_reasons": retry_reasons,
                "blocker": None,
                "total_wall_s": total_wall_s,
                "p0": {
                    "wall_s": node_status.get("wall_s"),
                    "sim_s": node_status.get("sim_s"),
                    "mean_rtf": node_status.get("mean_rtf"),
                    "step_count": node_status.get("step_count"),
                    "step_ms_p50": node_status.get("step_ms_p50"),
                    "step_ms_p95": node_status.get("step_ms_p95"),
                    "stop_reason": node_status.get("stop_reason"),
                },
                "liveness_gate": liveness,
                "outcome": scored,
                "finished_beijing": bjt_now(),
            }
            sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
            return summary

        retries_used += 1
        fail_reason = blocker or (";".join(liveness.get("reasons", [])) or "incomplete")
        retry_reasons.append({"attempt": attempt, "reason": fail_reason})
        print(f"  [R3_RETRY {tag} att={attempt}/3] reason={fail_reason}", flush=True)

    raise RuntimeError(f"R3 HALT: {tag} failed all 3 attempts (R2 liveness/infra gate): {retry_reasons}")


def run_batch(stage_name: str, jobs: List[dict], scenes: Dict[int, dict], seed_offset: int) -> List[dict]:
    rng = random.Random(SHUFFLE_SEED + seed_offset)
    shuffled = list(jobs)
    rng.shuffle(shuffled)
    results = []
    for i, job in enumerate(shuffled, 1):
        res = run_one_dev_window(job, scenes, window_s=60.0)
        o = res["outcome"]
        print(
            f"[{stage_name} {i:02d}/{len(shuffled)}] {job['combo']:16s} {job['scene']} r{job.get('repeat',1)} | "
            f"succ={o['success']} cont={o['contact']} stuck={o['stuck']} arr={o.get('arrival_sim_s')}s "
            f"unk_min={o.get('unknown_min_signed_mm')}mm sdf_min={o.get('unk_union_sdf_min_mm')}mm "
            f"live=OK wall={res['total_wall_s']}s disk={r43.disk_v2_gb():.2f}GB",
            flush=True,
        )
        results.append(res)
    return results


def main() -> None:
    R3_DIR.mkdir(parents=True, exist_ok=True)
    scenes = r43.load_10_gen_dev_scenes()
    t0_all = bjt_now()
    print(f"=== Round 45b R3 Dev Re-Selection Start ({t0_all}) ===", flush=True)

    # Stage 1: NBT Step 1 (9 combos x 5 Step-1 dev scenes = 45w)
    nbt_combos_order = []
    nbt_step1_jobs = []
    for tm in ("A", "B", "C"):
        for pm in ("A", "B", "C"):
            cname = f"NBT-2{tm}+3{pm}"
            nbt_combos_order.append(cname)
            for lay in STEP1_LAYOUTS:
                nbt_step1_jobs.append({
                    "stage": "R3_NBT_S1",
                    "method": "renz_nbt",
                    "combo": cname,
                    "config": {"unknown_mode": "A", "tof_mode": tm, "poi_mode": pm},
                    "layout": lay,
                    "scene": f"sc{lay:02d}",
                    "repeat": 1,
                    "tag": f"r45r3_nbt_s1_2{tm.lower()}3{pm.lower()}_sc{lay:02d}_r1",
                })
    s1_rows = run_batch("R3_NBT_S1", nbt_step1_jobs, scenes, seed_offset=1)
    s1_rank = rank_combos_v2(s1_rows, nbt_combos_order)
    top2 = [r["combo"] for r in s1_rank[:2]]
    (R3_DIR / "R3_nbt_step1_summary.json").write_text(json.dumps({
        "stage": "R3_NBT_S1", "ranking": s1_rank, "top2": top2, "windows": s1_rows,
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"=== R3 NBT Step 1 DONE | Top-2 = {top2} ===", flush=True)

    # Stage 2: NBT Step 2 (Top-2 x 10 dev scenes x 2 reps = 40w)
    nbt_step2_jobs = []
    for cname in top2:
        # Parse NBT-2X+3Y
        tm = cname.split("+")[0][-1]
        pm = cname.split("+")[1][-1]
        for lay in sorted(scenes.keys()):
            for rep in (1, 2):
                nbt_step2_jobs.append({
                    "stage": "R3_NBT_S2",
                    "method": "renz_nbt",
                    "combo": cname,
                    "config": {"unknown_mode": "A", "tof_mode": tm, "poi_mode": pm},
                    "layout": lay,
                    "scene": f"sc{lay:02d}",
                    "repeat": rep,
                    "tag": f"r45r3_nbt_s2_2{tm.lower()}3{pm.lower()}_sc{lay:02d}_r{rep}",
                })
    s2_rows = run_batch("R3_NBT_S2", nbt_step2_jobs, scenes, seed_offset=2)
    s2_rank = rank_combos_v2(s2_rows, top2)
    nbt_winner = s2_rank[0]["combo"]
    win_tm = nbt_winner.split("+")[0][-1]
    win_pm = nbt_winner.split("+")[1][-1]
    (R3_DIR / "R3_nbt_step2_summary.json").write_text(json.dumps({
        "stage": "R3_NBT_S2", "ranking": s2_rank, "winner": nbt_winner, "windows": s2_rows,
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"=== R3 NBT Step 2 DONE | WINNER = {nbt_winner} ===", flush=True)

    # Stage 3: Borelli 2A3A 6-window verification (vs R43 P2_step2)
    bor_jobs = []
    for lay in BORELLI_VERIFY_LAYOUTS:
        bor_jobs.append({
            "stage": "R3_BOR_VERIFY",
            "method": "borelli_2024",
            "combo": "Bor-2A+3A",
            "config": {"unknown_mode": "A", "margin_mode": "A", "goal_mode": "A"},
            "layout": lay,
            "scene": f"sc{lay:02d}",
            "repeat": 1,
            "tag": f"r45r3_bor_verify_2a3a_sc{lay:02d}_r1",
        })
    bor_rows = run_batch("R3_BOR_V6", bor_jobs, scenes, seed_offset=3)
    # Compare against R43 P2_step2 Bor-2A+3A rep 1 on those 6 scenes
    r43_p2 = json.loads((OUT43 / "P2_step2_summary.json").read_text())["windows"]
    r43_map = {int(w["layout"]): w["outcome"] for w in r43_p2 if w["combo"] == "Bor-2A+3A" and int(w["repeat"]) == 1}
    bor_cmp = []
    for r in sorted(bor_rows, key=lambda x: x["layout"]):
        lay = int(r["layout"])
        old = r43_map[lay]
        new = r["outcome"]
        bor_cmp.append({
            "layout": lay,
            "scene": f"sc{lay:02d}",
            "r43_success": old["success"], "r45_success": new["success"],
            "r43_contact": old["contact"], "r45_contact": new["contact"],
            "r43_arr_s": old.get("arrival_sim_s"), "r45_arr_s": new.get("arrival_sim_s"),
            "match_outcome": (old["success"] == new["success"] and old["contact"] == new["contact"]),
        })
    (R3_DIR / "R3_borelli_verify6_summary.json").write_text(json.dumps({
        "stage": "R3_BOR_VERIFY",
        "stats": rank_combos_v2(bor_rows, ["Bor-2A+3A"])[0],
        "comparison_vs_r43": bor_cmp,
        "all_6_match_r43": all(c["match_outcome"] for c in bor_cmp),
        "windows": bor_rows,
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"=== R3 Borelli 6w Verify DONE | all_6_match_r43={all(c['match_outcome'] for c in bor_cmp)} ===", flush=True)

    # Stage 4: Contract Variants (3 combos x 10 dev scenes = 30w)
    contract_specs = [
        (f"NBT-1B+2{win_tm}+3{win_pm}", "renz_nbt", {"unknown_mode": "B", "tof_mode": win_tm, "poi_mode": win_pm}),
        ("Bor-1D+2A+3A", "borelli_2024", {"unknown_mode": "D", "margin_mode": "A", "goal_mode": "A"}),
        ("Bor-1D+2C+3A", "borelli_2024", {"unknown_mode": "D", "margin_mode": "C", "goal_mode": "A"}),
    ]
    c_jobs = []
    for cname, method, cfg in contract_specs:
        slug = cname.lower().replace("-", "_").replace("+", "_")
        for lay in sorted(scenes.keys()):
            c_jobs.append({
                "stage": "R3_CONTRACT",
                "method": method,
                "combo": cname,
                "config": cfg,
                "layout": lay,
                "scene": f"sc{lay:02d}",
                "repeat": 1,
                "tag": f"r45r3_contract_{slug}_sc{lay:02d}_r1",
            })
    c_rows = run_batch("R3_CONTRACT", c_jobs, scenes, seed_offset=4)
    c_order = [s[0] for s in contract_specs]
    c_stats = rank_combos_v2(c_rows, c_order)
    (R3_DIR / "R3_contract_summary.json").write_text(json.dumps({
        "stage": "R3_CONTRACT", "stats": c_stats, "windows": c_rows,
    }, indent=2, ensure_ascii=False) + "\n")

    # Save unified R3 summary
    all_rows = s1_rows + s2_rows + bor_rows + c_rows
    total_retries = sum(int(r.get("retries_used", 0)) for r in all_rows)
    # A3 unsaturated SDF distribution check across all R3 dev windows
    sdf_mins = [float(r["outcome"]["unk_union_sdf_min_mm"]) for r in all_rows if r["outcome"].get("unk_union_sdf_min_mm") is not None]
    neg_sdfs = [x for x in sdf_mins if x < 0.0]
    from collections import Counter
    top_val, top_cnt = Counter(neg_sdfs).most_common(1)[0] if neg_sdfs else (None, 0)
    summary = {
        "round": "45b",
        "stage": "R3_dev_reselection",
        "started_beijing": t0_all,
        "finished_beijing": bjt_now(),
        "total_windows": len(all_rows),
        "total_liveness_retries": total_retries,
        "nbt_step1_ranking": s1_rank,
        "nbt_step2_ranking": s2_rank,
        "nbt_selected": nbt_winner,
        "nbt_selected_config": {"unknown_mode": "A", "tof_mode": win_tm, "poi_mode": win_pm},
        "borelli_verify6_stats": rank_combos_v2(bor_rows, ["Bor-2A+3A"])[0],
        "borelli_verify6_vs_r43": bor_cmp,
        "borelli_verify6_all_match": all(c["match_outcome"] for c in bor_cmp),
        "contract_stats": c_stats,
        "a3_unsaturated_sdf_dev_validation": {
            "n_windows": len(sdf_mins),
            "n_negative": len(neg_sdfs),
            "min_mm": min(sdf_mins) if sdf_mins else None,
            "median_neg_mm": round(float(np.median(neg_sdfs)), 2) if neg_sdfs else None,
            "distinct_negative_values": len(set(neg_sdfs)),
            "most_frequent_negative_value_mm": top_val,
            "most_frequent_negative_count": top_cnt,
            "has_negative_and_no_pileup": bool(len(neg_sdfs) > 0 and len(set(neg_sdfs)) >= 10 and (top_cnt / max(1, len(neg_sdfs))) < 0.15),
        },
        "disk_v2_end_gb": round(r43.disk_v2_gb(), 3),
    }
    (R3_DIR / "R3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"=== R3 COMPLETE ({len(all_rows)} windows, retries={total_retries}, NBT={nbt_winner}, disk={summary['disk_v2_end_gb']}GB) ===", flush=True)


if __name__ == "__main__":
    main()
