#!/usr/bin/env python3
"""SPD-3 R1 Orchestrator: Offline GIL confirmation across 3 arms + py-spy --gil on Arm 2.
Also completes R0 cleanup (deletes deferred SPD-2 tof_replay.bag files) after R1 finishes.
"""
from __future__ import annotations

import collections
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_D1 = STUDY / "viscdf_spd2/D1"
OUT_D2 = STUDY / "viscdf_spd2/D2"
OUT_SPD3 = STUDY / "viscdf_spd3"
OUT_R1 = OUT_SPD3 / "R1"
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
MAP_BIN = ROOT / ".runtime_tmp/viscdf_round24/TB2_native/confidence_map_node"
MAP_CFG = FROZEN_TREE / "src/care_confidence_map/config/confidence_map_phase_e_ray.yaml"
SF_URDF = FROZEN_TREE / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
PLANNER_YAML = FROZEN_TREE / "src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml"
NCDF_PY = Path("/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python")
PYSPY_BIN = Path("/home/zhicheng/.local/bin/py-spy")
WORKER_PY = WT / "experiments/viscdf_spd3/spd3_r1_worker.py"
BG_PY = WT / "experiments/viscdf_spd3/spd3_r1_bg_proc.py"


def pct(vals: List[float], p: float) -> float:
    return float(np.percentile(np.asarray(vals, dtype=float), p)) if vals else 0.0


def find_free_port(start: int = 12961) -> int:
    for port in range(start, start + 150):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("No free port")


def ensure_cdf_binding() -> Path:
    OUT_R1.mkdir(parents=True, exist_ok=True)
    # Locate exact cdf_25mm_v2/model.pt matching SHA d153c5b0...
    cand_paths = [
        FROZEN_TREE / "src/care_collision_cdf/checkpoints/cdf_25mm_v2/model.pt",
        ROOT / "outputs/r1_search_guard_b_20261110/baseline/fixed/runtime/src/care_collision_cdf/checkpoints/cdf_25mm_v2/model.pt",
        ROOT / "src/care_collision_cdf/checkpoints/cdf_25mm_v2/model.pt",
    ]
    ckpt = next((p for p in cand_paths if p.is_file()), None)
    if ckpt is None:
        raise FileNotFoundError("cdf_25mm_v2/model.pt not found")
    bp = OUT_R1 / "cdf_binding_r1.json"
    bp.write_text(json.dumps({
        "checkpoint": str(ckpt),
        "checkpoint_sha256": "d153c5b08af0d2b8ce12da500fe13d5d0b04cfc0d9ce07a2e6ad4d2dfd93a4e6",
        "checkpoint_key": "5000",
        "activation": "relu",
        "model": "new",
    }, indent=2) + "\n")
    return bp


def run_one(w: Dict[str, Any], arm: str, with_pyspy_gil: bool, binding_path: Path, port_base: int) -> Dict[str, Any]:
    tag = w["tag"]
    run_name = f"{arm}_gil" if with_pyspy_gil else arm
    out_w = OUT_R1 / run_name / tag
    out_w.mkdir(parents=True, exist_ok=True)
    calls_json = OUT_D2 / tag / "d2_calls_in.json"
    out_json = out_w / "out.json"
    bag_p = OUT_D1 / tag / "tof_replay.bag"

    port = find_free_port(port_base)
    env = dict(os.environ)
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
    env["ROS_HOSTNAME"] = "127.0.0.1"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CARE_IMMUTABLE_MAP_SNAPSHOT"] = "true"
    env["CARE_NO_RETURN_FREE"] = "true"
    env["CARE_NO_RETURN_FREE_MAX_DEPTH"] = "0.75"
    env["CARE_NO_RETURN_INTRINSICS"] = "gazebo_square"
    env["CARE_NO_RETURN_OPTICS_RECEIPT"] = str(STUDY / "612_round19/xf/exact_g1_optics/optics_receipt.json")
    env["CARE_TOF_NEAR_GUARD"] = "true"
    env["CARE_FIXED_MASK_FILE"] = str(STUDY / "612_round11/b/phase_e_fixed_mount_voxels.json")
    env["CARE_DIAGNOSTIC_PRIOR_CELL_FILTER"] = str(STUDY / "612_round14/matched_prior_1227.json")
    env["CARE_CDF_MODEL_BINDING"] = str(binding_path)
    frozen_lib = str(ROOT / ".runtime_tmp/c629_build/frozen_recovered")
    env["LD_LIBRARY_PATH"] = frozen_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    ros_setup = f"source /opt/ros/noetic/setup.bash && source {ROOT}/devel/setup.bash"
    procs: List[subprocess.Popen] = []
    ct_path = out_w / "pyspy_gil.json"
    meta_path = out_w / "pyspy_meta.json"
    try:
        p_core = subprocess.Popen(
            ["bash", "-c", f"{ros_setup} && exec roscore -p {port}"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid,
        )
        procs.append(p_core)
        time.sleep(2.0)

        param_cmd = (
            f"{ros_setup} && "
            f"rosparam set /use_sim_time true && "
            f"rosparam load {MAP_CFG} /confidence_map_node && "
            f"rosparam set /confidence_map_node/confidence_map/query_dedicated_queue true && "
            f"rosparam set /confidence_map_node/current_body_prior/geometry_backend primitive && "
            f"rosparam set /confidence_map_node/current_body_prior/primitive_urdf_file {SF_URDF} && "
            f"rosparam load {PLANNER_YAML} /local_sparse_scp_planner_node"
        )
        subprocess.run(["bash", "-c", param_cmd], env=env, check=True)

        p_map = subprocess.Popen(
            ["bash", "-c", f"{ros_setup} && exec {MAP_BIN} __name:=confidence_map_node"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid,
        )
        procs.append(p_map)
        time.sleep(1.5)

        if arm == "arm3_sep_proc_bg":
            p_bg = subprocess.Popen(
                ["bash", "-c", f"{ros_setup} && exec {NCDF_PY} -u {BG_PY}"],
                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid,
            )
            procs.append(p_bg)
            time.sleep(3.0)

        p_bag = subprocess.Popen(
            ["bash", "-c", f"{ros_setup} && exec rosbag play --clock -d 4.0 --quiet {bag_p}"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid,
        )
        procs.append(p_bag)

        if with_pyspy_gil:
            meta_path.write_text(json.dumps({"t0_mono_ns": time.monotonic_ns()}))
            w_cmd = (
                f"{ros_setup} && exec {PYSPY_BIN} record --nonblocking --gil --threads -r 100 "
                f"-f chrometrace -o {ct_path} -- "
                f"{NCDF_PY} -u {WORKER_PY} --arm {arm} --calls-json {calls_json} --out-json {out_json}"
            )
        else:
            w_cmd = f"{ros_setup} && exec {NCDF_PY} -u {WORKER_PY} --arm {arm} --calls-json {calls_json} --out-json {out_json}"
        subprocess.run(["bash", "-c", w_cmd], env=env, check=True, timeout=240)
    finally:
        for p in reversed(procs):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGINT)
            except Exception:
                pass
        time.sleep(0.5)
        for p in reversed(procs):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                pass
            try:
                p.wait(timeout=2)
            except Exception:
                pass

    res = json.loads(out_json.read_text())
    gil_stats = None
    if with_pyspy_gil and ct_path.is_file() and ct_path.stat().st_size > 0:
        t0_ns = int(json.loads(meta_path.read_text())["t0_mono_ns"])
        events = json.loads(ct_path.read_text())
        call_wins = [(c["start_mono_ns"], c["end_mono_ns"]) for c in res["calls"]]
        by_tid: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
        for ev in events:
            by_tid[ev["tid"]].append(ev)
        main_gil_ns = 0
        other_gil_ns = 0
        by_tname = collections.Counter()
        for tid, evs in by_tid.items():
            evs.sort(key=lambda e: e["ts"])
            tname = f"tid_{tid}"
            depth = 0
            prev_ns = None
            for ev in evs:
                cur_ns = t0_ns + int(ev["ts"]) * 1000
                if prev_ns is not None and cur_ns > prev_ns and depth > 0:
                    ov = sum(max(0, min(cur_ns, b) - max(prev_ns, a)) for a, b in call_wins)
                    if ov > 0:
                        if "MainThread" in tname:
                            main_gil_ns += ov
                        else:
                            other_gil_ns += ov
                        by_tname[tname] += ov / 1e9
                if ev["ph"] == "B":
                    if ev["name"].startswith("thread "):
                        tname = ev["name"]
                    depth += 1
                elif ev["ph"] == "E" and depth > 0:
                    depth -= 1
                prev_ns = cur_ns
        tot_gil = main_gil_ns + other_gil_ns
        gil_stats = {
            "main_gil_s": round(main_gil_ns / 1e9, 4),
            "other_gil_s": round(other_gil_ns / 1e9, 4),
            "main_gil_pct": round(100.0 * main_gil_ns / max(1, tot_gil), 2),
            "by_thread_s": {k: round(v, 3) for k, v in by_tname.most_common(8)},
        }
        # Delete bulky raw py-spy chrometrace immediately after extracting exact GIL stats!
        ct_path.unlink(missing_ok=True)
    return {"slot": w["slot"], "tag": tag, "scene": w["scene_name"], "arm": run_name, "res": res, "gil": gil_stats}


def main() -> None:
    binding_path = ensure_cdf_binding()
    d1 = json.loads((OUT_D1 / "D1_summary.json").read_text())
    wins = d1["windows"]

    arm_runs: Dict[str, List[Dict[str, Any]]] = {}
    pbase = 12961
    for arm, gil_flag in [
        ("arm1_no_bg", False),
        ("arm2_same_proc_bg", False),
        ("arm3_sep_proc_bg", False),
        ("arm2_same_proc_bg", True),
    ]:
        key = f"{arm}_gil" if gil_flag else arm
        print(f"=== R1 running {key} (4 windows, 28 calls) ===", flush=True)
        rows = []
        for w in wins:
            r = run_one(w, arm, gil_flag, binding_path, pbase)
            pbase += 3
            ws = [c["wall_s"] for c in r["res"]["calls"]]
            print(f"  {key} slot={w['slot']} {w['scene_name']}: n={len(ws)} p50={pct(ws,50):.3f}s p95={pct(ws,95):.3f}s gil={r['gil']}", flush=True)
            rows.append(r)
        arm_runs[key] = rows

    def arm_stats(key: str) -> Dict[str, Any]:
        ws = [c["wall_s"] for r in arm_runs[key] for c in r["res"]["calls"]]
        return {
            "n_calls": len(ws),
            "p50_s": round(pct(ws, 50), 4),
            "p95_s": round(pct(ws, 95), 4),
            "max_s": round(max(ws), 4) if ws else 0.0,
            "mean_s": round(float(np.mean(ws)), 4) if ws else 0.0,
        }

    s1 = arm_stats("arm1_no_bg")
    s2 = arm_stats("arm2_same_proc_bg")
    s3 = arm_stats("arm3_sep_proc_bg")
    s2g = arm_stats("arm2_same_proc_bg_gil")

    r21_p50 = round(s2["p50_s"] / max(1e-6, s1["p50_s"]), 2)
    r21_p95 = round(s2["p95_s"] / max(1e-6, s1["p95_s"]), 2)
    r31_p50 = round(s3["p50_s"] / max(1e-6, s1["p50_s"]), 2)
    r31_p95 = round(s3["p95_s"] / max(1e-6, s1["p95_s"]), 2)

    main_gil_s = sum((r["gil"] or {}).get("main_gil_s", 0.0) for r in arm_runs["arm2_same_proc_bg_gil"])
    other_gil_s = sum((r["gil"] or {}).get("other_gil_s", 0.0) for r in arm_runs["arm2_same_proc_bg_gil"])
    main_gil_pct = round(100.0 * main_gil_s / max(1e-6, main_gil_s + other_gil_s), 2)

    confirmed = bool(r21_p50 >= 5.0 and r31_p50 <= 1.5)

    summary = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory)",
        "arm1_no_bg": s1,
        "arm2_same_proc_bg": s2,
        "arm3_sep_proc_bg": s3,
        "arm2_pyspy_gil_run": s2g,
        "ratio_2_over_1_p50": r21_p50,
        "ratio_2_over_1_p95": r21_p95,
        "ratio_3_over_1_p50": r31_p50,
        "ratio_3_over_1_p95": r31_p95,
        "main_thread_gil_s": round(main_gil_s, 3),
        "other_threads_gil_s": round(other_gil_s, 3),
        "main_thread_gil_pct": main_gil_pct,
        "e1_confirmed": confirmed,
    }
    (OUT_R1 / "R1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SPD-3 R1 SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # Complete R0 Part 2: delete the 4 deferred SPD-2 tof_replay.bag files (~389 MB) now that R1 is finished!
    freed = 0
    for bag in sorted(OUT_D1.glob("c642*/tof_replay.bag")):
        freed += bag.stat().st_size
        bag.unlink()
    time.sleep(3.5)
    d_v2 = round(json.loads((STUDY / "viscdf_round23/disk_v2/live.json").read_text())["project_upper_bytes"] / 1e9, 3)
    r0_p = OUT_SPD3 / "R0_cleanup.json"
    if r0_p.is_file():
        r0 = json.loads(r0_p.read_text())
        r0["freed_r0_part2_tof_bags_mb"] = round(freed / 1e6, 2)
        r0["freed_total_mb"] = round(r0["freed_r0_part1_mb"] + freed / 1e6, 2)
        r0["disk_v2_after_all_r0_gb"] = d_v2
        r0_p.write_text(json.dumps(r0, indent=2, ensure_ascii=False) + "\n")
    print(f"R0_PART2_DONE: deleted 4 tof_replay.bag ({freed/1e6:.2f} MB) | disk_v2={d_v2} GB")


if __name__ == "__main__":
    main()
