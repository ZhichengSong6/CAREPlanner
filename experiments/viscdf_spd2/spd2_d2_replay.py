#!/usr/bin/env python3
"""SPD-2 D2 Orchestrator: Replay all 28 D1 calls offline against real C++ confidence_map_node
driven by ToF rosbag (NO Gazebo). Measures wall latency, real RPC counts/RTTs, and match rate.
"""
from __future__ import annotations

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
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
MAP_BIN = ROOT / ".runtime_tmp/viscdf_round24/TB2_native/confidence_map_node"
MAP_CFG = FROZEN_TREE / "src/care_confidence_map/config/confidence_map_phase_e_ray.yaml"
BODY_SAMPLES = FROZEN_TREE / "src/care_confidence_map/config/body_samples.yaml"
SF_URDF = FROZEN_TREE / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
PLANNER_YAML = FROZEN_TREE / "src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml"
NCDF_PY = Path("/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python")
WORKER_PY = WT / "experiments/viscdf_spd2/spd2_d2_worker.py"


def pct(vals: List[float], p: float) -> float:
    return float(np.percentile(np.asarray(vals, dtype=float), p)) if vals else 0.0


def find_free_port(start: int = 12951) -> int:
    for port in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("No free port found")


def build_calls_input_for_window(w: Dict[str, Any]) -> List[Dict[str, Any]]:
    tag = w["tag"]
    prof = OUT_D1 / tag
    wdir = OUT_D1 / "sim_out/windows" / tag
    calls_w2 = json.loads((prof / "calls_w2.json").read_text())
    pts_files = sorted((prof / "projector_traces").glob("*.json"))
    pts_data = [json.loads(p.read_text()) for p in pts_files]

    va = wdir / "viscdf_audit"
    qs = [json.loads(l) for f in sorted(va.glob("queries_*.jsonl")) for l in f.read_text().splitlines() if l.strip()]
    fs = [json.loads(l) for f in sorted(va.glob("filters_*.jsonl")) for l in f.read_text().splitlines() if l.strip()]

    # Reference context (q_task, velocity, acceleration) from first trace that has task_rejoin
    ref_ctx = None
    for pd in pts_data:
        ctx = ((pd.get("per_sensor_hybrid") or {}).get("task_rejoin") or {}).get("context")
        if ctx:
            ref_ctx = ctx
            break

    # Match each w2 call to its projector_trace (by matching q_candidate/selected_q_vis or nearest order)
    used_pt = set()
    out: List[Dict[str, Any]] = []
    for ci, c in enumerate(calls_w2):
        s0, s1 = c["start_mono_ns"], c["end_mono_ns"]
        cqs = sorted([q for q in qs if s0 <= int(q["monotonic_ns"]) <= s1], key=lambda x: int(x["monotonic_ns"]))
        cfs = sorted([f for f in fs if s0 <= int(f["monotonic_ns"]) <= s1], key=lambda x: int(x["monotonic_ns"]))

        # Try matching projector_trace by comparing first filter sensor_id + q or q_vis
        matched_pd = None
        if cfs:
            f0_sid = int(cfs[0]["sensor_id"])
            f0_q = np.asarray(cfs[0]["q"], dtype=float)
            best_i, best_err = None, 1e9
            for pi, pd in enumerate(pts_data):
                if pi in used_pt:
                    continue
                atts = (pd.get("per_sensor_hybrid") or {}).get("attempts") or []
                if not atts:
                    continue
                if int(atts[0].get("sensor_id", -9)) != f0_sid:
                    continue
                err = float(np.max(np.abs(np.asarray(atts[0]["q_candidate"], dtype=float) - f0_q)))
                if err < best_err:
                    best_err = err
                    best_i = pi
            if best_i is not None and best_err < 1e-4:
                used_pt.add(best_i)
                matched_pd = pts_data[best_i]

        if matched_pd is not None:
            h = matched_pd["per_sensor_hybrid"]
            ctx = (h.get("task_rejoin") or {}).get("context") or ref_ctx
            pts = matched_pd.get("active_set_points_xyz")
            if not pts and cfs:
                pts = cfs[0].get("points")
            out.append({
                "w2_idx": ci,
                "source": "projector_trace",
                "start_ros_s": c["start_ros_s"],
                "end_ros_s": c["end_ros_s"],
                "online_wall_s": round(c["wall_dur_s"], 4),
                "points": pts,
                "q_zero": matched_pd["q_zero"],
                "branch_seed_q": h["branch_seed_q"],
                "q_start": ctx["q_start"],
                "q_task": ctx["q_task"],
                "ros_per_wall_s": ctx.get("ros_per_wall_s", 1.0),
                "completion": ctx.get("completion"),
                "online_selected_sensor_id": h.get("selected_sensor_id"),
                "online_selected_q_vis": h.get("selected_q_vis"),
            })
        else:
            # Extract exact inputs from viscdf_audit (points from filter or first query, seed from first query)
            pts = cfs[0]["points"] if cfs else [row[:3] for row in cqs[0]["inputs_p_then_q"]]
            seed_q = cqs[0]["inputs_p_then_q"][0][3:10]
            # Find last accepted filter in this call as online selected q_vis fallback
            f_acc = [f for f in cfs if f.get("final_pass")]
            on_q = f_acc[-1]["q"] if f_acc else None
            on_sid = int(f_acc[-1]["sensor_id"]) if f_acc else -1
            out.append({
                "w2_idx": ci,
                "source": "viscdf_audit_fallback",
                "start_ros_s": c["start_ros_s"],
                "end_ros_s": c["end_ros_s"],
                "online_wall_s": round(c["wall_dur_s"], 4),
                "points": pts,
                "q_zero": seed_q,
                "branch_seed_q": seed_q,
                "q_start": seed_q,
                "q_task": ref_ctx["q_task"],
                "ros_per_wall_s": ref_ctx.get("ros_per_wall_s", 1.0),
                "completion": ref_ctx.get("completion"),
                "online_selected_sensor_id": on_sid,
                "online_selected_q_vis": on_q,
            })
    return out


def run_window_d2(w: Dict[str, Any]) -> Dict[str, Any]:
    tag = w["tag"]
    prof = OUT_D1 / tag
    out_w = OUT_D2 / tag
    out_w.mkdir(parents=True, exist_ok=True)
    bag_p = prof / "tof_replay.bag"
    calls_in = build_calls_input_for_window(w)
    calls_json = out_w / "d2_calls_in.json"
    calls_json.write_text(json.dumps(calls_in, indent=2) + "\n")
    out_json = out_w / "d2_calls_out.json"

    port = find_free_port(12951 + int(w["slot"]) * 5)
    env = dict(os.environ)
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
    env["ROS_HOSTNAME"] = "127.0.0.1"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["CARE_IMMUTABLE_MAP_SNAPSHOT"] = "true"
    env["CARE_NO_RETURN_FREE"] = "true"
    env["CARE_NO_RETURN_FREE_MAX_DEPTH"] = "0.75"
    env["CARE_NO_RETURN_INTRINSICS"] = "gazebo_square"
    env["CARE_NO_RETURN_OPTICS_RECEIPT"] = str(STUDY / "612_round19/xf/exact_g1_optics/optics_receipt.json")
    env["CARE_TOF_NEAR_GUARD"] = "true"
    env["CARE_FIXED_MASK_FILE"] = str(STUDY / "612_round11/b/phase_e_fixed_mount_voxels.json")
    env["CARE_DIAGNOSTIC_PRIOR_CELL_FILTER"] = str(STUDY / "612_round14/matched_prior_1227.json")
    frozen_lib = str(ROOT / ".runtime_tmp/c629_build/frozen_recovered")
    env["LD_LIBRARY_PATH"] = frozen_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    ros_setup = f"source /opt/ros/noetic/setup.bash && source {ROOT}/devel/setup.bash"
    procs: List[subprocess.Popen] = []
    try:
        # 1. Start private roscore
        p_core = subprocess.Popen(
            ["bash", "-c", f"{ros_setup} && exec roscore -p {port}"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid,
        )
        procs.append(p_core)
        time.sleep(2.0)

        # 2. Load ROS params (use_sim_time, confidence_map_node params, planner velocity/accel limits)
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

        # 3. Start real frozen C++ confidence_map_node (NO Gazebo!)
        map_log = (out_w / "confidence_map_d2.log").open("wb")
        p_map = subprocess.Popen(
            ["bash", "-c", f"{ros_setup} && exec {MAP_BIN} __name:=confidence_map_node"],
            env=env, stdout=map_log, stderr=subprocess.STDOUT, preexec_fn=os.setsid,
        )
        procs.append(p_map)
        time.sleep(1.5)

        # 4. Start rosbag play --clock driving confidence_map_node with real ToF rays (delay 2s so worker warms up)
        p_bag = subprocess.Popen(
            ["bash", "-c", f"{ros_setup} && exec rosbag play --clock -d 3.0 --quiet {bag_p}"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid,
        )
        procs.append(p_bag)

        # 5. Run replay worker in ncdf_l4c conda env
        print(f"=== D2 slot={w['slot']} {w['scene_name']} r{w['repeat']} (n_calls={len(calls_in)}) ===", flush=True)
        w_cmd = f"{ros_setup} && exec {NCDF_PY} -u {WORKER_PY} --calls-json {calls_json} --out-json {out_json}"
        subprocess.run(["bash", "-c", w_cmd], env=env, check=True, timeout=180)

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

    return {
        "slot": w["slot"],
        "tag": tag,
        "scene_name": w["scene_name"],
        "repeat": w["repeat"],
        "calls": json.loads(out_json.read_text()),
    }


def main() -> None:
    OUT_D2.mkdir(parents=True, exist_ok=True)
    d1 = json.loads((OUT_D1 / "D1_summary.json").read_text())
    win_results = [run_window_d2(w) for w in d1["windows"]]

    all_calls = [c for wr in win_results for c in wr["calls"]]
    on_walls = [c["online_wall_s"] for c in all_calls]
    off_walls = [c["offline_wall_s"] for c in all_calls]
    snap_rtts = [x for c in all_calls for x in c["rpc_snapshot_rtts_ms"]]
    conf_rtts = [x for c in all_calls for x in c["rpc_confidence_rtts_ms"]]
    param_rtts = [x for c in all_calls for x in c["rpc_get_param_rtts_ms"]]
    all_rtts = snap_rtts + conf_rtts + param_rtts
    matches = [c["final_viewpoint_match"] for c in all_calls if c["final_viewpoint_match"] is not None]
    pt_only = [c for c in all_calls if c["online_sid"] is not None]

    ratio_p50 = pct(on_walls, 50) / max(1e-6, pct(off_walls, 50))
    ratio_p95 = pct(on_walls, 95) / max(1e-6, pct(off_walls, 95))
    verdict = "被抢（离线显著快于在线）" if ratio_p50 >= 2.0 else "活多（离线同样慢）"

    summary = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory)",
        "n_windows": len(win_results),
        "n_calls": len(all_calls),
        "online_wall_p50_s": round(pct(on_walls, 50), 3),
        "online_wall_p95_s": round(pct(on_walls, 95), 3),
        "online_wall_max_s": round(max(on_walls), 3),
        "offline_wall_p50_s": round(pct(off_walls, 50), 3),
        "offline_wall_p95_s": round(pct(off_walls, 95), 3),
        "offline_wall_max_s": round(max(off_walls), 3),
        "slowdown_ratio_p50": round(ratio_p50, 2),
        "slowdown_ratio_p95": round(ratio_p95, 2),
        "rpc_counts_total": {
            "all": sum(c["rpc_total_count"] for c in all_calls),
            "query_snapshot": len(snap_rtts),
            "query_confidence": len(conf_rtts),
            "get_param": len(param_rtts),
            "per_call_mean": round(sum(c["rpc_total_count"] for c in all_calls) / max(1, len(all_calls)), 2),
        },
        "rpc_rtt_ms": {
            "all_p50": round(pct(all_rtts, 50), 3),
            "all_p95": round(pct(all_rtts, 95), 3),
            "snapshot_p50": round(pct(snap_rtts, 50), 3),
            "snapshot_p95": round(pct(snap_rtts, 95), 3),
            "confidence_p50": round(pct(conf_rtts, 50), 3),
            "confidence_p95": round(pct(conf_rtts, 95), 3),
            "get_param_p50": round(pct(param_rtts, 50), 3),
            "get_param_p95": round(pct(param_rtts, 95), 3),
        },
        "final_viewpoint_match_n": sum(1 for m in matches if m),
        "final_viewpoint_total_n": len(matches),
        "final_viewpoint_match_pct": round(100.0 * sum(1 for m in matches if m) / max(1, len(matches)), 1),
        "verdict": verdict,
        "windows": win_results,
    }
    (OUT_D2 / "D2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SPD-2 D2 SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "windows"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
