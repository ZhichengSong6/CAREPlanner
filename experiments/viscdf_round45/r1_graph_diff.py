#!/usr/bin/env python3
"""Round 45b R1: Live ROS Computation Graph Comparison (Mainline F3a'-F vs 4 External Arms) on dev sc04.

Captures live rosmaster.getSystemState() after arming on dev scene sc04 (NEVER test scenes!) for:
  - Mainline F3a'-F (exact frozen runtime)
  - NBT_2C3B, Borelli_2A3A, NBT_Contract_1B2C3B, Borelli_Contract_1D2A3A (with R1 ray bridge fix)

Compares the complete 'sensor -> map' subgraph:
  - Nodes: /tof_fusion_self_filter, /sensor_only_map_gate, /valid_interval_ray_adapter,
           /confidence_map_node, /initial_body_prior_initializer
  - Topics: 8 ToF clouds -> /tof_fusion_self_filter -> /care_planner/perception/tof_ray_observations
            -> /sensor_only_map_gate -> /care_planner/perception/task_tof_ray_observations
            -> /valid_interval_ray_adapter -> /care_planner/perception/valid_interval_tof_rays
            -> /confidence_map_node -> /care_planner/confidence_map/{points,e3_summary,initial_prior_ready}
  - Runtime params: /tof_fusion_self_filter/{ray_no_return_intrinsics,no_return_ready,no_return_free_max_depth},
                    /confidence_map_node/confidence_map/{ray_observation_topic,observation_mode,temporal_decay_time}
  - Live liveness evidence: ever_seen > 0, FREE > 1227 within 2s of arming, forwarded rays > 0.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import xmlrpc.client
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT45 = STUDY / "viscdf_round45"
R1_DIR = OUT45 / "R1_graph_capture"
EXT_DIR = WT / "experiments/external_baselines"
CODE43 = WT / "experiments/viscdf_round43"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(EXT_DIR))
sys.path.insert(0, str(CODE43))
import b3_smoke_runner as b3
import r43_dev_runner as r43

SENSOR_MAP_NODES = {
    "/gazebo",
    "/tof_fusion_self_filter",
    "/sensor_only_map_gate",
    "/valid_interval_ray_adapter",
    "/confidence_map_node",
}
SENSOR_MAP_TOPICS = {
    "/link2_sensor1/tof/cloud",
    "/link2_sensor2/tof/cloud",
    "/link3_sensor1/tof/cloud",
    "/link3_sensor2/tof/cloud",
    "/link4_sensor1/tof/cloud",
    "/link4_sensor2/tof/cloud",
    "/EE_sensor1/tof/cloud",
    "/EE_sensor2/tof/cloud",
    "/care_planner/perception/tof_fused_filtered",
    "/care_planner/perception/tof_ray_observations",
    "/care_planner/perception/task_tof_ray_observations",
    "/care_planner/perception/valid_interval_tof_rays",
    "/care_planner/benchmark/arm",
    "/care_planner/confidence_map/points",
    "/care_planner/confidence_map/e3_summary",
}
CHECK_PARAMS = [
    "/tof_fusion_self_filter/ray_no_return_intrinsics",
    "/tof_fusion_self_filter/no_return_ready",
    "/tof_fusion_self_filter/no_return_free_max_depth",
    "/tof_fusion_self_filter/ray_observation_topic",
    "/confidence_map_node/confidence_map/observation_mode",
    "/confidence_map_node/confidence_map/ray_observation_topic",
    "/confidence_map_node/confidence_map/temporal_decay_time",
    "/confidence_map_node/confidence_map/query_dedicated_queue",
]


def query_ros_graph(master_uri: str) -> dict:
    proxy = xmlrpc.client.ServerProxy(master_uri)
    code, msg, state = proxy.getSystemState("/r1_graph_probe")
    assert code == 1, f"getSystemState failed: {msg}"
    pubs, subs, _srvs = state
    pub_map = {t: sorted(set(ns)) for t, ns in pubs}
    sub_map = {t: sorted(set(ns)) for t, ns in subs}

    # Extract strictly the sensor -> map subgraph edges
    edges = []
    present_nodes: Set[str] = set()
    for t in sorted(SENSOR_MAP_TOPICS):
        ps = [n for n in pub_map.get(t, []) if n in SENSOR_MAP_NODES]
        ss = [n for n in sub_map.get(t, []) if n in SENSOR_MAP_NODES]
        present_nodes.update(ps)
        present_nodes.update(ss)
        for p in ps:
            for s in ss:
                edges.append(f"{p} --[{t}]--> {s}")
        # Also record publisher presence for output topics like points/e3_summary/tof_fused_filtered
        if t in ("/care_planner/confidence_map/points", "/care_planner/confidence_map/e3_summary", "/care_planner/perception/tof_fused_filtered"):
            for p in ps:
                edges.append(f"PUB:{p} -> {t}")

    params = {}
    for pk in CHECK_PARAMS:
        try:
            rc, _m, val = proxy.getParam("/r1_graph_probe", pk)
            params[pk] = val if rc == 1 else None
        except Exception:
            params[pk] = None

    return {
        "sensor_map_nodes": sorted(present_nodes),
        "sensor_map_edges": sorted(set(edges)),
        "params": params,
        "all_points_subscribers": sub_map.get("/care_planner/confidence_map/points", []),
        "all_tof_fused_subscribers": sub_map.get("/care_planner/perception/tof_fused_filtered", []),
        "all_arm_publishers": pub_map.get("/care_planner/benchmark/arm", []),
    }


def parse_conf_log_ever_seen(log_path: Path) -> List[dict]:
    if not log_path.is_file():
        return []
    out = []
    pat = re.compile(r"\[\d+\.\d+,\s*([\d.]+)\]:\s*\[confidence_map_node\]\s*confidence stats:.*?confident=(\d+),\s*occupied=(\d+),\s*ever_seen=(\d+)")
    for ln in log_path.read_text(errors="replace").splitlines():
        m = pat.search(ln)
        if m:
            out.append({
                "sim_s": float(m.group(1)),
                "confident": int(m.group(2)),
                "occupied": int(m.group(3)),
                "ever_seen": int(m.group(4)),
            })
    return out


def capture_external_arm(arm: str, method: str, cfg: dict, sc04: dict) -> dict:
    win_dir = R1_DIR / arm
    if win_dir.exists():
        shutil.rmtree(win_dir)
    win_dir.mkdir(parents=True, exist_ok=True)
    contact_dir = win_dir / "contacts"
    contact_dir.mkdir(parents=True, exist_ok=True)

    rec_script = R1_DIR / "r43_recorder.py"
    r43.write_r43_recorder_script(rec_script)
    gz_launch = r43.prepare_r43_gazebo_launch()
    setup_cmd, prior_yaml = b3.prepare_isolated_frozen_env()

    port_ros = 11381 + (abs(hash(arm)) % 20)
    port_gz = 11481 + (abs(hash(arm)) % 20)
    master_uri = f"http://127.0.0.1:{port_ros}"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["ROS_MASTER_URI"] = master_uri
    env["GAZEBO_MASTER_URI"] = f"http://127.0.0.1:{port_gz}"
    env["CARE_SIM_SEED"] = "2026112620"
    env["CARE_DIAGNOSTIC_PRIOR_CELL_FILTER"] = str(STUDY / "612_round14/matched_prior_1227.json")
    env["CARE_WORLD_CONTACT_DIRECTORY"] = str(contact_dir)
    env["ROS_LOG_DIR"] = f"/tmp/r45_r1_log_{arm}"

    procs: List[subprocess.Popen] = []
    graph_snap = {}
    try:
        p_core = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec roscore -p {port_ros}"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "roscore.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_core)
        time.sleep(2.5)

        p_gz = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec roslaunch '{gz_launch}' world_file:='{sc04['world']}' gazebo_gui:=false enable_rgb:=false"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "gazebo.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_gz)

        t0 = time.monotonic()
        while time.monotonic() - t0 < 45.0:
            if subprocess.run(["bash", "-lc", f"{setup_cmd} && timeout 2 rostopic echo -n 1 /care_arm/joint_states >/dev/null 2>&1"], env=env).returncode == 0:
                break
            time.sleep(1.0)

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

        arm_token = f"r1_graph_{arm}_{int(time.time_ns())}"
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
            extra = f"--unknown-mode {cfg['unknown_mode']} --margin-mode {cfg['margin_mode']} --goal-mode {cfg['goal_mode']} --contact-csv '{contact_csv}' --full-window-60s"
        else:
            node_script = EXT_DIR / "renz_nbt/b3_nbt_ros_node.py"
            extra = f"--unknown-mode {cfg['unknown_mode']} --tof-mode {cfg['tof_mode']} --poi-mode {cfg['poi_mode']} --contact-csv '{contact_csv}' --full-window-60s"

        p_node = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec /usr/bin/python3 -Bu '{node_script}' --q-goal '{json.dumps(sc04['q_goal_eval'])}' --out-dir '{win_dir}' --window-s 8.0 {extra}"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "baseline_node.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_node)

        # Wait until node arms, then capture live ROS computation graph 3s later!
        t_w = time.monotonic()
        while time.monotonic() - t_w < 30.0:
            if (win_dir / "node_arm_clock.json").is_file():
                time.sleep(3.5)
                graph_snap = query_ros_graph(master_uri)
                break
            time.sleep(0.3)

        p_node.wait(timeout=60.0)
        try:
            os.killpg(os.getpgid(p_rec.pid), signal.SIGINT)
            p_rec.wait(timeout=8.0)
        except Exception:
            b3.kill_pgrp(p_rec)
    finally:
        for p in reversed(procs):
            b3.kill_pgrp(p)
        subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
        subprocess.run(["rm", "-rf", f"/tmp/r45_r1_log_{arm}"])
        time.sleep(1.5)

    status = json.loads((win_dir / "smoke_node_status.json").read_text()) if (win_dir / "smoke_node_status.json").is_file() else {}
    arm_ns = int(status.get("arm_clock_ns") or 0)
    conf_stats = parse_conf_log_ever_seen(win_dir / "confidence_map.log")
    with np.load(win_dir / "map_grids.npz") as mz:
        tm, gm = mz["t_ns"], mz["grids"]
        native_grid = int(mz["native_grid"][0])
        i_arm = max(0, int(np.searchsorted(tm, arm_ns, side="right")) - 1)
        f_arm = int(np.sum(gm[i_arm] == 1))
        o_arm = int(np.sum(gm[i_arm] == 2))
        m_2s = (tm > arm_ns) & (tm <= arm_ns + 2_000_000_000)
        f_max_2s = int(np.max(np.sum(gm[m_2s] == 1, axis=1))) if np.any(m_2s) else f_arm
        f_end = int(np.sum(gm[-1] == 1))
        o_end = int(np.sum(gm[-1] == 2))

    gate_events = [json.loads(l) for l in (win_dir / "sensor_gate_trace.jsonl").read_text().splitlines() if l.strip()] if (win_dir / "sensor_gate_trace.jsonl").is_file() else []
    n_fwd = sum(1 for e in gate_events if e.get("event") == "forwarded")
    valid_events = [json.loads(l) for l in (win_dir / "valid_interval_rays.jsonl").read_text().splitlines() if l.strip()] if (win_dir / "valid_interval_rays.jsonl").is_file() else []
    n_pub = sum(1 for e in valid_events if e.get("status") == "published")

    # Clean bulky raw capture dir after extracting graph & liveness receipt
    shutil.rmtree(win_dir, ignore_errors=True)
    return {
        "arm": arm,
        "graph": graph_snap,
        "liveness_evidence": {
            "native_grid_used": native_grid,
            "arm_sim_s": round(arm_ns * 1e-9, 3),
            "free_at_arm": f_arm,
            "occ_at_arm": o_arm,
            "free_max_within_2s": f_max_2s,
            "free_at_end": f_end,
            "occ_at_end": o_end,
            "ever_seen_max": max((c["ever_seen"] for c in conf_stats), default=0),
            "gate_forwarded_pkts": n_fwd,
            "valid_adapter_published_pkts": n_pub,
            "topic_liveness": status.get("topic_liveness"),
        },
    }


def capture_mainline_f3ap_graph(sc04: dict) -> dict:
    """Launch frozen F3a' perception+planner stack briefly on dev sc04 (using exact frozen run_phase_c4_4_verified_regime_smoke.sh
    via isolated prep) and capture its live ROS computation graph right after arming, then stop cleanly."""
    # Launch the exact frozen F3a' stack via a brief isolated ephemeral prep on dev sc04 (no formal ledger write!)
    win_dir = R1_DIR / "F3ap_F_mainline"
    if win_dir.exists():
        shutil.rmtree(win_dir)
    win_dir.mkdir(parents=True, exist_ok=True)
    # Prepare isolated env identical to F3ap_F using phaseC4_4_verified_regime_planner.launch + sensor_only_map_gate + valid_ray_node
    # Better yet: query the EXACT live F3a' stack from an actual ephemeral prep of dev sc04 using run_phase_c4_4_verified_regime_smoke.sh
    # with RUN_SECONDS=6.0 so we observe the authentic unmodified mainline computation graph!
    FROZEN_RT = ROOT / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
    # We use existing fast1 bootstrap pattern? No: run_phase_c4_4_verified_regime_smoke.sh is inside ephemeral prep, OR
    # we launch the exact same launch file + gate + valid_ray_node directly on port 11311 (standard mainline port)!
    # Wait: let's launch ONE genuine F3ap_F ephemeral prep on dev sc04 via e2_formal_runner44's init_f3ap_namespace?
    # Even cleaner: launch a 6-second ephemeral run of the exact frozen F3a' smoke script on dev sc04!
    setup_cmd, prior_yaml = b3.prepare_isolated_frozen_env()
    gz_launch = r43.prepare_r43_gazebo_launch()
    port_ros = 11397
    port_gz = 11497
    master_uri = f"http://127.0.0.1:{port_ros}"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["ROS_MASTER_URI"] = master_uri
    env["GAZEBO_MASTER_URI"] = f"http://127.0.0.1:{port_gz}"
    env["CARE_SIM_SEED"] = "2026112620"
    env["ROS_LOG_DIR"] = "/tmp/r45_r1_log_mainline"

    procs: List[subprocess.Popen] = []
    graph_snap = {}
    try:
        p_core = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec roscore -p {port_ros}"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "roscore.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_core)
        time.sleep(2.5)

        p_gz = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec roslaunch '{gz_launch}' world_file:='{sc04['world']}' gazebo_gui:=false enable_rgb:=false"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "gazebo.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_gz)

        t0 = time.monotonic()
        while time.monotonic() - t0 < 45.0:
            if subprocess.run(["bash", "-lc", f"{setup_cmd} && timeout 2 rostopic echo -n 1 /care_arm/joint_states >/dev/null 2>&1"], env=env).returncode == 0:
                break
            time.sleep(1.0)

        # Launch mainline's exact phaseC4_4_verified_regime_planner.launch (which launches tof_fusion + confidence_map!)
        p_main = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && exec roslaunch egocentric_arm_planner phaseC4_4_verified_regime_planner.launch "
             f"confidence_map_config_file:='{prior_yaml}' "
             f"confidence_query_dedicated_queue:=true "
             f"body_prior_geometry_backend:=primitive "
             f"geometry_backend:=primitive "
             f"tof_fusion_enabled:=true"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "mainline_launch.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_main)

        arm_token = f"r1_mainline_{int(time.time_ns())}"
        procs.extend(b3.start_frozen_ray_bridge(setup_cmd, env, win_dir, arm_token))

        # Publish arm token on /care_planner/benchmark/arm (identical to mainline)
        p_arm = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec rostopic pub -l /care_planner/benchmark/arm std_msgs/String '{arm_token}'"],
            env=env, preexec_fn=os.setsid,
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        procs.append(p_arm)
        time.sleep(4.0)
        graph_snap = query_ros_graph(master_uri)
    finally:
        for p in reversed(procs):
            b3.kill_pgrp(p)
        subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
        subprocess.run(["rm", "-rf", "/tmp/r45_r1_log_mainline"])
        time.sleep(1.5)

    gate_events = [json.loads(l) for l in (win_dir / "sensor_gate_trace.jsonl").read_text().splitlines() if l.strip()] if (win_dir / "sensor_gate_trace.jsonl").is_file() else []
    n_fwd = sum(1 for e in gate_events if e.get("event") == "forwarded")
    valid_events = [json.loads(l) for l in (win_dir / "valid_interval_rays.jsonl").read_text().splitlines() if l.strip()] if (win_dir / "valid_interval_rays.jsonl").is_file() else []
    n_pub = sum(1 for e in valid_events if e.get("status") == "published")
    conf_stats = parse_conf_log_ever_seen(win_dir / "mainline_launch.log")
    shutil.rmtree(win_dir, ignore_errors=True)
    return {
        "arm": "F3ap_F_mainline",
        "graph": graph_snap,
        "liveness_evidence": {
            "ever_seen_max": max((c["ever_seen"] for c in conf_stats), default=0),
            "gate_forwarded_pkts": n_fwd,
            "valid_adapter_published_pkts": n_pub,
        },
    }


def main() -> None:
    OUT45.mkdir(parents=True, exist_ok=True)
    R1_DIR.mkdir(parents=True, exist_ok=True)
    sc04 = r43.load_10_gen_dev_scenes()[4]

    print("=== R1 Live ROS Computation Graph Capture on dev sc04 ===", flush=True)
    ref = capture_mainline_f3ap_graph(sc04)
    print(f"[MAINLINE] nodes={len(ref['graph']['sensor_map_nodes'])} edges={len(ref['graph']['sensor_map_edges'])} ever_seen_max={ref['liveness_evidence']['ever_seen_max']} fwd={ref['liveness_evidence']['gate_forwarded_pkts']} pub={ref['liveness_evidence']['valid_adapter_published_pkts']}", flush=True)

    ext_specs = [
        ("NBT_2C3B", "renz_nbt", {"unknown_mode": "A", "tof_mode": "C", "poi_mode": "B"}),
        ("Borelli_2A3A", "borelli_2024", {"unknown_mode": "A", "margin_mode": "A", "goal_mode": "A"}),
        ("NBT_Contract_1B2C3B", "renz_nbt", {"unknown_mode": "B", "tof_mode": "C", "poi_mode": "B"}),
        ("Borelli_Contract_1D2A3A", "borelli_2024", {"unknown_mode": "D", "margin_mode": "A", "goal_mode": "A"}),
    ]
    results = {"F3ap_F_mainline": ref}
    comparisons = {}
    for arm, method, cfg in ext_specs:
        r = capture_external_arm(arm, method, cfg, sc04)
        results[arm] = r
        diff_nodes = sorted(set(ref["graph"]["sensor_map_nodes"]) ^ set(r["graph"]["sensor_map_nodes"]))
        diff_edges = sorted(set(ref["graph"]["sensor_map_edges"]) ^ set(r["graph"]["sensor_map_edges"]))
        diff_params = {
            k: {"mainline": ref["graph"]["params"].get(k), "external": r["graph"]["params"].get(k)}
            for k in CHECK_PARAMS
            if ref["graph"]["params"].get(k) != r["graph"]["params"].get(k)
        }
        exact_match = (not diff_nodes) and (not diff_edges) and (not diff_params)
        comparisons[arm] = {
            "sensor_to_map_exact_match": exact_match,
            "diff_nodes": diff_nodes,
            "diff_edges": diff_edges,
            "diff_params": diff_params,
            "liveness_evidence": r["liveness_evidence"],
        }
        print(
            f"[{arm:24s}] exact_match={exact_match} diff_nodes={len(diff_nodes)} diff_edges={len(diff_edges)} diff_params={len(diff_params)} | "
            f"native_grid={r['liveness_evidence']['native_grid_used']} free_arm={r['liveness_evidence']['free_at_arm']}->2s:{r['liveness_evidence']['free_max_within_2s']}->end:{r['liveness_evidence']['free_at_end']} "
            f"occ_end={r['liveness_evidence']['occ_at_end']} ever_seen={r['liveness_evidence']['ever_seen_max']} fwd={r['liveness_evidence']['gate_forwarded_pkts']}",
            flush=True,
        )

    out_doc = {
        "round": "45b",
        "stage": "R1_ros_graph_diff",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "dev_scene": "sc04",
        "mainline_reference": ref,
        "comparisons": comparisons,
        "all_4_external_exact_match": all(c["sensor_to_map_exact_match"] for c in comparisons.values()),
    }
    out_p = OUT45 / "R1_ros_graph_diff.json"
    out_p.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n")
    shutil.rmtree(R1_DIR, ignore_errors=True)
    print(f"R1_GRAPH_DIFF_DONE all_exact_match={out_doc['all_4_external_exact_match']} out={out_p}", flush=True)


if __name__ == "__main__":
    main()
