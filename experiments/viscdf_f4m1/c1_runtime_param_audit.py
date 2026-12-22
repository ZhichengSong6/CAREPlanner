#!/usr/bin/env python3
"""C1 Runtime Parameter Audit (Uncounted, No Goal Armed, Zero Motion).

Launches the frozen F3a'-F ROS parameter graph (phaseC4_4_verified_regime_planner.launch +
c4_3_low_level_tracker.launch with exact run_and_pack_c5_5_vbc_gcdf_regime.sh args),
runs `rosparam dump`, shuts down cleanly, and builds the exact 3-way comparison table:
  phase1 YAML  vs  c5_5 YAML  vs  runtime rosparam dump
for all SPD-3 S2-1 parameters + Step 1 handoff parameters.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
FROZEN_LIB = ROOT / ".runtime_tmp/c629_build/frozen_recovered"
OUT_F4M1 = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_f4m1"
BJT = timezone(timedelta(hours=8))

PHASE1_YAML = FROZEN_TREE / "src/egocentric_arm_planner/config/planner_phase1_c4_3_planner.yaml"
C55_YAML = FROZEN_TREE / "src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml"


def get_nested(d: dict, path: str, default="<unset>"):
    cur = d
    for part in path.split("/"):
        if not part:
            continue
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def dump_frozen_runtime_params() -> dict:
    """Dump exact runtime ROS parameters loaded by frozen F3a'-F (via roslaunch --dump-params)."""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["ROS_PACKAGE_PATH"] = f"{FROZEN_TREE / 'src'}:/opt/ros/noetic/share"
    trk_launch = FROZEN_TREE / "src/egocentric_arm_planner/launch/c4_3_low_level_tracker.launch"
    pln_launch = FROZEN_TREE / "src/egocentric_arm_planner/launch/phaseC4_4_verified_regime_planner.launch"

    def run_dump(cmd: str) -> dict:
        r = subprocess.run(
            ["/bin/bash", "-lc", f"source /opt/ros/noetic/setup.bash && export ROS_PACKAGE_PATH='{FROZEN_TREE}/src:/opt/ros/noetic/share' && {cmd}"],
            env=env, capture_output=True, text=True, check=True,
        )
        return yaml.safe_load(r.stdout) or {}

    d_trk = run_dump(
        f"roslaunch --dump-params '{trk_launch}' "
        f"primitive_tracking_guard:=true certified_tracking_margin_m:=0.020 "
        f"config_file:='{C55_YAML}' "
        f"input_trajectory:=/care_planner/committed_trajectory "
        f"output_velocity_command:=/care_planner/execution/tracker_velocity_desired "
        f"use_acceleration_limiter:=true "
        f"rate_limiter_output_velocity_command:=/care_arm/arm_group_velocity_controller/command"
    )
    d_pln = run_dump(
        f"roslaunch --dump-params '{pln_launch}' "
        f"config_file:='{C55_YAML}' "
        f"use_local_sparse_scp:=true "
        f"final_executable_gcdf_enabled:=true "
        f"committed_continuation_enabled:=false "
        f"probe_single_flight_enabled:=true "
        f"geometry_backend:=primitive vbc_geometry_backend:=primitive gcdf_geometry_backend:=primitive "
        f"repair_prefix_verification_enabled:=true "
        f"repair_execution_prefix_s:=0.25 "
        f"probe_execution_prefix_s:=0.15 "
        f"smooth_handoff_enabled:=true "
        f"repair_brake_dt_s:=0.05 "
        f"repair_hold_s:=0.10 "
        f"cycle_recovery_enabled:=true "
        f"vbc_swept_volume_margin_m:=0.020 "
        f"execution_vbc_swept_volume_margin_m:=0.010"
    )
    # roslaunch --dump-params outputs flat '/node/param/sub: val' keys; convert to nested dict
    merged_flat = {}
    merged_flat.update(d_trk)
    merged_flat.update(d_pln)
    nested: dict = {}
    for k, v in merged_flat.items():
        parts = [p for p in str(k).split("/") if p]
        cur = nested
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        if parts:
            cur[parts[-1]] = v
    dump_file = OUT_F4M1 / "C1_frozen_rosparam_dump.yaml"
    dump_file.write_text(yaml.safe_dump(nested, sort_keys=True))
    return nested


def main() -> None:
    p1 = yaml.safe_load(PHASE1_YAML.read_text())
    c5 = yaml.safe_load(C55_YAML.read_text())
    rt = dump_frozen_runtime_params()

    joints = ["joint1", "joint2", "joint3", "joint4", "wrist_joint1", "wrist_joint2", "wrist_joint3"]

    def jvec(d, prefix):
        v = get_nested(d, prefix, None)
        if isinstance(v, dict):
            return [v.get(j) for j in joints]
        return v

    rows = [
        ("horizon_duration", get_nested(p1, "local_planner/horizon_duration"), get_nested(c5, "local_planner/horizon_duration"), get_nested(rt, "local_sparse_scp_planner_node/local_planner/horizon_duration")),
        ("num_intervals", get_nested(p1, "local_planner/num_intervals"), get_nested(c5, "local_planner/num_intervals"), get_nested(rt, "local_sparse_scp_planner_node/local_planner/num_intervals")),
        ("min_replan_interval", get_nested(p1, "local_planner/min_replan_interval"), get_nested(c5, "local_planner/min_replan_interval"), get_nested(rt, "local_sparse_scp_planner_node/local_planner/min_replan_interval")),
        ("poll_rate", get_nested(p1, "local_planner/poll_rate"), get_nested(c5, "local_planner/poll_rate"), get_nested(rt, "local_sparse_scp_planner_node/local_planner/poll_rate")),
        ("joint_acceleration_limits", jvec(p1, "mpc/joint_acceleration_limits"), jvec(c5, "mpc/joint_acceleration_limits"), jvec(rt, "local_sparse_scp_planner_node/mpc/joint_acceleration_limits")),
        ("joint_velocity_limits (mpc)", jvec(p1, "mpc/joint_velocity_limits"), jvec(c5, "mpc/joint_velocity_limits"), jvec(rt, "local_sparse_scp_planner_node/mpc/joint_velocity_limits")),
        ("max_command_velocity", get_nested(p1, "execution/max_command_velocity"), get_nested(c5, "execution/max_command_velocity"), get_nested(rt, "trajectory_execution_manager_node/execution/max_command_velocity")),
        ("probe_velocity_cap", get_nested(p1, "local_planner/probe_velocity_cap"), get_nested(c5, "local_planner/probe_velocity_cap"), get_nested(rt, "optimized_trajectory_continuity/probe_velocity_cap")),
        ("scp/trust_region_initial", get_nested(p1, "local_planner/scp/trust_region_initial"), get_nested(c5, "local_planner/scp/trust_region_initial"), get_nested(rt, "local_sparse_scp_planner_node/local_planner/scp/trust_region_initial")),
        ("scp/trust_region_min", get_nested(p1, "local_planner/scp/trust_region_min"), get_nested(c5, "local_planner/scp/trust_region_min"), get_nested(rt, "local_sparse_scp_planner_node/local_planner/scp/trust_region_min")),
        ("scp/trust_region_max", get_nested(p1, "local_planner/scp/trust_region_max"), get_nested(c5, "local_planner/scp/trust_region_max"), get_nested(rt, "local_sparse_scp_planner_node/local_planner/scp/trust_region_max")),
        ("scp/max_iterations", get_nested(p1, "local_planner/scp/max_iterations"), get_nested(c5, "local_planner/scp/max_iterations"), get_nested(rt, "local_sparse_scp_planner_node/local_planner/scp/max_iterations")),
        ("repair_hold_init_enabled", get_nested(p1, "local_planner/repair_hold_initialization_enabled"), get_nested(c5, "local_planner/repair_hold_initialization_enabled"), get_nested(rt, "local_sparse_scp_planner_node/local_planner/repair_hold_initialization_enabled")),
        ("cdf/constraint_horizon_steps", get_nested(p1, "local_planner/cdf/constraint_horizon_steps"), get_nested(c5, "local_planner/cdf/constraint_horizon_steps"), get_nested(rt, "local_sparse_scp_planner_node/local_planner/cdf/constraint_horizon_steps")),
        ("repair_execution_prefix_s", "<launch:0.15>", "<sh:0.25>", get_nested(rt, "optimized_trajectory_continuity/repair_execution_prefix_s")),
        ("probe_execution_prefix_s", "<launch:0.15>", "<sh:0.15>", get_nested(rt, "optimized_trajectory_continuity/probe_execution_prefix_s")),
        ("cycle_recovery_prefixes_s", "<launch:[0.15,0.1,0.05]>", "<launch:[0.15,0.1,0.05]>", get_nested(rt, "optimized_trajectory_continuity/cycle_recovery_prefixes_s")),
        ("repair_brake_dt_s", "<launch:0.05>", "<sh:0.05>", get_nested(rt, "optimized_trajectory_continuity/repair_brake_dt_s")),
        ("repair_hold_s", "<launch:0.10>", "<sh:0.10>", get_nested(rt, "optimized_trajectory_continuity/repair_hold_s")),
        ("smooth_handoff_enabled", get_nested(p1, "execution/smooth_handoff_enabled"), get_nested(c5, "execution/smooth_handoff_enabled"), get_nested(rt, "trajectory_execution_manager_node/execution/smooth_handoff_enabled")),
        ("smooth_replan_lead_time", get_nested(p1, "execution/smooth_replan_lead_time"), get_nested(c5, "execution/smooth_replan_lead_time"), get_nested(rt, "trajectory_execution_manager_node/execution/smooth_replan_lead_time")),
        ("smooth_replan_min_phase", get_nested(p1, "execution/smooth_replan_min_phase"), get_nested(c5, "execution/smooth_replan_min_phase"), get_nested(rt, "trajectory_execution_manager_node/execution/smooth_replan_min_phase")),
        ("commit_prefix_s", get_nested(p1, "execution/commit_prefix_s"), get_nested(c5, "execution/commit_prefix_s"), get_nested(rt, "trajectory_execution_manager_node/execution/commit_prefix_s")),
        ("task_gen/max_plan_duration", get_nested(p1, "task_generator/max_plan_duration"), get_nested(c5, "task_generator/max_plan_duration"), get_nested(rt, "receding_horizon_planner_node/task_generator/max_plan_duration")),
    ]

    table = []
    for name, v1, v5, vrt in rows:
        same_p1_rt = (v1 == vrt)
        same_c5_rt = (v5 == vrt)
        table.append({
            "name": name, "phase1": v1, "c5_5": v5, "runtime": vrt,
            "phase1_eq_runtime": same_p1_rt, "c5_5_eq_runtime": same_c5_rt,
        })

    out = {
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "dump_path": str(OUT_F4M1 / "C1_frozen_rosparam_dump.yaml"),
        "table": table,
    }
    (OUT_F4M1 / "C1_runtime_param_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    for r in table:
        print(f"{r['name']:30s} | p1={str(r['phase1']):24s} | c5={str(r['c5_5']):24s} | rt={str(r['runtime']):24s} | p1==rt:{r['phase1_eq_runtime']}", flush=True)


if __name__ == "__main__":
    main()
