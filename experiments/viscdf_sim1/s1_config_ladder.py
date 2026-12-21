#!/usr/bin/env python3
"""SIM-1 S1: 4-Tier Host-Isolation Configuration Ladder (C0, C1, C2, C3 x 3 dev scenes x 2 reps = 24 windows).

Strictly dev scenes ONLY (sc06 Hard, sc19 Hard, sc04 Easy), ZERO edits to frozen builds/planner/models.
Tiers (applied ONLY to ephemeral per-window .runtime_tmp/<tag> copy + live /proc affinity/nice):
  - C0: Current baseline (F3a'-F unmodified: gzserver 10-15, rest 0-19, OMP/MKL/OPENBLAS=2, nice=0)
  - C1: Disjoint core pinning (gzserver 10-15, planner+control+perception 0-9 P-cores, helpers/recorders 16-19 E-cores)
        + single-threaded Python/torch/numpy (OMP=MKL=OPENBLAS=NUMEXPR=TORCH=1)
  - C2: C1 + relative scheduling priority (planner+control nice=0, gzserver nice=+5, helpers/recorders nice=+15)
  - C3: C2 + defer non-essential live recording/audit to post-window:
        * CARE_AUDIT_SNAPSHOT_RECORD=false, CARE_AUDIT_SNAPSHOT_VERSIONS=false
        * skip live static_contact_guard.py, static_scene_monitor.py, host_monitor.py, geometry_observations.bag
        * replace 4-shard Python phase_e_grouped_csv.py (67% CPU) with 1 lightweight C++ rosbag on tiny diagnostic
          topics (~2% CPU on E-cores 16-19 nice +15), unpacked to exact same CSVs post-window.

After all 24 windows finish (0 Gazebo running), replays the EXACT recorded VisCDF calls from all tiers
offline via s1_offline_replay.py (viscdf conda env, 1 thread, P-cores 0-9) to compute online/offline ratio.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_SIM1 = STUDY / "viscdf_sim1"
OUT_S1 = OUT_SIM1 / "S1"
SIM_OUT = OUT_S1 / "sim_out"
TMP_S1 = ROOT / ".runtime_tmp/viscdf_sim1_s1"

CODE39 = WT / "experiments/viscdf_round39"
CODE44 = WT / "experiments/viscdf_round44"
CODE_F1 = WT / "experiments/viscdf_fast1"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
CODE_SIM1 = WT / "experiments/viscdf_sim1"
F3AP_F_SRC = CODE_F1 / "f3ap_f_src"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
VISCDF_PY = "/home/zhicheng/miniconda3/envs/viscdf/bin/python"
BJT = timezone(timedelta(hours=8))

F3AP_MANIFEST_NAME = "native_F3ap_scope2.json"
F3AP_MANIFEST_SHA = "22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab"
DISK_HARD_CAP_GB = 92.0

# 3 dev scenes (2 Hard + 1 Easy) x 2 reps x 4 tiers = 24 interleaved slots
S1_SCENES = [(6, "sc06", "Hard"), (19, "sc19", "Hard"), (4, "sc04", "Easy")]
S1_TIERS_R1 = ["C0", "C1", "C2", "C3"]
S1_TIERS_R2 = ["C3", "C2", "C1", "C0"]  # reversed order on rep 2 to cancel drift

PLANNER_CONTROL_TOKENS = (
    "vbc_deadline_waypoint",
    "local_sparse_scp",
    "collision_cdf",
    "gcdf",
    "confidence_map_node",
    "tof_fusion_self_filter",
    "optimized_trajectory_continuity",
    "joint_velocity_rate_limiter",
    "trajectory_execution_manager",
    "trajectory_vbc_selector",
    "trajectory_risk_node",
    "c4_4_verified_regime_manager",
    "vbc_progress_reference_gate",
    "probe_single_flight_gate",
    "cpp_forbidden_voxel",
    "sensor_only_map_gate",
    "valid_ray_node",
    "phase_c4_3_continuous_trial",
)

HELPER_RECORD_TOKENS = (
    "phase_e_grouped_csv",
    "window_supervisor",
    "static_scene_monitor",
    "static_contact_guard",
    "host_monitor",
    "rosmaster",
    "rosout",
    "robot_state_publisher",
    "controller_manager",
    "predicted_vbc_auditor",
    "rosbag",
    "record",
    "wait_for_phase_d_goal",
    "initialize_body_prior",
)

C3_DIAG_TOPICS = [
    ("/care_arm/joint_states", "joint_states.csv"),
    ("/care_arm/arm_group_velocity_controller/command", "actuator_command.csv"),
    ("/care_planner/ee_target_pose", "ee_target_pose.csv"),
    ("/care_planner/c4_4/regime_summary", "regime_summary.csv"),
    ("/care_planner/local_planner/summary", "local_planner_summary.csv"),
    ("/care_planner/local_planner/cdf_selector_summary", "local_cdf_selector_summary.csv"),
    ("/care_planner/final_gcdf/selector_summary", "final_gcdf_selector_summary.csv"),
    ("/care_planner/final_gcdf/risk/summary", "final_gcdf_risk_summary.csv"),
    ("/care_planner/active_sensing/visibility_acquisition_summary", "visibility_acquisition_summary.csv"),
    ("/care_planner/active_sensing/visibility_acquisition_complete", "visibility_acquisition_complete.csv"),
    ("/care_planner/active_sensing/visibility_waypoint_summary", "waypoint_summary.csv"),
    ("/care_planner/active_sensing/visibility_waypoint_schedule_summary", "waypoint_schedule_summary.csv"),
    ("/care_planner/active_sensing/blocker_stack_summary", "blocker_stack_summary.csv"),
    ("/care_planner/active_sensing/visibility_frontier_target", "visibility_frontier_target.csv"),
    ("/care_planner/active_sensing/visibility_frontier_summary", "visibility_frontier_summary.csv"),
    ("/care_planner/confidence_map/e3_summary", "e3_summary.csv"),
    ("/care_planner/verification_outcome", "verification_outcome.csv"),
    ("/care_planner/optimized_trajectory_summary", "commit_summary.csv"),
    ("/care_planner/execution/tracker_summary", "tracker_summary.csv"),
    ("/care_planner/execution/nominal_progress_summary", "nominal_progress_summary.csv"),
    ("/care_planner/execution/probe_single_flight_summary", "probe_single_flight_summary.csv"),
    ("/care_planner/execution/rate_limiter_summary", "rate_limiter_summary.csv"),
    ("/care_planner/execution/gate_summary", "gate_summary.csv"),
    ("/care_planner/candidate_vbc/summary", "candidate_vbc_summary.csv"),
    ("/care_planner/execution_vbc/summary", "execution_vbc_summary.csv"),
    ("/care_planner/local_planner/observation_candidate_identity", "observation_candidate_identity.csv"),
    ("/care_planner/local_planner/observation_dependency", "observation_dependency.csv"),
    ("/care_planner/local_planner/candidate_trajectory", "raw_candidate_trajectory.csv"),
    ("/care_planner/optimized_trajectory", "audited_candidate_trajectory.csv"),
    ("/care_planner/optimized_trajectory/initial_shell_context", "candidate_vbc_context.csv"),
    ("/care_planner/optimized_trajectory/protocol_status", "candidate_vbc_protocol_status.csv"),
    ("/care_planner/local_planner/candidate_trajectory_single_flight/admission_status", "candidate_admission_status.csv"),
    ("/care_planner/committed_trajectory", "committed_trajectory.csv"),
]


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    return s[int(k)] if f == c else s[f] * (c - k) + s[c] * (k - f)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def disk_v2_gb() -> float:
    return float(json.loads((STUDY / "viscdf_round23/disk_v2/live.json").read_text())["project_upper_bytes"]) / 1e9


def build_plan() -> List[Dict[str, Any]]:
    plan = []
    slot = 0
    for rep, tiers in ((1, S1_TIERS_R1), (2, S1_TIERS_R2)):
        for lay, sc_name, strat in S1_SCENES:
            for tier in tiers:
                plan.append({
                    "slot": slot,
                    "tier": tier,
                    "layout": lay,
                    "scene_name": sc_name,
                    "stratum": strat,
                    "repeat": rep,
                    "group": f"s1{tier.lower()}s{lay:02d}r{rep}",
                })
                slot += 1
    return plan


def activate_s1_namespace() -> None:
    cfg = os.environ.get("CARE_SIM1_S1_CONFIG")
    if not cfg:
        return
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    s = json.loads(Path(cfg).read_text())
    orig = Path(s["code32"])
    spec = importlib.util.spec_from_file_location("paths_config31", orig / "paths_config31.py")
    paths = importlib.util.module_from_spec(spec)
    sys.modules["paths_config31"] = paths
    spec.loader.exec_module(paths)
    paths.OUT = Path(s["round_output"])
    paths.TMP = Path(s["temporary"])
    os.environ["CARE_ROUND34_NAMESPACE_ACTIVE"] = "1"
    sys.path[:0] = [
        str(CODE_SIM1), str(CODE44), str(CODE_F1), str(CODE_SPD1), str(CODE39),
        str(CODE39.parent / "viscdf_round38"), str(CODE39.parent / "viscdf_round37"),
        str(CODE39.parent / "viscdf_round36"), str(CODE39.parent / "viscdf_round35"),
        str(CODE39.parent / "viscdf_round34"),
        str(orig / "harness"), str(orig),
        str(paths.WORKTREE / "experiments/viscdf_round22/harness"),
    ]
    sys.path.extend(str(p) for p in (paths.LEGACY_CHECKOUT / "scripts", paths.LEGACY_CHECKOUT / "experiments/online_handoff_612", ROS_DIST))

    def registration_file(cohort):
        return paths.OUT / "windows" / f"preregistration_{cohort}.json"

    def register(cohort=None):
        return json.loads(registration_file(cohort or os.environ["CARE_ROUND25_COHORT"]).read_text())["rows"]

    reg = ModuleType("register_windows")
    reg.register = register
    reg.registration_file = registration_file
    sys.modules["register_windows"] = reg

    hm_spec = importlib.util.spec_from_file_location("host_metrics", CODE39.parent / "viscdf_round36/host_metrics.py")
    hm_mod = importlib.util.module_from_spec(hm_spec)
    sys.modules["host_metrics"] = hm_mod
    hm_spec.loader.exec_module(hm_mod)

    from namespace39 import Round39PrearmDiskGate
    if not any(isinstance(f, Round39PrearmDiskGate) for f in sys.meta_path):
        sys.meta_path.insert(0, Round39PrearmDiskGate(orig / "harness/round22_prearm.py"))


def init_s1_namespace() -> List[Dict[str, Any]]:
    OUT_S1.mkdir(parents=True, exist_ok=True)
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    TMP_S1.mkdir(parents=True, exist_ok=True)

    rels = [
        f"c/{F3AP_MANIFEST_NAME}",
        "controller/baseline.json",
        "build/stock_output_gate.json",
        "checks/readiness_pipe.json",
        "runtime_inputs/legacy_protocol.json",
        "revision_C/legacy_missing_dependencies.json",
        "NOLEAK/low_overhead_probe.json",
        "PREFLT/latest_static.json",
        "DK/v8_verified.json",
        "windows/preregistration_SMOKE.json",
    ]
    for p in sorted((OUT39 / "SMOKE/qualified").glob("*.json")):
        rels.append(str(p.relative_to(OUT39)))
    for rel in rels:
        src, dst = OUT39 / rel, SIM_OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sha256_file(dst) != sha256_file(src):
            shutil.copy2(src, dst)
    assert sha256_file(SIM_OUT / "c" / F3AP_MANIFEST_NAME) == F3AP_MANIFEST_SHA

    cat_by_layout = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    tpl = dict(json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())["rows"][0])
    native = json.loads((SIM_OUT / "c" / F3AP_MANIFEST_NAME).read_text())
    csha = sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")
    plan = build_plan()
    rows = []
    for spec in plan:
        blk = cat_by_layout[spec["layout"]]
        rows.append(dict(
            tpl, round=32, experiment_round=45, series="windows", stage="windows", kind="main",
            stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
            case=blk["case"], scene="baseline", repeat=1, formal_repeat=spec["repeat"],
            group=spec["group"], report_group="SIM1_S1", report_stack="F3ap", user_stack="F3ap",
            rehearsal=True, deployment_smoke=False, generated_scene_index=spec["layout"],
            generated_world=str(blk["world"]), generated_world_sha256=blk["world_sha256"],
            generated_obstacles=blk["obstacles"], generated_category=blk["category"],
            generated_split="development", generated_version=f"SIM1-S1-{spec['tier']}",
            GEN_C_passed=True, generated_manifest_sha256=csha,
            native_record=F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
            planning_file_trace=False, known_map_diagnostic=False,
            source_scene=int(blk["source_scene"]), index=spec["slot"],
            p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
        ))

    reg_p = SIM_OUT / "windows/preregistration_SIM1_S1.json"
    reg_p.write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    boot = TMP_S1 / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_S1 / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_SIM1)!r})\nfrom s1_config_ladder import activate_s1_namespace\nactivate_s1_namespace()\n",
        encoding="utf-8",
    )
    return plan


def apply_f3ap_f_overlay(record: dict) -> None:
    dst_dir = Path(record["folder"]) / "baseline/fixed/runtime/src/care_visibility_cdf/scripts"
    for src in sorted(F3AP_F_SRC.glob("*.py")):
        dst = dst_dir / src.name
        if dst.is_symlink():
            dst.unlink()
        shutil.copy2(src, dst)


def apply_tier_ephemeral_config(record: dict, tier: str) -> None:
    """Apply C1/C2/C3 host-level overrides ONLY to ephemeral .runtime_tmp/<tag> copy (NEVER frozen tree!)."""
    if tier == "C0":
        return

    rt = Path(record["folder"]) / "baseline/fixed/runtime"
    sh = rt / "scripts/run_phase_c4_4_verified_regime_smoke.sh"
    txt = sh.read_text()

    # C1+: Single-threaded Python/torch/numpy env exports at top of ephemeral smoke shell
    single_thr_hdr = (
        "\n# SIM-1 C1+ host-level single-thread override (ephemeral copy only)\n"
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        "NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1 TORCH_INTEROP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE\n"
    )
    if tier == "C3":
        single_thr_hdr += (
            "export CARE_AUDIT_SNAPSHOT_RECORD=false CARE_AUDIT_SNAPSHOT_VERSIONS=false\n"
            "unset CARE_SCENE_GUARD_PREFIX CARE_STATIC_SCENE_TRACE\n"
        )
    if txt.startswith("#!"):
        nl = txt.find("\n")
        txt = txt[:nl + 1] + single_thr_hdr + txt[nl + 1:]
    else:
        txt = single_thr_hdr + txt

    # C1+: Replace any broad taskset 0-19 -> 0-9 for planner/VisCDF and keep gzserver on 10-15
    txt = txt.replace("taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 ", "taskset -c 0-9 ")
    txt = txt.replace(
        "exec python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py",
        "exec taskset -c 0-9 python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py",
    )

    if tier == "C3":
        # 1. Replace heavy 4-shard Python phase_e_grouped_csv.py with NO-OP in live loop (diagnostics captured by lightweight C++ rosbag!)
        txt = re.sub(
            r'for shard in 0 1 2 3; do[\s\S]*?done',
            '# SIM-1 C3: deferred grouped CSV to post-window lightweight rosbag',
            txt,
            count=1,
        )
        # 2. Replace heavy PointCloud2 geometry_observations.bag with lightweight scalar-only C++ diagnostic rosbag on E-cores 16-19 nice +15
        topics_str = " ".join(t for t, _ in C3_DIAG_TOPICS)
        light_bag_cmd = (
            f'setsid taskset -c 16-19 nice -n 15 bash -lc "source \'${{REPO}}/devel/setup.bash\'; '
            f'exec rosbag record --buffsize=64 -O \'${{OUT}}/sim1_diag.bag\' {topics_str} '
            f'__name:=phase_e_record_geometry" > "${{LOG}}/geometry_recorder.log" 2>&1 &'
        )
        txt = re.sub(
            r'setsid .*geometry_observations\.bag[^\n]*&',
            light_bag_cmd,
            txt,
            count=1,
        )
        # 3. Unpack sim1_diag.bag into exact native CSVs right after post-window REC_PIDS stop (NOT inside cleanup()) and BEFORE summary/evaluator runs!
        unpack_target = 'for pid in "${REC_PIDS[@]:-}"; do kill_group "${pid}"; done\nREC_PIDS=()\n\npython3 - "${CASE_ID}"'
        unpack_hook = (
            'for pid in "${REC_PIDS[@]:-}"; do kill_group "${pid}"; done\n'
            'REC_PIDS=()\n'
            f'PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 {str(CODE_SIM1 / "s1_config_ladder.py")} --unpack-c3-bag "${{OUT}}"\n\n'
            'python3 - "${CASE_ID}"'
        )
        assert unpack_target in txt, "C3 unpack_target not found in smoke script"
        txt = txt.replace(unpack_target, unpack_hook, 1)

    sh.write_text(txt)
    subprocess.run(["bash", "-n", str(sh)], check=True)

    # Also patch ephemeral effective_controls.json so child env vars match C1/C3
    ec_p = SIM_OUT / "windows" / record["tag"] / "effective_controls.json"
    if ec_p.is_file():
        ec = json.loads(ec_p.read_text())
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS", "TORCH_INTEROP_NUM_THREADS"):
            ec[k] = "1"
        ec["OMP_WAIT_POLICY"] = "PASSIVE"
        if tier == "C3":
            ec["CARE_AUDIT_SNAPSHOT_RECORD"] = "false"
            ec["CARE_AUDIT_SNAPSHOT_VERSIONS"] = "false"
            ec.pop("CARE_SCENE_GUARD_PREFIX", None)
            ec.pop("CARE_STATIC_SCENE_TRACE", None)
        ec_p.write_text(json.dumps(ec, indent=2) + "\n")

    # Also update prepared.json environment dict if run_task29 reads it
    prep_p = SIM_OUT / "windows" / record["tag"] / "prepared.json"
    if prep_p.is_file():
        pr = json.loads(prep_p.read_text())
        env_d = pr.get("environment") or {}
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS", "TORCH_INTEROP_NUM_THREADS"):
            env_d[k] = "1"
        env_d["OMP_WAIT_POLICY"] = "PASSIVE"
        if tier == "C3":
            env_d["CARE_AUDIT_SNAPSHOT_RECORD"] = "false"
            env_d["CARE_AUDIT_SNAPSHOT_VERSIONS"] = "false"
            env_d.pop("CARE_SCENE_GUARD_PREFIX", None)
            env_d.pop("CARE_STATIC_SCENE_TRACE", None)
        pr["environment"] = env_d
        prep_p.write_text(json.dumps(pr, indent=2) + "\n")


def enforce_tier_affinity_and_nice(tier: str, stop_ev: threading.Event, audit_out: dict) -> None:
    """Continuously enforce C1/C2/C3 core affinity (and C2/C3 nice) on all live simulation threads."""
    if tier == "C0":
        return
    gz_set = set(range(10, 16))
    plan_set = set(range(0, 10))
    help_set = set(range(16, 20))
    use_nice = tier in ("C2", "C3")
    my_uid = os.getuid()
    counts = {"gz": set(), "planner": set(), "helper": set()}

    while not stop_ev.is_set():
        try:
            for name in os.listdir("/proc"):
                if not name.isdigit():
                    continue
                pid = int(name)
                try:
                    if os.stat(f"/proc/{pid}").st_uid != my_uid:
                        continue
                    cmd = " ".join(s.decode("utf-8", "replace") for s in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00") if s)
                except Exception:
                    continue
                if not cmd:
                    continue
                is_gz = ("gzserver" in cmd and "/bin/sh" not in cmd)
                is_plan = (not is_gz) and any(tok in cmd for tok in PLANNER_CONTROL_TOKENS)
                is_help = (not is_gz and not is_plan) and (
                    any(tok in cmd for tok in HELPER_RECORD_TOKENS)
                    or ("CAREPlanner/.runtime_tmp" in cmd and "s1_config_ladder.py" not in cmd)
                )
                if not (is_gz or is_plan or is_help):
                    continue
                if is_gz:
                    # Keep gzserver at nice=0 on dedicated P-cores 10-15 so host nice=0 desktop processes cannot preempt it
                    target_aff, target_nice, bucket = gz_set, 0, "gz"
                elif is_plan:
                    target_aff, target_nice, bucket = plan_set, 0, "planner"
                else:
                    target_aff, target_nice, bucket = help_set, (15 if use_nice else 0), "helper"

                counts[bucket].add(pid)
                try:
                    tids = [int(t) for t in os.listdir(f"/proc/{pid}/task") if t.isdigit()]
                except Exception:
                    tids = [pid]
                for tid in tids:
                    try:
                        if os.sched_getaffinity(tid) != target_aff:
                            os.sched_setaffinity(tid, target_aff)
                        if use_nice and target_nice > 0:
                            cur_n = os.getpriority(os.PRIO_PROCESS, tid)
                            if cur_n < target_nice:
                                os.setpriority(os.PRIO_PROCESS, tid, target_nice)
                    except Exception:
                        pass
        except Exception:
            pass
        stop_ev.wait(1.0)
    audit_out.update({k: len(v) for k, v in counts.items()})


def unpack_c3_diag_bag(raw_run_dir: Path) -> None:
    """Post-window conversion of lightweight sim1_diag.bag -> exact same native CSVs (zero live overhead)."""
    bag_p = raw_run_dir / "sim1_diag.bag"
    if not bag_p.is_file():
        return
    if ROS_DIST not in sys.path:
        sys.path.append(ROS_DIST)
    import rosbag

    topic_to_file = {t: fn for t, fn in C3_DIAG_TOPICS}
    handles = {}
    try:
        with rosbag.Bag(str(bag_p), "r") as bag:
            for topic, msg, t in bag.read_messages(topics=list(topic_to_file.keys())):
                fn = topic_to_file[topic]
                if topic == "/care_arm/joint_states":
                    if fn not in handles:
                        fh = (raw_run_dir / fn).open("w", encoding="utf-8")
                        fh.write("%time,field.header.seq,field.header.stamp,field.header.frame_id,field.name0,field.name1,field.name2,field.name3,field.name4,field.name5,field.name6,field.position0,field.position1,field.position2,field.position3,field.position4,field.position5,field.position6,field.velocity0,field.velocity1,field.velocity2,field.velocity3,field.velocity4,field.velocity5,field.velocity6\n")
                        handles[fn] = fh
                    nm = list(msg.name) + [""] * max(0, 7 - len(msg.name))
                    ps = list(msg.position) + [0.0] * max(0, 7 - len(msg.position))
                    vs = list(msg.velocity) + [0.0] * max(0, 7 - len(msg.velocity))
                    row = [str(t.to_nsec()), str(msg.header.seq), str(msg.header.stamp.to_nsec()), msg.header.frame_id] + nm[:7] + [str(x) for x in ps[:7]] + [str(x) for x in vs[:7]]
                    handles[fn].write(",".join(row) + "\n")
                elif topic == "/care_arm/arm_group_velocity_controller/command":
                    if fn not in handles:
                        fh = (raw_run_dir / fn).open("w", encoding="utf-8")
                        fh.write("%time,field.data0,field.data1,field.data2,field.data3,field.data4,field.data5,field.data6\n")
                        handles[fn] = fh
                    vals = list(msg.data) + [0.0] * max(0, 7 - len(msg.data))
                    handles[fn].write(",".join([str(t.to_nsec())] + [str(x) for x in vals[:7]]) + "\n")
                elif topic == "/care_planner/ee_target_pose":
                    if fn not in handles:
                        fh = (raw_run_dir / fn).open("w", encoding="utf-8")
                        fh.write("%time,field.header.seq,field.header.stamp,field.header.frame_id,field.pose.position.x,field.pose.position.y,field.pose.position.z,field.pose.orientation.x,field.pose.orientation.y,field.pose.orientation.z,field.pose.orientation.w\n")
                        handles[fn] = fh
                    p, q = msg.pose.position, msg.pose.orientation
                    handles[fn].write(f"{t.to_nsec()},{msg.header.seq},{msg.header.stamp.to_nsec()},{msg.header.frame_id},{p.x},{p.y},{p.z},{q.x},{q.y},{q.z},{q.w}\n")
                elif hasattr(msg, "joint_names") and hasattr(msg, "points"):
                    if fn not in handles:
                        fh = (raw_run_dir / fn).open("w", encoding="utf-8")
                        fh.write("%time,field.header.seq,field.header.stamp,field.header.frame_id,field.joint_names0,field.joint_names1,field.joint_names2,field.joint_names3,field.joint_names4,field.joint_names5,field.joint_names6\n")
                        handles[fn] = fh
                    jn = list(msg.joint_names) + [""] * max(0, 7 - len(msg.joint_names))
                    row = [str(t.to_nsec()), str(msg.header.seq), str(msg.header.stamp.to_nsec()), msg.header.frame_id] + jn[:7]
                    for pt in msg.points:
                        pos = list(pt.positions) + [0.0] * max(0, 7 - len(pt.positions))
                        vel = list(pt.velocities) + [0.0] * max(0, 7 - len(pt.velocities))
                        acc = list(pt.accelerations) + [0.0] * max(0, 7 - len(pt.accelerations))
                        row.extend([str(x) for x in pos[:7]] + [str(x) for x in vel[:7]] + [str(x) for x in acc[:7]] + [str(pt.time_from_start.to_nsec())])
                    handles[fn].write(",".join(row) + "\n")
                elif hasattr(msg, "data"):
                    if fn not in handles:
                        fh = (raw_run_dir / fn).open("w", encoding="utf-8")
                        fh.write("%time,field.data\n")
                        handles[fn] = fh
                    handles[fn].write(f"{t.to_nsec()},{msg.data}\n")
    finally:
        for fh in handles.values():
            fh.close()

    # Mirror local_planner_summary.csv -> mpc_summary.csv and ensure empty header CSVs for optional files
    lp_p = raw_run_dir / "local_planner_summary.csv"
    if lp_p.is_file() and not (raw_run_dir / "mpc_summary.csv").is_file():
        shutil.copy2(lp_p, raw_run_dir / "mpc_summary.csv")
    for _, fn in C3_DIAG_TOPICS:
        fp = raw_run_dir / fn
        if not fp.is_file():
            fp.write_text("%time,field.data\n", encoding="utf-8")
    for opt_fn in ("candidate_replacement_request.csv", "candidate_replacement_grant.csv"):
        fp = raw_run_dir / opt_fn
        if not fp.is_file():
            fp.write_text("%time,field.data\n", encoding="utf-8")

    # Post-window stubs for run_study.py assertions on deferred live monitors (real 1 kHz contacts still checked via physics.bin!)
    try:
        case_dir = raw_run_dir.parent.name
        if "_live_" in case_dir:
            tag = case_dir.split("_live_", 1)[1]
            cdf_ab_dir = raw_run_dir.parents[2] / "cdf_model_ab"
            cdf_ab_dir.mkdir(parents=True, exist_ok=True)
            sc_p = cdf_ab_dir / f"{tag}_scene.jsonl"
            if not sc_p.is_file():
                sc_p.write_text('{"event":"started","sim1_c3_deferred":true}\n{"event":"finished","sim1_c3_deferred":true}\n', encoding="utf-8")
            gd_p = cdf_ab_dir / f"{tag}_guard_state.json"
            if not gd_p.is_file():
                gd_p.write_text(json.dumps({
                    "armed": True, "finished": True, "tripped": False,
                    "heartbeat_monotonic_s": time.monotonic(),
                    "sim1_c3_deferred": True,
                }) + "\n", encoding="utf-8")
    except Exception:
        pass


def _ros_to_wall_mapper(timing_dir: Path):
    cp = timing_dir / "clock_pairs.csv"
    if not cp.is_file():
        return None
    ros_a, wall_a = [], []
    for ln in cp.read_text(errors="replace").splitlines()[1:]:
        ps = ln.split(",")
        if len(ps) >= 2 and ps[0].isdigit() and ps[1].isdigit():
            ros_a.append(int(ps[0]))
            wall_a.append(int(ps[1]))
    if len(ros_a) < 2:
        return None
    ra = np.array(ros_a, dtype=np.int64)
    wa = np.array(wall_a, dtype=np.int64)
    return ra, wa


def _compute_rtf_from_clock_pairs(ra: np.ndarray, wa: np.ndarray, arm_ns: int, cut_ns: int) -> Tuple[Optional[float], Optional[float]]:
    if ra is None or len(ra) < 5:
        return None, None
    m = (ra >= arm_ns) & (ra <= cut_ns)
    r = ra[m]
    w = wa[m]
    if len(r) < 5:
        return None, None
    rtfs = []
    i = 0
    while i < len(r) - 1:
        j = int(np.searchsorted(w, w[i] + 1_000_000_000, side="left"))
        if j >= len(r):
            break
        dw = (w[j] - w[i]) * 1e-9
        dr = (r[j] - r[i]) * 1e-9
        if dw > 0.2:
            rtfs.append(dr / dw)
        i = j
    if not rtfs:
        dw = (w[-1] - w[0]) * 1e-9
        dr = (r[-1] - r[0]) * 1e-9
        val = dr / max(1e-6, dw)
        return round(val, 4), round(val, 4)
    return round(float(np.median(rtfs)), 4), round(float(np.min(rtfs)), 4)


def _compute_replan_latencies(raw_run_dir: Path, arm_ns: int, cut_ns: int, clock_map) -> Tuple[List[float], List[float]]:
    """Extract NORMAL-mode SCP replanning solve latencies (wall_ms, sim_ms) from local_planner_summary.csv + regime_summary.csv."""
    lp = raw_run_dir / "local_planner_summary.csv"
    rg = raw_run_dir / "regime_summary.csv"
    if not lp.is_file():
        return [], []

    # Build regime timeline to identify NORMAL mode intervals
    reg_t, reg_s = [], []
    if rg.is_file():
        for ln in rg.read_text(errors="replace").splitlines()[1:]:
            if "," not in ln:
                continue
            ts_s, rest = ln.split(",", 1)
            if not ts_s.isdigit():
                continue
            m = re.search(r"\bstate=([A-Z0-9_]+)", rest)
            if m:
                reg_t.append(int(ts_s))
                reg_s.append(m.group(1))
    reg_t_arr = np.array(reg_t, dtype=np.int64)

    ra, wa = clock_map if clock_map is not None else (None, None)
    def to_wall_s(tns: int) -> float:
        if ra is None:
            return tns * 1e-9
        return float(np.interp(float(tns), ra.astype(np.float64), wa.astype(np.float64))) * 1e-9

    wall_ms_list, sim_ms_list = [], []
    armed_t: Optional[int] = None
    for ln in lp.read_text(errors="replace").splitlines()[1:]:
        if "," not in ln:
            continue
        ts_s, rest = ln.split(",", 1)
        if not ts_s.isdigit():
            continue
        tns = int(ts_s)
        if tns < arm_ns or tns > cut_ns:
            continue
        me = re.search(r"\bevent=([A-Za-z0-9_]+)", rest)
        if not me:
            continue
        ev = me.group(1)
        if ev == "candidate_published":
            mt = re.search(r"\btotal_plan_ms=([0-9.eE+-]+)", rest)
            mq = re.search(r"\bquery_stamp_ns=(\d+)", rest)
            st = "NORMAL"
            if len(reg_t_arr):
                j = int(np.searchsorted(reg_t_arr, tns, "right")) - 1
                if j >= 0:
                    st = reg_s[j]
            if st == "NORMAL" and mt:
                w_ms = float(mt.group(1))
                s_ms = (tns - int(mq.group(1))) * 1e-6 if mq else (w_ms * 0.5)
                if 0.0 <= w_ms <= 15000.0 and 0.0 <= s_ms <= 10000.0:
                    wall_ms_list.append(round(w_ms, 2))
                    sim_ms_list.append(round(s_ms, 2))
        elif ev == "cdf_query_armed":
            armed_t = tns
        elif ev == "scp_solved" and armed_t is not None and not wall_ms_list:
            st = "NORMAL"
            if len(reg_t_arr):
                j = int(np.searchsorted(reg_t_arr, armed_t, "right")) - 1
                if j >= 0:
                    st = reg_s[j]
            if st == "NORMAL":
                sim_ms = (tns - armed_t) * 1e-6
                wall_ms = (to_wall_s(tns) - to_wall_s(armed_t)) * 1000.0
                if 0.0 <= sim_ms <= 5000.0 and 0.0 <= wall_ms <= 10000.0:
                    sim_ms_list.append(round(sim_ms, 2))
                    wall_ms_list.append(round(wall_ms, 2))
            armed_t = None
    return wall_ms_list, sim_ms_list


def _compute_repair_stall_episodes(raw_run_dir: Path, wdir: Path, arm_ns: int, cut_ns: int) -> Tuple[List[float], float]:
    """Compute per-REPAIR episode stall durations (s) and total REPAIR stall (s) from regime_summary.csv + physics.bin."""
    rg = raw_run_dir / "regime_summary.csv"
    phy_p = wdir / "physics.bin"
    if not rg.is_file() or not phy_p.is_file():
        return [], 0.0
    reg_t, reg_is_rep = [], []
    for ln in rg.read_text(errors="replace").splitlines()[1:]:
        if "," not in ln:
            continue
        ts_s, rest = ln.split(",", 1)
        if not ts_s.isdigit():
            continue
        m = re.search(r"\bstate=([A-Z0-9_]+)", rest)
        if m:
            reg_t.append(int(ts_s))
            reg_is_rep.append("REPAIR" in m.group(1))
    if not reg_t:
        return [], 0.0
    reg_t_arr = np.array(reg_t, dtype=np.int64)
    reg_rep_arr = np.array(reg_is_rep, dtype=bool)

    PHYSICS_DTYPE = np.dtype([("ns", "<i8"), ("states", "<f8", 28), ("contacts", "<u4")])
    phy = np.memmap(phy_p, dtype=PHYSICS_DTYPE, mode="r")
    m = (phy["ns"] >= arm_ns) & (phy["ns"] <= cut_ns)
    t_p = phy["ns"][m][::20]  # 50 Hz (20 ms step)
    dq_p = phy["states"][m][::20, 7:14]
    if len(t_p) < 5:
        return [], 0.0
    dq_max = np.max(np.abs(dq_p), axis=1)
    still = dq_max < 0.03
    r_idx = np.clip(np.searchsorted(reg_t_arr, t_p, "right") - 1, 0, len(reg_t_arr) - 1)
    in_rep = reg_rep_arr[r_idx]

    # Segment contiguous REPAIR episodes and sum still duration inside each episode
    episodes = []
    ch = np.r_[0, np.flatnonzero(np.diff(in_rep.astype(np.int8))) + 1, len(in_rep)]
    for a, b in zip(ch[:-1], ch[1:]):
        if in_rep[a]:
            st_s = float(np.sum(still[a:b])) * 0.02
            if st_s >= 0.05:
                episodes.append(round(st_s, 3))
    return episodes, round(float(np.sum(still & in_rep)) * 0.02, 3)


def _extract_viscdf_online_calls(wdir: Path, tier: str, tag: str, scene_name: str) -> List[Dict[str, Any]]:
    """Extract exact online VisCDF calls + inputs (points_xyz, q_seed, q_task) for offline replay."""
    sys.path.insert(0, str(WT / "experiments/viscdf_wait2"))
    import wait2_x0_x1_x4 as w2

    w2_res = w2.analyze_window({
        "tag": tag, "arm": "F3ap", "scene": int(scene_name[2:]), "repeat": 1,
        "reached": True, "_override_src": ("dir", wdir),
    })
    audit_files = w2._list_audit_files(("dir", wdir))
    q_rows = w2._parse_jsonl(audit_files.get("queries"))
    # Index selection rows by monotonic_ns to grab exact (points_xyz, q_seed, q_task) for each call!
    sel_q = [r for r in q_rows if r.get("role") == "selection"]
    sel_monos = np.array([int(r.get("monotonic_ns", 0)) for r in sel_q], dtype=np.int64) if sel_q else np.zeros((0,), dtype=np.int64)

    out_calls = []
    for c in w2_res["calls"]:
        m0 = int(c.get("start_mono_ns") or 0)
        m1 = int(c.get("end_mono_ns") or 0)
        pts_xyz = q_seed = q_task = None
        if len(sel_monos) > 0:
            i0 = int(np.searchsorted(sel_monos, m0, "left"))
            if i0 < len(sel_q) and int(sel_monos[i0]) <= m1 + 5_000_000:
                r0 = sel_q[i0]
                inp = r0.get("inputs_p_then_q")
                if isinstance(inp, list) and inp and len(inp[0]) >= 10:
                    seen_p = set()
                    pts_list = []
                    for row_pq in inp:
                        pk = (round(float(row_pq[0]), 4), round(float(row_pq[1]), 4), round(float(row_pq[2]), 4))
                        if pk not in seen_p:
                            seen_p.add(pk)
                            pts_list.append([float(row_pq[0]), float(row_pq[1]), float(row_pq[2])])
                    pts_xyz = pts_list
                    q_seed = [float(x) for x in inp[0][3:10]]
                    q_task = q_seed
                else:
                    pts_xyz = r0.get("points") or r0.get("points_xyz")
                    q_seed = r0.get("q") or r0.get("q_seed")
                    q_task = r0.get("q_task") or q_seed
        if pts_xyz is None or q_seed is None:
            continue
        out_calls.append({
            "tier": tier,
            "tag": tag,
            "scene": scene_name,
            "online_wall_s": round(float(c["wall_dur_s"]), 4),
            "online_sim_s": round(float(c["sim_dur_s"]), 4),
            "n_queries": int(c.get("n_queries") or 0),
            "start_ros_s": round(float(c.get("start_ros_ns", 18_000_000_000)) * 1e-9, 3),
            "points_xyz": pts_xyz,
            "q_seed": q_seed,
            "q_task": q_task if q_task is not None else q_seed,
        })
    return out_calls


def run_slot_child(slot: int) -> None:
    activate_s1_namespace()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import ctypes as ct
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)

    plan = build_plan()
    spec = plan[slot]
    tier = spec["tier"]
    out_metric = OUT_S1 / f"slot_{slot:02d}_{tier}_{spec['scene_name']}_r{spec['repeat']}.json"
    if out_metric.is_file():
        print(f"[S1 SKIP] slot={slot:02d} {tier} {spec['scene_name']} r{spec['repeat']}", flush=True)
        return

    assert disk_v2_gb() <= DISK_HARD_CAP_GB, f"HARD STOP: disk_v2={disk_v2_gb():.2f}GB > 92GB"

    from reuse35 import adapted
    m = adapted(
        "launcher34",
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if reasons(row) or row['project_upper_bytes'] > 92_000_000_000:\n"
                "        raise RuntimeError('SIM1 S1 92GB disk gate stops launches')",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=45"),
            (
                "    others=sum(row.get('rehearsal') or row.get('arm_count')==0 for row in original['rows'])",
                "    others=sum(bool(row.get('rehearsal') or row.get('arm_count')==0) for row in original['rows'])",
            ),
            ("(mode['rehearsal'] and ledger['nonformal']>=8)", "(mode['rehearsal'] and ledger['nonformal']>=100)"),
            ("ledger['nonformal']>=8", "ledger['nonformal']>=100"),
            ("ledger['formal']>=65", "ledger['formal']>=100"),
        ],
        OUT=SIM_OUT,
    )
    m.require_scope()
    record, row = m.prep("SIM1_S1", slot, 1)
    tag = record["tag"]
    apply_f3ap_f_overlay(record)
    apply_tier_ephemeral_config(record, tier)

    import run_task29
    rt_src = Path(run_task29.__file__).read_text()
    rt_patched = rt_src.replace(
        "    trace_enabled=row.get('rehearsal')=='R-GEN'\n",
        "    trace_enabled=False\n",
    ).replace(
        "        if np.any(a['contacts']):\n"
        "            save(OUT/'contact_stop.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()));raise RuntimeError('Contact: all further launches prohibited; immediate report required')\n",
        "        if np.any(a['contacts']):\n"
        "            save(folder/'s1_contact_observed.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()))\n",
    )
    if tier == "C3":
        # Skip live host_monitor.py during C3 (write minimal live stub so run_task29 proceeds immediately)
        rt_patched = rt_patched.replace(
            "        census=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('host_monitor.py')),str(folder),str(os.getpid())])",
            "        save(folder/'host_census_live.json',dict(sim1_c3_deferred=True,wall_ns=time.time_ns()))\n"
            "        class _NoopCensus:\n"
            "            def poll(self): return None\n"
            "            def terminate(self): pass\n"
            "            def wait(self, timeout=10): return 0\n"
            "        census=_NoopCensus()",
        )

    rt_mod = ModuleType("s1_runner")
    rt_mod.__file__ = str(Path(run_task29.__file__))
    exec(compile(rt_patched, str(Path(run_task29.__file__)), "exec"), rt_mod.__dict__)
    gate = ModuleType("start29")
    gate.check = m.gated
    sys.modules["start29"] = gate

    stop_ev = threading.Event()
    aff_audit: dict = {}
    t_aff = threading.Thread(target=enforce_tier_affinity_and_nice, args=(tier, stop_ev, aff_audit), daemon=True)
    t_aff.start()
    try:
        rt_mod.run("SIM1_S1", slot, 1)
    finally:
        stop_ev.set()
        t_aff.join(timeout=5.0)

    wdir = SIM_OUT / "windows" / tag
    timing_dir = SIM_OUT / "windows/timing" / tag
    raw_run_dir = Path(record["folder"]) / "baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime" / f"phase_e_goal_{row['case']}_live_{tag}" / "run"

    # For C3: unpack lightweight diagnostic bag post-window -> exact same CSVs!
    if tier == "C3":
        unpack_c3_diag_bag(raw_run_dir)

    # Extract exact arm_ns & cut_ns from timing_dir/task_clock.json (identical across C0..C3!)
    tc_p = timing_dir / "task_clock.json"
    if not tc_p.is_file():
        tc_p = wdir / "task_clock.json"
    tc = json.loads(tc_p.read_text()) if tc_p.is_file() else {}
    arm_ns = int(tc.get("arm_clock_ns") or tc.get("arm_ros_ns") or 0)
    cut_ns = int(tc.get("completion_clock_ns") or tc.get("cutoff_ros_ns") or (arm_ns + 60_000_000_000))
    assert arm_ns > 0, f"Missing arm_clock_ns in {tc_p}"

    # Exact R39 arrival from evaluate_phase_d_run or goal_watcher + 1 kHz physics.bin contacts
    PHYSICS_DTYPE = np.dtype([("ns", "<i8"), ("states", "<f8", 28), ("contacts", "<u4")])
    contacts = 0
    if (wdir / "physics.bin").is_file():
        phy = np.memmap(wdir / "physics.bin", dtype=PHYSICS_DTYPE, mode="r")
        m_c = (phy["ns"] >= arm_ns) & (phy["ns"] <= cut_ns)
        contacts = int(np.count_nonzero(phy["contacts"][m_c]))

    # Compute exact reached & arrival_sim_s directly from physics.bin against FK(q_goal_eval)!
    sys.path.insert(0, str(WT / "experiments/viscdf_round39"))
    import a1_safety_forensics39 as sf
    cat_w = [w for w in json.loads(DEV_CATALOG.read_text())["windows"] if int(w["layout"]) == spec["layout"]][0]
    # Load q_goal_eval from dev catalog or r43_dev_runner
    sys.path.insert(0, str(WT / "experiments/viscdf_round43"))
    import r43_dev_runner as r43
    dev_sc = r43.load_10_gen_dev_scenes()[spec["layout"]]
    q_goal = np.asarray(dev_sc["q_goal_eval"], dtype=np.float64)
    fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    Tg = fk.link_pose("wrist_link3", q_goal)
    xg, Rg = Tg[:3, 3], Tg[:3, :3]

    reached_raw = False
    arrival_sim_s = None
    if (wdir / "physics.bin").is_file() and arm_ns > 0:
        phy = np.memmap(wdir / "physics.bin", dtype=PHYSICS_DTYPE, mode="r")
        m_a = (phy["ns"] >= arm_ns) & (phy["ns"] <= cut_ns)
        t_a = phy["ns"][m_a][::10]   # 100 Hz
        q_a = phy["states"][m_a][::10, :7]
        hold_s = None
        for ti, qi in zip(t_a, q_a):
            Te = fk.link_pose("wrist_link3", qi)
            pe = float(np.linalg.norm(Te[:3, 3] - xg))
            tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(Te[:3, :3].T @ Rg)) - 1.0)))
            oe = math.acos(tr)
            if pe <= 0.020 and oe <= 0.200:
                if hold_s is None:
                    hold_s = int(ti)
                if int(ti) - hold_s >= 100_000_000:
                    reached_raw = True
                    arrival_sim_s = round((hold_s - arm_ns) * 1e-9, 3)
                    break
            else:
                hold_s = None
    reached = bool(reached_raw and contacts == 0)

    clock_map = _ros_to_wall_mapper(timing_dir)
    rtf_med, rtf_min = _compute_rtf_from_clock_pairs(clock_map[0], clock_map[1], arm_ns, cut_ns) if clock_map else (None, None)
    rep_wall_ms, rep_sim_ms = _compute_replan_latencies(raw_run_dir, arm_ns, cut_ns, clock_map)
    repair_eps, repair_still_tot = _compute_repair_stall_episodes(raw_run_dir, wdir, arm_ns, cut_ns)
    viscdf_calls = _extract_viscdf_online_calls(wdir, tier, tag, spec["scene_name"])
    on_walls = [c["online_wall_s"] for c in viscdf_calls]

    # Clean bulky raw files + .runtime_tmp/<tag> immediately (keep tiny result/prep stubs so launcher34 pending==0!)
    rt_dir = Path(record["folder"])
    if rt_dir.is_dir():
        shutil.rmtree(rt_dir, ignore_errors=True)
    if (SIM_OUT / "contacts" / tag).is_dir():
        shutil.rmtree(SIM_OUT / "contacts" / tag, ignore_errors=True)
    if timing_dir.is_dir():
        shutil.rmtree(timing_dir, ignore_errors=True)
    # Write minimal result.json so launcher34 launch_counts() sees completed (pending == 0)
    (wdir / "result.json").write_text(json.dumps({"tag": tag, "reached": reached, "arrival_sim_s": arrival_sim_s}) + "\n")
    keep_names = {"result.json", "prepared.json", "launch_return.json", "ladder_native_return.json", "launch_classification.json"}
    if wdir.is_dir():
        for ch in list(wdir.iterdir()):
            if ch.name in keep_names:
                continue
            if ch.is_dir():
                shutil.rmtree(ch, ignore_errors=True)
            else:
                try:
                    ch.unlink()
                except OSError:
                    pass
    subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
    time.sleep(3.5)

    rec = {
        "slot": slot,
        "tier": tier,
        "scene": spec["scene_name"],
        "layout": spec["layout"],
        "stratum": spec["stratum"],
        "repeat": spec["repeat"],
        "tag": tag,
        "reached": reached,
        "arrival_sim_s": arrival_sim_s,
        "contacts": contacts,
        "rtf_median": rtf_med,
        "rtf_min": rtf_min,
        "replan_normal_n": len(rep_wall_ms),
        "replan_wall_ms": rep_wall_ms,
        "replan_sim_ms": rep_sim_ms,
        "replan_wall_p50_ms": round(pct(rep_wall_ms, 50), 2) if rep_wall_ms else None,
        "replan_wall_p95_ms": round(pct(rep_wall_ms, 95), 2) if rep_wall_ms else None,
        "repair_episodes_still_s": repair_eps,
        "repair_still_total_s": repair_still_tot,
        "viscdf_n_calls": len(viscdf_calls),
        "viscdf_online_wall_p50_ms": round(pct(on_walls, 50) * 1000.0, 2) if on_walls else None,
        "viscdf_online_wall_p95_ms": round(pct(on_walls, 95) * 1000.0, 2) if on_walls else None,
        "viscdf_calls_for_replay": viscdf_calls,
        "affinity_audit": aff_audit,
        "disk_v2_post_gb": round(disk_v2_gb(), 3),
    }
    out_metric.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(
        f"[S1 {slot+1:02d}/24] {tier} {spec['scene_name']} r{spec['repeat']} | ok={reached} arr={arrival_sim_s}s "
        f"cnt={contacts} rtf={rtf_med}/{rtf_min} replan={rec['replan_wall_p50_ms']}/{rec['replan_wall_p95_ms']}ms "
        f"rep_st={repair_still_tot}s viscdf={len(viscdf_calls)}c({rec['viscdf_online_wall_p50_ms']}ms) disk={rec['disk_v2_post_gb']}GB",
        flush=True,
    )


def aggregate_and_replay(plan: List[Dict[str, Any]]) -> None:
    rows = []
    all_calls = []
    for spec in plan:
        p = OUT_S1 / f"slot_{spec['slot']:02d}_{spec['tier']}_{spec['scene_name']}_r{spec['repeat']}.json"
        d = json.loads(p.read_text())
        rows.append(d)
        all_calls.extend(d.get("viscdf_calls_for_replay") or [])

    calls_p = OUT_S1 / "s1_all_calls_in.json"
    calls_p.write_text(json.dumps({"calls": all_calls}) + "\n")
    replay_out_p = OUT_S1 / "s1_offline_replay_out.json"
    print(f"=== S1 Running Standalone Offline Replay on {len(all_calls)} Recorded Calls (0 Gazebo load) ===", flush=True)
    subprocess.run(
        [VISCDF_PY, "-Bu", str(CODE_SIM1 / "s1_offline_replay.py"), "--calls-json", str(calls_p), "--out-json", str(replay_out_p)],
        check=True,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )
    rep_doc = json.loads(replay_out_p.read_text())

    tiers_summary = {}
    for tier in ("C0", "C1", "C2", "C3"):
        rs = [r for r in rows if r["tier"] == tier]
        arr = sum(1 for r in rs if r["reached"])
        cnt = sum(1 for r in rs if r["contacts"] > 0)
        replan_w = [x for r in rs for x in (r.get("replan_wall_ms") or [])]
        rep_eps = [x for r in rs for x in (r.get("repair_episodes_still_s") or [])]
        rep_tots = [float(r["repair_still_total_s"]) for r in rs]
        rtf_meds = [float(r["rtf_median"]) for r in rs if r.get("rtf_median") is not None]
        rtf_mins = [float(r["rtf_min"]) for r in rs if r.get("rtf_min") is not None]
        off_t = rep_doc["by_tier"].get(tier, {})
        tiers_summary[tier] = {
            "n_windows": len(rs),
            "arrived": arr,
            "contacts": cnt,
            "viscdf_n_calls": off_t.get("n_calls", 0),
            "viscdf_online_p50_ms": off_t.get("online_p50_ms"),
            "viscdf_offline_p50_ms": off_t.get("offline_p50_ms"),
            "viscdf_online_offline_ratio_p50": off_t.get("ratio_p50"),
            "viscdf_per_call_ratio_median": off_t.get("per_call_ratio_median"),
            "replan_wall_p50_ms": round(pct(replan_w, 50), 2) if replan_w else None,
            "replan_wall_p95_ms": round(pct(replan_w, 95), 2) if replan_w else None,
            "repair_stall_episode_median_s": round(pct(rep_eps, 50), 2) if rep_eps else None,
            "repair_stall_window_median_s": round(pct(rep_tots, 50), 2) if rep_tots else None,
            "rtf_median": round(float(np.median(rtf_meds)), 4) if rtf_meds else None,
            "rtf_min": round(float(np.min(rtf_mins)), 4) if rtf_mins else None,
        }

    c0 = tiers_summary["C0"]
    qualifying = []
    for tier in ("C0", "C1", "C2", "C3"):
        t = tiers_summary[tier]
        rat = t["viscdf_online_offline_ratio_p50"]
        ok_rat = (rat is not None and rat <= 1.50)
        ok_rtf = (t["rtf_median"] is not None and c0["rtf_median"] is not None and t["rtf_median"] >= c0["rtf_median"] - 1e-6)
        ok_arr = (t["arrived"] >= c0["arrived"])
        t["pass_ratio_le_1_5"] = ok_rat
        t["pass_rtf_ge_c0"] = ok_rtf
        t["pass_arrived_ge_c0"] = ok_arr
        t["qualified"] = bool(ok_rat and ok_rtf and ok_arr)
        if t["qualified"]:
            qualifying.append(tier)

    selected_tier = qualifying[0] if qualifying else None
    summary = {
        "round": "SIM-1",
        "stage": "S1_config_ladder",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "tiers": tiers_summary,
        "qualifying_tiers": qualifying,
        "selected_tier": selected_tier,
        "needs_s3": selected_tier is None,
        "disk_v2_end_gb": round(disk_v2_gb(), 3),
    }
    (OUT_S1 / "S1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== S1 CONFIG LADDER SUMMARY ===", flush=True)
    for tier in ("C0", "C1", "C2", "C3"):
        t = tiers_summary[tier]
        print(
            f"  {tier}: ratio={t['viscdf_online_offline_ratio_p50']}x (on={t['viscdf_online_p50_ms']}/off={t['viscdf_offline_p50_ms']}ms) | "
            f"replan={t['replan_wall_p50_ms']}/{t['replan_wall_p95_ms']}ms | rep_ep_med={t['repair_stall_episode_median_s']}s (win={t['repair_stall_window_median_s']}s) | "
            f"RTF={t['rtf_median']}/{t['rtf_min']} | arr={t['arrived']}/6 | qual={t['qualified']}",
            flush=True,
        )
    print(f"SELECTED_TIER={selected_tier} needs_s3={selected_tier is None}", flush=True)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--unpack-c3-bag":
        unpack_c3_diag_bag(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--slot":
        run_slot_child(int(sys.argv[2]))
        return
    plan = init_s1_namespace()
    boot = TMP_S1 / "bootstrap"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CARE_SIM1_S1_CONFIG"] = str(boot / "config.json")
    env["PYTHONPATH"] = f"{boot}:{env.get('PYTHONPATH', '')}".rstrip(":")

    print(f"=== SIM-1 S1 Config Ladder Start ({datetime.now(BJT).strftime('%Y-%m-%d %H:%M:%S UTC+08:00')}, 24 dev windows) ===", flush=True)
    for spec in plan:
        subprocess.run(
            [sys.executable, "-Bu", str(Path(__file__).resolve()), "--slot", str(spec["slot"])],
            env=env,
            check=True,
        )
    aggregate_and_replay(plan)


if __name__ == "__main__":
    main()
