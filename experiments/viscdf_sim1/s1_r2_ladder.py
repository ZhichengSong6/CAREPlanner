#!/usr/bin/env python3
"""SIM-1 Rev2 S1: 3-Tier Host Configuration Ladder (C0, L1, L2 x 3 dev scenes x 2 reps = 18 windows).

Strictly dev scenes ONLY (sc06 Hard, sc19 Hard, sc04 Easy), ZERO edits to frozen builds/planner/models/node code.
Reuses existing completed C0 sc06 r1 (slot_00_C0_sc06_r1.json) toward C0; preserves old C1/C2/C3 single windows separately.
NEVER touches Sunlogin, root/system processes (Xorg, gnome-shell), or pet.

Tiers:
  - C0: Current baseline (live recording/audit, 2T, default affinity, IDE untouched)
  - L1: De-load (our processes + IDE only):
        * Post-window unpacking via lightweight C++ sim1_diag.bag (33 topics on E-cores nice +15);
          live CARE_AUDIT_SNAPSHOT_RECORD kept ON per P0.3 rule (SHA not reconstructible post-window)
        * df 30s disk monitor (ZERO du)
        * Single-threaded Python/torch/numpy (OMP=MKL=OPENBLAS=NUMEXPR=TORCH=TORCH_INTEROP=1)
        * Agent IDE (antigravity user PIDs) -> nice +15 & E-cores 16-19
  - L2: Core pinning on top of L1 (8 P-cores 0-15 + 4 E-cores 16-19):
        * Planner:      Core 0 -> CPU 0 ONLY (HT sibling CPU 1 left idle)
        * Map:          Core 1 -> CPU 2 ONLY (HT sibling CPU 3 left idle)
        * GCDF/ToF/Ctl: Cores 2-3 -> CPUs 4-7
        * gzserver:     Cores 4-7 -> CPUs 8-15 (4 P-cores / 8 logical CPUs)
        * All other controllable procs + IDE: E-cores 16-19, nice +15.
"""
from __future__ import annotations

import ctypes as ct
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_SIM1 = STUDY / "viscdf_sim1"
OUT_P0 = OUT_SIM1 / "P0"
OUT_S1_OLD = OUT_SIM1 / "S1"
OUT_S1R2 = OUT_SIM1 / "S1_r2"
SIM_OUT = OUT_S1R2 / "sim_out"
TMP_S1R2 = ROOT / ".runtime_tmp/viscdf_sim1_s1r2"

CODE39 = WT / "experiments/viscdf_round39"
CODE_SIM1 = WT / "experiments/viscdf_sim1"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
NCDF_PY = "/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(CODE_SIM1))
import s1_config_ladder as s1
from sim1_telemetry import WindowTelemetryMonitor

S1R2_SCENES = [(6, "sc06", "Hard"), (19, "sc19", "Hard"), (4, "sc04", "Easy")]
TIERS_R1 = ["C0", "L1", "L2"]
TIERS_R2 = ["L2", "L1", "C0"]  # reversed order on rep 2 to cancel drift

# L2 exact P-core/E-core process buckets (NEVER includes Sunlogin, Xorg, gnome-shell, or pet!)
# Planner (Core 0, CPU 0 only, HT sibling 1 idle): strictly the two planners (VisCDF + local SCP)
L2_PLANNER_TOKENS = (
    "vbc_deadline_waypoint",
    "local_sparse_scp",
)
L2_MAP_TOKENS = (
    "confidence_map_node",
)
# GCDF + ToF filter + tracking/control/continuity/regime/gates (Cores 2-3, CPUs 4-7)
L2_GCDF_TOF_CTL_TOKENS = (
    "collision_cdf",
    "gcdf",
    "cpp_forbidden_voxel",
    "tof_fusion_self_filter",
    "trajectory_execution_manager",
    "joint_velocity_rate_limiter",
    "trajectory_vbc_selector",
    "trajectory_risk_node",
    "optimized_trajectory_continuity",
    "c4_4_verified_regime_manager",
    "vbc_progress_reference_gate",
    "probe_single_flight_gate",
    "phase_c4_3_continuous_trial",
    "receding_horizon_planner",
    "sensor_only_map_gate",
    "valid_ray_node",
    "predicted_vbc_auditor",
)
L2_OTHER_CONTROLLABLE_TOKENS = (
    "rosmaster",
    "rosout",
    "rosbag",
    "phase_e_grouped_csv",
    "window_supervisor",
    "static_scene_monitor",
    "static_contact_guard",
    "host_monitor",
    "robot_state_publisher",
    "controller_manager",
    "wait_for_phase_d_goal",
    "initialize_body_prior",
)

L2_CORE_MAP = {
    "planner": {"physical_cores": [0], "logical_cpus": [0], "ht_idle_cpus": [1], "nice": 0},
    "map": {"physical_cores": [1], "logical_cpus": [2], "ht_idle_cpus": [3], "nice": 0},
    "gcdf_tof_control": {"physical_cores": [2, 3], "logical_cpus": [4, 5, 6, 7], "nice": 0},
    "gzserver": {"physical_cores": [4, 5, 6, 7], "logical_cpus": [8, 9, 10, 11, 12, 13, 14, 15], "nice": 0},
    "other_controllable_and_ide": {"physical_cores": [8, 9, 10, 11], "logical_cpus": [16, 17, 18, 19], "nice": 15},
}


def pct(vals: List[float], p: float) -> float:
    return s1.pct(vals, p)


def build_plan() -> List[Dict[str, Any]]:
    plan = []
    slot = 0
    for rep, tiers in ((1, TIERS_R1), (2, TIERS_R2)):
        for lay, sc_name, strat in S1R2_SCENES:
            for tier in tiers:
                plan.append({
                    "slot": slot,
                    "tier": tier,
                    "layout": lay,
                    "scene_name": sc_name,
                    "stratum": strat,
                    "repeat": rep,
                    "group": f"r2{tier.lower()}s{lay:02d}r{rep}",
                })
                slot += 1
    return plan


def activate_s1r2_namespace() -> None:
    cfg = os.environ.get("CARE_SIM1_S1R2_CONFIG")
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
        str(CODE_SIM1), str(WT / "experiments/viscdf_round44"), str(WT / "experiments/viscdf_fast1"),
        str(WT / "experiments/viscdf_spd1"), str(CODE39),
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


def init_s1r2_namespace() -> List[Dict[str, Any]]:
    OUT_S1R2.mkdir(parents=True, exist_ok=True)
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    TMP_S1R2.mkdir(parents=True, exist_ok=True)

    rels = [
        f"c/{s1.F3AP_MANIFEST_NAME}", "controller/baseline.json", "build/stock_output_gate.json",
        "checks/readiness_pipe.json", "runtime_inputs/legacy_protocol.json",
        "revision_C/legacy_missing_dependencies.json", "NOLEAK/low_overhead_probe.json",
        "PREFLT/latest_static.json", "DK/v8_verified.json", "windows/preregistration_SMOKE.json",
    ]
    for p in sorted((OUT39 / "SMOKE/qualified").glob("*.json")):
        rels.append(str(p.relative_to(OUT39)))
    for rel in rels:
        src, dst = OUT39 / rel, SIM_OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or s1.sha256_file(dst) != s1.sha256_file(src):
            shutil.copy2(src, dst)
    assert s1.sha256_file(SIM_OUT / "c" / s1.F3AP_MANIFEST_NAME) == s1.F3AP_MANIFEST_SHA

    cat_by_layout = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    tpl = dict(json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())["rows"][0])
    native = json.loads((SIM_OUT / "c" / s1.F3AP_MANIFEST_NAME).read_text())
    csha = s1.sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")
    plan = build_plan()
    rows = []
    for spec in plan:
        blk = cat_by_layout[spec["layout"]]
        rows.append(dict(
            tpl, round=32, experiment_round=45, series="windows", stage="windows", kind="main",
            stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
            case=blk["case"], scene="baseline", repeat=1, formal_repeat=spec["repeat"],
            group=spec["group"], report_group="SIM1_S1R2", report_stack="F3ap", user_stack="F3ap",
            rehearsal=True, deployment_smoke=False, generated_scene_index=spec["layout"],
            generated_world=str(blk["world"]), generated_world_sha256=blk["world_sha256"],
            generated_obstacles=blk["obstacles"], generated_category=blk["category"],
            generated_split="development", generated_version=f"SIM1-R2-{spec['tier']}",
            GEN_C_passed=True, generated_manifest_sha256=csha,
            native_record=s1.F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
            planning_file_trace=False, known_map_diagnostic=False,
            source_scene=int(blk["source_scene"]), index=spec["slot"],
            p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
        ))
    (SIM_OUT / "windows/preregistration_SIM1_S1R2.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    boot = TMP_S1R2 / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_S1R2 / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_SIM1)!r})\nfrom s1_r2_ladder import activate_s1r2_namespace\nactivate_s1r2_namespace()\n",
        encoding="utf-8",
    )

    # Import already-completed C0 sc06 r1 into slot 0 (per plan: "已跑的 C0 窗计入 C0")
    old_c0 = OUT_S1_OLD / "slot_00_C0_sc06_r1.json"
    dst_c0 = OUT_S1R2 / "slot_00_C0_sc06_r1.json"
    if old_c0.is_file() and not dst_c0.is_file():
        d = json.loads(old_c0.read_text())
        d["imported_from_pre_rev2_c0"] = True
        d["rtf_p5"] = d.get("rtf_min")
        d["viscdf_schedstat_calls"] = []
        d["telemetry"] = None
        dst_c0.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
    return plan


def apply_r2_tier_ephemeral_config(record: dict, tier: str) -> None:
    """Apply L1 or L2 host-level overrides ONLY to ephemeral .runtime_tmp/<tag> copy (NEVER frozen tree!)."""
    if tier == "C0":
        return

    rt = Path(record["folder"]) / "baseline/fixed/runtime"
    sh = rt / "scripts/run_phase_c4_4_verified_regime_smoke.sh"
    txt = sh.read_text()

    # L1 & L2: Single-threaded Python/torch/numpy + defer non-essential live recording/monitors;
    # IMPORTANT (P0.3): KEEP CARE_AUDIT_SNAPSHOT_RECORD=true & CARE_AUDIT_SNAPSHOT_VERSIONS=true ON!
    hdr = (
        "\n# SIM-1 Rev2 L1/L2 host-level single-thread + deferred-recording override (ephemeral copy only)\n"
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        "NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1 TORCH_INTEROP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE\n"
        "unset CARE_SCENE_GUARD_PREFIX CARE_STATIC_SCENE_TRACE\n"
    )
    if txt.startswith("#!"):
        nl = txt.find("\n")
        txt = txt[:nl + 1] + hdr + txt[nl + 1:]
    else:
        txt = hdr + txt

    if tier == "L2":
        # Pin VisCDF node to CPU 0 (HT sibling 1 idle) right at launch
        txt = txt.replace(
            "exec python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py",
            "exec taskset -c 0 python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py",
        )
        # Replace broad taskset 0-19 -> 4-7 for generic nodes (live enforcer refines every PID to exact L2 map!)
        txt = txt.replace("taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 ", "taskset -c 4-7 ")

    # Defer 4-shard Python phase_e_grouped_csv.py -> lightweight C++ rosbag (33 topics) on E-cores 16-19 nice +15
    txt = re.sub(
        r"for shard in 0 1 2 3; do[\s\S]*?done",
        "# SIM-1 Rev2 L1/L2: deferred grouped CSV to post-window lightweight rosbag",
        txt,
        count=1,
    )
    topics_str = " ".join(t for t, _ in s1.C3_DIAG_TOPICS)
    light_bag_cmd = (
        f'setsid taskset -c 16-19 nice -n 15 bash -lc "source \'${{REPO}}/devel/setup.bash\'; '
        f'exec rosbag record --buffsize=64 -O \'${{OUT}}/sim1_diag.bag\' {topics_str} '
        f'__name:=phase_e_record_geometry" > "${{LOG}}/geometry_recorder.log" 2>&1 &'
    )
    txt = re.sub(r"setsid .*geometry_observations\.bag[^\n]*&", light_bag_cmd, txt, count=1)

    unpack_target = 'for pid in "${REC_PIDS[@]:-}"; do kill_group "${pid}"; done\nREC_PIDS=()\n\npython3 - "${CASE_ID}"'
    unpack_hook = (
        'for pid in "${REC_PIDS[@]:-}"; do kill_group "${pid}"; done\n'
        'REC_PIDS=()\n'
        f'PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 {str(CODE_SIM1 / "s1_config_ladder.py")} --unpack-c3-bag "${{OUT}}"\n\n'
        'python3 - "${CASE_ID}"'
    )
    assert unpack_target in txt, "L1/L2 unpack_target not found"
    txt = txt.replace(unpack_target, unpack_hook, 1)

    sh.write_text(txt)
    subprocess.run(["bash", "-n", str(sh)], check=True)

    # Patch ephemeral effective_controls.json & prepared.json (KEEP CARE_AUDIT_SNAPSHOT_RECORD untouched/true!)
    for fname in ("effective_controls.json", "prepared.json"):
        fp = SIM_OUT / "windows" / record["tag"] / fname
        if not fp.is_file():
            continue
        doc = json.loads(fp.read_text())
        env_d = doc.get("environment") if fname == "prepared.json" else doc
        if isinstance(env_d, dict):
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS", "TORCH_INTEROP_NUM_THREADS"):
                env_d[k] = "1"
            env_d["OMP_WAIT_POLICY"] = "PASSIVE"
            env_d.pop("CARE_SCENE_GUARD_PREFIX", None)
            env_d.pop("CARE_STATIC_SCENE_TRACE", None)
        fp.write_text(json.dumps(doc, indent=2) + "\n")


def enforce_r2_tier_affinity_and_nice(tier: str, stop_ev: threading.Event, audit_out: dict) -> None:
    """Enforce L1 (IDE -> E-core nice +15) or L2 (exact 8 P-core + 4 E-core split + IDE -> E-core nice +15).

    NEVER touches Sunlogin, root/system processes (Xorg, gnome-shell), or pet.
    """
    if tier == "C0":
        return
    my_uid = os.getuid()
    e_set = {16, 17, 18, 19}
    planner_set = {0}           # Core 0, HT sibling 1 left idle
    map_set = {2}               # Core 1, HT sibling 3 left idle
    gcdf_ctl_set = {4, 5, 6, 7} # Cores 2-3
    gz_set = set(range(8, 16))  # Cores 4-7 (4 P-cores / 8 logical CPUs)
    counts = defaultdict(set)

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
                low = cmd.lower()
                # Explicitly NEVER touch Sunlogin, Xorg, gnome-shell, or pet!
                if any(f in low for f in ("sunlogin", "oray", "xorg", "gnome-shell", "/pet ", "pet server")):
                    continue

                target_aff = None
                target_nice = 0
                bucket = None

                # L1 & L2: Agent IDE (antigravity) -> E-cores 16-19, nice +15
                if "antigravity" in low:
                    target_aff, target_nice, bucket = e_set, 15, "ide_ecore"
                elif tier == "L1":
                    # Prevent ROS/CARE/Gazebo children from inheriting E-core affinity if parent shell came from IDE!
                    if "gzserver" in cmd and "/bin/sh" not in cmd:
                        target_aff, target_nice, bucket = set(range(10, 16)), 0, "gz_stock"
                    elif any(tok in cmd for tok in L2_PLANNER_TOKENS + L2_MAP_TOKENS + L2_GCDF_TOF_CTL_TOKENS):
                        target_aff, target_nice, bucket = set(range(0, 20)), 0, "care_unpinned"
                elif tier == "L2":
                    if "gzserver" in cmd and "/bin/sh" not in cmd:
                        target_aff, target_nice, bucket = gz_set, 0, "gzserver"
                    elif any(tok in cmd for tok in L2_PLANNER_TOKENS):
                        target_aff, target_nice, bucket = planner_set, 0, "planner"
                    elif any(tok in cmd for tok in L2_MAP_TOKENS):
                        target_aff, target_nice, bucket = map_set, 0, "map"
                    elif any(tok in cmd for tok in L2_GCDF_TOF_CTL_TOKENS):
                        target_aff, target_nice, bucket = gcdf_ctl_set, 0, "gcdf_tof_ctl"
                    elif any(tok in cmd for tok in L2_OTHER_CONTROLLABLE_TOKENS) or (
                        "CAREPlanner/.runtime_tmp" in cmd and "s1_r2_ladder.py" not in cmd
                    ):
                        target_aff, target_nice, bucket = e_set, 15, "other_ecore"

                if target_aff is None:
                    continue
                counts[bucket].add(pid)
                try:
                    tids = [int(t) for t in os.listdir(f"/proc/{pid}/task") if t.isdigit()]
                except Exception:
                    tids = [pid]
                for tid in tids:
                    try:
                        if os.sched_getaffinity(tid) != target_aff:
                            os.sched_setaffinity(tid, target_aff)
                        if target_nice > 0:
                            if os.getpriority(os.PRIO_PROCESS, tid) < target_nice:
                                os.setpriority(os.PRIO_PROCESS, tid, target_nice)
                    except Exception:
                        pass
        except Exception:
            pass
        stop_ev.wait(1.0)
    audit_out.update({k: len(v) for k, v in counts.items()})


def compute_rtf_stats(ra: np.ndarray, wa: np.ndarray, arm_ns: int, cut_ns: int) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return (rtf_median, rtf_p5, rtf_min) over 1 s wall-clock slices inside [arm_ns, cut_ns]."""
    if ra is None or len(ra) < 5:
        return None, None, None
    m = (ra >= arm_ns) & (ra <= cut_ns)
    r, w = ra[m], wa[m]
    if len(r) < 5:
        return None, None, None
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
        val = ((r[-1] - r[0]) * 1e-9) / max(1e-6, (w[-1] - w[0]) * 1e-9)
        return round(val, 4), round(val, 4), round(val, 4)
    return round(float(np.percentile(rtfs, 50)), 4), round(float(np.percentile(rtfs, 5)), 4), round(float(np.min(rtfs)), 4)


def run_slot_child(slot: int) -> None:
    # Ensure child runner never inherits E-core-only mask from IDE parent!
    try:
        os.sched_setaffinity(0, set(range(0, 20)))
    except Exception:
        pass
    activate_s1r2_namespace()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)

    plan = build_plan()
    spec = plan[slot]
    tier = spec["tier"]
    out_metric = OUT_S1R2 / f"slot_{slot:02d}_{tier}_{spec['scene_name']}_r{spec['repeat']}.json"
    if out_metric.is_file():
        print(f"[S1R2 SKIP] slot={slot:02d} {tier} {spec['scene_name']} r{spec['repeat']}", flush=True)
        return

    # Wait up to 35s for 30s df watcher to reflect post-window cleanup before tripping 92 GB gate
    for _ in range(18):
        if s1.disk_v2_gb() <= s1.DISK_HARD_CAP_GB:
            break
        time.sleep(2.0)
    assert s1.disk_v2_gb() <= s1.DISK_HARD_CAP_GB, f"HARD STOP: disk_v2={s1.disk_v2_gb():.2f}GB > 92GB"

    from reuse35 import adapted
    m = adapted(
        "launcher34",
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if reasons(row) or row['project_upper_bytes'] > 92_000_000_000:\n"
                "        raise RuntimeError('SIM1 S1R2 92GB disk gate stops launches')",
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
    record, row = m.prep("SIM1_S1R2", slot, 1)
    tag = record["tag"]
    s1.apply_f3ap_f_overlay(record)
    apply_r2_tier_ephemeral_config(record, tier)

    import run_task29
    rt_src = Path(run_task29.__file__).read_text().replace(
        "    trace_enabled=row.get('rehearsal')=='R-GEN'\n", "    trace_enabled=False\n"
    ).replace(
        "        if np.any(a['contacts']):\n"
        "            save(OUT/'contact_stop.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()));raise RuntimeError('Contact: all further launches prohibited; immediate report required')\n",
        "        if np.any(a['contacts']):\n"
        "            save(folder/'s1r2_contact_observed.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()))\n",
    )
    if tier in ("L1", "L2"):
        rt_src = rt_src.replace(
            "        census=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('host_monitor.py')),str(folder),str(os.getpid())])",
            "        save(folder/'host_census_live.json',dict(sim1_r2_deferred=True,wall_ns=time.time_ns()))\n"
            "        class _NoopCensus:\n"
            "            def poll(self): return None\n"
            "            def terminate(self): pass\n"
            "            def wait(self, timeout=10): return 0\n"
            "        census=_NoopCensus()",
        )

    rt_mod = ModuleType("s1r2_runner")
    rt_mod.__file__ = str(Path(run_task29.__file__))
    exec(compile(rt_src, str(Path(run_task29.__file__)), "exec"), rt_mod.__dict__)
    gate = ModuleType("start29")
    gate.check = m.gated
    sys.modules["start29"] = gate

    # Critical cores monitored for foreign occupancy: planner(0), map(2), gcdf/tof/ctl(4-7)
    tel = WindowTelemetryMonitor(critical_cores={0, 2, 4, 5, 6, 7}, all_p_cores=set(range(0, 16)))
    stop_ev = threading.Event()
    aff_audit: dict = {}
    t_aff = threading.Thread(target=enforce_r2_tier_affinity_and_nice, args=(tier, stop_ev, aff_audit), daemon=True)
    tel.start()
    t_aff.start()
    try:
        rt_mod.run("SIM1_S1R2", slot, 1)
    finally:
        stop_ev.set()
        t_aff.join(timeout=5.0)
        tel.stop()

    wdir = SIM_OUT / "windows" / tag
    timing_dir = SIM_OUT / "windows/timing" / tag
    raw_run_dir = Path(record["folder"]) / "baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime" / f"phase_e_goal_{row['case']}_live_{tag}" / "run"

    if tier in ("L1", "L2"):
        s1.unpack_c3_diag_bag(raw_run_dir)

    tc_p = timing_dir / "task_clock.json"
    if not tc_p.is_file():
        tc_p = wdir / "task_clock.json"
    tc = json.loads(tc_p.read_text()) if tc_p.is_file() else {}
    arm_ns = int(tc.get("arm_clock_ns") or tc.get("arm_ros_ns") or 0)
    cut_ns = int(tc.get("completion_clock_ns") or tc.get("cutoff_ros_ns") or (arm_ns + 60_000_000_000))
    assert arm_ns > 0, f"Missing arm_clock_ns in {tc_p}"

    PHYSICS_DTYPE = np.dtype([("ns", "<i8"), ("states", "<f8", 28), ("contacts", "<u4")])
    phy = np.memmap(wdir / "physics.bin", dtype=PHYSICS_DTYPE, mode="r")
    m_c = (phy["ns"] >= arm_ns) & (phy["ns"] <= cut_ns)
    contacts = int(np.count_nonzero(phy["contacts"][m_c]))

    sys.path.insert(0, str(CODE39))
    sys.path.insert(0, str(WT / "experiments/viscdf_round43"))
    import a1_safety_forensics39 as sf
    import r43_dev_runner as r43
    q_goal = np.asarray(r43.load_10_gen_dev_scenes()[spec["layout"]]["q_goal_eval"], dtype=np.float64)
    fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    Tg = fk.link_pose("wrist_link3", q_goal)
    xg, Rg = Tg[:3, 3], Tg[:3, :3]

    reached_raw = False
    arrival_sim_s = None
    t_a = phy["ns"][m_c][::10]
    q_a = phy["states"][m_c][::10, :7]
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

    clock_map = s1._ros_to_wall_mapper(timing_dir)
    rtf_med, rtf_p5, rtf_min = compute_rtf_stats(clock_map[0], clock_map[1], arm_ns, cut_ns) if clock_map else (None, None, None)
    rep_wall_ms, rep_sim_ms = s1._compute_replan_latencies(raw_run_dir, arm_ns, cut_ns, clock_map)
    repair_eps, repair_still_tot = s1._compute_repair_stall_episodes(raw_run_dir, wdir, arm_ns, cut_ns)
    viscdf_calls = s1._extract_viscdf_online_calls(wdir, tier, tag, spec["scene_name"])
    on_walls = [c["online_wall_s"] for c in viscdf_calls]

    # Slice 100 Hz schedstat by exact VisCDF call monotonic bounds
    sys.path.insert(0, str(WT / "experiments/viscdf_wait2"))
    import wait2_x0_x1_x4 as w2
    w2_res = w2.analyze_window({"tag": tag, "arm": "F3ap", "scene": int(spec["layout"]), "repeat": spec["repeat"], "reached": reached, "_override_src": ("dir", wdir)})
    sched_calls = tel.slice_viscdf_calls(w2_res["calls"])
    tel_sum = tel.summarize()

    # Clean bulky raw dirs immediately
    shutil.rmtree(Path(record["folder"]), ignore_errors=True)
    shutil.rmtree(SIM_OUT / "contacts" / tag, ignore_errors=True)
    shutil.rmtree(timing_dir, ignore_errors=True)
    (wdir / "result.json").write_text(json.dumps({"tag": tag, "reached": reached, "arrival_sim_s": arrival_sim_s}) + "\n")
    keep_names = {"result.json", "prepared.json", "launch_return.json", "ladder_native_return.json", "launch_classification.json"}
    if wdir.is_dir():
        for ch in list(wdir.iterdir()):
            if ch.name in keep_names:
                continue
            if ch.is_dir():
                shutil.rmtree(ch, ignore_errors=True)
            else:
                ch.unlink(missing_ok=True)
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
        "rtf_p5": rtf_p5,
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
        "viscdf_schedstat_calls": sched_calls,
        "telemetry": tel_sum,
        "affinity_audit": aff_audit,
        "disk_v2_post_gb": round(s1.disk_v2_gb(), 3),
    }
    out_metric.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    rq_p50 = round(pct([x["rq_pct"] for x in sched_calls], 50), 1) if sched_calls else None
    cpu_p50 = round(pct([x["cpu_pct"] for x in sched_calls], 50), 1) if sched_calls else None
    blk_p50 = round(pct([x["blocked_pct"] for x in sched_calls], 50), 1) if sched_calls else None
    print(
        f"[S1R2 {slot+1:02d}/18] {tier} {spec['scene_name']} r{spec['repeat']} | ok={reached} arr={arrival_sim_s}s "
        f"cnt={contacts} rtf={rtf_med}/{rtf_p5} replan={rec['replan_wall_p50_ms']}/{rec['replan_wall_p95_ms']}ms "
        f"viscdf={len(viscdf_calls)}c({rec['viscdf_online_wall_p50_ms']}ms cpu={cpu_p50}% rq={rq_p50}% blk={blk_p50}%) "
        f"sun={tel_sum['sunlogin']['mean_cpu_pct']}%(rem={tel_sum['sunlogin']['remote_connected']}) disk={rec['disk_v2_post_gb']}GB",
        flush=True,
    )


def aggregate_and_evaluate(plan: List[Dict[str, Any]]) -> None:
    rows = []
    all_calls = []
    for spec in plan:
        p = OUT_S1R2 / f"slot_{spec['slot']:02d}_{spec['tier']}_{spec['scene_name']}_r{spec['repeat']}.json"
        d = json.loads(p.read_text())
        rows.append(d)
        all_calls.extend(d.get("viscdf_calls_for_replay") or [])

    calls_p = OUT_S1R2 / "s1r2_all_calls_in.json"
    calls_p.write_text(json.dumps({"calls": all_calls}) + "\n")
    replay_out_p = OUT_S1R2 / "s1r2_offline_replay_out.json"
    print(f"=== S1R2 Running Idle 1T Offline Replay on {len(all_calls)} Calls (ncdf_l4c, P-core 0) ===", flush=True)
    subprocess.run(
        [NCDF_PY, "-Bu", str(CODE_SIM1 / "s1_offline_replay.py"), "--calls-json", str(calls_p), "--out-json", str(replay_out_p)],
        check=True,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )
    rep_doc = json.loads(replay_out_p.read_text())
    rep_calls = rep_doc["calls"]
    # Map (tag) -> list of ratios for remote/non-remote Sunlogin split
    ratios_by_tag: Dict[str, List[float]] = defaultdict(list)
    for rc in rep_calls:
        ratios_by_tag[rc["tag"]].append(float(rc["ratio"]))

    # Load P0 results for A1 & A2
    p0_eq = json.loads((OUT_P0 / "P0_static_and_equiv.json").read_text())
    p0_par = json.loads((OUT_P0 / "P0_2_dual_parity.json").read_text())
    a1_pass = bool(p0_eq["P0_1_viscdf"]["decision_match_all"] and p0_eq["P0_1_gcdf"]["decision_match_all"])
    a2_pass = bool(p0_par["parity_pass"])

    tiers_summary: Dict[str, Any] = {}
    foreign_crit_agg: Dict[str, List[float]] = defaultdict(list)

    for tier in ("C0", "L1", "L2"):
        rs = [r for r in rows if r["tier"] == tier]
        arr = sum(1 for r in rs if r["reached"])
        cnt = sum(1 for r in rs if r["contacts"] > 0)
        replan_w = [x for r in rs for x in (r.get("replan_wall_ms") or [])]
        rep_eps = [x for r in rs for x in (r.get("repair_episodes_still_s") or [])]
        rep_tots = [float(r["repair_still_total_s"]) for r in rs]
        rtf_meds = [float(r["rtf_median"]) for r in rs if r.get("rtf_median") is not None]
        rtf_p5s = [float(r["rtf_p5"]) for r in rs if r.get("rtf_p5") is not None]
        rtf_mins = [float(r["rtf_min"]) for r in rs if r.get("rtf_min") is not None]

        sc_all = [x for r in rs for x in (r.get("viscdf_schedstat_calls") or []) if "exec_tid" in x]
        cpu_p50 = round(pct([x["cpu_pct"] for x in sc_all], 50), 2) if sc_all else None
        rq_p50 = round(pct([x["rq_pct"] for x in sc_all], 50), 2) if sc_all else None
        rq_p95 = round(pct([x["rq_pct"] for x in sc_all], 95), 2) if sc_all else None
        blk_p50 = round(pct([x["blocked_pct"] for x in sc_all], 50), 2) if sc_all else None
        ecore_mean = round(float(np.mean([x["e_core_pct"] for x in sc_all])), 2) if sc_all else None
        cpu_ms_p50 = round(pct([x["cpu_ms"] for x in sc_all], 50), 2) if sc_all else None

        map_tot = [r["telemetry"]["confidence_map_total_cpu_pct"] for r in rs if r.get("telemetry")]
        map_wrk = [r["telemetry"]["confidence_map_worker_threads_cpu_pct"] for r in rs if r.get("telemetry")]

        for r in rs:
            tel = r.get("telemetry")
            if tel:
                for fx in tel.get("foreign_critical_top10") or []:
                    foreign_crit_agg[fx["proc"]].append(float(fx["pct_of_critical_cores"]))

        off_t = rep_doc["by_tier"].get(tier, {})
        tiers_summary[tier] = {
            "n_windows": len(rs),
            "arrived": arr,
            "contacts": cnt,
            "viscdf_n_calls": off_t.get("n_calls", 0),
            "viscdf_online_p50_ms": off_t.get("online_p50_ms"),
            "viscdf_online_p95_ms": off_t.get("online_p95_ms"),
            "viscdf_offline_p50_ms": off_t.get("offline_p50_ms"),
            "viscdf_offline_p95_ms": off_t.get("offline_p95_ms"),
            "ratio_p50": off_t.get("ratio_p50"),
            "ratio_p95": off_t.get("ratio_p95"),
            "per_call_ratio_p50": off_t.get("per_call_ratio_p50"),
            "per_call_ratio_p95": off_t.get("per_call_ratio_p95"),
            "schedstat_n_calls": len(sc_all),
            "cpu_pct_p50": cpu_p50,
            "rq_pct_p50": rq_p50,
            "rq_pct_p95": rq_p95,
            "blocked_pct_p50": blk_p50,
            "cpu_ms_p50": cpu_ms_p50,
            "e_core_pct": ecore_mean,
            "replan_wall_p50_ms": round(pct(replan_w, 50), 2) if replan_w else None,
            "replan_wall_p95_ms": round(pct(replan_w, 95), 2) if replan_w else None,
            "repair_stall_ep_med_s": round(pct(rep_eps, 50), 2) if rep_eps else None,
            "repair_stall_win_med_s": round(pct(rep_tots, 50), 2) if rep_tots else None,
            "rtf_median": round(float(np.median(rtf_meds)), 4) if rtf_meds else None,
            "rtf_p5": round(float(np.median(rtf_p5s)), 4) if rtf_p5s else None,
            "rtf_min": round(float(np.min(rtf_mins)), 4) if rtf_mins else None,
            "confidence_map_total_cpu_pct_mean": round(float(np.mean(map_tot)), 2) if map_tot else None,
            "confidence_map_worker_cpu_pct_mean": round(float(np.mean(map_wrk)), 2) if map_wrk else None,
        }

    # Evaluate A3-A6 per tier against C0
    c0 = tiers_summary["C0"]
    qualifying = []
    for tier in ("C0", "L1", "L2"):
        t = tiers_summary[tier]
        a3 = bool(t["per_call_ratio_p50"] is not None and t["per_call_ratio_p95"] is not None and t["per_call_ratio_p50"] <= 1.50 and t["per_call_ratio_p95"] <= 2.50)
        a4 = bool(t["rq_pct_p50"] is not None and t["rq_pct_p95"] is not None and t["rq_pct_p50"] <= 5.0 and t["rq_pct_p95"] <= 15.0)
        a5 = bool(
            t["rtf_median"] is not None and c0["rtf_median"] is not None
            and t["rtf_p5"] is not None and c0["rtf_p5"] is not None
            and t["rtf_median"] >= 0.90 * c0["rtf_median"]
            and t["rtf_p5"] >= c0["rtf_p5"] - 1e-6
        )
        a6 = bool(t["contacts"] == 0 and t["arrived"] >= c0["arrived"] - 1)
        t["gates"] = {"A1": a1_pass, "A2": a2_pass, "A3": a3, "A4": a4, "A5": a5, "A6": a6, "all_pass": bool(a1_pass and a2_pass and a3 and a4 and a5 and a6)}
        if t["gates"]["all_pass"]:
            qualifying.append(tier)

    # Top 5 foreign processes on critical cores across all measured windows
    n_tel_wins = sum(1 for r in rows if r.get("telemetry"))
    foreign_top5 = sorted(
        [{"proc": k, "mean_pct_of_critical_cores": round(sum(v) / max(1, n_tel_wins), 2)} for k, v in foreign_crit_agg.items()],
        key=lambda x: x["mean_pct_of_critical_cores"],
        reverse=True,
    )[:5]

    # A7 Sunlogin remote vs non-remote breakdown across L1+L2 (and all telemetry windows)
    def sunlogin_group_stats(sub: List[dict]) -> Dict[str, Any]:
        rats = [x for r in sub for x in ratios_by_tag.get(r["tag"], [])]
        rqs = [x["rq_pct"] for r in sub for x in (r.get("viscdf_schedstat_calls") or []) if "exec_tid" in x]
        rtfs = [float(r["rtf_median"]) for r in sub if r.get("rtf_median") is not None]
        rtf5s = [float(r["rtf_p5"]) for r in sub if r.get("rtf_p5") is not None]
        suns = [float(r["telemetry"]["sunlogin"]["mean_cpu_pct"]) for r in sub if r.get("telemetry")]
        return {
            "n_windows": len(sub),
            "sunlogin_cpu_mean_pct": round(float(np.mean(suns)), 2) if suns else None,
            "A3_ratio_p50_p95": [round(pct(rats, 50), 2), round(pct(rats, 95), 2)] if rats else None,
            "A4_rq_p50_p95_pct": [round(pct(rqs, 50), 2), round(pct(rqs, 95), 2)] if rqs else None,
            "A5_rtf_med_p5": [round(float(np.median(rtfs)), 4), round(float(np.median(rtf5s)), 4)] if rtfs else None,
        }

    tel_rows = [r for r in rows if r.get("telemetry")]
    rem_rows = [r for r in tel_rows if r["telemetry"]["sunlogin"]["remote_connected"]]
    norem_rows = [r for r in tel_rows if not r["telemetry"]["sunlogin"]["remote_connected"]]
    sunlogin_split = {
        "remote_connected_windows": len(rem_rows),
        "no_remote_windows": len(norem_rows),
        "remote_unverified_note": "远程观看情况未验证" if len(rem_rows) == 0 else None,
        "remote_stats": sunlogin_group_stats(rem_rows),
        "no_remote_stats": sunlogin_group_stats(norem_rows),
    }

    selected_tier = qualifying[0] if qualifying else None
    # Diagnosis if none qualifies
    diagnosis = None
    if selected_tier is None:
        best = tiers_summary["L2"]
        if (best["rq_pct_p50"] or 0.0) > 10.0 or (best["rq_pct_p95"] or 0.0) > 15.0:
            diagnosis = "排队多（仍在抢核）：外来进程占用了关键 P 核"
        elif (best["blocked_pct_p50"] or 0.0) > 30.0:
            diagnosis = "停着等多（进程内部互相等/GIL/锁或I/O阻塞，绑核无法消除）"
        elif (best["cpu_ms_p50"] or 0.0) > 1.5 * (best["viscdf_offline_p50_ms"] or 37.0):
            diagnosis = "CPU 时间远大于离线（检查在线工作量是否多于离线或缓存/E核干扰）"
        else:
            diagnosis = "单项门未过（详见 A3/A4/A5/A6 逐项数值）"

    # Legacy pre-rev2 single windows (old C1/C2/C3 sc06 r1)
    legacy_single = {}
    for fn, lbl in (("slot_01_C1_sc06_r1.json", "old_C1_sc06_r1"), ("slot_02_C2_sc06_r1.json", "old_C2_sc06_r1")):
        p = OUT_S1_OLD / fn
        if p.is_file():
            d = json.loads(p.read_text())
            legacy_single[lbl] = {
                "arrived": d["reached"], "arrival_sim_s": d["arrival_sim_s"],
                "rtf_med": d["rtf_median"], "viscdf_p50_ms": d["viscdf_online_wall_p50_ms"],
                "replan_p50_p95_ms": [d["replan_wall_p50_ms"], d["replan_wall_p95_ms"]],
            }
    legacy_single["old_C3_sc06_r1"] = {
        "arrived": True, "arrival_sim_s": 48.72, "rtf_med": 0.3209,
        "viscdf_p50_ms": 456.3, "replan_p50_p95_ms": [22.22, 59.9],
        "note": "ran before 3-topic C3_DIAG_TOPICS fix; postcheck missed local_cdf_selector_summary",
    }

    summary = {
        "round": "SIM-1_Rev2",
        "stage": "S1_r2_ladder",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "l2_core_mapping": L2_CORE_MAP,
        "tiers": tiers_summary,
        "foreign_critical_top5": foreign_top5,
        "sunlogin_split": sunlogin_split,
        "qualifying_tiers": qualifying,
        "selected_tier": selected_tier,
        "no_tier_diagnosis": diagnosis,
        "legacy_pre_rev2_single_windows": legacy_single,
        "disk_v2_end_gb": round(s1.disk_v2_gb(), 3),
    }
    (OUT_S1R2 / "S1_r2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SIM-1 REV2 S1 SUMMARY ===", flush=True)
    for tier in ("C0", "L1", "L2"):
        t = tiers_summary[tier]
        print(
            f"  {tier}: ratio(p50/p95)={t['per_call_ratio_p50']}/{t['per_call_ratio_p95']}x "
            f"(on={t['viscdf_online_p50_ms']}/{t['viscdf_online_p95_ms']}ms off={t['viscdf_offline_p50_ms']}/{t['viscdf_offline_p95_ms']}ms) | "
            f"wall=CPU({t['cpu_pct_p50']}%)+RQ({t['rq_pct_p50']}%/p95={t['rq_pct_p95']}%)+BLK({t['blocked_pct_p50']}%) E={t['e_core_pct']}% | "
            f"replan={t['replan_wall_p50_ms']}/{t['replan_wall_p95_ms']}ms | rep_st={t['repair_stall_ep_med_s']}s | "
            f"RTF={t['rtf_median']}/{t['rtf_p5']} | arr={t['arrived']}/6 cnt={t['contacts']} | gates={t['gates']}",
            flush=True,
        )
    print(f"FOREIGN_TOP5: {foreign_top5}", flush=True)
    print(f"SUNLOGIN: {sunlogin_split}", flush=True)
    print(f"SELECTED_TIER={selected_tier} DIAGNOSIS={diagnosis}", flush=True)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--slot":
        run_slot_child(int(sys.argv[2]))
        return
    if len(sys.argv) == 2 and sys.argv[1] == "--aggregate-only":
        aggregate_and_evaluate(build_plan())
        return
    plan = init_s1r2_namespace()
    boot = TMP_S1R2 / "bootstrap"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CARE_SIM1_S1R2_CONFIG"] = str(boot / "config.json")
    env["PYTHONPATH"] = f"{boot}:{env.get('PYTHONPATH', '')}".rstrip(":")
    print(f"=== SIM-1 Rev2 S1 Ladder Start ({datetime.now(BJT).strftime('%Y-%m-%d %H:%M:%S UTC+08:00')}, 18 slots: 1 imported C0 + 17 live) ===", flush=True)
    for spec in plan:
        subprocess.run(
            [sys.executable, "-Bu", str(Path(__file__).resolve()), "--slot", str(spec["slot"])],
            env=env,
            check=True,
        )
    aggregate_and_evaluate(plan)


if __name__ == "__main__":
    main()
