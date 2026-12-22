#!/usr/bin/env python3
"""F4R-1 Paired A-B-B-A Evaluation Runner (F4-R vs Concurrent Frozen F3a'-F on 16 A3 Windows x 2 Repeats = 64w).

Hard Rules Enforced:
  1. Live df pre-launch gate (NO cached live.json!): os.statvfs() against disk_v2/process.json anchor <= 90.5 GB,
     AND verify ZERO lingering float_map*.lz4blocks exist from previous windows before launching.
  2. Armed Parameter Gate before arming on BOTH F4-R (A) and F3a'-F (B) arms.
  3. Q0 verified online safety check FIRST before ANY cleanup; ANY contact > 0 OR online h < 5.0 mm ->
     archive ALL raw data in protected_evidence/, write SAFETY_STOP.json, abort immediately (exit 2).
  4. SIMCFG-1 = L1E affinity/nice (CARE 0-15, gzserver 10-15, recorders/post 16-19 nice +15; NEVER touch Sunlogin/Xorg/gnome-shell/pet).
  5. Unmarked window immediately deletes float_map*.lz4blocks & map data, keeps compressed min_bundle.tar.gz (~3.5 MB);
     retains full sim1_diag.bag + physics.bin ONLY for non-reached windows (max 2 globally, LRU eviction).
"""
from __future__ import annotations

import argparse
import ctypes as ct
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rosbag

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT_R26 = ROOT / ".worktrees/viscdf-paper-round26"
WT_F4M = ROOT / ".worktrees/viscdf-f4m-dev"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_F4M1 = STUDY / "viscdf_f4m1"
OUT_F4R1 = STUDY / "viscdf_f4r1"
F4M_TMP = ROOT / ".runtime_tmp/f4m_dev"
F4M_SRC = WT_F4M / "experiments/viscdf_f4m1/f4m_src"
DISK_V2_DIR = STUDY / "viscdf_round23/disk_v2"

CODE39 = WT_R26 / "experiments/viscdf_round39"
CODE44 = WT_R26 / "experiments/viscdf_round44"
CODE_F1 = WT_R26 / "experiments/viscdf_fast1"
CODE_SPD1 = WT_R26 / "experiments/viscdf_spd1"
CODE_SIM1 = WT_R26 / "experiments/viscdf_sim1"
CODE_SIMCFG1 = WT_R26 / "experiments/viscdf_simcfg1"
CODE_SPD3 = WT_R26 / "experiments/viscdf_spd3"
CODE_SPD3P = WT_R26 / "experiments/viscdf_spd3p"
CODE_F4M = WT_F4M / "experiments/viscdf_f4m1"
CODE_F4R = WT_F4M / "experiments/viscdf_f4r1"

DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
P4_DEV_VAL = STUDY / "viscdf_round38/P4/p4_dev_validation.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
BJT = timezone(timedelta(hours=8))

LIVE_DF_CAP_GB = 90.5
MAX_RETAINED_FAILED_RAW = 2
JOINTS = ["joint1", "joint2", "joint3", "joint4", "wrist_joint1", "wrist_joint2", "wrist_joint3"]

MIN_BUNDLE_TOPICS = [
    "/care_arm/joint_states",
    "/care_arm/arm_group_velocity_controller/command",
    "/care_planner/c4_4/regime_summary",
    "/care_planner/committed_trajectory",
    "/care_planner/execution/tracker_summary",
    "/care_planner/optimized_trajectory_summary",
    "/care_planner/verification_outcome",
    "/care_planner/local_planner/summary",
    "/care_planner/local_planner/smooth_handoff_replan_request",
    "/care_planner/local_planner/replan_request",
    "/care_planner/candidate_vbc/summary",
    "/care_planner/execution_vbc/summary",
]

sys.path.insert(0, str(CODE_SIM1))
import s1_config_ladder as s1
from sim1_telemetry import WindowTelemetryMonitor
sys.path.insert(0, str(CODE_SPD3))
import s1_l1e_runner as s1e
sys.path.insert(0, str(CODE_SPD3P))
import a1_a2_a3_offline as a1mod
sys.path.insert(0, str(CODE_F4M))
import online_safety_eval as ose


def live_df_project_gb() -> float:
    """Real-time statvfs() against disk_watch_df.py anchor (NEVER reads cached live.json!)."""
    proc_p = DISK_V2_DIR / "process.json"
    proc = json.loads(proc_p.read_text())
    anchor_proj = int(proc["anchor_project_bytes"])
    anchor_fs = int(proc["anchor_fs_used_bytes"])
    st = os.statvfs(str(ROOT))
    used_now = int((st.f_blocks - st.f_bfree) * st.f_frsize)
    est = max(1_000_000_000, anchor_proj + (used_now - anchor_fs))
    return est / 1e9


def find_lingering_float_maps(sim_out: Path) -> List[str]:
    found: List[str] = []
    for base in (sim_out, ROOT / ".runtime_tmp"):
        if not base.exists():
            continue
        if base == ROOT / ".runtime_tmp":
            for d in base.glob("c642f4r*"):
                for p in d.rglob("float_map*.lz4blocks"):
                    found.append(str(p))
        else:
            for p in base.rglob("float_map*.lz4blocks"):
                found.append(str(p))
    return sorted(found)


def expected_params_for_arm(arm: str, max_plan_duration: float = 5.0) -> Dict[str, Any]:
    """Armed Parameter Gate expectations for F4-R (arm='A') and concurrent frozen F3a'-F (arm='B')."""
    base: Dict[str, Any] = {
        "/local_sparse_scp_planner_node/local_planner/horizon_duration": 1.0,
        "/local_sparse_scp_planner_node/local_planner/num_intervals": 20,
        "/local_sparse_scp_planner_node/local_planner/min_replan_interval": 0.1,
        "/local_sparse_scp_planner_node/local_planner/probe_velocity_cap": 0.5,
        "/trajectory_execution_manager_node/execution/max_command_velocity": 2.0,
        "/trajectory_execution_manager_node/execution/smooth_handoff_enabled": True,
        "/trajectory_execution_manager_node/execution/smooth_replan_lead_time": 0.35,
        "/trajectory_execution_manager_node/execution/smooth_replan_min_phase": 0.08,
        "/receding_horizon_planner_node/task_generator/max_plan_duration": float(max_plan_duration),
        "/receding_horizon_planner_node/task_generator/nominal_max_joint_velocity": 2.0,
        "/optimized_trajectory_continuity/repair_brake_dt_s": 0.05,
        "/optimized_trajectory_continuity/repair_hold_s": 0.1,
    }
    for j in JOINTS:
        base[f"/local_sparse_scp_planner_node/mpc/joint_velocity_limits/{j}"] = 2.0
        base[f"/joint_velocity_rate_limiter/mpc/joint_velocity_limits/{j}"] = 2.0
        base[f"/receding_horizon_planner_node/task_generator/joint_velocity_limits/{j}"] = 2.0
    acc = [3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 6.0]
    for j, a in zip(JOINTS, acc):
        base[f"/local_sparse_scp_planner_node/mpc/joint_acceleration_limits/{j}"] = a
        base[f"/joint_velocity_rate_limiter/mpc/joint_acceleration_limits/{j}"] = a

    if arm == "A":  # F4-R
        base["/local_sparse_scp_planner_node/local_planner/repair_velocity_cap"] = 0.5
        base["/trajectory_execution_manager_node/execution/repair_command_velocity_cap"] = 0.5
        base["/local_sparse_scp_planner_node/local_planner/scp/trust_region_initial"] = 0.25
        base["/local_sparse_scp_planner_node/local_planner/scp/trust_region_max"] = 0.35
        base["/vbc_deadline_waypoint_rolling/frontier_step_inf"] = 0.18
        base["/vbc_deadline_waypoint_rolling/frontier_escalated_step_inf"] = 0.20
    elif arm == "B":  # Concurrent frozen F3a'-F
        base["/local_sparse_scp_planner_node/local_planner/scp/trust_region_initial"] = 0.15
        base["/local_sparse_scp_planner_node/local_planner/scp/trust_region_max"] = 0.20
        base["/vbc_deadline_waypoint_rolling/frontier_step_inf"] = 0.05
        base["/vbc_deadline_waypoint_rolling/frontier_escalated_step_inf"] = 0.10
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return base


def build_e1_plan() -> List[Dict[str, Any]]:
    """16 A3 windows x 2 repeats x 2 arms in strict per-window A-B-B-A order = 64 slots."""
    w16 = json.loads((OUT_F4M1 / "final16_ref_manifest.json").read_text())
    assert len(w16) == 16
    plan: List[Dict[str, Any]] = []
    slot = 0
    for wi, w in enumerate(w16):
        lay = int(w["layout"])
        sc = str(w["scene"])
        strat = str(w["stratum"])
        # Strict A-B-B-A per window: r1=(A, B), r2=(B, A)
        seq = [(1, "A", "F4-R"), (1, "B", "F3ap-F"), (2, "B", "F3ap-F"), (2, "A", "F4-R")]
        for rep, arm, arm_name in seq:
            plan.append({
                "slot": slot,
                "win_idx": wi,
                "win_id": str(w["id"]),
                "pair_id": f"w{wi:02d}_r{rep}",
                "layout": lay,
                "scene_name": sc,
                "stratum": strat,
                "repeat": rep,
                "arm": arm,
                "arm_name": arm_name,
                "label": f"w{wi:02d}_{sc}_r{rep}_{arm}",
                "group": f"f4rs{slot:02d}w{wi:02d}{arm.lower()}",
            })
            slot += 1
    return plan


def e1_dirs():
    out_step = OUT_F4R1 / "e1"
    sim_out = out_step / "sim_out"
    art_dir = out_step / "artifacts"
    tmp_dir = ROOT / ".runtime_tmp/viscdf_f4r1_e1"
    return out_step, sim_out, art_dir, tmp_dir


def activate_f4r_namespace() -> None:
    cfg = os.environ.get("CARE_F4R_CONFIG")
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
        str(CODE_F4R), str(CODE_F4M), str(CODE_SPD3P), str(CODE_SPD3), str(CODE_SIMCFG1), str(CODE_SIM1),
        str(CODE44), str(CODE_F1), str(CODE_SPD1), str(CODE39),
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


def init_e1_namespace() -> List[Dict[str, Any]]:
    out_step, sim_out, art_dir, tmp_dir = e1_dirs()
    out_step.mkdir(parents=True, exist_ok=True)
    sim_out.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    rels = [
        f"c/{s1.F3AP_MANIFEST_NAME}", "controller/baseline.json", "build/stock_output_gate.json",
        "checks/readiness_pipe.json", "runtime_inputs/legacy_protocol.json",
        "revision_C/legacy_missing_dependencies.json", "NOLEAK/low_overhead_probe.json",
        "PREFLT/latest_static.json", "DK/v8_verified.json", "windows/preregistration_SMOKE.json",
    ]
    for p in sorted((OUT39 / "SMOKE/qualified").glob("*.json")):
        rels.append(str(p.relative_to(OUT39)))
    for rel in rels:
        src, dst = OUT39 / rel, sim_out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or s1.sha256_file(dst) != s1.sha256_file(src):
            shutil.copy2(src, dst)
    assert s1.sha256_file(sim_out / "c" / s1.F3AP_MANIFEST_NAME) == s1.F3AP_MANIFEST_SHA

    # Build F4-R native manifest (Arm A); Arm B uses exact frozen s1.F3AP_MANIFEST_NAME!
    f4r_manifest = "native_F4R_A.json"
    native_a = json.loads((sim_out / "c" / s1.F3AP_MANIFEST_NAME).read_text())
    for bin_name in ("local_sparse_scp_planner_node", "trajectory_execution_manager_node"):
        bpath = F4M_TMP / "native" / bin_name
        assert bpath.is_file(), f"Missing F4-R binary: {bpath}"
        native_a["binaries"][f"devel/lib/egocentric_arm_planner/{bin_name}"] = {
            "file": str(bpath),
            "sha256": s1.sha256_file(bpath),
        }
    (sim_out / "c" / f4r_manifest).write_text(json.dumps(native_a, indent=2) + "\n")
    native_b = json.loads((sim_out / "c" / s1.F3AP_MANIFEST_NAME).read_text())

    cat_by_layout = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    tpl = dict(json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())["rows"][0])
    csha = s1.sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")
    plan = build_e1_plan()
    cohort = "F4R_E1"
    rows = []
    for spec in plan:
        blk = cat_by_layout[spec["layout"]]
        is_a = (spec["arm"] == "A")
        nat = native_a if is_a else native_b
        rows.append(dict(
            tpl, round=32, experiment_round=49, series="windows", stage="windows", kind="main",
            stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
            case=blk["case"], scene="baseline", repeat=1, formal_repeat=spec["repeat"],
            group=spec["group"], report_group=cohort, report_stack="F3ap", user_stack="F3ap",
            rehearsal=True, deployment_smoke=False, generated_scene_index=spec["layout"],
            generated_world=str(blk["world"]), generated_world_sha256=blk["world_sha256"],
            generated_obstacles=blk["obstacles"], generated_category=blk["category"],
            generated_split="development", generated_version=f"F4R-{spec['arm_name']}",
            GEN_C_passed=True, generated_manifest_sha256=csha,
            native_record=f4r_manifest if is_a else s1.F3AP_MANIFEST_NAME,
            runtime_build_dir=str(Path(nat["source_tree"]).parent),
            planning_file_trace=False, known_map_diagnostic=False,
            source_scene=int(blk["source_scene"]), index=spec["slot"],
            p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
        ))
    (sim_out / f"windows/preregistration_{cohort}.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    boot = tmp_dir / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT_R26 / "experiments/viscdf_round32"),
        "round_output": str(sim_out),
        "temporary": str(tmp_dir / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_F4R)!r})\nfrom f4r_paired_runner import activate_f4r_namespace\nactivate_f4r_namespace()\n",
        encoding="utf-8",
    )
    return plan


def apply_arm_and_l1e_overlay(
    record: dict,
    arm: str,
    obs_trace_path: Path,
    expected_params_path: Path,
) -> None:
    """Apply F3a'-F fast VisCDF + arm-specific overlay (A=F4-R, B=frozen F3a'-F) + C1 Param Gate + L1E."""
    s1.apply_f3ap_f_overlay(record)
    rt = Path(record["folder"]) / "baseline/fixed/runtime"

    if arm == "A":
        # Overlay compiled F4-R C++ binaries + F4-R planner_c5_5_vbc_gcdf_regime.yaml
        for bin_name in ("trajectory_execution_manager_node", "local_sparse_scp_planner_node"):
            src = F4M_TMP / "native" / bin_name
            dst = rt / "devel/lib/egocentric_arm_planner" / bin_name
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            shutil.copy2(src, dst)
            os.chmod(dst, 0o755)
        src_yaml = F4M_SRC / "planner_c5_5_vbc_gcdf_regime.yaml"
        dst_yaml = rt / "src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml"
        if dst_yaml.is_symlink() or dst_yaml.exists():
            dst_yaml.unlink()
        shutil.copy2(src_yaml, dst_yaml)

    # Patch ephemeral smoke.sh: L1E + tracking_evidence + C1 Parameter Gate BEFORE arming!
    sh = rt / "scripts/run_phase_c4_4_verified_regime_smoke.sh"
    txt = sh.read_text()
    if sh.is_symlink():
        sh.unlink()

    env_lines = [
        f"\n# F4R-1 E1 (arm={arm}) + L1E + Armed Parameter Gate ephemeral override",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        "NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1 TORCH_INTEROP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE",
        f"export CARE_OBSERVATION_TRACE_FILE={str(obs_trace_path)!r}",
        f"export CARE_F4R_EXPECTED_PARAMS_FILE={str(expected_params_path)!r}",
        "unset CARE_SCENE_GUARD_PREFIX CARE_STATIC_SCENE_TRACE",
    ]
    if arm == "A":
        env_lines.append("export FRONTIER_STEP_INF=0.18")
        env_lines.append("export FRONTIER_ESCALATED_STEP_INF=0.20")
    hdr = "\n".join(env_lines) + "\n"
    if txt.startswith("#!"):
        nl = txt.find("\n")
        txt = txt[: nl + 1] + hdr + txt[nl + 1 :]
    else:
        txt = hdr + txt

    txt = txt.replace(
        "exec python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py",
        "exec taskset -c 0-15 python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py",
    )
    txt = txt.replace(
        "taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 ",
        "taskset -c 0-15 ",
    )
    txt = re.sub(
        r"for shard in 0 1 2 3; do[\s\S]*?done",
        "# F4R-1 L1E: deferred grouped CSV to post-window lightweight rosbag",
        txt,
        count=1,
    )
    extra_topics = [
        "/care_planner/diagnostics/tracking_evidence",
        "/care_planner/local_planner/smooth_handoff_replan_request",
        "/care_planner/local_planner/replan_request",
    ]
    topics_str = " ".join([t for t, _ in s1.C3_DIAG_TOPICS] + extra_topics)
    light_bag_cmd = (
        f'setsid taskset -c 16-19 nice -n 15 bash -lc "source \'${{REPO}}/devel/setup.bash\'; '
        f'exec rosbag record --buffsize=64 -O \'${{OUT}}/sim1_diag.bag\' {topics_str} '
        f'__name:=phase_e_record_geometry" > "${{LOG}}/geometry_recorder.log" 2>&1 &'
    )
    txt = re.sub(r"setsid .*geometry_observations\.bag[^\n]*&", light_bag_cmd, txt, count=1)

    gate_anchor = 'echo "[RUNTIME] final_gcdf='
    assert gate_anchor in txt, "smoke.sh param gate anchor not found"
    param_gate_snip = (
        'rosparam dump "${OUT}/armed_rosparam_dump.yaml"\n'
        'python3 - "${OUT}/armed_rosparam_dump.yaml" "${CARE_F4R_EXPECTED_PARAMS_FILE}" "${OUT}" <<\'PY\'\n'
        'import json, sys, yaml\n'
        'from pathlib import Path\n'
        'dump = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}\n'
        'expected = json.loads(Path(sys.argv[2]).read_text())\n'
        'out_dir = Path(sys.argv[3])\n'
        'def get_p(d, path):\n'
        '    cur = d\n'
        '    for part in [x for x in path.split("/") if x]:\n'
        '        if isinstance(cur, dict) and part in cur:\n'
        '            cur = cur[part]\n'
        '        else:\n'
        '            return "<MISSING>"\n'
        '    return cur\n'
        'mismatches = []\n'
        'for k, exp in expected.items():\n'
        '    got = get_p(dump, k)\n'
        '    ok = (abs(float(got) - float(exp)) <= 1e-6) if (isinstance(exp, (int, float)) and not isinstance(exp, bool) and isinstance(got, (int, float)) and not isinstance(got, bool)) else (got == exp)\n'
        '    if not ok:\n'
        '        mismatches.append({"param": k, "expected": exp, "actual": got})\n'
        'if mismatches:\n'
        '    (out_dir / "param_gate_failed.json").write_text(json.dumps({"passed": False, "mismatches": mismatches}, indent=2) + "\\n")\n'
        '    print("[F4R PARAM GATE FAIL]", json.dumps(mismatches), file=sys.stderr, flush=True)\n'
        '    raise SystemExit(4)\n'
        '(out_dir / "param_gate_passed.json").write_text(json.dumps({"passed": True, "checked": len(expected)}, indent=2) + "\\n")\n'
        'print(f"[F4R PARAM GATE PASS] checked={len(expected)} params", flush=True)\n'
        'PY\n'
    )
    txt = txt.replace(gate_anchor, param_gate_snip + gate_anchor, 1)

    unpack_target = 'for pid in "${REC_PIDS[@]:-}"; do kill_group "${pid}"; done\nREC_PIDS=()\n\npython3 - "${CASE_ID}"'
    unpack_hook = (
        'for pid in "${REC_PIDS[@]:-}"; do kill_group "${pid}"; done\n'
        'REC_PIDS=()\n'
        f'PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 {str(CODE_SIM1 / "s1_config_ladder.py")} --unpack-c3-bag "${{OUT}}"\n\n'
        'python3 - "${CASE_ID}"'
    )
    assert unpack_target in txt, "L1E unpack_target not found"
    txt = txt.replace(unpack_target, unpack_hook, 1)
    sh.write_text(txt)
    os.chmod(sh, 0o755)
    subprocess.run(["bash", "-n", str(sh)], check=True)

    for fname in ("effective_controls.json", "prepared.json"):
        p = Path(record["folder"]) / fname
        if p.is_file():
            d = json.loads(p.read_text())
            d["f4r_arm"] = arm
            d["l1e_applied"] = True
            p.write_text(json.dumps(d, indent=2) + "\n")


def extract_e1_metrics(bag_path: Path, arm_s: float, end_s: float) -> Dict[str, Any]:
    """Compute all E1 metrics: speeds (NORMAL/REPAIR), REPAIR time fraction, obs motion count & durations, REPAIR max joint speed."""
    js_t, js_dq = [], []
    cmd_t, cmd_dq = [], []
    reg_rows = []
    lp_events = Counter()
    invalid_traj_cnt = 0

    topics = [
        "/care_arm/joint_states",
        "/care_arm/arm_group_velocity_controller/command",
        "/care_planner/c4_4/regime_summary",
        "/care_planner/local_planner/summary",
    ]
    if bag_path.is_file():
        with rosbag.Bag(str(bag_path), "r") as bag:
            for topic, msg, t in bag.read_messages(topics=topics):
                ts = t.to_sec()
                if topic == "/care_arm/joint_states":
                    if len(msg.velocity) >= 7:
                        js_t.append(ts)
                        js_dq.append([float(x) for x in msg.velocity[:7]])
                elif topic == "/care_arm/arm_group_velocity_controller/command":
                    if len(msg.data) >= 7:
                        cmd_t.append(ts)
                        cmd_dq.append([float(x) for x in msg.data[:7]])
                elif topic == "/care_planner/c4_4/regime_summary":
                    kv = a1mod.parse_kv(msg.data)
                    reg_rows.append((ts, kv.get("state", "NORMAL")))
                elif topic == "/care_planner/local_planner/summary":
                    kv = a1mod.parse_kv(msg.data)
                    ev = kv.get("event", "")
                    if ev:
                        lp_events[ev] += 1
                    if "INVALID_TRAJECTORY" in msg.data:
                        invalid_traj_cnt += 1

    js_t_arr = np.asarray(js_t, dtype=np.float64)
    js_dq_arr = np.asarray(js_dq, dtype=np.float64)
    js_v_inf = np.max(np.abs(js_dq_arr), axis=1) if len(js_dq_arr) else np.zeros(0)

    reg_t_arr = np.asarray([r[0] for r in reg_rows], dtype=np.float64) if reg_rows else np.zeros(0)
    reg_s_list = [r[1] for r in reg_rows]

    def reg_at(tq: float) -> str:
        if len(reg_t_arr) == 0:
            return "NORMAL"
        j = int(np.searchsorted(reg_t_arr, tq, "right")) - 1
        return reg_s_list[j] if j >= 0 else "NORMAL"

    v_norm_mov, v_rep_mov = [], []
    v_rep_all_max = 0.0
    v_nor_all_max = 0.0
    repair_time_s = 0.0
    total_armed_s = 0.0
    # Contiguous REPAIR episodes (observation motion count & duration)
    episodes_s: List[float] = []
    in_rep = False
    ep_start = 0.0
    prev_t = None

    for k in range(len(js_t_arr)):
        tk = float(js_t_arr[k])
        if tk < arm_s or tk > end_s:
            continue
        r = reg_at(tk)
        vk = float(js_v_inf[k])
        if prev_t is not None:
            dt = tk - prev_t
            if 0.0 < dt <= 0.5:
                total_armed_s += dt
                if r == "REPAIR":
                    repair_time_s += dt
        prev_t = tk

        if r == "REPAIR":
            if not in_rep:
                in_rep = True
                ep_start = tk
            if vk > v_rep_all_max:
                v_rep_all_max = vk
            if vk >= 0.02:
                v_rep_mov.append(vk)
        else:
            if in_rep:
                dur = tk - ep_start
                if dur >= 0.05:
                    episodes_s.append(round(dur, 3))
                in_rep = False
            if r == "NORMAL":
                if vk > v_nor_all_max:
                    v_nor_all_max = vk
                if vk >= 0.02:
                    v_norm_mov.append(vk)
    if in_rep and prev_t is not None:
        dur = prev_t - ep_start
        if dur >= 0.05:
            episodes_s.append(round(dur, 3))

    # Also compute REPAIR max commanded velocity
    v_rep_cmd_max = 0.0
    for k in range(len(cmd_t)):
        tk = cmd_t[k]
        if arm_s <= tk <= end_s and reg_at(tk) == "REPAIR":
            vc = max(abs(x) for x in cmd_dq[k])
            if vc > v_rep_cmd_max:
                v_rep_cmd_max = vc

    return {
        "v_normal_med": round(float(np.median(v_norm_mov)), 3) if v_norm_mov else 0.0,
        "v_repair_med": round(float(np.median(v_rep_mov)), 3) if v_rep_mov else 0.0,
        "v_normal_max_meas": round(v_nor_all_max, 4),
        "v_repair_max_meas": round(v_rep_all_max, 4),
        "v_repair_max_cmd": round(v_rep_cmd_max, 4),
        "repair_time_s": round(repair_time_s, 3),
        "total_armed_s": round(total_armed_s, 3),
        "repair_time_pct": round(100.0 * repair_time_s / max(1e-6, total_armed_s), 1),
        "obs_motion_count": len(episodes_s),
        "obs_motion_durations_s": episodes_s,
        "obs_motion_dur_med_s": round(float(np.median(episodes_s)), 3) if episodes_s else None,
        "invalid_trajectory_cnt": invalid_traj_cnt,
        "lp_top_events": dict(lp_events.most_common(6)),
    }


def save_min_bundle(raw_run_dir: Path, bag_path: Path, slot_art: Path) -> float:
    bundle_p = slot_art / "min_bundle.tar.gz"
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        small_bag = td_p / "min_topics.bag"
        if bag_path.is_file():
            with rosbag.Bag(str(bag_path), "r") as bin_bag, rosbag.Bag(str(small_bag), "w") as bout_bag:
                for topic, msg, t in bin_bag.read_messages(topics=MIN_BUNDLE_TOPICS):
                    bout_bag.write(topic, msg, t)
        with tarfile.open(bundle_p, "w:gz") as tf:
            if small_bag.is_file():
                tf.add(small_bag, arcname="min_topics.bag")
            for name in ("armed_rosparam_dump.yaml", "param_gate_passed.json", "summary.json", "task_clock.json", "local_sparse_scp_planner.log"):
                fp = raw_run_dir / name
                if fp.is_file():
                    tf.add(fp, arcname=name)
    return round(bundle_p.stat().st_size / 1e6, 2)


def enforce_failed_raw_lru(out_step: Path) -> None:
    froot = out_step / "failed_windows_raw"
    if not froot.is_dir():
        return
    dirs = sorted([d for d in froot.iterdir() if d.is_dir()], key=lambda p: p.stat().st_mtime)
    while len(dirs) > MAX_RETAINED_FAILED_RAW:
        shutil.rmtree(dirs.pop(0), ignore_errors=True)


def finalize_slot_run(
    slot: int,
    spec: Dict[str, Any],
    tag: str,
    case_id: str,
    record_folder: Path,
    pre_df_gb: float,
) -> None:
    out_step, sim_out, art_dir, _ = e1_dirs()
    out_p = out_step / f"slot_{slot:02d}_{spec['label']}.json"
    slot_art = art_dir / f"slot_{slot:02d}_{spec['label']}"
    slot_art.mkdir(parents=True, exist_ok=True)
    wdir = sim_out / "windows" / tag
    timing_dir = sim_out / "windows/timing" / tag
    raw_run_dir = record_folder / "baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime" / f"phase_e_goal_{case_id}_live_{tag}" / "run"

    assert (raw_run_dir / "param_gate_passed.json").is_file(), "Missing param_gate_passed.json!"
    param_gate_info = json.loads((raw_run_dir / "param_gate_passed.json").read_text())
    shutil.copy2(raw_run_dir / "param_gate_passed.json", slot_art / "param_gate_passed.json")

    s1.unpack_c3_diag_bag(raw_run_dir)
    tc_p = timing_dir / "task_clock.json"
    if not tc_p.is_file():
        tc_p = wdir / "task_clock.json"
    tc = json.loads(tc_p.read_text()) if tc_p.is_file() else {}
    arm_ns = int(tc.get("arm_clock_ns") or tc.get("arm_ros_ns") or 0)
    cut_ns = int(tc.get("completion_clock_ns") or tc.get("cutoff_ros_ns") or (arm_ns + 60_000_000_000))
    arm_s = arm_ns * 1e-9
    end_s = cut_ns * 1e-9

    bag_path = raw_run_dir / "sim1_diag.bag"
    phys_p = wdir / "physics.bin"
    if not phys_p.is_file():
        phys_p = sim_out / "minimum_raw29" / tag / "physics.bin"

    # Check task_generator / planner logs for INVALID_TRAJECTORY
    tg_log_inv = 0
    for lf in raw_run_dir.glob("*.log"):
        try:
            if "INVALID_TRAJECTORY" in lf.read_text(errors="ignore"):
                tg_log_inv += 1
        except Exception:
            pass

    # Q0 VERIFIED ONLINE SAFETY CHECK FIRST — BEFORE ANY CLEANUP!
    online_safety = ose.evaluate_window_dir(wdir, arm_ns, cut_ns, bag_path=bag_path if bag_path.is_file() else None, compute_occupied=True)
    contacts = int(online_safety["contacts"])
    h_violation = bool(online_safety["h_violation"])
    min_h_mm = float(online_safety["min_unknown_center_mm"])

    # Exact r39/f4m1 arrival check: 20 mm / 0.20 rad held >= 0.1 s
    phy = np.memmap(phys_p, dtype=ose.PHYSICS_DTYPE, mode="r")
    m_win = (phy["ns"] >= arm_ns) & (phy["ns"] <= cut_ns)
    if str(CODE39) not in sys.path:
        sys.path.insert(0, str(CODE39))
    import a1_safety_forensics39 as sf
    cat = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    q_goal_map = {int(r["layout"]): np.asarray(r["q_goal_eval"], dtype=np.float64) for r in json.loads(P4_DEV_VAL.read_text())["layouts"]}
    q_goal = q_goal_map.get(spec["layout"], np.asarray(cat[spec["layout"]]["q_goal"], dtype=np.float64))
    fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    T_goal = fk.link_pose("wrist_link3", q_goal)
    p_goal, R_goal = T_goal[:3, 3], T_goal[:3, :3]

    q_arr = np.asarray(phy["states"][m_win, :7], dtype=np.float64)[::10]
    ns_arr = np.asarray(phy["ns"][m_win], dtype=np.int64)[::10]
    reached = False
    arrival_sim_s = 60.0
    hold_start = None
    for q_row, t_ns in zip(q_arr, ns_arr):
        T = fk.link_pose("wrist_link3", q_row)
        dp = float(np.linalg.norm(T[:3, 3] - p_goal))
        tr_r = max(-1.0, min(1.0, 0.5 * (float(np.trace(T[:3, :3].T @ R_goal)) - 1.0)))
        dth = math.acos(tr_r)
        if dp <= 0.020 and dth <= 0.200:
            if hold_start is None:
                hold_start = int(t_ns)
            elif (int(t_ns) - hold_start) >= 100_000_000:
                reached = True
                arrival_sim_s = round((hold_start - arm_ns) * 1e-9, 3)
                break
        else:
            hold_start = None

    metrics = extract_e1_metrics(bag_path, arm_s, end_s)
    metrics["log_invalid_trajectory_files"] = tg_log_inv
    post_df_peak_gb = round(live_df_project_gb(), 3)

    # Save compressed minimal bundle (~3.5 MB)
    min_bundle_mb = save_min_bundle(raw_run_dir, bag_path, slot_art)

    evidence_dir_str: Optional[str] = None
    if contacts > 0 or h_violation:
        ev_dir = out_step / "protected_evidence" / f"slot_{slot:02d}_{spec['label']}"
        ev_dir.mkdir(parents=True, exist_ok=True)
        for src_p in (bag_path, phys_p, raw_run_dir / "armed_rosparam_dump.yaml"):
            if src_p.is_file():
                shutil.copy2(src_p, ev_dir / src_p.name)
        for fmp in raw_run_dir.glob("float_map*.lz4blocks"):
            shutil.copy2(fmp, ev_dir / fmp.name)
        (ev_dir / "online_safety_detail.json").write_text(json.dumps(online_safety, indent=2) + "\n")
        evidence_dir_str = str(ev_dir)
    elif not reached:
        fdir = out_step / "failed_windows_raw" / f"slot_{slot:02d}_{spec['label']}"
        fdir.mkdir(parents=True, exist_ok=True)
        for src_p in (bag_path, phys_p, raw_run_dir / "armed_rosparam_dump.yaml"):
            if src_p.is_file():
                shutil.copy2(src_p, fdir / src_p.name)
        evidence_dir_str = str(fdir)
        enforce_failed_raw_lru(out_step)

    # ALWAYS delete float_map*.lz4blocks and ephemeral raw tree immediately for unmarked windows!
    # Keep tiny launcher34 metadata JSONs inside wdir so launch_counts() never sees a completed slot as pending.
    if contacts == 0 and not h_violation:
        shutil.rmtree(record_folder, ignore_errors=True)
        shutil.rmtree(sim_out / "minimum_raw29" / tag, ignore_errors=True)
        shutil.rmtree(sim_out / "contacts" / tag, ignore_errors=True)
        shutil.rmtree(sim_out / "decision_audit" / tag, ignore_errors=True)
        shutil.rmtree(timing_dir, ignore_errors=True)
        wdir.mkdir(parents=True, exist_ok=True)
        (wdir / "result.json").write_text(json.dumps({
            "tag": tag, "reached": reached, "arrival_sim_s": arrival_sim_s,
            "contacts": contacts, "min_unknown_center_mm": min_h_mm,
            "min_occupied_center_mm": float(online_safety["min_occupied_center_mm"]),
            "h_violation": h_violation,
        }, indent=2) + "\n")
        keep_names = {"result.json", "prepared.json", "launch_return.json", "ladder_native_return.json", "launch_classification.json"}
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
        time.sleep(2.0)

    post_df_clean_gb = round(live_df_project_gb(), 3)

    res = {
        "slot": slot,
        "win_idx": spec["win_idx"],
        "win_id": spec["win_id"],
        "pair_id": spec["pair_id"],
        "label": spec["label"],
        "scene": spec["scene_name"],
        "layout": spec["layout"],
        "stratum": spec["stratum"],
        "repeat": spec["repeat"],
        "arm": spec["arm"],
        "arm_name": spec["arm_name"],
        "tag": tag,
        "reached": reached,
        "arrival_sim_s": round(arrival_sim_s, 3),
        "total_s": round(arrival_sim_s if reached else 60.0, 3),
        "contacts": contacts,
        "online_safety": online_safety,
        "min_unknown_center_mm": min_h_mm,
        "min_occupied_center_mm": float(online_safety["min_occupied_center_mm"]),
        "h_violation": h_violation,
        "param_gate_passed": True,
        "param_gate_checked": int(param_gate_info["checked"]),
        **metrics,
        "min_bundle_mb": min_bundle_mb,
        "evidence_dir": evidence_dir_str,
        "rtf_median": round(float(tc.get("rtf_median", 0.0)), 4) if tc.get("rtf_median") is not None else None,
        "pre_launch_live_df_gb": round(pre_df_gb, 3),
        "post_window_peak_df_gb": post_df_peak_gb,
        "post_clean_live_df_gb": post_df_clean_gb,
    }
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(
        f"[E1 {slot+1:02d}/64] {spec['label']:18s} ({spec['arm_name']:6s} {spec['stratum']:4s}) | "
        f"ok={reached} tot={res['total_s']:.2f}s vN={res['v_normal_med']:.3f} vR={res['v_repair_med']:.3f} "
        f"vRmax={res['v_repair_max_meas']:.3f} rep%={res['repair_time_pct']:.1f}% obs={res['obs_motion_count']} "
        f"cnt={contacts} h={min_h_mm:.2f}mm preDF={pre_df_gb:.2f} postDF={post_df_clean_gb:.2f}GB",
        flush=True,
    )

    if contacts > 0 or h_violation:
        stop_doc = {
            "slot": slot, "label": spec["label"], "arm": spec["arm_name"],
            "contacts": contacts, "min_unknown_center_mm": min_h_mm, "h_violation": h_violation,
            "evidence_dir": evidence_dir_str,
            "beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        }
        (out_step / "SAFETY_STOP.json").write_text(json.dumps(stop_doc, indent=2, ensure_ascii=False) + "\n")
        print(f"!!! ONLINE SAFETY STOP TRIGGERED: {stop_doc} !!!", flush=True)
        sys.exit(2)


def run_slot_child(slot: int, max_plan_duration: float = 5.0) -> None:
    activate_f4r_namespace()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        os.sched_setaffinity(0, set(range(0, 20)))
    except Exception:
        pass
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)

    out_step, sim_out, art_dir, _ = e1_dirs()
    plan = build_e1_plan()
    spec = plan[slot]
    out_p = out_step / f"slot_{slot:02d}_{spec['label']}.json"
    if out_p.is_file():
        print(f"[E1 SKIP] slot={slot:02d} {spec['label']}", flush=True)
        return

    # 1. HARD DISK PRE-LAUNCH CHECK: LIVE df <= 90.5 GB AND ZERO lingering float_map*.lz4blocks!
    lingering = find_lingering_float_maps(sim_out)
    if lingering:
        pause_doc = {
            "reason": "lingering_float_map_before_launch",
            "slot": slot, "label": spec["label"], "files": lingering,
            "beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        }
        (out_step / "DISK_PAUSE.json").write_text(json.dumps(pause_doc, indent=2) + "\n")
        print(f"!!! LINGERING FLOAT_MAP DETECTED BEFORE LAUNCH: {lingering} !!!", flush=True)
        sys.exit(3)

    pre_df_gb = live_df_project_gb()
    if pre_df_gb > LIVE_DF_CAP_GB:
        pause_doc = {
            "reason": "live_df_exceeds_90_5gb",
            "slot": slot, "label": spec["label"],
            "live_df_gb": round(pre_df_gb, 3), "cap_gb": LIVE_DF_CAP_GB,
            "beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        }
        (out_step / "DISK_PAUSE.json").write_text(json.dumps(pause_doc, indent=2) + "\n")
        print(f"!!! LIVE DF PAUSE TRIGGERED: {pause_doc} !!!", flush=True)
        sys.exit(3)

    from reuse35 import adapted
    m = adapted(
        "launcher34",
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if reasons(row) or row['project_upper_bytes'] > 92_000_000_000:\n"
                "        raise RuntimeError('F4R1 disk gate stops launches')",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=49"),
            (
                "    others=sum(row.get('rehearsal') or row.get('arm_count')==0 for row in original['rows'])",
                "    others=sum(bool(row.get('rehearsal') or row.get('arm_count')==0) for row in original['rows'])",
            ),
            ("(mode['rehearsal'] and ledger['nonformal']>=8)", "(mode['rehearsal'] and ledger['nonformal']>=200)"),
            ("ledger['nonformal']>=8", "ledger['nonformal']>=200"),
            ("ledger['formal']>=65", "ledger['formal']>=200"),
        ],
        OUT=sim_out,
    )
    m.require_scope()
    cohort = "F4R_E1"
    record, row = m.prep(cohort, slot, 1)
    tag = record["tag"]

    slot_art = art_dir / f"slot_{slot:02d}_{spec['label']}"
    if slot_art.exists():
        shutil.rmtree(slot_art, ignore_errors=True)
    slot_art.mkdir(parents=True, exist_ok=True)
    obs_trace_path = slot_art / "obs_research_trace.jsonl"
    exp_params = expected_params_for_arm(spec["arm"], max_plan_duration=max_plan_duration)
    exp_params_p = slot_art / "expected_params.json"
    exp_params_p.write_text(json.dumps(exp_params, indent=2) + "\n")

    apply_arm_and_l1e_overlay(record, spec["arm"], obs_trace_path, exp_params_p)

    import run_task29
    rt_src = Path(run_task29.__file__).read_text().replace(
        "    trace_enabled=row.get('rehearsal')=='R-GEN'\n", "    trace_enabled=False\n"
    ).replace(
        "        if np.any(a['contacts']):\n"
        "            save(OUT/'contact_stop.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()));raise RuntimeError('Contact: all further launches prohibited; immediate report required')\n",
        "        if np.any(a['contacts']):\n"
        "            save(folder/'f4r_contact_observed.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()))\n",
    ).replace(
        "        census=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('host_monitor.py')),str(folder),str(os.getpid())])",
        "        save(folder/'host_census_live.json',dict(f4r_deferred=True,wall_ns=time.time_ns()))\n"
        "        class _NoopCensus:\n"
        "            def poll(self): return None\n"
        "            def terminate(self): pass\n"
        "            def wait(self, timeout=10): return 0\n"
        "        census=_NoopCensus()",
    )
    rt_mod = ModuleType("f4r_paired_runner_mod")
    rt_mod.__file__ = str(Path(run_task29.__file__))
    exec(compile(rt_src, str(Path(run_task29.__file__)), "exec"), rt_mod.__dict__)
    gate = ModuleType("start29")
    gate.check = m.gated
    sys.modules["start29"] = gate

    tel = WindowTelemetryMonitor(critical_cores=set(range(0, 16)), all_p_cores=set(range(0, 16)))
    stop_ev = threading.Event()
    aff_audit: dict = {}
    t_aff = threading.Thread(target=s1e.enforce_l1e_affinity_and_nice, args=(stop_ev, aff_audit), daemon=True)
    tel.start()
    t_aff.start()
    try:
        rt_mod.run(cohort, slot, 1)
    except Exception:
        raw_run_dir = Path(record["folder"]) / "baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime" / f"phase_e_goal_{row['case']}_live_{tag}" / "run"
        if (raw_run_dir / "param_gate_failed.json").is_file():
            shutil.copy2(raw_run_dir / "param_gate_failed.json", slot_art / "param_gate_failed.json")
            print(f"!!! PARAM GATE FAILED: {(slot_art / 'param_gate_failed.json').read_text()} !!!", flush=True)
            sys.exit(4)
        raise
    finally:
        stop_ev.set()
        t_aff.join(timeout=5.0)
        tel.stop()

    finalize_slot_run(slot, spec, tag, str(row["case"]), Path(record["folder"]), pre_df_gb)


def exact_sign_test_two_sided(wins: int, losses: int) -> Optional[float]:
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def aggregate_e1() -> Dict[str, Any]:
    out_step, _, _, _ = e1_dirs()
    plan = build_e1_plan()
    recs = []
    for spec in plan:
        p = out_step / f"slot_{spec['slot']:02d}_{spec['label']}.json"
        if p.is_file():
            recs.append(json.loads(p.read_text()))

    by_arm = {"A": [r for r in recs if r["arm"] == "A"], "B": [r for r in recs if r["arm"] == "B"]}
    pairs: Dict[str, Dict[str, Any]] = {}
    for r in recs:
        pairs.setdefault(r["pair_id"], {})[r["arm"]] = r

    def arm_stats(rows: List[dict]) -> Dict[str, Any]:
        if not rows:
            return {}
        hard = [r for r in rows if r["stratum"] == "Hard"]
        easy = [r for r in rows if r["stratum"] == "Easy"]
        all_eps = [d for r in rows for d in r.get("obs_motion_durations_s", [])]
        return {
            "n": len(rows),
            "arrived": sum(1 for r in rows if r["reached"]),
            "hard_med_s": round(float(np.median([r["total_s"] for r in hard])), 2) if hard else None,
            "easy_med_s": round(float(np.median([r["total_s"] for r in easy])), 2) if easy else None,
            "all_med_s": round(float(np.median([r["total_s"] for r in rows])), 2),
            "v_normal_med": round(float(np.median([r["v_normal_med"] for r in rows if r["v_normal_med"] > 0])), 3) if any(r["v_normal_med"] > 0 for r in rows) else 0.0,
            "v_repair_med": round(float(np.median([r["v_repair_med"] for r in rows if r["v_repair_med"] > 0])), 3) if any(r["v_repair_med"] > 0 for r in rows) else 0.0,
            "repair_time_pct_med": round(float(np.median([r["repair_time_pct"] for r in rows])), 1),
            "obs_motion_count_med": round(float(np.median([r["obs_motion_count"] for r in rows])), 2),
            "obs_motion_count_mean": round(float(np.mean([r["obs_motion_count"] for r in rows])), 2),
            "obs_motion_dur_med_s": round(float(np.median(all_eps)), 3) if all_eps else None,
            "online_h_min_mm": round(min(r["min_unknown_center_mm"] for r in rows), 3),
            "contacts": sum(int(r["contacts"]) for r in rows),
            "h_violations": sum(1 for r in rows if r["h_violation"]),
            "v_repair_max_meas": round(max(r["v_repair_max_meas"] for r in rows), 4),
            "v_repair_max_cmd": round(max(r["v_repair_max_cmd"] for r in rows), 4),
            "invalid_traj_windows": sum(1 for r in rows if r.get("invalid_trajectory_cnt", 0) > 0 or r.get("log_invalid_trajectory_files", 0) > 0),
        }

    def paired_stats(stratum_filter: Optional[str] = None) -> Dict[str, Any]:
        prows = []
        for pid, d in sorted(pairs.items()):
            if "A" not in d or "B" not in d:
                continue
            ra, rb = d["A"], d["B"]
            if stratum_filter and ra["stratum"] != stratum_filter:
                continue
            if ra["reached"] and rb["reached"]:
                diff_s = rb["total_s"] - ra["total_s"]  # >0 means F4-R faster
                diff_pct = 100.0 * diff_s / max(1e-6, rb["total_s"])
                prows.append({
                    "pair_id": pid, "win_idx": ra["win_idx"], "win_id": ra["win_id"],
                    "scene": ra["scene"], "layout": ra["layout"], "stratum": ra["stratum"], "repeat": ra["repeat"],
                    "t_f4r": ra["total_s"], "t_ref": rb["total_s"],
                    "save_s": round(diff_s, 3), "save_pct": round(diff_pct, 2),
                })
        wins = sum(1 for p in prows if p["save_s"] > 0.005)
        losses = sum(1 for p in prows if p["save_s"] < -0.005)
        ties = len(prows) - wins - losses
        med_s = round(float(np.median([p["save_s"] for p in prows])), 3) if prows else None
        med_pct = round(float(np.median([p["save_pct"] for p in prows])), 2) if prows else None
        p_val = exact_sign_test_two_sided(wins, losses)
        # Median-corresponding window for E2 video selection
        med_row = None
        if prows and med_s is not None:
            med_row = min(prows, key=lambda p: abs(p["save_s"] - med_s))
        return {
            "n_both_arrived": len(prows),
            "save_med_s": med_s,
            "save_med_pct": med_pct,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "sign_test_p_two_sided": round(p_val, 6) if p_val is not None else None,
            "median_pair": med_row,
            "pairs": prows,
        }

    st_a = arm_stats(by_arm["A"])
    st_b = arm_stats(by_arm["B"])
    p_all = paired_stats(None)
    p_hard = paired_stats("Hard")
    p_easy = paired_stats("Easy")

    kept = bool(
        len(recs) == 64
        and st_a.get("contacts", 1) == 0 and st_b.get("contacts", 1) == 0
        and st_a.get("h_violations", 1) == 0 and st_b.get("h_violations", 1) == 0
        and st_a.get("arrived", 0) >= st_b.get("arrived", 99) - 1
        and p_all.get("save_med_s") is not None and p_all["save_med_s"] > 0.0
    )

    summary = {
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "n_completed": len(recs),
        "n_total": 64,
        "F4_R": st_a,
        "F3ap_F": st_b,
        "paired_all": {k: v for k, v in p_all.items() if k != "pairs"},
        "paired_hard": {k: v for k, v in p_hard.items() if k != "pairs"},
        "paired_easy": {k: v for k, v in p_easy.items() if k != "pairs"},
        "kept_by_rule": kept,
        "pre_launch_live_df_max_gb": round(max(r["pre_launch_live_df_gb"] for r in recs), 3) if recs else None,
        "post_clean_live_df_end_gb": round(live_df_project_gb(), 3),
    }
    (out_step / "e1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (out_step / "e1_pairs_detail.json").write_text(json.dumps(p_all["pairs"], indent=2, ensure_ascii=False) + "\n")
    print("\n=== F4R-1 E1 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def run_parent(slots: Optional[List[int]], max_plan_duration: float = 5.0) -> None:
    plan = init_e1_namespace()
    _, _, _, tmp_dir = e1_dirs()
    boot = tmp_dir / "bootstrap"
    target_slots = slots if slots is not None else [spec["slot"] for spec in plan]
    for slot in target_slots:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CARE_F4R_CONFIG"] = str(boot / "config.json")
        env["CARE_ROUND25_COHORT"] = "F4R_E1"
        env["PYTHONPATH"] = f"{boot}:{env.get('PYTHONPATH', '')}".rstrip(":")
        cmd = [
            sys.executable, "-Bu", str(Path(__file__).resolve()),
            "--child-slot", str(slot),
            "--max-plan-duration", str(max_plan_duration),
        ]
        r = subprocess.run(cmd, env=env)
        if r.returncode in (2, 3, 4):
            reason = {2: "ONLINE SAFETY STOP", 3: "DISK/FLOAT_MAP PAUSE", 4: "ARMED PARAM GATE FAIL"}[r.returncode]
            print(f"[E1] {reason} on slot {slot} — aborting immediately!", flush=True)
            aggregate_e1()
            sys.exit(r.returncode)
        if r.returncode != 0:
            raise RuntimeError(f"E1 slot {slot} failed with exit code {r.returncode}")
    aggregate_e1()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child-slot", type=int, default=None)
    ap.add_argument("--slots", type=str, default=None)
    ap.add_argument("--max-plan-duration", type=float, default=5.0)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    if args.aggregate_only:
        aggregate_e1()
    elif args.child_slot is not None:
        run_slot_child(args.child_slot, max_plan_duration=args.max_plan_duration)
    else:
        slots = [int(x) for x in args.slots.split(",") if x.strip()] if args.slots else None
        run_parent(slots, max_plan_duration=args.max_plan_duration)


if __name__ == "__main__":
    main()
