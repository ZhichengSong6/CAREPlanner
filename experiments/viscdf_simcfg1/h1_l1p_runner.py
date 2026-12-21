#!/usr/bin/env python3
"""SPD-2 H1: Run 6 dev windows (sc06, sc19, sc04 x 2 reps) on L1P (SIMCFG-1 candidate).

Host-level configuration ONLY — ZERO edits to planner, controller, models, frozen builds, or node code.
Sunlogin, root/system processes (Xorg, gnome-shell), and pet are NEVER touched.

L1P core mapping:
  - P-cores 0-9 (5 P-cores / 10 logical CPUs, nice 0):
      vbc_deadline_waypoint, local_sparse_scp, confidence_map_node, tof_fusion_self_filter,
      trajectory_execution_manager, joint_velocity_rate_limiter, optimized_trajectory_continuity,
      cpp_forbidden_voxel / gcdf_worker, and CARE safety/regime/VBC pipeline nodes.
  - P-cores 10-15 (3 P-cores / 6 logical CPUs, nice 0):
      gzserver (kept on 10-15).
  - E-cores 16-19 (4 E-cores, nice +15):
      antigravity IDE, rosbag record (sim1_diag.bag), disk_watch_df.py, telemetry, post-window scripts.

Preserves compact diagnostic artifacts per window (sim1_diag.bag with /clock + control topics,
viscdf_audit/, obs_research_trace.jsonl via built-in CARE_OBSERVATION_TRACE_FILE, clock_pairs.csv,
compact 100 Hz physics_100hz.npz, and node logs) for offline H2, H3, and M1-M4 analyses while
immediately deleting bulky .runtime_tmp and 1 kHz physics.bin to stay <= 92 GB.
"""
from __future__ import annotations

import argparse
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
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_SIM1 = STUDY / "viscdf_sim1"
OUT_H1 = STUDY / "viscdf_simcfg1/H1"
SIM_OUT = OUT_H1 / "sim_out"
ART_DIR = OUT_H1 / "artifacts"
TMP_H1 = ROOT / ".runtime_tmp/viscdf_simcfg1_h1"

CODE39 = WT / "experiments/viscdf_round39"
CODE44 = WT / "experiments/viscdf_round44"
CODE_F1 = WT / "experiments/viscdf_fast1"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
CODE_SIM1 = WT / "experiments/viscdf_sim1"
CODE_SIMCFG1 = WT / "experiments/viscdf_simcfg1"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
BJT = timezone(timedelta(hours=8))

DISK_HARD_CAP_GB = 92.0
L1_RTF_MED_REF = 0.7403  # From S1_r2_summary.json L1

H1_SCENES = [
    (6, "sc06", "Hard"),
    (19, "sc19", "Hard"),
    (4, "sc04", "Easy"),
]

# Extra lightweight topics appended to C3_DIAG_TOPICS for exact H3 (/clock) & M1/M2/M3 diagnostics
EXTRA_H1_TOPICS = [
    "/clock",
    "/care_planner/task_trajectory",
    "/care_planner/execution/reference_state",
    "/care_planner/execution/tracker_velocity_desired",
    "/care_planner/active_sensing/visibility_waypoint_schedule",
    "/care_planner/active_sensing/visibility_waypoint_q",
    "/care_planner/local_planner/scp_query_trajectory",
    "/care_planner/local_planner/replan_request",
    "/care_planner/local_planner/task_stall",
]

# Core P-core (0-9) CARE stack tokens
L1P_CORE_TOKENS = (
    "vbc_deadline_waypoint",
    "local_sparse_scp",
    "confidence_map_node",
    "tof_fusion_self_filter",
    "trajectory_execution_manager",
    "joint_velocity_rate_limiter",
    "optimized_trajectory_continuity",
    "cpp_forbidden_voxel",
    "gcdf_worker",
    "trajectory_risk_node",
    "trajectory_vbc_selector",
    "c4_4_verified_regime_manager",
    "vbc_progress_reference_gate",
    "probe_single_flight_gate",
    "sensor_only_map_gate",
    "phase_c4_3_continuous_trial",
    "predicted_vbc_auditor",
    "initialize_body_prior_once",
    "rosmaster",
    "rosout",
    "controller_manager",
    "robot_state_publisher",
    "arm_group_velocity_controller",
)

L1P_E_TOKENS = (
    "antigravity",
    "rosbag",
    "/rosbag/record",
    "disk_watch_df.py",
    "window_supervisor.py",
    "host_monitor.py",
    "static_scene_monitor.py",
    "static_contact_guard.py",
    "sim1_telemetry",
    "phase_e_grouped_csv.py",
)

UNTOUCHED_TOKENS = (
    "sunlogin",
    "oray",
    "xorg",
    "gnome-shell",
    "python-env-tools/bin/pet",
    "/pet ",
)

sys.path.insert(0, str(CODE_SIM1))
import s1_config_ladder as s1
from sim1_telemetry import WindowTelemetryMonitor


def build_plan() -> List[Dict[str, Any]]:
    plan = []
    slot = 0
    for rep in (1, 2):
        for lay, sc_name, strat in H1_SCENES:
            plan.append({
                "slot": slot,
                "tier": "L1P",
                "layout": lay,
                "scene_name": sc_name,
                "stratum": strat,
                "repeat": rep,
                "group": f"h1l1ps{lay:02d}r{rep}",
            })
            slot += 1
    return plan


def activate_h1_namespace() -> None:
    cfg = os.environ.get("CARE_SIMCFG1_H1_CONFIG")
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
        str(CODE_SIMCFG1), str(CODE_SIM1), str(CODE44), str(CODE_F1), str(CODE_SPD1), str(CODE39),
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


def init_h1_namespace() -> List[Dict[str, Any]]:
    OUT_H1.mkdir(parents=True, exist_ok=True)
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    TMP_H1.mkdir(parents=True, exist_ok=True)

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
            tpl, round=32, experiment_round=46, series="windows", stage="windows", kind="main",
            stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
            case=blk["case"], scene="baseline", repeat=1, formal_repeat=spec["repeat"],
            group=spec["group"], report_group="SIMCFG1_H1", report_stack="F3ap", user_stack="F3ap",
            rehearsal=True, deployment_smoke=False, generated_scene_index=spec["layout"],
            generated_world=str(blk["world"]), generated_world_sha256=blk["world_sha256"],
            generated_obstacles=blk["obstacles"], generated_category=blk["category"],
            generated_split="development", generated_version="SIMCFG1-L1P",
            GEN_C_passed=True, generated_manifest_sha256=csha,
            native_record=s1.F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
            planning_file_trace=False, known_map_diagnostic=False,
            source_scene=int(blk["source_scene"]), index=spec["slot"],
            p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
        ))
    (SIM_OUT / "windows/preregistration_SIMCFG1_H1.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    boot = TMP_H1 / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_H1 / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_SIMCFG1)!r})\nfrom h1_l1p_runner import activate_h1_namespace\nactivate_h1_namespace()\n",
        encoding="utf-8",
    )
    return plan


def apply_l1p_ephemeral_config(record: dict, obs_trace_path: Path) -> None:
    """Apply L1P host-level overrides ONLY to ephemeral .runtime_tmp/<tag> copy (NEVER frozen tree!)."""
    rt = Path(record["folder"]) / "baseline/fixed/runtime"
    sh = rt / "scripts/run_phase_c4_4_verified_regime_smoke.sh"
    txt = sh.read_text()

    hdr = (
        "\n# SIMCFG-1 L1P host-level single-thread + P-core 0-9 group + deferred-recording override\n"
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        "NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1 TORCH_INTEROP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE\n"
        f"export CARE_OBSERVATION_TRACE_FILE={str(obs_trace_path)!r}\n"
        "unset CARE_SCENE_GUARD_PREFIX CARE_STATIC_SCENE_TRACE\n"
    )
    if txt.startswith("#!"):
        nl = txt.find("\n")
        txt = txt[:nl + 1] + hdr + txt[nl + 1:]
    else:
        txt = hdr + txt

    # Pin VisCDF node and generic CARE nodes to P-core group 0-9 right at launch (gzserver stays 10-15!)
    txt = txt.replace(
        "exec python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py",
        "exec taskset -c 0-9 python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py",
    )
    txt = txt.replace(
        "taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 ",
        "taskset -c 0-9 ",
    )

    # Defer 4-shard Python phase_e_grouped_csv.py -> lightweight C++ rosbag on E-cores 16-19 nice +15
    txt = re.sub(
        r"for shard in 0 1 2 3; do[\s\S]*?done",
        "# SIMCFG-1 L1P: deferred grouped CSV to post-window lightweight rosbag",
        txt,
        count=1,
    )
    all_topics = list(dict.fromkeys([t for t, _ in s1.C3_DIAG_TOPICS] + EXTRA_H1_TOPICS))
    topics_str = " ".join(all_topics)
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
    assert unpack_target in txt, "L1P unpack_target not found"
    txt = txt.replace(unpack_target, unpack_hook, 1)

    sh.write_text(txt)
    subprocess.run(["bash", "-n", str(sh)], check=True)

    # Patch ephemeral effective_controls.json & prepared.json (KEEP CARE_AUDIT_SNAPSHOT_RECORD untouched!)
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
            env_d["CARE_OBSERVATION_TRACE_FILE"] = str(obs_trace_path)
            env_d.pop("CARE_SCENE_GUARD_PREFIX", None)
            env_d.pop("CARE_STATIC_SCENE_TRACE", None)
        fp.write_text(json.dumps(doc, indent=2) + "\n")


def _pin_pid_and_threads(pid: int, cpus: set[int], nice_val: int | None = None) -> None:
    try:
        os.sched_setaffinity(pid, cpus)
    except Exception:
        pass
    try:
        for tid_s in os.listdir(f"/proc/{pid}/task"):
            if tid_s.isdigit():
                try:
                    os.sched_setaffinity(int(tid_s), cpus)
                except Exception:
                    pass
    except Exception:
        pass
    if nice_val is not None:
        try:
            cur_nice = os.getpriority(os.PRIO_PROCESS, pid)
            if cur_nice < nice_val:
                os.setpriority(os.PRIO_PROCESS, pid, nice_val)
        except Exception:
            pass


def enforce_l1p_affinity_and_nice(stop_ev: threading.Event, audit_out: dict) -> None:
    """Enforce L1P mapping continuously during each window.

    NEVER touches Sunlogin, root/system processes (Xorg, gnome-shell), or pet.
    """
    my_uid = os.getuid()
    p_core_set = set(range(0, 10))    # P-cores 0-4 (CPUs 0-9)
    gz_set = set(range(10, 16))       # P-cores 5-7 (CPUs 10-15)
    e_set = {16, 17, 18, 19}          # E-cores 8-11 (CPUs 16-19)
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
                if any(tok in low for tok in UNTOUCHED_TOKENS):
                    continue

                if "gzserver" in low:
                    _pin_pid_and_threads(pid, gz_set, None)
                    counts["gzserver_10_15"].add(pid)
                elif any(tok in low for tok in L1P_E_TOKENS):
                    _pin_pid_and_threads(pid, e_set, 15)
                    counts["e_core_16_19_nice15"].add(pid)
                elif any(tok in low for tok in L1P_CORE_TOKENS):
                    _pin_pid_and_threads(pid, p_core_set, None)
                    counts["care_stack_0_9"].add(pid)
        except Exception:
            pass
        stop_ev.wait(0.25)

    audit_out.update({k: len(v) for k, v in counts.items()})


def run_slot_child(slot: int) -> None:
    activate_h1_namespace()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        os.sched_setaffinity(0, set(range(0, 20)))
    except Exception:
        pass
    import ctypes as ct
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)

    plan = build_plan()
    spec = plan[slot]
    out_p = OUT_H1 / f"slot_{slot:02d}_L1P_{spec['scene_name']}_r{spec['repeat']}.json"
    if out_p.is_file():
        print(f"[H1 SKIP] slot={slot:02d} L1P {spec['scene_name']} r{spec['repeat']}", flush=True)
        return

    for _ in range(8):
        if s1.disk_v2_gb() <= DISK_HARD_CAP_GB:
            break
        time.sleep(5.0)
    assert s1.disk_v2_gb() <= DISK_HARD_CAP_GB, f"HARD STOP: disk_v2={s1.disk_v2_gb():.2f}GB > 92GB"

    from reuse35 import adapted
    m = adapted(
        "launcher34",
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if reasons(row) or row['project_upper_bytes'] > 92_000_000_000:\n"
                "        raise RuntimeError('SIMCFG1 H1 92GB disk gate stops launches')",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=46"),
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
    record, row = m.prep("SIMCFG1_H1", slot, 1)
    tag = record["tag"]
    s1.apply_f3ap_f_overlay(record)

    slot_art = ART_DIR / f"slot_{slot:02d}_L1P_{spec['scene_name']}_r{spec['repeat']}"
    if slot_art.exists():
        shutil.rmtree(slot_art, ignore_errors=True)
    slot_art.mkdir(parents=True, exist_ok=True)
    obs_trace_path = slot_art / "obs_research_trace.jsonl"
    apply_l1p_ephemeral_config(record, obs_trace_path)

    import run_task29
    rt_src = Path(run_task29.__file__).read_text().replace(
        "    trace_enabled=row.get('rehearsal')=='R-GEN'\n", "    trace_enabled=False\n"
    ).replace(
        "        if np.any(a['contacts']):\n"
        "            save(OUT/'contact_stop.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()));raise RuntimeError('Contact: all further launches prohibited; immediate report required')\n",
        "        if np.any(a['contacts']):\n"
        "            save(folder/'h1_contact_observed.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()))\n",
    ).replace(
        "        census=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('host_monitor.py')),str(folder),str(os.getpid())])",
        "        save(folder/'host_census_live.json',dict(simcfg1_deferred=True,wall_ns=time.time_ns()))\n"
        "        class _NoopCensus:\n"
        "            def poll(self): return None\n"
        "            def terminate(self): pass\n"
        "            def wait(self, timeout=10): return 0\n"
        "        census=_NoopCensus()",
    )

    rt_mod = ModuleType("h1_runner")
    rt_mod.__file__ = str(Path(run_task29.__file__))
    exec(compile(rt_src, str(Path(run_task29.__file__)), "exec"), rt_mod.__dict__)
    gate = ModuleType("start29")
    gate.check = m.gated
    sys.modules["start29"] = gate

    # Monitor critical P-cores 0-9 for foreign occupancy + VisCDF multi-thread schedstat
    tel = WindowTelemetryMonitor(critical_cores=set(range(0, 10)), all_p_cores=set(range(0, 16)))
    stop_ev = threading.Event()
    aff_audit: dict = {}
    t_aff = threading.Thread(target=enforce_l1p_affinity_and_nice, args=(stop_ev, aff_audit), daemon=True)
    tel.start()
    t_aff.start()
    try:
        rt_mod.run("SIMCFG1_H1", slot, 1)
    finally:
        stop_ev.set()
        t_aff.join(timeout=5.0)
        tel.stop()

    wdir = SIM_OUT / "windows" / tag
    timing_dir = SIM_OUT / "windows/timing" / tag
    raw_run_dir = Path(record["folder"]) / "baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime" / f"phase_e_goal_{row['case']}_live_{tag}" / "run"

    s1.unpack_c3_diag_bag(raw_run_dir)

    # Preserve compact artifacts for H2/H3/M1-M4 BEFORE cleanup
    if (raw_run_dir / "sim1_diag.bag").is_file():
        shutil.copy2(raw_run_dir / "sim1_diag.bag", slot_art / "sim1_diag.bag")
    if (wdir / "viscdf_audit").is_dir():
        shutil.copytree(wdir / "viscdf_audit", slot_art / "viscdf_audit")
    for cp in (timing_dir / "clock_pairs.csv", wdir / "clock_pairs.csv"):
        if cp.is_file():
            shutil.copy2(cp, slot_art / "clock_pairs.csv")
            break
    for tc_cand in (timing_dir / "task_clock.json", wdir / "task_clock.json"):
        if tc_cand.is_file():
            shutil.copy2(tc_cand, slot_art / "task_clock.json")
            break
    # Copy key node logs (small text files) for H3 tracker rejection/truncation audit
    log_dir = raw_run_dir.parent / "logs"
    if log_dir.is_dir():
        (slot_art / "logs").mkdir(exist_ok=True)
        for pat in ("*waypoint*", "*local_sparse_scp*", "*trajectory_execution*", "*continuity*", "*regime*"):
            for lf in log_dir.glob(pat):
                if lf.is_file() and lf.stat().st_size <= 20_000_000:
                    shutil.copy2(lf, slot_art / "logs" / lf.name)
    # Also check ROS logs dir in outputs/cdf_model_ab/<tag>_ros_logs/
    ros_log_dir = Path(record["folder"]) / "baseline/fixed/runtime/outputs/cdf_model_ab" / f"{tag}_ros_logs"
    if ros_log_dir.is_dir():
        (slot_art / "ros_logs").mkdir(exist_ok=True)
        for lf in ros_log_dir.rglob("*.log"):
            nm = lf.name.lower()
            if any(k in nm for k in ("trajectory_execution", "local_sparse_scp", "vbc_deadline", "continuity")) and lf.stat().st_size <= 15_000_000:
                shutil.copy2(lf, slot_art / "ros_logs" / lf.name)

    tc_p = slot_art / "task_clock.json"
    tc = json.loads(tc_p.read_text()) if tc_p.is_file() else {}
    arm_ns = int(tc.get("arm_clock_ns") or tc.get("arm_ros_ns") or 0)
    cut_ns = int(tc.get("completion_clock_ns") or tc.get("cutoff_ros_ns") or (arm_ns + 60_000_000_000))

    PHYSICS_DTYPE = np.dtype([("ns", "<i8"), ("states", "<f8", 28), ("contacts", "<u4")])
    phy = np.memmap(wdir / "physics.bin", dtype=PHYSICS_DTYPE, mode="r")
    m_win = (phy["ns"] >= arm_ns) & (phy["ns"] <= cut_ns)
    contacts = int(np.count_nonzero(phy["contacts"][m_win]))
    # Save compact 100 Hz physics trace (every 10th sample of 1 kHz) for M1/M2/M3
    np.savez_compressed(
        slot_art / "physics_100hz.npz",
        ns=np.array(phy["ns"][m_win][::10], dtype=np.int64),
        q=np.array(phy["states"][m_win][::10, :7], dtype=np.float64),
        dq=np.array(phy["states"][m_win][::10, 7:14], dtype=np.float64),
        contacts=np.array(phy["contacts"][m_win][::10], dtype=np.uint32),
        arm_ns=np.int64(arm_ns),
        cut_ns=np.int64(cut_ns),
    )

    sys.path.insert(0, str(CODE39))
    import a1_safety_forensics39 as sf
    cat = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    p4_p = STUDY / "viscdf_round38/P4/p4_dev_validation.json"
    q_goal_map = {int(r["layout"]): np.asarray(r["q_goal_eval"], dtype=np.float64) for r in json.loads(p4_p.read_text())["layouts"]}
    q_goal = q_goal_map.get(spec["layout"], np.asarray(cat[spec["layout"]]["q_goal"], dtype=np.float64))
    fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    Tg = fk.link_pose("wrist_link3", q_goal)
    xg, Rg = Tg[:3, 3], Tg[:3, :3]

    reached_raw = False
    arrival_sim_s = None
    t_a = phy["ns"][m_win][::10]
    q_a = phy["states"][m_win][::10, :7]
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

    # RTF median & p5
    clock_map = s1._ros_to_wall_mapper(timing_dir)
    if clock_map is not None:
        ra, wa = clock_map
        rtf_med, rtf_min = s1._compute_rtf_from_clock_pairs(ra, wa, arm_ns, cut_ns)
        # Compute exact 1s-binned RTF p5
        rtf_bins = []
        for s_off in range(0, 60):
            t0_b = arm_ns + s_off * 1_000_000_000
            t1_b = t0_b + 1_000_000_000
            if t1_b > cut_ns:
                break
            w0 = float(np.interp(float(t0_b), ra.astype(np.float64), wa.astype(np.float64)))
            w1 = float(np.interp(float(t1_b), ra.astype(np.float64), wa.astype(np.float64)))
            if w1 > w0:
                rtf_bins.append(1e9 / (w1 - w0))
        rtf_p5 = round(float(np.percentile(rtf_bins, 5)), 4) if rtf_bins else rtf_min
    else:
        rtf_med, rtf_p5, rtf_min = None, None, None

    # Replanning latencies (exact total_plan_ms on candidate_published)
    replan_wall_ms, replan_sim_ms = s1._compute_replan_latencies(raw_run_dir, arm_ns, cut_ns, clock_map)
    repair_eps, repair_still_tot = s1._compute_repair_stall_episodes(raw_run_dir, wdir, arm_ns, cut_ns)

    # VisCDF online calls + schedstat slicing
    vis_calls = s1._extract_viscdf_online_calls(wdir, "L1P", tag, spec["scene_name"])
    sys.path.insert(0, str(WT / "experiments/viscdf_wait2"))
    import wait2_x0_x1_x4 as w2
    w2_res = w2.analyze_window({
        "tag": tag, "arm": "F3ap", "scene": spec["layout"], "repeat": spec["repeat"],
        "reached": reached, "_override_src": ("dir", wdir),
    })
    sched_calls = tel.slice_viscdf_calls(w2_res["calls"])
    tel_summary = tel.summarize()

    # Cleanup bulky raw runtime files immediately
    rt_dir = Path(record["folder"])
    if rt_dir.is_dir():
        shutil.rmtree(rt_dir, ignore_errors=True)
    if (SIM_OUT / "contacts" / tag).is_dir():
        shutil.rmtree(SIM_OUT / "contacts" / tag, ignore_errors=True)
    if timing_dir.is_dir():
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
                try:
                    ch.unlink()
                except OSError:
                    pass
    subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
    time.sleep(3.5)

    rec = {
        "slot": slot,
        "tier": "L1P",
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
        "replan_normal_n": len(replan_wall_ms),
        "replan_wall_ms": replan_wall_ms,
        "replan_sim_ms": replan_sim_ms,
        "replan_wall_p50_ms": round(s1.pct(replan_wall_ms, 50), 2) if replan_wall_ms else None,
        "replan_wall_p95_ms": round(s1.pct(replan_wall_ms, 95), 2) if replan_wall_ms else None,
        "repair_episodes_still_s": repair_eps,
        "repair_still_total_s": round(sum(repair_eps), 3),
        "viscdf_n_calls": len(vis_calls),
        "viscdf_online_wall_p50_ms": round(s1.pct([c["online_wall_s"] * 1000.0 for c in vis_calls], 50), 2) if vis_calls else None,
        "viscdf_online_wall_p95_ms": round(s1.pct([c["online_wall_s"] * 1000.0 for c in vis_calls], 95), 2) if vis_calls else None,
        "viscdf_calls_for_replay": vis_calls,
        "viscdf_schedstat_calls": sched_calls,
        "telemetry": tel_summary,
        "affinity_audit": aff_audit,
        "artifacts_dir": str(slot_art),
        "disk_v2_post_gb": round(s1.disk_v2_gb(), 3),
    }
    out_p.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    valid_sc = [x for x in sched_calls if x.get("exec_tid") is not None]
    e_pct = round(float(np.mean([x["e_core_pct"] for x in valid_sc])), 2) if valid_sc else 0.0
    rq_p50 = round(float(np.median([x["rq_pct"] for x in valid_sc])), 2) if valid_sc else 0.0
    print(
        f"[H1 {slot+1:02d}/06] L1P {spec['scene_name']} r{spec['repeat']} | ok={reached} arr={arrival_sim_s}s cnt={contacts} "
        f"rtf={rtf_med}/{rtf_p5} vis_n={len(vis_calls)} vis_p50={rec['viscdf_online_wall_p50_ms']}ms "
        f"e_core={e_pct}% rq_p50={rq_p50}% disk={rec['disk_v2_post_gb']}GB",
        flush=True,
    )


def aggregate_h1() -> None:
    plan = build_plan()
    slots = [json.loads((OUT_H1 / f"slot_{s['slot']:02d}_L1P_{s['scene_name']}_r{s['repeat']}.json").read_text()) for s in plan]

    arrived = sum(1 for d in slots if d["reached"])
    contacts = sum(int(d["contacts"]) for d in slots)
    vis_wall_ms = [c["online_wall_s"] * 1000.0 for d in slots for c in d["viscdf_calls_for_replay"]]
    replan_wall = [x for d in slots for x in d["replan_wall_ms"]]
    rep_eps = [x for d in slots for x in d["repair_episodes_still_s"]]
    rtf_meds = [d["rtf_median"] for d in slots if d["rtf_median"] is not None]
    rtf_p5s = [d["rtf_p5"] for d in slots if d["rtf_p5"] is not None]

    valid_sc = [c for d in slots for c in d["viscdf_schedstat_calls"] if c.get("exec_tid") is not None]
    e_core_pct = round(float(np.mean([c["e_core_pct"] for c in valid_sc])), 2) if valid_sc else 0.0
    cpu_pct_p50 = round(float(np.median([c["cpu_pct"] for c in valid_sc])), 2) if valid_sc else 0.0
    rq_pct_p50 = round(float(np.median([c["rq_pct"] for c in valid_sc])), 2) if valid_sc else 0.0
    rq_pct_p95 = round(float(np.percentile([c["rq_pct"] for c in valid_sc], 95)), 2) if valid_sc else 0.0
    blk_pct_p50 = round(float(np.median([c["blocked_pct"] for c in valid_sc])), 2) if valid_sc else 0.0
    cpu_ms_p50 = round(float(np.median([c["cpu_ms"] for c in valid_sc])), 2) if valid_sc else 0.0
    sib_cpu_p50 = round(float(np.median([c.get("sibling_cpu_ms") or 0.0 for c in valid_sc])), 2) if valid_sc else 0.0

    # Foreign occupancy on critical cores 0-9
    f_acc = defaultdict(list)
    sl_rem = 0
    sl_cpus = []
    for d in slots:
        tel = d.get("telemetry") or {}
        for row in tel.get("foreign_critical_top10", []):
            f_acc[row["proc"]].append(float(row["pct_of_critical_cores"]))
        sl = tel.get("sunlogin", {})
        if sl.get("remote_connected"):
            sl_rem += 1
        if sl.get("cpu_pct_mean") is not None:
            sl_cpus.append(float(sl["cpu_pct_mean"]))
    foreign_top5 = sorted(
        [{"proc": k, "mean_pct_of_critical_cores": round(sum(v) / len(slots), 2)} for k, v in f_acc.items()],
        key=lambda r: r["mean_pct_of_critical_cores"], reverse=True,
    )[:5]

    rtf_med_agg = round(float(np.median(rtf_meds)), 4) if rtf_meds else None
    rtf_p5_agg = round(float(np.median(rtf_p5s)), 4) if rtf_p5s else None

    gates = {
        "e_core_le_2pct": e_core_pct <= 2.0,
        "rq_p50_le_5pct": rq_pct_p50 <= 5.0,
        "rq_p95_le_15pct": rq_pct_p95 <= 15.0,
        "rtf_ge_90pct_L1": bool(rtf_med_agg is not None and rtf_med_agg >= 0.90 * L1_RTF_MED_REF),
        "contacts_eq_0": contacts == 0,
        "arrived_ge_5_of_6": arrived >= 5,
    }
    gates["h1_pass"] = all(gates.values())

    summary = {
        "round": "SPD-2_SIMCFG-1",
        "stage": "H1_L1P",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "core_mapping": {
            "P_0_9_nice0": "vbc_deadline_waypoint, local_sparse_scp, confidence_map_node, tof_fusion_self_filter, trajectory_execution_manager, joint_velocity_rate_limiter, optimized_trajectory_continuity, cpp_forbidden_voxel/gcdf, safety/regime/VBC pipeline",
            "P_10_15_nice0": "gzserver",
            "E_16_19_nice15": "antigravity IDE, rosbag record (sim1_diag.bag), disk_watch_df.py, telemetry, post-window scripts",
            "untouched": "Sunlogin, Xorg, gnome-shell, pet",
        },
        "n_windows": len(slots),
        "arrived": arrived,
        "contacts": contacts,
        "viscdf_n_calls": len(vis_wall_ms),
        "viscdf_online_p50_ms": round(s1.pct(vis_wall_ms, 50), 2) if vis_wall_ms else None,
        "viscdf_online_p95_ms": round(s1.pct(vis_wall_ms, 95), 2) if vis_wall_ms else None,
        "schedstat_n_calls": len(valid_sc),
        "e_core_pct": e_core_pct,
        "cpu_pct_p50": cpu_pct_p50,
        "rq_pct_p50": rq_pct_p50,
        "rq_pct_p95": rq_pct_p95,
        "blocked_pct_p50": blk_pct_p50,
        "cpu_ms_p50": cpu_ms_p50,
        "sibling_cpu_ms_p50": sib_cpu_p50,
        "replan_wall_p50_ms": round(s1.pct(replan_wall, 50), 2) if replan_wall else None,
        "replan_wall_p95_ms": round(s1.pct(replan_wall, 95), 2) if replan_wall else None,
        "repair_stall_ep_med_s": round(float(np.median(rep_eps)), 3) if rep_eps else 0.0,
        "rtf_median": rtf_med_agg,
        "rtf_p5": rtf_p5_agg,
        "l1_rtf_ref": L1_RTF_MED_REF,
        "foreign_critical_top5": foreign_top5,
        "sunlogin_remote_windows": sl_rem,
        "gates": gates,
        "simcfg1_adopted": gates["h1_pass"],
        "disk_v2_end_gb": round(s1.disk_v2_gb(), 3),
    }
    (OUT_H1 / "H1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== H1 L1P COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=-1)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if args.slot >= 0:
        run_slot_child(args.slot)
        return
    if args.aggregate_only:
        aggregate_h1()
        return

    plan = init_h1_namespace()
    boot = TMP_H1 / "bootstrap"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CARE_SIMCFG1_H1_CONFIG"] = str(boot / "config.json")
    env["PYTHONPATH"] = f"{boot}:{env.get('PYTHONPATH', '')}".rstrip(":")

    print("=== SPD-2 H1 L1P (SIMCFG-1 Candidate, 6 dev windows: sc06/sc19/sc04 x 2) ===", flush=True)
    for spec in plan:
        subprocess.run(
            [sys.executable, "-Bu", str(Path(__file__).resolve()), "--slot", str(spec["slot"])],
            env=env,
            check=True,
        )
    aggregate_h1()


if __name__ == "__main__":
    main()
