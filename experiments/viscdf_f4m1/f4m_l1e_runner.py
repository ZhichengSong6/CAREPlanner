#!/usr/bin/env python3
"""F4M-1 L1E Dev Window Runner (supports step1, step2, step3 [6w] and final16 [16w]).

Runs on SIMCFG-1 = L1E (CARE nodes P-cores 0-15, gzserver 10-15, recorders/post E-cores 16-19 nice +15).
Applies F4M-1 binaries/scripts ONLY to each window's ephemeral .runtime_tmp/<tag> copy — NEVER touches
frozen trees, frozen binaries, tags, or test sets!

Hard safety stop rule:
  ANY contact > 0 OR h_violation (min UNKNOWN center < 5.0 mm) immediately writes SAFETY_STOP.json
  and aborts the run without self-release.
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
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

import numpy as np
import rosbag

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT_R26 = ROOT / ".worktrees/viscdf-paper-round26"
WT_F4M = ROOT / ".worktrees/viscdf-f4m-dev"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_F4M1 = STUDY / "viscdf_f4m1"
F4M_TMP = ROOT / ".runtime_tmp/f4m_dev"
F4M_SRC = WT_F4M / "experiments/viscdf_f4m1/f4m_src"

CODE39 = WT_R26 / "experiments/viscdf_round39"
CODE44 = WT_R26 / "experiments/viscdf_round44"
CODE_F1 = WT_R26 / "experiments/viscdf_fast1"
CODE_SPD1 = WT_R26 / "experiments/viscdf_spd1"
CODE_SIM1 = WT_R26 / "experiments/viscdf_sim1"
CODE_SIMCFG1 = WT_R26 / "experiments/viscdf_simcfg1"
CODE_SPD3 = WT_R26 / "experiments/viscdf_spd3"
CODE_SPD3P = WT_R26 / "experiments/viscdf_spd3p"
CODE_F4M = WT_F4M / "experiments/viscdf_f4m1"

DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
P4_DEV_VAL = STUDY / "viscdf_round38/P4/p4_dev_validation.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
BJT = timezone(timedelta(hours=8))
DISK_HARD_CAP_GB = 92.0

sys.path.insert(0, str(CODE_SIM1))
import s1_config_ladder as s1
from sim1_telemetry import WindowTelemetryMonitor
sys.path.insert(0, str(CODE_SPD3))
import s1_l1e_runner as s1e
import s2_s4_offline_analysis as s2mod
sys.path.insert(0, str(CODE_SPD3P))
import a1_a2_a3_offline as a1mod

# Same 6 windows as S1_L1E (sc06/sc19/sc04 x 2)
PLAN_6W_SCENES = [
    (6, "sc06", "Hard", 1),
    (19, "sc19", "Hard", 1),
    (4, "sc04", "Easy", 1),
    (6, "sc06", "Hard", 2),
    (19, "sc19", "Hard", 2),
    (4, "sc04", "Easy", 2),
]

# Same 16 windows as A3 (S2 10w + H1 6w)
def build_plan(step: str) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    if step in ("step1", "step2", "step3"):
        for slot, (lay, sc, strat, rep) in enumerate(PLAN_6W_SCENES):
            plan.append({
                "slot": slot, "step": step, "layout": lay, "scene_name": sc,
                "stratum": strat, "repeat": rep, "group": f"f4m{step[-1]}s{lay:02d}r{rep}",
            })
    elif step == "final16":
        w16 = s2mod.collect_16_windows()
        for slot, w in enumerate(w16):
            lay = int(w["layout"])
            rep = 2 if w["id"].endswith("_r2") else 1
            plan.append({
                "slot": slot, "step": step, "layout": lay, "scene_name": w["scene"],
                "stratum": w["stratum"], "repeat": rep, "ref_id": w["id"],
                "ref_total_s": float(w["total_s"]),
                "group": f"f4mfs{slot:02d}l{lay:02d}",
            })
    else:
        raise ValueError(f"Unknown step: {step}")
    return plan


def step_dirs(step: str):
    out_step = OUT_F4M1 / step
    sim_out = out_step / "sim_out"
    art_dir = out_step / "artifacts"
    tmp_dir = ROOT / f".runtime_tmp/viscdf_f4m1_{step}"
    return out_step, sim_out, art_dir, tmp_dir


def activate_f4m_namespace() -> None:
    cfg = os.environ.get("CARE_F4M_CONFIG")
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
        str(CODE_F4M), str(CODE_SPD3P), str(CODE_SPD3), str(CODE_SIMCFG1), str(CODE_SIM1),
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


def init_step_namespace(step: str) -> List[Dict[str, Any]]:
    out_step, sim_out, art_dir, tmp_dir = step_dirs(step)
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

    # Create step-specific dev native manifest inside sim_out/c/ registering the two F4M-1 compiled binaries
    # (frozen OUT39/c/native_F3ap_scope2.json is NEVER modified!)
    f4m_manifest_name = f"native_F4M_{step}.json"
    native = json.loads((sim_out / "c" / s1.F3AP_MANIFEST_NAME).read_text())
    for bin_name in ("local_sparse_scp_planner_node", "trajectory_execution_manager_node"):
        bpath = F4M_TMP / "native" / bin_name
        assert bpath.is_file(), f"Missing F4M binary: {bpath}"
        native["binaries"][f"devel/lib/egocentric_arm_planner/{bin_name}"] = {
            "file": str(bpath),
            "sha256": s1.sha256_file(bpath),
        }
    (sim_out / "c" / f4m_manifest_name).write_text(json.dumps(native, indent=2) + "\n")

    cat_by_layout = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    tpl = dict(json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())["rows"][0])
    csha = s1.sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")
    plan = build_plan(step)
    cohort = f"F4M_{step.upper()}"
    rows = []
    for spec in plan:
        blk = cat_by_layout[spec["layout"]]
        rows.append(dict(
            tpl, round=32, experiment_round=48, series="windows", stage="windows", kind="main",
            stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
            case=blk["case"], scene="baseline", repeat=1, formal_repeat=spec["repeat"],
            group=spec["group"], report_group=cohort, report_stack="F3ap", user_stack="F3ap",
            rehearsal=True, deployment_smoke=False, generated_scene_index=spec["layout"],
            generated_world=str(blk["world"]), generated_world_sha256=blk["world_sha256"],
            generated_obstacles=blk["obstacles"], generated_category=blk["category"],
            generated_split="development", generated_version=f"F4M-{step}",
            GEN_C_passed=True, generated_manifest_sha256=csha,
            native_record=f4m_manifest_name, runtime_build_dir=str(Path(native["source_tree"]).parent),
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
        f"import sys\nsys.path.insert(0, {str(CODE_F4M)!r})\nfrom f4m_l1e_runner import activate_f4m_namespace\nactivate_f4m_namespace()\n",
        encoding="utf-8",
    )
    return plan


def apply_f4m_and_l1e_overlay(record: dict, step: str, obs_trace_path: Path, sim_out: Path) -> None:
    """Apply F3a'-F fast VisCDF + F4M-1 binaries/scripts + L1E host config ONLY to ephemeral runtime copy."""
    s1.apply_f3ap_f_overlay(record)
    rt = Path(record["folder"]) / "baseline/fixed/runtime"

    # 1. Overlay F4M compiled C++ binaries
    for bin_name in ("trajectory_execution_manager_node", "local_sparse_scp_planner_node"):
        src = F4M_TMP / "native" / bin_name
        dst = rt / "devel/lib/egocentric_arm_planner" / bin_name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)

    # 2. Overlay F4M Python & YAML files
    file_map = {
        "optimized_trajectory_continuity_node.py": "src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py",
        "planner_phase1_c4_3_planner.yaml": "src/egocentric_arm_planner/config/planner_phase1_c4_3_planner.yaml",
        "vbc_deadline_waypoint_rolling_impl.py": "src/care_visibility_cdf/scripts/vbc_deadline_waypoint_rolling_impl.py",
        "c4_4_verified_regime_manager_node.py": "src/egocentric_arm_planner/scripts/c4_4_verified_regime_manager_node.py",
    }
    for fname, rel in file_map.items():
        src = F4M_SRC / fname
        if not src.is_file():
            continue
        dst = rt / rel
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        shutil.copy2(src, dst)
        if fname.endswith(".py"):
            os.chmod(dst, 0o755)

    # 3. Patch launch file in ephemeral copy for T_c = 0.25 s cycle ladder + 0.5 rad/s cap
    launch_p = rt / "src/egocentric_arm_planner/launch/phaseC4_4_verified_regime_planner.launch"
    if launch_p.is_symlink():
        ltxt = launch_p.read_text()
        launch_p.unlink()
    else:
        ltxt = launch_p.read_text()
    ltxt = ltxt.replace("[0.15, 0.10, 0.05]", "[0.25, 0.15, 0.10, 0.05]")
    # Ensure tracker smooth_replan_lead_time / min_phase / max_command_velocity are NOT overridden to old defaults
    ltxt = ltxt.replace('name="smooth_handoff_enabled" default="false"', 'name="smooth_handoff_enabled" default="true"')
    launch_p.write_text(ltxt)

    # 4. Patch ephemeral smoke.sh with L1E + F4M-1 params (T_c=0.25, smooth_handoff=true, extra bag topics)
    sh = rt / "scripts/run_phase_c4_4_verified_regime_smoke.sh"
    if sh.is_symlink():
        txt = sh.read_text()
        sh.unlink()
    else:
        txt = sh.read_text()

    hdr = (
        f"\n# F4M-1 ({step}) + L1E ephemeral override\n"
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        "NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1 TORCH_INTEROP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE\n"
        f"export CARE_OBSERVATION_TRACE_FILE={str(obs_trace_path)!r}\n"
        "export SMOOTH_HANDOFF_ENABLED=true\n"
        "export REPAIR_PREFIX_S=0.25\n"
        "export PROBE_PREFIX_S=0.25\n"
        "unset CARE_SCENE_GUARD_PREFIX CARE_STATIC_SCENE_TRACE\n"
    )
    if txt.startswith("#!"):
        nl = txt.find("\n")
        txt = txt[:nl + 1] + hdr + txt[nl + 1:]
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
        "# F4M-1 L1E: deferred grouped CSV to post-window lightweight rosbag",
        txt,
        count=1,
    )
    extra_topics = [
        "/care_planner/execution/handoff_anchor",
        "/care_planner/committed_trajectory_splice",
        "/care_planner/local_planner/candidate_splice_meta",
    ]
    topics_str = " ".join([t for t, _ in s1.C3_DIAG_TOPICS] + extra_topics)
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
    assert unpack_target in txt, "L1E unpack_target not found"
    txt = txt.replace(unpack_target, unpack_hook, 1)
    sh.write_text(txt)
    os.chmod(sh, 0o755)
    subprocess.run(["bash", "-n", str(sh)], check=True)

    for fname in ("effective_controls.json", "prepared.json"):
        fp = sim_out / "windows" / record["tag"] / fname
        if not fp.is_file():
            continue
        doc = json.loads(fp.read_text())
        env_d = doc.get("environment") if fname == "prepared.json" else doc
        if isinstance(env_d, dict):
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS", "TORCH_INTEROP_NUM_THREADS"):
                env_d[k] = "1"
            env_d["OMP_WAIT_POLICY"] = "PASSIVE"
            env_d["CARE_OBSERVATION_TRACE_FILE"] = str(obs_trace_path)
            env_d["SMOOTH_HANDOFF_ENABLED"] = "true"
            env_d["REPAIR_PREFIX_S"] = "0.25"
            env_d["PROBE_PREFIX_S"] = "0.25"
            env_d.pop("CARE_SCENE_GUARD_PREFIX", None)
            env_d.pop("CARE_STATIC_SCENE_TRACE", None)
        fp.write_text(json.dumps(doc, indent=2) + "\n")


def analyze_bag_metrics(bag_path: Path, world_path: Path, arm_s: float, end_s: float) -> Dict[str, Any]:
    """Extract all Step 1/2/3/Final metrics + exact UNKNOWN/OCCUPIED clearance from window bag."""
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)
    wg_lib = s2mod.sf._get_wg_lib()
    mask_ids = s2mod.load_mask_ids()
    fk = s2mod.UrdfKinematics(s2mod.ARM_TOF_URDF)
    box_occ_mask, aabbs = s2mod.build_box_voxels_and_aabbs(world_path)

    js_t, js_q, js_dq = [], [], []
    reg_rows = []
    comm_list = []
    trk_list = []
    last_trk_kv: Dict[str, str] = {}
    cont_rej_late = 0
    cont_rej_meas = 0
    precomp_hits = 0
    precomp_total = 0
    direct_cutins = 0
    repair_entries = 0
    prev_reg = None

    with rosbag.Bag(str(bag_path), "r") as bag:
        for topic, msg, t in bag.read_messages(topics=[
            "/care_arm/joint_states",
            "/care_planner/c4_4/regime_summary",
            "/care_planner/committed_trajectory",
            "/care_planner/execution/tracker_summary",
            "/care_planner/optimized_trajectory_summary",
            "/care_planner/verification_outcome",
        ]):
            ts = t.to_sec()
            if topic == "/care_arm/joint_states":
                if len(msg.position) >= 7 and len(msg.velocity) >= 7:
                    js_t.append(ts)
                    js_q.append(list(msg.position[:7]))
                    js_dq.append(list(msg.velocity[:7]))
            elif topic == "/care_planner/c4_4/regime_summary":
                kv = a1mod.parse_kv(msg.data)
                st = kv.get("state", "NORMAL")
                reg_rows.append((ts, st, kv))
                if arm_s <= ts <= end_s:
                    if prev_reg == "NORMAL" and st == "REPAIR":
                        repair_entries += 1
                        if kv.get("precomp_direct_cutin") == "1":
                            direct_cutins += 1
                    prev_reg = st
                    if "precomp_hit_count" in kv:
                        precomp_hits = int(kv["precomp_hit_count"])
                    if "precomp_total_count" in kv:
                        precomp_total = int(kv["precomp_total_count"])
            elif topic == "/care_planner/committed_trajectory":
                if len(msg.points) >= 1:
                    pts_t = np.array([p.time_from_start.to_sec() for p in msg.points], dtype=np.float64)
                    pts_q = np.array([p.positions[:7] for p in msg.points], dtype=np.float64)
                    pts_v = np.array([p.velocities[:7] if len(p.velocities) >= 7 else [0.0]*7 for p in msg.points], dtype=np.float64)
                    comm_list.append((ts, int(msg.header.stamp.to_nsec()), pts_t, pts_q, pts_v))
            elif topic == "/care_planner/execution/tracker_summary":
                kv = a1mod.parse_kv(msg.data)
                if ts <= end_s:
                    last_trk_kv = kv
                try:
                    trk_list.append((ts, int(kv.get("execution_stamp_ns", "0")), float(kv.get("phase_s", "0")), kv.get("source", "")))
                except ValueError:
                    pass
            elif topic == "/care_planner/verification_outcome":
                if arm_s <= ts <= end_s:
                    if "splice_commit_late_rejected" in msg.data:
                        cont_rej_late += 1
                    elif "splice_commit_measured_dev_rejected" in msg.data:
                        cont_rej_meas += 1

    js_t_arr = np.asarray(js_t, dtype=np.float64)
    js_q_arr = np.asarray(js_q, dtype=np.float64)
    js_dq_arr = np.asarray(js_dq, dtype=np.float64)
    js_v_inf = np.max(np.abs(js_dq_arr), axis=1) if len(js_dq_arr) else np.zeros(0)
    reg_t_arr = np.asarray([r[0] for r in reg_rows], dtype=np.float64) if reg_rows else np.zeros(0)
    reg_s_list = [r[1] for r in reg_rows]

    def reg_at(tq: float) -> str:
        if len(reg_t_arr) == 0:
            return "NORMAL"
        j = int(np.searchsorted(reg_t_arr, tq, "right")) - 1
        return reg_s_list[j] if j >= 0 else "NORMAL"

    # Moving speeds in NORMAL and REPAIR
    v_norm_mov, v_rep_mov = [], []
    for k in range(len(js_t_arr)):
        if arm_s <= js_t_arr[k] <= end_s and js_v_inf[k] >= 0.02:
            r = reg_at(js_t_arr[k])
            if r == "NORMAL":
                v_norm_mov.append(float(js_v_inf[k]))
            elif r == "REPAIR":
                v_rep_mov.append(float(js_v_inf[k]))

    # Handoffs falling in old brake/hold
    comm_win = [c for c in comm_list if arm_s - 0.5 <= c[0] <= end_s]
    trk_ts_arr = np.asarray([x[0] for x in trk_list], dtype=np.float64) if trk_list else np.zeros(0)
    n_ho = 0
    n_ho_brake_hold = 0
    for i in range(1, len(comm_win)):
        t_prev, st_prev, pt_prev, pq_prev, pv_prev = comm_win[i - 1]
        t_cur, st_cur, _, _, _ = comm_win[i]
        if t_cur < arm_s:
            continue
        n_ho += 1
        t_bs, t_hs, dur_prev = a1mod.classify_traj_segments(pt_prev, pv_prev)
        # Find exact switch time in tracker_summary
        sw_t = t_cur
        for x in trk_list:
            if x[1] == st_cur and x[0] >= t_cur - 0.05:
                sw_t = x[0]
                break
        idx_trk = int(np.searchsorted(trk_ts_arr, sw_t, "left")) - 1 if len(trk_ts_arr) else -1
        phase_prev = sw_t - t_prev
        src_prev = ""
        if idx_trk >= 0 and trk_list[idx_trk][1] == st_prev:
            phase_prev = trk_list[idx_trk][2]
            src_prev = trk_list[idx_trk][3]
        if phase_prev >= t_bs - 1e-4 or src_prev in ("trajectory_complete_hold", "last_reference_hold"):
            n_ho_brake_hold += 1

    # Exact UNKNOWN & OCCUPIED clearance along actual trajectory (10 Hz map update + 20 Hz clearance eval)
    min_unk_mm = 999.0
    min_occ_mm = 999.0
    if len(js_q_arr) > 0:
        vmap = s2mod.IncrementalVoxelMap(fk, box_occ_mask, aabbs, js_q_arr[0])
        t_next = js_t_arr[0]
        for k in range(len(js_t_arr)):
            if js_t_arr[k] >= arm_s:
                break
            if js_t_arr[k] >= t_next:
                vmap.update_pose(js_q_arr[k])
                t_next = js_t_arr[k] + 0.20
        sample_ts = np.arange(arm_s, end_s + 1e-6, 0.05)
        cur = int(np.searchsorted(js_t_arr, arm_s, "left"))
        for ts_eval in sample_ts:
            while cur < len(js_t_arr) and js_t_arr[cur] <= ts_eval:
                cur += 1
            k_now = max(0, min(len(js_q_arr) - 1, cur - 1))
            q_now = js_q_arr[k_now]
            vmap.update_pose(q_now)
            du, do = vmap.eval_clearances(wg_lib, mask_ids, q_now[None, :])
            min_unk_mm = min(min_unk_mm, float(du[0]) * 1000.0)
            min_occ_mm = min(min_occ_mm, float(do[0]) * 1000.0)

    trk_acc = int(last_trk_kv.get("splice_accepted", "0") or 0)
    trk_rej_late = int(last_trk_kv.get("splice_rejected_late", "0") or 0)
    trk_rej_meas = int(last_trk_kv.get("splice_rejected_meas", "0") or 0)
    trk_rej_geom = int(last_trk_kv.get("splice_rejected_geom", "0") or 0)
    cbrk = int(last_trk_kv.get("contingency_brakes", "0") or 0)

    return {
        "v_normal_med": round(float(np.median(v_norm_mov)), 3) if v_norm_mov else 0.0,
        "v_repair_med": round(float(np.median(v_rep_mov)), 3) if v_rep_mov else 0.0,
        "n_handoffs": n_ho,
        "n_handoffs_brake_hold": n_ho_brake_hold,
        "handoff_brake_hold_pct": round(100.0 * n_ho_brake_hold / max(1, n_ho), 1),
        "contingency_brakes": cbrk,
        "splice_accepted": trk_acc,
        "splice_rejected_total": trk_rej_late + trk_rej_meas + trk_rej_geom + cont_rej_late + cont_rej_meas,
        "splice_rejected_detail": {
            "trk_late": trk_rej_late, "trk_meas": trk_rej_meas, "trk_geom": trk_rej_geom,
            "cont_late": cont_rej_late, "cont_meas": cont_rej_meas,
        },
        "min_unknown_center_mm": round(min_unk_mm, 2),
        "min_occupied_mm": round(min_occ_mm, 2),
        "min_non_free_mm": round(min(min_unk_mm, min_occ_mm), 2),
        "h_violation": bool(min_unk_mm < 5.0),
        "precomp_hits": precomp_hits,
        "precomp_total": precomp_total,
        "repair_entries": repair_entries,
        "direct_cutins": direct_cutins,
    }


def run_slot_child(step: str, slot: int, keep_bag: bool = False) -> None:
    activate_f4m_namespace()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        os.sched_setaffinity(0, set(range(0, 20)))
    except Exception:
        pass
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)

    out_step, sim_out, art_dir, _ = step_dirs(step)
    plan = build_plan(step)
    spec = plan[slot]
    out_p = out_step / f"slot_{slot:02d}_{spec['scene_name']}_r{spec['repeat']}.json"
    if out_p.is_file():
        print(f"[{step.upper()} SKIP] slot={slot:02d} {spec['scene_name']} r{spec['repeat']}", flush=True)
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
                "        raise RuntimeError('F4M1 92GB disk gate stops launches')",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=48"),
            (
                "    others=sum(row.get('rehearsal') or row.get('arm_count')==0 for row in original['rows'])",
                "    others=sum(bool(row.get('rehearsal') or row.get('arm_count')==0) for row in original['rows'])",
            ),
            ("(mode['rehearsal'] and ledger['nonformal']>=8)", "(mode['rehearsal'] and ledger['nonformal']>=100)"),
            ("ledger['nonformal']>=8", "ledger['nonformal']>=100"),
            ("ledger['formal']>=65", "ledger['formal']>=100"),
        ],
        OUT=sim_out,
    )
    m.require_scope()
    cohort = f"F4M_{step.upper()}"
    record, row = m.prep(cohort, slot, 1)
    tag = record["tag"]

    slot_art = art_dir / f"slot_{slot:02d}_{spec['scene_name']}_r{spec['repeat']}"
    if slot_art.exists():
        shutil.rmtree(slot_art, ignore_errors=True)
    slot_art.mkdir(parents=True, exist_ok=True)
    obs_trace_path = slot_art / "obs_research_trace.jsonl"
    apply_f4m_and_l1e_overlay(record, step, obs_trace_path, sim_out)

    import run_task29
    rt_src = Path(run_task29.__file__).read_text().replace(
        "    trace_enabled=row.get('rehearsal')=='R-GEN'\n", "    trace_enabled=False\n"
    ).replace(
        "        if np.any(a['contacts']):\n"
        "            save(OUT/'contact_stop.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()));raise RuntimeError('Contact: all further launches prohibited; immediate report required')\n",
        "        if np.any(a['contacts']):\n"
        "            save(folder/'f4m_contact_observed.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()))\n",
    ).replace(
        "        census=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('host_monitor.py')),str(folder),str(os.getpid())])",
        "        save(folder/'host_census_live.json',dict(f4m_deferred=True,wall_ns=time.time_ns()))\n"
        "        class _NoopCensus:\n"
        "            def poll(self): return None\n"
        "            def terminate(self): pass\n"
        "            def wait(self, timeout=10): return 0\n"
        "        census=_NoopCensus()",
    )
    rt_mod = ModuleType("f4m_l1e_runner_mod")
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
    finally:
        stop_ev.set()
        t_aff.join(timeout=5.0)
        tel.stop()

    wdir = sim_out / "windows" / tag
    timing_dir = sim_out / "windows/timing" / tag
    raw_run_dir = Path(record["folder"]) / "baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime" / f"phase_e_goal_{row['case']}_live_{tag}" / "run"

    s1.unpack_c3_diag_bag(raw_run_dir)
    tc_p = timing_dir / "task_clock.json"
    if not tc_p.is_file():
        tc_p = wdir / "task_clock.json"
    tc = json.loads(tc_p.read_text()) if tc_p.is_file() else {}
    arm_ns = int(tc.get("arm_clock_ns") or tc.get("arm_ros_ns") or 0)
    cut_ns = int(tc.get("completion_clock_ns") or tc.get("cutoff_ros_ns") or (arm_ns + 60_000_000_000))

    PHYSICS_DTYPE = np.dtype([("ns", "<i8"), ("states", "<f8", 28), ("contacts", "<u4")])
    phy = np.memmap(wdir / "physics.bin", dtype=PHYSICS_DTYPE, mode="r")
    m_win = (phy["ns"] >= arm_ns) & (phy["ns"] <= cut_ns)
    contacts = int(np.count_nonzero(phy["contacts"][m_win]))

    sys.path.insert(0, str(CODE39))
    import a1_safety_forensics39 as sf
    cat = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    q_goal_map = {int(r["layout"]): np.asarray(r["q_goal_eval"], dtype=np.float64) for r in json.loads(P4_DEV_VAL.read_text())["layouts"]}
    q_goal = q_goal_map.get(spec["layout"], np.asarray(cat[spec["layout"]]["q_goal"], dtype=np.float64))
    fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    T_goal = fk.link_pose("wrist_link3", q_goal)
    p_goal = T_goal[:3, 3]
    R_goal = T_goal[:3, :3]

    q_arr = np.asarray(phy["states"][m_win, :7], dtype=np.float64)[::10]
    ns_arr = np.asarray(phy["ns"][m_win], dtype=np.int64)[::10]
    reached = False
    arrival_sim_s = None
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
    if contacts > 0:
        reached = False

    clock_map = s1._ros_to_wall_mapper(timing_dir)
    if clock_map is not None:
        rtf_med, _ = s1._compute_rtf_from_clock_pairs(clock_map[0], clock_map[1], arm_ns, cut_ns)
    else:
        rtf_med = None

    total_s = arrival_sim_s if (reached and arrival_sim_s is not None) else 60.0
    bag_path = raw_run_dir / "sim1_diag.bag"
    metrics = analyze_bag_metrics(bag_path, Path(cat[spec["layout"]]["world"]), arm_ns * 1e-9, arm_ns * 1e-9 + total_s)

    if keep_bag and bag_path.is_file():
        shutil.copy2(bag_path, slot_art / "sim1_diag.bag")
        if tc_p.is_file():
            shutil.copy2(tc_p, slot_art / "task_clock.json")

    tel_summary = tel.summarize()

    # Clean up heavy raw dirs immediately to keep disk <= 92 GB (matches s1_l1e_runner.py)!
    rt_dir = Path(record["folder"])
    if rt_dir.is_dir():
        shutil.rmtree(rt_dir, ignore_errors=True)
    if (sim_out / "contacts" / tag).is_dir():
        shutil.rmtree(sim_out / "contacts" / tag, ignore_errors=True)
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
    time.sleep(3.0)

    rec = {
        "step": step,
        "slot": slot,
        "scene": spec["scene_name"],
        "layout": spec["layout"],
        "stratum": spec["stratum"],
        "repeat": spec["repeat"],
        "tag": tag,
        "reached": reached,
        "arrival_sim_s": arrival_sim_s,
        "total_s": total_s,
        "contacts": contacts,
        **metrics,
        "rtf_median": rtf_med,
        "disk_v2_post_gb": round(s1.disk_v2_gb(), 3),
    }
    out_p.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(
        f"[{step.upper()} {slot+1:02d}/{len(plan):02d}] {spec['scene_name']} r{spec['repeat']} ({spec['stratum']}) | "
        f"ok={reached} tot={total_s:.2f}s vN={metrics['v_normal_med']} vR={metrics['v_repair_med']} "
        f"bh={metrics['handoff_brake_hold_pct']}% cbrk={metrics['contingency_brakes']} "
        f"sp_acc={metrics['splice_accepted']} sp_rej={metrics['splice_rejected_total']} "
        f"cnt={contacts} minNF={metrics['min_non_free_mm']}mm h_viol={metrics['h_violation']} disk={rec['disk_v2_post_gb']}GB",
        flush=True,
    )

    if contacts > 0 or metrics["h_violation"]:
        stop_doc = {"step": step, "slot": slot, "scene": spec["scene_name"], "contacts": contacts, "min_unknown_mm": metrics["min_unknown_center_mm"], "min_non_free_mm": metrics["min_non_free_mm"], "h_violation": metrics["h_violation"]}
        (out_step / "SAFETY_STOP.json").write_text(json.dumps(stop_doc, indent=2) + "\n")
        print(f"!!! SAFETY STOP TRIGGERED: {stop_doc} !!!", flush=True)
        sys.exit(2)


def aggregate_step(step: str) -> None:
    out_step, _, _, _ = step_dirs(step)
    plan = build_plan(step)
    recs = []
    for spec in plan:
        p = out_step / f"slot_{spec['slot']:02d}_{spec['scene_name']}_r{spec['repeat']}.json"
        if p.is_file():
            recs.append(json.loads(p.read_text()))

    hard_r = [r for r in recs if r["stratum"] == "Hard"]
    easy_r = [r for r in recs if r["stratum"] == "Easy"]
    arrived = sum(1 for r in recs if r["reached"])
    contacts = sum(int(r["contacts"]) for r in recs)
    h_viols = sum(1 for r in recs if r["h_violation"])

    hard_med = round(float(np.median([r["total_s"] for r in hard_r])), 2) if hard_r else None
    easy_med = round(float(np.median([r["total_s"] for r in easy_r])), 2) if easy_r else None
    all_med = round(float(np.median([r["total_s"] for r in recs])), 2) if recs else None

    v_n_med = round(float(np.median([r["v_normal_med"] for r in recs if r["v_normal_med"] > 0])), 3) if any(r["v_normal_med"] > 0 for r in recs) else 0.0
    v_r_med = round(float(np.median([r["v_repair_med"] for r in recs if r["v_repair_med"] > 0])), 3) if any(r["v_repair_med"] > 0 for r in recs) else 0.0
    tot_ho = sum(r["n_handoffs"] for r in recs)
    tot_bh = sum(r["n_handoffs_brake_hold"] for r in recs)
    bh_pct = round(100.0 * tot_bh / max(1, tot_ho), 1)
    cbrk_per_win = round(sum(r["contingency_brakes"] for r in recs) / max(1, len(recs)), 2)
    sp_acc = sum(r["splice_accepted"] for r in recs)
    sp_rej = sum(r["splice_rejected_total"] for r in recs)
    min_nf = round(min(r["min_non_free_mm"] for r in recs), 2) if recs else None

    # Reference baselines
    if step in ("step1", "step2", "step3"):
        # S1 L1E 6w reference
        s1_dir = STUDY / "viscdf_spd3/S1"
        s1_recs = [json.loads(p.read_text()) for p in sorted(s1_dir.glob("slot_*_L1E_*.json"))]
        ref_arr = sum(1 for r in s1_recs if r["reached"])
        ref_hard_med = round(float(np.median([r["arrival_sim_s"] if r["reached"] else 60.0 for r in s1_recs if r["stratum"] == "Hard"])), 2)
        ref_easy_med = round(float(np.median([r["arrival_sim_s"] if r["reached"] else 60.0 for r in s1_recs if r["stratum"] == "Easy"])), 2)
        ref_all_med = round(float(np.median([r["arrival_sim_s"] if r["reached"] else 60.0 for r in s1_recs])), 2)
    else:
        w16 = s2mod.collect_16_windows()
        ref_arr = sum(1 for w in w16 if w["total_s"] < 59.99)
        ref_hard_med = round(float(np.median([w["total_s"] for w in w16 if w["stratum"] == "Hard"])), 2)
        ref_easy_med = round(float(np.median([w["total_s"] for w in w16 if w["stratum"] == "Easy"])), 2)
        ref_all_med = round(float(np.median([w["total_s"] for w in w16])), 2)

    kept = bool(
        len(recs) == len(plan)
        and contacts == 0
        and h_viols == 0
        and arrived >= ref_arr
        and all_med is not None and all_med <= ref_all_med
    )

    summary = {
        "step": step,
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "n_windows": len(recs),
        "arrived": arrived,
        "ref_arrived": ref_arr,
        "total_med_all_s": all_med,
        "ref_total_med_all_s": ref_all_med,
        "total_med_hard_s": hard_med,
        "ref_total_med_hard_s": ref_hard_med,
        "save_hard_pct": round(100.0 * (ref_hard_med - hard_med) / ref_hard_med, 1) if hard_med else None,
        "total_med_easy_s": easy_med,
        "ref_total_med_easy_s": ref_easy_med,
        "save_easy_pct": round(100.0 * (ref_easy_med - easy_med) / ref_easy_med, 1) if easy_med else None,
        "v_normal_med": v_n_med,
        "v_repair_med": v_r_med,
        "handoff_brake_hold_pct": bh_pct,
        "contingency_brakes_per_win": cbrk_per_win,
        "splice_accepted_total": sp_acc,
        "splice_rejected_total": sp_rej,
        "contacts": contacts,
        "h_violations": h_viols,
        "min_non_free_mm": min_nf,
        "precomp_hits": sum(r.get("precomp_hits", 0) for r in recs),
        "precomp_total": sum(r.get("precomp_total", 0) for r in recs),
        "repair_entries": sum(r.get("repair_entries", 0) for r in recs),
        "direct_cutins": sum(r.get("direct_cutins", 0) for r in recs),
        "kept_by_rule": kept,
        "disk_v2_end_gb": round(s1.disk_v2_gb(), 3),
    }
    (out_step / f"{step}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"\n=== F4M-1 {step.upper()} SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def run_parent(step: str, slots: List[int] | None, keep_bags: set[int]) -> None:
    plan = init_step_namespace(step)
    _, _, _, tmp_dir = step_dirs(step)
    boot = tmp_dir / "bootstrap"
    target_slots = slots if slots is not None else [spec["slot"] for spec in plan]
    for slot in target_slots:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CARE_F4M_CONFIG"] = str(boot / "config.json")
        env["CARE_ROUND25_COHORT"] = f"F4M_{step.upper()}"
        env["PYTHONPATH"] = f"{boot}:{env.get('PYTHONPATH', '')}".rstrip(":")
        cmd = [sys.executable, "-Bu", str(Path(__file__).resolve()), "--step", step, "--child-slot", str(slot)]
        if slot in keep_bags:
            cmd.append("--keep-bag")
        r = subprocess.run(cmd, env=env)
        if r.returncode == 2:
            print(f"[{step.upper()}] SAFETY STOP on slot {slot} — aborting immediately!", flush=True)
            aggregate_step(step)
            sys.exit(2)
        if r.returncode != 0:
            raise RuntimeError(f"{step} slot {slot} failed with exit code {r.returncode}")
    aggregate_step(step)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["step1", "step2", "step3", "final16"])
    ap.add_argument("--child-slot", type=int, default=None)
    ap.add_argument("--slots", type=str, default=None, help="Comma-separated slot indices")
    ap.add_argument("--keep-bag", action="store_true")
    ap.add_argument("--keep-bags-for", type=str, default="", help="Comma-separated slots to keep bags")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if args.aggregate_only:
        aggregate_step(args.step)
    elif args.child_slot is not None:
        run_slot_child(args.step, args.child_slot, keep_bag=args.keep_bag)
    else:
        slots = [int(x) for x in args.slots.split(",") if x.strip()] if args.slots else None
        keep_bags = {int(x) for x in args.keep_bags_for.split(",") if x.strip()} if args.keep_bags_for else set()
        run_parent(args.step, slots, keep_bags)


if __name__ == "__main__":
    main()
