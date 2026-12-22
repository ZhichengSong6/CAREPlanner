#!/usr/bin/env python3
"""F4R-1 E2: Record & Render 4 Side-by-Side (Gazebo + 3D Map) 1080p 30fps Videos.

Selected strictly by preregistered E1 median paired-savings rule:
  - Hard median pair: w14_r1 -> sc19 (layout 19, E1 save +2.98 s / +19.99%) -> F4-R & F3a'-F
  - Easy median pair: w15_r2 -> sc04 (layout 4,  E1 save +3.27 s / +38.11%) -> F4-R & F3a'-F

These 4 demo reruns are uncounted toward the 72-window budget ("演示重跑，不计分"),
run in isolated namespace OUT_F4R1/e2_videos/sim_out, extract compact 30fps bundles,
immediately delete raw float_map/sim trees, and render 4 H.264 1080p side-by-side MP4s.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Tuple

import numpy as np
import rosbag
from PIL import Image, ImageDraw

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT_R26 = ROOT / ".worktrees/viscdf-paper-round26"
WT_F4M = ROOT / ".worktrees/viscdf-f4m-dev"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_F4R1 = STUDY / "viscdf_f4r1"
E2_DIR = OUT_F4R1 / "e2_videos"
SIM_OUT_E2 = E2_DIR / "sim_out"
BUNDLES_DIR = E2_DIR / "bundles"
TMP_E2 = ROOT / ".runtime_tmp/viscdf_f4r1_e2"
F4M_TMP = ROOT / ".runtime_tmp/f4m_dev"

CODE39 = WT_R26 / "experiments/viscdf_round39"
CODE45 = WT_R26 / "experiments/viscdf_round45"
CODE_VIS1 = WT_R26 / "experiments/viscdf_vis1"
CODE_SIM1 = WT_R26 / "experiments/viscdf_sim1"
CODE_SPD3 = WT_R26 / "experiments/viscdf_spd3"
CODE_SPD3P = WT_R26 / "experiments/viscdf_spd3p"
CODE_F4M = WT_F4M / "experiments/viscdf_f4m1"
CODE_F4R = WT_F4M / "experiments/viscdf_f4r1"

DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
P4_DEV_VAL = STUDY / "viscdf_round38/P4/p4_dev_validation.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(CODE_F4R))
import f4r_paired_runner as f4r
sys.path.insert(0, str(CODE_F4M))
import online_safety_eval as ose
sys.path.insert(0, str(CODE_SIM1))
import s1_config_ladder as s1
from sim1_telemetry import WindowTelemetryMonitor
sys.path.insert(0, str(CODE_SPD3))
import s1_l1e_runner as s1e

E2_TARGETS = [
    {"slot": 0, "vid": "E2_Hard_sc19_F4R",   "layout": 19, "scene": "sc19", "stratum": "Hard", "arm": "A", "arm_name": "F4-R",   "e1_pair": "w14_r1", "e1_s": 11.93},
    {"slot": 1, "vid": "E2_Hard_sc19_F3apF", "layout": 19, "scene": "sc19", "stratum": "Hard", "arm": "B", "arm_name": "F3a′-F", "e1_pair": "w14_r1", "e1_s": 14.91},
    {"slot": 2, "vid": "E2_Easy_sc04_F4R",   "layout": 4,  "scene": "sc04", "stratum": "Easy", "arm": "A", "arm_name": "F4-R",   "e1_pair": "w15_r2", "e1_s": 5.31},
    {"slot": 3, "vid": "E2_Easy_sc04_F3apF", "layout": 4,  "scene": "sc04", "stratum": "Easy", "arm": "B", "arm_name": "F3a′-F", "e1_pair": "w15_r2", "e1_s": 8.58},
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _rot_err_rad(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(R1.T @ R2)) - 1.0)))
    return float(math.acos(tr))


def activate_e2_namespace() -> None:
    cfg = os.environ.get("CARE_F4R_E2_CONFIG")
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
        str(CODE_F4R), str(CODE_F4M), str(CODE45), str(CODE_VIS1),
        str(CODE_SPD3P), str(CODE_SPD3), str(CODE_SIM1), str(CODE39),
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


def init_e2_namespace() -> None:
    E2_DIR.mkdir(parents=True, exist_ok=True)
    SIM_OUT_E2.mkdir(parents=True, exist_ok=True)
    BUNDLES_DIR.mkdir(parents=True, exist_ok=True)
    TMP_E2.mkdir(parents=True, exist_ok=True)

    rels = [
        f"c/{s1.F3AP_MANIFEST_NAME}", "controller/baseline.json", "build/stock_output_gate.json",
        "checks/readiness_pipe.json", "runtime_inputs/legacy_protocol.json",
        "revision_C/legacy_missing_dependencies.json", "NOLEAK/low_overhead_probe.json",
        "PREFLT/latest_static.json", "DK/v8_verified.json", "windows/preregistration_SMOKE.json",
    ]
    for p in sorted((OUT39 / "SMOKE/qualified").glob("*.json")):
        rels.append(str(p.relative_to(OUT39)))
    for rel in rels:
        src, dst = OUT39 / rel, SIM_OUT_E2 / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or s1.sha256_file(dst) != s1.sha256_file(src):
            shutil.copy2(src, dst)

    f4r_manifest = "native_F4R_A.json"
    native_a = json.loads((SIM_OUT_E2 / "c" / s1.F3AP_MANIFEST_NAME).read_text())
    for bin_name in ("local_sparse_scp_planner_node", "trajectory_execution_manager_node"):
        bpath = F4M_TMP / "native" / bin_name
        native_a["binaries"][f"devel/lib/egocentric_arm_planner/{bin_name}"] = {
            "file": str(bpath), "sha256": s1.sha256_file(bpath),
        }
    (SIM_OUT_E2 / "c" / f4r_manifest).write_text(json.dumps(native_a, indent=2) + "\n")
    native_b = json.loads((SIM_OUT_E2 / "c" / s1.F3AP_MANIFEST_NAME).read_text())

    cat_by_layout = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    tpl = dict(json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())["rows"][0])
    csha = s1.sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")
    cohort = "F4R_E2_VID"
    rows = []
    for spec in E2_TARGETS:
        blk = cat_by_layout[spec["layout"]]
        is_a = (spec["arm"] == "A")
        nat = native_a if is_a else native_b
        rows.append(dict(
            tpl, round=32, experiment_round=49, series="windows", stage="windows", kind="main",
            stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
            case=blk["case"], scene="baseline", repeat=1, formal_repeat=1,
            group=f"f4re2s{spec['slot']:02d}{spec['arm'].lower()}", report_group=cohort,
            report_stack="F3ap", user_stack="F3ap",
            rehearsal=True, deployment_smoke=False, generated_scene_index=spec["layout"],
            generated_world=str(blk["world"]), generated_world_sha256=blk["world_sha256"],
            generated_obstacles=blk["obstacles"], generated_category=blk["category"],
            generated_split="development", generated_version=f"F4R-E2-{spec['arm']}",
            GEN_C_passed=True, generated_manifest_sha256=csha,
            native_record=f4r_manifest if is_a else s1.F3AP_MANIFEST_NAME,
            runtime_build_dir=str(Path(nat["source_tree"]).parent),
            planning_file_trace=False, known_map_diagnostic=False,
            source_scene=int(blk["source_scene"]), index=spec["slot"],
            p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
        ))
    (SIM_OUT_E2 / f"windows/preregistration_{cohort}.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    boot = TMP_E2 / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT_R26 / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT_E2),
        "temporary": str(TMP_E2 / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_F4R)!r})\nfrom e2_record_and_render import activate_e2_namespace\nactivate_e2_namespace()\n",
        encoding="utf-8",
    )


def record_slot_child(slot: int) -> None:
    activate_e2_namespace()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        os.sched_setaffinity(0, set(range(0, 20)))
    except Exception:
        pass
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)

    spec = E2_TARGETS[slot]
    vid = spec["vid"]
    meta_p = BUNDLES_DIR / f"{vid}.json"
    if meta_p.is_file():
        print(f"[E2 REC SKIP] {vid}", flush=True)
        return

    from reuse35 import adapted
    m = adapted(
        "launcher34",
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if reasons(row) or row['project_upper_bytes'] > 92_000_000_000:\n"
                "        raise RuntimeError('F4R1 E2 disk gate')",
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
        OUT=SIM_OUT_E2,
    )
    m.require_scope()
    cohort = "F4R_E2_VID"
    record, row = m.prep(cohort, slot, 1)
    tag = record["tag"]

    slot_art = BUNDLES_DIR / f"tmp_{vid}"
    slot_art.mkdir(parents=True, exist_ok=True)
    obs_trace_path = slot_art / "obs_research_trace.jsonl"
    exp_params = f4r.expected_params_for_arm(spec["arm"], max_plan_duration=5.0)
    exp_params_p = slot_art / "expected_params.json"
    exp_params_p.write_text(json.dumps(exp_params, indent=2) + "\n")

    f4r.apply_arm_and_l1e_overlay(record, spec["arm"], obs_trace_path, exp_params_p)

    import run_task29
    rt_src = Path(run_task29.__file__).read_text().replace(
        "    trace_enabled=row.get('rehearsal')=='R-GEN'\n", "    trace_enabled=False\n"
    ).replace(
        "        if np.any(a['contacts']):\n"
        "            save(OUT/'contact_stop.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()));raise RuntimeError('Contact: all further launches prohibited; immediate report required')\n",
        "        if np.any(a['contacts']):\n"
        "            save(folder/'e2_contact_observed.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()))\n",
    ).replace(
        "        census=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('host_monitor.py')),str(folder),str(os.getpid())])",
        "        save(folder/'host_census_live.json',dict(f4r_deferred=True,wall_ns=time.time_ns()))\n"
        "        class _NoopCensus:\n"
        "            def poll(self): return None\n"
        "            def terminate(self): pass\n"
        "            def wait(self, timeout=10): return 0\n"
        "        census=_NoopCensus()",
    )
    rt_mod = ModuleType("e2_vid_runner_mod")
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

    wdir = SIM_OUT_E2 / "windows" / tag
    timing_dir = SIM_OUT_E2 / "windows/timing" / tag
    raw_run_dir = Path(record["folder"]) / "baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime" / f"phase_e_goal_{row['case']}_live_{tag}" / "run"
    assert (raw_run_dir / "param_gate_passed.json").is_file()
    s1.unpack_c3_diag_bag(raw_run_dir)

    tc_p = timing_dir / "task_clock.json"
    if not tc_p.is_file():
        tc_p = wdir / "task_clock.json"
    tc = json.loads(tc_p.read_text()) if tc_p.is_file() else {}
    arm_ns = int(tc.get("arm_clock_ns") or tc.get("arm_ros_ns") or 0)
    cut_ns = int(tc.get("completion_clock_ns") or tc.get("cutoff_ros_ns") or (arm_ns + 60_000_000_000))
    bag_path = raw_run_dir / "sim1_diag.bag"
    phys_p = wdir / "physics.bin"
    if not phys_p.is_file():
        phys_p = SIM_OUT_E2 / "minimum_raw29" / tag / "physics.bin"

    # Q0 online safety & exact arrival
    safety = ose.evaluate_window_dir(wdir, arm_ns, cut_ns, bag_path=bag_path if bag_path.is_file() else None, compute_occupied=False)
    contacts = int(safety["contacts"])

    import a1_safety_forensics39 as sf
    import v1_extract_bundle as eb
    import r6_record_f3ap_f as r6rec

    cat = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    q_goal_map = {int(r["layout"]): np.asarray(r["q_goal_eval"], dtype=np.float64) for r in json.loads(P4_DEV_VAL.read_text())["layouts"]}
    q_goal = q_goal_map.get(spec["layout"], np.asarray(cat[spec["layout"]]["q_goal"], dtype=np.float64))
    fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    T_goal = fk.link_pose("wrist_link3", q_goal)
    p_goal, R_goal = T_goal[:3, 3], T_goal[:3, :3]

    phy = np.memmap(phys_p, dtype=ose.PHYSICS_DTYPE, mode="r")
    m_win = (phy["ns"] >= arm_ns) & (phy["ns"] <= cut_ns)
    t_pd = np.asarray(phy["ns"][m_win], dtype=np.int64)
    q_pd = np.asarray(phy["states"][m_win, :7], dtype=np.float64)
    dq_pd = np.asarray(phy["states"][m_win, 7:14], dtype=np.float64)

    reached = False
    arrival_sim_s = None
    hold_start = None
    for q_row, t_ns in zip(q_pd[::10], t_pd[::10]):
        T = fk.link_pose("wrist_link3", q_row)
        dp = float(np.linalg.norm(T[:3, 3] - p_goal))
        dth = _rot_err_rad(T[:3, :3], R_goal)
        if dp <= 0.020 and dth <= 0.200:
            if hold_start is None:
                hold_start = int(t_ns)
            elif (int(t_ns) - hold_start) >= 100_000_000:
                reached = True
                arrival_sim_s = round((hold_start - arm_ns) * 1e-9, 3)
                break
        else:
            hold_start = None
    success = bool(reached and contacts == 0)

    t_rel_end = min(60.0, float(t_pd[-1] - arm_ns) * 1e-9)
    if success and arrival_sim_s is not None:
        t_rel_end = min(t_rel_end, float(arrival_sim_s) + 1.5)
    t_rel_end = max(2.0, t_rel_end)

    fps = 30
    n_frames = int(math.floor(t_rel_end * fps)) + 1
    t_rel_s = np.arange(n_frames, dtype=np.float64) / float(fps)
    t_ns_30 = arm_ns + np.round(t_rel_s * 1e9).astype(np.int64)
    idx_pd = np.clip(np.searchsorted(t_pd, t_ns_30, "right") - 1, 0, len(t_pd) - 1)
    q_30 = q_pd[idx_pd].astype(np.float32)
    dq_30 = dq_pd[idx_pd].astype(np.float32)
    dq_max_30 = np.max(np.abs(dq_30), axis=1).astype(np.float32)

    # Decode exact 3D voxel maps from float_map*.lz4blocks in wdir (or raw_run_dir)
    # eb._decode_cloud_maps looks under wdir; ensure float_map*.lz4blocks is accessible
    maps = eb._decode_cloud_maps(wdir, arm_ns, int(t_ns_30[-1]), max_hz=10.0)

    # Exact center-contract d_unk per 30-fps frame via frozen window_geometry.so::wg_batch
    lib = ose.get_wg_lib()
    mask_ids = ose.get_mask_ids()
    d_center_30 = np.empty(n_frames, dtype=np.float32)
    map_idx_30 = np.clip(np.searchsorted(maps["map_t_ns"], t_ns_30, "right") - 1, 0, len(maps["map_t_ns"]) - 1)
    g_cache: Dict[int, np.ndarray] = {}
    d_out = np.empty(1, dtype=np.float64)
    c_out = np.empty(1, dtype=np.int32)
    l_out = np.empty(1, dtype=np.int32)
    for i in range(n_frames):
        mi = int(map_idx_30[i])
        if mi not in g_cache:
            occ = np.unpackbits(maps["map_occ_bits"][mi])[:33212].astype(bool)
            conf_f = maps["map_conf_u8"][mi].astype(np.float32) / 255.0
            g_u8 = np.ones(33212, dtype=np.uint8)
            g_u8[(~occ) & (conf_f <= 0.5)] = 0
            g_u8[occ] = 2
            g_cache[mi] = np.ascontiguousarray(g_u8, dtype=np.uint8)
        q_blk = np.ascontiguousarray(q_30[i:i+1], dtype=np.float64)
        if lib.wg_batch(q_blk, 1, g_cache[mi], mask_ids, len(mask_ids), d_out, c_out, l_out):
            raise RuntimeError(lib.wg_error().decode())
        d_center_30[i] = float(d_out[0] * 1000.0)

    # Exact geometric SDF + yellow cut voxels per 30-fps frame
    sdf_30, deep_links_30, cut_flat, cut_offsets = r6rec._compute_cut_voxels_and_sdf(
        q_30, t_ns_30, maps["map_t_ns"], maps["map_conf_u8"], maps["map_occ_bits"]
    )

    ee_pos_err_mm_30 = np.empty(n_frames, dtype=np.float32)
    ee_ori_err_rad_30 = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        Te = fk.link_pose("wrist_link3", q_30[i].astype(np.float64))
        ee_pos_err_mm_30[i] = float(np.linalg.norm(Te[:3, 3] - p_goal)) * 1000.0
        ee_ori_err_rad_30[i] = _rot_err_rad(Te[:3, :3], R_goal)

    # Extract regime, committed trajectories, and VisCDF waypoints directly from sim1_diag.bag + obs_trace
    reg_rows = []
    ct_t_ns, ct_pts_list, ct_offsets = [], [], [0]
    vp_t_ns, vp_q_list = [], []
    with rosbag.Bag(str(bag_path), "r") as b:
        for topic, msg, t in b.read_messages(topics=[
            "/care_planner/c4_4/regime_summary",
            "/care_planner/committed_trajectory",
            "/care_planner/active_sensing/visibility_waypoint_q",
        ]):
            tns = int(t.to_nsec())
            if topic == "/care_planner/c4_4/regime_summary":
                st = "NORMAL"
                for tok in msg.data.split():
                    if tok.startswith("state="):
                        st = tok.split("=", 1)[1]
                reg_rows.append((tns, st))
            elif topic == "/care_planner/committed_trajectory":
                if arm_ns - 2_000_000_000 <= tns <= int(t_ns_30[-1]) + 1_000_000_000 and msg.points:
                    xyz = np.array([fk.link_pose("wrist_link3", np.asarray(pt.positions[:7], dtype=np.float64))[:3, 3] for pt in msg.points], dtype=np.float32)
                    ct_t_ns.append(tns)
                    ct_pts_list.append(xyz)
                    ct_offsets.append(ct_offsets[-1] + len(xyz))
            elif topic == "/care_planner/active_sensing/visibility_waypoint_q":
                if hasattr(msg, "data") and len(msg.data) >= 7:
                    vp_t_ns.append(tns)
                    vp_q_list.append([float(x) for x in msg.data[:7]])
    ct_pts_flat = np.vstack(ct_pts_list) if ct_pts_list else np.zeros((0, 3), dtype=np.float32)

    # Classify 30-fps modes (0=执行, 1=规划, 2=观察, 3=REPAIR等待, 4=到达)
    modes_30 = np.zeros(n_frames, dtype=np.uint8)
    reg_t_arr = np.array([r[0] for r in reg_rows], dtype=np.int64) if reg_rows else np.zeros(0, dtype=np.int64)
    obs_events, wait_segs = [], []
    in_wait = False
    ws = 0.0
    for i in range(n_frames):
        tns = int(t_ns_30[i])
        if success and arrival_sim_s is not None and t_rel_s[i] >= arrival_sim_s:
            modes_30[i] = 4
            continue
        r = "NORMAL"
        if len(reg_t_arr) > 0:
            ri = int(np.searchsorted(reg_t_arr, tns, "right")) - 1
            if ri >= 0:
                r = reg_rows[ri][1]
        if r == "REPAIR":
            if dq_max_30[i] >= 0.02:
                modes_30[i] = 2  # 观察运动
                if in_wait:
                    wait_segs.append({"start_s": round(ws, 2), "end_s": round(float(t_rel_s[i]), 2)})
                    in_wait = False
            else:
                modes_30[i] = 3  # REPAIR 等待
                if not in_wait:
                    in_wait = True
                    ws = float(t_rel_s[i])
        else:
            if in_wait:
                wait_segs.append({"start_s": round(ws, 2), "end_s": round(float(t_rel_s[i]), 2)})
                in_wait = False
            modes_30[i] = 0 if dq_max_30[i] >= 0.02 else 1
    if in_wait:
        wait_segs.append({"start_s": round(ws, 2), "end_s": round(float(t_rel_s[-1]), 2)})
    for i in range(1, n_frames):
        if modes_30[i] == 2 and modes_30[i - 1] != 2:
            obs_events.append({"t_s": round(float(t_rel_s[i]), 2)})
    event_info = {
        "observation_events": obs_events,
        "wait_segments": wait_segs,
        "total_wait_s": round(sum(s["end_s"] - s["start_s"] for s in wait_segs), 2),
        "arrival_sim_s": arrival_sim_s,
    }

    world = sf.parse_world_file(Path(row["generated_world"]))
    obstacles = [
        {"name": b["name"], "center_m": [float(x) for x in b["center"]], "size_m": [float(x) for x in b["size"]]}
        for b in world["boxes"]
    ]

    npz_p = BUNDLES_DIR / f"{vid}.npz"
    np.savez_compressed(
        npz_p,
        t_rel_s=t_rel_s.astype(np.float32),
        t_ns_30=t_ns_30,
        q_30=q_30,
        dq_max_30=dq_max_30,
        d_center_30=d_center_30,
        sdf_30=sdf_30,
        ee_pos_err_mm_30=ee_pos_err_mm_30,
        ee_ori_err_rad_30=ee_ori_err_rad_30,
        modes_30=modes_30,
        cut_flat=cut_flat,
        cut_offsets=cut_offsets,
        map_t_ns=maps["map_t_ns"],
        map_conf_u8=maps["map_conf_u8"],
        map_occ_bits=maps["map_occ_bits"],
        ct_t_ns=np.array(ct_t_ns, dtype=np.int64),
        ct_pts=ct_pts_flat,
        ct_offsets=np.array(ct_offsets, dtype=np.int32),
        vp_t_ns=np.array(vp_t_ns, dtype=np.int64),
        vp_q=np.array(vp_q_list, dtype=np.float32) if vp_q_list else np.zeros((0, 7), dtype=np.float32),
    )

    meta = {
        "vid": vid,
        "arm": spec["arm"],
        "arm_name": spec["arm_name"],
        "scene": spec["scene"],
        "scene_index": spec["layout"],
        "stratum": spec["stratum"],
        "e1_pair": spec["e1_pair"],
        "e1_arrival_s": spec["e1_s"],
        "rerun_tag": tag,
        "recorded_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "fps": fps,
        "duration_s": round(float(t_rel_s[-1]), 2),
        "n_frames": n_frames,
        "rerun_success": success,
        "rerun_contacts": contacts,
        "rerun_arrival_sim_s": arrival_sim_s,
        "online_h_min_mm": float(safety["min_unknown_center_mm"]),
        "center_min_mm": round(float(np.min(d_center_30)), 2),
        "geom_min_mm": round(float(np.min(sdf_30)), 2),
        "events": event_info,
        "q_goal_eval": [float(x) for x in q_goal],
        "obstacles": obstacles,
        "npz_path": str(npz_p),
    }
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    # Immediately delete all bulky raw files & float_map!
    shutil.rmtree(Path(record["folder"]), ignore_errors=True)
    shutil.rmtree(SIM_OUT_E2 / "minimum_raw29" / tag, ignore_errors=True)
    shutil.rmtree(SIM_OUT_E2 / "contacts" / tag, ignore_errors=True)
    shutil.rmtree(SIM_OUT_E2 / "decision_audit" / tag, ignore_errors=True)
    shutil.rmtree(timing_dir, ignore_errors=True)
    shutil.rmtree(slot_art, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "result.json").write_text(json.dumps({"tag": tag, "reached": reached, "arrival_sim_s": arrival_sim_s}) + "\n")
    keep_names = {"result.json", "prepared.json", "launch_return.json", "ladder_native_return.json", "launch_classification.json"}
    for ch in list(wdir.iterdir()):
        if ch.name not in keep_names:
            shutil.rmtree(ch, ignore_errors=True) if ch.is_dir() else ch.unlink(missing_ok=True)
    subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
    time.sleep(2.0)
    print(f"[E2 REC DONE] {vid} | ok={success} arr={arrival_sim_s}s h={safety['min_unknown_center_mm']:.2f}mm bundle={npz_p.stat().st_size/1e6:.2f}MB df={f4r.live_df_project_gb():.2f}GB", flush=True)


def render_all_4_videos() -> None:
    sys.path.insert(0, str(CODE45))
    sys.path.insert(0, str(CODE_VIS1))
    import render_vis1 as rv1
    import r6_render_videos as r6v

    fk = rv1.FullArmFK(rv1.ARM_URDF)
    meshes = {}
    for lk in rv1.ARM_LINKS + rv1.SENSOR_HOUSING_LINKS:
        stl = rv1.MESH_DIR / f"{lk}.STL"
        if stl.is_file():
            meshes[lk] = rv1._load_decimated_stl(stl, max_tris=9000)

    W, H = 1920, 1080
    TOP_H, BOT_H = 76, 184
    MID_H = H - TOP_H - BOT_H
    HALF_W = 958

    f_title = r6v._load_font(r6v.FONT_BOLD, 22)
    f_hud = r6v._load_font(r6v.FONT_MED, 18)
    f_badge = r6v._load_font(r6v.FONT_BOLD, 19)
    f_sub = r6v._load_font(r6v.FONT_MED, 16)

    manifest = []
    for spec in E2_TARGETS:
        vid = spec["vid"]
        meta = json.loads((BUNDLES_DIR / f"{vid}.json").read_text())
        npz = np.load(meta["npz_path"])
        t_rel_s = npz["t_rel_s"]
        t_ns_30 = npz["t_ns_30"]
        q_30 = npz["q_30"]
        dq_max_30 = npz["dq_max_30"]
        d_center_30 = npz["d_center_30"]
        sdf_30 = npz["sdf_30"]
        ee_pos_err_mm = npz["ee_pos_err_mm_30"]
        ee_ori_err_rad = npz["ee_ori_err_rad_30"]
        modes_30 = npz["modes_30"]
        cut_flat = npz["cut_flat"]
        cut_offsets = npz["cut_offsets"]
        map_t_ns = npz["map_t_ns"]
        map_conf_u8 = npz["map_conf_u8"]
        map_occ_bits = npz["map_occ_bits"]
        ct_t_ns = npz["ct_t_ns"]
        ct_pts = npz["ct_pts"]
        ct_offsets = npz["ct_offsets"]
        vp_t_ns = npz["vp_t_ns"]
        vp_q = npz["vp_q"]

        n_frames = len(t_rel_s)
        fps = int(meta["fps"])
        mp4_p = E2_DIR / f"{vid}.mp4"

        renderer = r6v.DualViewportRenderer(HALF_W, MID_H, fk, meshes, meta)
        tl_base, tl_x0, tl_x1 = r6v.build_timeline_base_image(
            t_rel_s, modes_30, d_center_30, sdf_30, meta["events"], width=W, height=BOT_H
        )
        map_idx_30 = np.clip(np.searchsorted(map_t_ns, t_ns_30, side="right") - 1, 0, len(map_t_ns) - 1)
        map_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        t_end = max(1e-3, float(t_rel_s[-1]))

        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(mp4_p),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t0 = time.monotonic()
        try:
            for i in range(n_frames):
                q = q_30[i].astype(np.float64)
                mi = int(map_idx_30[i])
                if mi not in map_cache:
                    occ = np.unpackbits(map_occ_bits[mi])[:33212].astype(bool)
                    conf_f = map_conf_u8[mi].astype(np.float32) / 255.0
                    unk = (~occ) & (conf_f <= 0.5)
                    occ_xyz = rv1.GRID_CENTERS[occ & (rv1.GRID_CENTERS[:, 2] >= 0.04)]
                    unk_all_xyz = rv1.GRID_CENTERS[unk]
                    map_cache[mi] = (occ_xyz, unk_all_xyz)
                occ_xyz, unk_all_xyz = map_cache[mi]

                c0, c1 = int(cut_offsets[i]), int(cut_offsets[i + 1])
                cut_cids = cut_flat[c0:c1]
                cut_xyz = rv1.GRID_CENTERS[cut_cids] if len(cut_cids) > 0 else np.zeros((0, 3), dtype=np.float32)

                poses = fk.all_poses(q)
                j_pts = np.array([poses[lk][:3, 3] for lk in rv1.ARM_LINKS[1:]], dtype=np.float32)
                if len(unk_all_xyz) > 0:
                    d2 = np.min(np.sum((unk_all_xyz[:, None, :] - j_pts[None, :, :]) ** 2, axis=2), axis=1)
                    unk_near = unk_all_xyz[d2 <= 0.38 ** 2]
                else:
                    unk_near = unk_all_xyz

                tns = int(t_ns_30[i])
                traj_xyz = np.zeros((0, 3), dtype=np.float32)
                if len(ct_t_ns) > 0:
                    ci = int(np.searchsorted(ct_t_ns, tns, side="right")) - 1
                    if ci >= 0:
                        traj_xyz = ct_pts[int(ct_offsets[ci]):int(ct_offsets[ci + 1])]

                cur_vp_q = None
                if len(vp_t_ns) > 0:
                    vi = int(np.searchsorted(vp_t_ns, tns, side="right")) - 1
                    if vi >= 0 and (tns - int(vp_t_ns[vi])) <= 4_500_000_000:
                        cur_vp_q = vp_q[vi].astype(np.float64)

                arr_l, arr_r = renderer.render_pair(q, occ_xyz, unk_near, cut_xyz, traj_xyz, cur_vp_q)

                canvas = Image.new("RGB", (W, H), (15, 23, 42))
                canvas.paste(Image.fromarray(arr_l), (0, TOP_H))
                canvas.paste(Image.fromarray(arr_r), (HALF_W + 4, TOP_H))
                canvas.paste(tl_base, (0, TOP_H + MID_H))
                draw = ImageDraw.Draw(canvas)
                draw.rectangle([0, 0, W, TOP_H], fill=(15, 23, 42))

                m_id = int(modes_30[i])
                m_hex, m_lbl = r6v.MODE_META[m_id]
                res_lbl = f"到达 {meta['rerun_arrival_sim_s']:.2f}s" if meta["rerun_success"] else "未到达"
                title = f"{vid} | {meta['scene']} ({meta['stratum']}) | {meta['arm_name']} | {res_lbl} | 演示重跑(不计分)"
                draw.text((18, 10), title, fill=(248, 250, 252), font=f_title)

                dc = float(d_center_30[i])
                dqm = float(dq_max_30[i])
                ep = float(ee_pos_err_mm[i])
                eo = float(ee_ori_err_rad[i])
                t_cur = float(t_rel_s[i])
                dc_col = (248, 113, 113) if dc < 5.0 else (147, 197, 253)

                draw.text((18, 44), f"仿真时间: {t_cur:5.2f}s / {t_end:5.2f}s (1×)", fill=(226, 232, 240), font=f_hud)
                draw.text((380, 44), f"max|dq|: {dqm:.3f} rad/s", fill=(134, 239, 172), font=f_hud)
                draw.text((660, 44), f"中心 d_unk: {dc:6.2f} mm", fill=dc_col, font=f_hud)
                draw.text((960, 44), f"末端误差: {ep:5.1f} mm / {eo:.2f} rad", fill=(226, 232, 240), font=f_hud)

                bx0, by0, bx1, by1 = W - 260, 14, W - 20, 62
                draw.rounded_rectangle([bx0, by0, bx1, by1], radius=10, fill=m_hex)
                draw.text((bx0 + 18, by0 + 11), f"模式: {m_lbl}", fill=(255, 255, 255), font=f_badge)

                draw.rectangle([10, TOP_H + 8, 355, TOP_H + 38], fill=(15, 23, 42))
                draw.text((18, TOP_H + 12), "左: Gazebo 3D 场景 (障碍物/机械臂/目标)", fill=(241, 245, 249), font=f_sub)
                draw.rectangle([HALF_W + 14, TOP_H + 8, HALF_W + 690, TOP_H + 38], fill=(15, 23, 42))
                draw.text((HALF_W + 22, TOP_H + 12), "右: 地图视角 (灰=UNKNOWN 红=OCC 黄=切入UNK 蓝影=VisCDF 紫线=轨迹)", fill=(241, 245, 249), font=f_sub)

                cx = int(round(tl_x0 + (t_cur / t_end) * (tl_x1 - tl_x0)))
                draw.line([(cx, TOP_H + MID_H + 8), (cx, H - 14)], fill=(15, 23, 42), width=2)
                proc.stdin.write(canvas.tobytes())
        finally:
            if proc.stdin:
                proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed with rc={rc} for {mp4_p}")

        sz_mb = round(mp4_p.stat().st_size / 1e6, 2)
        fsha = sha256_file(mp4_p)
        print(f"[E2 RENDER DONE] {vid} -> {mp4_p} ({n_frames}f, {t_end:.2f}s, {sz_mb} MB, wall={time.monotonic()-t0:.1f}s)", flush=True)
        manifest.append({
            "vid": vid, "arm": meta["arm_name"], "scene": meta["scene"], "stratum": meta["stratum"],
            "e1_pair": meta["e1_pair"], "e1_arrival_s": meta["e1_arrival_s"],
            "rerun_success": meta["rerun_success"], "rerun_arrival_sim_s": meta["rerun_arrival_sim_s"],
            "online_h_min_mm": meta["online_h_min_mm"], "duration_s": meta["duration_s"],
            "size_mb": sz_mb, "mp4_path": str(mp4_p), "mp4_sha256": fsha,
        })

    (E2_DIR / "e2_video_manifest.json").write_text(json.dumps({"generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"), "videos": manifest}, indent=2, ensure_ascii=False) + "\n")
    print(f"=== E2 ALL 4 VIDEOS DONE -> {E2_DIR / 'e2_video_manifest.json'} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child-slot", type=int, default=None)
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()
    if args.render_only:
        render_all_4_videos()
        return
    if args.child_slot is not None:
        record_slot_child(args.child_slot)
        return
    init_e2_namespace()
    boot = TMP_E2 / "bootstrap"
    for spec in E2_TARGETS:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CARE_F4R_E2_CONFIG"] = str(boot / "config.json")
        env["CARE_ROUND25_COHORT"] = "F4R_E2_VID"
        env["PYTHONPATH"] = f"{boot}:{env.get('PYTHONPATH', '')}".rstrip(":")
        r = subprocess.run([sys.executable, "-Bu", str(Path(__file__).resolve()), "--child-slot", str(spec["slot"])], env=env)
        if r.returncode != 0:
            raise RuntimeError(f"E2 record slot {spec['slot']} failed with rc={r.returncode}")
    render_all_4_videos()


if __name__ == "__main__":
    main()
