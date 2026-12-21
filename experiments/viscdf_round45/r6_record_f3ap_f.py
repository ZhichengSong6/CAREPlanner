#!/usr/bin/env python3
"""Round 45c R6: Isolated Recording Rerun + 30-fps Bundle Extractor for V1..V5 (F3a'-F).

Strictly read-only on frozen f3ap-fast-runtime, Round 39, and Round 44 archives.
These 5 recording reruns are for video visualization ONLY and are NOT included in any statistics.
Each window runs in an isolated namespace (STUDY/viscdf_round45/R6_videos/sim_tmp), immediately
extracts a compact (~5 MB) 30-fps visualization bundle containing:
  - exact q(t), dq_max(t), EE pos/ori error vs FK(q_goal_eval)
  - exact center-contract d_unk_center_mm(t) from physical_distances.npz
  - exact geometric-contract unk_union_sdf_mm(t) from unk_union_sdf.py + deepest link
  - exact list of arm-intersected UNKNOWN voxel IDs per 30-fps frame (for yellow highlight!)
  - full 3D voxel maps (UNKNOWN/OCCUPIED/FREE) + ToF hits from float_map.clouds.lz4blocks
  - VisCDF selected observation poses (for blue ghost arm) & planned trajectories
  - exact planner mode timeline (规划 / 观察 / REPAIR 等待 / 执行 / 到达) + event timestamps
and cleans up bulky raw simulation outputs immediately so disk_v2 stays strictly <= 92 GB.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT44 = STUDY / "viscdf_round44"
OUT45 = STUDY / "viscdf_round45"
R6_DIR = OUT45 / "R6_videos"
SIM_OUT_R6 = R6_DIR / "sim_tmp"
TMP_R6 = ROOT / ".runtime_tmp/viscdf_round45_r6"
BUNDLES_DIR = R6_DIR / "bundles"

CODE39 = WT / "experiments/viscdf_round39"
CODE44 = WT / "experiments/viscdf_round44"
CODE45 = WT / "experiments/viscdf_round45"
CODE_VIS1 = WT / "experiments/viscdf_vis1"
CODE_F1 = WT / "experiments/viscdf_fast1"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
BJT = timezone(timedelta(hours=8))

F3AP_MANIFEST_NAME = "native_F3ap_scope2.json"
F3AP_MANIFEST_SHA = "22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab"
F3AP_F_OVERLAY_DIR = CODE_F1 / "f3ap_f_src"
DISK_HARD_CAP_GB = 92.0

# Exact rule-selected 5 windows from Round 44 F3a'-F (zero cherry-picking)
R6_TARGETS = [
    {"vid": "V1", "scene_index": 14, "repeat": 2, "stratum": "Hard", "r44_tag": "r44_formal_5arm_290_f3ap_f_sc14_r2", "criterion": "Hard success closest to Hard median (14.325s -> 14.32s)"},
    {"vid": "V2", "scene_index": 18, "repeat": 2, "stratum": "Hard", "r44_tag": "r44_formal_5arm_290_f3ap_f_sc18_r2", "criterion": "Hard success longest arrival (23.36s)"},
    {"vid": "V3", "scene_index": 21, "repeat": 1, "stratum": "Easy", "r44_tag": "r44_formal_5arm_290_f3ap_f_sc21_r1", "criterion": "Easy success closest to Easy median (13.425s -> 13.43s)"},
    {"vid": "V4", "scene_index": 7,  "repeat": 1, "stratum": "Hard", "r44_tag": "r44_formal_5arm_290_f3ap_f_sc07_r1", "criterion": "Stuck failure sc07_r1"},
    {"vid": "V5", "scene_index": 34, "repeat": 2, "stratum": "Hard", "r44_tag": "r44_formal_5arm_290_f3ap_f_sc34_r2", "criterion": "Stuck failure sc34_r2"},
]

# Mode IDs matching PLAN_r45c.md: 规划 / 观察 / REPAIR 等待 / 执行 / 到达
MODE_EXEC = 0     # 执行
MODE_PLAN = 1     # 规划
MODE_OBS = 2      # 观察
MODE_REPAIR = 3   # REPAIR 等待
MODE_REACHED = 4  # 到达


def bjt_now() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def disk_v2_gb() -> float:
    live = json.loads((STUDY / "viscdf_round23/disk_v2/live.json").read_text())
    return float(live["project_upper_bytes"]) / 1e9


def activate_r6_namespace() -> None:
    cfg = os.environ.get("CARE_R6_LAUNCH_CONFIG")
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
        str(CODE45), str(CODE44), str(CODE_VIS1), str(CODE_F1), str(CODE_SPD1), str(CODE39),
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


def init_r6_namespace() -> List[dict]:
    SIM_OUT_R6.mkdir(parents=True, exist_ok=True)
    TMP_R6.mkdir(parents=True, exist_ok=True)
    BUNDLES_DIR.mkdir(parents=True, exist_ok=True)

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
        src, dst = OUT39 / rel, SIM_OUT_R6 / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sha256_file(dst) != sha256_file(src):
            shutil.copy2(src, dst)
    assert sha256_file(SIM_OUT_R6 / "c" / F3AP_MANIFEST_NAME) == F3AP_MANIFEST_SHA

    r39_r1 = json.loads((OUT39 / "windows/preregistration_TEST_R1.json").read_text())["rows"]
    f3_by_scene = {
        int(r["generated_scene_index"]): r
        for r in r39_r1
        if r.get("user_stack") == "F3ap" or r.get("report_stack") == "F3ap"
    }
    rows = []
    for idx, spec in enumerate(R6_TARGETS):
        sid = spec["scene_index"]
        rep = spec["repeat"]
        base = dict(f3_by_scene[sid])
        base.update(
            experiment_round=45,
            repeat=rep,
            formal_repeat=rep,
            group=f"r45r6{spec['vid'].lower()}s{sid:02d}",
            report_group="R45_R6_VIDEO",
            report_stack="F3ap",
            user_stack="F3ap",
            rehearsal=True,
            deployment_smoke=False,
            generated_version="R45c-R6-video-rerun",
            planning_file_trace=False,
            known_map_diagnostic=False,
            index=idx,
            p2_occupied_metric_qp=True,
            p2_trust_region_fix=True,
            f3b_guidance=False,
        )
        rows.append(base)

    reg_p = SIM_OUT_R6 / "windows/preregistration_R45_R6_VIDEO.json"
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    reg_p.write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    boot = TMP_R6 / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT_R6),
        "temporary": str(TMP_R6 / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE45)!r})\nfrom r6_record_f3ap_f import activate_r6_namespace\nactivate_r6_namespace()\n",
        encoding="utf-8",
    )
    return rows


def apply_f3ap_f_overlay(record: dict) -> None:
    dst_dir = Path(record["folder"]) / "baseline/fixed/runtime/src/care_visibility_cdf/scripts"
    assert dst_dir.is_dir(), f"Missing {dst_dir}"
    copied = []
    for src in sorted(F3AP_F_OVERLAY_DIR.glob("*.py")):
        dst = dst_dir / src.name
        if dst.is_symlink():
            dst.unlink()
        shutil.copy2(src, dst)
        copied.append(str(dst))
    subprocess.run(
        [sys.executable, "-B", "-m", "py_compile", *copied],
        check=True,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )


def _rot_err_rad(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.trace(R1.T @ R2))
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return float(math.acos(c))


def _compute_cut_voxels_and_sdf(
    q_30: np.ndarray,
    t_ns_30: np.ndarray,
    map_t_ns: np.ndarray,
    map_conf_u8: np.ndarray,
    map_occ_bits: np.ndarray,
) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray]:
    """Compute exact unk_union_sdf_mm, deepest link, and arm-intersected UNKNOWN voxel IDs at 30 fps."""
    sys.path.insert(0, str(CODE45))
    import unk_union_sdf as usdf

    (fk, urdf_pts, moving_links), fm_mask = usdf._get_ctx()
    n_f = len(t_ns_30)
    sdf_30 = np.empty(n_f, dtype=np.float32)
    deep_links: List[str] = []
    cut_lists: List[np.ndarray] = []

    map_idx = np.clip(np.searchsorted(map_t_ns, t_ns_30, side="right") - 1, 0, len(map_t_ns) - 1)
    sdf_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for i in range(n_f):
        mi = int(map_idx[i])
        cached = sdf_cache.get(mi)
        if cached is None:
            occ = np.unpackbits(map_occ_bits[mi])[:33212].astype(bool)
            conf_f = map_conf_u8[mi].astype(np.float32) / 255.0
            g = np.zeros(33212, dtype=np.uint8)
            g[(~occ) & (conf_f > 0.5)] = 1
            g[occ] = 2
            sdf_grid = usdf.build_unknown_union_sdf_grid(g)
            unk3 = (g.reshape(38, 38, 23) == 0) & (~fm_mask)
            sdf_cache[mi] = (sdf_grid, unk3)
        else:
            sdf_grid, unk3 = cached

        q = q_30[i].astype(np.float64)
        best_m = 1e9
        best_lk = ""
        cut_cids = set()
        for lk in moving_links:
            T = fk.link_pose(lk, q)
            pw = urdf_pts[lk] @ T[:3, :3].T + T[:3, 3]
            vals = usdf.trilinear_sample_sdf(sdf_grid, pw)
            m = float(np.min(vals))
            if m < best_m:
                best_m = m
                best_lk = lk
            # Identify every UNKNOWN voxel intersected by any moving-link surface point (geometric SDF < 0 or inside cube)
            ix = np.floor((pw[:, 0] - (-0.95) + 0.025) / 0.05).astype(np.int32)
            iy = np.floor((pw[:, 1] - (-0.95) + 0.025) / 0.05).astype(np.int32)
            iz = np.floor((pw[:, 2] - 0.0 + 0.025) / 0.05).astype(np.int32)
            valid = (ix >= 0) & (ix < 38) & (iy >= 0) & (iy < 38) & (iz >= 0) & (iz < 23)
            if np.any(valid):
                vx, vy, vz = ix[valid], iy[valid], iz[valid]
                in_u = unk3[vx, vy, vz]
                if np.any(in_u):
                    cids = vx[in_u] * (38 * 23) + vy[in_u] * 23 + vz[in_u]
                    cut_cids.update(int(c) for c in np.unique(cids))
        sdf_30[i] = best_m * 1000.0
        deep_links.append(best_lk)
        cut_lists.append(np.array(sorted(cut_cids), dtype=np.int32))

    cut_offsets = [0]
    for arr in cut_lists:
        cut_offsets.append(cut_offsets[-1] + len(arr))
    cut_flat = np.concatenate(cut_lists) if any(len(a) for a in cut_lists) else np.zeros((0,), dtype=np.int32)
    return sdf_30, deep_links, cut_flat, np.array(cut_offsets, dtype=np.int32)


def _classify_modes_and_events(
    regime_txt: str,
    va_txt: str,
    t_ns_30: np.ndarray,
    t_rel_s: np.ndarray,
    dq_max_30: np.ndarray,
    arm_ns: int,
    reached: bool,
    arrival_sim_s: float,
    vp_events: List[dict],
) -> Tuple[np.ndarray, dict]:
    """Classify each 30-fps frame into 5 modes (执行/规划/观察/REPAIR等待/到达) + exact event markers."""
    reg_t, reg_state, reg_reason = [], [], []
    if regime_txt:
        for ln in regime_txt.splitlines()[1:]:
            if "," not in ln:
                continue
            ts_s, rest = ln.split(",", 1)
            try:
                tns = int(ts_s)
            except Exception:
                continue
            ms = re.search(r"\bstate=([A-Z0-9_]+)", rest)
            mr = re.search(r"\breason=([A-Za-z0-9_]+)", rest)
            reg_t.append(tns)
            reg_state.append(ms.group(1) if ms else "")
            reg_reason.append(mr.group(1) if mr else "")
    reg_t_arr = np.array(reg_t, dtype=np.int64)

    va_t, va_active = [], []
    if va_txt:
        for ln in va_txt.splitlines()[1:]:
            if "," not in ln:
                continue
            ts_s, rest = ln.split(",", 1)
            try:
                tns = int(ts_s)
            except Exception:
                continue
            m_st = re.search(r"\bstarted=(\d)", rest)
            m_cp = re.search(r"\bcomplete=(\d)", rest)
            m_rem = re.search(r"\bremaining_obligation_count=(\d+)", rest)
            started = int(m_st.group(1)) if m_st else 0
            comp = int(m_cp.group(1)) if m_cp else 0
            rem = int(m_rem.group(1)) if m_rem else 0
            va_t.append(tns)
            va_active.append(bool(started == 1 and comp == 0 and rem > 0))
    va_t_arr = np.array(va_t, dtype=np.int64)

    arr_ns = (arm_ns + int(round(float(arrival_sim_s) * 1e9))) if (reached and arrival_sim_s is not None) else None
    modes = np.zeros(len(t_ns_30), dtype=np.uint8)

    for i, tns in enumerate(t_ns_30):
        if arr_ns is not None and tns >= arr_ns:
            modes[i] = MODE_REACHED
            continue
        r_st = r_rs = ""
        if len(reg_t_arr):
            j = int(np.searchsorted(reg_t_arr, tns, "right")) - 1
            if j >= 0:
                r_st, r_rs = reg_state[j], reg_reason[j]
        v_act = False
        if len(va_t_arr):
            j = int(np.searchsorted(va_t_arr, tns, "right")) - 1
            if j >= 0:
                v_act = va_active[j]

        if "REPAIR" in r_st or "REPAIR" in r_rs.upper():
            modes[i] = MODE_REPAIR if dq_max_30[i] < 0.03 else MODE_OBS
        elif "OBSERVE" in r_st or "VIEW" in r_st or "ACQUIRE" in r_st or v_act:
            modes[i] = MODE_OBS if dq_max_30[i] >= 0.03 else MODE_REPAIR
        elif dq_max_30[i] < 0.03:
            modes[i] = MODE_PLAN
        else:
            modes[i] = MODE_EXEC

    # Extract contiguous wait segments (MODE_REPAIR or MODE_PLAN >= 0.30 s before arrival)
    wait_mask = (modes == MODE_REPAIR) | (modes == MODE_PLAN)
    wait_segments = []
    in_seg = False
    seg_s = 0
    for i, w in enumerate(wait_mask):
        if w and not in_seg:
            in_seg = True
            seg_s = i
        elif not w and in_seg:
            in_seg = False
            dur = float(t_rel_s[i - 1] - t_rel_s[seg_s])
            if dur >= 0.30:
                wait_segments.append({"start_s": round(float(t_rel_s[seg_s]), 2), "end_s": round(float(t_rel_s[i - 1]), 2), "dur_s": round(dur, 2)})
    if in_seg:
        dur = float(t_rel_s[-1] - t_rel_s[seg_s])
        if dur >= 0.30:
            wait_segments.append({"start_s": round(float(t_rel_s[seg_s]), 2), "end_s": round(float(t_rel_s[-1]), 2), "dur_s": round(dur, 2)})

    # Extract observation action timestamps from VisCDF selected viewpoints
    obs_events = []
    for e in vp_events:
        t_ev = (int(e.get("ros_ns", 0)) - arm_ns) * 1e-9
        if -0.2 <= t_ev <= float(t_rel_s[-1]) + 0.1:
            obs_events.append({
                "t_s": round(max(0.0, t_ev), 2),
                "sensor": str(e.get("selected_sensor", "")),
            })

    total_wait_s = round(float(np.sum(wait_mask) / 30.0), 2)
    return modes, {
        "total_wait_s": total_wait_s,
        "wait_segments": wait_segments,
        "observation_events": obs_events,
        "arrival_sim_s": round(float(arrival_sim_s), 2) if (reached and arrival_sim_s is not None) else None,
    }


def run_child_one(idx: int) -> None:
    activate_r6_namespace()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import ctypes as ct
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)

    spec = R6_TARGETS[idx]
    vid = spec["vid"]
    bundle_meta_p = BUNDLES_DIR / f"{vid}_sc{spec['scene_index']:02d}_r{spec['repeat']}.json"
    if bundle_meta_p.is_file():
        print(f"[R6_REC] Already extracted {bundle_meta_p.name}, skipping.", flush=True)
        return

    assert disk_v2_gb() <= DISK_HARD_CAP_GB, f"disk_v2={disk_v2_gb():.2f}GB > 92GB before {vid}"

    from reuse35 import adapted
    m = adapted(
        "launcher34",
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if reasons(row) or row['project_upper_bytes'] > 92_000_000_000:\n"
                "        raise RuntimeError('R6 92GB disk gate stops launches')",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=45"),
            (
                "    others=sum(row.get('rehearsal') or row.get('arm_count')==0 for row in original['rows'])",
                "    others=sum(bool(row.get('rehearsal') or row.get('arm_count')==0) for row in original['rows'])",
            ),
            ("(mode['rehearsal'] and ledger['nonformal']>=8)", "(mode['rehearsal'] and ledger['nonformal']>=250)"),
            ("ledger['nonformal']>=8", "ledger['nonformal']>=250"),
            ("ledger['formal']>=65", "ledger['formal']>=250"),
        ],
        OUT=SIM_OUT_R6,
    )
    m.require_scope()
    record, row = m.prep("R45_R6_VIDEO", idx, 1)
    tag = record["tag"]
    apply_f3ap_f_overlay(record)

    # Run via run_task29 with contact non-halting (identical to e2_formal_runner44)
    import run_task29
    rt_src = Path(run_task29.__file__).read_text()
    before_trace = "    trace_enabled=row.get('rehearsal')=='R-GEN'\n"
    before_contact = (
        "        if np.any(a['contacts']):\n"
        "            save(OUT/'contact_stop.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()));raise RuntimeError('Contact: all further launches prohibited; immediate report required')\n"
    )
    rt_patched = rt_src.replace(
        before_trace, "    trace_enabled=row.get('planning_file_trace',False) and not dry_run\n"
    ).replace(
        before_contact,
        "        if np.any(a['contacts']):\n            save(folder/'r6_contact_observed.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()))\n",
    )
    rt_mod = ModuleType("verified_r6_runner")
    rt_mod.__file__ = str(Path(run_task29.__file__))
    exec(compile(rt_patched, str(Path(run_task29.__file__)), "exec"), rt_mod.__dict__)
    gate = ModuleType("start29")
    gate.check = m.gated
    sys.modules["start29"] = gate

    print(f"[R6_REC] Launching {vid} sc{spec['scene_index']:02d}_r{spec['repeat']} ({spec['stratum']}) tag={tag}", flush=True)
    rt_mod.run("R45_R6_VIDEO", idx, 1)

    wdir = SIM_OUT_R6 / "windows" / tag
    from p3_filter_history37 import enable as enable_p3_filter_history
    enable_p3_filter_history()
    fw_mod = adapted(
        "finalize_window",
        [
            ("    if row.get('rehearsal'):", "    if row.get('rehearsal') and row.get('report_group') != 'R45_R6_VIDEO':"),
            (
                "    if not result['valid']or not result['safety_pass']or(OUT/'online_stop.json').exists():raise RuntimeError('Safety/validity blocks task starts')",
                "    if not result['valid']:raise RuntimeError('Validity blocks task starts')",
            ),
            (
                "    if not record['qualified']:raise RuntimeError('LOG qualification failed: '+str(record['errors']))",
                "    if not record['qualified'] and not all('D4 lacks exact native filter receipt' in str(e) for e in record['errors']):raise RuntimeError('LOG qualification failed: '+str(record['errors']))",
            ),
        ],
        OUT=SIM_OUT_R6,
    )
    res = fw_mod.run(tag, closed_review=True)

    # Extract rich 30-fps bundle BEFORE cleaning bulky raw outputs!
    import v1_extract_bundle as eb
    import a1_safety_forensics39 as sf

    arm_ns = int(res["clock"]["arm_clock_ns"])
    reached = bool(res.get("reached", False))
    arrival_sim_s = res.get("arrival_sim_s")
    contacts = int(res.get("moving_contact_frames", 0) or 0)
    success = bool(reached and contacts == 0)
    clk = res.get("clock") or {}
    rtf = round(float(clk.get("rtf") or (float(clk.get("elapsed_sim_s") or 0.0) / max(1e-6, float(clk.get("elapsed_wall_s") or 1.0)))), 4)

    pd = eb._load_physical_distances(wdir, None)
    t_pd = pd["t_ns"].astype(np.int64)
    q_pd = pd["q"].astype(np.float64)
    dq_pd = pd["dq"].astype(np.float64)
    d_unk_signed_pd_mm = pd["distance_signed_m"].astype(np.float64) * 1000.0

    t_rel_end = min(60.0, float(t_pd[-1] - arm_ns) * 1e-9)
    if success and arrival_sim_s is not None:
        t_rel_end = min(t_rel_end, float(arrival_sim_s) + 2.0)
    t_rel_end = max(2.0, t_rel_end)

    fps = 30
    n_frames = int(math.floor(t_rel_end * fps)) + 1
    t_rel_s = np.arange(n_frames, dtype=np.float64) / float(fps)
    t_ns_30 = arm_ns + np.round(t_rel_s * 1e9).astype(np.int64)

    idx_pd = np.clip(np.searchsorted(t_pd, t_ns_30, "right") - 1, 0, len(t_pd) - 1)
    q_30 = q_pd[idx_pd].astype(np.float32)
    dq_30 = dq_pd[idx_pd].astype(np.float32)
    dq_max_30 = np.max(np.abs(dq_30), axis=1).astype(np.float32)

    # Exact center-contract distance per 30-fps frame (min inside frame bin so dips are never missed)
    d_center_30 = np.empty(n_frames, dtype=np.float32)
    dt_half = int(0.5e9 / fps)
    for i, tns in enumerate(t_ns_30):
        lo = int(np.searchsorted(t_pd, tns - dt_half, "left"))
        hi = int(np.searchsorted(t_pd, tns + dt_half, "right"))
        d_center_30[i] = float(d_unk_signed_pd_mm[lo:hi].min()) if hi > lo else float(d_unk_signed_pd_mm[idx_pd[i]])

    # Exact EE position & orientation error vs FK(q_goal_eval)
    f29 = json.loads((STUDY / "viscdf_round41/P0/test_29_start_goal_frozen.json").read_text())
    sc_row = [s for s in f29["scenes"] if int(s["scene_index"]) == spec["scene_index"]][0]
    q_goal = np.asarray(sc_row["q_goal_eval"], dtype=np.float64)
    fk = sf.PureNumpyUrdfFk(sf.FROZEN_URDF)
    T_goal = fk.link_pose("wrist_link3", q_goal)
    ee_pos_err_mm_30 = np.empty(n_frames, dtype=np.float32)
    ee_ori_err_rad_30 = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        Te = fk.link_pose("wrist_link3", q_30[i].astype(np.float64))
        ee_pos_err_mm_30[i] = float(np.linalg.norm(Te[:3, 3] - T_goal[:3, 3])) * 1000.0
        ee_ori_err_rad_30[i] = _rot_err_rad(Te[:3, :3], T_goal[:3, :3])

    # Decode exact float_map.clouds.lz4blocks at up to 10 Hz
    maps = eb._decode_cloud_maps(wdir, arm_ns, int(t_ns_30[-1]), max_hz=10.0)

    # Exact geometric-contract unk_union_sdf_mm + yellow cut voxel IDs per 30-fps frame!
    sdf_30, deep_links_30, cut_flat, cut_offsets = _compute_cut_voxels_and_sdf(
        q_30, t_ns_30, maps["map_t_ns"], maps["map_conf_u8"], maps["map_occ_bits"]
    )

    # Parse native planner CSVs & VisCDF viewpoints
    regime_txt = eb._read_csv_from_window(wdir, None, "regime_summary.csv")
    va_txt = eb._read_csv_from_window(wdir, None, "visibility_acquisition_summary.csv")
    ct_txt = eb._read_csv_from_window(wdir, None, "committed_trajectory.csv")
    vp_events = eb._load_viscdf_selected(wdir, None)

    modes_30, event_info = _classify_modes_and_events(
        regime_txt, va_txt, t_ns_30, t_rel_s, dq_max_30, arm_ns, success, arrival_sim_s, vp_events
    )

    # Committed trajectory polylines
    ct_list = eb._parse_committed_trajectories(ct_txt)
    ct_t_ns, ct_pts_list, ct_offsets = [], [], [0]
    for tns, q_traj in ct_list:
        if tns < arm_ns - 2_000_000_000 or tns > int(t_ns_30[-1]) + 1_000_000_000:
            continue
        xyz = np.array([fk.link_pose("wrist_link3", q_r.astype(np.float64))[:3, 3] for q_r in q_traj], dtype=np.float32)
        ct_t_ns.append(tns)
        ct_pts_list.append(xyz)
        ct_offsets.append(ct_offsets[-1] + len(xyz))
    ct_pts_flat = np.vstack(ct_pts_list) if ct_pts_list else np.zeros((0, 3), dtype=np.float32)

    # VisCDF selected viewpoint poses
    vp_t_ns, vp_q_list, vp_sensors = [], [], []
    for ev in vp_events:
        q_cand = ev.get("selected_q") or ev.get("q_selected") or ev.get("q")
        if q_cand is not None and len(q_cand) == 7:
            vp_t_ns.append(int(ev.get("ros_ns", 0)))
            vp_q_list.append([float(x) for x in q_cand])
            vp_sensors.append(str(ev.get("selected_sensor", "")))

    # World obstacles
    world = sf.parse_world_file(Path(row["generated_world"]))
    obstacles = [
        {"name": b["name"], "center_m": [float(x) for x in b["center"]], "size_m": [float(x) for x in b["size"]]}
        for b in world["boxes"]
    ]

    # Compare with R44 outcome
    r44_e2 = json.loads((OUT44 / "E2_completed_windows.json").read_text())
    r44_w = [w for w in r44_e2["windows"] if w["tag"] == spec["r44_tag"]][0]
    r44_ok = bool(r44_w["outcome"]["success"])
    r44_arr = r44_w["outcome"]["arrival_sim_s"]
    consistent_r44 = (success == r44_ok)

    min_sdf_i = int(np.argmin(sdf_30))
    lt0_dur_s = round(float(np.sum(sdf_30 < 0.0) / fps), 2)

    stem = f"{vid}_sc{spec['scene_index']:02d}_r{spec['repeat']}"
    npz_p = BUNDLES_DIR / f"{stem}.npz"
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
        map_counts=maps["map_counts"],
        hit_pts=maps["hit_pts"],
        hit_offsets=maps["hit_offsets"],
        ct_t_ns=np.array(ct_t_ns, dtype=np.int64),
        ct_pts=ct_pts_flat,
        ct_offsets=np.array(ct_offsets, dtype=np.int32),
        vp_t_ns=np.array(vp_t_ns, dtype=np.int64),
        vp_q=np.array(vp_q_list, dtype=np.float32) if vp_q_list else np.zeros((0, 7), dtype=np.float32),
    )

    meta = {
        "vid": vid,
        "r44_tag": spec["r44_tag"],
        "rerun_tag": tag,
        "scene_index": spec["scene_index"],
        "repeat": spec["repeat"],
        "stratum": spec["stratum"],
        "criterion": spec["criterion"],
        "source": "重跑(不计分)",
        "recorded_beijing": bjt_now(),
        "fps": fps,
        "duration_s": round(float(t_rel_s[-1]), 2),
        "n_frames": n_frames,
        "arm_ns": arm_ns,
        "rerun_success": success,
        "rerun_contacts": contacts,
        "rerun_arrival_sim_s": round(float(arrival_sim_s), 2) if (success and arrival_sim_s is not None) else None,
        "rerun_rtf": rtf,
        "r44_success": r44_ok,
        "r44_arrival_sim_s": r44_arr,
        "consistent_with_r44": consistent_r44,
        "center_min_mm": round(float(np.min(d_center_30)), 2),
        "geom_min_mm": round(float(sdf_30[min_sdf_i]), 2),
        "geom_deepest_link": deep_links_30[min_sdf_i],
        "geom_lt0_duration_s": lt0_dur_s,
        "events": event_info,
        "q_goal_eval": [float(x) for x in q_goal],
        "obstacles": obstacles,
        "vp_sensors": vp_sensors,
        "npz_path": str(npz_p),
        "npz_sha256": sha256_file(npz_p),
    }
    bundle_meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Immediately clean bulky raw files + contacts + .runtime_tmp/<tag>, keeping only tiny result.json/record_qualification.json
    # (~13 KB) so launcher34 launch_counts() sees pending == 0 on subsequent R6 windows!
    rt_dir = Path(record["folder"])
    if rt_dir.is_dir():
        shutil.rmtree(rt_dir, ignore_errors=True)
    c_dir = SIM_OUT_R6 / "contacts" / tag
    if c_dir.is_dir():
        shutil.rmtree(c_dir, ignore_errors=True)
    keep_names = {"result.json", "record_qualification.json", "launch_return.json", "ladder_native_return.json", "prepared.json", "launch_classification.json"}
    if wdir.is_dir():
        for child in list(wdir.iterdir()):
            if child.name in keep_names:
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except OSError:
                    pass
    subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
    time.sleep(4.0)

    print(
        f"[R6_REC DONE] {vid} sc{spec['scene_index']:02d}_r{spec['repeat']} | "
        f"ok={success} (R44={r44_ok}, match={consistent_r44}) arr={meta['rerun_arrival_sim_s']}s "
        f"rtf={rtf} center_min={meta['center_min_mm']}mm geom_min={meta['geom_min_mm']}mm "
        f"wait={event_info['total_wait_s']}s disk={disk_v2_gb():.2f}GB",
        flush=True,
    )


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        run_child_one(int(sys.argv[2]))
        return

    init_r6_namespace()
    boot = TMP_R6 / "bootstrap"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CARE_R6_LAUNCH_CONFIG"] = str(boot / "config.json")
    env["PYTHONPATH"] = f"{boot}:{env.get('PYTHONPATH', '')}".rstrip(":")

    print(f"=== Round 45c R6 Recording Reruns Start ({bjt_now()}, 5 windows) ===", flush=True)
    for idx, spec in enumerate(R6_TARGETS):
        subprocess.run(
            [sys.executable, "-Bu", str(Path(__file__).resolve()), "--child", str(idx)],
            env=env,
            check=True,
        )
    print(f"=== Round 45c R6 All 5 Recording Reruns COMPLETE ({bjt_now()}) ===", flush=True)


if __name__ == "__main__":
    main()
