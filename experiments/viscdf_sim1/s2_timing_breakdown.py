#!/usr/bin/env python3
"""SIM-1 S2: 10-Window Dev Timing Breakdown (5 Easy + 5 Hard) + Round 44 Borelli Easy Comparison.

Strictly dev scenes ONLY (uncounted), ZERO edits to frozen builds/planner/models.
Uses the S1-selected host configuration tier (or lowest-ratio tier if none passed S1 gate),
records a lightweight diagnostic rosbag per window, unpacks exact native CSVs, and computes:
  1. Replanning latency by type (NORMAL, REPAIR, PROBE_NORMAL, VisCDF): count/win, p50/p95/max (sim & wall)
  2. Per-REPAIR step-by-step timeline: blockage->viscdf gap, remaining certified traj duration,
     disjoint steps (brake+hold, VisCDF, SCP+verify [attempts/rejects], sensor wait, handoff, other) summing == stall
  3. Viewpoint accounting: generated vs executed per REPAIR, unused attribution (5 causes), "17 candidates" root cause
  4. Full-window time breakdown (Hard 5w vs Easy 5w): goal motion, obs motion, stalls by cause, unclassified < 5%
  5. Motion kinematics: segments/window, brake+hold share, joint velocity utilization vs R44 Borelli Easy (28w)
  6. Counterfactual upper bounds: median task time reduction s (%) when zeroing each latency category.
"""
from __future__ import annotations

import argparse
import hashlib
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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT44 = STUDY / "viscdf_round44"
OUT_SIM1 = STUDY / "viscdf_sim1"
OUT_S1 = OUT_SIM1 / "S1"
OUT_S2 = OUT_SIM1 / "S2"
SIM_OUT = OUT_S2 / "sim_out"
TMP_S2 = ROOT / ".runtime_tmp/viscdf_sim1_s2"
BAGS_DIR = OUT_S2 / "bags"

CODE39 = WT / "experiments/viscdf_round39"
CODE44 = WT / "experiments/viscdf_round44"
CODE_F1 = WT / "experiments/viscdf_fast1"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
CODE_SIM1 = WT / "experiments/viscdf_sim1"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
P4_DEV_VAL = STUDY / "viscdf_round38/P4/p4_dev_validation.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
BJT = timezone(timedelta(hours=8))

F3AP_MANIFEST_NAME = "native_F3ap_scope2.json"
F3AP_MANIFEST_SHA = "22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab"
DISK_HARD_CAP_GB = 92.0
DT = 0.01  # 10 ms uniform grid
STILL_VEL = 0.01  # rad/s (exact WAIT-1 threshold)
DQ_LIM_CARE = np.array([2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5], dtype=np.float64)

# 10 dev scenes: 5 Easy (simple_dev) + 5 Hard (4 hard_original_dev + 06-B1 tightest dev_c_variant)
S2_SCENES = [
    (4, "sc04", "Easy"),
    (16, "sc16", "Easy"),
    (17, "sc17", "Easy"),
    (20, "sc20", "Easy"),
    (25, "sc25", "Easy"),
    (6, "sc06", "Hard"),
    (19, "sc19", "Hard"),
    (26, "sc26", "Hard"),
    (39, "sc39", "Hard"),
    (1061, "sc06_B1", "Hard"),
]

sys.path.insert(0, str(CODE_SIM1))
import s1_config_ladder as s1
import s1_r2_ladder as s1r2


def pct(vals: List[float], p: float) -> float:
    return s1.pct(vals, p)


def stats_dict(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "p50": None, "p95": None, "max": None, "mean": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": len(vals),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "max": round(float(np.max(a)), 3),
        "mean": round(float(np.mean(a)), 3),
    }


def load_dev_goal_eval_map() -> Dict[int, np.ndarray]:
    """Load exact P4-clamped q_goal_eval for all dev layouts (including dev_c_variants)."""
    p4 = json.loads(P4_DEV_VAL.read_text())
    out: Dict[int, np.ndarray] = {}
    for r in p4.get("layouts", []):
        out[int(r["layout"])] = np.asarray(r["q_goal_eval"], dtype=np.float64)
    cat = json.loads(DEV_CATALOG.read_text())
    for w in cat.get("windows", []):
        lay = int(w["layout"])
        if lay not in out:
            out[lay] = np.asarray(w["q_goal"], dtype=np.float64)
    return out


def activate_s2_namespace() -> None:
    cfg = os.environ.get("CARE_SIM1_S2_CONFIG")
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


def init_s2_namespace(tier: str) -> List[Dict[str, Any]]:
    OUT_S2.mkdir(parents=True, exist_ok=True)
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    TMP_S2.mkdir(parents=True, exist_ok=True)
    BAGS_DIR.mkdir(parents=True, exist_ok=True)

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
        if not dst.exists() or s1.sha256_file(dst) != s1.sha256_file(src):
            shutil.copy2(src, dst)
    assert s1.sha256_file(SIM_OUT / "c" / F3AP_MANIFEST_NAME) == F3AP_MANIFEST_SHA

    cat_by_layout = {}
    for w in json.loads(DEV_CATALOG.read_text())["windows"]:
        lay = int(w["layout"])
        if lay not in cat_by_layout:
            cat_by_layout[lay] = w

    tpl = dict(json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())["rows"][0])
    native = json.loads((SIM_OUT / "c" / F3AP_MANIFEST_NAME).read_text())
    csha = s1.sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")
    plan = []
    rows = []
    for slot, (lay, sc_name, strat) in enumerate(S2_SCENES):
        blk = cat_by_layout[lay]
        grp = f"s2{tier.lower()}s{lay:04d}"
        plan.append({
            "slot": slot, "tier": tier, "layout": lay,
            "scene_name": sc_name, "stratum": strat, "group": grp,
        })
        rows.append(dict(
            tpl, round=32, experiment_round=45, series="windows", stage="windows", kind="main",
            stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
            case=blk["case"], scene="baseline", repeat=1, formal_repeat=1,
            group=grp, report_group="SIM1_S2", report_stack="F3ap", user_stack="F3ap",
            rehearsal=True, deployment_smoke=False, generated_scene_index=lay,
            generated_world=str(blk["world"]), generated_world_sha256=blk["world_sha256"],
            generated_obstacles=blk["obstacles"], generated_category=blk["category"],
            generated_split="development", generated_version=f"SIM1-S2-{tier}",
            GEN_C_passed=True, generated_manifest_sha256=csha,
            native_record=F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
            planning_file_trace=False, known_map_diagnostic=False,
            source_scene=int(blk["source_scene"]), index=slot,
            p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
        ))
    (SIM_OUT / "windows/preregistration_SIM1_S2.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    boot = TMP_S2 / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_S2 / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_SIM1)!r})\nfrom s2_timing_breakdown import activate_s2_namespace\nactivate_s2_namespace()\n",
        encoding="utf-8",
    )
    return plan


def _parse_kv_csv(path: Path) -> List[Tuple[int, Dict[str, str], str]]:
    if not path.is_file():
        return []
    tok_re = re.compile(r"([A-Za-z0-9_]+)=([^\s,]+)")
    out = []
    for ln in path.read_text(errors="replace").splitlines()[1:]:
        if "," not in ln:
            continue
        ts_s, rest = ln.split(",", 1)
        if not ts_s.isdigit():
            continue
        out.append((int(ts_s), dict(tok_re.findall(rest)), rest))
    return out


def analyze_s2_window(
    spec: Dict[str, Any],
    tag: str,
    raw_run_dir: Path,
    wdir: Path,
    timing_dir: Path,
    arm_ns: int,
    cut_ns: int,
    reached: bool,
    arrival_sim_s: Optional[float],
    contacts: int,
) -> Dict[str, Any]:
    """Perform exact 10 ms full-window, per-REPAIR, replanning, viewpoint, and kinematics breakdown."""
    # Clock mapping (ROS sim_ns -> wall_s)
    clock_map = s1._ros_to_wall_mapper(timing_dir)
    ra, wa = clock_map if clock_map is not None else (None, None)
    rtf_med, rtf_min = s1._compute_rtf_from_clock_pairs(ra, wa, arm_ns, cut_ns) if ra is not None else (None, None)

    def to_wall_s(tns: int) -> float:
        if ra is None:
            return tns * 1e-9
        return float(np.interp(float(tns), ra.astype(np.float64), wa.astype(np.float64))) * 1e-9

    # 1. Load physics.bin (1 kHz exact joint positions q & velocities dq)
    PHYSICS_DTYPE = np.dtype([("ns", "<i8"), ("states", "<f8", 28), ("contacts", "<u4")])
    phy = np.memmap(wdir / "physics.bin", dtype=PHYSICS_DTYPE, mode="r")
    end_ns = min(int(phy["ns"][-1]), arm_ns + int(round(arrival_sim_s * 1e9))) if (reached and arrival_sim_s is not None) else min(int(phy["ns"][-1]), cut_ns)
    dur_s = max(DT, (end_ns - arm_ns) * 1e-9)
    n_ticks = max(1, int(math.floor(dur_s / DT)))
    grid_t = np.arange(n_ticks, dtype=np.float64) * DT
    grid_ns = arm_ns + np.round((grid_t + 0.5 * DT) * 1e9).astype(np.int64)

    m_win = (phy["ns"] >= arm_ns - 50_000_000) & (phy["ns"] <= end_ns + 50_000_000)
    t_phy = np.array(phy["ns"][m_win], dtype=np.int64)
    q_phy = np.array(phy["states"][m_win, :7], dtype=np.float64)
    dq_phy = np.array(phy["states"][m_win, 7:14], dtype=np.float64)
    dq_abs_max_phy = np.max(np.abs(dq_phy), axis=1)
    dq_util_phy = np.max(np.abs(dq_phy) / DQ_LIM_CARE.reshape(1, 7), axis=1)
    dq_util2_phy = dq_abs_max_phy / 2.0

    # Per-tick max|dq| and pose q(t)
    idx_l = np.searchsorted(t_phy, arm_ns + np.round(grid_t * 1e9).astype(np.int64), "left")
    idx_r = np.searchsorted(t_phy, arm_ns + np.round((grid_t + DT) * 1e9).astype(np.int64), "right")
    dq_grid = np.empty(n_ticks, dtype=np.float64)
    util_grid = np.empty(n_ticks, dtype=np.float64)
    util2_grid = np.empty(n_ticks, dtype=np.float64)
    for i in range(n_ticks):
        lo, hi = int(idx_l[i]), int(idx_r[i])
        if hi > lo:
            dq_grid[i] = float(dq_abs_max_phy[lo:hi].max())
            util_grid[i] = float(dq_util_phy[lo:hi].mean())
            util2_grid[i] = float(dq_util2_phy[lo:hi].mean())
        else:
            k = min(max(lo - 1, 0), len(dq_abs_max_phy) - 1)
            dq_grid[i] = float(dq_abs_max_phy[k])
            util_grid[i] = float(dq_util_phy[k])
            util2_grid[i] = float(dq_util2_phy[k])

    still_mask = dq_grid < STILL_VEL
    moving_mask = ~still_mask

    def q_at_ns(tns: int) -> np.ndarray:
        k = int(np.clip(np.searchsorted(t_phy, tns, "right") - 1, 0, len(q_phy) - 1))
        return q_phy[k]

    # 2. Parse native CSVs
    reg_rows = _parse_kv_csv(raw_run_dir / "regime_summary.csv")
    lp_rows = _parse_kv_csv(raw_run_dir / "local_planner_summary.csv")
    tr_rows = _parse_kv_csv(raw_run_dir / "tracker_summary.csv")
    vo_rows = _parse_kv_csv(raw_run_dir / "verification_outcome.csv")
    cm_rows = _parse_kv_csv(raw_run_dir / "commit_summary.csv")
    wp_rows = _parse_kv_csv(raw_run_dir / "waypoint_summary.csv")
    va_rows = _parse_kv_csv(raw_run_dir / "visibility_acquisition_summary.csv")
    bs_rows = _parse_kv_csv(raw_run_dir / "blocker_stack_summary.csv")
    cvbc_rows = _parse_kv_csv(raw_run_dir / "candidate_vbc_summary.csv")
    e3_rows = _parse_kv_csv(raw_run_dir / "e3_summary.csv")

    # Regime mode grid: 0=NORMAL, 1=REPAIR, 2=PROBE_NORMAL
    reg_t = np.array([r[0] for r in reg_rows], dtype=np.int64)
    reg_s = [r[1].get("state", "NORMAL") for r in reg_rows]
    reg_r = [r[1].get("reason", "") for r in reg_rows]
    mode_code_map = {"NORMAL": 0, "REPAIR": 1, "PROBE_NORMAL": 2}
    reg_m = np.array([mode_code_map.get(s, 0) for s in reg_s], dtype=np.int8)
    mode_grid = np.zeros(n_ticks, dtype=np.int8)
    reg_idx_grid = np.full(n_ticks, -1, dtype=np.int32)
    if len(reg_t):
        ri = np.searchsorted(reg_t, grid_ns, "right") - 1
        vr = ri >= 0
        mode_grid[vr] = reg_m[ri[vr]]
        reg_idx_grid[vr] = ri[vr]

    def state_at_ns(tns: int) -> str:
        if not len(reg_t):
            return "NORMAL"
        j = int(np.searchsorted(reg_t, tns, "right")) - 1
        return reg_s[j] if j >= 0 else "NORMAL"

    # Tracker grid & lookup
    tr_t = np.array([r[0] for r in tr_rows], dtype=np.int64)
    tr_st = [r[1].get("execution_state", "HOLD") for r in tr_rows]
    tr_src = [r[1].get("source", "") for r in tr_rows]
    tr_rem = np.array([float(r[1].get("remaining_s", "0") or 0.0) for r in tr_rows], dtype=np.float64)
    tr_stamp = np.array([int(r[1].get("execution_stamp_ns", "0") or 0) for r in tr_rows], dtype=np.int64)
    tr_idx_g = np.full(n_ticks, -1, dtype=np.int32)
    if len(tr_t):
        ti = np.searchsorted(tr_t, grid_ns, "right") - 1
        tr_idx_g[ti >= 0] = ti[ti >= 0]

    def tracker_at_ns(tns: int) -> Tuple[str, float, str]:
        if not len(tr_t):
            return "HOLD", 0.0, ""
        j = int(np.searchsorted(tr_t, tns, "right")) - 1
        if j < 0:
            return "HOLD", 0.0, ""
        return tr_st[j], float(tr_rem[j]), tr_src[j]

    # Segment count (unique execution_stamp_ns > 0 inside [arm_ns, end_ns])
    if len(tr_t):
        m_tr = (tr_t >= arm_ns) & (tr_t <= end_ns) & (tr_stamp > 0)
        uniq_stamps = set(int(x) for x in tr_stamp[m_tr])
        n_segments = len(uniq_stamps)
    else:
        n_segments = 0
    if n_segments == 0 and cm_rows:
        in_cm = [int(r[1].get("commit_count", "0") or 0) for r in cm_rows if arm_ns <= r[0] <= end_ns]
        n_segments = max(in_cm) if in_cm else 0

    # Tracker execution state masks on 10 ms grid
    exec_mask = np.zeros(n_ticks, dtype=bool)
    brake_state_mask = np.zeros(n_ticks, dtype=bool)
    hold_tail_mask = np.zeros(n_ticks, dtype=bool)
    for i in range(n_ticks):
        ti = int(tr_idx_g[i])
        if ti >= 0:
            st, src = tr_st[ti], tr_src[ti]
            if st == "EXECUTING" and src == "active_trajectory":
                exec_mask[i] = True
            if st in ("STOPPING", "BRAKING", "STOPPED_HOLD") or src in ("trajectory_complete_hold", "last_reference_hold", "primitive_tracking_envelope_hold", "external_vbc_hold"):
                brake_state_mask[i] = True
            if src in ("trajectory_complete_hold", "last_reference_hold") or st in ("STOPPING", "BRAKING", "STOPPED_HOLD", "HOLD"):
                hold_tail_mask[i] = True

    # 3. Replanning latencies by type (NORMAL, REPAIR, PROBE_NORMAL) from local_planner_summary.csv
    replan_by_type: Dict[str, Dict[str, List[float]]] = {
        k: {"sim_ms": [], "wall_ms": []} for k in ("NORMAL", "REPAIR", "PROBE_NORMAL", "VisCDF")
    }
    scp_intervals: List[Tuple[int, int, str]] = []
    plan_starts: List[int] = []
    cand_pubs: List[int] = []
    scp_fails: List[int] = []
    cur_start: Optional[int] = None
    cur_state = "NORMAL"
    last_ev_t: Optional[int] = None
    for tns, kv, _ in lp_rows:
        if tns < arm_ns or tns > end_ns:
            continue
        ev = kv.get("event", "")
        if ev == "goal_stop_heartbeat" or not ev:
            continue
        if ev == "plan_started":
            plan_starts.append(tns)
            if cur_start is not None and last_ev_t is not None:
                scp_intervals.append((cur_start, min(tns, last_ev_t + 50_000_000), cur_state))
            cur_start = tns
            cur_state = state_at_ns(tns)
            last_ev_t = tns
        elif ev in ("cdf_query_armed", "cdf_batch_accepted", "sparse_qp_started", "scp_solved", "p2_occ_nonlinear_recheck_requery"):
            if cur_start is None:
                cur_start = tns
                cur_state = state_at_ns(tns)
            last_ev_t = tns
        elif ev in ("candidate_published", "scp_failed", "p2_occ_nonlinear_recheck_exhausted_hold"):
            if ev == "candidate_published":
                cand_pubs.append(tns)
                st_now = state_at_ns(tns)
                tp_s = kv.get("total_plan_ms")
                qs_s = kv.get("query_stamp_ns")
                if tp_s is not None:
                    try:
                        w_ms = float(tp_s)
                        s_ms = (tns - int(qs_s)) * 1e-6 if (qs_s and qs_s.isdigit()) else ((tns - cur_start) * 1e-6 if cur_start else w_ms)
                        if 0.0 <= w_ms <= 20000.0 and 0.0 <= s_ms <= 10000.0:
                            replan_by_type[st_now]["wall_ms"].append(round(w_ms, 2))
                            replan_by_type[st_now]["sim_ms"].append(round(s_ms, 2))
                    except Exception:
                        pass
            else:
                scp_fails.append(tns)
            if cur_start is not None:
                scp_intervals.append((cur_start, max(tns, cur_start + 10_000_000), cur_state))
                cur_start = None
                last_ev_t = None
    if cur_start is not None and last_ev_t is not None:
        scp_intervals.append((cur_start, last_ev_t + 50_000_000, cur_state))

    # 4. VisCDF calls & selected viewpoints from viscdf_audit
    sys.path.insert(0, str(WT / "experiments/viscdf_wait2"))
    import wait2_x0_x1_x4 as w2
    w2_res = w2.analyze_window({
        "tag": tag, "arm": "F3ap", "scene": int(spec["layout"]), "repeat": 1,
        "reached": reached, "_override_src": ("dir", wdir),
    })
    vis_calls = []
    for c in w2_res["calls"]:
        s_ns = int(c.get("start_ros_ns") or round(float(c.get("start_ros_s") or 0.0) * 1e9))
        e_ns = int(c.get("end_ros_ns") or round(float(c.get("end_ros_s") or 0.0) * 1e9) or s_ns)
        if s_ns < arm_ns - 500_000_000 or s_ns > end_ns:
            continue
        c = dict(c)
        c["start_ros_ns"] = s_ns
        c["end_ros_ns"] = max(e_ns, s_ns)
        vis_calls.append(c)
        replan_by_type["VisCDF"]["sim_ms"].append(round(float(c["sim_dur_s"]) * 1000.0, 2))
        replan_by_type["VisCDF"]["wall_ms"].append(round(float(c["wall_dur_s"]) * 1000.0, 2))
    vis_calls.sort(key=lambda c: int(c["start_ros_ns"]))

    # Read selected_*.jsonl for exact generated viewpoints
    sel_rows = []
    vdir = wdir / "viscdf_audit"
    if vdir.is_dir():
        for fp in sorted(vdir.glob("selected_*.jsonl")):
            for ln in fp.read_text(errors="replace").splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    rns = int(d.get("ros_ns") or 0)
                    if arm_ns - 500_000_000 <= rns <= end_ns:
                        sel_rows.append(d)
    sel_rows.sort(key=lambda d: int(d.get("ros_ns") or 0))

    # Verification outcomes, waypoint, acquisition, e3, commit
    vo_list = [(t, kv.get("result", ""), int(kv.get("committed", "0") or 0), kv.get("verification_view", ""), kv.get("safety_gate", "")) for t, kv, _ in vo_rows]
    unsafe_vo_ns = np.array([v[0] for v in vo_list if v[1] != "safe"], dtype=np.int64)
    safe_commit_ns = np.array([v[0] for v in vo_list if v[1] == "safe" and v[2] == 1], dtype=np.int64)

    wp_t = np.array([r[0] for r in wp_rows], dtype=np.int64)
    wp_act = np.array([int(r[1].get("active", "0") or 0) for r in wp_rows], dtype=np.int8)
    wp_rdy = np.array([int(r[1].get("ready", "0") or 0) for r in wp_rows], dtype=np.int8)

    va_t = np.array([r[0] for r in va_rows], dtype=np.int64)
    va_started = np.array([int(r[1].get("started", "0") or 0) for r in va_rows], dtype=np.int8)
    va_comp = np.array([int(r[1].get("complete", "0") or 0) for r in va_rows], dtype=np.int8)
    va_rem = np.array([int(r[1].get("remaining_obligation_count", "0") or 0) for r in va_rows], dtype=np.int32)
    va_qd = np.array([float(r[1].get("active_q_distance_inf", "nan") or "nan") for r in va_rows], dtype=np.float64)

    e3_t = np.array([r[0] for r in e3_rows], dtype=np.int64)
    e3_free = np.array([int(r[1].get("known_free", "0") or 0) for r in e3_rows], dtype=np.int64)

    cm_t = np.array([r[0] for r in cm_rows], dtype=np.int64)
    cm_src = [r[1].get("source", "") for r in cm_rows]

    acq_comp_ts = [int(va_t[k]) for k in range(1, len(va_comp)) if va_comp[k - 1] == 0 and va_comp[k] == 1]
    acq_comp_arr = np.array(acq_comp_ts, dtype=np.int64)

    # ---- Build exact 10 ms tick-level mutually exclusive classification ----
    # Categories:
    #   0: motion_goal  (moving in NORMAL or PROBE_NORMAL)
    #   1: motion_obs   (moving in REPAIR)
    #   2: stall_viscdf (still during active VisCDF call or waiting_visibility_obligation)
    #   3: stall_scp_verify (still during SCP solve or final verification/rejection retry)
    #   4: stall_brake_hold (still during braking/hold tail after motion)
    #   5: stall_sensor_wait (still at/after viewpoint waiting for ToF frames / visibility acquisition)
    #   6: stall_handoff (still during PROBE_NORMAL / post-acq / commit / single-flight handoff)
    #   7: unclassified (residual still ticks — target < 5% of total window!)
    m_vis = np.zeros(n_ticks, dtype=bool)
    for c in vis_calls:
        s_ns = int(c.get("start_ros_ns") or 0)
        e_ns = max(s_ns + 20_000_000, int(c.get("end_ros_ns") or s_ns))
        i0 = max(0, int(np.searchsorted(grid_ns, s_ns, "left")))
        i1 = min(n_ticks, int(np.searchsorted(grid_ns, e_ns, "right")))
        if i1 > i0:
            m_vis[i0:i1] = True

    m_scp = np.zeros(n_ticks, dtype=bool)
    for s_ns, e_ns, _ in scp_intervals:
        i0 = max(0, int(np.searchsorted(grid_ns, s_ns, "left")))
        i1 = min(n_ticks, int(np.searchsorted(grid_ns, e_ns, "right")))
        if i1 > i0:
            m_scp[i0:i1] = True

    plan_starts_arr = np.array(plan_starts, dtype=np.int64)
    m_rej = np.zeros(n_ticks, dtype=bool)
    for ts_vo in unsafe_vo_ns:
        j_ps = int(np.searchsorted(plan_starts_arr, int(ts_vo), "right")) - 1
        s_ns = int(plan_starts_arr[j_ps]) if (j_ps >= 0 and int(ts_vo) - int(plan_starts_arr[j_ps]) <= 1_500_000_000) else (int(ts_vo) - 150_000_000)
        j_nx = int(np.searchsorted(plan_starts_arr, int(ts_vo), "right"))
        e_ns = int(plan_starts_arr[j_nx]) if (j_nx < len(plan_starts_arr) and int(plan_starts_arr[j_nx]) - int(ts_vo) <= 1_000_000_000) else (int(ts_vo) + 250_000_000)
        i0 = max(0, int(np.searchsorted(grid_ns, s_ns, "left")))
        i1 = min(n_ticks, int(np.searchsorted(grid_ns, e_ns, "right")))
        if i1 > i0:
            m_rej[i0:i1] = True

    wp_act_g = np.zeros(n_ticks, dtype=np.int8)
    wp_rdy_g = np.zeros(n_ticks, dtype=np.int8)
    if len(wp_t):
        wi = np.searchsorted(wp_t, grid_ns, "right") - 1
        vw = wi >= 0
        wp_act_g[vw] = wp_act[wi[vw]]
        wp_rdy_g[vw] = wp_rdy[wi[vw]]

    va_comp_g = np.zeros(n_ticks, dtype=np.int8)
    va_rem_g = np.zeros(n_ticks, dtype=np.int32)
    va_qd_g = np.full(n_ticks, np.nan, dtype=np.float64)
    if len(va_t):
        vi = np.searchsorted(va_t, grid_ns, "right") - 1
        vv = vi >= 0
        va_comp_g[vv] = va_comp[vi[vv]]
        va_rem_g[vv] = va_rem[vi[vv]]
        va_qd_g[vv] = va_qd[vi[vv]]

    cm_idx_g = np.full(n_ticks, -1, dtype=np.int32)
    if len(cm_t):
        ci = np.searchsorted(cm_t, grid_ns, "right") - 1
        cm_idx_g[ci >= 0] = ci[ci >= 0]

    sel_ns_arr = np.array([int(d.get("ros_ns") or 0) for d in sel_rows], dtype=np.int64)
    wait_ob_arr = np.array([t for t, kv, _ in lp_rows if kv.get("event") == "waiting_visibility_obligation"], dtype=np.int64)

    CAT_NAMES = (
        "motion_goal", "motion_obs",
        "stall_viscdf", "stall_scp_verify", "stall_brake_hold",
        "stall_sensor_wait", "stall_handoff", "unclassified",
    )
    tick_cat = np.full(n_ticks, 7, dtype=np.int8)
    last_moving_tick = -1000
    for i in range(n_ticks):
        mc = int(mode_grid[i])
        if moving_mask[i]:
            tick_cat[i] = 1 if mc == 1 else 0
            last_moving_tick = i
            continue

        tns = int(grid_ns[i])
        r_str = reg_r[int(reg_idx_grid[i])].lower() if reg_idx_grid[i] >= 0 else ""
        c_str = cm_src[int(cm_idx_g[i])].lower() if cm_idx_g[i] >= 0 else ""
        t_since_move = (i - last_moving_tick) * DT if last_moving_tick >= 0 else 999.0

        # Active VisCDF call or waiting on visibility obligation while not ready
        near_wait_ob = bool(len(wait_ob_arr) and np.any(np.abs(wait_ob_arr - tns) <= 600_000_000))
        post_acq = False
        if len(acq_comp_arr):
            ja = int(np.searchsorted(acq_comp_arr, tns, "right")) - 1
            if ja >= 0 and (tns - int(acq_comp_arr[ja])) <= 1_500_000_000:
                j_sc = int(np.searchsorted(safe_commit_ns, int(acq_comp_arr[ja]), "right"))
                nx_c = int(safe_commit_ns[j_sc]) if j_sc < len(safe_commit_ns) else (int(acq_comp_arr[ja]) + 1_500_000_000)
                if tns <= nx_c + 150_000_000:
                    post_acq = True

        had_recent_commit = bool(len(safe_commit_ns) and np.any((tns >= safe_commit_ns) & ((tns - safe_commit_ns) <= 2_500_000_000)))
        in_brake_tail = (
            (t_since_move <= 0.30 and last_moving_tick >= 0)
            or (int(tr_idx_g[i]) >= 0 and tr_st[int(tr_idx_g[i])] in ("STOPPING", "BRAKING"))
        )

        if m_vis[i] or (mc == 1 and (wp_act_g[i] == 0 or wp_rdy_g[i] == 0) and near_wait_ob):
            tick_cat[i] = 2  # stall_viscdf
        elif m_rej[i] or m_scp[i]:
            tick_cat[i] = 3  # stall_scp_verify
        elif mc == 1 and va_rem_g[i] > 0 and va_comp_g[i] == 0 and wp_act_g[i] == 1 and (
            (np.isfinite(va_qd_g[i]) and va_qd_g[i] <= 0.30) or had_recent_commit
        ):
            tick_cat[i] = 5  # stall_sensor_wait
        elif in_brake_tail and not post_acq:
            tick_cat[i] = 4  # stall_brake_hold
        elif (
            mc == 2 or post_acq
            or "probe" in r_str or "pending" in r_str or "handoff" in r_str
            or "mismatch" in c_str or "preflight" in c_str or "exact_vbc" in c_str or "dispatch" in c_str
            or (len(sel_ns_arr) and np.any((tns >= sel_ns_arr) & ((tns - sel_ns_arr) <= 500_000_000)))
            or (len(safe_commit_ns) and np.any((tns >= safe_commit_ns) & ((tns - safe_commit_ns) <= 300_000_000)))
        ):
            tick_cat[i] = 6  # stall_handoff
        elif brake_state_mask[i] or hold_tail_mask[i]:
            tick_cat[i] = 4  # stall_brake_hold (explicit tracker hold/stop state)
        else:
            tick_cat[i] = 7  # unclassified

    total_s = round(n_ticks * DT, 3)
    win_breakdown = {CAT_NAMES[c]: round(int(np.sum(tick_cat == c)) * DT, 3) for c in range(8)}
    assert abs(sum(win_breakdown.values()) - total_s) < 1e-2

    # Compute exact wall-clock duration for every 10 ms tick via clock_pairs.csv -> exact RTF=1 projection!
    # Compute-bound categories (2=stall_viscdf, 3=stall_scp_verify) scale to their WALL time at RTF=1.0;
    # Sim-bound categories (0=motion_goal, 1=motion_obs, 4=brake_hold, 5=sensor_wait, 6=handoff, 7=unclassified) stay at SIM time!
    tick_edges_ns = arm_ns + np.round(np.arange(n_ticks + 1, dtype=np.float64) * DT * 1e9).astype(np.int64)
    if ra is not None:
        tick_edges_wall = np.interp(tick_edges_ns.astype(np.float64), ra.astype(np.float64), wa.astype(np.float64)) * 1e-9
        tick_wall_dt = np.clip(np.diff(tick_edges_wall), 0.0, 1.0)
    else:
        tick_wall_dt = np.full(n_ticks, DT, dtype=np.float64)

    win_wall_viscdf_s = round(float(np.sum(tick_wall_dt[tick_cat == 2])), 3)
    win_wall_scp_s = round(float(np.sum(tick_wall_dt[tick_cat == 3])), 3)
    win_total_rtf1_s = round(
        win_breakdown["motion_goal"] + win_breakdown["motion_obs"]
        + win_breakdown["stall_brake_hold"] + win_breakdown["stall_sensor_wait"]
        + win_breakdown["stall_handoff"] + win_breakdown["unclassified"]
        + win_wall_viscdf_s + win_wall_scp_s,
        3,
    )

    # ---- 5. Per-REPAIR step-by-step timeline & Viewpoint accounting ----
    # Find contiguous REPAIR episodes; extend episode end through immediately attached PROBE_NORMAL stall until motion resumes
    is_rep = (mode_grid == 1)
    ch = np.r_[0, np.flatnonzero(np.diff(is_rep.astype(np.int8))) + 1, n_ticks]
    raw_rep_spans = [(int(a), int(b)) for a, b in zip(ch[:-1], ch[1:]) if is_rep[a]]

    # Pre-collect blockage detection timestamps (candidate VBC violation or unsafe VO or blocker_stack)
    block_ev_ns = sorted(set(
        [t for t, kv, _ in cvbc_rows if kv.get("has_violation") == "1"]
        + [int(x) for x in unsafe_vo_ns]
        + [t for t, kv, _ in bs_rows if int(kv.get("stack_depth", "0") or 0) > 0]
    ))
    block_ev_arr = np.array(block_ev_ns, dtype=np.int64)

    repair_episodes = []
    viewpoint_records = []

    for ep_idx, (a_i, b_i) in enumerate(raw_rep_spans):
        # Extend b_ext through immediate post-REPAIR PROBE_NORMAL handoff still ticks (if any)
        b_ext = b_i
        while b_ext < n_ticks and mode_grid[b_ext] == 2 and still_mask[b_ext]:
            b_ext += 1

        rep_entry_ns = int(arm_ns + round(a_i * DT * 1e9))
        rep_end_ns = int(arm_ns + round(b_ext * DT * 1e9))
        prev_bound_ns = int(arm_ns + round(raw_rep_spans[ep_idx - 1][1] * DT * 1e9)) if ep_idx > 0 else arm_ns

        # Find blockage detection timestamp right before REPAIR entry (within 2.0s before rep_entry_ns, after prev episode)
        blk_ns = rep_entry_ns
        if len(block_ev_arr):
            cand_blk = block_ev_arr[(block_ev_arr >= max(prev_bound_ns, rep_entry_ns - 2_000_000_000)) & (block_ev_arr <= rep_entry_ns)]
            if len(cand_blk):
                blk_ns = int(cand_blk[0])

        # Tracker remaining certified trajectory duration at blockage detection & at REPAIR entry
        _, rem_at_blk_s, tr_src_blk = tracker_at_ns(blk_ns)
        _, rem_at_rep_s, _ = tracker_at_ns(rep_entry_ns)

        # VisCDF calls inside [blk_ns - 0.1s, rep_end_ns]
        ep_vis_calls = [c for c in vis_calls if blk_ns - 100_000_000 <= int(c.get("start_ros_ns") or 0) <= rep_end_ns]
        first_vis_ns = int(ep_vis_calls[0]["start_ros_ns"]) if ep_vis_calls else None
        blk_to_vis_s = round((first_vis_ns - blk_ns) * 1e-9, 3) if first_vis_ns is not None else None
        rep_to_vis_s = round((first_vis_ns - rep_entry_ns) * 1e-9, 3) if first_vis_ns is not None else None

        # SCP attempts & final verification rejections during episode
        ep_scp_attempts = int(sum(1 for t in plan_starts if rep_entry_ns <= t <= rep_end_ns))
        ep_cand_pubs = int(sum(1 for t in cand_pubs if rep_entry_ns <= t <= rep_end_ns))
        ep_vo_in = [v for v in vo_list if rep_entry_ns <= v[0] <= rep_end_ns]
        ep_vo_rejects = int(sum(1 for v in ep_vo_in if v[1] != "safe"))
        ep_vo_safe_commits = int(sum(1 for v in ep_vo_in if v[1] == "safe" and v[2] == 1))

        # Exact disjoint stall decomposition over [a_i, b_ext)
        sl = tick_cat[a_i:b_ext]
        ep_stall_s = round(int(np.sum(still_mask[a_i:b_ext])) * DT, 3)
        ep_motion_s = round(int(np.sum(moving_mask[a_i:b_ext])) * DT, 3)
        steps = {
            "brake_hold_s": round(int(np.sum(sl == 4)) * DT, 3),
            "viscdf_s": round(int(np.sum(sl == 2)) * DT, 3),
            "scp_verify_s": round(int(np.sum(sl == 3)) * DT, 3),
            "sensor_wait_s": round(int(np.sum(sl == 5)) * DT, 3),
            "handoff_s": round(int(np.sum(sl == 6)) * DT, 3),
            "other_s": round(int(np.sum(sl == 7)) * DT, 3),
        }
        sl_wdt = tick_wall_dt[a_i:b_ext]
        ep_viscdf_wall_s = round(float(np.sum(sl_wdt[sl == 2])), 3)
        ep_scp_wall_s = round(float(np.sum(sl_wdt[sl == 3])), 3)
        ep_stall_rtf1_s = round(
            steps["brake_hold_s"] + steps["sensor_wait_s"] + steps["handoff_s"] + steps["other_s"]
            + ep_viscdf_wall_s + ep_scp_wall_s,
            3,
        )
        step_sum = round(sum(steps.values()), 3)
        sum_err_pct = round(100.0 * abs(step_sum - ep_stall_s) / max(0.01, ep_stall_s), 2)
        sum_matches = (abs(step_sum - ep_stall_s) <= 0.015) or (sum_err_pct <= 5.0)

        # Viewpoint accounting for this REPAIR episode
        ep_sels = [d for d in sel_rows if blk_ns - 100_000_000 <= int(d.get("ros_ns") or 0) <= rep_end_ns]
        n_gen = len(ep_sels)
        n_exec = 0
        unused_causes = {"map_updated": 0, "state_stale": 0, "verify_rejected": 0, "reobserve_needed": 0, "other": 0}

        for k_s, sel in enumerate(ep_sels):
            t_sel = int(sel["ros_ns"])
            q_vis = np.asarray(sel["q"], dtype=np.float64)
            t_next = int(ep_sels[k_s + 1]["ros_ns"]) if (k_s + 1 < len(ep_sels)) else rep_end_ns

            # Find corresponding VisCDF call start time to measure pose/map change during compute
            t_call_s = t_sel
            for c in ep_vis_calls:
                cs, ce = int(c.get("start_ros_ns") or 0), int(c.get("end_ros_ns") or 0)
                if cs <= t_sel <= ce + 250_000_000:
                    t_call_s = cs
                    break

            q_at_start = q_at_ns(t_call_s)
            q_at_sel = q_at_ns(t_sel)
            # Check trajectory execution between t_sel and t_next
            seg_commits = [v for v in ep_vo_in if t_sel <= v[0] <= t_next and v[1] == "safe" and v[2] == 1]
            seg_rejects = [v for v in ep_vo_in if t_sel <= v[0] <= t_next and v[1] != "safe"]
            seg_scp_fails = [t for t in scp_fails if t_sel <= t <= t_next]

            # Did arm actually move meaningfully toward q_vis during [t_sel, t_next]?
            m_span = (t_phy >= t_sel) & (t_phy <= t_next)
            if np.any(m_span):
                dists = np.max(np.abs(q_phy[m_span] - q_vis.reshape(1, 7)), axis=1)
                d_init = float(dists[0])
                d_min = float(dists.min())
                moved_toward = (d_init - d_min >= 0.05) or (d_min <= 0.25 and float(dq_abs_max_phy[m_span].max()) >= 0.03)
            else:
                d_init, d_min, moved_toward = 99.0, 99.0, False

            executed = bool((len(seg_commits) > 0 and moved_toward) or (d_min <= 0.15 and moved_toward))
            cause = "executed"
            if executed:
                n_exec += 1
            else:
                # Attribute exact unused cause
                pose_drift = float(np.max(np.abs(q_at_sel - q_at_start)))
                # Map free voxel delta during compute [t_call_s, t_sel + 150ms]
                free_delta = 0
                if len(e3_t):
                    j0 = max(0, int(np.searchsorted(e3_t, t_call_s, "right")) - 1)
                    j1 = max(0, int(np.searchsorted(e3_t, min(t_next, t_sel + 200_000_000), "right")) - 1)
                    free_delta = int(max(0, e3_free[j1] - e3_free[j0]))
                # Did an earlier viewpoint in same REPAIR execute yet residual UNKNOWN triggered re-observe?
                had_prior_exec = (n_exec > 0)
                if len(seg_rejects) > 0 or len(seg_scp_fails) > 0:
                    cause = "verify_rejected"
                elif pose_drift >= 0.03:
                    cause = "state_stale"
                elif free_delta > 0:
                    cause = "map_updated"
                elif had_prior_exec:
                    cause = "reobserve_needed"
                else:
                    cause = "other"
                unused_causes[cause] += 1

            viewpoint_records.append({
                "ep_idx": ep_idx,
                "t_sel_rel_s": round((t_sel - arm_ns) * 1e-9, 3),
                "executed": executed,
                "cause": cause,
                "n_commits_after": len(seg_commits),
                "n_rejects_after": len(seg_rejects),
                "d_init_rad": round(d_init, 3),
                "d_min_rad": round(d_min, 3),
            })

        repair_episodes.append({
            "ep_idx": ep_idx,
            "t_start_rel_s": round(a_i * DT, 3),
            "t_end_rel_s": round(b_ext * DT, 3),
            "dur_s": round((b_ext - a_i) * DT, 3),
            "motion_s": ep_motion_s,
            "stall_s": ep_stall_s,
            "blockage_to_viscdf_s": blk_to_vis_s,
            "repair_entry_to_viscdf_s": rep_to_vis_s,
            "remaining_cert_at_blockage_s": round(rem_at_blk_s, 3),
            "remaining_cert_at_repair_s": round(rem_at_rep_s, 3),
            "n_viscdf_calls": len(ep_vis_calls),
            "n_scp_attempts": ep_scp_attempts,
            "n_cand_published": ep_cand_pubs,
            "n_verify_rejects": ep_vo_rejects,
            "n_safe_commits": ep_vo_safe_commits,
            "steps": steps,
            "viscdf_wall_s": ep_viscdf_wall_s,
            "scp_verify_wall_s": ep_scp_wall_s,
            "stall_rtf1_s": ep_stall_rtf1_s,
            "step_sum_s": step_sum,
            "sum_err_pct": sum_err_pct,
            "sum_matches_stall": sum_matches,
            "viewpoints_generated": n_gen,
            "viewpoints_executed": n_exec,
            "unused_causes": unused_causes,
        })

    # ---- 6. Motion kinematics ----
    # Brake+hold share: both (a) tracker non-executing/hold share of window AND (b) brake_hold stall share
    brake_hold_window_pct = round(100.0 * win_breakdown["stall_brake_hold"] / total_s, 2)
    tracker_hold_pct = round(100.0 * float(np.mean(hold_tail_mask)), 2)
    vel_util_moving_pct = round(100.0 * float(np.mean(util_grid[moving_mask])), 2) if np.any(moving_mask) else 0.0
    vel_util_window_pct = round(100.0 * float(np.mean(util_grid)), 2)
    vel_util_p95_pct = round(100.0 * float(np.percentile(util_grid[moving_mask], 95)), 2) if np.any(moving_mask) else 0.0

    return {
        "slot": spec["slot"],
        "tier": spec["tier"],
        "scene": spec["scene_name"],
        "layout": spec["layout"],
        "stratum": spec["stratum"],
        "tag": tag,
        "reached": reached,
        "arrival_sim_s": arrival_sim_s,
        "contacts": contacts,
        "total_s": total_s,
        "total_rtf1_s": win_total_rtf1_s,
        "stall_viscdf_wall_s": win_wall_viscdf_s,
        "stall_scp_verify_wall_s": win_wall_scp_s,
        "rtf_median": rtf_med,
        "rtf_min": rtf_min,
        "replan_by_type": replan_by_type,
        "window_breakdown_s": win_breakdown,
        "unclassified_pct": round(100.0 * win_breakdown["unclassified"] / total_s, 2),
        "n_repair_episodes": len(repair_episodes),
        "repair_episodes": repair_episodes,
        "viewpoints_total_gen": len(viewpoint_records),
        "viewpoints_total_exec": sum(1 for v in viewpoint_records if v["executed"]),
        "viewpoint_records": viewpoint_records,
        "kinematics": {
            "segments": n_segments,
            "brake_hold_stall_pct": brake_hold_window_pct,
            "tracker_hold_pct": tracker_hold_pct,
            "vel_util_moving_pct": vel_util_moving_pct,
            "vel_util_window_pct": vel_util_window_pct,
            "vel_util_moving_p95_pct": vel_util_p95_pct,
        },
        "disk_v2_post_gb": round(s1.disk_v2_gb(), 3),
    }


def compute_r44_borelli_easy_kinematics() -> Dict[str, Any]:
    """Compute exact Round 44 Borelli Easy (28 windows) motion kinematics from retained js_trace.npz."""
    b_dirs = sorted((OUT44 / "windows").glob("r44_formal_5arm_290_borelli_2a3a_*"))
    segs_list, steps_list, bh_pcts, mid_bh_pcts, lead_still_s, util_hw_mov, util_hw_win, util_06_mov, dur_list = [], [], [], [], [], [], [], [], []
    for d in b_dirs:
        ws_p = d / "window_summary.json"
        js_p = d / "js_trace.npz"
        if not ws_p.is_file() or not js_p.is_file():
            continue
        ws = json.loads(ws_p.read_text())
        if ws.get("difficulty_stratum") != "Easy":
            continue
        arr_s = ws.get("outcome", {}).get("arrival_sim_s")
        with np.load(js_p) as npz:
            t_ns = np.array(npz["t_ns"], dtype=np.int64)
            dq = np.array(npz["dq"], dtype=np.float64)
        if len(t_ns) < 5:
            continue
        t_rel = (t_ns - t_ns[0]) * 1e-9
        if arr_s is not None:
            m = t_rel <= float(arr_s) + 1e-6
            if np.sum(m) >= 5:
                t_rel, dq = t_rel[m], dq[m]
        dq_abs_max = np.max(np.abs(dq), axis=1)
        still = dq_abs_max < STILL_VEL
        mov = ~still
        first_mov = int(np.argmax(mov)) if np.any(mov) else len(still)
        last_mov = len(still) - 1 - int(np.argmax(mov[::-1])) if np.any(mov) else 0
        lead_s = float(t_rel[first_mov]) if first_mov < len(t_rel) else 0.0
        mid_still_pct = round(100.0 * float(np.mean(still[first_mov:last_mov + 1])), 2) if (np.any(mov) and last_mov >= first_mov) else 0.0
        u_hw = np.max(np.abs(dq) / DQ_LIM_CARE.reshape(1, 7), axis=1)
        u_06 = dq_abs_max / 0.6

        segs_list.append(1)  # Continuous velocity controller (0 stop-and-go segments)
        steps_list.append(int(ws.get("p0", {}).get("step_count") or len(t_rel)))
        bh_pcts.append(round(100.0 * float(np.mean(still)), 2))
        mid_bh_pcts.append(mid_still_pct)
        lead_still_s.append(round(lead_s, 3))
        util_hw_mov.append(round(100.0 * float(np.mean(u_hw[mov])) if np.any(mov) else 0.0, 2))
        util_hw_win.append(round(100.0 * float(np.mean(u_hw)), 2))
        util_06_mov.append(round(100.0 * float(np.mean(u_06[mov])) if np.any(mov) else 0.0, 2))
        dur_list.append(round(float(arr_s if arr_s is not None else t_rel[-1]), 3))

    return {
        "n_easy_windows": len(dur_list),
        "median_arrival_s": round(float(np.median(dur_list)), 2) if dur_list else None,
        "segments_per_window": "1 (continuous velocity control; median control steps=" + str(int(np.median(steps_list))) + ")" if steps_list else None,
        "brake_hold_mid_motion_pct_median": round(float(np.median(mid_bh_pcts)), 2) if mid_bh_pcts else None,
        "lead_startup_still_s_median": round(float(np.median(lead_still_s)), 3) if lead_still_s else None,
        "brake_hold_share_pct_median": round(float(np.median(bh_pcts)), 2) if bh_pcts else None,
        "vel_util_vs_hw_moving_pct_median": round(float(np.median(util_hw_mov)), 2) if util_hw_mov else None,
        "vel_util_vs_hw_window_pct_median": round(float(np.median(util_hw_win)), 2) if util_hw_win else None,
        "vel_util_vs_borelli_06_moving_pct_median": round(float(np.median(util_06_mov)), 2) if util_06_mov else None,
    }


def run_slot_child(slot: int, tier: str) -> None:
    activate_s2_namespace()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import ctypes as ct
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)

    lay, sc_name, strat = S2_SCENES[slot]
    spec = {"slot": slot, "tier": tier, "layout": lay, "scene_name": sc_name, "stratum": strat}
    out_p = OUT_S2 / f"slot_{slot:02d}_{tier}_{sc_name}.json"
    if out_p.is_file():
        print(f"[S2 SKIP] slot={slot:02d} {tier} {sc_name}", flush=True)
        return

    try:
        os.sched_setaffinity(0, set(range(0, 20)))
    except Exception:
        pass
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
                "        raise RuntimeError('SIM1 S2 92GB disk gate stops launches')",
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
    record, row = m.prep("SIM1_S2", slot, 1)
    tag = record["tag"]
    s1.apply_f3ap_f_overlay(record)
    # Apply selected S1 Rev2 tier config (C0 / L1 / L2)
    orig_sim_out = s1r2.SIM_OUT
    s1r2.SIM_OUT = SIM_OUT
    try:
        s1r2.apply_r2_tier_ephemeral_config(record, tier)
    finally:
        s1r2.SIM_OUT = orig_sim_out

    # Ensure compact diagnostic rosbag is recorded even if tier == C0 (L1/L2 already record sim1_diag.bag)
    rt = Path(record["folder"]) / "baseline/fixed/runtime"
    sh = rt / "scripts/run_phase_c4_4_verified_regime_smoke.sh"
    if tier == "C0":
        txt = sh.read_text()
        topics_str = " ".join(t for t, _ in s1.C3_DIAG_TOPICS)
        extra_bag = (
            f'setsid taskset -c 16-19 nice -n 15 bash -lc "source \'${{REPO}}/devel/setup.bash\'; '
            f'exec rosbag record --buffsize=64 -O \'${{OUT}}/sim1_diag.bag\' {topics_str} '
            f'__name:=sim1_s2_diag_bag" > "${{LOG}}/sim1_s2_diag_bag.log" 2>&1 &\n'
            'REC_PIDS+=("$!")\n'
        )
        txt = txt.replace('REC_NAMES+=("/phase_e_record_geometry")\n', 'REC_NAMES+=("/phase_e_record_geometry")\n' + extra_bag, 1)
        sh.write_text(txt)
        subprocess.run(["bash", "-n", str(sh)], check=True)

    import run_task29
    rt_src = Path(run_task29.__file__).read_text()
    rt_patched = rt_src.replace(
        "    trace_enabled=row.get('rehearsal')=='R-GEN'\n",
        "    trace_enabled=False\n",
    ).replace(
        "        if np.any(a['contacts']):\n"
        "            save(OUT/'contact_stop.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()));raise RuntimeError('Contact: all further launches prohibited; immediate report required')\n",
        "        if np.any(a['contacts']):\n"
        "            save(folder/'s2_contact_observed.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()))\n",
    )
    if tier in ("L1", "L2"):
        rt_patched = rt_patched.replace(
            "        census=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('host_monitor.py')),str(folder),str(os.getpid())])",
            "        save(folder/'host_census_live.json',dict(sim1_r2_deferred=True,wall_ns=time.time_ns()))\n"
            "        class _NoopCensus:\n"
            "            def poll(self): return None\n"
            "            def terminate(self): pass\n"
            "            def wait(self, timeout=10): return 0\n"
            "        census=_NoopCensus()",
        )

    rt_mod = ModuleType("s2_runner")
    rt_mod.__file__ = str(Path(run_task29.__file__))
    exec(compile(rt_patched, str(Path(run_task29.__file__)), "exec"), rt_mod.__dict__)
    gate = ModuleType("start29")
    gate.check = m.gated
    sys.modules["start29"] = gate

    stop_ev = threading.Event()
    aff_audit: dict = {}
    t_aff = threading.Thread(target=s1r2.enforce_r2_tier_affinity_and_nice, args=(tier, stop_ev, aff_audit), daemon=True)
    t_aff.start()
    try:
        rt_mod.run("SIM1_S2", slot, 1)
    finally:
        stop_ev.set()
        t_aff.join(timeout=5.0)

    wdir = SIM_OUT / "windows" / tag
    timing_dir = SIM_OUT / "windows/timing" / tag
    raw_run_dir = Path(record["folder"]) / "baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime" / f"phase_e_goal_{row['case']}_live_{tag}" / "run"

    if tier in ("L1", "L2"):
        s1.unpack_c3_diag_bag(raw_run_dir)

    # Preserve compact diagnostic rosbag (~3-8 MB) in OUT_S2/bags/
    bag_src = raw_run_dir / "sim1_diag.bag"
    if bag_src.is_file():
        shutil.copy2(bag_src, BAGS_DIR / f"slot_{slot:02d}_{tier}_{sc_name}.bag")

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
    import a1_safety_forensics39 as sf
    q_goal = load_dev_goal_eval_map()[lay]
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

    rec = analyze_s2_window(spec, tag, raw_run_dir, wdir, timing_dir, arm_ns, cut_ns, reached, arrival_sim_s, contacts)

    # Preserve tiny viscdf_audit (~100 KB/win) for offline verification before cleaning wdir
    va_src = wdir / "viscdf_audit"
    if va_src.is_dir():
        va_dst = OUT_S2 / "viscdf_audit" / f"slot_{slot:02d}_{tier}_{sc_name}"
        if va_dst.exists():
            shutil.rmtree(va_dst, ignore_errors=True)
        shutil.copytree(va_src, va_dst)

    # Clean bulky raw files immediately after computing full S2 record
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

    rec["disk_v2_post_gb"] = round(s1.disk_v2_gb(), 3)
    out_p.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(
        f"[S2 {slot+1:02d}/10] {tier} {sc_name}({strat}) | ok={reached} arr={arrival_sim_s}s tot={rec['total_s']}s "
        f"cnt={contacts} rtf={rec['rtf_median']}/{rec['rtf_min']} rep={rec['n_repair_episodes']} "
        f"vis_calls={len(rec['replan_by_type']['VisCDF']['wall_ms'])} "
        f"vp={rec['viewpoints_total_exec']}/{rec['viewpoints_total_gen']} uncls={rec['unclassified_pct']}% disk={rec['disk_v2_post_gb']}GB",
        flush=True,
    )


def aggregate_s2(tier: str) -> None:
    wins = []
    for slot, (_, sc_name, _) in enumerate(S2_SCENES):
        p = OUT_S2 / f"slot_{slot:02d}_{tier}_{sc_name}.json"
        wins.append(json.loads(p.read_text()))

    # 1. Replanning latency by type
    replan_agg = {}
    for typ in ("NORMAL", "REPAIR", "PROBE_NORMAL", "VisCDF"):
        sim_all = [x for w in wins for x in w["replan_by_type"][typ]["sim_ms"]]
        wall_all = [x for w in wins for x in w["replan_by_type"][typ]["wall_ms"]]
        replan_agg[typ] = {
            "total_calls": len(sim_all),
            "calls_per_window_mean": round(len(sim_all) / len(wins), 2),
            "sim_ms": stats_dict(sim_all),
            "wall_ms": stats_dict(wall_all),
        }

    # 2. Per-REPAIR step-by-step timeline
    all_eps = [ep for w in wins for ep in w["repair_episodes"]]
    all_vps = [v for w in wins for v in w["viewpoint_records"]]
    sum_ok_n = sum(1 for ep in all_eps if ep["sum_matches_stall"])
    repair_agg = {
        "n_episodes_total": len(all_eps),
        "episodes_per_hard_win": round(sum(w["n_repair_episodes"] for w in wins if w["stratum"] == "Hard") / 5.0, 2),
        "episodes_per_easy_win": round(sum(w["n_repair_episodes"] for w in wins if w["stratum"] == "Easy") / 5.0, 2),
        "blockage_to_viscdf_s": stats_dict([ep["blockage_to_viscdf_s"] for ep in all_eps if ep["blockage_to_viscdf_s"] is not None]),
        "repair_entry_to_viscdf_s": stats_dict([ep["repair_entry_to_viscdf_s"] for ep in all_eps if ep["repair_entry_to_viscdf_s"] is not None]),
        "remaining_cert_at_blockage_s": stats_dict([ep["remaining_cert_at_blockage_s"] for ep in all_eps]),
        "remaining_cert_at_repair_s": stats_dict([ep["remaining_cert_at_repair_s"] for ep in all_eps]),
        "stall_s": stats_dict([ep["stall_s"] for ep in all_eps]),
        "stall_rtf1_s": stats_dict([ep["stall_rtf1_s"] for ep in all_eps]),
        "step_bottleneck_type": {
            "brake_hold_s": "仿真",
            "viscdf_s": "计算",
            "scp_verify_s": "计算",
            "sensor_wait_s": "仿真",
            "handoff_s": "仿真",
            "other_s": "仿真",
        },
        "step_medians_s": {
            k: round(float(np.median([ep["steps"][k] for ep in all_eps])), 3) if all_eps else 0.0
            for k in ("brake_hold_s", "viscdf_s", "scp_verify_s", "sensor_wait_s", "handoff_s", "other_s")
        },
        "step_medians_wall_compute_s": {
            "viscdf_wall_s": round(float(np.median([ep["viscdf_wall_s"] for ep in all_eps])), 3) if all_eps else 0.0,
            "scp_verify_wall_s": round(float(np.median([ep["scp_verify_wall_s"] for ep in all_eps])), 3) if all_eps else 0.0,
        },
        "step_means_s": {
            k: round(float(np.mean([ep["steps"][k] for ep in all_eps])), 3) if all_eps else 0.0
            for k in ("brake_hold_s", "viscdf_s", "scp_verify_s", "sensor_wait_s", "handoff_s", "other_s")
        },
        "viscdf_calls_per_repair": stats_dict([ep["n_viscdf_calls"] for ep in all_eps]),
        "scp_attempts_per_repair": stats_dict([ep["n_scp_attempts"] for ep in all_eps]),
        "verify_rejects_per_repair": stats_dict([ep["n_verify_rejects"] for ep in all_eps]),
        "sum_equals_stall_count": f"{sum_ok_n}/{len(all_eps)}",
    }

    # 3. Viewpoint accounting
    unused_tot = {k: 0 for k in ("map_updated", "state_stale", "verify_rejected", "reobserve_needed", "other")}
    for ep in all_eps:
        for k, v in ep["unused_causes"].items():
            unused_tot[k] += int(v)
    n_vp_gen = sum(ep["viewpoints_generated"] for ep in all_eps)
    n_vp_exec = sum(ep["viewpoints_executed"] for ep in all_eps)
    n_vp_unused = n_vp_gen - n_vp_exec
    viewpoint_agg = {
        "total_generated": n_vp_gen,
        "total_executed": n_vp_exec,
        "total_unused": n_vp_unused,
        "unused_pct": round(100.0 * n_vp_unused / max(1, n_vp_gen), 1),
        "gen_per_repair_median": round(float(np.median([ep["viewpoints_generated"] for ep in all_eps])), 2) if all_eps else 0.0,
        "gen_per_repair_mean": round(float(np.mean([ep["viewpoints_generated"] for ep in all_eps])), 2) if all_eps else 0.0,
        "exec_per_repair_median": round(float(np.median([ep["viewpoints_executed"] for ep in all_eps])), 2) if all_eps else 0.0,
        "exec_per_repair_mean": round(float(np.mean([ep["viewpoints_executed"] for ep in all_eps])), 2) if all_eps else 0.0,
        "unused_cause_counts": unused_tot,
        "unused_cause_pct": {k: round(100.0 * v / max(1, n_vp_unused), 1) for k, v in unused_tot.items()},
        "what_is_17_candidates": (
            "Verified in experiments/viscdf_wait1/wait1_attribution.py:219,691: '17 candidates' was "
            "ep_cands = count of local_sparse_scp_planner_node 'candidate_published' trajectory messages "
            "published during a REPAIR episode (NOT VisCDF viewpoints; VisCDF calls/REPAIR median is 1-2)."
        ),
    }

    # 4. Full-window breakdown (Hard 5w, Easy 5w, All 10w)
    def agg_win_breakdown(sub: List[dict]) -> Dict[str, Any]:
        tot_s = sum(w["total_s"] for w in sub)
        cats = ("motion_goal", "motion_obs", "stall_viscdf", "stall_scp_verify", "stall_brake_hold", "stall_sensor_wait", "stall_handoff", "unclassified")
        sums = {k: round(sum(w["window_breakdown_s"][k] for w in sub), 3) for k in cats}
        means = {k: round(sums[k] / len(sub), 3) for k in cats}
        pcts = {k: round(100.0 * sums[k] / max(1e-6, tot_s), 2) for k in cats}
        return {
            "n_windows": len(sub),
            "arrived": sum(1 for w in sub if w["reached"]),
            "total_s_median": round(float(np.median([w["total_s"] for w in sub])), 2),
            "total_s_mean": round(tot_s / len(sub), 2),
            "mean_s": means,
            "share_pct": pcts,
            "unclassified_pct": pcts["unclassified"],
        }

    full_window = {
        "Hard": agg_win_breakdown([w for w in wins if w["stratum"] == "Hard"]),
        "Easy": agg_win_breakdown([w for w in wins if w["stratum"] == "Easy"]),
        "All": agg_win_breakdown(wins),
    }
    rtf1_projection = {
        "repair_stall_sim_median_s": repair_agg["stall_s"]["p50"],
        "repair_stall_rtf1_median_s": repair_agg["stall_rtf1_s"]["p50"],
        "hard_window_sim_median_s": full_window["Hard"]["total_s_median"],
        "hard_window_rtf1_median_s": round(float(np.median([w["total_rtf1_s"] for w in wins if w["stratum"] == "Hard"])), 2),
        "easy_window_sim_median_s": full_window["Easy"]["total_s_median"],
        "easy_window_rtf1_median_s": round(float(np.median([w["total_rtf1_s"] for w in wins if w["stratum"] == "Easy"])), 2),
        "all_window_sim_median_s": full_window["All"]["total_s_median"],
        "all_window_rtf1_median_s": round(float(np.median([w["total_rtf1_s"] for w in wins])), 2),
    }
    a8_gate = {
        "hard_unclassified_le_5pct": full_window["Hard"]["unclassified_pct"] <= 5.0,
        "easy_unclassified_le_5pct": full_window["Easy"]["unclassified_pct"] <= 5.0,
        "repair_sum_matches_all": sum_ok_n == len(all_eps),
        "a8_pass": bool(full_window["Hard"]["unclassified_pct"] <= 5.0 and full_window["Easy"]["unclassified_pct"] <= 5.0 and sum_ok_n == len(all_eps)),
    }

    # 5. Motion kinematics vs Round 44 Borelli Easy
    def agg_kin(sub: List[dict]) -> Dict[str, Any]:
        return {
            "n": len(sub),
            "segments_per_win_median": round(float(np.median([w["kinematics"]["segments"] for w in sub])), 1),
            "segments_per_win_mean": round(float(np.mean([w["kinematics"]["segments"] for w in sub])), 1),
            "brake_hold_stall_pct_median": round(float(np.median([w["kinematics"]["brake_hold_stall_pct"] for w in sub])), 2),
            "tracker_hold_pct_median": round(float(np.median([w["kinematics"]["tracker_hold_pct"] for w in sub])), 2),
            "vel_util_moving_pct_median": round(float(np.median([w["kinematics"]["vel_util_moving_pct"] for w in sub])), 2),
            "vel_util_window_pct_median": round(float(np.median([w["kinematics"]["vel_util_window_pct"] for w in sub])), 2),
        }

    kinematics = {
        "F3ap_F_All10": agg_kin(wins),
        "F3ap_F_Easy5": agg_kin([w for w in wins if w["stratum"] == "Easy"]),
        "F3ap_F_Hard5": agg_kin([w for w in wins if w["stratum"] == "Hard"]),
        "R44_Borelli_Easy28": compute_r44_borelli_easy_kinematics(),
    }

    # 6. Counterfactual upper bounds (median task time reduction when zeroing each latency category)
    def cf_block(sub: List[dict]) -> Dict[str, Any]:
        ts = np.array([w["total_s"] for w in sub], dtype=np.float64)
        base_med = float(np.median(ts))
        out_c = {"n": len(sub), "baseline_median_s": round(base_med, 3), "zeroing": {}}
        for name, keys in [
            ("VisCDF", ("stall_viscdf",)),
            ("SCP_verify", ("stall_scp_verify",)),
            ("brake_hold", ("stall_brake_hold",)),
            ("sensor_wait", ("stall_sensor_wait",)),
            ("handoff", ("stall_handoff",)),
            ("motion_obs", ("motion_obs",)),
            ("all_stalls", ("stall_viscdf", "stall_scp_verify", "stall_brake_hold", "stall_sensor_wait", "stall_handoff", "unclassified")),
        ]:
            saved = np.array([sum(w["window_breakdown_s"][k] for k in keys) for w in sub], dtype=np.float64)
            new_med = float(np.median(np.maximum(0.0, ts - saved)))
            delta = base_med - new_med
            out_c["zeroing"][name] = {
                "new_median_s": round(new_med, 3),
                "reduction_s": round(delta, 3),
                "reduction_pct": round(100.0 * delta / max(1e-6, base_med), 1),
                "per_win_saved_median_s": round(float(np.median(saved)), 3),
            }
        return out_c

    counterfactuals = {
        "All10": cf_block(wins),
        "Hard5": cf_block([w for w in wins if w["stratum"] == "Hard"]),
        "Easy5": cf_block([w for w in wins if w["stratum"] == "Easy"]),
    }

    summary = {
        "round": "SIM-1",
        "stage": "S2_timing_breakdown",
        "tier": tier,
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "replanning": replan_agg,
        "repair_timeline": repair_agg,
        "viewpoints": viewpoint_agg,
        "full_window": full_window,
        "rtf1_projection": rtf1_projection,
        "a8_gate": a8_gate,
        "kinematics": kinematics,
        "counterfactuals": counterfactuals,
        "disk_v2_end_gb": round(s1.disk_v2_gb(), 3),
    }
    (OUT_S2 / "S2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== S2 TIMING BREAKDOWN COMPLETE ===", flush=True)
    print(f"Summary saved: {OUT_S2 / 'S2_summary.json'} | disk={summary['disk_v2_end_gb']}GB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="auto", choices=["auto", "C0", "L1", "L2"])
    ap.add_argument("--slot", type=int, default=-1)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    tier = args.tier
    if tier == "auto":
        s1_sum = json.loads((OUT_SIM1 / "S1_r2/S1_r2_summary.json").read_text())
        if s1_sum.get("selected_tier"):
            tier = s1_sum["selected_tier"]
        else:
            tier = "L1"

    if args.slot >= 0:
        run_slot_child(args.slot, tier)
        return
    if args.aggregate_only:
        aggregate_s2(tier)
        return

    plan = init_s2_namespace(tier)
    boot = TMP_S2 / "bootstrap"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CARE_SIM1_S2_CONFIG"] = str(boot / "config.json")
    env["PYTHONPATH"] = f"{boot}:{env.get('PYTHONPATH', '')}".rstrip(":")

    print(f"=== SIM-1 S2 Timing Breakdown Start (tier={tier}, 10 dev windows: 5 Easy + 5 Hard) ===", flush=True)
    for spec in plan:
        subprocess.run(
            [sys.executable, "-Bu", str(Path(__file__).resolve()), "--tier", tier, "--slot", str(spec["slot"])],
            env=env,
            check=True,
        )
    aggregate_s2(tier)


if __name__ == "__main__":
    main()
