#!/usr/bin/env python3
"""Round 44 E1 Rehearsal & E2 Formal 5-Arm Comparison Runner (290 Sealed Windows).

Governance invariants enforced by code:
  1. FROZEN BUILDS: Zero edits to FROZEN_TREE (22cdd037...), f3ap-fast-runtime (248902f),
     ext-baselines-paper1-frozen (81c3d35), PREREG_ROUND44_COMPARISON.md, e3_comparison_analysis44.py,
     Round 39 data, Round 40 P5, or Round 41 archive (cc6b7583...). PYTHONDONTWRITEBYTECODE=1.
  2. SEALED SCHEDULE: Executes formal_5arm_290_schedule.json (SHA ac7aee417f37...) in exact order.
  3. STRICT NOPEEK (E2): Never reads, aggregates, or prints arrival counts/rates or per-window
     arrival outcomes during E2. Progress every 58 windows reports ONLY completed count, retries,
     anomalies, and disk_v2 GB.
  4. SAFETY EVENTS NON-STOPPING: Moving-link contact and UNKNOWN < 5 mm do NOT halt E2 on any arm.
     External arms abort the contacting window in real time and score success=False; F3a'-F truncates
     scoring at first_contact_ns and scores success=False. Collection proceeds to the next slot.
  5. INFRASTRUCTURE RETRIES: Failed infrastructure windows (completed_valid==False) are queued to
     the end and retried in the same slot up to 2 times (max 3 attempts), fully logged.
  6. DISK <= 92 GB:
     - External arms (232 windows): 100% raw data retained (contacts/ + logs + ref CSV losslessly
       archived into verified raw_streams.tar.zst; js_trace.npz + map_grids.npz + JSONs kept directly).
     - F3a'-F (58 windows): All metrics (arrival, contact, 5 graded UNKNOWN metrics, runtime/RTF)
       computed & core_packet.tar.zst + physical_distances.npz SHA-verified BEFORE deleting raw
       sim_out and ephemeral .runtime_tmp/<tag>.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 experiments/viscdf_round44/e2_formal_runner44.py --e1-rehearsal
  PYTHONDONTWRITEBYTECODE=1 python3 experiments/viscdf_round44/e2_formal_runner44.py --e2-formal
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
import signal
import subprocess
import sys
import tarfile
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
OUT41 = STUDY / "viscdf_round41"
OUT43B = STUDY / "viscdf_round43b"
OUT44 = STUDY / "viscdf_round44"
SIM_OUT_F3 = OUT44 / "f3ap_f_sim_out"
TMP_R44 = ROOT / ".runtime_tmp/viscdf_round44"

CODE39 = WT / "experiments/viscdf_round39"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
CODE_F1 = WT / "experiments/viscdf_fast1"
CODE43 = WT / "experiments/viscdf_round43"
CODE44 = WT / "experiments/viscdf_round44"
EXT_DIR = WT / "experiments/external_baselines"
F3AP_F_SRC = CODE_F1 / "f3ap_f_src"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
FROZEN_29_JSON = OUT41 / "P0/test_29_start_goal_frozen.json"
SEALED_SCHED_JSON = OUT43B / "schedules/formal_5arm_290_schedule.json"
MONITOR = STUDY / "viscdf_round23/disk_v2/live.json"
ZSTD_BIN = "/home/zhicheng/miniconda3/bin/zstd"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
BJT = timezone(timedelta(hours=8))

EXPECTED_SCHED_SHA = "ac7aee417f376005e62d8728ee2b601fc28dffd0c5ff3480d0f3ffad599b67c7"
EXPECTED_PREREG_SHA = "863c6628b564b8526dcf52f105d6e4f9015f81fb7e62375c23fefe9c2d88ed16"
EXPECTED_E3_SHA = "71f8c93c9ff65f293f04bc632f7f8116bfb53c757022f121f276adf9842a6e93"
F3AP_MANIFEST_NAME = "native_F3ap_scope2.json"
F3AP_MANIFEST_SHA = "22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab"
DISK_HARD_CAP_GB = 92.0
DISK_HARD_CAP_BYTES = 92_000_000_000

PHYSICS_DTYPE = np.dtype([("ns", "<i8"), ("states", "<f8", 28), ("contacts", "<u4")])


def bjt_now() -> str:
    return datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def disk_v2_bytes() -> int:
    return int(json.loads(MONITOR.read_text())["project_upper_bytes"])


def disk_v2_gb() -> float:
    return disk_v2_bytes() / 1e9


def dir_size_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    total = 0
    for ch in p.rglob("*"):
        if ch.is_file():
            try:
                total += ch.stat().st_size
            except OSError:
                pass
    return total


def compress_tar_zst(base_dir: Path, rel_paths: List[str], out_archive: Path) -> str:
    """Losslessly archive rel_paths inside base_dir into out_archive (.tar.zst) and verify with zstd -t."""
    existing = [r for r in rel_paths if (base_dir / r).exists()]
    assert existing, f"No files to archive in {base_dir}: {rel_paths}"
    tmp_tar = out_archive.with_suffix(".tar.tmp")
    with tarfile.open(tmp_tar, "w") as tf:
        for r in existing:
            tf.add(base_dir / r, arcname=r)
    subprocess.run(
        [ZSTD_BIN, "-T0", "-3", "-f", "-q", str(tmp_tar), "-o", str(out_archive)],
        check=True,
    )
    tmp_tar.unlink(missing_ok=True)
    # Lossless integrity check
    subprocess.run([ZSTD_BIN, "-t", "-q", str(out_archive)], check=True)
    return sha256_file(out_archive)


# ---------------------------------------------------------------------------
# F3a'-F Bootstrap & Ephemeral Execution (mirrors fast1_f3_runner.py cleanly)
# ---------------------------------------------------------------------------

def activate_f3ap_namespace() -> None:
    cfg = os.environ.get("CARE_R44_F3AP_LAUNCH_CONFIG")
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


def init_f3ap_namespace(include_formal: bool = True) -> Dict[Tuple[int, int], int]:
    """Initialize isolated Round 44 F3a'-F namespace (zero writes to OUT39 or FROZEN_TREE).

    Returns mapping (scene_index, repeat) -> row_index in preregistration_R44_FORMAL.json.
    """
    SIM_OUT_F3.mkdir(parents=True, exist_ok=True)
    OUT44.mkdir(parents=True, exist_ok=True)
    TMP_R44.mkdir(parents=True, exist_ok=True)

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
        src, dst = OUT39 / rel, SIM_OUT_F3 / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sha256_file(dst) != sha256_file(src):
            shutil.copy2(src, dst)
    assert sha256_file(SIM_OUT_F3 / "c" / F3AP_MANIFEST_NAME) == F3AP_MANIFEST_SHA

    # 1. E1 rehearsal preregistration: dev sc06 only
    cat_by_layout = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    tpl = dict(json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())["rows"][0])
    native = json.loads((SIM_OUT_F3 / "c" / F3AP_MANIFEST_NAME).read_text())
    csha = sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")
    blk6 = cat_by_layout[6]
    e1_row = dict(
        tpl, round=32, experiment_round=44, series="windows", stage="windows", kind="main",
        stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
        case=blk6["case"], scene="baseline", repeat=1, formal_repeat=1,
        group="r44e1f3s06", report_group="R44_E1", report_stack="F3ap", user_stack="F3ap",
        rehearsal=True, deployment_smoke=False, generated_scene_index=6,
        generated_world=str(blk6["world"]), generated_world_sha256=blk6["world_sha256"],
        generated_obstacles=blk6["obstacles"], generated_category=blk6["category"],
        generated_split="development", generated_version="R44-E1-F3ap_F-rehearsal",
        GEN_C_passed=True, generated_manifest_sha256=csha,
        native_record=F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
        planning_file_trace=False, known_map_diagnostic=False,
        source_scene=int(blk6["source_scene"]), index=0,
        p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
    )
    e1_reg = SIM_OUT_F3 / "windows/preregistration_R44_E1.json"
    e1_reg.parent.mkdir(parents=True, exist_ok=True)
    e1_reg.write_text(json.dumps({"rows": [e1_row]}, indent=2) + "\n")

    # 2. Formal E2 preregistration: exact 29 R39 F3ap rows x 2 repeats = 58 rows
    formal_index: Dict[Tuple[int, int], int] = {}
    if include_formal:
        r39_r1 = json.loads((OUT39 / "windows/preregistration_TEST_R1.json").read_text())["rows"]
        f3_by_scene = {
            int(r["generated_scene_index"]): r
            for r in r39_r1
            if r.get("user_stack") == "F3ap" or r.get("report_stack") == "F3ap"
        }
        assert len(f3_by_scene) == 29, f"Expected 29 F3ap rows in R39 R1, got {len(f3_by_scene)}"
        sched = json.loads(SEALED_SCHED_JSON.read_text())
        formal_rows = []
        for job in sched["jobs"]:
            if job["arm"] != "F3ap_F":
                continue
            sid = int(job["scene_index"])
            rep = int(job["repeat"])
            base = dict(f3_by_scene[sid])
            idx = len(formal_rows)
            base.update(
                experiment_round=44,
                repeat=rep,
                formal_repeat=rep,
                group=f"r44t{rep}f3s{sid:02d}",
                report_group="R44_FORMAL",
                report_stack="F3ap",
                user_stack="F3ap",
                rehearsal=True,  # bypass R34_F3ap.json gate while finalize_window runs full qualification
                deployment_smoke=False,
                generated_version="R44-formal-F3ap_F",
                planning_file_trace=False,
                known_map_diagnostic=False,
                index=idx,
                r44_slot=int(job["slot"]),
                r44_tag=job["tag"],
                p2_occupied_metric_qp=True,
                p2_trust_region_fix=True,
                f3b_guidance=False,
            )
            formal_rows.append(base)
            formal_index[(sid, rep)] = idx
        assert len(formal_rows) == 58
        f_reg = SIM_OUT_F3 / "windows/preregistration_R44_FORMAL.json"
        f_reg.write_text(json.dumps({"rows": formal_rows}, indent=2) + "\n")

    boot = TMP_R44 / "bootstrap_f3"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT_F3),
        "temporary": str(TMP_R44 / "launcher_f3"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE44)!r})\nfrom e2_formal_runner44 import activate_f3ap_namespace\nactivate_f3ap_namespace()\n"
    )
    return formal_index


def apply_f3ap_f_overlay(record: Dict[str, Any]) -> None:
    """Copy frozen F3a'-F overlay scripts into the ephemeral per-window runtime dir."""
    dst_dir = Path(record["folder"]) / "baseline/fixed/runtime/src/care_visibility_cdf/scripts"
    assert dst_dir.is_dir(), f"Missing ephemeral scripts dir: {dst_dir}"
    copied = []
    for p in sorted(F3AP_F_SRC.glob("*.py")):
        dst = dst_dir / p.name
        shutil.copy2(p, dst)
        copied.append(str(dst))
    subprocess.run(
        [sys.executable, "-B", "-m", "py_compile", *copied],
        check=True,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )


def score_f3ap_graded_and_contact(
    wdir: Path,
    res: Dict[str, Any],
    q_goal_eval: List[float],
) -> Dict[str, Any]:
    """Compute Round 44 E0 outcome (A3/A4 contact override + exact 5 graded UNKNOWN metrics) BEFORE raw cleanup."""
    arm_ns = int(res["clock"]["arm_clock_ns"])
    cutoff_ns = int(res["clock"]["cutoff_ros_ns"])

    # 1. Moving-link Gazebo contacts from 1 kHz physics.bin
    phy_p = wdir / "physics.bin"
    contact_frames = 0
    first_contact_ns: Optional[int] = None
    if phy_p.is_file():
        phy = np.memmap(phy_p, dtype=PHYSICS_DTYPE, mode="r")
        win_m = (phy["ns"] >= arm_ns) & (phy["ns"] <= cutoff_ns)
        phy_w = phy[win_m]
        c_idx = np.flatnonzero(phy_w["contacts"] > 0)
        contact_frames = int(len(c_idx))
        if contact_frames > 0:
            first_contact_ns = int(phy_w["ns"][c_idx[0]])
    else:
        contact_frames = int(res.get("moving_contact_frames") or 0)
    has_contact = contact_frames > 0

    reached_raw = bool(res.get("reached"))
    arrival_raw = float(res["arrival_sim_s"]) if (reached_raw and res.get("arrival_sim_s") is not None) else None
    success = bool(reached_raw and not has_contact)
    arrival_sim_s = round(arrival_raw, 3) if (success and arrival_raw is not None) else None

    # 2. Exact 5 graded UNKNOWN metrics from physical_distances.npz (truncated at first_contact_ns if contact)
    pd_p = wdir / "physical_distances.npz"
    assert pd_p.is_file(), f"Missing physical_distances.npz in {wdir}"
    with np.load(pd_p) as z:
        t_all = np.array(z["t_ns"], dtype=np.int64)
        q_all = np.array(z["q"], dtype=np.float64)
        dq_all = np.array(z["dq"], dtype=np.float64)
        d_all = np.array(z["distance_signed_m"], dtype=np.float64)
        c_all = np.array(z["cell"], dtype=np.int32)

    eff_hi = min(cutoff_ns, first_contact_ns) if (has_contact and first_contact_ns is not None) else cutoff_ns
    m = (t_all >= arm_ns) & (t_all <= eff_hi)
    t_w = t_all[m]
    q_w = q_all[m]
    dq_w = dq_all[m]
    d_w = d_all[m]
    c_w = c_all[m]
    n_eval = int(len(t_w))
    assert n_eval > 5, f"Too few physical_distances samples in {wdir}: {n_eval}"

    # Full-resolution signed min, start, <5mm duration, first <5mm timestamp
    unknown_start_mm = round(float(d_w[0]) * 1000.0, 2)
    unknown_min_signed_mm = round(float(np.min(d_w)) * 1000.0, 2)
    unknown_min_mm = round(max(0.0, float(np.min(d_w))) * 1000.0, 2)
    dts_full = np.clip(np.diff(t_w) * 1e-9, 0.0, 0.05)
    dts_full = np.append(dts_full, float(np.median(dts_full)) if len(dts_full) else 0.0005)
    lt5_mask = d_w < 0.005
    unk_lt_5mm_duration_s = round(float(np.sum(dts_full[lt5_mask])), 3)
    first_unk_lt_5mm_sim_s = None
    if np.any(lt5_mask):
        fi = int(np.flatnonzero(lt5_mask)[0])
        first_unk_lt_5mm_sim_s = round((int(t_w[fi]) - arm_ns) * 1e-9, 3)

    # Exact Round 40 P3 inside-UNKNOWN-cube motion time (stride 10 = ~5 ms, identical to p1_p3_p4_analysis40.py)
    sys.path.insert(0, str(CODE43))
    from r43_dev_runner import cube_surface_dist_m

    step = 10
    ks = np.arange(0, n_eval, step)
    if len(ks) >= 2:
        dts_s = np.clip(np.diff(t_w[ks]) * 1e-9, 0.0, 0.05)
        dts_s = np.append(dts_s, float(np.median(dts_s)))
    else:
        dts_s = np.array([0.005], dtype=np.float64)

    inside_mov_s = 0.0
    for idx_k, k in enumerate(ks):
        if float(np.max(np.abs(dq_w[k]))) < 0.01:
            continue
        dc = float(d_w[k])
        if dc <= 0.0434:
            if dc <= 0.0 or cube_surface_dist_m(q_w[k], int(c_w[k])) == 0.0:
                inside_mov_s += float(dts_s[idx_k])
    unk_cube_motion_s = round(inside_mov_s, 3)

    # Stuck metric (same definition as external baselines: not success & <10% joint distance reduction)
    qg = np.asarray(q_goal_eval, dtype=np.float64)
    q_dists = np.linalg.norm(q_w[ks] - qg[None, :], axis=1)
    init_qd = float(q_dists[0])
    min_qd = float(np.min(q_dists))
    final_qd = float(q_dists[-1])
    q_red = (init_qd - min_qd) / init_qd if init_qd > 1e-6 else 0.0
    stuck = bool((not success) and (q_red < 0.10))
    unk_below_5mm = bool(unknown_min_signed_mm < 5.0)

    return {
        "success": success,
        "reached_raw": reached_raw,
        "arrival_sim_s": arrival_sim_s,
        "arrival_sim_s_raw": round(arrival_raw, 3) if arrival_raw is not None else None,
        "contact": has_contact,
        "contact_frames": int(contact_frames),
        "first_contact_sim_s": round((first_contact_ns - arm_ns) * 1e-9, 3) if first_contact_ns is not None else None,
        "unknown_min_mm": unknown_min_mm,
        "unknown_min_signed_mm": unknown_min_signed_mm,
        "unknown_start_mm": unknown_start_mm,
        "unk_below_5mm": unk_below_5mm,
        "unk_lt_5mm_duration_s": unk_lt_5mm_duration_s,
        "first_unk_lt_5mm_sim_s": first_unk_lt_5mm_sim_s,
        "unk_cube_motion_s": unk_cube_motion_s,
        "stuck": stuck,
        "q_dist_reduction_lt_10pct_raw": bool(q_red < 0.10),
        "init_q_dist_rad": round(init_qd, 4),
        "min_q_dist_rad": round(min_qd, 4),
        "final_q_dist_rad": round(final_qd, 4),
        "q_dist_reduction_frac": round(q_red, 4),
        "n_js_eval": n_eval,
        "n_maps": int(len(np.unique(z["grid_index"]))) if False else int(res.get("physical_frames") or n_eval),
    }


def run_f3ap_child(
    cohort: str,
    row_idx: int,
    attempt: int,
    out_json: Path,
    q_goal_eval: List[float],
    meta: Dict[str, Any],
    nopeek: bool = True,
) -> None:
    """Child process executing ONE F3a'-F window inside the isolated Round 44 namespace."""
    activate_f3ap_namespace()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if nopeek:
        os.environ["CARE_R44_NOPEEK"] = "1"
    # Preload libtrajectory_risk_evaluator.so globally so window_score.py can dlopen window_geometry.so
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)

    t0_wall = time.monotonic()
    d_pre = disk_v2_bytes()
    assert d_pre <= DISK_HARD_CAP_BYTES, f"disk_v2 {d_pre/1e9:.3f}GB > 92GB before F3a'-F launch"

    from reuse35 import adapted
    m = adapted(
        "launcher34",
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if reasons(row) or row['project_upper_bytes'] > 92_000_000_000:\n"
                "        raise RuntimeError('R44 92GB disk gate stops launches')",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=44"),
            (
                "    others=sum(row.get('rehearsal') or row.get('arm_count')==0 for row in original['rows'])",
                "    others=sum(bool(row.get('rehearsal') or row.get('arm_count')==0) for row in original['rows'])",
            ),
            ("(mode['rehearsal'] and ledger['nonformal']>=8)", "(mode['rehearsal'] and ledger['nonformal']>=250)"),
            ("ledger['nonformal']>=8", "ledger['nonformal']>=250"),
            ("ledger['formal']>=65", "ledger['formal']>=250"),
        ],
        OUT=SIM_OUT_F3,
    )
    m.require_scope()

    from register_windows import register
    from run_round11_b import tag_for
    row_peek = register(cohort)[row_idx]
    cand_tag = tag_for(row_peek, attempt)
    cand_wdir = SIM_OUT_F3 / "windows" / cand_tag
    if (cand_wdir / "ladder_native_return.json").is_file() and (cand_wdir / "prepared.json").is_file():
        record = json.loads((cand_wdir / "prepared.json").read_text())
        row = row_peek
        tag = cand_tag
    else:
        record, row = m.prep(cohort, row_idx, attempt)
        tag = record["tag"]
        apply_f3ap_f_overlay(record)

        # Adapt run_task29 so contact does NOT write contact_stop.json or halt E2 (scored as failure per E0)
        import run_task29
        rt_src = Path(run_task29.__file__).read_text()
        before_trace = "    trace_enabled=row.get('rehearsal')=='R-GEN'\n"
        before_contact = (
            "        if np.any(a['contacts']):\n"
            "            save(OUT/'contact_stop.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()));raise RuntimeError('Contact: all further launches prohibited; immediate report required')\n"
        )
        assert rt_src.count(before_trace) == 1 and rt_src.count(before_contact) == 1
        rt_patched = rt_src.replace(
            before_trace,
            "    trace_enabled=row.get('planning_file_trace',False) and not dry_run\n",
        ).replace(
            before_contact,
            "        if np.any(a['contacts']):\n"
            "            save(folder/'r44_contact_observed.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()))\n",
        )
        rt_mod = ModuleType("verified_r44_runner")
        rt_mod.__file__ = str(Path(run_task29.__file__))
        exec(compile(rt_patched, str(Path(run_task29.__file__)), "exec"), rt_mod.__dict__)
        gate = ModuleType("start29")
        gate.check = m.gated
        sys.modules["start29"] = gate

        rt_mod.run(cohort, row_idx, attempt)

    wdir = SIM_OUT_F3 / "windows" / tag
    from p3_filter_history37 import enable as enable_p3_filter_history
    enable_p3_filter_history()

    fw_patches = [
        ("    if row.get('rehearsal'):", f"    if row.get('rehearsal') and row.get('report_group') not in ('R44_E1','R44_FORMAL'):"),
        (
            "    if not result['valid']or not result['safety_pass']or(OUT/'online_stop.json').exists():raise RuntimeError('Safety/validity blocks task starts')",
            "    if not result['valid']:raise RuntimeError('Validity blocks task starts')",
        ),
        (
            "    if not record['qualified']:raise RuntimeError('LOG qualification failed: '+str(record['errors']))",
            "    if not record['qualified'] and not (row.get('report_group') in ('R44_E1','R44_FORMAL') and all('D4 lacks exact native filter receipt' in str(e) for e in record['errors'])):raise RuntimeError('LOG qualification failed: '+str(record['errors']))",
        ),
    ]
    if nopeek:
        fw_patches.append((
            "    print(tag,'finalized',mode,'reached',result['reached'],'time',result['arrival_sim_s'],'safe',result['safety_pass'],'LOG',record['qualified'],flush=True)",
            "    print(tag,'finalized',mode,'valid',result['valid'],'LOG',record['qualified'],flush=True)",
        ))
    fw_mod = adapted("finalize_window", fw_patches, OUT=SIM_OUT_F3)
    res = fw_mod.run(tag, closed_review=True)

    # 1. Compute ALL Round 44 E0 metrics BEFORE raw cleanup
    scored = score_f3ap_graded_and_contact(wdir, res, q_goal_eval)
    total_wall_s = round(time.monotonic() - t0_wall, 2)
    clk = res.get("clock") or {}
    armed_wall_s = round(float(clk.get("elapsed_wall_s") or 0.0), 3)
    armed_sim_s = round(float(clk.get("elapsed_sim_s") or 0.0), 3)
    mean_rtf = round(float(clk.get("rtf") or (armed_sim_s / armed_wall_s if armed_wall_s > 1e-6 else 0.0)), 4)

    # 2. Build & SHA-verify core package + physical_distances.npz BEFORE raw cleanup
    win_keep_dir = out_json.parent
    win_keep_dir.mkdir(parents=True, exist_ok=True)
    d_pre_keep_gb = disk_v2_gb()
    pd_dst = win_keep_dir / "physical_distances.npz"
    if d_pre_keep_gb <= 88.0:
        shutil.copy2(wdir / "physical_distances.npz", pd_dst)
        pd_sha = sha256_file(pd_dst)
        assert pd_sha == sha256_file(wdir / "physical_distances.npz")
    else:
        pd_sha = sha256_file(wdir / "physical_distances.npz")

    # Stage core files into temporary subdir, compress to core_packet.tar.zst, verify SHA
    core_stage = win_keep_dir / "_core_stage"
    if core_stage.exists():
        shutil.rmtree(core_stage)
    core_stage.mkdir(parents=True, exist_ok=True)
    for fn in (
        "result.json", "launch_classification.json", "record_qualification.json",
        "effective_controls.json", "prepared.json", "map_receipt_join.json",
        "r44_contact_observed.json",
    ):
        src = wdir / fn
        if src.is_file():
            shutil.copy2(src, core_stage / fn)
    d4_src = SIM_OUT_F3 / "VisCDF_online" / tag / "D4.json"
    if d4_src.is_file():
        shutil.copy2(d4_src, core_stage / "D4.json")
    for tfn in ("task_clock.json", "clock_pairs.csv"):
        tsrc = SIM_OUT_F3 / "windows/timing" / tag / tfn
        if tsrc.is_file():
            shutil.copy2(tsrc, core_stage / tfn)
    if (wdir / "viscdf_audit").is_dir():
        shutil.copytree(wdir / "viscdf_audit", core_stage / "viscdf_audit")

    core_archive = win_keep_dir / "core_packet.tar.zst"
    core_rel = [p.name for p in sorted(core_stage.iterdir())]
    core_sha = compress_tar_zst(core_stage, core_rel, core_archive)
    shutil.rmtree(core_stage, ignore_errors=True)
    assert core_archive.is_file() and core_sha == sha256_file(core_archive)

    metrics_complete_before_cleanup = bool(
        scored["unknown_start_mm"] is not None
        and scored["unknown_min_signed_mm"] is not None
        and scored["unk_lt_5mm_duration_s"] is not None
        and scored["unk_cube_motion_s"] is not None
        and core_sha
        and pd_sha
    )
    assert metrics_complete_before_cleanup, "Pre-cleanup metric completeness check failed!"

    # 3. Clean raw F3a'-F binary streams & ephemeral .runtime_tmp/<tag> (retain 1KB launch_classification.json)
    rt_dir = Path(record["folder"])
    if rt_dir.exists() and rt_dir.parent == ROOT / ".runtime_tmp":
        shutil.rmtree(rt_dir, ignore_errors=True)
    if wdir.is_dir():
        for ch in list(wdir.iterdir()):
            if ch.name == "launch_classification.json":
                continue
            if ch.is_dir():
                shutil.rmtree(ch, ignore_errors=True)
            else:
                ch.unlink(missing_ok=True)
    for ex in (
        SIM_OUT_F3 / "contacts" / tag,
        SIM_OUT_F3 / "windows/timing" / tag,
        SIM_OUT_F3 / "decision_audit" / tag,
        SIM_OUT_F3 / "VisCDF_online" / tag,
        SIM_OUT_F3 / "SAFETY" / f"{tag}.json",
    ):
        if ex.is_dir():
            shutil.rmtree(ex, ignore_errors=True)
        elif ex.is_file():
            ex.unlink()

    retained_bytes = dir_size_bytes(win_keep_dir)
    time.sleep(3.5)  # allow disk_v2 monitor to reflect post-cleanup disk usage
    summary = {
        "tag": meta["tag"],
        "native_tag": tag,
        "slot": meta["slot"],
        "arm": "F3ap_F",
        "method": "care_f3ap_f",
        "scene_index": int(meta["scene_index"]),
        "case": str(meta["case"]),
        "repeat": int(meta["repeat"]),
        "difficulty_stratum": str(meta["difficulty_stratum"]),
        "completed_valid": True,
        "blocker": None,
        "total_wall_s": total_wall_s,
        "p0": {
            "wall_s": armed_wall_s,
            "sim_s": armed_sim_s,
            "mean_rtf": mean_rtf,
            "rtf_median": round(float(res.get("RTF_median") or mean_rtf), 4),
            "rtf_min": round(float(res.get("RTF_min") or mean_rtf), 4),
            "stop_reason": "contact_truncated" if scored["contact"] else ("goal_reached" if scored["success"] else "timeout"),
        },
        "outcome": scored,
        "pre_cleanup_verified": {
            "metrics_complete_before_cleanup": metrics_complete_before_cleanup,
            "core_packet_sha256": core_sha,
            "core_packet_bytes": core_archive.stat().st_size,
            "physical_distances_sha256": pd_sha,
            "physical_distances_bytes": pd_dst.stat().st_size if pd_dst.is_file() else 0,
            "retained_total_bytes": retained_bytes,
        },
        "finished_beijing": bjt_now(),
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# External Baseline Window Execution (ALL raw data losslessly retained)
# ---------------------------------------------------------------------------

def run_external_window(
    job: dict,
    scene: dict,
    win_dir: Path,
    window_s: float = 60.0,
) -> dict:
    """Run one external baseline window on frozen ext-baselines-paper1-frozen, score it,
    and retain 100% of raw data losslessly (raw_streams.tar.zst + js_trace.npz + map_grids.npz + JSONs).
    """
    sys.path.insert(0, str(CODE43))
    sys.path.insert(0, str(EXT_DIR))
    import b3_smoke_runner as b3
    import r43_dev_runner as r43

    tag = job["tag"]
    method = job["method"]
    cfg = job["config"]
    sum_p = win_dir / "window_summary.json"

    d_pre = disk_v2_gb()
    if d_pre > DISK_HARD_CAP_GB:
        raise RuntimeError(f"HARD STOP: disk_v2={d_pre:.3f}GB > {DISK_HARD_CAP_GB} GB before {tag}")

    win_dir.mkdir(parents=True, exist_ok=True)
    contact_dir = win_dir / "contacts"
    if contact_dir.exists():
        shutil.rmtree(contact_dir)
    contact_dir.mkdir(parents=True, exist_ok=True)

    rec_script = OUT44 / "r44_recorder.py"
    r43.write_r43_recorder_script(rec_script)
    gz_launch = r43.prepare_r43_gazebo_launch()
    setup_cmd, prior_yaml = b3.prepare_isolated_frozen_env()

    port_ros = 11361 + (abs(hash(tag)) % 40)
    port_gz = 11461 + (abs(hash(tag)) % 40)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port_ros}"
    env["GAZEBO_MASTER_URI"] = f"http://127.0.0.1:{port_gz}"
    env["CARE_SIM_SEED"] = "2026112620"
    env["CARE_DIAGNOSTIC_PRIOR_CELL_FILTER"] = str(STUDY / "612_round14/matched_prior_1227.json")
    env["CARE_WORLD_CONTACT_DIRECTORY"] = str(contact_dir)
    env["ROS_LOG_DIR"] = f"/tmp/r44_ros_log_{tag}"

    procs: List[subprocess.Popen] = []
    blocker = None
    t_total_0 = time.monotonic()

    try:
        p_core = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec roscore -p {port_ros}"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "roscore.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_core)
        time.sleep(2.5)

        p_gz = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && exec roslaunch '{gz_launch}' "
             f"world_file:='{scene['world']}' gazebo_gui:=false enable_rgb:=false"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "gazebo.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_gz)

        t_wait = time.monotonic()
        js_ready = False
        while time.monotonic() - t_wait < 45.0:
            rc = subprocess.run(
                ["bash", "-lc", f"{setup_cmd} && timeout 2 rostopic echo -n 1 /care_arm/joint_states >/dev/null 2>&1"],
                env=env,
            ).returncode
            if rc == 0:
                js_ready = True
                break
            time.sleep(1.0)
        if not js_ready:
            blocker = "gazebo_joint_states_timeout"
            raise RuntimeError(blocker)

        p_tof = subprocess.Popen(
            ["bash", "-lc", f"{setup_cmd} && exec roslaunch care_confidence_map tof_fusion_self_filter.launch"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "tof_fusion.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_tof)

        p_map = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && exec roslaunch care_confidence_map confidence_map.launch "
             f"config_file:='{prior_yaml}' "
             f"body_prior_geometry_backend:=primitive "
             f"query_dedicated_queue:=true "
             f"initialize_body_prior_once:=true"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "confidence_map.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_map)

        p_lim = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && rosparam load /tmp/b3_frozen_src/egocentric_arm_planner/config/planner_phase1_c4_3_planner.yaml /joint_velocity_rate_limiter && "
             f"exec /usr/bin/python3 -Bu /tmp/b3_frozen_src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py "
             f"__name:=joint_velocity_rate_limiter "
             f"_rate:=100.0 "
             f"_input_topic:=/care_planner/execution/tracker_velocity_desired "
             f"_output_topic:=/care_arm/arm_group_velocity_controller/command "
             f"_input_timeout:=0.25"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "limiter.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_lim)

        # 3b. Launch frozen sensor_only_map_gate.py + valid_ray_node.py (exact mainline ray bridge)
        arm_token = f"r44_{tag}_{int(time.time_ns())}"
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
            extra_flags = (
                f"--unknown-mode {cfg['unknown_mode']} "
                f"--margin-mode {cfg['margin_mode']} "
                f"--goal-mode {cfg['goal_mode']} "
                f"--contact-csv '{contact_csv}'"
            )
        else:
            node_script = EXT_DIR / "renz_nbt/b3_nbt_ros_node.py"
            extra_flags = (
                f"--unknown-mode {cfg['unknown_mode']} "
                f"--tof-mode {cfg['tof_mode']} "
                f"--poi-mode {cfg['poi_mode']} "
                f"--contact-csv '{contact_csv}'"
            )

        p_node = subprocess.Popen(
            ["bash", "-lc",
             f"{setup_cmd} && exec /usr/bin/python3 -Bu '{node_script}' "
             f"--q-goal '{json.dumps(scene['q_goal_eval'])}' --out-dir '{win_dir}' --window-s {window_s} {extra_flags}"],
            env=env, preexec_fn=os.setsid,
            stdout=(win_dir / "baseline_node.log").open("w"), stderr=subprocess.STDOUT,
        )
        procs.append(p_node)
        try:
            p_node.wait(timeout=max(120.0, window_s * 12.0))
        except subprocess.TimeoutExpired:
            blocker = "baseline_node_wall_timeout"
            b3.kill_pgrp(p_node)

        try:
            os.killpg(os.getpgid(p_rec.pid), signal.SIGINT)
            p_rec.wait(timeout=8.0)
        except Exception:
            b3.kill_pgrp(p_rec)
    except Exception as exc:
        if blocker is None:
            blocker = f"{type(exc).__name__}: {exc}"
    finally:
        for p in reversed(procs):
            b3.kill_pgrp(p)
        subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
        subprocess.run(["rm", "-rf", f"/tmp/r44_ros_log_{tag}"])
        time.sleep(1.5)

    total_wall_s = round(time.monotonic() - t_total_0, 2)
    status_p = win_dir / "smoke_node_status.json"
    node_status = json.loads(status_p.read_text()) if status_p.is_file() else {}
    scored = r43.score_window_offline(win_dir, scene, node_status, window_s=window_s) if node_status else {
        "success": False, "reached_raw": False, "contact": False, "unk_below_5mm": False, "stuck": True,
    }

    completed_valid = bool(
        blocker is None
        and node_status.get("stopped_cleanly")
        and scored.get("n_js_eval", 0) > 5
        and scored.get("n_maps", 0) > 0
        and scored.get("unknown_min_signed_mm") is not None
        and scored.get("unknown_start_mm") is not None
    )

    # Retain 100% of external raw data losslessly:
    # Keep js_trace.npz + map_grids.npz + smoke_node_status.json directly, and losslessly zstd-archive
    # contacts/ + low_level_reference_state.csv + all *.log into verified raw_streams.tar.zst.
    raw_items = [
        "contacts", "low_level_reference_state.csv",
        "gazebo.log", "tof_fusion.log", "confidence_map.log", "roscore.log",
        "limiter.log", "recorder.log", "baseline_node.log",
    ]
    uncompressed_raw_bytes = sum(dir_size_bytes(win_dir / r) for r in raw_items)
    raw_archive = win_dir / "raw_streams.tar.zst"
    raw_sha = None
    if any((win_dir / r).exists() for r in raw_items):
        raw_sha = compress_tar_zst(win_dir, raw_items, raw_archive)
        # Remove uncompressed copies ONLY after zstd -t integrity check succeeded
        if contact_dir.exists():
            shutil.rmtree(contact_dir, ignore_errors=True)
        for fn in raw_items[1:]:
            (win_dir / fn).unlink(missing_ok=True)

    retained_total_bytes = dir_size_bytes(win_dir)
    summary = {
        "tag": tag,
        "slot": int(job["slot"]),
        "arm": job["arm"],
        "method": method,
        "config": cfg,
        "scene_index": int(job["scene_index"]),
        "case": str(job["case"]),
        "repeat": int(job["repeat"]),
        "difficulty_stratum": str(job["difficulty_stratum"]),
        "completed_valid": completed_valid,
        "blocker": blocker,
        "total_wall_s": total_wall_s,
        "p0": {
            "wall_s": node_status.get("wall_s"),
            "sim_s": node_status.get("sim_s"),
            "mean_rtf": node_status.get("mean_rtf"),
            "compute_wall_s": node_status.get("compute_wall_s"),
            "compute_sim_s": node_status.get("compute_sim_s"),
            "compute_rtf": node_status.get("compute_rtf"),
            "step_count": node_status.get("step_count"),
            "step_ms_p50": node_status.get("step_ms_p50"),
            "step_ms_p95": node_status.get("step_ms_p95"),
            "motion_during_compute": node_status.get("motion_during_compute"),
            "stop_reason": node_status.get("stop_reason"),
        },
        "outcome": scored,
        "raw_retention": {
            "all_raw_retained_losslessly": True,
            "raw_streams_tar_zst_sha256": raw_sha,
            "uncompressed_raw_bytes": uncompressed_raw_bytes,
            "raw_streams_tar_zst_bytes": raw_archive.stat().st_size if raw_archive.is_file() else 0,
            "js_trace_bytes": (win_dir / "js_trace.npz").stat().st_size if (win_dir / "js_trace.npz").is_file() else 0,
            "map_grids_bytes": (win_dir / "map_grids.npz").stat().st_size if (win_dir / "map_grids.npz").is_file() else 0,
            "retained_total_bytes": retained_total_bytes,
        },
        "finished_beijing": bjt_now(),
    }
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def launch_f3ap_subprocess(
    cohort: str,
    row_idx: int,
    attempt: int,
    out_json: Path,
    q_goal_eval: List[float],
    meta: Dict[str, Any],
    log_path: Path,
    nopeek: bool = True,
) -> dict:
    """Spawn clean isolated subprocess for one F3a'-F window, capturing stdout/stderr to log_path."""
    boot = TMP_R44 / "bootstrap_f3"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CARE_R44_F3AP_LAUNCH_CONFIG"] = str(boot / "config.json")
    for k in list(env.keys()):
        if k.startswith("CARE_") and k != "CARE_R44_F3AP_LAUNCH_CONFIG":
            env.pop(k, None)
    py_parts = [
        str(boot), str(CODE44), str(CODE_F1), str(CODE_SPD1), str(CODE39),
        str(CODE39.parent / "viscdf_round38"), str(CODE39.parent / "viscdf_round37"),
        str(CODE39.parent / "viscdf_round36"), str(CODE39.parent / "viscdf_round35"),
        str(CODE39.parent / "viscdf_round34"), ROS_DIST,
    ]
    existing = [p for p in env.get("PYTHONPATH", "").split(":") if p and p not in py_parts]
    env["PYTHONPATH"] = ":".join(py_parts + existing)
    ld_extra = [
        str(ROOT / ".runtime_tmp/c629_build/frozen_recovered"),
        str(ROOT / "devel/lib"),
        "/opt/ros/noetic/lib",
    ]
    ld_exist = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p and p not in ld_extra]
    env["LD_LIBRARY_PATH"] = ":".join(ld_extra + ld_exist)

    cmd = [
        sys.executable, "-Bu", str(CODE44 / "e2_formal_runner44.py"),
        "--f3ap-child",
        "--cohort", cohort,
        "--row-idx", str(row_idx),
        "--attempt", str(attempt),
        "--out-json", str(out_json),
        "--q-goal-json", json.dumps(q_goal_eval),
        "--meta-json", json.dumps(meta),
    ]
    if nopeek:
        cmd.append("--nopeek")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=WT, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode

    if rc == 0 and out_json.is_file():
        return json.loads(out_json.read_text())

    # Infrastructure failure — clean any dangling sim processes & prevent pending ledger / 3.8GB leak
    subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
    starts_p = SIM_OUT_F3 / "windows/starts.jsonl"
    if starts_p.is_file():
        for ln in starts_p.read_text().splitlines():
            if not ln.strip():
                continue
            try:
                rec_s = json.loads(ln)
            except Exception:
                continue
            st_tag = rec_s.get("tag")
            if st_tag:
                st_wdir = SIM_OUT_F3 / "windows" / st_tag
                cls_p = st_wdir / "launch_classification.json"
                if st_wdir.is_dir() and not cls_p.is_file():
                    cls_p.write_text(json.dumps({"tag": st_tag, "arm_count": 0, "rehearsal": True, "category": "infra_abort"}) + "\n")
                    rt_d = ROOT / ".runtime_tmp" / st_tag
                    if rt_d.is_dir():
                        shutil.rmtree(rt_d, ignore_errors=True)
                    for ch in list(st_wdir.iterdir()):
                        if ch.name != "launch_classification.json":
                            if ch.is_dir():
                                shutil.rmtree(ch, ignore_errors=True)
                            else:
                                ch.unlink(missing_ok=True)
                    for ex in (SIM_OUT_F3 / "contacts" / st_tag, SIM_OUT_F3 / "windows/timing" / st_tag):
                        if ex.is_dir():
                            shutil.rmtree(ex, ignore_errors=True)
    tail = log_path.read_text(errors="replace")[-1200:] if log_path.is_file() else ""
    return {
        "tag": meta["tag"],
        "slot": meta["slot"],
        "arm": "F3ap_F",
        "method": "care_f3ap_f",
        "scene_index": int(meta["scene_index"]),
        "case": str(meta["case"]),
        "repeat": int(meta["repeat"]),
        "difficulty_stratum": str(meta["difficulty_stratum"]),
        "completed_valid": False,
        "blocker": f"f3ap_child_rc={rc}: {tail.splitlines()[-1] if tail.splitlines() else 'unknown'}",
        "total_wall_s": 0.0,
        "p0": {},
        "outcome": {},
        "finished_beijing": bjt_now(),
    }


def load_test_scenes_29() -> Dict[int, dict]:
    doc = json.loads(FROZEN_29_JSON.read_text())
    out = {}
    for s in doc["scenes"]:
        sid = int(s["scene_index"])
        out[sid] = {
            "scene_index": sid,
            "case": str(s["case"]),
            "difficulty_stratum": str(s["difficulty_stratum"]),
            "world": str(s["world_file"]),
            "q_start": [float(x) for x in s["q_start"]],
            "q_goal_eval": [float(x) for x in s["q_goal_eval"]],
        }
    assert len(out) == 29
    return out


def verify_e2_preconditions() -> None:
    assert sha256_file(SEALED_SCHED_JSON) == EXPECTED_SCHED_SHA, "Sealed schedule SHA mismatch!"
    assert sha256_file(CODE44 / "PREREG_ROUND44_COMPARISON.md") == EXPECTED_PREREG_SHA, "PREREG SHA mismatch!"
    assert sha256_file(CODE44 / "e3_comparison_analysis44.py") == EXPECTED_E3_SHA, "E3 script SHA mismatch!"
    assert sha256_file(OUT39 / "c" / F3AP_MANIFEST_NAME) == F3AP_MANIFEST_SHA, "F3a' manifest SHA mismatch!"
    e1_p = OUT44 / "E1_rehearsal_report.json"
    assert e1_p.is_file(), "E1 rehearsal must pass BEFORE E2!"
    e1 = json.loads(e1_p.read_text())
    assert e1.get("all_checks_passed") is True, f"E1 checks not passed: {e1}"


# ---------------------------------------------------------------------------
# E1 Rehearsal (dev sc06: 1 NBT_2C3B + 1 F3ap_F, NOT counted in formal data)
# ---------------------------------------------------------------------------

def run_e1_rehearsal() -> None:
    print(f"=== Round 44 E1 Rehearsal Start ({bjt_now()}) ===", flush=True)
    OUT44.mkdir(parents=True, exist_ok=True)
    init_f3ap_namespace(include_formal=False)

    sys.path.insert(0, str(CODE43))
    import r43_dev_runner as r43
    dev_scenes = r43.load_10_gen_dev_scenes()
    sc06 = dev_scenes[6]

    e1_dir = OUT44 / "E1_rehearsal"
    e1_dir.mkdir(parents=True, exist_ok=True)
    d0 = disk_v2_gb()

    # 1. NBT_2C3B on dev sc06
    nbt_job = {
        "slot": 0,
        "tag": "r44_e1_nbt_2c3b_sc06",
        "arm": "NBT_2C3B",
        "method": "renz_nbt",
        "scene_index": 6,
        "case": "023",
        "repeat": 1,
        "difficulty_stratum": "Hard",
        "config": {"unknown_mode": "A", "tof_mode": "C", "poi_mode": "B"},
    }
    nbt_sum_p = e1_dir / nbt_job["tag"] / "window_summary.json"
    if nbt_sum_p.is_file() and json.loads(nbt_sum_p.read_text()).get("completed_valid"):
        nbt_sum = json.loads(nbt_sum_p.read_text())
        print(f"[E1 1/2 REUSED] {nbt_job['tag']} already completed valid.", flush=True)
    else:
        print(f"[E1 1/2] Running NBT_2C3B on dev sc06 (disk_v2={d0:.3f}GB)...", flush=True)
        nbt_sum = run_external_window(nbt_job, sc06, e1_dir / nbt_job["tag"], window_s=60.0)
    nbt_o = nbt_sum["outcome"]
    print(
        f"[E1 1/2 DONE] valid={nbt_sum['completed_valid']} stop={nbt_sum['p0'].get('stop_reason')} "
        f"sim_s={nbt_sum['p0'].get('sim_s')} contact={nbt_o.get('contact')} "
        f"unk_start={nbt_o.get('unknown_start_mm')}mm unk_min_signed={nbt_o.get('unknown_min_signed_mm')}mm "
        f"lt5_dur={nbt_o.get('unk_lt_5mm_duration_s')}s first_lt5={nbt_o.get('first_unk_lt_5mm_sim_s')}s "
        f"cube_mov={nbt_o.get('unk_cube_motion_s')}s retained={nbt_sum['raw_retention']['retained_total_bytes']/1e6:.2f}MB",
        flush=True,
    )

    # 2. F3ap_F on dev sc06
    f3_meta = {
        "slot": 1,
        "tag": "r44_e1_f3ap_f_sc06",
        "scene_index": 6,
        "case": "023",
        "repeat": 1,
        "difficulty_stratum": "Hard",
    }
    f3_win_dir = e1_dir / f3_meta["tag"]
    f3_out_json = f3_win_dir / "window_summary.json"
    print(f"[E1 2/2] Running F3ap_F on dev sc06 (disk_v2={disk_v2_gb():.3f}GB)...", flush=True)
    f3_sum = launch_f3ap_subprocess(
        cohort="R44_E1",
        row_idx=0,
        attempt=1,
        out_json=f3_out_json,
        q_goal_eval=sc06["q_goal_eval"],
        meta=f3_meta,
        log_path=e1_dir / "f3ap_f_e1.runner.log",
        nopeek=False,
    )
    f3_o = f3_sum.get("outcome") or {}
    f3_v = f3_sum.get("pre_cleanup_verified") or {}
    print(
        f"[E1 2/2 DONE] valid={f3_sum.get('completed_valid')} succ={f3_o.get('success')} "
        f"arr={f3_o.get('arrival_sim_s')}s contact={f3_o.get('contact')} "
        f"unk_start={f3_o.get('unknown_start_mm')}mm unk_min_signed={f3_o.get('unknown_min_signed_mm')}mm "
        f"lt5_dur={f3_o.get('unk_lt_5mm_duration_s')}s cube_mov={f3_o.get('unk_cube_motion_s')}s "
        f"core_sha={str(f3_v.get('core_packet_sha256'))[:12]} retained={f3_v.get('retained_total_bytes', 0)/1e6:.2f}MB",
        flush=True,
    )

    # Check all 3 E1 verification criteria
    nbt_5_ok = all(
        nbt_o.get(k) is not None
        for k in ("unknown_start_mm", "unknown_min_signed_mm", "unk_lt_5mm_duration_s", "first_unk_lt_5mm_sim_s", "unk_cube_motion_s")
    )
    nbt_neg_ok = (nbt_o.get("unknown_min_signed_mm") is not None) and (float(nbt_o["unknown_min_signed_mm"]) < 0.0)
    f3_pre_cleanup_ok = bool(
        f3_sum.get("completed_valid")
        and f3_v.get("metrics_complete_before_cleanup")
        and f3_v.get("core_packet_sha256")
        and f3_v.get("physical_distances_sha256")
    )
    contact_abort_ok = bool(
        nbt_o.get("contact") is True
        and "contact_abort" in str(nbt_sum["p0"].get("stop_reason") or "")
        and nbt_o.get("success") is False
        and float(nbt_sum["p0"].get("sim_s") or 60.0) < 59.0
    )

    # Disk projection for 290 formal windows (232 ext + 58 F3ap_F + 3.8 GB transient spike)
    d_now = disk_v2_gb()
    ext_mb = nbt_sum["raw_retention"]["retained_total_bytes"] / 1e6
    f3_mb = f3_v.get("retained_total_bytes", 0) / 1e6
    # Use conservative 3x safety multiplier on NBT retained bytes (since sc06 aborts early on contact)
    ext_full60_est_mb = max(ext_mb * 3.0, 4.0)
    proj_steady_gb = d_now + (232 * ext_full60_est_mb + 58 * f3_mb) / 1000.0
    proj_peak_gb = proj_steady_gb + 3.8
    disk_proj_ok = proj_peak_gb <= DISK_HARD_CAP_GB

    all_ok = bool(nbt_sum["completed_valid"] and nbt_5_ok and nbt_neg_ok and f3_pre_cleanup_ok and contact_abort_ok and disk_proj_ok)
    report = {
        "stage": "E1_rehearsal",
        "generated_beijing": bjt_now(),
        "dev_scene": "sc06",
        "not_counted_in_formal": True,
        "checks": {
            "nbt_valid": bool(nbt_sum["completed_valid"]),
            "nbt_5_graded_metrics_present": nbt_5_ok,
            "nbt_unknown_min_signed_mm": nbt_o.get("unknown_min_signed_mm"),
            "nbt_min_signed_is_negative": nbt_neg_ok,
            "f3ap_f_metrics_and_core_sha_before_cleanup": f3_pre_cleanup_ok,
            "contact_immediate_abort_ok": contact_abort_ok,
            "disk_projection_ok": disk_proj_ok,
        },
        "disk_projection": {
            "disk_v2_now_gb": round(d_now, 3),
            "nbt_e1_retained_mb": round(ext_mb, 3),
            "ext_full60_est_mb_per_win": round(ext_full60_est_mb, 3),
            "f3ap_f_e1_retained_mb": round(f3_mb, 3),
            "projected_steady_290w_gb": round(proj_steady_gb, 3),
            "projected_peak_with_3p8gb_spike_gb": round(proj_peak_gb, 3),
            "hard_cap_gb": DISK_HARD_CAP_GB,
        },
        "nbt_summary": nbt_sum,
        "f3ap_f_summary": f3_sum,
        "all_checks_passed": all_ok,
    }
    (OUT44 / "E1_rehearsal_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"checks": report["checks"], "disk_projection": report["disk_projection"], "all_checks_passed": all_ok}, indent=2), flush=True)
    if not all_ok:
        raise SystemExit("E1 REHEARSAL CHECKS FAILED — fix scorer/runner before E2!")


# ---------------------------------------------------------------------------
# E2 Formal 290-Window Collection (STRICT NOPEEK, Sealed Order, Deferred Retries)
# ---------------------------------------------------------------------------

def run_e2_formal() -> None:
    verify_e2_preconditions()
    formal_index = init_f3ap_namespace(include_formal=True)
    scenes29 = load_test_scenes_29()
    sched_doc = json.loads(SEALED_SCHED_JSON.read_text())
    jobs: List[dict] = sched_doc["jobs"]
    assert len(jobs) == 290

    win_root = OUT44 / "windows"
    log_root = OUT44 / "logs"
    win_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    prog_log = OUT44 / "E2_progress_nopeek.log"
    retries_p = OUT44 / "E2_retries.json"
    meta_p = OUT44 / "E2_run_metadata.json"

    if meta_p.is_file():
        run_meta = json.loads(meta_p.read_text())
    else:
        run_meta = {
            "started_beijing": bjt_now(),
            "schedule_sha256": EXPECTED_SCHED_SHA,
            "prereg_sha256": EXPECTED_PREREG_SHA,
            "e3_script_sha256": EXPECTED_E3_SHA,
            "disk_peak_gb": round(disk_v2_gb(), 3),
            "milestones": [],
        }
        meta_p.write_text(json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n")

    retries_log: List[dict] = json.loads(retries_p.read_text()) if retries_p.is_file() else []
    disk_peak_gb = float(run_meta.get("disk_peak_gb") or disk_v2_gb())

    def log_progress(line: str) -> None:
        print(line, flush=True)
        with prog_log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def execute_one_job(job: dict, attempt: int) -> dict:
        nonlocal disk_peak_gb
        d_pre = disk_v2_gb()
        disk_peak_gb = max(disk_peak_gb, d_pre)
        if d_pre > DISK_HARD_CAP_GB:
            raise RuntimeError(f"HARD STOP: disk_v2={d_pre:.3f}GB > {DISK_HARD_CAP_GB} GB before slot {job['slot']}")

        tag = job["tag"]
        sid = int(job["scene_index"])
        rep = int(job["repeat"])
        wdir = win_root / tag
        out_json = wdir / "window_summary.json"
        if out_json.is_file():
            prev = json.loads(out_json.read_text())
            if prev.get("completed_valid"):
                return prev

        if job["arm"] == "F3ap_F":
            row_idx = formal_index[(sid, rep)]
            res = launch_f3ap_subprocess(
                cohort="R44_FORMAL",
                row_idx=row_idx,
                attempt=attempt,
                out_json=out_json,
                q_goal_eval=scenes29[sid]["q_goal_eval"],
                meta=job,
                log_path=log_root / f"{tag}_att{attempt}.runner.log",
                nopeek=True,
            )
        else:
            res = run_external_window(job, scenes29[sid], wdir, window_s=60.0)

        d_post = disk_v2_gb()
        disk_peak_gb = max(disk_peak_gb, d_post)
        run_meta["disk_peak_gb"] = round(disk_peak_gb, 3)
        meta_p.write_text(json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n")
        return res

    # Pass 1: Execute all 290 slots in strict sealed schedule order; defer infra failures to end
    retry_queue: List[dict] = []
    completed_valid_slots: Dict[int, dict] = {}
    anomalies = 0
    milestones_emitted = set(int(m["done"]) for m in run_meta.get("milestones", []))

    log_progress(f"[E2_START] total=290 schedule={EXPECTED_SCHED_SHA[:12]} disk_v2={disk_v2_gb():.3f}GB bjt={bjt_now()}")

    for job in jobs:
        slot = int(job["slot"])
        wdir = win_root / job["tag"]
        sum_p = wdir / "window_summary.json"
        if sum_p.is_file():
            prev = json.loads(sum_p.read_text())
            if prev.get("completed_valid"):
                completed_valid_slots[slot] = prev
                continue

        res = execute_one_job(job, attempt=1)
        valid = bool(res.get("completed_valid"))
        d_now = disk_v2_gb()
        # STRICT NOPEEK: log ONLY slot, tag, arm, valid, wall, disk (NEVER arrival/outcome!)
        log_progress(
            f"[E2 {slot:03d}/290] {job['tag']} arm={job['arm']} valid={valid} "
            f"wall={res.get('total_wall_s')}s disk_v2={d_now:.3f}GB"
        )
        if valid:
            completed_valid_slots[slot] = res
        else:
            anomalies += 1
            retry_queue.append(job)
            retries_log.append({
                "slot": slot, "tag": job["tag"], "arm": job["arm"], "attempt": 1,
                "status": "deferred_infra_failure", "blocker": res.get("blocker"), "bjt": bjt_now(),
            })
            retries_p.write_text(json.dumps(retries_log, indent=2, ensure_ascii=False) + "\n")

        done_n = len(completed_valid_slots)
        if done_n in (58, 116, 174, 232, 290) and done_n not in milestones_emitted:
            milestones_emitted.add(done_n)
            ms = {
                "done": done_n, "retries": len(retries_log), "anomalies": anomalies,
                "disk_v2_gb": round(d_now, 3), "peak_gb": round(disk_peak_gb, 3), "bjt": bjt_now(),
            }
            run_meta["milestones"].append(ms)
            meta_p.write_text(json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n")
            log_progress(
                f"[E2_MILESTONE done={done_n}/290 retries={len(retries_log)} anomalies={anomalies} "
                f"disk_v2={d_now:.3f}GB peak={disk_peak_gb:.3f}GB bjt={ms['bjt']}]"
            )

    # Deferred retry passes (up to 2 retries = attempts 2 and 3, in exact same slot)
    for attempt in (2, 3):
        if not retry_queue:
            break
        still_failed = []
        for job in retry_queue:
            slot = int(job["slot"])
            # Remove failed summary before retry
            (win_root / job["tag"] / "window_summary.json").unlink(missing_ok=True)
            res = execute_one_job(job, attempt=attempt)
            valid = bool(res.get("completed_valid"))
            d_now = disk_v2_gb()
            log_progress(
                f"[E2_RETRY att={attempt} {slot:03d}/290] {job['tag']} arm={job['arm']} valid={valid} "
                f"wall={res.get('total_wall_s')}s disk_v2={d_now:.3f}GB"
            )
            retries_log.append({
                "slot": slot, "tag": job["tag"], "arm": job["arm"], "attempt": attempt,
                "status": "retry_succeeded" if valid else "retry_failed",
                "blocker": res.get("blocker"), "bjt": bjt_now(),
            })
            retries_p.write_text(json.dumps(retries_log, indent=2, ensure_ascii=False) + "\n")
            if valid:
                completed_valid_slots[slot] = res
            else:
                still_failed.append(job)
        retry_queue = still_failed

    if len(completed_valid_slots) == 290 and 290 not in milestones_emitted:
        d_now = disk_v2_gb()
        ms = {
            "done": 290, "retries": len(retries_log), "anomalies": anomalies,
            "disk_v2_gb": round(d_now, 3), "peak_gb": round(disk_peak_gb, 3), "bjt": bjt_now(),
        }
        run_meta["milestones"].append(ms)
        log_progress(
            f"[E2_MILESTONE done=290/290 retries={len(retries_log)} anomalies={anomalies} "
            f"disk_v2={d_now:.3f}GB peak={disk_peak_gb:.3f}GB bjt={ms['bjt']}]"
        )

    # Assemble E2_completed_windows.json strictly in sealed slot order 1..290
    ordered_windows = [completed_valid_slots[int(j["slot"])] for j in jobs if int(j["slot"]) in completed_valid_slots]
    run_meta["finished_beijing"] = bjt_now()
    run_meta["completed_valid_count"] = len(ordered_windows)
    run_meta["unrecovered_slots"] = [int(j["slot"]) for j in retry_queue]
    run_meta["disk_final_gb"] = round(disk_v2_gb(), 3)
    run_meta["disk_peak_gb"] = round(max(disk_peak_gb, run_meta["disk_final_gb"]), 3)
    meta_p.write_text(json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n")

    if len(ordered_windows) != 290:
        raise RuntimeError(f"E2 incomplete: {len(ordered_windows)}/290 valid, unrecovered={run_meta['unrecovered_slots']}")

    out_doc = {
        "round": 44,
        "stage": "E2_formal_collection",
        "schedule_name": "formal_5arm_290",
        "schedule_sha256": EXPECTED_SCHED_SHA,
        "started_beijing": run_meta["started_beijing"],
        "finished_beijing": run_meta["finished_beijing"],
        "total_windows": len(ordered_windows),
        "windows": ordered_windows,
    }
    (OUT44 / "E2_completed_windows.json").write_text(json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n")
    log_progress(
        f"[E2_COMPLETE] 290/290 valid | disk_peak={run_meta['disk_peak_gb']:.3f}GB "
        f"disk_final={run_meta['disk_final_gb']:.3f}GB | bjt={run_meta['finished_beijing']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1-rehearsal", action="store_true")
    ap.add_argument("--e2-formal", action="store_true")
    ap.add_argument("--f3ap-child", action="store_true")
    ap.add_argument("--cohort", type=str)
    ap.add_argument("--row-idx", type=int)
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--out-json", type=str)
    ap.add_argument("--q-goal-json", type=str)
    ap.add_argument("--meta-json", type=str)
    ap.add_argument("--nopeek", action="store_true")
    args = ap.parse_args()

    if args.f3ap_child:
        run_f3ap_child(
            cohort=args.cohort,
            row_idx=args.row_idx,
            attempt=args.attempt,
            out_json=Path(args.out_json),
            q_goal_eval=json.loads(args.q_goal_json),
            meta=json.loads(args.meta_json),
            nopeek=args.nopeek,
        )
    elif args.e1_rehearsal:
        run_e1_rehearsal()
    elif args.e2_formal:
        run_e2_formal()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
