#!/usr/bin/env python3
"""SPD-2 D1: 4-window online profiled runner (sc06 x 2, sc19 x 2, F3a' current config).

Strictly external observation only:
  - py-spy 0.4.4 (`--nonblocking --idle --threads -r 100 -f chrometrace`) on VisCDF node
  - /proc sampler at 2 Hz (per-process CPU%, threads, per-core CPU, context switches, /proc environ/affinity)
  - 10 Hz RTF (/clock vs wall monotonic)
  - Saves compact ToF-only rosbag slice (for D2), projector_traces, and viscdf_audit before raw cleanup
  - Zero edits to frozen F3a' (22cdd037...) tree, planning/VisCDF/map code, or Round 39 data
  - Disk strictly <= 92 GB, hard-stop safety checks unchanged
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_SPD2 = STUDY / "viscdf_spd2"
OUT_D1 = OUT_SPD2 / "D1"
SIM_OUT = OUT_D1 / "sim_out"
TMP_SPD2 = ROOT / ".runtime_tmp/viscdf_spd2"
CODE39 = WT / "experiments/viscdf_round39"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
CODE_SPD2 = WT / "experiments/viscdf_spd2"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
PYSPY_BIN = Path("/home/zhicheng/.local/bin/py-spy")

F3AP_MANIFEST_NAME = "native_F3ap_scope2.json"
F3AP_MANIFEST_SHA = "22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab"
ALLOWED_DEV_LAYOUTS = {6, 19}
DISK_HARD_CAP_BYTES = 92_000_000_000
BJT = timezone(timedelta(hours=8))

# SPD-1b same-scene F3a' baselines for A3 profiling overhead check
SPD1B_BASELINES = {
    "sc06": {"win_rtf_med": 0.6325, "call_p50_med": 1.60},  # r1: 0.634/1.38, r2: 0.631/1.82
    "sc19": {"win_rtf_med": 0.6435, "call_p50_med": 1.415}, # r1: 0.639/1.62, r2: 0.648/1.21
}

D1_PLAN: List[Dict[str, Any]] = [
    {"slot": 0, "layout": 6,  "scene_name": "sc06", "repeat": 1, "group": "spd2s6r1"},
    {"slot": 1, "layout": 19, "scene_name": "sc19", "repeat": 1, "group": "spd2s19r1"},
    {"slot": 2, "layout": 6,  "scene_name": "sc06", "repeat": 2, "group": "spd2s6r2"},
    {"slot": 3, "layout": 19, "scene_name": "sc19", "repeat": 2, "group": "spd2s19r2"},
]

TOF_REPLAY_TOPICS = {
    "/clock",
    "/tf",
    "/tf_static",
    "/care_arm/joint_states",
    "/care_planner/perception/tof_ray_observations",
    "/care_planner/perception/tof_ray_observations/source_provenance",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def disk_used_bytes() -> int:
    out = subprocess.check_output(["du", "-sb", str(ROOT)], text=True).split()[0]
    return int(out)


def disk_v2_upper_bytes() -> int:
    live = json.loads((STUDY / "viscdf_round23/disk_v2/live.json").read_text())
    return int(live["project_upper_bytes"])


def activate() -> None:
    config = os.environ.get("CARE_SPD2_LAUNCH_CONFIG")
    if not config:
        return
    settings = json.loads(Path(config).read_text())
    original = Path(settings["code32"])
    spec = importlib.util.spec_from_file_location("paths_config31", original / "paths_config31.py")
    paths = importlib.util.module_from_spec(spec)
    sys.modules["paths_config31"] = paths
    spec.loader.exec_module(paths)
    paths.OUT = Path(settings["round_output"])
    paths.TMP = Path(settings["temporary"])
    os.environ["CARE_ROUND34_NAMESPACE_ACTIVE"] = "1"
    os.environ["CARE_SPD2_NAMESPACE_ACTIVE"] = "1"
    sys.path[:0] = [
        str(CODE_SPD2),
        str(CODE_SPD1),
        str(CODE39),
        str(CODE39.parent / "viscdf_round38"),
        str(CODE39.parent / "viscdf_round37"),
        str(CODE39.parent / "viscdf_round36"),
        str(CODE39.parent / "viscdf_round35"),
        str(CODE39.parent / "viscdf_round34"),
        str(original / "harness"),
        str(original),
        str(paths.WORKTREE / "experiments/viscdf_round22/harness"),
    ]
    sys.path.extend(
        str(p)
        for p in (
            paths.LEGACY_CHECKOUT / "scripts",
            paths.LEGACY_CHECKOUT / "experiments/online_handoff_612",
            ROS_DIST,
        )
    )

    def registration_file(cohort):
        return paths.OUT / "windows" / f"preregistration_{cohort}.json"

    def register(cohort=None):
        return json.loads(registration_file(cohort or os.environ["CARE_ROUND25_COHORT"]).read_text())["rows"]

    registrar = ModuleType("register_windows")
    registrar.register = register
    registrar.registration_file = registration_file
    sys.modules["register_windows"] = registrar

    hm_spec = importlib.util.spec_from_file_location("host_metrics", CODE39.parent / "viscdf_round36/host_metrics.py")
    hm_mod = importlib.util.module_from_spec(hm_spec)
    sys.modules["host_metrics"] = hm_mod
    hm_spec.loader.exec_module(hm_mod)

    from namespace39 import Round39PrearmDiskGate
    if not any(isinstance(finder, Round39PrearmDiskGate) for finder in sys.meta_path):
        sys.meta_path.insert(0, Round39PrearmDiskGate(original / "harness/round22_prearm.py"))


def init_spd2_namespace() -> None:
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    TMP_SPD2.mkdir(parents=True, exist_ok=True)
    OUT_D1.mkdir(parents=True, exist_ok=True)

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
        src = OUT39 / rel
        dst = SIM_OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sha256_file(dst) != sha256_file(src):
            shutil.copy2(src, dst)

    actual_sha = sha256_file(SIM_OUT / "c" / F3AP_MANIFEST_NAME)
    if actual_sha != F3AP_MANIFEST_SHA:
        raise RuntimeError(f"Frozen F3a' manifest mismatch: {actual_sha}")

    cat = json.loads(DEV_CATALOG.read_text())
    cat_by_layout = {int(w["layout"]): w for w in cat["windows"]}
    reg_smoke = json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())
    template_row = dict(reg_smoke["rows"][0])
    native = json.loads((SIM_OUT / "c" / F3AP_MANIFEST_NAME).read_text())
    checks_sha = sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")

    rows = []
    for spec in D1_PLAN:
        layout = spec["layout"]
        if layout not in ALLOWED_DEV_LAYOUTS:
            raise RuntimeError(f"SEAL VIOLATION: layout {layout} not in allowed dev set!")
        blk = cat_by_layout[layout]
        world_p = Path(blk["world"])
        if not world_p.is_file() or sha256_file(world_p) != blk["world_sha256"]:
            raise RuntimeError(f"Dev scene world SHA mismatch: {world_p}")
        row = dict(
            template_row,
            round=32,
            experiment_round=42,
            series="windows",
            stage="windows",
            kind="main",
            stack="F0L",
            model_payload_audit=False,
            window_sim_s=60,
            seed=2026112620,
            case=blk["case"],
            scene="baseline",
            repeat=spec["repeat"],
            formal_repeat=spec["repeat"],
            group=spec["group"],
            report_group="SPD2_DEV",
            report_stack="F3ap",
            user_stack="F3ap",
            rehearsal=True,
            deployment_smoke=False,
            generated_scene_index=layout,
            generated_world=str(world_p),
            generated_world_sha256=blk["world_sha256"],
            generated_obstacles=blk["obstacles"],
            generated_category=blk["category"],
            generated_split="development",
            generated_version="SPD2-dev-profile-unscored",
            GEN_C_passed=True,
            generated_manifest_sha256=checks_sha,
            native_record=F3AP_MANIFEST_NAME,
            runtime_build_dir=str(Path(native["source_tree"]).parent),
            planning_file_trace=False,
            known_map_diagnostic=False,
            source_scene=int(blk["source_scene"]),
            index=spec["slot"],
            p2_occupied_metric_qp=True,
            p2_trust_region_fix=True,
            f3b_guidance=False,
        )
        rows.append(row)

    reg_p = SIM_OUT / "windows/preregistration_SPD2_DEV.json"
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    reg_p.write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    boot = TMP_SPD2 / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_SPD2 / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_SPD2)!r})\nfrom spd2_d1_runner import activate\nactivate()\n",
        encoding="utf-8",
    )
    print(f"SPD2_NS_READY rows={len(rows)} sim_out={SIM_OUT}", flush=True)


def inject_pyspy_into_ephemeral(record: Dict[str, Any], prof_dir: Path) -> Dict[str, Any]:
    """Attach external sampling profiler py-spy (--nonblocking --idle --threads -r 100 -f chrometrace)
    to the ephemeral per-window wrapper of vbc_deadline_waypoint_online_node.py.
    Frozen F3a' tree is NEVER modified.
    """
    prof_dir.mkdir(parents=True, exist_ok=True)
    rt = Path(record["folder"]) / "baseline/fixed/runtime"
    sh = rt / "scripts/run_phase_c4_4_verified_regime_smoke.sh"
    txt = sh.read_text()
    anchor = "exec python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py"
    if txt.count(anchor) != 1:
        raise RuntimeError(f"Expected unique waypoint launch anchor in {sh}, got {txt.count(anchor)}")
    ct_path = prof_dir / "pyspy_chrometrace.json"
    meta_path = prof_dir / "pyspy_meta.json"
    wrapper_sh = CODE_SPD2 / "pyspy_exec_wrapper.sh"
    wrapped = (
        f"exec bash {wrapper_sh} {meta_path} {ct_path} "
        f"python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py"
    )
    sh.write_text(txt.replace(anchor, wrapped, 1))
    subprocess.run(["bash", "-n", str(sh)], check=True)
    return {
        "pyspy_bin": str(PYSPY_BIN),
        "chrometrace_raw": str(ct_path),
        "meta_path": str(meta_path),
    }


def extract_tof_bag_slice(src_bag: Path, dst_bag: Path, max_ros_s: float | None = None) -> Dict[str, Any]:
    """Extract only ToF + clock + TF + joint_states topics from geometry_observations.bag (for D2)."""
    if not src_bag.is_file():
        return {"ok": False, "reason": "missing_src_bag"}
    import rosbag  # type: ignore

    counts: Dict[str, int] = {}
    with rosbag.Bag(str(src_bag), "r") as in_bag, rosbag.Bag(str(dst_bag), "w", compression="lz4") as out_bag:
        for topic, msg, t in in_bag.read_messages(topics=list(TOF_REPLAY_TOPICS)):
            if max_ros_s is not None and topic != "/tf_static" and t.to_sec() > max_ros_s:
                continue
            out_bag.write(topic, msg, t)
            counts[topic] = counts.get(topic, 0) + 1
    return {
        "ok": True,
        "dst_bag": str(dst_bag),
        "max_ros_s": round(max_ros_s, 2) if max_ros_s is not None else None,
        "size_mb": round(dst_bag.stat().st_size / 1e6, 2),
        "topic_counts": counts,
    }


def dry_run_check() -> None:
    activate()
    from p3_filter_history37 import enable as enable_p3_filter_history
    from reuse35 import adapted
    enable_p3_filter_history()
    fw_mod = adapted(
        "finalize_window",
        [("    if row.get('rehearsal'):", "    if row.get('rehearsal') and row.get('report_group')!='SPD2_DEV':")],
        OUT=SIM_OUT,
    )
    assert hasattr(fw_mod, "run")
    assert PYSPY_BIN.is_file()
    ver = subprocess.check_output([str(PYSPY_BIN), "--version"], text=True).strip()
    assert sha256_file(SIM_OUT / "c" / F3AP_MANIFEST_NAME) == F3AP_MANIFEST_SHA
    frozen_smoke = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree/scripts/run_phase_c4_4_verified_regime_smoke.sh"
    assert frozen_smoke.read_text().count("exec python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py") == 1
    d_app = disk_used_bytes()
    d_v2 = disk_v2_upper_bytes()
    assert d_v2 <= DISK_HARD_CAP_BYTES, f"disk_v2 {d_v2/1e9:.3f} GB > 92 GB"
    print(f"SPD2_DRY_RUN_PASS pyspy='{ver}' manifest={F3AP_MANIFEST_SHA[:8]} disk_app={d_app/1e9:.3f}GB disk_v2={d_v2/1e9:.3f}GB")


def run_single_slot(slot: int) -> None:
    activate()
    spec = D1_PLAN[slot]
    out_metric = OUT_D1 / f"win_{slot:02d}_{spec['scene_name']}_r{spec['repeat']}.json"
    if out_metric.is_file():
        print(f"SKIP already done slot={slot}: {out_metric.name}", flush=True)
        return

    # Save pre-run protected SHA snapshot on first slot if not saved yet
    pre_sha_p = OUT_SPD2 / "protected_sha_pre.json"
    if not pre_sha_p.is_file():
        sys.path.insert(0, str(CODE_SPD1))
        from spd1_p0_parity import snapshot_protected_shas
        pre_sha_p.write_text(json.dumps(snapshot_protected_shas(), indent=2) + "\n")

    d_pre = disk_used_bytes()
    d_v2_pre = disk_v2_upper_bytes()
    print(f"SPD2_D1_SLOT slot={slot}/3 {spec['scene_name']} r{spec['repeat']} disk_app={d_pre/1e9:.3f}GB disk_v2={d_v2_pre/1e9:.3f}GB", flush=True)
    if d_v2_pre > DISK_HARD_CAP_BYTES:
        raise RuntimeError(f"HARD STOP: disk_v2 {d_v2_pre/1e9:.3f} GB > 92.0 GB before slot {slot}")

    from reuse35 import adapted
    m = adapted(
        "launcher34",
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if (reasons(row) or row['project_upper_bytes']>=98_000_000_000 or "
                "row['project_upper_bytes']+6_000_000_000 > 100_000_000_000):\n"
                "        raise RuntimeError('SPD-2 disk gate stops launches')",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=42"),
            (
                "    others=sum(row.get('rehearsal') or row.get('arm_count')==0 for row in original['rows'])",
                "    others=sum(bool(row.get('rehearsal') or row.get('arm_count')==0) for row in original['rows'])",
            ),
            ("(mode['rehearsal'] and ledger['nonformal']>=8)", "(mode['rehearsal'] and ledger['nonformal']>=20)"),
            ("ledger['nonformal']>=8", "ledger['nonformal']>=20"),
        ],
        OUT=SIM_OUT,
    )

    m.require_scope()
    record, row = m.prep("SPD2_DEV", slot, 1)
    tag = record["tag"]
    wdir = SIM_OUT / "windows" / tag
    prof_dir = OUT_D1 / tag
    prof_dir.mkdir(parents=True, exist_ok=True)

    pyspy_receipt = inject_pyspy_into_ephemeral(record, prof_dir)

    # Start external /proc + 10Hz RTF monitor as child of our runner (permitted process tree)
    mon_proc = subprocess.Popen(
        [
            sys.executable, "-Bu", str(CODE_SPD2 / "spd2_d1_monitor.py"),
            "--out-dir", str(prof_dir),
            "--hb-path", str(wdir / "supervisor_heartbeat.jsonl"),
            "--proc-hz", "2.0",
            "--rtf-hz", "10.0",
        ],
        cwd=WT,
    )
    t_launch0 = time.monotonic()
    try:
        m.inherited_runner(row, tag).run("SPD2_DEV", slot, 1)
    finally:
        wall_run_s = time.monotonic() - t_launch0
        try:
            mon_proc.send_signal(signal.SIGTERM)
            mon_proc.wait(timeout=10)
        except Exception:
            mon_proc.kill()
            mon_proc.wait(timeout=5)

    # Compress py-spy chrometrace right away to save disk
    ct_raw = Path(pyspy_receipt["chrometrace_raw"])
    ct_gz = prof_dir / "pyspy_chrometrace.json.gz"
    pyspy_events = 0
    if ct_raw.is_file() and ct_raw.stat().st_size > 0:
        raw_bytes = ct_raw.read_bytes()
        try:
            pyspy_events = len(json.loads(raw_bytes))
        except Exception:
            pyspy_events = -1
        with gzip.open(ct_gz, "wb", compresslevel=4) as gf:
            gf.write(raw_bytes)
        ct_raw.unlink()

    from p3_filter_history37 import enable as enable_p3_filter_history
    enable_p3_filter_history()
    fw_mod = adapted(
        "finalize_window",
        [("    if row.get('rehearsal'):", "    if row.get('rehearsal') and row.get('report_group')!='SPD2_DEV':")],
        OUT=SIM_OUT,
    )
    fin34 = adapted("finalize34", [], OUT=SIM_OUT)
    real_safety = fin34.physical_safety(tag)
    res = fw_mod.run(tag, closed_review=True)
    raw_dir = Path(res["raw_run_directory"]) if res.get("raw_run_directory") else None

    # Extract VisCDF per-call metrics via WAIT-2 exact segmentation BEFORE bag slice so we trim bag to last call + 2s
    sys.path.insert(0, str(WT / "experiments/viscdf_wait2"))
    import wait2_x0_x1_x4 as w2
    w2_res = w2.analyze_window({
        "tag": tag, "arm": "F3ap", "scene": spec["layout"], "repeat": spec["repeat"],
        "reached": bool(res.get("reached")), "_override_src": ("dir", wdir),
    })
    calls = w2_res["calls"]
    walls = [c["wall_dur_s"] for c in calls]
    sims = [c["sim_dur_s"] for c in calls]
    rtfs = [c["call_rtf"] for c in calls if math.isfinite(c["call_rtf"])]
    max_bag_ros_s = (max(c["end_ros_s"] for c in calls) + 2.0) if calls else None

    # Save projector_traces, key logs, and compact ToF-only rosbag BEFORE raw cleanup!
    tof_bag_info: Dict[str, Any] = {"ok": False, "reason": "no_raw_dir"}
    n_proj_traces = 0
    if raw_dir is not None and raw_dir.is_dir():
        pt_src = raw_dir / "projector_traces"
        if pt_src.is_dir():
            pt_dst = prof_dir / "projector_traces"
            if pt_dst.exists():
                shutil.rmtree(pt_dst)
            shutil.copytree(pt_src, pt_dst)
            n_proj_traces = len(list(pt_dst.glob("*.json")))
        # Save small diagnostic logs (waypoint_generator.log, confidence_map_node or planner log)
        log_dir = raw_dir.parent.parent / "logs/c5_5_vbc_gcdf_regime"
        for lfn in ("waypoint_generator.log", "phase_c4_4_planner.log"):
            lp = log_dir / lfn
            if lp.is_file():
                with gzip.open(prof_dir / f"{lfn}.gz", "wb", compresslevel=4) as gf:
                    gf.write(lp.read_bytes())
        # Extract compact ToF-only rosbag slice trimmed to last call + 2s (~40-50 MB)
        geom_bag = raw_dir / "geometry_observations.bag"
        if geom_bag.is_file():
            tof_bag_info = extract_tof_bag_slice(geom_bag, prof_dir / "tof_replay.bag", max_ros_s=max_bag_ros_s)

    sys.path.insert(0, str(CODE_SPD1))
    from spd1_p3_runner import compute_repair_still_and_safety
    extra = compute_repair_still_and_safety(wdir, res, raw_dir, real_safety)
    contacts = int(res.get("moving_contact_frames", 0) or 0)
    reached = bool(res.get("reached"))
    total_sim_s = float(res["arrival_sim_s"]) if (reached and res.get("arrival_sim_s") is not None) else 60.0

    # Save exact call timestamps list for D2 & D3!
    (prof_dir / "calls_w2.json").write_text(json.dumps(calls, indent=2) + "\n")

    hard_stop_reasons = []
    if contacts > 0:
        hard_stop_reasons.append(f"contact_frames={contacts}")
    if extra["min_unknown_mm"] is not None and extra["min_unknown_mm"] < 5.0:
        hard_stop_reasons.append(f"min_unknown_mm={extra['min_unknown_mm']}<5.0")
    if extra["min_real_object_mm"] is not None and extra["min_real_object_mm"] < 5.0:
        hard_stop_reasons.append(f"min_real_object_mm={extra['min_real_object_mm']}<5.0")

    d_peak = disk_used_bytes()
    if not hard_stop_reasons:
        rt_dir = Path(record["folder"])
        if rt_dir.exists() and rt_dir.parent == ROOT / ".runtime_tmp":
            shutil.rmtree(rt_dir, ignore_errors=True)
        for fn in (
            "float_map.lz4blocks", "float_map.clouds.lz4blocks", "float_map.clouds.jsonl",
            "float_map.index.jsonl", "float_map.queries.jsonl", "float_map.tracking.jsonl",
            "float_map.versions.jsonl", "native_original.zip", "physics.bin", "physical_distances.npz",
            "supervisor_initial_grid.rosmsg",
        ):
            fp = wdir / fn
            if fp.is_file():
                fp.unlink()
        for sub in ("sensor_write_audit", "command_audit", "file_opens", "map_use_audit", "model_payload_audit"):
            sd = wdir / sub
            if sd.is_dir():
                shutil.rmtree(sd, ignore_errors=True)
        for extra_dir in (SIM_OUT / "contacts" / tag, SIM_OUT / "windows/timing" / tag):
            if extra_dir.is_dir():
                shutil.rmtree(extra_dir, ignore_errors=True)

    time.sleep(4.0)
    d_post = disk_used_bytes()
    d_v2_post = disk_v2_upper_bytes()

    # Profiling overhead check (A3) against SPD-1b same-scene F3a' baseline
    base = SPD1B_BASELINES[spec["scene_name"]]
    call_p50 = round(w2.pct(walls, 50), 3) if walls else 0.0
    call_p95 = round(w2.pct(walls, 95), 3) if walls else 0.0
    win_rtf = extra["rtf_window"]
    rtf_diff = abs(win_rtf - base["win_rtf_med"]) if win_rtf is not None else 999.0
    p50_rel_diff = abs(call_p50 - base["call_p50_med"]) / base["call_p50_med"] if base["call_p50_med"] > 0 else 0.0
    overhead_ok = bool(rtf_diff <= 0.10 and p50_rel_diff <= 0.30)

    rec = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory) | 演示重跑，不计分",
        "slot": slot,
        "tag": tag,
        "layout": spec["layout"],
        "scene_name": spec["scene_name"],
        "repeat": spec["repeat"],
        "n_calls": len(calls),
        "n_projector_traces": n_proj_traces,
        "pyspy_events": pyspy_events,
        "tof_bag": tof_bag_info,
        "call_walls_s": [round(x, 4) for x in walls],
        "call_wall_p50_s": call_p50,
        "call_wall_p95_s": call_p95,
        "call_wall_max_s": round(max(walls), 3) if walls else 0.0,
        "call_sim_p50_s": round(w2.pct(sims, 50), 3) if sims else 0.0,
        "call_sim_p95_s": round(w2.pct(sims, 95), 3) if sims else 0.0,
        "call_rtf_p50": round(w2.pct(rtfs, 50), 3) if rtfs else None,
        "window_rtf_p50": win_rtf,
        "window_clock_rtf": round(float((res.get("clock") or {}).get("rtf")), 3) if (res.get("clock") or {}).get("rtf") is not None else None,
        "overhead_check": {
            "base_win_rtf": base["win_rtf_med"],
            "base_call_p50": base["call_p50_med"],
            "rtf_abs_diff": round(rtf_diff, 3),
            "p50_rel_diff_pct": round(100.0 * p50_rel_diff, 1),
            "ok": overhead_ok,
        },
        "repair_still_s": extra["repair_still_s"],
        "total_sim_s": round(total_sim_s, 2),
        "reached": reached,
        "contacts": contacts,
        "min_unknown_mm": extra["min_unknown_mm"],
        "min_real_object_mm": extra["min_real_object_mm"],
        "hard_stop_reasons": hard_stop_reasons,
        "wall_run_s": round(wall_run_s, 1),
        "disk_pre_gb": round(d_pre / 1e9, 3),
        "disk_peak_gb": round(d_peak / 1e9, 3),
        "disk_post_gb": round(d_post / 1e9, 3),
        "disk_v2_post_gb": round(d_v2_post / 1e9, 3),
    }
    out_metric.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(
        f"SPD2_D1_DONE slot={slot} {spec['scene_name']} r{spec['repeat']} | calls={len(calls)} "
        f"wall={call_p50}/{call_p95}s sim={rec['call_sim_p50_s']}/{rec['call_sim_p95_s']}s | "
        f"rtf={rec['call_rtf_p50']}/{win_rtf} ovh_ok={overhead_ok} | pyspy_ev={pyspy_events} "
        f"tof_bag={tof_bag_info.get('size_mb')}MB | ok={reached} cnt={contacts} unk={rec['min_unknown_mm']} obj={rec['min_real_object_mm']} | "
        f"disk={rec['disk_post_gb']}GB(v2={rec['disk_v2_post_gb']}GB)",
        flush=True,
    )
    if hard_stop_reasons:
        (OUT_SPD2 / "HARD_STOP.json").write_text(json.dumps({"reason": hard_stop_reasons, "window": rec}, indent=2, ensure_ascii=False) + "\n")
        raise RuntimeError(f"HARD STOP TRIGGERED on slot {slot}: {hard_stop_reasons}")
    if d_v2_post > DISK_HARD_CAP_BYTES:
        raise RuntimeError(f"HARD STOP: disk_v2 {d_v2_post/1e9:.3f} GB > 92.0 GB after cleanup on slot {slot}")


def run_all() -> None:
    init_spd2_namespace()
    env = dict(os.environ)
    boot = TMP_SPD2 / "bootstrap"
    env["CARE_SPD2_LAUNCH_CONFIG"] = str(boot / "config.json")
    for old_k in ("CARE_SPD1_LAUNCH_CONFIG", "CARE_VIS1_LAUNCH_CONFIG", "CARE_ROUND39_LAUNCH_CONFIG", "CARE_ROUND38_LAUNCH_CONFIG"):
        env.pop(old_k, None)
    py_parts = [
        str(boot), str(CODE_SPD2), str(CODE_SPD1), str(CODE39),
        str(CODE39.parent / "viscdf_round38"),
        str(CODE39.parent / "viscdf_round37"),
        str(CODE39.parent / "viscdf_round36"),
        str(CODE39.parent / "viscdf_round35"),
        str(CODE39.parent / "viscdf_round34"),
        ROS_DIST,
    ]
    existing = [p for p in env.get("PYTHONPATH", "").split(":") if p and p not in py_parts]
    env["PYTHONPATH"] = ":".join(py_parts + existing)

    for slot in range(len(D1_PLAN)):
        subprocess.run(
            [sys.executable, "-Bu", str(CODE_SPD2 / "spd2_d1_runner.py"), "--slot", str(slot)],
            cwd=WT, env=env, check=True,
        )

    recs = [json.loads((OUT_D1 / f"win_{s['slot']:02d}_{s['scene_name']}_r{s['repeat']}.json").read_text()) for s in D1_PLAN]
    summary = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory) | 演示重跑，不计分",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "n_windows": len(recs),
        "total_calls": sum(r["n_calls"] for r in recs),
        "a3_all_overhead_ok": all(r["overhead_check"]["ok"] for r in recs),
        "safety_all_ok": all(r["contacts"] == 0 and (r["min_unknown_mm"] or 999) >= 5.0 and (r["min_real_object_mm"] or 999) >= 5.0 for r in recs),
        "disk_pre_gb": recs[0]["disk_pre_gb"],
        "disk_peak_gb": max(r["disk_peak_gb"] for r in recs),
        "disk_final_gb": recs[-1]["disk_post_gb"],
        "disk_v2_final_gb": recs[-1]["disk_v2_post_gb"],
        "windows": recs,
    }
    (OUT_D1 / "D1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SPD-2 D1 SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "windows"}, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        init_spd2_namespace()
        env = dict(os.environ)
        boot = TMP_SPD2 / "bootstrap"
        env["CARE_SPD2_LAUNCH_CONFIG"] = str(boot / "config.json")
        py_parts = [
            str(boot), str(CODE_SPD2), str(CODE_SPD1), str(CODE39),
            str(CODE39.parent / "viscdf_round38"),
            str(CODE39.parent / "viscdf_round37"),
            str(CODE39.parent / "viscdf_round36"),
            str(CODE39.parent / "viscdf_round35"),
            str(CODE39.parent / "viscdf_round34"),
            ROS_DIST,
        ]
        existing = [p for p in env.get("PYTHONPATH", "").split(":") if p and p not in py_parts]
        env["PYTHONPATH"] = ":".join(py_parts + existing)
        if os.environ.get("CARE_SPD2_LAUNCH_CONFIG") != str(boot / "config.json"):
            subprocess.run([sys.executable, "-Bu", str(CODE_SPD2 / "spd2_d1_runner.py"), "--dry-run"], cwd=WT, env=env, check=True)
            return
        dry_run_check()
        return
    if args.slot is not None:
        run_single_slot(args.slot)
    else:
        run_all()


if __name__ == "__main__":
    main()
