#!/usr/bin/env python3
"""SPD-3 R2: 2-window online strict core-affinity control (sc06, sc19, F3a' current config).
Strict isolation: gzserver EXCLUSIVE on cores 10-15; ALL other processes restricted to cores 0-9,16-19.
Zero profiler overhead (no py-spy online). Timing extracted from viscdf_audit timestamps.
Zero edits to frozen F3a' (22cdd037...) tree or Round 39 data. Disk strictly <= 92 GB.
"""
from __future__ import annotations

import argparse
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
from typing import Any, Dict, List

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_SPD3 = STUDY / "viscdf_spd3"
OUT_R2 = OUT_SPD3 / "R2"
SIM_OUT = OUT_R2 / "sim_out"
TMP_SPD3 = ROOT / ".runtime_tmp/viscdf_spd3_r2"
CODE39 = WT / "experiments/viscdf_round39"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
CODE_SPD3 = WT / "experiments/viscdf_spd3"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"

F3AP_MANIFEST_NAME = "native_F3ap_scope2.json"
F3AP_MANIFEST_SHA = "22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab"
ALLOWED_DEV_LAYOUTS = {6, 19}
DISK_HARD_CAP_BYTES = 92_000_000_000
BJT = timezone(timedelta(hours=8))

R2_PLAN: List[Dict[str, Any]] = [
    {"slot": 0, "layout": 6,  "scene_name": "sc06", "repeat": 1, "group": "spd3r2s6"},
    {"slot": 1, "layout": 19, "scene_name": "sc19", "repeat": 1, "group": "spd3r2s19"},
]

# SPD-1b and SPD-2 same-scene F3a' reference numbers for comparison
REFS = {
    "sc06": {
        "spd1b": {"call_rtf": "0.250/0.357", "win_rtf": "0.634/0.631", "p50_p95": "1.38/4.31 & 1.82/4.66"},
        "spd2":  {"call_rtf": "0.254/0.256", "win_rtf": "0.622/0.340", "p50_p95": "1.67/4.51 & 1.15/3.98"},
    },
    "sc19": {
        "spd1b": {"call_rtf": "0.318/0.288", "win_rtf": "0.639/0.648", "p50_p95": "1.62/2.54 & 1.21/2.74"},
        "spd2":  {"call_rtf": "0.243/0.260", "win_rtf": "0.293/0.469", "p50_p95": "1.39/2.72 & 1.81/5.27"},
    },
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def disk_used_bytes() -> int:
    return int(subprocess.check_output(["du", "-sb", str(ROOT)], text=True).split()[0])


def disk_v2_upper_bytes() -> int:
    return int(json.loads((STUDY / "viscdf_round23/disk_v2/live.json").read_text())["project_upper_bytes"])


def activate() -> None:
    config = os.environ.get("CARE_SPD3_R2_LAUNCH_CONFIG")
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
    sys.path[:0] = [
        str(CODE_SPD3), str(CODE_SPD1), str(CODE39),
        str(CODE39.parent / "viscdf_round38"),
        str(CODE39.parent / "viscdf_round37"),
        str(CODE39.parent / "viscdf_round36"),
        str(CODE39.parent / "viscdf_round35"),
        str(CODE39.parent / "viscdf_round34"),
        str(original / "harness"), str(original),
        str(paths.WORKTREE / "experiments/viscdf_round22/harness"),
    ]
    sys.path.extend(
        str(p) for p in (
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


def init_namespace() -> None:
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    TMP_SPD3.mkdir(parents=True, exist_ok=True)
    OUT_R2.mkdir(parents=True, exist_ok=True)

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

    assert sha256_file(SIM_OUT / "c" / F3AP_MANIFEST_NAME) == F3AP_MANIFEST_SHA

    cat = json.loads(DEV_CATALOG.read_text())
    cat_by_layout = {int(w["layout"]): w for w in cat["windows"]}
    reg_smoke = json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())
    template_row = dict(reg_smoke["rows"][0])
    native = json.loads((SIM_OUT / "c" / F3AP_MANIFEST_NAME).read_text())
    checks_sha = sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")

    rows = []
    for spec in R2_PLAN:
        layout = spec["layout"]
        assert layout in ALLOWED_DEV_LAYOUTS
        blk = cat_by_layout[layout]
        world_p = Path(blk["world"])
        assert world_p.is_file() and sha256_file(world_p) == blk["world_sha256"]
        rows.append(dict(
            template_row,
            round=32, experiment_round=43, series="windows", stage="windows", kind="main",
            stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
            case=blk["case"], scene="baseline", repeat=spec["repeat"], formal_repeat=spec["repeat"],
            group=spec["group"], report_group="SPD3_R2_DEV", report_stack="F3ap", user_stack="F3ap",
            rehearsal=True, deployment_smoke=False, generated_scene_index=layout,
            generated_world=str(world_p), generated_world_sha256=blk["world_sha256"],
            generated_obstacles=blk["obstacles"], generated_category=blk["category"],
            generated_split="development", generated_version="SPD3-R2-affinity-unscored",
            GEN_C_passed=True, generated_manifest_sha256=checks_sha,
            native_record=F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
            planning_file_trace=False, known_map_diagnostic=False,
            source_scene=int(blk["source_scene"]), index=spec["slot"],
            p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
        ))
    reg_p = SIM_OUT / "windows/preregistration_SPD3_R2_DEV.json"
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    reg_p.write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    boot = TMP_SPD3 / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_SPD3 / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_SPD3)!r})\nfrom spd3_r2_affinity import activate\nactivate()\n",
        encoding="utf-8",
    )


def enforce_strict_affinity_thread(stop_ev: threading.Event, audit_out: Dict[str, Any]) -> None:
    """Enforce strict core isolation on all live window processes without touching frozen tree:
    - gzserver ONLY: cores 10-15
    - ALL other CAREPlanner / ROS / Python / C++ processes (incl. rosmaster, VisCDF, map, planner, tracker): cores 0-9,16-19
    Runs every 2.0 s (near-zero CPU, <0.05%) and records verification snapshot.
    """
    gz_set = set(range(10, 16))
    other_set = set(range(0, 10)) | set(range(16, 20))
    my_uid = os.getuid()
    pinned_gz: set[int] = set()
    pinned_other: set[int] = set()
    snapshot: Dict[str, str] = {}

    while not stop_ev.is_set():
        try:
            for name in os.listdir("/proc"):
                if not name.isdigit():
                    continue
                pid = int(name)
                try:
                    if os.stat(f"/proc/{pid}").st_uid != my_uid:
                        continue
                    cmd = " ".join(
                        s.decode("utf-8", "replace")
                        for s in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")
                        if s
                    )
                except Exception:
                    continue
                if not cmd:
                    continue
                is_care = any(k in cmd for k in (
                    "gzserver", "CAREPlanner", "rosmaster", "roslaunch", "rosbag", "rosout",
                    "robot_state_publisher", "vbc_deadline_waypoint", "confidence_map_node",
                    "local_sparse_scp", "collision_cdf", "trajectory_", "tof_fusion",
                    "receding_horizon", "gcdf_primitive", "predicted_vbc", "optimized_trajectory",
                    "c4_4_verified", "window_supervisor", "valid_ray_node", "controller_manager",
                ))
                if not is_care:
                    continue
                is_gz = ("gzserver" in cmd and "/bin/sh" not in cmd)
                target = gz_set if is_gz else other_set
                try:
                    cur = os.sched_getaffinity(pid)
                    if cur != target:
                        # Pin all threads (tasks) of this process
                        for tname in os.listdir(f"/proc/{pid}/task"):
                            if tname.isdigit():
                                try:
                                    os.sched_setaffinity(int(tname), target)
                                except Exception:
                                    pass
                        os.sched_setaffinity(pid, target)
                    if is_gz:
                        pinned_gz.add(pid)
                        snapshot["gzserver"] = "10-15"
                    else:
                        pinned_other.add(pid)
                        for key in ("vbc_deadline_waypoint", "confidence_map_node", "rosmaster", "local_sparse_scp", "tof_fusion", "collision_cdf_gpu_worker"):
                            if key in cmd:
                                snapshot[key] = "0-9,16-19"
                except Exception:
                    pass
        except Exception:
            pass
        stop_ev.wait(2.0)

    audit_out["pinned_gz_pids"] = len(pinned_gz)
    audit_out["pinned_other_pids"] = len(pinned_other)
    audit_out["verified_affinities"] = snapshot


def apply_ephemeral_affinity(record: Dict[str, Any]) -> None:
    """Also patch ephemeral smoke script so non-Gazebo processes start directly on 0-9,16-19 from t=0."""
    rt = Path(record["folder"]) / "baseline/fixed/runtime"
    sh = rt / "scripts/run_phase_c4_4_verified_regime_smoke.sh"
    txt = sh.read_text()
    # Replace round11_recording_load's 'exec taskset -c 0-19' (if present) -> 'exec taskset -c 0-9,16-19'
    # and pin smoke shell itself to 0-9,16-19 (gzserver launch explicitly uses taskset -c 10-15)
    txt = txt.replace("exec taskset -c 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 ", "exec taskset -c 0-9,16-19 ")
    anchor = "exec python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py"
    if txt.count(anchor) == 1:
        txt = txt.replace(anchor, "exec taskset -c 0-9,16-19 python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py", 1)
    sh.write_text(txt)
    subprocess.run(["bash", "-n", str(sh)], check=True)


def run_slot(slot: int) -> None:
    activate()
    spec = R2_PLAN[slot]
    out_metric = OUT_R2 / f"win_{slot:02d}_{spec['scene_name']}.json"
    if out_metric.is_file():
        print(f"SKIP already done slot={slot}", flush=True)
        return

    d_v2_pre = disk_v2_upper_bytes()
    assert d_v2_pre <= DISK_HARD_CAP_BYTES, f"disk_v2 {d_v2_pre/1e9:.3f}GB > 92GB"
    print(f"SPD3_R2_SLOT slot={slot}/1 {spec['scene_name']} disk_v2={d_v2_pre/1e9:.3f}GB", flush=True)

    # Pin our own runner process to 0-9,16-19 so all non-Gazebo children inherit 0-9,16-19 by default
    os.sched_setaffinity(0, set(range(0, 10)) | set(range(16, 20)))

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
                "        raise RuntimeError('SPD-3 disk gate stops launches')",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=43"),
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
    record, row = m.prep("SPD3_R2_DEV", slot, 1)
    tag = record["tag"]
    apply_ephemeral_affinity(record)

    stop_ev = threading.Event()
    aff_audit: Dict[str, Any] = {}
    t_aff = threading.Thread(target=enforce_strict_affinity_thread, args=(stop_ev, aff_audit), daemon=True)
    t_aff.start()
    try:
        m.inherited_runner(row, tag).run("SPD3_R2_DEV", slot, 1)
    finally:
        stop_ev.set()
        t_aff.join(timeout=5.0)

    wdir = SIM_OUT / "windows" / tag
    from p3_filter_history37 import enable as enable_p3_filter_history
    enable_p3_filter_history()
    fw_mod = adapted(
        "finalize_window",
        [("    if row.get('rehearsal'):", "    if row.get('rehearsal') and row.get('report_group')!='SPD3_R2_DEV':")],
        OUT=SIM_OUT,
    )
    fin34 = adapted("finalize34", [], OUT=SIM_OUT)
    real_safety = fin34.physical_safety(tag)
    res = fw_mod.run(tag, closed_review=True)
    raw_dir = Path(res["raw_run_directory"]) if res.get("raw_run_directory") else None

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

    sys.path.insert(0, str(CODE_SPD1))
    from spd1_p3_runner import compute_repair_still_and_safety
    extra = compute_repair_still_and_safety(wdir, res, raw_dir, real_safety)
    contacts = int(res.get("moving_contact_frames", 0) or 0)
    reached = bool(res.get("reached"))
    total_sim_s = float(res["arrival_sim_s"]) if (reached and res.get("arrival_sim_s") is not None) else 60.0

    hard_stop_reasons = []
    if contacts > 0:
        hard_stop_reasons.append(f"contact_frames={contacts}")
    if extra["min_unknown_mm"] is not None and extra["min_unknown_mm"] < 5.0:
        hard_stop_reasons.append(f"min_unknown_mm={extra['min_unknown_mm']}<5.0")
    if extra["min_real_object_mm"] is not None and extra["min_real_object_mm"] < 5.0:
        hard_stop_reasons.append(f"min_real_object_mm={extra['min_real_object_mm']}<5.0")

    if not hard_stop_reasons:
        rt_dir = Path(record["folder"])
        if rt_dir.exists() and rt_dir.parent == ROOT / ".runtime_tmp":
            shutil.rmtree(rt_dir, ignore_errors=True)
        for fn in (
            "float_map.lz4blocks", "float_map.clouds.lz4blocks", "float_map.clouds.jsonl",
            "float_map.index.jsonl", "float_map.queries.jsonl", "float_map.tracking.jsonl",
            "float_map.versions.jsonl", "native_original.zip", "physics.bin", "physical_distances.npz",
            "supervisor_initial_grid.rosmsg", "host_census.jsonl", "ladder_host_samples.jsonl",
            "map_receipt_join.json", "signoff_snapshot_join.json",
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

    time.sleep(3.5)
    d_v2_post = disk_v2_upper_bytes()
    rec = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory) | 演示重跑，不计分",
        "slot": slot,
        "tag": tag,
        "scene_name": spec["scene_name"],
        "n_calls": len(calls),
        "call_wall_p50_s": round(w2.pct(walls, 50), 3) if walls else 0.0,
        "call_wall_p95_s": round(w2.pct(walls, 95), 3) if walls else 0.0,
        "call_wall_max_s": round(max(walls), 3) if walls else 0.0,
        "call_sim_p50_s": round(w2.pct(sims, 50), 3) if sims else 0.0,
        "call_sim_p95_s": round(w2.pct(sims, 95), 3) if sims else 0.0,
        "call_rtf_p50": round(w2.pct(rtfs, 50), 3) if rtfs else None,
        "window_rtf_p50": extra["rtf_window"],
        "window_clock_rtf": round(float((res.get("clock") or {}).get("rtf")), 3) if (res.get("clock") or {}).get("rtf") is not None else None,
        "repair_still_s": extra["repair_still_s"],
        "total_sim_s": round(total_sim_s, 2),
        "reached": reached,
        "contacts": contacts,
        "min_unknown_mm": extra["min_unknown_mm"],
        "min_real_object_mm": extra["min_real_object_mm"],
        "affinity_audit": aff_audit,
        "refs": REFS[spec["scene_name"]],
        "disk_v2_post_gb": round(d_v2_post / 1e9, 3),
    }
    out_metric.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(
        f"SPD3_R2_DONE slot={slot} {spec['scene_name']} | calls={len(calls)} "
        f"wall={rec['call_wall_p50_s']}/{rec['call_wall_p95_s']}s | rtf={rec['call_rtf_p50']}/{rec['window_rtf_p50']} (clk={rec['window_clock_rtf']}) | "
        f"rep_still={rec['repair_still_s']}s tot={rec['total_sim_s']}s ok={reached} cnt={contacts} unk={rec['min_unknown_mm']} obj={rec['min_real_object_mm']} | "
        f"aff={aff_audit.get('verified_affinities')} | disk_v2={rec['disk_v2_post_gb']}GB",
        flush=True,
    )
    if hard_stop_reasons:
        raise RuntimeError(f"HARD STOP on R2 slot {slot}: {hard_stop_reasons}")
    if d_v2_post > DISK_HARD_CAP_BYTES:
        raise RuntimeError(f"HARD STOP: disk_v2 {d_v2_post/1e9:.3f}GB > 92GB")


def run_all() -> None:
    init_namespace()
    env = dict(os.environ)
    boot = TMP_SPD3 / "bootstrap"
    env["CARE_SPD3_R2_LAUNCH_CONFIG"] = str(boot / "config.json")
    for k in ("CARE_SPD2_LAUNCH_CONFIG", "CARE_SPD1_LAUNCH_CONFIG", "CARE_ROUND39_LAUNCH_CONFIG"):
        env.pop(k, None)
    py_parts = [
        str(boot), str(CODE_SPD3), str(CODE_SPD1), str(CODE39),
        str(CODE39.parent / "viscdf_round38"),
        str(CODE39.parent / "viscdf_round37"),
        str(CODE39.parent / "viscdf_round36"),
        str(CODE39.parent / "viscdf_round35"),
        str(CODE39.parent / "viscdf_round34"),
        ROS_DIST,
    ]
    existing = [p for p in env.get("PYTHONPATH", "").split(":") if p and p not in py_parts]
    env["PYTHONPATH"] = ":".join(py_parts + existing)

    for slot in range(len(R2_PLAN)):
        subprocess.run([sys.executable, "-Bu", str(CODE_SPD3 / "spd3_r2_affinity.py"), "--slot", str(slot)], cwd=WT, env=env, check=True)

    recs = [json.loads((OUT_R2 / f"win_{s['slot']:02d}_{s['scene_name']}.json").read_text()) for s in R2_PLAN]
    # Post-run SHA verification (E7)
    sys.path.insert(0, str(CODE_SPD1))
    from spd1_p0_parity import snapshot_protected_shas
    pre_sha = json.loads((OUT_SPD3 / "protected_sha_pre.json").read_text())
    post_sha = snapshot_protected_shas()
    (OUT_SPD3 / "protected_sha_post.json").write_text(json.dumps(post_sha, indent=2) + "\n")
    sha_ok = (pre_sha == post_sha)

    summary = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory) | 演示重跑，不计分",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "windows": recs,
        "e7_sha_identical": sha_ok,
        "disk_app_gb": round(disk_used_bytes() / 1e9, 3),
        "disk_v2_gb": round(disk_v2_upper_bytes() / 1e9, 3),
    }
    (OUT_R2 / "R2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SPD-3 R2 SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=None)
    args = ap.parse_args()
    if args.slot is not None:
        run_slot(args.slot)
    else:
        run_all()


if __name__ == "__main__":
    main()
