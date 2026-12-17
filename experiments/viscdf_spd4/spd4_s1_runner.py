#!/usr/bin/env python3
"""SPD-4 S1: 8-window online A/B (sc06 & sc19 x {C0, C1} x 2 reps, interleaved).
  - C0: frozen F3a' default config (OMP=2, default affinity 0-19 for VisCDF, identical to SPD-2 D1)
  - C1: VisCDF node ONLY set OMP/MKL/OPENBLAS/TORCH=1, NO core pinning (affinity 0-19)
  - Zero edits to frozen F3a' (22cdd037...) tree or Round 39 data. PYTHONDONTWRITEBYTECODE=1 everywhere.
  - S0 compiled C sampler (20 Hz /proc schedstat/stat/status + 10 Hz procs_running) + 1 Hz nvidia-smi dmon.
  - Deletes raw sim_out and sampler TSV after each window, retaining ONLY summary JSONs (disk <= 92 GB).
"""
from __future__ import annotations

import argparse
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
OUT_SPD4 = STUDY / "viscdf_spd4"
OUT_S1 = OUT_SPD4 / "S1"
SIM_OUT = OUT_S1 / "sim_out"
TMP_SPD4 = ROOT / ".runtime_tmp/viscdf_spd4"
SAMPLER_BIN = TMP_SPD4 / "spd4_proc_sampler"
CODE39 = WT / "experiments/viscdf_round39"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
CODE_SPD4 = WT / "experiments/viscdf_spd4"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"

F3AP_MANIFEST_NAME = "native_F3ap_scope2.json"
F3AP_MANIFEST_SHA = "22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab"
ALLOWED_DEV_LAYOUTS = {6, 19}
DISK_HARD_CAP_BYTES = 92_000_000_000
BJT = timezone(timedelta(hours=8))

# 8 windows: rep 1 [C0, C1], rep 2 [C1, C0] interleaved per scene
S1_PLAN: List[Dict[str, Any]] = [
    {"slot": 0, "layout": 6,  "scene_name": "sc06", "cfg": "C0", "repeat": 1, "group": "spd4c0s6r1"},
    {"slot": 1, "layout": 6,  "scene_name": "sc06", "cfg": "C1", "repeat": 1, "group": "spd4c1s6r1"},
    {"slot": 2, "layout": 19, "scene_name": "sc19", "cfg": "C0", "repeat": 1, "group": "spd4c0s19r1"},
    {"slot": 3, "layout": 19, "scene_name": "sc19", "cfg": "C1", "repeat": 1, "group": "spd4c1s19r1"},
    {"slot": 4, "layout": 6,  "scene_name": "sc06", "cfg": "C1", "repeat": 2, "group": "spd4c1s6r2"},
    {"slot": 5, "layout": 6,  "scene_name": "sc06", "cfg": "C0", "repeat": 2, "group": "spd4c0s6r2"},
    {"slot": 6, "layout": 19, "scene_name": "sc19", "cfg": "C1", "repeat": 2, "group": "spd4c1s19r2"},
    {"slot": 7, "layout": 19, "scene_name": "sc19", "cfg": "C0", "repeat": 2, "group": "spd4c0s19r2"},
]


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
    config = os.environ.get("CARE_SPD4_LAUNCH_CONFIG")
    if not config:
        return
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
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
        str(CODE_SPD4), str(CODE_SPD1), str(CODE39),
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


def ensure_sampler_binary() -> None:
    TMP_SPD4.mkdir(parents=True, exist_ok=True)
    src = CODE_SPD4 / "spd4_proc_sampler.c"
    if not SAMPLER_BIN.is_file() or SAMPLER_BIN.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-o", str(SAMPLER_BIN), str(src)], check=True)


def init_namespace() -> None:
    ensure_sampler_binary()
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    OUT_S1.mkdir(parents=True, exist_ok=True)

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
    for spec in S1_PLAN:
        layout = spec["layout"]
        assert layout in ALLOWED_DEV_LAYOUTS
        blk = cat_by_layout[layout]
        world_p = Path(blk["world"])
        assert world_p.is_file() and sha256_file(world_p) == blk["world_sha256"]
        rows.append(dict(
            template_row,
            round=32, experiment_round=44, series="windows", stage="windows", kind="main",
            stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
            case=blk["case"], scene="baseline", repeat=spec["repeat"], formal_repeat=spec["repeat"],
            group=spec["group"], report_group="SPD4_DEV", report_stack="F3ap", user_stack="F3ap",
            rehearsal=True, deployment_smoke=False, generated_scene_index=layout,
            generated_world=str(world_p), generated_world_sha256=blk["world_sha256"],
            generated_obstacles=blk["obstacles"], generated_category=blk["category"],
            generated_split="development", generated_version=f"SPD4-{spec['cfg']}-unscored",
            GEN_C_passed=True, generated_manifest_sha256=checks_sha,
            native_record=F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
            planning_file_trace=False, known_map_diagnostic=False,
            source_scene=int(blk["source_scene"]), index=spec["slot"],
            p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
        ))
    reg_p = SIM_OUT / "windows/preregistration_SPD4_DEV.json"
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    reg_p.write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    boot = TMP_SPD4 / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_SPD4 / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_SPD4)!r})\nfrom spd4_s1_runner import activate\nactivate()\n",
        encoding="utf-8",
    )


def apply_c1_threads_only(record: Dict[str, Any]) -> None:
    """C1: Set OMP/MKL/OPENBLAS/TORCH=1 ONLY on VisCDF node, NO taskset pinning (affinity stays 0-19)."""
    rt = Path(record["folder"]) / "baseline/fixed/runtime"
    sh = rt / "scripts/run_phase_c4_4_verified_regime_smoke.sh"
    txt = sh.read_text()
    anchor = "exec python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py"
    if txt.count(anchor) != 1:
        raise RuntimeError(f"Expected unique waypoint anchor in {sh}, got {txt.count(anchor)}")
    prefix = (
        "exec env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        "TORCH_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "
        "python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py"
    )
    sh.write_text(txt.replace(anchor, prefix, 1))
    subprocess.run(["bash", "-n", str(sh)], check=True)


def start_gpu_dmon(out_path: Path) -> tuple[subprocess.Popen, threading.Thread, threading.Event]:
    """Run single long-lived `stdbuf -oL nvidia-smi dmon -s u -d 1` (1 Hz) and prefix monotonic_ns."""
    stop_ev = threading.Event()
    p = subprocess.Popen(
        ["stdbuf", "-oL", "nvidia-smi", "dmon", "-s", "u", "-d", "1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    t0 = time.monotonic()

    def sample_cpu() -> float:
        try:
            st = Path(f"/proc/{p.pid}/stat").read_text()
            f = st[st.rfind(")") + 2 :].split()
            tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
            dt = max(0.5, time.monotonic() - t0)
            return ((int(f[11]) + int(f[12])) / tck) / dt
        except Exception:
            return -1.0

    def reader() -> None:
        lines: List[str] = []
        last_cpu = 0.0
        assert p.stdout is not None
        for ln in p.stdout:
            if stop_ev.is_set():
                break
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            ps = s.split()
            if len(ps) >= 3 and ps[0].isdigit():
                lines.append(f"{time.monotonic_ns()} {ps[1]} {ps[2]}")
                if len(lines) % 5 == 0:
                    c = sample_cpu()
                    if c >= 0.0:
                        last_cpu = c
        c = sample_cpu()
        if c >= 0.0:
            last_cpu = c
        lines.append(f"GPU_CPU {last_cpu:.5f}")
        out_path.write_text("\n".join(lines) + "\n")

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    return p, th, stop_ev


def run_slot(slot: int) -> None:
    activate()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    spec = S1_PLAN[slot]
    out_metric = OUT_S1 / f"win_{slot:02d}_{spec['scene_name']}_{spec['cfg']}_r{spec['repeat']}.json"
    if out_metric.is_file():
        print(f"SKIP already done slot={slot}", flush=True)
        return

    pre_sha_p = OUT_SPD4 / "protected_sha_pre.json"
    if not pre_sha_p.is_file():
        sys.path.insert(0, str(CODE_SPD1))
        from spd1_p0_parity import snapshot_protected_shas
        pre_sha_p.write_text(json.dumps(snapshot_protected_shas(), indent=2) + "\n")

    d_v2_pre = disk_v2_upper_bytes()
    assert d_v2_pre <= DISK_HARD_CAP_BYTES, f"disk_v2 {d_v2_pre/1e9:.3f}GB > 92GB"
    print(f"SPD4_S1_SLOT slot={slot}/7 {spec['scene_name']} {spec['cfg']} r{spec['repeat']} disk_v2={d_v2_pre/1e9:.3f}GB", flush=True)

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
                "        raise RuntimeError('SPD-4 disk gate stops launches')",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=44"),
            (
                "    others=sum(row.get('rehearsal') or row.get('arm_count')==0 for row in original['rows'])",
                "    others=sum(bool(row.get('rehearsal') or row.get('arm_count')==0) for row in original['rows'])",
            ),
            ("(mode['rehearsal'] and ledger['nonformal']>=8)", "(mode['rehearsal'] and ledger['nonformal']>=25)"),
            ("ledger['nonformal']>=8", "ledger['nonformal']>=25"),
        ],
        OUT=SIM_OUT,
    )
    m.require_scope()
    record, row = m.prep("SPD4_DEV", slot, 1)
    tag = record["tag"]
    if spec["cfg"] == "C1":
        apply_c1_threads_only(record)

    # Start S0 compiled C sampler + 1 Hz nvidia-smi dmon (put temp logs in /tmp so disk stays clean!)
    tsv_path = Path(f"/tmp/spd4_s1_{tag}_sched.tsv")
    gpu_path = Path(f"/tmp/spd4_s1_{tag}_gpu.txt")
    tsv_path.unlink(missing_ok=True)
    gpu_path.unlink(missing_ok=True)

    p_samp = subprocess.Popen(
        [str(SAMPLER_BIN), "--match", "vbc_deadline_waypoint_online_node.py", "--out", str(tsv_path), "--hz", "20"]
    )
    p_gpu, th_gpu, ev_gpu = start_gpu_dmon(gpu_path)
    try:
        m.inherited_runner(row, tag).run("SPD4_DEV", slot, 1)
    finally:
        for proc in (p_samp, p_gpu):
            try:
                proc.send_signal(signal.SIGTERM)
            except Exception:
                pass
        ev_gpu.set()
        try:
            p_samp.wait(timeout=8)
        except Exception:
            p_samp.kill()
        try:
            p_gpu.wait(timeout=5)
        except Exception:
            p_gpu.kill()
        th_gpu.join(timeout=3)

    wdir = SIM_OUT / "windows" / tag
    from p3_filter_history37 import enable as enable_p3_filter_history
    enable_p3_filter_history()
    fw_mod = adapted(
        "finalize_window",
        [("    if row.get('rehearsal'):", "    if row.get('rehearsal') and row.get('report_group')!='SPD4_DEV':")],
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

    # Load queries for per-forward ms & arm/end mono_ns from target_emissions
    va = wdir / "viscdf_audit"
    queries = [json.loads(l) for f in sorted(va.glob("queries_*.jsonl")) for l in f.read_text().splitlines() if l.strip()]
    arm_ros_ns = int(res["clock"]["arm_clock_ns"])
    reached = bool(res.get("reached"))
    total_sim_s = float(res["arrival_sim_s"]) if (reached and res.get("arrival_sim_s") is not None) else 60.0
    end_ros_ns = arm_ros_ns + int(total_sim_s * 1e9)
    # Map arm_ros_ns / end_ros_ns to monotonic_ns via target_emissions
    te_files = sorted(va.glob("target_emissions_*.jsonl"))
    arm_mono_ns, end_mono_ns = None, None
    for tf in te_files:
        for ln in tf.read_text().splitlines():
            if '"emitted"' not in ln:
                continue
            r = json.loads(ln)
            rns = int(r["ros_ns"])
            mns = int(r["begin_monotonic_ns"])
            if arm_mono_ns is None and rns >= arm_ros_ns:
                arm_mono_ns = mns
            if rns <= end_ros_ns:
                end_mono_ns = mns

    from spd4_s0_parser import parse_s0_trace
    s0 = parse_s0_trace(tsv_path, gpu_path, calls, queries, arm_mono_ns=arm_mono_ns, end_mono_ns=end_mono_ns)

    sys.path.insert(0, str(CODE_SPD1))
    from spd1_p3_runner import compute_repair_still_and_safety
    extra = compute_repair_still_and_safety(wdir, res, raw_dir, real_safety)
    contacts = int(res.get("moving_contact_frames", 0) or 0)

    hard_stop_reasons = []
    if contacts > 0:
        hard_stop_reasons.append(f"contact_frames={contacts}")
    if extra["min_unknown_mm"] is not None and extra["min_unknown_mm"] < 5.0:
        hard_stop_reasons.append(f"min_unknown_mm={extra['min_unknown_mm']}<5.0")
    if extra["min_real_object_mm"] is not None and extra["min_real_object_mm"] < 5.0:
        hard_stop_reasons.append(f"min_real_object_mm={extra['min_real_object_mm']}<5.0")

    # Per SPD-4 hard rule: delete raw sim_out window + .runtime_tmp + temp TSV after extracting summary!
    tsv_path.unlink(missing_ok=True)
    gpu_path.unlink(missing_ok=True)
    if not hard_stop_reasons:
        rt_dir = Path(record["folder"])
        if rt_dir.exists() and rt_dir.parent == ROOT / ".runtime_tmp":
            shutil.rmtree(rt_dir, ignore_errors=True)
        if wdir.is_dir():
            # Keep only 1 KB launch_classification.json so launcher34 pending check stays 0; delete all raw streams
            for child in list(wdir.iterdir()):
                if child.name == "launch_classification.json":
                    continue
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
        for extra_dir in (SIM_OUT / "contacts" / tag, SIM_OUT / "windows/timing" / tag, SIM_OUT / "SAFETY" / f"{tag}.json"):
            if extra_dir.is_dir():
                shutil.rmtree(extra_dir, ignore_errors=True)
            elif extra_dir.is_file():
                extra_dir.unlink()

    time.sleep(3.5)
    d_v2_post = disk_v2_upper_bytes()

    rec = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory) | 演示重跑，不计分",
        "slot": slot,
        "tag": tag,
        "scene_name": spec["scene_name"],
        "cfg": spec["cfg"],
        "repeat": spec["repeat"],
        "n_calls": len(calls),
        "call_walls_s": [round(x, 4) for x in walls],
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
        "s0": s0,
        "disk_v2_post_gb": round(d_v2_post / 1e9, 3),
    }
    out_metric.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(
        f"SPD4_S1_DONE slot={slot} {spec['scene_name']} {spec['cfg']} r{spec['repeat']} | "
        f"calls={len(calls)} wall={rec['call_wall_p50_s']}/{rec['call_wall_p95_s']}s sim={rec['call_sim_p50_s']}/{rec['call_sim_p95_s']}s | "
        f"main(r/w/b)={s0['main_run_sum_s']}/{s0['main_wait_sum_s']}/{s0['main_blocked_sum_s']}s "
        f"omp(r/w)={s0['omp_run_sum_s']}/{s0['omp_wait_sum_s']}s E={s0['e_core_pct']}% fwd={s0['fwd_p50_ms']}/{s0['fwd_max_ms']}ms | "
        f"rtf={rec['call_rtf_p50']}/{rec['window_rtf_p50']} rep_still={rec['repair_still_s']}s ok={reached} cnt={contacts} "
        f"unk={rec['min_unknown_mm']} obj={rec['min_real_object_mm']} | samp={s0['sampler_cores']}c err={s0['sum_err_max_pct']}% disk_v2={rec['disk_v2_post_gb']}GB",
        flush=True,
    )
    if hard_stop_reasons:
        (OUT_SPD4 / "HARD_STOP.json").write_text(json.dumps({"reason": hard_stop_reasons, "window": rec}, indent=2, ensure_ascii=False) + "\n")
        raise RuntimeError(f"HARD STOP on slot {slot}: {hard_stop_reasons}")
    if d_v2_post > DISK_HARD_CAP_BYTES:
        raise RuntimeError(f"HARD STOP: disk_v2 {d_v2_post/1e9:.3f}GB > 92GB")


def run_all(only_slots: List[int] | None = None) -> None:
    init_namespace()
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    boot = TMP_SPD4 / "bootstrap"
    env["CARE_SPD4_LAUNCH_CONFIG"] = str(boot / "config.json")
    for k in ("CARE_SPD3_R2_LAUNCH_CONFIG", "CARE_SPD2_LAUNCH_CONFIG", "CARE_SPD1_LAUNCH_CONFIG", "CARE_ROUND39_LAUNCH_CONFIG"):
        env.pop(k, None)
    py_parts = [
        str(boot), str(CODE_SPD4), str(CODE_SPD1), str(CODE39),
        str(CODE39.parent / "viscdf_round38"),
        str(CODE39.parent / "viscdf_round37"),
        str(CODE39.parent / "viscdf_round36"),
        str(CODE39.parent / "viscdf_round35"),
        str(CODE39.parent / "viscdf_round34"),
        ROS_DIST,
    ]
    existing = [p for p in env.get("PYTHONPATH", "").split(":") if p and p not in py_parts]
    env["PYTHONPATH"] = ":".join(py_parts + existing)

    slots_to_run = only_slots if only_slots is not None else list(range(len(S1_PLAN)))
    for slot in slots_to_run:
        subprocess.run([sys.executable, "-Bu", str(CODE_SPD4 / "spd4_s1_runner.py"), "--slot", str(slot)], cwd=WT, env=env, check=True)

    # Aggregate S1 summary only once all 8 windows are present
    metric_files = [OUT_S1 / f"win_{s['slot']:02d}_{s['scene_name']}_{s['cfg']}_r{s['repeat']}.json" for s in S1_PLAN]
    if not all(p.is_file() for p in metric_files):
        print(f"PARTIAL_RUN done={sum(p.is_file() for p in metric_files)}/{len(metric_files)} (skipping S1_summary.json)", flush=True)
        return
    recs = [json.loads(p.read_text()) for p in metric_files]
    c0_recs = [r for r in recs if r["cfg"] == "C0"]
    c1_recs = [r for r in recs if r["cfg"] == "C1"]
    from spd4_s0_parser import pct

    def pool_cfg(rs: List[Dict[str, Any]]) -> Dict[str, Any]:
        ws = [w for r in rs for w in r["call_walls_s"]]
        pcs = [pc for r in rs for pc in r["s0"]["per_call"]]
        tot_w = sum(pc["wall_s"] for pc in pcs)
        tot_r = sum(pc["run_s"] for pc in pcs)
        tot_wt = sum(pc["wait_s"] for pc in pcs)
        tot_b = sum(pc["blocked_s"] for pc in pcs)
        # Excess over offline baseline (R1 arm1_no_bg mean = 0.1571s, p50 = 0.1343s -> offline run ≈ 0.14s)
        off_base_s = 0.140 * len(pcs)
        excess = max(1e-6, tot_w - off_base_s)
        ex_wait = tot_wt
        ex_blk = tot_b
        ex_slow_run = max(0.0, tot_r - off_base_s)
        ex_sum = max(1e-6, ex_wait + ex_blk + ex_slow_run)
        return {
            "n_calls": len(ws),
            "wall_p50_s": round(pct(ws, 50), 3),
            "wall_p95_s": round(pct(ws, 95), 3),
            "wall_max_s": round(max(ws), 3) if ws else 0.0,
            "repair_still_med_s": round(statistics.median(r["repair_still_s"] for r in rs), 3),
            "repair_still_by_scene": {
                sc: round(statistics.median(r["repair_still_s"] for r in rs if r["scene_name"] == sc), 3)
                for sc in ("sc06", "sc19")
            },
            "reached_by_scene": {sc: sum(1 for r in rs if r["scene_name"] == sc and r["reached"]) for sc in ("sc06", "sc19")},
            "excess_attr_pct": {
                "wait_queue": round(100.0 * ex_wait / ex_sum, 1),
                "slow_run": round(100.0 * ex_slow_run / ex_sum, 1),
                "blocked": round(100.0 * ex_blk / ex_sum, 1),
            },
            "procs_running_in": round(float(np.mean(v)), 2) if (v := [r["s0"]["procs_running_in_mean"] for r in rs if r["s0"]["procs_running_in_mean"] is not None]) else None,
            "procs_running_out": round(float(np.mean(v)), 2) if (v := [r["s0"]["procs_running_out_mean"] for r in rs if r["s0"]["procs_running_out_mean"] is not None]) else None,
            "gpu_sm_in": round(float(np.mean(v)), 1) if (v := [r["s0"]["gpu_sm_in_mean"] for r in rs if r["s0"]["gpu_sm_in_mean"] is not None]) else None,
            "gpu_sm_out": round(float(np.mean(v)), 1) if (v := [r["s0"]["gpu_sm_out_mean"] for r in rs if r["s0"]["gpu_sm_out_mean"] is not None]) else None,
        }

    p0 = pool_cfg(c0_recs)
    p1 = pool_cfg(c1_recs)
    all_pcs = [pc for r in recs for pc in r["s0"]["per_call"]]
    cov_pct = round(100.0 * sum(1 for pc in all_pcs if pc["covered"]) / max(1, len(all_pcs)), 1)
    max_err = max((pc["sum_err_pct"] for pc in all_pcs), default=0.0)
    med_err = pct([pc["sum_err_pct"] for pc in all_pcs], 50) if all_pcs else 0.0
    max_samp_cores = max(r["s0"]["sampler_cores"] for r in recs)
    mean_samp_cores = round(float(np.mean([r["s0"]["sampler_cores"] for r in recs])), 4)
    still_red_pct = round(100.0 * (p0["repair_still_med_s"] - p1["repair_still_med_s"]) / max(1e-6, p0["repair_still_med_s"]), 1)

    c1_pass = bool(
        p1["wall_p50_s"] <= 0.4
        and p1["wall_p95_s"] <= 1.0
        and still_red_pct >= 40.0
        and all(p1["reached_by_scene"][sc] >= p0["reached_by_scene"][sc] for sc in ("sc06", "sc19"))
        and all(r["contacts"] == 0 and (r["min_unknown_mm"] or 999) >= 5.0 and (r["min_real_object_mm"] or 999) >= 5.0 for r in recs)
    )

    summary = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory) | 演示重跑，不计分",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "s0_agg": {
            "sampler_cores_mean": mean_samp_cores,
            "sampler_cores_max": max_samp_cores,
            "coverage_pct": cov_pct,
            "sum_err_p50_pct": round(med_err, 2),
            "sum_err_max_pct": round(max_err, 2),
        },
        "C0_pooled": p0,
        "C1_pooled": p1,
        "repair_still_reduction_pct": still_red_pct,
        "c1_direct_pass": c1_pass,
        "windows": recs,
    }
    (OUT_S1 / "S1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SPD-4 S1 SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "windows"}, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=None)
    ap.add_argument("--slots", type=str, default=None, help="Comma-separated slot indices to run via bootstrap")
    args = ap.parse_args()
    if args.slot is not None:
        run_slot(args.slot)
    else:
        only = [int(x) for x in args.slots.split(",") if x.strip()] if args.slots else None
        run_all(only_slots=only)


if __name__ == "__main__":
    main()
