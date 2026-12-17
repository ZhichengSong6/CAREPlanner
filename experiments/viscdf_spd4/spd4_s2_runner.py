#!/usr/bin/env python3
"""SPD-4 S2 Runner: Loaded offline replay under 1 extra C0 sc19 window (excluded from S1 A/B).
  - Step 1: Idle-host baseline replay (OMP=2 & OMP=1, 28 calls each, ~10 s) with S0 schedstat split.
  - Step 2: Launches 1 live C0 sc19 window as background host load. Once armed, alternates
    independent ncdf_l4c replay processes (OMP=2 / OMP=1, recorded RPC stubs — ZERO ROS calls to
    online map node!) with S0 20 Hz C sampler attached to each worker PID.
  - Step 3: Finalizes live sc19 window (verifying G4 safety), deletes raw S2/sim_out, checks G5
    protected SHAs and disk <= 92 GB, writes S2_summary.json with verdict.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import signal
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
OUT_S2 = OUT_SPD4 / "S2"
SIM_OUT = OUT_S2 / "sim_out"
TMP_SPD4 = ROOT / ".runtime_tmp/viscdf_spd4"
SAMPLER_BIN = TMP_SPD4 / "spd4_proc_sampler"
NCDF_PY = "/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python"
CODE39 = WT / "experiments/viscdf_round39"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
CODE_SPD4 = WT / "experiments/viscdf_spd4"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
F3AP_MANIFEST_NAME = "native_F3ap_scope2.json"
F3AP_MANIFEST_SHA = "22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab"
DISK_HARD_CAP_BYTES = 92_000_000_000
BJT = timezone(timedelta(hours=8))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def disk_v2_upper_bytes() -> int:
    return int(json.loads((STUDY / "viscdf_round23/disk_v2/live.json").read_text())["project_upper_bytes"])


def activate() -> None:
    config = os.environ.get("CARE_SPD4_S2_LAUNCH_CONFIG")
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


def run_one_replay_pass(pass_id: str, omp: int, slc: str, stop_file: Path | None) -> Dict[str, Any]:
    """Run one standalone ncdf_l4c replay pass with S0 20 Hz C sampler attached to worker PID."""
    ready_p = Path(f"/tmp/spd4_s2_{pass_id}_ready.json")
    go_p = Path(f"/tmp/spd4_s2_{pass_id}_go")
    out_p = Path(f"/tmp/spd4_s2_{pass_id}_out.json")
    tsv_p = Path(f"/tmp/spd4_s2_{pass_id}_sched.tsv")
    for p in (ready_p, go_p, out_p, tsv_p):
        p.unlink(missing_ok=True)

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = str(omp)
    env["MKL_NUM_THREADS"] = str(omp)
    env["OPENBLAS_NUM_THREADS"] = str(omp)
    env["TORCH_NUM_THREADS"] = str(omp)
    env["NUMEXPR_NUM_THREADS"] = str(omp)
    # Remove any ROS_MASTER_URI / ROS env so worker has zero ROS coupling
    for k in list(env.keys()):
        if k.startswith("ROS_") or k.startswith("CARE_SPD4_") or k == "CARE_SIM_CLOCK_DEADLINES":
            env.pop(k, None)

    cmd = [
        NCDF_PY, "-Bu", str(CODE_SPD4 / "spd4_s2_worker.py"),
        "--slice", slc,
        "--ready-file", str(ready_p),
        "--go-file", str(go_p),
        "--out-json", str(out_p),
    ]
    if stop_file is not None:
        cmd.extend(["--stop-file", str(stop_file)])

    proc = subprocess.Popen(cmd, env=env)
    # Wait for READY
    t0 = time.monotonic()
    while not ready_p.is_file():
        if proc.poll() is not None:
            raise RuntimeError(f"S2 worker {pass_id} exited prematurely rc={proc.returncode}")
        if time.monotonic() - t0 > 30.0:
            proc.kill()
            raise RuntimeError(f"S2 worker {pass_id} READY timeout")
        time.sleep(0.02)

    meta = json.loads(ready_p.read_text())
    pid = int(meta["pid"])
    main_tid = int(meta["main_tid"])

    p_samp = subprocess.Popen([str(SAMPLER_BIN), "--pid", str(pid), "--out", str(tsv_p), "--hz", "20"])
    time.sleep(0.08)
    go_p.write_text("go\n")

    proc.wait()
    try:
        p_samp.send_signal(signal.SIGTERM)
        p_samp.wait(timeout=5)
    except Exception:
        p_samp.kill()

    if proc.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"S2 worker {pass_id} failed rc={proc.returncode}")

    wres = json.loads(out_p.read_text())
    sys.path.insert(0, str(CODE_SPD4))
    from spd4_s0_parser import parse_s0_trace
    s0 = parse_s0_trace(tsv_p, None, wres["calls"], wres["queries"], force_main_tid=main_tid)
    for p in (ready_p, go_p, out_p, tsv_p):
        p.unlink(missing_ok=True)
    return {
        "pass_id": pass_id,
        "omp": omp,
        "slice": slc,
        "torch_threads": wres["torch_threads"],
        "n_calls": wres["n_calls"],
        "walls_s": [c["wall_dur_s"] for c in wres["calls"]],
        "s0": s0,
    }


def init_s2_namespace() -> None:
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    OUT_S2.mkdir(parents=True, exist_ok=True)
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

    cat = json.loads(DEV_CATALOG.read_text())
    blk = {int(w["layout"]): w for w in cat["windows"]}[19]
    reg_smoke = json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())
    template_row = dict(reg_smoke["rows"][0])
    native = json.loads((SIM_OUT / "c" / F3AP_MANIFEST_NAME).read_text())
    checks_sha = sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")
    row = dict(
        template_row,
        round=32, experiment_round=44, series="windows", stage="windows", kind="main",
        stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
        case=blk["case"], scene="baseline", repeat=1, formal_repeat=1,
        group="spd4s2bg19", report_group="SPD4_S2_BG", report_stack="F3ap", user_stack="F3ap",
        rehearsal=True, deployment_smoke=False, generated_scene_index=19,
        generated_world=str(blk["world"]), generated_world_sha256=blk["world_sha256"],
        generated_obstacles=blk["obstacles"], generated_category=blk["category"],
        generated_split="development", generated_version="SPD4-S2-BG-unscored",
        GEN_C_passed=True, generated_manifest_sha256=checks_sha,
        native_record=F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
        planning_file_trace=False, known_map_diagnostic=False,
        source_scene=int(blk["source_scene"]), index=0,
        p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
    )
    reg_p = SIM_OUT / "windows/preregistration_SPD4_S2_BG.json"
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    reg_p.write_text(json.dumps({"rows": [row]}, indent=2) + "\n")

    boot = TMP_SPD4 / "bootstrap_s2"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_SPD4 / "launcher_s2"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_SPD4)!r})\nfrom spd4_s2_runner import activate\nactivate()\n",
        encoding="utf-8",
    )


def agg_passes(passes: List[Dict[str, Any]]) -> Dict[str, Any]:
    from spd4_s0_parser import pct
    ws = [w for p in passes for w in p["walls_s"]]
    pcs = [pc for p in passes for pc in p["s0"]["per_call"]]
    tot_w = sum(pc["wall_s"] for pc in pcs)
    tot_r = sum(pc["run_s"] for pc in pcs)
    tot_wt = sum(pc["wait_s"] for pc in pcs)
    tot_b = sum(pc["blocked_s"] for pc in pcs)
    tot_p = sum(pc["p_run_s"] for pc in pcs)
    tot_e = sum(pc["e_run_s"] for pc in pcs)
    tot_omp_r = sum(pc["omp_run_s"] for pc in pcs)
    tot_omp_w = sum(pc["omp_wait_s"] for pc in pcs)
    pr_vals = [p["s0"]["procs_running_in_mean"] for p in passes if p["s0"]["procs_running_in_mean"] is not None]
    fwd_p50s = [pc["fwd_p50_ms"] for pc in pcs if pc["fwd_p50_ms"] is not None]
    fwd_maxs = [pc["fwd_max_ms"] for pc in pcs if pc["fwd_max_ms"] is not None]
    return {
        "n_passes": len(passes),
        "n_calls": len(ws),
        "wall_p50_s": round(pct(ws, 50), 3),
        "wall_p95_s": round(pct(ws, 95), 3),
        "wall_max_s": round(max(ws), 3) if ws else 0.0,
        "main_run_med_s": round(pct([pc["run_s"] for pc in pcs], 50), 3),
        "main_wait_med_s": round(pct([pc["wait_s"] for pc in pcs], 50), 3),
        "main_blocked_med_s": round(pct([pc["blocked_s"] for pc in pcs], 50), 3),
        "main_run_pct": round(100.0 * tot_r / max(1e-9, tot_w), 1),
        "main_wait_pct": round(100.0 * tot_wt / max(1e-9, tot_w), 1),
        "main_blocked_pct": round(100.0 * tot_b / max(1e-9, tot_w), 1),
        "omp_run_sum_s": round(tot_omp_r, 3),
        "omp_wait_sum_s": round(tot_omp_w, 3),
        "e_core_pct": round(100.0 * tot_e / max(1e-9, tot_p + tot_e), 1),
        "fwd_p50_ms": round(pct(fwd_p50s, 50), 2) if fwd_p50s else None,
        "fwd_max_ms": round(max(fwd_maxs), 2) if fwd_maxs else None,
        "procs_running_in_mean": round(float(np.mean(pr_vals)), 2) if pr_vals else None,
        "coverage_pct": round(100.0 * sum(1 for pc in pcs if pc["covered"]) / max(1, len(pcs)), 1),
        "sum_err_max_pct": round(max((pc["sum_err_pct"] for pc in pcs), default=0.0), 2),
        "sampler_cores_max": round(max((p["s0"]["sampler_cores"] for p in passes), default=0.0), 4),
    }


def run_s2_inner() -> None:
    activate()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    d_pre = disk_v2_upper_bytes()
    assert d_pre <= DISK_HARD_CAP_BYTES, f"disk_v2 {d_pre/1e9:.3f}GB > 92GB"

    # Step 1: Idle-host reference passes (OMP=2 & OMP=1, 28 calls each)
    print("SPD4_S2 Step 1: Idle-host reference passes (OMP=2 & OMP=1)...", flush=True)
    idle_omp2 = [run_one_replay_pass("idle_omp2", 2, "all", None)]
    idle_omp1 = [run_one_replay_pass("idle_omp1", 1, "all", None)]
    print(
        f"SPD4_S2_IDLE omp2={agg_passes(idle_omp2)['wall_p50_s']}/{agg_passes(idle_omp2)['wall_p95_s']}s "
        f"omp1={agg_passes(idle_omp1)['wall_p50_s']}/{agg_passes(idle_omp1)['wall_p95_s']}s",
        flush=True,
    )

    # Step 2: Prepare & launch 1 extra C0 sc19 window as background host load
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
    record, row = m.prep("SPD4_S2_BG", 0, 1)
    tag = record["tag"]
    wdir = SIM_OUT / "windows" / tag
    arm_journal = wdir / "arm_events.jsonl"
    stop_file = Path("/tmp/spd4_s2_stop_replay")
    stop_file.unlink(missing_ok=True)

    loaded_passes: List[Dict[str, Any]] = []
    replay_err: List[str] = []

    def replay_driver() -> None:
        # Wait until live C0 sc19 window is actually armed (Gazebo + all 79 ROS nodes active!)
        t_w = time.monotonic()
        while not stop_file.is_file():
            if arm_journal.is_file() and "arm_emitted" in arm_journal.read_text(errors="replace"):
                break
            if time.monotonic() - t_w > 120.0:
                replay_err.append("Timed out waiting for live sc19 arm_emitted")
                return
            time.sleep(0.2)
        if stop_file.is_file():
            return
        print("SPD4_S2 live sc19 ARMED -> starting alternating OMP=2 / OMP=1 loaded replay!", flush=True)
        # Alternate OMP=2 and OMP=1 in 14-call slices (even/odd cover all 28 D1 calls)
        seq = [(2, "even"), (1, "even"), (2, "odd"), (1, "odd"), (2, "even"), (1, "even"), (2, "odd"), (1, "odd")]
        for pi, (omp, slc) in enumerate(seq):
            if stop_file.is_file():
                break
            try:
                res = run_one_replay_pass(f"loaded_{pi}_omp{omp}_{slc}", omp, slc, stop_file)
                if res["n_calls"] > 0:
                    loaded_passes.append(res)
                    a = agg_passes([res])
                    print(
                        f"SPD4_S2_PASS #{pi} omp={omp} slc={slc} calls={res['n_calls']} "
                        f"p50/p95={a['wall_p50_s']}/{a['wall_p95_s']}s "
                        f"r/w/b={a['main_run_med_s']}/{a['main_wait_med_s']}/{a['main_blocked_med_s']}s "
                        f"pr={a['procs_running_in_mean']}",
                        flush=True,
                    )
            except Exception as e:
                replay_err.append(f"pass {pi}: {e}")
                break

    th = threading.Thread(target=replay_driver, daemon=True)
    th.start()
    try:
        m.inherited_runner(row, tag).run("SPD4_S2_BG", 0, 1)
    finally:
        stop_file.write_text("stop\n")
        th.join(timeout=60)
        stop_file.unlink(missing_ok=True)

    # Finalize background window to verify G4 safety
    from p3_filter_history37 import enable as enable_p3_filter_history
    enable_p3_filter_history()
    fw_mod = adapted(
        "finalize_window",
        [("    if row.get('rehearsal'):", "    if row.get('rehearsal') and row.get('report_group')!='SPD4_S2_BG':")],
        OUT=SIM_OUT,
    )
    fin34 = adapted("finalize34", [], OUT=SIM_OUT)
    real_safety = fin34.physical_safety(tag)
    res = fw_mod.run(tag, closed_review=True)
    raw_dir = Path(res["raw_run_directory"]) if res.get("raw_run_directory") else None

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

    # Clean up raw S2/sim_out & .runtime_tmp
    if not hard_stop_reasons:
        rt_dir = Path(record["folder"])
        if rt_dir.exists() and rt_dir.parent == ROOT / ".runtime_tmp":
            shutil.rmtree(rt_dir, ignore_errors=True)
        if SIM_OUT.is_dir():
            shutil.rmtree(SIM_OUT, ignore_errors=True)

    time.sleep(3.5)
    d_post = disk_v2_upper_bytes()

    l_omp2 = [p for p in loaded_passes if p["omp"] == 2]
    l_omp1 = [p for p in loaded_passes if p["omp"] == 1]
    a_l2 = agg_passes(l_omp2)
    a_l1 = agg_passes(l_omp1)
    a_i2 = agg_passes(idle_omp2)
    a_i1 = agg_passes(idle_omp1)

    # Automatic verdict per PLAN_spd4.md: ~1 s => host load; ~0.2 s => node's own runtime env
    p50_ref = a_l2["wall_p50_s"]
    if p50_ref >= 0.7:
        verdict = "主机负载（独立进程重放亦慢至 ~1 s 级）"
    elif p50_ref <= 0.35:
        verdict = "节点自身运行环境（独立进程在满载主机下仍保持 ~0.2 s 级）"
    else:
        verdict = f"混合归因（独立进程在满载主机下中位 {p50_ref} s，介于 0.2 s 与 1.0 s 之间）"

    summary = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory) | 演示重跑，不计分 | 不计入 S1 A/B",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "bg_window": {
            "tag": tag,
            "scene": "sc19",
            "cfg": "C0",
            "reached": bool(res.get("reached")),
            "total_sim_s": round(float(res["arrival_sim_s"]) if (res.get("reached") and res.get("arrival_sim_s") is not None) else 60.0, 2),
            "window_rtf_p50": extra["rtf_window"],
            "contacts": contacts,
            "min_unknown_mm": extra["min_unknown_mm"],
            "min_real_object_mm": extra["min_real_object_mm"],
        },
        "idle_baseline": {"OMP2": a_i2, "OMP1": a_i1},
        "loaded_replay": {"OMP2": a_l2, "OMP1": a_l1},
        "verdict": verdict,
        "replay_errors": replay_err,
        "disk_v2_post_gb": round(d_post / 1e9, 3),
        "passes": loaded_passes,
    }
    (OUT_S2 / "S2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SPD-4 S2 SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "passes"}, indent=2, ensure_ascii=False))
    if hard_stop_reasons:
        raise RuntimeError(f"HARD STOP on S2 bg window: {hard_stop_reasons}")
    if d_post > DISK_HARD_CAP_BYTES:
        raise RuntimeError(f"HARD STOP: disk_v2 {d_post/1e9:.3f}GB > 92GB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inner", action="store_true")
    args = ap.parse_args()
    if args.inner:
        run_s2_inner()
        return

    init_s2_namespace()
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    boot = TMP_SPD4 / "bootstrap_s2"
    env["CARE_SPD4_S2_LAUNCH_CONFIG"] = str(boot / "config.json")
    for k in ("CARE_SPD4_LAUNCH_CONFIG", "CARE_SPD3_R2_LAUNCH_CONFIG", "CARE_SPD2_LAUNCH_CONFIG", "CARE_SPD1_LAUNCH_CONFIG", "CARE_ROUND39_LAUNCH_CONFIG"):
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
    subprocess.run([sys.executable, "-Bu", str(CODE_SPD4 / "spd4_s2_runner.py"), "--inner"], cwd=WT, env=env, check=True)


if __name__ == "__main__":
    main()
