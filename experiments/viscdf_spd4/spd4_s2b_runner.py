#!/usr/bin/env python3
"""SPD-4b Runner: Loaded offline replay under 1 extra C0 sc19 window, alternating:
  - Group a (bare): OMP=1, same env as S2 idle baseline, zero ROS, recorded RPC stub.
  - Group b (online_env): copies /proc/<viscdf_pid>/environ verbatim (incl. CARE_SIM_CLOCK_DEADLINES),
    subscribes /clock via rospy.init_node(anonymous=True), recorded RPC stub (zero map RPCs).
    If Group b cannot start, marks it '未做' without failing Group a or consuming self-release budget.
Also runs 1 idle OMP=1 pass to extract exact baseline workload counts (n_fwd / n_iters / n_branches).
Preserves ALL raw logs of this round (S2b TSVs/JSONs, copied environ, wdir viscdf_audit/projector_traces,
decision_audit, common_runner.log, supervisor.log) while cleaning ONLY the 2.2 GB ephemeral catkin build
copy in .runtime_tmp/<tag> so disk_v2 remains safely <= 92 GB.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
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
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_SPD4 = STUDY / "viscdf_spd4"
OUT_S2B = OUT_SPD4 / "S2b"
SIM_OUT = OUT_S2B / "sim_out"
LOGS_DIR = OUT_S2B / "raw_logs"
TMP_SPD4 = ROOT / ".runtime_tmp/viscdf_spd4"
SAMPLER_BIN = TMP_SPD4 / "spd4_proc_sampler"
NCDF_PY = "/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python"
CODE39 = WT / "experiments/viscdf_round39"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
CODE_SPD4 = WT / "experiments/viscdf_spd4"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
F3AP_MANIFEST_NAME = "native_F3ap_scope2.json"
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
    config = os.environ.get("CARE_SPD4_S2B_LAUNCH_CONFIG")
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


def find_live_viscdf_pid_and_env() -> tuple[Optional[int], Optional[Dict[str, str]]]:
    my_uid = os.getuid()
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        pid = int(d)
        try:
            if os.stat(f"/proc/{pid}").st_uid != my_uid:
                continue
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
            if "vbc_deadline_waypoint_online_node.py" in cmd and "bash -lc" not in cmd:
                raw_env = Path(f"/proc/{pid}/environ").read_bytes()
                env_map: Dict[str, str] = {}
                for entry in raw_env.split(b"\x00"):
                    if b"=" in entry:
                        k, v = entry.split(b"=", 1)
                        env_map[k.decode("utf-8", errors="replace")] = v.decode("utf-8", errors="replace")
                return pid, env_map
        except Exception:
            continue
    return None, None


def run_one_pass(
    pass_id: str,
    mode: str,
    slc: str,
    stop_file: Optional[Path],
    online_env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run one standalone replay pass, saving ALL raw TSV & worker JSON logs under LOGS_DIR."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ready_p = LOGS_DIR / f"{pass_id}_ready.json"
    go_p = LOGS_DIR / f"{pass_id}_go"
    out_p = LOGS_DIR / f"{pass_id}_out.json"
    tsv_p = LOGS_DIR / f"{pass_id}_sched.tsv"
    err_p = LOGS_DIR / f"{pass_id}_stderr.log"
    for p in (ready_p, go_p, out_p, tsv_p, err_p):
        p.unlink(missing_ok=True)

    if mode == "bare":
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = "1"
        for k in list(env.keys()):
            if k.startswith("ROS_") or k.startswith("CARE_SPD4_") or k == "CARE_SIM_CLOCK_DEADLINES":
                env.pop(k, None)
    else:
        assert online_env is not None
        env = dict(online_env)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        # Redirect audit output dir ONLY so Group b does not collide with live bg window's viscdf_audit/
        if "CARE_VISCDF_AUDIT_DIR" in env:
            b_aud = LOGS_DIR / f"b_audit_{pass_id}"
            b_aud.mkdir(parents=True, exist_ok=True)
            env["CARE_VISCDF_AUDIT_DIR"] = str(b_aud)

    cmd = [
        NCDF_PY, "-Bu", str(CODE_SPD4 / "spd4_s2b_worker.py"),
        "--mode", mode,
        "--slice", slc,
        "--ready-file", str(ready_p),
        "--go-file", str(go_p),
        "--out-json", str(out_p),
    ]
    if stop_file is not None:
        cmd.extend(["--stop-file", str(stop_file)])

    with err_p.open("w") as ef:
        proc = subprocess.Popen(cmd, env=env, stderr=ef)
        t0 = time.monotonic()
        while not ready_p.is_file():
            if proc.poll() is not None:
                err_txt = err_p.read_text(errors="replace")[-600:]
                raise RuntimeError(f"worker {pass_id} exited rc={proc.returncode}: {err_txt}")
            if time.monotonic() - t0 > 30.0:
                proc.kill()
                raise RuntimeError(f"worker {pass_id} READY timeout")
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
        err_txt = err_p.read_text(errors="replace")[-600:]
        raise RuntimeError(f"worker {pass_id} failed rc={proc.returncode}: {err_txt}")

    wres = json.loads(out_p.read_text())
    sys.path.insert(0, str(CODE_SPD4))
    from spd4_s0_parser import parse_s0_trace
    s0 = parse_s0_trace(tsv_p, None, wres["calls"], wres["queries"], force_main_tid=main_tid)
    return {
        "pass_id": pass_id,
        "mode": mode,
        "slice": slc,
        "omp": wres.get("omp"),
        "torch_threads": wres.get("torch_threads"),
        "sim_clock_deadlines": wres.get("sim_clock_deadlines"),
        "n_calls": wres["n_calls"],
        "calls": wres["calls"],
        "s0": s0,
    }


def agg_group(passes: List[Dict[str, Any]]) -> Dict[str, Any]:
    from spd4_s0_parser import pct
    calls = [c for p in passes for c in p["calls"]]
    pcs = [pc for p in passes for pc in p["s0"]["per_call"]]
    ws = [c["wall_dur_s"] for c in calls]
    n_fwds = [c["n_fwd"] for c in calls]
    n_iters = [c["n_iters"] for c in calls]
    n_brs = [c["n_branches"] for c in calls]
    pruned = sum(1 for c in calls if c.get("pruned"))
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
        "n_fwd_med": round(float(statistics.median(n_fwds)), 1) if n_fwds else None,
        "n_iters_med": round(float(statistics.median(n_iters)), 1) if n_iters else None,
        "n_branches_med": round(float(statistics.median(n_brs)), 1) if n_brs else None,
        "pruned_count": pruned,
        "fwd_p50_ms": round(pct(fwd_p50s, 50), 2) if fwd_p50s else None,
        "fwd_max_ms": round(max(fwd_maxs), 2) if fwd_maxs else None,
        "procs_running_in_mean": round(float(np.mean(pr_vals)), 2) if pr_vals else None,
        "coverage_pct": round(100.0 * sum(1 for pc in pcs if pc["covered"]) / max(1, len(pcs)), 1),
        "sum_err_max_pct": round(max((pc["sum_err_pct"] for pc in pcs), default=0.0), 2),
        "sampler_cores_max": round(max((p["s0"]["sampler_cores"] for p in passes), default=0.0), 4),
    }


def init_s2b_namespace() -> None:
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    OUT_S2B.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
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
        group="spd4s2bbg19", report_group="SPD4_S2B_BG", report_stack="F3ap", user_stack="F3ap",
        rehearsal=True, deployment_smoke=False, generated_scene_index=19,
        generated_world=str(blk["world"]), generated_world_sha256=blk["world_sha256"],
        generated_obstacles=blk["obstacles"], generated_category=blk["category"],
        generated_split="development", generated_version="SPD4b-BG-unscored",
        GEN_C_passed=True, generated_manifest_sha256=checks_sha,
        native_record=F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
        planning_file_trace=False, known_map_diagnostic=False,
        source_scene=int(blk["source_scene"]), index=0,
        p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
    )
    reg_p = SIM_OUT / "windows/preregistration_SPD4_S2B_BG.json"
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    reg_p.write_text(json.dumps({"rows": [row]}, indent=2) + "\n")

    boot = TMP_SPD4 / "bootstrap_s2b"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_SPD4 / "launcher_s2b"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_SPD4)!r})\nfrom spd4_s2b_runner import activate\nactivate()\n",
        encoding="utf-8",
    )


def run_s2b_inner() -> None:
    activate()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    d_pre = disk_v2_upper_bytes()
    assert d_pre <= DISK_HARD_CAP_BYTES, f"disk_v2 {d_pre/1e9:.3f}GB > 92GB"
    print(f"SPD4b start disk_v2={d_pre/1e9:.3f}GB", flush=True)

    # Step 0: Idle workload-count pass (OMP=1, 28 calls, ~4 s) to get exact idle n_fwd/n_iters/n_branches
    idle_pass = run_one_pass("idle_bare_omp1", "bare", "all", None)
    idle_agg = agg_group([idle_pass])
    print(
        f"SPD4b_IDLE bare OMP=1 wall={idle_agg['wall_p50_s']}/{idle_agg['wall_p95_s']}s "
        f"wk(fwd/iter/br)={idle_agg['n_fwd_med']}/{idle_agg['n_iters_med']}/{idle_agg['n_branches_med']}",
        flush=True,
    )

    # Step 1: Launch 1 extra C0 sc19 background window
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
                "        raise RuntimeError('SPD-4b disk gate stops launches')",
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
    record, row = m.prep("SPD4_S2B_BG", 0, 1)
    tag = record["tag"]
    wdir = SIM_OUT / "windows" / tag
    arm_journal = wdir / "arm_events.jsonl"
    stop_file = Path("/tmp/spd4b_stop_replay")
    stop_file.unlink(missing_ok=True)

    passes_a: List[Dict[str, Any]] = []
    passes_b: List[Dict[str, Any]] = []
    b_skip_reason: List[str] = []
    a_errors: List[str] = []
    copied_env_meta: Dict[str, Any] = {}

    def replay_driver() -> None:
        t_w = time.monotonic()
        while not stop_file.is_file():
            if arm_journal.is_file() and "arm_emitted" in arm_journal.read_text(errors="replace"):
                break
            if time.monotonic() - t_w > 120.0:
                a_errors.append("Timed out waiting for live sc19 arm_emitted")
                return
            time.sleep(0.2)
        if stop_file.is_file():
            return

        # Snapshot live online VisCDF node /proc/<pid>/environ once armed
        vpid, venv = find_live_viscdf_pid_and_env()
        if vpid is not None and venv is not None:
            copied_env_meta["viscdf_pid"] = vpid
            copied_env_meta["n_vars"] = len(venv)
            copied_env_meta["CARE_SIM_CLOCK_DEADLINES"] = venv.get("CARE_SIM_CLOCK_DEADLINES")
            copied_env_meta["OMP_NUM_THREADS"] = venv.get("OMP_NUM_THREADS")
            copied_env_meta["CARE_VISCDF_AUDIT_LOG"] = venv.get("CARE_VISCDF_AUDIT_LOG")
            copied_env_meta["ROS_MASTER_URI"] = venv.get("ROS_MASTER_URI")
            (LOGS_DIR / "live_viscdf_environ.json").write_text(json.dumps(venv, indent=2, sort_keys=True) + "\n")
        else:
            b_skip_reason.append("Could not locate live vbc_deadline_waypoint_online_node.py /proc/<pid>/environ")

        print(f"SPD4b live sc19 ARMED (viscdf_pid={vpid}) -> alternating a(bare OMP=1) and b(online_env)!", flush=True)
        # Alternate a and b across 14-call slices (even/odd cover all 28 D1 calls)
        seq = [
            ("bare", "even"), ("online_env", "even"),
            ("bare", "odd"),  ("online_env", "odd"),
            ("bare", "even"), ("online_env", "even"),
            ("bare", "odd"),  ("online_env", "odd"),
        ]
        b_disabled = (venv is None)
        for pi, (mode, slc) in enumerate(seq):
            if stop_file.is_file():
                break
            if mode == "online_env" and b_disabled:
                continue
            try:
                res = run_one_pass(f"p{pi}_{mode}_{slc}", mode, slc, stop_file, online_env=venv)
                if res["n_calls"] > 0:
                    if mode == "bare":
                        passes_a.append(res)
                    else:
                        passes_b.append(res)
                    ag = agg_group([res])
                    print(
                        f"SPD4b_PASS #{pi} {mode} {slc} calls={res['n_calls']} "
                        f"p50/p95={ag['wall_p50_s']}/{ag['wall_p95_s']}s "
                        f"r/w/b={ag['main_run_med_s']}/{ag['main_wait_med_s']}/{ag['main_blocked_med_s']}s "
                        f"wk={ag['n_fwd_med']}/{ag['n_iters_med']}/{ag['n_branches_med']} pr={ag['procs_running_in_mean']}",
                        flush=True,
                    )
            except Exception as e:
                if mode == "online_env":
                    b_skip_reason.append(str(e)[:280])
                    b_disabled = True
                    print(f"SPD4b Group b failed (continuing Group a only): {e}", flush=True)
                else:
                    a_errors.append(f"pass {pi}: {e}")
                    print(f"SPD4b Group a error: {e}", flush=True)
                    break

    th = threading.Thread(target=replay_driver, daemon=True)
    th.start()
    try:
        m.inherited_runner(row, tag).run("SPD4_S2B_BG", 0, 1)
    finally:
        stop_file.write_text("stop\n")
        th.join(timeout=60)
        stop_file.unlink(missing_ok=True)

    # Finalize background window to verify G4 safety
    from p3_filter_history37 import enable as enable_p3_filter_history
    enable_p3_filter_history()
    fw_mod = adapted(
        "finalize_window",
        [("    if row.get('rehearsal'):", "    if row.get('rehearsal') and row.get('report_group')!='SPD4_S2B_BG':")],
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

    # Copy runtime text logs from .runtime_tmp/<tag> into LOGS_DIR/bg_logs/ before freeing the 2.2 GB catkin build copy
    bg_logs = LOGS_DIR / "bg_logs"
    bg_logs.mkdir(parents=True, exist_ok=True)
    rt_dir = Path(record["folder"])
    if rt_dir.exists():
        for lf in list(rt_dir.glob("*.log")) + list(rt_dir.rglob("common_runner.log")) + list(rt_dir.rglob("*.log")):
            if lf.is_file() and lf.stat().st_size < 50_000_000:
                dst = bg_logs / lf.name
                if not dst.exists():
                    shutil.copy2(lf, dst)

    hard_stop_reasons = []
    if contacts > 0:
        hard_stop_reasons.append(f"contact_frames={contacts}")
    if extra["min_unknown_mm"] is not None and extra["min_unknown_mm"] < 5.0:
        hard_stop_reasons.append(f"min_unknown_mm={extra['min_unknown_mm']}<5.0")
    if extra["min_real_object_mm"] is not None and extra["min_real_object_mm"] < 5.0:
        hard_stop_reasons.append(f"min_real_object_mm={extra['min_real_object_mm']}<5.0")

    # Preserve ALL logs in SIM_OUT/windows/<tag> + decision_audit + LOGS_DIR; remove ONLY ephemeral 2.2 GB .runtime_tmp/<tag>
    # (catkin build copy + raw rosbag) so disk_v2 stays safely <= 92 GB!
    if not hard_stop_reasons and rt_dir.exists() and rt_dir.parent == ROOT / ".runtime_tmp":
        shutil.rmtree(rt_dir, ignore_errors=True)

    time.sleep(3.5)
    d_post = disk_v2_upper_bytes()

    # D1 online forward counts from viscdf_spd2/D1/c642*/calls_w2.json
    d1_fwds: List[int] = []
    for f in sorted(glob.glob(str(STUDY / "viscdf_spd2/D1/c642*/calls_w2.json"))):
        d = json.loads(Path(f).read_text())
        for c in (d.get("calls", d) if isinstance(d, dict) else d):
            if "n_queries" in c:
                d1_fwds.append(int(c["n_queries"]))

    # Also compute live bg window's own online n_fwd from preserved wdir/viscdf_audit/queries_*.jsonl!
    sys.path.insert(0, str(WT / "experiments/viscdf_wait2"))
    import wait2_x0_x1_x4 as w2
    bg_w2 = w2.analyze_window({"tag": tag, "arm": "F3ap", "scene": 19, "repeat": 1, "reached": bool(res.get("reached")), "_override_src": ("dir", wdir)})
    bg_calls = bg_w2["calls"]
    bg_q_med = round(float(statistics.median(c["n_queries"] for c in bg_calls)), 1) if bg_calls else None
    bg_wall_p50 = round(w2.pct([c["wall_dur_s"] for c in bg_calls], 50), 3) if bg_calls else None

    agg_a = agg_group(passes_a) if passes_a else None
    agg_b = agg_group(passes_b) if passes_b else None

    # Pre-registered verdict per PLAN_spd4b.md
    if agg_a is None:
        verdict = "失败（a 组未完成）"
    else:
        pa = agg_a["wall_p50_s"]
        pb = agg_b["wall_p50_s"] if agg_b is not None else None
        if pa >= 0.6:
            verdict = "主机负载"
        elif pa <= 0.3 and pb is not None and pb >= 0.6:
            verdict = "节点自身"
        elif pa <= 0.3 and pb is not None and pb <= 0.3:
            verdict = "未解决"
        else:
            verdict = "不确定"

    summary = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory) | 演示重跑，不计分",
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
            "bg_n_calls": len(bg_calls),
            "bg_call_wall_p50_s": bg_wall_p50,
            "bg_call_n_queries_med": bg_q_med,
        },
        "idle_bare_omp1": idle_agg,
        "group_a_bare": agg_a,
        "group_b_online_env": agg_b,
        "group_b_skip_reason": b_skip_reason,
        "group_a_errors": a_errors,
        "copied_env_meta": copied_env_meta,
        "d1_online_n_queries_med": round(float(statistics.median(d1_fwds)), 1) if d1_fwds else None,
        "d1_online_n_calls": len(d1_fwds),
        "verdict": verdict,
        "disk_v2_pre_gb": round(d_pre / 1e9, 3),
        "disk_v2_post_gb": round(d_post / 1e9, 3),
    }
    (OUT_S2B / "S2b_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SPD-4b SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if hard_stop_reasons:
        raise RuntimeError(f"HARD STOP on SPD-4b bg window: {hard_stop_reasons}")
    if d_post > DISK_HARD_CAP_BYTES:
        raise RuntimeError(f"HARD STOP: disk_v2 {d_post/1e9:.3f}GB > 92GB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inner", action="store_true")
    args = ap.parse_args()
    if args.inner:
        run_s2b_inner()
        return

    init_s2b_namespace()
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    boot = TMP_SPD4 / "bootstrap_s2b"
    env["CARE_SPD4_S2B_LAUNCH_CONFIG"] = str(boot / "config.json")
    for k in ("CARE_SPD4_S2_LAUNCH_CONFIG", "CARE_SPD4_LAUNCH_CONFIG", "CARE_SPD3_R2_LAUNCH_CONFIG", "CARE_SPD2_LAUNCH_CONFIG", "CARE_SPD1_LAUNCH_CONFIG", "CARE_ROUND39_LAUNCH_CONFIG"):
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
    subprocess.run([sys.executable, "-Bu", str(CODE_SPD4 / "spd4_s2b_runner.py"), "--inner"], cwd=WT, env=env, check=True)


if __name__ == "__main__":
    main()
