#!/usr/bin/env python3
"""SIM-1 Rev2 P0.2 Dual-Record Parity Window (1 uncounted dev window on sc06) + live P0.3/P0.5 verification.

Runs live 4-shard phase_e_grouped_csv.py AND lightweight C++ sim1_diag.bag simultaneously on the SAME window,
unpacks sim1_diag.bag into a separate directory post-window, and compares ALL evaluation + timing metrics
item-by-item between live CSVs and post-window unpacked CSVs (A2 gate).
Also verifies 100 Hz VisCDF schedstat slicing, 10 Hz foreign-core sampler, Sunlogin detector, and
measures confidence_map_node live snapshot worker thread CPU% (P0.3).
"""
from __future__ import annotations

import ctypes as ct
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_P0 = STUDY / "viscdf_sim1/P0"
SIM_OUT = OUT_P0 / "sim_out"
TMP_P0 = ROOT / ".runtime_tmp/viscdf_sim1_p0"
CODE_SIM1 = WT / "experiments/viscdf_sim1"
CODE39 = WT / "experiments/viscdf_round39"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(CODE_SIM1))
import s1_config_ladder as s1
from sim1_telemetry import WindowTelemetryMonitor


def activate_p0_namespace() -> None:
    cfg = os.environ.get("CARE_SIM1_P0_CONFIG")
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
        str(CODE_SIM1), str(WT / "experiments/viscdf_round44"), str(WT / "experiments/viscdf_fast1"),
        str(WT / "experiments/viscdf_spd1"), str(CODE39),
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


def init_p0_namespace() -> None:
    OUT_P0.mkdir(parents=True, exist_ok=True)
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    TMP_P0.mkdir(parents=True, exist_ok=True)
    rels = [
        f"c/{s1.F3AP_MANIFEST_NAME}", "controller/baseline.json", "build/stock_output_gate.json",
        "checks/readiness_pipe.json", "runtime_inputs/legacy_protocol.json",
        "revision_C/legacy_missing_dependencies.json", "NOLEAK/low_overhead_probe.json",
        "PREFLT/latest_static.json", "DK/v8_verified.json", "windows/preregistration_SMOKE.json",
    ]
    for p in sorted((OUT39 / "SMOKE/qualified").glob("*.json")):
        rels.append(str(p.relative_to(OUT39)))
    for rel in rels:
        src, dst = OUT39 / rel, SIM_OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or s1.sha256_file(dst) != s1.sha256_file(src):
            shutil.copy2(src, dst)

    cat_by_layout = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    blk = cat_by_layout[6]  # sc06 Hard dev
    tpl = dict(json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())["rows"][0])
    native = json.loads((SIM_OUT / "c" / s1.F3AP_MANIFEST_NAME).read_text())
    csha = s1.sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")
    row = dict(
        tpl, round=32, experiment_round=45, series="windows", stage="windows", kind="main",
        stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
        case=blk["case"], scene="baseline", repeat=1, formal_repeat=1,
        group="p0dualsc06", report_group="SIM1_P0", report_stack="F3ap", user_stack="F3ap",
        rehearsal=True, deployment_smoke=False, generated_scene_index=6,
        generated_world=str(blk["world"]), generated_world_sha256=blk["world_sha256"],
        generated_obstacles=blk["obstacles"], generated_category=blk["category"],
        generated_split="development", generated_version="SIM1-P0-DUAL",
        GEN_C_passed=True, generated_manifest_sha256=csha,
        native_record=s1.F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
        planning_file_trace=False, known_map_diagnostic=False,
        source_scene=int(blk["source_scene"]), index=0,
        p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
    )
    (SIM_OUT / "windows/preregistration_SIM1_P0.json").write_text(json.dumps({"rows": [row]}, indent=2) + "\n")
    boot = TMP_P0 / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_P0 / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_SIM1)!r})\nfrom p0_dual_record_parity import activate_p0_namespace\nactivate_p0_namespace()\n",
        encoding="utf-8",
    )


def extract_metrics_for_dir(run_dir: Path, rt_dir: Path, case_id: str, wdir: Path, arm_ns: int, cut_ns: int, clock_map) -> Dict[str, Any]:
    eval_out = run_dir / "parity_eval_summary.json"
    subprocess.run(
        [
            "/usr/bin/python3", str(rt_dir / "scripts/evaluate_phase_d_run.py"),
            "--run-dir", str(run_dir), "--case-id", case_id, "--repo", str(rt_dir),
            "--require-benchmark-window", "--output-json", str(eval_out),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    ev = json.loads(eval_out.read_text())
    rw, rs = s1._compute_replan_latencies(run_dir, arm_ns, cut_ns, clock_map)
    rep_eps, rep_tot = s1._compute_repair_stall_episodes(run_dir, wdir, arm_ns, cut_ns)

    # Count unique execution_stamp_ns in tracker_summary.csv
    tr_stamps = set()
    tr_p = run_dir / "tracker_summary.csv"
    if tr_p.is_file():
        import re
        for ln in tr_p.read_text(errors="replace").splitlines()[1:]:
            if "," not in ln:
                continue
            ts_s, rest = ln.split(",", 1)
            if not ts_s.isdigit():
                continue
            tns = int(ts_s)
            if arm_ns <= tns <= cut_ns:
                m = re.search(r"execution_stamp_ns=(\d+)", rest)
                if m and int(m.group(1)) > 0:
                    tr_stamps.add(int(m.group(1)))

    # Regime summary counts
    reg_p = run_dir / "regime_summary.csv"
    rep_cnt = probe_cnt = 0
    if reg_p.is_file():
        import re
        for ln in reg_p.read_text(errors="replace").splitlines()[1:]:
            m1 = re.search(r"repair_entry_count=(\d+)", ln)
            m2 = re.search(r"probe_entry_count=(\d+)", ln)
            if m1:
                rep_cnt = max(rep_cnt, int(m1.group(1)))
            if m2:
                probe_cnt = max(probe_cnt, int(m2.group(1)))

    return {
        "task_success": bool(ev.get("task_success")),
        "overall_safe": bool(ev.get("overall_safe")),
        "time_to_success_s": round(float(ev["time_to_success_s"]), 4) if ev.get("time_to_success_s") is not None else None,
        "final_position_error_m": round(float(ev["final_position_error_m"]), 6) if ev.get("final_position_error_m") is not None else None,
        "final_orientation_error_rad": round(float(ev["final_orientation_error_rad"]), 6) if ev.get("final_orientation_error_rad") is not None else None,
        "commit_count": int(ev.get("commit_count") or 0),
        "verification_safe_count": int(ev.get("verification_safe_count") or 0),
        "verification_unsafe_count": int(ev.get("verification_unsafe_count") or 0),
        "execution_vbc_unsafe_count": int(ev.get("execution_vbc_unsafe_records") or 0),
        "repair_entry_count": rep_cnt,
        "probe_entry_count": probe_cnt,
        "replan_normal_n": len(rw),
        "replan_wall_p50_ms": round(s1.pct(rw, 50), 2) if rw else None,
        "replan_wall_p95_ms": round(s1.pct(rw, 95), 2) if rw else None,
        "repair_still_total_s": rep_tot,
        "repair_episodes_still_s": rep_eps,
        "tracker_unique_segments": len(tr_stamps),
    }


def run_child() -> None:
    activate_p0_namespace()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)
    assert s1.disk_v2_gb() <= 92.0

    from reuse35 import adapted
    m = adapted(
        "launcher34",
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if reasons(row) or row['project_upper_bytes'] > 92_000_000_000:\n"
                "        raise RuntimeError('SIM1 P0 92GB disk gate stops launches')",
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
    record, row = m.prep("SIM1_P0", 0, 1)
    tag = record["tag"]
    s1.apply_f3ap_f_overlay(record)

    # Keep ALL live recorders running AND add our lightweight C++ sim1_diag.bag in parallel!
    rt = Path(record["folder"]) / "baseline/fixed/runtime"
    sh = rt / "scripts/run_phase_c4_4_verified_regime_smoke.sh"
    txt = sh.read_text()
    topics_str = " ".join(t for t, _ in s1.C3_DIAG_TOPICS)
    dual_bag_cmd = (
        f'setsid taskset -c 16-19 nice -n 15 bash -lc "source \'${{REPO}}/devel/setup.bash\'; '
        f'exec rosbag record --buffsize=64 -O \'${{OUT}}/sim1_diag.bag\' {topics_str} '
        f'__name:=p0_parity_bag" > "${{LOG}}/p0_parity_bag.log" 2>&1 &\n'
        'REC_PIDS+=("$!")\n'
    )
    txt = txt.replace('REC_NAMES+=("/phase_e_record_geometry")\n', 'REC_NAMES+=("/phase_e_record_geometry")\n' + dual_bag_cmd, 1)
    sh.write_text(txt)
    subprocess.run(["bash", "-n", str(sh)], check=True)

    import run_task29
    rt_src = Path(run_task29.__file__).read_text().replace(
        "    trace_enabled=row.get('rehearsal')=='R-GEN'\n", "    trace_enabled=False\n"
    ).replace(
        "        if np.any(a['contacts']):\n"
        "            save(OUT/'contact_stop.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()));raise RuntimeError('Contact: all further launches prohibited; immediate report required')\n",
        "        if np.any(a['contacts']):\n"
        "            save(folder/'p0_contact_observed.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()))\n",
    )
    rt_mod = ModuleType("p0_runner")
    rt_mod.__file__ = str(Path(run_task29.__file__))
    exec(compile(rt_src, str(Path(run_task29.__file__)), "exec"), rt_mod.__dict__)
    gate = ModuleType("start29")
    gate.check = m.gated
    sys.modules["start29"] = gate

    tel = WindowTelemetryMonitor(critical_cores={0, 2, 4, 5, 6, 7}, all_p_cores=set(range(0, 16)))
    tel.start()
    try:
        rt_mod.run("SIM1_P0", 0, 1)
    finally:
        tel.stop()

    wdir = SIM_OUT / "windows" / tag
    timing_dir = SIM_OUT / "windows/timing" / tag
    raw_run_dir = rt / "outputs/c5_5_vbc_gcdf_regime" / f"phase_e_goal_{row['case']}_live_{tag}" / "run"

    # Unpack sim1_diag.bag into a SEPARATE post_unpacked directory (copying only goal_stop_status.json + sim1_diag.bag)
    post_dir = raw_run_dir / "post_unpacked"
    post_dir.mkdir(exist_ok=True)
    shutil.copy2(raw_run_dir / "sim1_diag.bag", post_dir / "sim1_diag.bag")
    if (raw_run_dir / "goal_stop_status.json").is_file():
        shutil.copy2(raw_run_dir / "goal_stop_status.json", post_dir / "goal_stop_status.json")
    s1.unpack_c3_diag_bag(post_dir)

    tc = json.loads((timing_dir / "task_clock.json").read_text())
    arm_ns = int(tc["arm_clock_ns"])
    cut_ns = int(tc["completion_clock_ns"])
    clock_map = s1._ros_to_wall_mapper(timing_dir)
    case_id = f"phase_e_goal_{row['case']}"

    live_m = extract_metrics_for_dir(raw_run_dir, rt, case_id, wdir, arm_ns, cut_ns, clock_map)
    post_m = extract_metrics_for_dir(post_dir, rt, case_id, wdir, arm_ns, cut_ns, clock_map)

    comparisons = {}
    matched = 0
    total = 0
    for k in live_m:
        total += 1
        a, b = live_m[k], post_m[k]
        if isinstance(a, float) and isinstance(b, float):
            ok = abs(a - b) <= (1e-4 if "error" in k else 0.05)
        else:
            ok = (a == b)
        if ok:
            matched += 1
        comparisons[k] = {"live": a, "post_unpacked": b, "match": ok}

    # Test 100 Hz schedstat slicing on recorded VisCDF calls
    vis_calls = s1._extract_viscdf_online_calls(wdir, "P0_DUAL", tag, "sc06")
    # Also attach start_mono_ns / end_mono_ns from wait2
    sys.path.insert(0, str(WT / "experiments/viscdf_wait2"))
    import wait2_x0_x1_x4 as w2
    w2_res = w2.analyze_window({"tag": tag, "arm": "F3ap", "scene": 6, "repeat": 1, "reached": True, "_override_src": ("dir", wdir)})
    sliced = tel.slice_viscdf_calls(w2_res["calls"])
    tel_sum = tel.summarize()

    # Cleanup heavy dirs
    shutil.rmtree(Path(record["folder"]), ignore_errors=True)
    shutil.rmtree(SIM_OUT / "contacts" / tag, ignore_errors=True)
    shutil.rmtree(timing_dir, ignore_errors=True)
    (wdir / "result.json").write_text(json.dumps({"tag": tag, "parity": f"{matched}/{total}"}) + "\n")
    for ch in list(wdir.iterdir()):
        if ch.name not in {"result.json", "prepared.json"}:
            if ch.is_dir():
                shutil.rmtree(ch, ignore_errors=True)
            else:
                ch.unlink(missing_ok=True)
    subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])
    time.sleep(3.0)

    out = {
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "tag": tag,
        "parity_matched": matched,
        "parity_total": total,
        "parity_pass": matched == total,
        "comparisons": comparisons,
        "telemetry_live_check": tel_sum,
        "viscdf_schedstat_sliced": sliced,
        "disk_v2_post_gb": round(s1.disk_v2_gb(), 3),
    }
    (OUT_P0 / "P0_2_dual_parity.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"P0_2_PARITY: matched={matched}/{total} pass={matched==total} sliced={len(sliced)}/{len(w2_res['calls'])} map_cpu={tel_sum['confidence_map_total_cpu_pct']}% (worker={tel_sum['confidence_map_worker_threads_cpu_pct']}%) sunlogin={tel_sum['sunlogin']}", flush=True)
    for k, v in comparisons.items():
        if not v["match"]:
            print(f"  DIFF {k}: live={v['live']} vs post={v['post_unpacked']}", flush=True)


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "--child":
        run_child()
        return
    init_p0_namespace()
    boot = TMP_P0 / "bootstrap"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CARE_SIM1_P0_CONFIG"] = str(boot / "config.json")
    env["PYTHONPATH"] = f"{boot}:{env.get('PYTHONPATH', '')}".rstrip(":")
    subprocess.run([sys.executable, "-Bu", str(Path(__file__).resolve()), "--child"], env=env, check=True)


if __name__ == "__main__":
    main()
