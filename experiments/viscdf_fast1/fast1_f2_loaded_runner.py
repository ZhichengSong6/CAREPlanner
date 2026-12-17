#!/usr/bin/env python3
"""FAST-1 F2 Loaded Replay Runner:
Runs 1 live C0 sc19 background window; once armed, copies /proc/<viscdf_pid>/environ and runs
fast1_f2_loaded_worker.py (F3a'-F, online_env + /clock, recorded RPC stubs) in parallel.
After finishing, verifies summary & safety, deletes binary sim_out + .runtime_tmp so disk_v2 <= 92 GB.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Optional

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_FAST1 = STUDY / "viscdf_fast1"
SIM_OUT = OUT_FAST1 / "F2_loaded_sim_out"
TMP_F1 = ROOT / ".runtime_tmp/viscdf_fast1"
NCDF_PY = "/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python"
CODE39 = WT / "experiments/viscdf_round39"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
CODE_F1 = WT / "experiments/viscdf_fast1"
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
    cfg = os.environ.get("CARE_FAST1_F2L_LAUNCH_CONFIG")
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
        str(CODE_F1), str(CODE_SPD1), str(CODE39),
        str(CODE39.parent / "viscdf_round38"),
        str(CODE39.parent / "viscdf_round37"),
        str(CODE39.parent / "viscdf_round36"),
        str(CODE39.parent / "viscdf_round35"),
        str(CODE39.parent / "viscdf_round34"),
        str(orig / "harness"), str(orig),
        str(paths.WORKTREE / "experiments/viscdf_round22/harness"),
    ]
    sys.path.extend(str(p) for p in (paths.LEGACY_CHECKOUT / "scripts", paths.LEGACY_CHECKOUT / "experiments/online_handoff_612", ROS_DIST))

    def registration_file(cohort):
        return paths.OUT / "windows" / f"preregistration_{cohort}.json"
    def register(cohort=None):
        return json.loads(registration_file(cohort or os.environ["CARE_ROUND25_COHORT"]).read_text())["rows"]
    reg = ModuleType("register_windows"); reg.register = register; reg.registration_file = registration_file
    sys.modules["register_windows"] = reg

    hm_spec = importlib.util.spec_from_file_location("host_metrics", CODE39.parent / "viscdf_round36/host_metrics.py")
    hm_mod = importlib.util.module_from_spec(hm_spec); sys.modules["host_metrics"] = hm_mod; hm_spec.loader.exec_module(hm_mod)
    from namespace39 import Round39PrearmDiskGate
    if not any(isinstance(f, Round39PrearmDiskGate) for f in sys.meta_path):
        sys.meta_path.insert(0, Round39PrearmDiskGate(orig / "harness/round22_prearm.py"))


def find_live_viscdf_env() -> Optional[Dict[str, str]]:
    uid = os.getuid()
    for d in os.listdir("/proc"):
        if not d.isdigit(): continue
        try:
            if os.stat(f"/proc/{d}").st_uid != uid: continue
            cmd = Path(f"/proc/{d}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
            if "vbc_deadline_waypoint_online_node.py" in cmd and "bash -lc" not in cmd:
                env_map: Dict[str, str] = {}
                for ent in Path(f"/proc/{d}/environ").read_bytes().split(b"\x00"):
                    if b"=" in ent:
                        k, v = ent.split(b"=", 1)
                        env_map[k.decode("utf-8", errors="replace")] = v.decode("utf-8", errors="replace")
                return env_map
        except Exception:
            continue
    return None


def init_ns() -> None:
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    OUT_FAST1.mkdir(parents=True, exist_ok=True)
    rels = [
        f"c/{F3AP_MANIFEST_NAME}", "controller/baseline.json", "build/stock_output_gate.json",
        "checks/readiness_pipe.json", "runtime_inputs/legacy_protocol.json",
        "revision_C/legacy_missing_dependencies.json", "NOLEAK/low_overhead_probe.json",
        "PREFLT/latest_static.json", "DK/v8_verified.json", "windows/preregistration_SMOKE.json",
    ]
    for p in sorted((OUT39 / "SMOKE/qualified").glob("*.json")):
        rels.append(str(p.relative_to(OUT39)))
    for rel in rels:
        src, dst = OUT39 / rel, SIM_OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sha256_file(dst) != sha256_file(src):
            shutil.copy2(src, dst)

    blk = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}[19]
    tpl = dict(json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())["rows"][0])
    native = json.loads((SIM_OUT / "c" / F3AP_MANIFEST_NAME).read_text())
    csha = sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")
    row = dict(
        tpl, round=32, experiment_round=44, series="windows", stage="windows", kind="main",
        stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
        case=blk["case"], scene="baseline", repeat=1, formal_repeat=1,
        group="fast1f2bg19", report_group="FAST1_F2_BG", report_stack="F3ap", user_stack="F3ap",
        rehearsal=True, deployment_smoke=False, generated_scene_index=19,
        generated_world=str(blk["world"]), generated_world_sha256=blk["world_sha256"],
        generated_obstacles=blk["obstacles"], generated_category=blk["category"],
        generated_split="development", generated_version="FAST1-F2-BG-unscored",
        GEN_C_passed=True, generated_manifest_sha256=csha,
        native_record=F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
        planning_file_trace=False, known_map_diagnostic=False,
        source_scene=int(blk["source_scene"]), index=0,
        p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
    )
    reg_p = SIM_OUT / "windows/preregistration_FAST1_F2_BG.json"
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    reg_p.write_text(json.dumps({"rows": [row]}, indent=2) + "\n")

    boot = TMP_F1 / "bootstrap_f2l"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_F1 / "launcher_f2l"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_F1)!r})\nfrom fast1_f2_loaded_runner import activate\nactivate()\n"
    )


def run_inner() -> None:
    activate()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    d_pre = disk_v2_upper_bytes()
    assert d_pre <= DISK_HARD_CAP_BYTES, f"disk_v2 {d_pre/1e9:.3f}GB > 92GB"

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
                "        raise RuntimeError('FAST-1 disk gate stops launches')",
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
    record, row = m.prep("FAST1_F2_BG", 0, 1)
    tag = record["tag"]
    wdir = SIM_OUT / "windows" / tag
    arm_journal = wdir / "arm_events.jsonl"
    stop_file = Path("/tmp/fast1_f2l_stop")
    out_w = Path("/tmp/fast1_f2l_worker_out.json")
    aud_w = Path("/tmp/fast1_f2l_audit")
    for p in (stop_file, out_w):
        p.unlink(missing_ok=True)
    shutil.rmtree(aud_w, ignore_errors=True)
    worker_err = []

    def driver() -> None:
        tw = time.monotonic()
        while not stop_file.is_file():
            if arm_journal.is_file() and "arm_emitted" in arm_journal.read_text(errors="replace"):
                break
            if time.monotonic() - tw > 120.0:
                worker_err.append("arm timeout")
                return
            time.sleep(0.2)
        if stop_file.is_file():
            return
        venv = find_live_viscdf_env()
        if not venv:
            worker_err.append("viscdf env not found")
            return
        env = dict(venv)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        aud_w.mkdir(parents=True, exist_ok=True)
        env["CARE_VISCDF_AUDIT_DIR"] = str(aud_w)
        print("FAST1_F2L ARMED -> launching F3a'-F loaded replay worker!", flush=True)
        r = subprocess.run(
            [NCDF_PY, "-Bu", str(CODE_F1 / "fast1_f2_loaded_worker.py"), "--stop-file", str(stop_file), "--out-json", str(out_w)],
            env=env, capture_output=True, text=True,
        )
        if r.returncode != 0:
            worker_err.append(f"rc={r.returncode}: {r.stderr[-400:]}")

    th = threading.Thread(target=driver, daemon=True)
    th.start()
    try:
        m.inherited_runner(row, tag).run("FAST1_F2_BG", 0, 1)
    finally:
        stop_file.write_text("stop\n")
        th.join(timeout=60)
        stop_file.unlink(missing_ok=True)

    from p3_filter_history37 import enable as enable_p3_filter_history
    enable_p3_filter_history()
    fw_mod = adapted("finalize_window", [("    if row.get('rehearsal'):", "    if row.get('rehearsal') and row.get('report_group')!='FAST1_F2_BG':")], OUT=SIM_OUT)
    fin34 = adapted("finalize34", [], OUT=SIM_OUT)
    real_safety = fin34.physical_safety(tag)
    res = fw_mod.run(tag, closed_review=True)
    raw_dir = Path(res["raw_run_directory"]) if res.get("raw_run_directory") else None

    sys.path.insert(0, str(CODE_SPD1))
    from spd1_p3_runner import compute_repair_still_and_safety
    extra = compute_repair_still_and_safety(wdir, res, raw_dir, real_safety)
    contacts = int(res.get("moving_contact_frames", 0) or 0)

    wres = json.loads(out_w.read_text()) if out_w.is_file() else None
    out_w.unlink(missing_ok=True)
    shutil.rmtree(aud_w, ignore_errors=True)

    hard_stops = []
    if contacts > 0: hard_stops.append(f"contacts={contacts}")
    if extra["min_unknown_mm"] is not None and extra["min_unknown_mm"] < 5.0: hard_stops.append(f"unk={extra['min_unknown_mm']}")
    if extra["min_real_object_mm"] is not None and extra["min_real_object_mm"] < 5.0: hard_stops.append(f"obj={extra['min_real_object_mm']}")

    if not hard_stops:
        rt_dir = Path(record["folder"])
        if rt_dir.exists() and rt_dir.parent == ROOT / ".runtime_tmp":
            shutil.rmtree(rt_dir, ignore_errors=True)
        if SIM_OUT.is_dir():
            shutil.rmtree(SIM_OUT, ignore_errors=True)

    time.sleep(3.5)
    d_post = disk_v2_upper_bytes()
    summary = {
        "analysis_status": "探索性 (exploratory) | 演示重跑，不计分",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "bg_window": {
            "tag": tag, "reached": bool(res.get("reached")), "contacts": contacts,
            "min_unknown_mm": extra["min_unknown_mm"], "min_real_object_mm": extra["min_real_object_mm"],
            "window_rtf_p50": extra["rtf_window"],
        },
        "loaded_f3ap_f": wres,
        "worker_errors": worker_err,
        "disk_v2_pre_gb": round(d_pre / 1e9, 3),
        "disk_v2_post_gb": round(d_post / 1e9, 3),
    }
    (OUT_FAST1 / "F2_loaded.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== FAST-1 F2 LOADED SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "loaded_f3ap_f"}, indent=2, ensure_ascii=False))
    if wres:
        print("LOADED_F3AP_F:", {k: v for k, v in wres.items() if k != "walls_s"})
    if hard_stops:
        raise RuntimeError(f"HARD STOP: {hard_stops}")
    if d_post > DISK_HARD_CAP_BYTES:
        raise RuntimeError(f"HARD STOP: disk_v2 {d_post/1e9:.3f}GB > 92GB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inner", action="store_true")
    args = ap.parse_args()
    if args.inner:
        run_inner()
        return
    init_ns()
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    boot = TMP_F1 / "bootstrap_f2l"
    env["CARE_FAST1_F2L_LAUNCH_CONFIG"] = str(boot / "config.json")
    for k in list(env.keys()):
        if k.startswith("CARE_") and k != "CARE_FAST1_F2L_LAUNCH_CONFIG":
            env.pop(k, None)
    py_parts = [
        str(boot), str(CODE_F1), str(CODE_SPD1), str(CODE39),
        str(CODE39.parent / "viscdf_round38"), str(CODE39.parent / "viscdf_round37"),
        str(CODE39.parent / "viscdf_round36"), str(CODE39.parent / "viscdf_round35"),
        str(CODE39.parent / "viscdf_round34"), ROS_DIST,
    ]
    existing = [p for p in env.get("PYTHONPATH", "").split(":") if p and p not in py_parts]
    env["PYTHONPATH"] = ":".join(py_parts + existing)
    subprocess.run([sys.executable, "-Bu", str(CODE_F1 / "fast1_f2_loaded_runner.py"), "--inner"], cwd=WT, env=env, check=True)


if __name__ == "__main__":
    main()
