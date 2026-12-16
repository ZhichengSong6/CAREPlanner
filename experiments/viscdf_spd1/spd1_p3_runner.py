#!/usr/bin/env python3
"""SPD-1 P3: 12-window un-scored dev online verification (演示重跑，不计分).

Runs 3 high-REPAIR dev scenes (sc06, sc19, sc39-B1) x 2 configs (F3a' current vs F3a'-S-cpu) x 2 reps = 12 windows,
interleaved per (scene, rep) block. Strictly read-only on frozen F3a' (22cdd037...) and Round 39 records.
Never touches test scenes (enforced by dev-split seal check).

For each window:
  1. Verifies disk <= 92 GB before launch.
  2. Launches exact frozen F3a' build; for F3a'-S-cpu applies ONLY the registered profile
     (OMP/MKL/OPENBLAS/TORCH=1 + taskset -c 12,14) to the ephemeral per-window wrapper.
  3. Extracts ALL P3 metrics BEFORE raw cleanup:
     - VisCDF call wall/sim p50/p95/max & call-period RTF (via WAIT-2 exact segmentation)
     - Whole-window RTF (result.json / supervisor_heartbeat.jsonl)
     - REPAIR still time (exact WAIT-1 definition: max|dq|<0.01 rad/s, seg>=0.30s, in REPAIR)
     - Total time (arrival_sim_s or 60.0s), reached
     - Contacts, min UNKNOWN center distance (mm), min real object distance (mm)
  4. Hard-stop check: if contacts > 0 or min_unknown_mm < 5.0 or min_real_obj_mm < 5.0,
     retains full raw data, classifies contact (map_rule_free vs other), writes stop receipt, and HALTS.
  5. Otherwise deletes bulky transient raw files immediately so disk stays strictly <= 92 GB.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_SPD1 = STUDY / "viscdf_spd1"
OUT_P3 = OUT_SPD1 / "P3"
SIM_OUT = OUT_P3 / "sim_out"
TMP_SPD1 = ROOT / ".runtime_tmp/viscdf_spd1"
CODE39 = WT / "experiments/viscdf_round39"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
PROFILE_CPU_ENV = CODE_SPD1 / "profiles/F3ap_S_cpu.env"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"

F3AP_MANIFEST_NAME = "native_F3ap_scope2.json"
F3AP_MANIFEST_SHA = "22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab"
ALLOWED_DEV_LAYOUTS = {6, 19, 1391}
DISK_HARD_CAP_BYTES = 92_000_000_000

# 12 windows: 3 dev scenes x 2 reps x 2 configs (interleaved: rep1 [base, cand], rep2 [cand, base])
P3_PLAN: List[Dict[str, Any]] = []
for _rep, _order in [(1, ("F3ap_cur", "F3ap_S_cpu")), (2, ("F3ap_S_cpu", "F3ap_cur"))]:
    for _layout, _sname in [(6, "sc06"), (19, "sc19"), (1391, "sc39-B1")]:
        for _cfg in _order:
            _idx = len(P3_PLAN)
            _grp = f"spd1{'b' if _cfg == 'F3ap_cur' else 's'}{_layout}r{_rep}"
            P3_PLAN.append({
                "slot": _idx,
                "layout": _layout,
                "scene_name": _sname,
                "config": _cfg,
                "config_label": "F3a'" if _cfg == "F3ap_cur" else "F3a'-S-cpu",
                "repeat": _rep,
                "group": _grp,
            })


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def disk_used_bytes() -> int:
    out = subprocess.check_output(["du", "-sb", str(ROOT)], text=True).split()[0]
    return int(out)


def parse_env_file(p: Path) -> Dict[str, str]:
    d = {}
    for ln in p.read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        k, v = ln.split("=", 1)
        d[k.strip()] = v.strip()
    return d


def activate() -> None:
    config = os.environ.get("CARE_SPD1_LAUNCH_CONFIG")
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
    os.environ["CARE_SPD1_NAMESPACE_ACTIVE"] = "1"
    sys.path[:0] = [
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


def init_spd1_namespace() -> None:
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    TMP_SPD1.mkdir(parents=True, exist_ok=True)
    OUT_P3.mkdir(parents=True, exist_ok=True)

    # Copy read-only frozen reference metadata from OUT39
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
        raise RuntimeError(f"Frozen F3a' manifest mismatch: {actual_sha} != {F3AP_MANIFEST_SHA}")

    # Load verified dev scene catalog (development-only!)
    cat = json.loads(DEV_CATALOG.read_text())
    cat_by_layout = {int(w["layout"]): w for w in cat["windows"]}
    # Use a template row from OUT39 preregistration_SMOKE.json or TEST_R1 (only for boilerplate schema keys, NEVER test scene!)
    reg_smoke = json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())
    template_row = dict(reg_smoke["rows"][0])
    native = json.loads((SIM_OUT / "c" / F3AP_MANIFEST_NAME).read_text())
    checks_sha = sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")

    rows = []
    for spec in P3_PLAN:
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
            experiment_round=41,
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
            report_group="SPD1_DEV",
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
            generated_version="SPD1-dev-demo-unscored",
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
            spd1_config=spec["config"],
            spd1_scene_name=spec["scene_name"],
        )
        rows.append(row)

    reg_p = SIM_OUT / "windows/preregistration_SPD1_DEV.json"
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    reg_p.write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    boot = TMP_SPD1 / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_SPD1 / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_SPD1)!r})\nfrom spd1_p3_runner import activate\nactivate()\n",
        encoding="utf-8",
    )
    print(f"SPD1_NS_READY rows={len(rows)} sim_out={SIM_OUT}", flush=True)


def compute_repair_still_and_safety(
    wdir: Path, res: Dict[str, Any], raw_dir: Path | None, real_safety: Dict[str, Any]
) -> Dict[str, Any]:
    """Compute exact WAIT-1 REPAIR still time, whole-window RTF, and safety min distances."""
    # Whole-window RTF
    rtf_win = res.get("RTF_median")
    if rtf_win is None:
        hb = wdir / "supervisor_heartbeat.jsonl"
        if hb.is_file():
            rows = [json.loads(l) for l in hb.read_text().splitlines() if l.strip()]
            arm_ns = int(res["clock"]["arm_clock_ns"])
            pts = [(int(r["ros_ns"]), int(r["monotonic_ns"])) for r in rows if "ros_ns" in r and "monotonic_ns" in r and int(r["ros_ns"]) >= arm_ns]
            rtfs = []
            for (r0, m0), (r1, m1) in zip(pts[:-1], pts[1:]):
                dm = (m1 - m0) / 1e9
                if dm >= 0.5:
                    rtfs.append(((r1 - r0) / 1e9) / dm)
            if rtfs:
                rtf_win = float(np.median(rtfs))

    # Load regime_summary.csv from raw_dir or native_original.zip
    reg_rows = []
    reg_text = None
    if raw_dir is not None and (raw_dir / "regime_summary.csv").is_file():
        reg_text = (raw_dir / "regime_summary.csv").read_text("utf-8", "replace")
    else:
        nz = wdir / "native_original.zip"
        if nz.is_file():
            with zipfile.ZipFile(nz) as zf:
                cand = [n for n in zf.namelist() if n.endswith("regime_summary.csv")]
                if cand:
                    reg_text = zf.read(cand[0]).decode("utf-8", "replace")
    if reg_text:
        for ln in reg_text.splitlines()[1:]:
            parts = ln.split(",", 1)
            if len(parts) < 2:
                continue
            ts = float(parts[0]) / 1e9
            st = "UNKNOWN"
            for tok in parts[1].split():
                if tok.startswith("state="):
                    st = tok.split("=", 1)[1]
                    break
            reg_rows.append((ts, st))

    # Safety distances from finalize_window (d_min_m = UNKNOWN center) and physical_safety (minimum_m = real object)
    min_unk_mm = float(res["d_min_m"]) * 1000.0 if res.get("d_min_m") is not None else None
    min_obj_mm = float(real_safety["minimum_m"]) * 1000.0 if real_safety.get("minimum_m") is not None else None

    # Compute exact WAIT-1 REPAIR still time from physics.bin (2000 Hz joint velocities) or physical_distances.npz
    repair_still_s = 0.0
    total_still_s = 0.0
    t_s = None
    dq = None
    npz_p = wdir / "physical_distances.npz"
    if npz_p.is_file():
        arr = np.load(npz_p, allow_pickle=True)
        t_key = next((k for k in ("t_ns", "stamp_ns", "ros_ns", "time_ns") if k in arr), None)
        dq_key = next((k for k in ("dq", "joint_vel", "qdot") if k in arr), None)
        if t_key and dq_key:
            t_s = np.asarray(arr[t_key], dtype=np.float64) / 1e9
            dq = np.asarray(arr[dq_key], dtype=np.float64)
    if t_s is None and (wdir / "physics.bin").is_file():
        from physical_clearance import PHYSICS
        phys_arr = np.memmap(wdir / "physics.bin", mode="r", dtype=PHYSICS)
        t_ns = np.repeat(phys_arr["ns"], 2)
        t_ns[::2] -= 1_000_000
        states = phys_arr["states"].reshape(-1, 14)
        t_s = t_ns.astype(np.float64) / 1e9
        dq = states[:, 7:14].astype(np.float64)

    if t_s is not None and dq is not None and len(t_s) > 0 and reg_rows:
        arm_s = int(res["clock"]["arm_clock_ns"]) / 1e9
        arr_s = res.get("arrival_sim_s")
        end_s = (arm_s + float(arr_s)) if (res.get("reached") and arr_s is not None) else (arm_s + 60.0)
        end_s = min(end_s, float(t_s[-1]))
        grid = np.arange(arm_s, end_s, 0.01)
        if grid.size > 0:
            idx = np.clip(np.searchsorted(t_s, grid, side="right") - 1, 0, len(t_s) - 1)
            vmax = np.max(np.abs(dq[idx]), axis=1)
            still = vmax < 0.01
            valid_still = np.zeros_like(still)
            i = 0
            n = len(still)
            while i < n:
                if still[i]:
                    j = i
                    while j < n and still[j]:
                        j += 1
                    if (j - i) >= 30:
                        valid_still[i:j] = True
                    i = j
                else:
                    i += 1
            reg_t = np.array([r[0] for r in reg_rows], dtype=np.float64)
            reg_is_rep = np.array([r[1] == "REPAIR" for r in reg_rows], dtype=bool)
            r_idx = np.clip(np.searchsorted(reg_t, grid, side="right") - 1, 0, len(reg_t) - 1)
            total_still_s = float(np.sum(valid_still)) * 0.01
            repair_still_s = float(np.sum(valid_still & reg_is_rep[r_idx])) * 0.01

    return {
        "rtf_window": round(float(rtf_win), 3) if rtf_win is not None else None,
        "total_still_s": round(total_still_s, 3),
        "repair_still_s": round(repair_still_s, 3),
        "min_unknown_mm": round(min_unk_mm, 2) if min_unk_mm is not None else None,
        "min_real_object_mm": round(min_obj_mm, 2) if min_obj_mm is not None else None,
        "min_real_object_name": real_safety.get("object"),
    }


def apply_cpu_profile_to_ephemeral(record: Dict[str, Any]) -> Dict[str, Any]:
    """Apply ONLY the registered F3a'-S-cpu profile (OMP/MKL/OPENBLAS/TORCH=1 + taskset)
    to the ephemeral per-window copy of run_phase_c4_4_verified_regime_smoke.sh.
    Frozen F3a' tree is NEVER modified.
    """
    prof = parse_env_file(PROFILE_CPU_ENV)
    rt = Path(record["folder"]) / "baseline/fixed/runtime"
    sh = rt / "scripts/run_phase_c4_4_verified_regime_smoke.sh"
    txt = sh.read_text()
    anchor = "exec python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py"
    if txt.count(anchor) != 1:
        raise RuntimeError(f"Expected unique waypoint launch anchor in {sh}, got {txt.count(anchor)}")
    prefix = (
        f"exec env OMP_NUM_THREADS={prof['OMP_NUM_THREADS']} "
        f"MKL_NUM_THREADS={prof['MKL_NUM_THREADS']} "
        f"OPENBLAS_NUM_THREADS={prof['OPENBLAS_NUM_THREADS']} "
        f"TORCH_NUM_THREADS={prof['TORCH_NUM_THREADS']} "
        f"taskset -c {prof['VISCDF_TASKSET_CPUS']} "
        f"python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py"
    )
    sh.write_text(txt.replace(anchor, prefix, 1))
    return {"profile_applied": prof["PROFILE_NAME"], "ephemeral_script": str(sh), "profile_sha256": sha256_file(PROFILE_CPU_ENV)}


def run_single_slot(slot: int) -> None:
    activate()
    spec = P3_PLAN[slot]
    out_metric = OUT_P3 / f"win_{slot:02d}_{spec['scene_name']}_{spec['config']}_r{spec['repeat']}.json"
    if out_metric.is_file():
        print(f"SKIP already done slot={slot}: {out_metric.name}", flush=True)
        return

    # Check if this slot already ran Gazebo (e.g. resuming post-window audit on completed slot 0)
    from register_windows import register
    from run_round11_b import tag_for
    row_reg = register("SPD1_DEV")[slot]
    expected_tag = tag_for(row_reg, 1)
    wdir_existing = SIM_OUT / "windows" / expected_tag
    already_ran = (wdir_existing / "launch_return.json").is_file() and (wdir_existing / "prepared.json").is_file()

    # Disk check before launch (skip for already_ran so post-window audit & cleanup can free its raw files)
    d_pre = disk_used_bytes()
    print(f"SPD1_P3_SLOT slot={slot}/11 {spec['scene_name']} {spec['config_label']} rep={spec['repeat']} disk_pre={d_pre/1e9:.3f}GB already_ran={already_ran}", flush=True)
    if (not already_ran) and d_pre > DISK_HARD_CAP_BYTES:
        raise RuntimeError(f"HARD STOP: disk {d_pre/1e9:.3f} GB > 92.0 GB before slot {slot}")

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
                "        raise RuntimeError('SPD-1 disk gate stops launches')",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=41"),
            (
                "    others=sum(row.get('rehearsal') or row.get('arm_count')==0 for row in original['rows'])",
                "    others=sum(bool(row.get('rehearsal') or row.get('arm_count')==0) for row in original['rows'])",
            ),
            # Allow 12 rehearsal/demo slots in SPD-1 isolated namespace
            ("(mode['rehearsal'] and ledger['nonformal']>=8)", "(mode['rehearsal'] and ledger['nonformal']>=20)"),
            ("ledger['nonformal']>=8", "ledger['nonformal']>=20"),
        ],
        OUT=SIM_OUT,
    )

    profile_receipt = None
    wall_run_s = 0.0
    if already_ran:
        record = json.loads((wdir_existing / "prepared.json").read_text())
        tag = expected_tag
        print(f"SPD1_P3_RESUME_AUDIT slot={slot} tag={tag}", flush=True)
    else:
        m.require_scope()
        record, row = m.prep("SPD1_DEV", slot, 1)
        tag = record["tag"]
        if spec["config"] == "F3ap_S_cpu":
            profile_receipt = apply_cpu_profile_to_ephemeral(record)
        t_launch0 = time.monotonic()
        m.inherited_runner(row, tag).run("SPD1_DEV", slot, 1)
        wall_run_s = time.monotonic() - t_launch0

    wdir = SIM_OUT / "windows" / tag
    # Run exact frozen finalize34 physical_safety + finalize_window.run to produce result.json & safety distances
    import finalize_window
    fin34 = adapted("finalize34", [], OUT=SIM_OUT)
    real_safety = fin34.physical_safety(tag)
    res = finalize_window.run(tag, closed_review=True)
    raw_dir = Path(res["raw_run_directory"]) if res.get("raw_run_directory") else None

    # Extract VisCDF per-call metrics via WAIT-2 exact call segmentation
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

    extra = compute_repair_still_and_safety(wdir, res, raw_dir, real_safety)
    contacts = int(res.get("moving_contact_frames", 0) or 0)
    reached = bool(res.get("reached"))
    total_sim_s = float(res["arrival_sim_s"]) if (reached and res.get("arrival_sim_s") is not None) else 60.0

    # Check hard-stop safety conditions
    hard_stop_reasons = []
    if contacts > 0:
        hard_stop_reasons.append(f"contact_frames={contacts}")
    if extra["min_unknown_mm"] is not None and extra["min_unknown_mm"] < 5.0:
        hard_stop_reasons.append(f"min_unknown_mm={extra['min_unknown_mm']}<5.0")
    if extra["min_real_object_mm"] is not None and extra["min_real_object_mm"] < 5.0:
        hard_stop_reasons.append(f"min_real_object_mm={extra['min_real_object_mm']}<5.0")

    d_peak = disk_used_bytes()

    # Clean bulky raw files ONLY if zero hard-stop events (safety events must retain full raw!)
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

    d_post = disk_used_bytes()
    # Allow disk_v2 monitor (2s scan cycle) to observe post-window cleanup before next slot launches
    time.sleep(4.0)

    rec = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory) | 演示重跑，不计分",
        "slot": slot,
        "tag": tag,
        "layout": spec["layout"],
        "scene_name": spec["scene_name"],
        "config": spec["config"],
        "config_label": spec["config_label"],
        "repeat": spec["repeat"],
        "profile_receipt": profile_receipt,
        "n_calls": len(calls),
        "call_wall_p50_s": round(w2.pct(walls, 50), 3) if walls else 0.0,
        "call_wall_p95_s": round(w2.pct(walls, 95), 3) if walls else 0.0,
        "call_wall_max_s": round(max(walls), 3) if walls else 0.0,
        "call_sim_p50_s": round(w2.pct(sims, 50), 3) if sims else 0.0,
        "call_sim_p95_s": round(w2.pct(sims, 95), 3) if sims else 0.0,
        "call_sim_max_s": round(max(sims), 3) if sims else 0.0,
        "call_rtf_p50": round(w2.pct(rtfs, 50), 3) if rtfs else None,
        "window_rtf_p50": extra["rtf_window"],
        "repair_still_s": extra["repair_still_s"],
        "total_still_s": extra["total_still_s"],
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
    }
    out_metric.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(
        f"SPD1_P3_DONE slot={slot:2d} {spec['scene_name']:7s} {spec['config_label']:10s} r{spec['repeat']} | "
        f"calls={rec['n_calls']} wall={rec['call_wall_p50_s']}/{rec['call_wall_p95_s']}/{rec['call_wall_max_s']}s "
        f"sim={rec['call_sim_p50_s']}/{rec['call_sim_p95_s']}/{rec['call_sim_max_s']}s | "
        f"rtf={rec['call_rtf_p50']}/{rec['window_rtf_p50']} | rep_still={rec['repair_still_s']}s tot={rec['total_sim_s']}s ok={reached} | "
        f"cnt={contacts} unk={rec['min_unknown_mm']}mm obj={rec['min_real_object_mm']}mm | disk={rec['disk_post_gb']}GB",
        flush=True,
    )

    if hard_stop_reasons:
        stop_p = OUT_SPD1 / "HARD_STOP.json"
        stop_p.write_text(json.dumps({"reason": hard_stop_reasons, "window": rec}, indent=2, ensure_ascii=False) + "\n")
        raise RuntimeError(f"HARD STOP TRIGGERED on slot {slot}: {hard_stop_reasons}")
    if d_post > DISK_HARD_CAP_BYTES:
        raise RuntimeError(f"HARD STOP: disk {d_post/1e9:.3f} GB > 92.0 GB after cleanup on slot {slot}")


def run_all(max_slots: int = 12) -> None:
    init_spd1_namespace()
    env = dict(os.environ)
    boot = TMP_SPD1 / "bootstrap"
    env["CARE_SPD1_LAUNCH_CONFIG"] = str(boot / "config.json")
    for old_k in ("CARE_VIS1_LAUNCH_CONFIG", "CARE_ROUND39_LAUNCH_CONFIG", "CARE_ROUND38_LAUNCH_CONFIG", "CARE_ROUND37_LAUNCH_CONFIG", "CARE_ROUND36_LAUNCH_CONFIG"):
        env.pop(old_k, None)
    py_parts = [
        str(boot), str(CODE_SPD1), str(CODE39),
        str(CODE39.parent / "viscdf_round38"),
        str(CODE39.parent / "viscdf_round37"),
        str(CODE39.parent / "viscdf_round36"),
        str(CODE39.parent / "viscdf_round35"),
        str(CODE39.parent / "viscdf_round34"),
        ROS_DIST,
    ]
    existing = [p for p in env.get("PYTHONPATH", "").split(":") if p and p not in py_parts]
    env["PYTHONPATH"] = ":".join(py_parts + existing)

    for slot in range(min(max_slots, len(P3_PLAN))):
        subprocess.run(
            [sys.executable, "-Bu", str(CODE_SPD1 / "spd1_p3_runner.py"), "--slot", str(slot)],
            cwd=WT, env=env, check=True,
        )

    # Aggregate 12-window summary & V3/V4/V5 checks
    recs = [json.loads((OUT_P3 / f"win_{s['slot']:02d}_{s['scene_name']}_{s['config']}_r{s['repeat']}.json").read_text()) for s in P3_PLAN[:max_slots]]
    cand_recs = [r for r in recs if r["config"] == "F3ap_S_cpu"]
    base_recs = [r for r in recs if r["config"] == "F3ap_cur"]

    cand_p95_max = max((r["call_wall_p95_s"] for r in cand_recs), default=0.0)
    cand_rtf_diffs = [abs(r["call_rtf_p50"] - r["window_rtf_p50"]) for r in cand_recs if r["call_rtf_p50"] is not None and r["window_rtf_p50"] is not None]
    max_rtf_diff = max(cand_rtf_diffs) if cand_rtf_diffs else 0.0

    by_scene = {}
    v3_still_all_ok = True
    v5_all_ok = True
    for sname in ("sc06", "sc19", "sc39-B1"):
        b_sc = [r for r in base_recs if r["scene_name"] == sname]
        c_sc = [r for r in cand_recs if r["scene_name"] == sname]
        if not (b_sc and c_sc):
            continue
        b_med = statistics.median(r["repair_still_s"] for r in b_sc)
        c_med = statistics.median(r["repair_still_s"] for r in c_sc)
        red_pct = (100.0 * (b_med - c_med) / b_med) if b_med > 1e-6 else 0.0
        b_ok = sum(1 for r in b_sc if r["reached"])
        c_ok = sum(1 for r in c_sc if r["reached"])
        if red_pct < 50.0:
            v3_still_all_ok = False
        if c_ok < b_ok:
            v5_all_ok = False
        by_scene[sname] = {
            "base_repair_still_med_s": round(b_med, 3),
            "cand_repair_still_med_s": round(c_med, 3),
            "reduction_pct": round(red_pct, 1),
            "base_reached": b_ok,
            "cand_reached": c_ok,
        }

    v3_pass = bool(cand_p95_max <= 1.0 and v3_still_all_ok and max_rtf_diff <= 0.1)
    v4_pass = bool(all(r["contacts"] == 0 and (r["min_unknown_mm"] or 999) >= 5.0 and (r["min_real_object_mm"] or 999) >= 5.0 for r in cand_recs))

    summary = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory) | 演示重跑，不计分",
        "n_windows": len(recs),
        "by_scene": by_scene,
        "cand_max_window_call_wall_p95_s": round(cand_p95_max, 3),
        "cand_max_rtf_abs_diff": round(max_rtf_diff, 3),
        "v3_pass": v3_pass,
        "v4_pass": v4_pass,
        "v5_pass": v5_all_ok,
        "disk_peak_gb": max(r["disk_peak_gb"] for r in recs),
        "disk_final_gb": recs[-1]["disk_post_gb"],
        "windows": recs,
    }
    (OUT_P3 / "P3_12win_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== P3 SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "windows"}, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=None)
    ap.add_argument("--max-slots", type=int, default=12)
    args = ap.parse_args()
    if args.slot is not None:
        run_single_slot(args.slot)
    else:
        run_all(args.max_slots)


if __name__ == "__main__":
    main()
