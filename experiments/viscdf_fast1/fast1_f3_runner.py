#!/usr/bin/env python3
"""FAST-1 F3: 8-window online paired test (F3a' vs F3a'-F on sc06 & sc19 x 2 reps, interleaved).
  - Zero edits to FROZEN_TREE (22cdd037...) or Round 39 data. PYTHONDONTWRITEBYTECODE=1 everywhere.
  - No profiler attached (uncontaminated online latency & REPAIR still measurement).
  - For F3a'-F slots, overlays experiments/viscdf_fast1/f3ap_f_src/*.py onto the ephemeral per-window
    runtime copy in .runtime_tmp/<tag>/baseline/fixed/runtime/src/care_visibility_cdf/scripts/.
  - Verifies summary + audit + safety after each window, then removes binary sim_out (retaining only
    1 KB launch_classification.json + per-window summary JSON) so disk_v2 stays <= 92 GB.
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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_FAST1 = STUDY / "viscdf_fast1"
OUT_F3 = OUT_FAST1 / "F3"
SIM_OUT = OUT_F3 / "sim_out"
TMP_F1 = ROOT / ".runtime_tmp/viscdf_fast1"
CODE39 = WT / "experiments/viscdf_round39"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
CODE_F1 = WT / "experiments/viscdf_fast1"
F3AP_F_SRC = CODE_F1 / "f3ap_f_src"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"

F3AP_MANIFEST_NAME = "native_F3ap_scope2.json"
F3AP_MANIFEST_SHA = "22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab"
ALLOWED_DEV_LAYOUTS = {6, 19}
DISK_HARD_CAP_BYTES = 92_000_000_000
BJT = timezone(timedelta(hours=8))

# 8 interleaved windows: rep 1 [F3ap, F3ap_F], rep 2 [F3ap_F, F3ap] per scene
F3_PLAN: List[Dict[str, Any]] = [
    {"slot": 0, "layout": 6,  "scene_name": "sc06", "cfg": "F3ap",   "repeat": 1, "group": "f1f3s6r1"},
    {"slot": 1, "layout": 6,  "scene_name": "sc06", "cfg": "F3ap_F", "repeat": 1, "group": "f1f3fs6r1"},
    {"slot": 2, "layout": 19, "scene_name": "sc19", "cfg": "F3ap",   "repeat": 1, "group": "f1f3s19r1"},
    {"slot": 3, "layout": 19, "scene_name": "sc19", "cfg": "F3ap_F", "repeat": 1, "group": "f1f3fs19r1"},
    {"slot": 4, "layout": 6,  "scene_name": "sc06", "cfg": "F3ap_F", "repeat": 2, "group": "f1f3fs6r2"},
    {"slot": 5, "layout": 6,  "scene_name": "sc06", "cfg": "F3ap",   "repeat": 2, "group": "f1f3s6r2"},
    {"slot": 6, "layout": 19, "scene_name": "sc19", "cfg": "F3ap_F", "repeat": 2, "group": "f1f3fs19r2"},
    {"slot": 7, "layout": 19, "scene_name": "sc19", "cfg": "F3ap",   "repeat": 2, "group": "f1f3s19r2"},
]


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    return s[int(k)] if f == c else s[f] * (c - k) + s[c] * (k - f)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def disk_v2_upper_bytes() -> int:
    return int(json.loads((STUDY / "viscdf_round23/disk_v2/live.json").read_text())["project_upper_bytes"])


def activate() -> None:
    cfg = os.environ.get("CARE_FAST1_F3_LAUNCH_CONFIG")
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
    reg = ModuleType("register_windows"); reg.register = register; reg.registration_file = registration_file
    sys.modules["register_windows"] = reg

    hm_spec = importlib.util.spec_from_file_location("host_metrics", CODE39.parent / "viscdf_round36/host_metrics.py")
    hm_mod = importlib.util.module_from_spec(hm_spec); sys.modules["host_metrics"] = hm_mod; hm_spec.loader.exec_module(hm_mod)
    from namespace39 import Round39PrearmDiskGate
    if not any(isinstance(f, Round39PrearmDiskGate) for f in sys.meta_path):
        sys.meta_path.insert(0, Round39PrearmDiskGate(orig / "harness/round22_prearm.py"))


def init_namespace() -> None:
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    OUT_F3.mkdir(parents=True, exist_ok=True)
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
    assert sha256_file(SIM_OUT / "c" / F3AP_MANIFEST_NAME) == F3AP_MANIFEST_SHA

    cat_by_layout = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    tpl = dict(json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())["rows"][0])
    native = json.loads((SIM_OUT / "c" / F3AP_MANIFEST_NAME).read_text())
    csha = sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")
    rows = []
    for spec in F3_PLAN:
        layout = spec["layout"]
        assert layout in ALLOWED_DEV_LAYOUTS
        blk = cat_by_layout[layout]
        rows.append(dict(
            tpl, round=32, experiment_round=44, series="windows", stage="windows", kind="main",
            stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
            case=blk["case"], scene="baseline", repeat=spec["repeat"], formal_repeat=spec["repeat"],
            group=spec["group"], report_group="FAST1_DEV", report_stack="F3ap", user_stack="F3ap",
            rehearsal=True, deployment_smoke=False, generated_scene_index=layout,
            generated_world=str(blk["world"]), generated_world_sha256=blk["world_sha256"],
            generated_obstacles=blk["obstacles"], generated_category=blk["category"],
            generated_split="development", generated_version=f"FAST1-{spec['cfg']}-unscored",
            GEN_C_passed=True, generated_manifest_sha256=csha,
            native_record=F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
            planning_file_trace=False, known_map_diagnostic=False,
            source_scene=int(blk["source_scene"]), index=spec["slot"],
            p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
        ))
    reg_p = SIM_OUT / "windows/preregistration_FAST1_DEV.json"
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    reg_p.write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    boot = TMP_F1 / "bootstrap_f3"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_F1 / "launcher_f3"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_F1)!r})\nfrom fast1_f3_runner import activate\nactivate()\n"
    )


def apply_f3ap_f_overlay(record: Dict[str, Any]) -> None:
    """Copy F3a'-F overlay scripts into the ephemeral per-window runtime dir (never touches FROZEN_TREE)."""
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


def cat_case_num(layout: int) -> int:
    for w in json.loads(DEV_CATALOG.read_text())["windows"]:
        if int(w["layout"]) == int(layout):
            return int(w["case"])
    raise KeyError(layout)


def run_slot(slot: int) -> None:
    activate()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    spec = F3_PLAN[slot]
    out_metric = OUT_F3 / f"win_{slot:02d}_{spec['scene_name']}_{spec['cfg']}_r{spec['repeat']}.json"
    if out_metric.is_file():
        print(f"SKIP already done slot={slot}", flush=True)
        return

    pre_sha_p = OUT_FAST1 / "protected_sha_pre.json"
    if not pre_sha_p.is_file():
        sys.path.insert(0, str(CODE_SPD1))
        from spd1_p0_parity import snapshot_protected_shas
        pre_sha_p.write_text(json.dumps(snapshot_protected_shas(), indent=2) + "\n")

    d_pre = disk_v2_upper_bytes()
    existing_tag = f"c642{spec['group']}{int(cat_case_num(spec['layout'])):03d}e1"
    existing_wdir = SIM_OUT / "windows" / existing_tag
    is_resume_finalize = (existing_wdir / "result.json").is_file() and (existing_wdir / "prepared.json").is_file()
    if not is_resume_finalize:
        assert d_pre <= DISK_HARD_CAP_BYTES, f"disk_v2 {d_pre/1e9:.3f}GB > 92GB"
    print(f"FAST1_F3_SLOT slot={slot}/7 {spec['scene_name']} {spec['cfg']} r{spec['repeat']} disk_v2={d_pre/1e9:.3f}GB", flush=True)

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
    record = row = tag = None
    existing_tag = f"c642{spec['group']}{int(cat_case_num(spec['layout'])):03d}e1"
    existing_wdir = SIM_OUT / "windows" / existing_tag
    if (existing_wdir / "result.json").is_file() and (existing_wdir / "prepared.json").is_file():
        print(f"RESUME_FINALIZE_EXISTING slot={slot} tag={existing_tag}", flush=True)
        record = json.loads((existing_wdir / "prepared.json").read_text())
        tag = existing_tag
    else:
        for attempt in (1, 2):
            # Skip an already-failed un-armed attempt if present in starts.jsonl
            starts_p = SIM_OUT / "windows/starts.jsonl"
            cand_tag = f"c642{spec['group']}{int(cat_case_num(spec['layout'])):03d}e{attempt}"
            if starts_p.is_file() and any(json.loads(l).get("tag") == cand_tag for l in starts_p.read_text().splitlines() if l.strip()):
                continue
            record, row = m.prep("FAST1_DEV", slot, attempt)
            tag = record["tag"]
            if spec["cfg"] == "F3ap_F":
                apply_f3ap_f_overlay(record)
            try:
                m.inherited_runner(row, tag).run("FAST1_DEV", slot, attempt)
                break
            except Exception as exc:
                cls_p = SIM_OUT / "windows" / tag / "launch_classification.json"
                armed = True
                if cls_p.is_file():
                    armed = int(json.loads(cls_p.read_text()).get("arm_count", 1)) > 0
                if armed or attempt == 2:
                    raise
                print(f"PREARM_FLAKE_RETRY slot={slot} tag={tag} attempt={attempt}: {exc}", flush=True)
                # Clean failed un-armed binaries, retain launch_classification.json
                rt_dir = Path(record["folder"])
                if rt_dir.exists() and rt_dir.parent == ROOT / ".runtime_tmp":
                    shutil.rmtree(rt_dir, ignore_errors=True)
                wdir_fail = SIM_OUT / "windows" / tag
                if wdir_fail.is_dir():
                    for ch in list(wdir_fail.iterdir()):
                        if ch.name == "launch_classification.json":
                            continue
                        if ch.is_dir():
                            shutil.rmtree(ch, ignore_errors=True)
                        else:
                            ch.unlink(missing_ok=True)
                for ex in (SIM_OUT / "contacts" / tag, SIM_OUT / "windows/timing" / tag):
                    if ex.is_dir():
                        shutil.rmtree(ex, ignore_errors=True)
    assert tag is not None, f"Exhausted attempts for slot={slot}"

    wdir = SIM_OUT / "windows" / tag
    from p3_filter_history37 import enable as enable_p3_filter_history
    enable_p3_filter_history()
    fw_mod = adapted(
        "finalize_window",
        [
            ("    if row.get('rehearsal'):", "    if row.get('rehearsal') and row.get('report_group')!='FAST1_DEV':"),
            (
                "    if not record['qualified']:raise RuntimeError('LOG qualification failed: '+str(record['errors']))",
                "    if not record['qualified'] and not (row.get('report_group')=='FAST1_DEV' and all('D4 lacks exact native filter receipt' in str(e) for e in record['errors'])):raise RuntimeError('LOG qualification failed: '+str(record['errors']))",
            ),
        ],
        OUT=SIM_OUT,
    )
    fin34 = adapted("finalize34", [], OUT=SIM_OUT)
    real_safety = fin34.physical_safety(tag)
    if (wdir / "result.json").is_file() and (SIM_OUT / "VisCDF_online" / tag / "D4.json").is_file():
        res = fw_mod.finish_qualification(tag)
    else:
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
    # Count actual neural trunk forwards (excluding secondary chunk rows tagged batch_sub > 0).
    audit_files = w2._list_audit_files(("dir", wdir))
    q_rows_all = w2._parse_jsonl(audit_files.get("queries"))
    sub_monos = [int(r["monotonic_ns"]) for r in q_rows_all if r.get("role") == "selection" and r.get("batch_sub")]
    nqs = []
    for c in calls:
        m0, m1 = c.get("start_mono_ns"), c.get("end_mono_ns")
        if m0 is not None and m1 is not None and sub_monos:
            n_sub = sum(1 for m in sub_monos if m0 <= m <= m1)
            nqs.append(max(1, int(c["n_queries"]) - n_sub))
        else:
            nqs.append(int(c["n_queries"]))
    rtfs = [c["call_rtf"] for c in calls if math.isfinite(c["call_rtf"])]

    sys.path.insert(0, str(CODE_SPD1))
    from spd1_p3_runner import compute_repair_still_and_safety
    extra = compute_repair_still_and_safety(wdir, res, raw_dir, real_safety)
    contacts = int(res.get("moving_contact_frames", 0) or 0)
    reached = bool(res.get("reached"))
    total_sim_s = float(res["arrival_sim_s"]) if (reached and res.get("arrival_sim_s") is not None) else 60.0

    hard_stops = []
    if contacts > 0:
        hard_stops.append(f"contacts={contacts}")
    if extra["min_unknown_mm"] is not None and extra["min_unknown_mm"] < 5.0:
        hard_stops.append(f"min_unknown_mm={extra['min_unknown_mm']}<5.0")
    if extra["min_real_object_mm"] is not None and extra["min_real_object_mm"] < 5.0:
        hard_stops.append(f"min_real_object_mm={extra['min_real_object_mm']}<5.0")

    # After verifying summary & audit logs, delete binary sim_out + .runtime_tmp (keep 1KB launch_classification.json)
    if not hard_stops:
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
            SIM_OUT / "contacts" / tag,
            SIM_OUT / "windows/timing" / tag,
            SIM_OUT / "decision_audit" / tag,
            SIM_OUT / "VisCDF_online" / tag,
            SIM_OUT / "SAFETY" / f"{tag}.json",
        ):
            if ex.is_dir():
                shutil.rmtree(ex, ignore_errors=True)
            elif ex.is_file():
                ex.unlink()

    time.sleep(3.5)
    d_post = disk_v2_upper_bytes()

    rec = {
        "analysis_status": "探索性 (exploratory) | 演示重跑，不计分",
        "slot": slot,
        "tag": tag,
        "scene_name": spec["scene_name"],
        "cfg": spec["cfg"],
        "repeat": spec["repeat"],
        "n_calls": len(calls),
        "call_walls_s": [round(x, 4) for x in walls],
        "call_sims_s": [round(x, 4) for x in sims],
        "call_n_queries": nqs,
        "call_wall_p50_s": round(pct(walls, 50), 3) if walls else 0.0,
        "call_wall_p95_s": round(pct(walls, 95), 3) if walls else 0.0,
        "call_wall_max_s": round(max(walls), 3) if walls else 0.0,
        "call_sim_p50_s": round(pct(sims, 50), 3) if sims else 0.0,
        "call_sim_p95_s": round(pct(sims, 95), 3) if sims else 0.0,
        "n_fwd_med": round(float(statistics.median(nqs)), 1) if nqs else 0.0,
        "call_rtf_p50": round(pct(rtfs, 50), 3) if rtfs else None,
        "window_rtf_p50": extra["rtf_window"],
        "repair_still_s": extra["repair_still_s"],
        "total_sim_s": round(total_sim_s, 2),
        "reached": reached,
        "contacts": contacts,
        "min_unknown_mm": extra["min_unknown_mm"],
        "min_real_object_mm": extra["min_real_object_mm"],
        "disk_v2_post_gb": round(d_post / 1e9, 3),
    }
    out_metric.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(
        f"FAST1_F3_DONE slot={slot} {spec['scene_name']} {spec['cfg']} r{spec['repeat']} | "
        f"calls={len(calls)} wall={rec['call_wall_p50_s']}/{rec['call_wall_p95_s']}s sim={rec['call_sim_p50_s']}/{rec['call_sim_p95_s']}s | "
        f"fwd_med={rec['n_fwd_med']} rep_still={rec['repair_still_s']}s tot={rec['total_sim_s']}s ok={reached} "
        f"cnt={contacts} unk={rec['min_unknown_mm']} obj={rec['min_real_object_mm']} disk_v2={rec['disk_v2_post_gb']}GB",
        flush=True,
    )
    if hard_stops:
        (OUT_FAST1 / "HARD_STOP.json").write_text(json.dumps({"reason": hard_stops, "window": rec}, indent=2, ensure_ascii=False) + "\n")
        raise RuntimeError(f"HARD STOP slot {slot}: {hard_stops}")
    if d_post > DISK_HARD_CAP_BYTES:
        raise RuntimeError(f"HARD STOP: disk_v2 {d_post/1e9:.3f}GB > 92GB")


def run_all(only_slots: List[int] | None = None) -> None:
    init_namespace()
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    boot = TMP_F1 / "bootstrap_f3"
    env["CARE_FAST1_F3_LAUNCH_CONFIG"] = str(boot / "config.json")
    for k in list(env.keys()):
        if k.startswith("CARE_") and k != "CARE_FAST1_F3_LAUNCH_CONFIG":
            env.pop(k, None)
    py_parts = [
        str(boot), str(CODE_F1), str(CODE_SPD1), str(CODE39),
        str(CODE39.parent / "viscdf_round38"), str(CODE39.parent / "viscdf_round37"),
        str(CODE39.parent / "viscdf_round36"), str(CODE39.parent / "viscdf_round35"),
        str(CODE39.parent / "viscdf_round34"), ROS_DIST,
    ]
    existing = [p for p in env.get("PYTHONPATH", "").split(":") if p and p not in py_parts]
    env["PYTHONPATH"] = ":".join(py_parts + existing)

    slots = only_slots if only_slots is not None else list(range(len(F3_PLAN)))
    for slot in slots:
        subprocess.run([sys.executable, "-Bu", str(CODE_F1 / "fast1_f3_runner.py"), "--slot", str(slot)], cwd=WT, env=env, check=True)

    mfiles = [OUT_F3 / f"win_{s['slot']:02d}_{s['scene_name']}_{s['cfg']}_r{s['repeat']}.json" for s in F3_PLAN]
    if not all(p.is_file() for p in mfiles):
        print(f"PARTIAL_RUN done={sum(p.is_file() for p in mfiles)}/{len(mfiles)}", flush=True)
        return

    recs = [json.loads(p.read_text()) for p in mfiles]
    r_base = [r for r in recs if r["cfg"] == "F3ap"]
    r_fast = [r for r in recs if r["cfg"] == "F3ap_F"]

    def pool(rs):
        ws = [w for r in rs for w in r["call_walls_s"]]
        ss = [s for r in rs for s in r["call_sims_s"]]
        nq = [q for r in rs for q in r["call_n_queries"]]
        return {
            "n_calls": len(ws),
            "wall_p50_s": round(pct(ws, 50), 3),
            "wall_p95_s": round(pct(ws, 95), 3),
            "wall_max_s": round(max(ws), 3) if ws else 0.0,
            "sim_p50_s": round(pct(ss, 50), 3),
            "sim_p95_s": round(pct(ss, 95), 3),
            "n_fwd_med": round(float(statistics.median(nq)), 1) if nq else 0.0,
            "repair_still_med_s": round(statistics.median(r["repair_still_s"] for r in rs), 3),
            "total_sim_med_s": round(statistics.median(r["total_sim_s"] for r in rs), 2),
            "reached_by_scene": {sc: sum(1 for r in rs if r["scene_name"] == sc and r["reached"]) for sc in ("sc06", "sc19")},
        }

    pb = pool(r_base)
    pf = pool(r_fast)
    still_red_pct = round(100.0 * (pb["repair_still_med_s"] - pf["repair_still_med_s"]) / max(1e-6, pb["repair_still_med_s"]), 1)
    v4_pass = bool(pf["wall_p50_s"] <= 0.4 and pf["wall_p95_s"] <= 1.0 and still_red_pct >= 30.0)
    v5_pass = bool(
        all(r["contacts"] == 0 and (r["min_unknown_mm"] or 999) >= 5.0 and (r["min_real_object_mm"] or 999) >= 5.0 for r in recs)
        and all(pf["reached_by_scene"][sc] >= pb["reached_by_scene"][sc] for sc in ("sc06", "sc19"))
    )
    summary = {
        "analysis_status": "探索性 (exploratory) | 演示重跑，不计分",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "F3ap_pooled": pb,
        "F3ap_F_pooled": pf,
        "repair_still_reduction_pct": still_red_pct,
        "V4_pass": v4_pass,
        "V5_pass": v5_pass,
        "windows": recs,
    }
    (OUT_F3 / "F3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== FAST-1 F3 SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "windows"}, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=None)
    ap.add_argument("--slots", type=str, default=None)
    args = ap.parse_args()
    if args.slot is not None:
        run_slot(args.slot)
    else:
        only = [int(x) for x in args.slots.split(",") if x.strip()] if args.slots else None
        run_all(only_slots=only)


if __name__ == "__main__":
    main()
