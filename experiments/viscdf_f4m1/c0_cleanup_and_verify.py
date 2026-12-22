#!/usr/bin/env python3
"""C0 Authorized Disk Cleanup with Pre/Post Manifest & SHA Verification.

Preconditions:
  - C0_bag_vs_floatmap.json passed (max_diff_mm <= 0.1 mm on all 3 D1 windows).
Actions:
  1. Cache 16-window reference metadata (final16_ref_manifest.json) BEFORE cleaning S2/H1 bags.
  2. Test minimal-bundle extraction size on D1 slot 0 bag BEFORE deletion.
  3. Record pre-deletion SHA manifest of frozen builds + all retained summaries/tables.
  4. Delete:
     - D1 3 unmarked windows raw evidence (keeping slot_*.json, d1_summary.json, obs_research_trace.jsonl)
     - Q1 bench logs (keeping q1_bench_*.json)
     - Step 1 raw sim_out/windows leftovers (keeping slot_*.json, step1_summary.json, SAFETY_STOP.json)
     - SIM-1 S2 raw bags & SIMCFG-1 H1 raw bags (keeping all JSON summaries & scripts)
  5. Record post-deletion SHA manifest, verify 0 diffs on all protected/retained files, and check disk < 88.5 GB.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import rosbag

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT_R26 = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_F4M1 = STUDY / "viscdf_f4m1"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(WT_R26 / "experiments/viscdf_spd3"))
import s2_s4_offline_analysis as s2mod

MIN_BUNDLE_TOPICS = [
    "/care_arm/joint_states",
    "/care_arm/arm_group_velocity_controller/command",
    "/care_planner/c4_4/regime_summary",
    "/care_planner/committed_trajectory",
    "/care_planner/execution/tracker_summary",
    "/care_planner/optimized_trajectory_summary",
    "/care_planner/verification_outcome",
    "/care_planner/local_planner/summary",
    "/care_planner/local_planner/smooth_handoff_replan_request",
    "/care_planner/local_planner/replan_request",
    "/care_planner/candidate_vbc/summary",
    "/care_planner/execution_vbc/summary",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def disk_v2_gb() -> float:
    return float(json.loads((STUDY / "viscdf_round23/disk_v2/live.json").read_text())["project_upper_bytes"]) / 1e9


def extract_minimal_bundle(bag_path: Path, dst_tgz: Path, extra_files: list[Path] | None = None) -> float:
    """Extract lightweight minimal bag (no map pointclouds/tracking_evidence) + extra JSONs into tar.gz; return MB."""
    with tempfile.TemporaryDirectory(prefix="min_bundle_") as td:
        tdp = Path(td)
        min_bag = tdp / "min_events.bag"
        with rosbag.Bag(str(bag_path), "r") as src, rosbag.Bag(str(min_bag), "w") as dst:
            for topic, msg, t in src.read_messages(topics=MIN_BUNDLE_TOPICS):
                dst.write(topic, msg, t)
        dst_tgz.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dst_tgz, "w:gz", compresslevel=6) as tf:
            tf.add(min_bag, arcname="min_events.bag")
            for ef in (extra_files or []):
                if ef.is_file():
                    tf.add(ef, arcname=ef.name)
    return round(dst_tgz.stat().st_size / (1024.0 * 1024.0), 2)


def dir_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def collect_protected_shas() -> dict:
    paths: list[Path] = [
        STUDY / "viscdf_round39/c/native_F3ap_scope2.json",
        OUT_F4M1 / "P0_summary.json",
        OUT_F4M1 / "Q0_validation_summary.json",
        OUT_F4M1 / "C0_bag_vs_floatmap.json",
        OUT_F4M1 / "step1/step1_summary.json",
        OUT_F4M1 / "step1/SAFETY_STOP.json",
        OUT_F4M1 / "d1/d1_summary.json",
        OUT_F4M1 / "d1/DISK_PAUSE.json",
        OUT_F4M1 / "q1_bench/q1_bench_before_fix_c55.json",
        OUT_F4M1 / "q1_bench/q1_bench_after_fix_05.json",
        OUT_F4M1 / "step1_bench/step1_bench_summary.json",
    ]
    for g in (
        STUDY.glob("viscdf_round40/paper_tables/*.csv"),
        STUDY.glob("viscdf_round45/e3_*.json"),
        STUDY.glob("viscdf_spd3/S1/slot_*_L1E_*.json"),
        STUDY.glob("viscdf_spd3/S2_S4/*.json"),
        STUDY.glob("viscdf_spd3p/*.json"),
        STUDY.glob("viscdf_sim1/S2/*.json"),
        STUDY.glob("viscdf_simcfg1/DIAG/*.json"),
        (OUT_F4M1 / "d1").glob("slot_*.json"),
        (OUT_F4M1 / "step1").glob("slot_*.json"),
    ):
        paths.extend(sorted(p for p in g if p.is_file()))
    seen = {}
    for p in paths:
        if p.is_file():
            seen[str(p)] = sha256_file(p)
    tags = {}
    for t in ("f3ap-fast-runtime", "ext-baselines-paper1-frozen-v2", "paper1-test-final"):
        tags[t] = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", t], text=True).strip()
    return {"files": seen, "frozen_tags": tags}


def main() -> None:
    c0_chk = json.loads((OUT_F4M1 / "C0_bag_vs_floatmap.json").read_text())
    assert c0_chk["pass_le_0_1mm"], f"C0 bag vs float_map check failed: {c0_chk}"

    # 1. Cache 16-window reference manifest so final16 never needs deleted S2/H1 raw bags
    w16 = s2mod.collect_16_windows()
    ref16 = [
        {"id": w["id"], "layout": int(w["layout"]), "scene": w["scene"], "stratum": w["stratum"], "total_s": float(w["total_s"]), "cohort": w["cohort"]}
        for w in w16
    ]
    (OUT_F4M1 / "final16_ref_manifest.json").write_text(json.dumps(ref16, indent=2) + "\n")

    # 2. Extract minimal bundle on all 3 D1 windows BEFORE deleting raw bags (to measure exact minimal bundle size)
    min_sizes = []
    for p in sorted((OUT_F4M1 / "d1").glob("slot_*.json")):
        rec = json.loads(p.read_text())
        ev = Path(rec["evidence_dir"])
        bag_p = ev / "sim1_diag.bag"
        if bag_p.is_file():
            mb = extract_minimal_bundle(
                bag_p,
                OUT_F4M1 / "d1/min_bundles" / f"{rec['label']}_min.tar.gz",
                extra_files=[ev / "task_clock.json", ev / "obs_research_trace.jsonl"],
            )
            min_sizes.append({"label": rec["label"], "min_bundle_mb": mb})

    # 3. Pre-deletion manifest & disk
    disk_before = round(disk_v2_gb(), 3)
    pre_manifest = collect_protected_shas()
    (OUT_F4M1 / "C0_pre_delete_manifest.json").write_text(json.dumps(pre_manifest, indent=2) + "\n")

    # 4. Execute authorized deletions (summaries, scripts, protected sets preserved!)
    del_cats = []

    def delete_targets(cat: str, targets: list[Path]):
        tot_b = 0
        items = []
        for t in targets:
            if not t.exists():
                continue
            b = dir_bytes(t)
            tot_b += b
            items.append(str(t))
            if t.is_dir():
                shutil.rmtree(t, ignore_errors=True)
            else:
                t.unlink()
        del_cats.append({"category": cat, "gb": round(tot_b / 1e9, 3), "mb": round(tot_b / (1024 * 1024), 2), "count": len(items)})

    delete_targets("D1_3w_raw_evidence", sorted((OUT_F4M1 / "d1/artifacts").glob("slot_*/evidence")))
    delete_targets("Q1_bench_logs", [OUT_F4M1 / "q1_bench/before_fix_c55", OUT_F4M1 / "q1_bench/after_fix_05"])
    delete_targets("F4M1_step1_raw_sim_out", [OUT_F4M1 / "step1/sim_out/windows"])
    delete_targets("SIM1_S2_raw_bags", sorted((STUDY / "viscdf_sim1/S2/bags").glob("*.bag")))
    delete_targets("SIMCFG1_H1_raw_bags", [p for p in (STUDY / "viscdf_simcfg1/H1").rglob("*") if p.is_file() and p.suffix in (".bag", ".bin", ".lz4blocks")])

    # Wait up to 35s for df 30s disk monitor to refresh
    t0 = time.monotonic()
    while time.monotonic() - t0 < 36.0:
        d_now = disk_v2_gb()
        if d_now < disk_before - 3.5:
            break
        time.sleep(3.0)
    disk_after = round(disk_v2_gb(), 3)

    # 5. Post-deletion manifest & SHA verification
    post_manifest = collect_protected_shas()
    (OUT_F4M1 / "C0_post_delete_manifest.json").write_text(json.dumps(post_manifest, indent=2) + "\n")
    sha_mismatches = [k for k, v in pre_manifest["files"].items() if post_manifest["files"].get(k) != v]
    tag_mismatches = [k for k, v in pre_manifest["frozen_tags"].items() if post_manifest["frozen_tags"].get(k) != v]

    summary = {
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "bag_vs_floatmap_max_diff_mm": c0_chk["max_diff_mm"],
        "min_bundle_sizes_mb": min_sizes,
        "deleted_categories": del_cats,
        "total_deleted_gb": round(sum(c["gb"] for c in del_cats), 3),
        "disk_before_gb": disk_before,
        "disk_after_gb": disk_after,
        "disk_below_88_5_pass": disk_after < 88.5,
        "manifest_files_checked": len(pre_manifest["files"]),
        "sha_mismatches": sha_mismatches,
        "tag_mismatches": tag_mismatches,
        "manifest_sha_pass": (len(sha_mismatches) == 0 and len(tag_mismatches) == 0),
    }
    (OUT_F4M1 / "C0_cleanup_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
