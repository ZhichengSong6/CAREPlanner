#!/usr/bin/env python3
"""Round 43 Task R: Audit ~/.ros/log references in PKG/DEPS/R41 archive,
losslessly compress unreferenced pre-2026-12-16 directories with tar.zst,
verify before deleting originals, and compute pre-launch wall-clock ETA.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT43 = STUDY / "viscdf_round43"
ROSLOG = Path("/home/zhicheng/.ros/log")
ZSTD_BIN = "/home/zhicheng/miniconda3/bin/zstd"
MONITOR = STUDY / "viscdf_round23/disk_v2/live.json"
BJT = timezone(timedelta(hours=8))
CUTOFF_TS = datetime(2026, 12, 16, 0, 0, 0, tzinfo=BJT).timestamp()


def du_bytes(path: Path) -> int:
    out = subprocess.check_output(["du", "-sb", str(path)], text=True)
    return int(out.split("\t", 1)[0])


def du_alloc_bytes(path: Path) -> int:
    out = subprocess.check_output(["du", "-s", "-B1", str(path)], text=True)
    return int(out.split("\t", 1)[0])


def find_roslog_references() -> list:
    """Scan PKG, DEPS, and Round 41 evaluation archive manifests for any ~/.ros/log reference."""
    manifest_files = [
        STUDY / "viscdf_round28/DEPS/whitelist_extension.json",
        STUDY / "viscdf_round29/DEPS/whitelist_append29.json",
        STUDY / "viscdf_round34/PKG/v7/manifest.json",
        STUDY / "viscdf_round35/PKG/v8/manifest.json",
        STUDY / "viscdf_round36/PKG/v9/manifest.json",
        STUDY / "viscdf_round36/PKG/v10/manifest.json",
        STUDY / "viscdf_round41/P0/eval_env_freeze_sha256_manifest.json",
    ]
    hits = []
    for mp in manifest_files:
        if not mp.is_file():
            continue
        txt = mp.read_text(encoding="utf-8", errors="replace")
        if ".ros/log" in txt:
            d = json.loads(txt)
            def walk(obj):
                if isinstance(obj, str) and ".ros/log" in obj:
                    hits.append({"manifest": str(mp), "ref": obj})
                elif isinstance(obj, dict):
                    for v in obj.values():
                        walk(v)
                elif isinstance(obj, list):
                    for v in obj:
                        walk(v)
            walk(d)
    return hits


def compute_eta_from_smoke() -> dict:
    """Pre-launch wall-clock duration estimate for Round 43 (190 windows) from C0 B3 smoke timings."""
    # Exact B3 smoke observed wall times (including ~25s launch/teardown):
    # Borelli: sc04(easy)=41s, sc06(hard,60s)=133s, sc19(hard,60s)=135s -> avg=103s (easy ~41s, hard ~134s)
    # NBT:     sc04(easy)=48s, sc06(hard,21s)=145s, sc19(hard,60s)=420s -> avg=204s (easy ~48s, hard ~283s)
    # Round 43 layout mix:
    #   P1 Step 1 (45 NBT): 9 combos x (2 easy + 3 hard) = 18 easy + 27 hard
    #   P1 Step 2 (40 NBT): 2 combos x 2 reps x (6 easy + 4 hard) = 24 easy + 16 hard
    #   P2 Step 1 (45 Bor): 18 easy + 27 hard
    #   P2 Step 2 (40 Bor): 24 easy + 16 hard
    #   P3 (10 NBT + 10 Bor): (6 easy + 4 hard) each
    n_nbt_easy = 18 + 24 + 6  # 48
    n_nbt_hard = 27 + 16 + 4  # 47
    n_bor_easy = 18 + 24 + 6  # 48
    n_bor_hard = 27 + 16 + 4  # 47

    nbt_est_s = n_nbt_easy * 48.0 + n_nbt_hard * 283.0
    bor_est_s = n_bor_easy * 41.0 + n_bor_hard * 134.0
    total_est_s = nbt_est_s + bor_est_s
    # Note: early termination on Gazebo contact (Round 43 rule) is expected to cut hard-scene wall time ~30-50%
    return {
        "total_windows": 190,
        "breakdown": {"P1_NBT": 85, "P2_Borelli": 85, "P3_Contract": 20},
        "smoke_basis_s": {
            "borelli_easy_s": 41.0, "borelli_hard_s": 134.0,
            "nbt_easy_s": 48.0, "nbt_hard_avg_s": 283.0,
        },
        "nbt_est_h": round(nbt_est_s / 3600.0, 2),
        "borelli_est_h": round(bor_est_s / 3600.0, 2),
        "total_est_h_no_early_contact_stop": round(total_est_s / 3600.0, 2),
        "total_est_h_with_early_contact_stop_range": [
            round(total_est_s * 0.55 / 3600.0, 2),
            round(total_est_s / 3600.0, 2),
        ],
    }


def main() -> None:
    OUT43.mkdir(parents=True, exist_ok=True)
    # 1. Partition & free space
    df_out = subprocess.check_output(["df", "-BG", str(ROSLOG)], text=True).splitlines()[1].split()
    partition = df_out[0]
    avail_gb = df_out[3]
    df_h = subprocess.check_output(["df", "-h", str(ROSLOG)], text=True).splitlines()[1].split()
    avail_h = df_h[3]

    # 2. Check references in PKG/DEPS/R41 archive
    refs = find_roslog_references()
    ref_set = {Path(r["ref"]).resolve() for r in refs}

    # 3. Measure ~/.ros/log before
    roslog_before_b = du_alloc_bytes(ROSLOG)
    disk_v2_before_gb = round(json.loads(MONITOR.read_text())["project_upper_bytes"] / 1e9, 3)

    # 4. Identify unreferenced directories strictly older than 2026-12-16 00:00:00+08:00
    target_dirs = []
    skipped_ref_dirs = []
    for entry in sorted(ROSLOG.iterdir()):
        if not entry.is_dir() or entry.is_symlink():
            continue
        if entry.stat().st_mtime >= CUTOFF_TS:
            continue
        # Check if any referenced path lies under this directory
        is_ref = any(entry.resolve() == r or entry.resolve() in r.parents for r in ref_set)
        if is_ref:
            skipped_ref_dirs.append(entry.name)
        else:
            target_dirs.append(entry.name)

    archive_path = ROSLOG / "roslog_archive_pre_20261216.tar.zst"
    list_file = OUT43 / "roslog_archive_dirs.txt"
    list_file.write_text("\n".join(target_dirs) + "\n", encoding="utf-8")

    pre_file_count = 0
    for dname in target_dirs:
        for _, _, fns in os.walk(ROSLOG / dname):
            pre_file_count += len(fns)

    t0 = time.monotonic()
    if target_dirs:
        # Lossless tar.zst compression (multi-threaded zstd -T0 -3)
        cmd_tar = [
            "tar", "-I", f"{ZSTD_BIN} -T0 -3",
            "-cf", str(archive_path),
            "-C", str(ROSLOG),
            "-T", str(list_file),
        ]
        subprocess.run(cmd_tar, check=True)

        # Verify zstd stream integrity (checksum + full decompression test)
        subprocess.run([ZSTD_BIN, "-t", "-T0", str(archive_path)], check=True)

        # Verify tar member list matches file count
        tf_out = subprocess.check_output(
            ["tar", "-I", f"{ZSTD_BIN} -d -T0", "-tf", str(archive_path)],
            text=True,
        )
        archived_files = sum(1 for ln in tf_out.splitlines() if ln and not ln.endswith("/"))
        if archived_files < pre_file_count:
            raise RuntimeError(f"Archive verification failed: archived_files={archived_files} < pre_file_count={pre_file_count}")

        # Verification passed: safely remove original archived directories
        for dname in target_dirs:
            shutil.rmtree(ROSLOG / dname)
    else:
        archived_files = 0

    elapsed_s = round(time.monotonic() - t0, 1)
    roslog_after_b = du_alloc_bytes(ROSLOG)
    archive_size_b = archive_path.stat().st_size if archive_path.is_file() else 0
    eta = compute_eta_from_smoke()

    doc = {
        "round": 43,
        "stage": "R_roslog_and_eta",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "partition": partition,
        "avail_space": avail_h,
        "avail_gb_raw": avail_gb,
        "referenced_files_count": len(refs),
        "referenced_files": refs,
        "cutoff_beijing": "2026-12-16 00:00:00 UTC+08:00",
        "archived_dir_count": len(target_dirs),
        "skipped_referenced_dirs": skipped_ref_dirs,
        "pre_file_count": pre_file_count,
        "verified_archived_files": archived_files,
        "archive_path": str(archive_path),
        "archive_size_gb": round(archive_size_b / 1e9, 3),
        "roslog_before_gb": round(roslog_before_b / 1e9, 3),
        "roslog_after_gb": round(roslog_after_b / 1e9, 3),
        "compression_wall_s": elapsed_s,
        "project_before_gb": disk_v2_before_gb,
        "eta": eta,
    }
    (OUT43 / "R_roslog_and_eta.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"R_DONE part={partition} avail={avail_h} refs={len(refs)} "
        f"dirs={len(target_dirs)} files={archived_files} "
        f"roslog: {doc['roslog_before_gb']}GB -> {doc['roslog_after_gb']}GB (archive={doc['archive_size_gb']}GB, {elapsed_s}s) "
        f"project_pre={disk_v2_before_gb}GB eta={eta['total_est_h_no_early_contact_stop']}h "
        f"(with early contact stop: {eta['total_est_h_with_early_contact_stop_range'][0]}-{eta['total_est_h_with_early_contact_stop_range'][1]}h)",
        flush=True,
    )


if __name__ == "__main__":
    main()
