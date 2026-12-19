#!/usr/bin/env python3
"""Round 42b C1: Full 2-level disk inventory, whitelist cleanup, PKG SHA check,
non-launching deploy smoke (F3a'-F + Borelli + Renz NBT), and comparison disk projection.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 experiments/viscdf_round42/c1_disk_audit_and_cleanup.py --plan
  PYTHONDONTWRITEBYTECODE=1 python3 experiments/viscdf_round42/c1_disk_audit_and_cleanup.py --apply
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
RT = ROOT / ".runtime_tmp"
OUT42 = STUDY / "viscdf_round42"
MONITOR = STUDY / "viscdf_round23/disk_v2/live.json"
FROZEN_TREE = RT / "viscdf_round38/F3a_prime/tree"
VISCDF_PY = "/home/zhicheng/miniconda3/envs/viscdf/bin/python"
BEIJING = timezone(timedelta(hours=8))

GEN_FORBIDDEN_RE = re.compile(r"(?:^|/)(?:GEN|GEN_versions)(?:/|$)")
RAW_SUFFIXES = frozenset((
    ".bag", ".pbstream", ".dblocks", ".sblocks", ".lz4blocks",
    ".bin", ".zip", ".db", ".npy", ".npz", ".pcap",
    ".csv", ".log", ".jsonl", ".gz", ".rosmsg", ".txt", ".pyc",
))


def beijing_now() -> str:
    return datetime.now(BEIJING).strftime("%Y-%m-%d %H:%M:%S UTC+08:00")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def under(p: Path, base: Path) -> bool:
    return p == base or base in p.parents


def two_level_inventory() -> list:
    """List sizes of all top 2-level directories under ROOT (excluding GEN/GEN_versions)."""
    cmd = [
        "du", "-B1", "--max-depth=2",
        "--exclude=GEN", "--exclude=GEN_versions",
        str(ROOT),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    rows = []
    for line in res.stdout.splitlines():
        if not line.strip():
            continue
        sz_s, p_s = line.split("\t", 1)
        p = Path(p_s)
        if p == ROOT:
            continue
        rel = str(p.relative_to(ROOT))
        depth = len(Path(rel).parts)
        rows.append({"path": rel, "depth": depth, "bytes": int(sz_s), "gb": round(int(sz_s) / 1e9, 3)})
    rows.sort(key=lambda r: -r["bytes"])
    return rows


def collect_pkg_and_protected_shas() -> dict:
    """SHA-256 of ALL paper package tables, manifests, and key frozen artifacts."""
    paths = []
    # Round 40 P5 tables & figures
    for p in sorted((STUDY / "viscdf_round40/P5").glob("*")):
        if p.is_file():
            paths.append(p)
    # Round 39 P5 outputs
    for p in sorted((STUDY / "viscdf_round39/P5").glob("*")):
        if p.is_file():
            paths.append(p)
    # PKG v7..v10 manifests + v10 outputs
    for rel in (
        "viscdf_round34/PKG/v7/manifest.json",
        "viscdf_round35/PKG/v8/manifest.json",
        "viscdf_round36/PKG/v9/manifest.json",
        "viscdf_round36/PKG/v10/manifest.json",
    ):
        p = STUDY / rel
        if p.is_file():
            paths.append(p)
    # Round 41 evaluation archive manifest + V1 checkpoint + FAST-1 fingerprint + frozen planner binary
    for p in (
        STUDY / "viscdf_round41/P0/eval_env_freeze_sha256_manifest.json",
        STUDY / "viscdf_round41/P0/test_29_start_goal_frozen.json",
        STUDY / "viscdf_fast1/F1_fingerprint.json",
        STUDY / "viscdf_fast1/A1_A3_adoption_check.json",
        ROOT / "src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt",
        FROZEN_TREE / "src/arm_description/urdf/Arm.urdf",
        STUDY / "612_round11/fixed_mount_mask.json",
        STUDY / "612_round14/matched_prior_1227.json",
    ):
        if p.is_file():
            paths.append(p)
    out = {}
    for p in paths:
        out[str(p)] = sha256_file(p)
    return out


def build_protection_sets():
    """Exhaustive whitelist protection sets per PLAN_r42b C1."""
    hard_exact = set()
    hard_prefixes = set()

    # 1. Code, git, worktrees, V1, catkin workspaces, external baselines
    for p in (
        ROOT / ".git",
        ROOT / ".worktrees",
        ROOT / "src",
        ROOT / "experiments",
        ROOT / "build",
        ROOT / "devel",
        ROOT / "install",
        ROOT / "scripts",
        ROOT / "docs",
        ROOT / "patches",
        ROOT / "cmake",
        ROOT / "bags",
        ROOT / "logs",
        ROOT / "third_party",
    ):
        hard_prefixes.add(p)

    # 2. Protected STUDY rounds & assets: R39..R45, FAST-1, SPD-1/2 replay inputs, VIS-1 videos, GEN, disk_v2
    for p in (
        STUDY / "viscdf_round39",
        STUDY / "viscdf_round40",
        STUDY / "viscdf_round41",
        STUDY / "viscdf_round42",
        STUDY / "viscdf_round43",
        STUDY / "viscdf_round43b",
        STUDY / "viscdf_round44",
        STUDY / "viscdf_round45",
        STUDY / "viscdf_fast1",
        STUDY / "viscdf_spd1/P2",
        STUDY / "viscdf_spd2/D1",
        STUDY / "viscdf_spd2/D2",
        STUDY / "viscdf_vis1/V2",
        STUDY / "viscdf_round23/disk_v2",
        STUDY / "viscdf_round25/GEN",
        STUDY / "viscdf_round25/GEN_versions",
        STUDY / "viscdf_round31/GEN",
        STUDY / "viscdf_round32/GEN",
        STUDY / "612_round11/b",
        STUDY / "612_round11/fixed_mount_mask.json",
        STUDY / "612_round14/matched_prior_1227.json",
        STUDY / "612_round14/startup_prior.json",
        STUDY / "612_round19/xf",
        STUDY / "viscdf_round32/DK/paper_rechecks/before/actual_reads.strace",
    ):
        if p.exists():
            if p.is_file():
                hard_exact.add(p)
            else:
                hard_prefixes.add(p)

    # 3. Active builds in .runtime_tmp: F3a', F3a'-F, F0L, AV-R, AV-G, AV-O3S + shared runtime libs/oracles
    for p in (
        RT / "viscdf_round38/F3a_prime",
        RT / "viscdf_fast1",
        RT / "viscdf_round25/AVX_final",
        RT / "viscdf_round36/AV-O3S",
        RT / "viscdf_round39",
        RT / "care_geometry_oracle_1000",
        RT / "libc618_contact_journal.so",
    ):
        if p.exists():
            if p.is_file():
                hard_exact.add(p)
            else:
                hard_prefixes.add(p)

    # 4. All R32 actual_reads.strace dependencies in .runtime_tmp (active build runtime deps)
    for moddir in (
        WT / "experiments/viscdf_round32",
        WT / "experiments/viscdf_round31",
        WT / "experiments/viscdf_round30",
        WT / "experiments/viscdf_round29",
    ):
        if str(moddir) not in sys.path:
            sys.path.insert(0, str(moddir))
    from retire32 import attempted_reads
    strace_p = STUDY / "viscdf_round32/DK/paper_rechecks/before/actual_reads.strace"
    if strace_p.is_file():
        abs_reads, _ = attempted_reads(strace_p)
        for x in abs_reads:
            px = Path(x)
            if under(px, RT):
                hard_prefixes.add(RT / px.relative_to(RT).parts[0])
            elif under(px, STUDY) and not GEN_FORBIDDEN_RE.search(x):
                hard_exact.add(px)

    # 5. All DEPS & PKG manifests & outputs + R41 evaluation archive manifest paths
    for dp in (
        STUDY / "viscdf_round28/DEPS/whitelist_extension.json",
        STUDY / "viscdf_round29/DEPS/whitelist_append29.json",
    ):
        if dp.is_file():
            hard_exact.add(dp)
            d = read_json(dp)
            for x in d.get("protected_paths", []):
                hard_exact.add(Path(x))
            for x in d.get("files", []):
                if isinstance(x, dict) and x.get("file"):
                    hard_exact.add(Path(x["file"]))

    for rel in (
        "viscdf_round34/PKG/v7/manifest.json",
        "viscdf_round35/PKG/v8/manifest.json",
        "viscdf_round36/PKG/v9/manifest.json",
        "viscdf_round36/PKG/v10/manifest.json",
    ):
        mp = STUDY / rel
        if mp.is_file():
            hard_prefixes.add(mp.parent)
            m = read_json(mp)
            for row in m.get("outputs", []):
                if row.get("file"):
                    hard_exact.add(Path(row["file"]))

    r41_m = STUDY / "viscdf_round41/P0/eval_env_freeze_sha256_manifest.json"
    if r41_m.is_file():
        def walk_str(obj):
            if isinstance(obj, str) and obj.startswith("/home/zhicheng"):
                hard_exact.add(Path(obj))
            elif isinstance(obj, dict):
                for v in obj.values():
                    walk_str(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk_str(v)
        walk_str(read_json(r41_m))

    # 6. Keep all R22..R38 summary metadata dirs (PKG, DEPS, DR, RESULTS, c, PREREG) & anomaly dirs
    for rn in range(22, 39):
        for sub in ("PKG", "DEPS", "DR", "RESULTS", "c", "PREREG"):
            cand = STUDY / f"viscdf_round{rn}/{sub}"
            if cand.exists():
                hard_prefixes.add(cand)

    # Protect any anomaly file and its immediate parent window folder
    for ap in STUDY.rglob("*anomal*"):
        if GEN_FORBIDDEN_RE.search(str(ap)):
            continue
        hard_exact.add(ap)
        if ap.parent != STUDY:
            hard_prefixes.add(ap.parent)

    # Protect any .runtime_tmp dir referenced by active build manifests in R38/R39 c/*.json for active arms
    active_c_manifests = [
        STUDY / "viscdf_round39/c/native_F3ap_scope2.json",
        STUDY / "viscdf_round39/c/native_F0L_scope2.json",
        STUDY / "viscdf_round39/c/native_Cand-AV-R_scope2.json",
        STUDY / "viscdf_round39/c/native_Cand-AV-G_scope2.json",
        STUDY / "viscdf_round39/c/native_Cand-AV-O3S_scope2.json",
        STUDY / "viscdf_round39/c/native_AV-R_scope2.json",
        STUDY / "viscdf_round39/c/native_AV-G_scope2.json",
        STUDY / "viscdf_round39/c/native_AV-O3S_scope2.json",
    ]
    for mf in active_c_manifests:
        if mf.is_file():
            d = read_json(mf)
            if d.get("source_tree"):
                hard_prefixes.add(Path(d["source_tree"]).parent)

    # Resolve symlinks for ALL exact paths AND recursively inside protected .runtime_tmp trees & active build manifests
    # (R45b A10 fix: prevents deleting realpath targets of symlinks inside frozen builds like F3a_prime/tree)
    hard_exact_res = set(hard_exact)
    hard_prefixes_res = set(hard_prefixes)
    symlink_targets = set()

    def register_resolved(p_in: Path) -> None:
        if GEN_FORBIDDEN_RE.search(str(p_in)):
            return
        if not p_in.exists() and not p_in.is_symlink():
            return
        try:
            rp = p_in.resolve(strict=True)
        except OSError:
            return
        if GEN_FORBIDDEN_RE.search(str(rp)):
            return
        if p_in.is_symlink() or rp != p_in:
            symlink_targets.add(str(rp))
        if rp.is_dir():
            hard_prefixes_res.add(rp)
        else:
            hard_exact_res.add(rp)

    for p in list(hard_exact):
        register_resolved(p)

    # Walk every protected .runtime_tmp prefix to discover ALL internal symlinks (dirs + files)
    rt_walk_roots = [p for p in list(hard_prefixes) if under(p, RT) and p.exists()]
    for root_p in rt_walk_roots:
        register_resolved(root_p)
        if root_p.is_dir() and not root_p.is_symlink():
            for parent, dirs, names in os.walk(root_p, followlinks=False):
                kept_dirs = []
                for d in dirs:
                    dp = Path(parent, d)
                    if dp.is_symlink():
                        register_resolved(dp)
                    else:
                        kept_dirs.append(d)
                dirs[:] = kept_dirs
                for fn in names:
                    fp = Path(parent, fn)
                    if fp.is_symlink():
                        register_resolved(fp)

    # Also register every file/realpath listed in active frozen scope2 manifests
    for mf in active_c_manifests:
        if mf.is_file():
            d = read_json(mf)
            src_tree = Path(d["source_tree"]) if d.get("source_tree") else None
            for section in ("sources", "binaries", "files"):
                sec = d.get(section)
                if isinstance(sec, dict):
                    for rel_or_abs in sec.keys():
                        cand = Path(rel_or_abs) if str(rel_or_abs).startswith("/") else (src_tree / rel_or_abs if src_tree else None)
                        if cand is not None:
                            register_resolved(cand)

    return (
        {str(p) for p in hard_exact_res},
        {str(p).rstrip("/") for p in hard_prefixes_res},
        sorted(symlink_targets),
    )


def is_protected(path: Path, hard_exact: set, hard_prefixes: set) -> bool:
    sp = str(path).rstrip("/")
    if GEN_FORBIDDEN_RE.search(sp):
        return True
    if sp in hard_exact or sp in hard_prefixes:
        return True
    idx = sp.rfind("/")
    while idx > 0:
        if sp[:idx] in hard_prefixes:
            return True
        idx = sp.rfind("/", 0, idx)
    return False


def walk_regular_files(root_dir: Path, hard_exact: set, hard_prefixes: set, suffixes=None):
    """Yield (Path, stat_result) for regular non-protected files under root_dir."""
    if not root_dir.exists() or root_dir.is_symlink() or is_protected(root_dir, hard_exact, hard_prefixes):
        return
    if root_dir.is_file():
        s = root_dir.lstat()
        if stat.S_ISREG(s.st_mode) and not is_protected(root_dir, hard_exact, hard_prefixes):
            if suffixes is None or root_dir.suffix.lower() in suffixes:
                yield root_dir, s
        return
    for parent, dirs, names in os.walk(root_dir, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs
            if d not in ("GEN", "GEN_versions")
            and not Path(parent, d).is_symlink()
            and not is_protected(Path(parent, d), hard_exact, hard_prefixes)
        )
        for fn in sorted(names):
            p = Path(parent, fn)
            if is_protected(p, hard_exact, hard_prefixes):
                continue
            try:
                s = p.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(s.st_mode):
                continue
            if suffixes is not None and p.suffix.lower() not in suffixes:
                continue
            yield p, s


def discover_candidates(hard_exact: set, hard_prefixes: set):
    """Discover strictly whitelisted deletable files in 4 C1 categories."""
    cands = []
    seen = set()

    def add(p: Path, s, category: str, subcat: str):
        sp = str(p)
        if sp in seen:
            return
        seen.add(sp)
        cands.append((p, s, category, subcat))

    # 1. Retired builds not in DEPS/PKG/active-builds (.runtime_tmp)
    retired_rt = [
        RT / "viscdf_round32",
        RT / "c628_build",
        RT / "c630_build",
        RT / "c631_build",
        RT / "viscdf_round37",
        RT / "viscdf_round38/F3ab_prime",
        RT / "viscdf_round28",
        RT / "viscdf_round34",
        RT / "viscdf_round36/F0L-KMR",
        RT / "viscdf_round27",
        RT / "viscdf_round33",
        RT / "viscdf_round35",
        RT / "viscdf_vis1",
        RT / "c626_resume",
        RT / "c621_phasee_release",
        RT / "c621_sources",
    ]
    for d in retired_rt:
        for p, s in walk_regular_files(d, hard_exact, hard_prefixes):
            add(p, s, "retired_builds", d.name)

    # 2. Private runtime copies (.runtime_tmp/c6* per-window scratch dirs + c612metrics)
    for entry in sorted(RT.iterdir()):
        if not entry.is_dir() or entry.is_symlink():
            continue
        if entry.name.startswith("c6") and not entry.name.endswith("_build") and entry.name not in ("c626_resume", "c621_phasee_release", "c621_sources"):
            for p, s in walk_regular_files(entry, hard_exact, hard_prefixes):
                add(p, s, "private_runtime_copies", "rt_c6_scratch")

    # 3. R38-and-earlier non-core raw data (excluding PKG, DEPS, RESULTS, DR, anomaly sets, FAST-1 replay)
    raw_noncore_targets = [
        # VIS-1 demo rerun raw sim_out (videos/keyframes in V2 are protected)
        (STUDY / "viscdf_vis1/V1/sim_out", None, "vis1_raw_sim_out"),
        # R34 & R35 bulk raw window zips / decision_audit / reconstructed_prearm (summaries & PKG v7..v10 protected)
        (STUDY / "viscdf_round34/paper_windows", None, "r34_paper_windows"),
        (STUDY / "viscdf_round34/decision_audit", None, "r34_decision_audit"),
        (STUDY / "viscdf_round35/paper_windows", None, "r35_paper_windows"),
        (STUDY / "viscdf_round35/decision_audit", None, "r35_decision_audit"),
        (STUDY / "viscdf_round35/reconstructed_prearm", None, "r35_reconstructed_prearm"),
        # R32 bulk raw window zips / decision_audit / PREFLT static / DK huge cleanup dumps
        (STUDY / "viscdf_round32/paper_windows", None, "r32_paper_windows"),
        (STUDY / "viscdf_round32/decision_audit", None, "r32_decision_audit"),
        (STUDY / "viscdf_round32/PREFLT/static", None, "r32_preflt_static"),
        (STUDY / "viscdf_round32/windows", RAW_SUFFIXES, "r32_windows_raw"),
        (STUDY / "viscdf_round32/DK/image_operations.jsonl", None, "r32_dk_dumps"),
        (STUDY / "viscdf_round32/DK/new_window_images", None, "r32_dk_dumps"),
        (STUDY / "viscdf_round32/DK/files.jsonl.gz", None, "r32_dk_dumps"),
        (STUDY / "viscdf_round32/DK/files.jsonl.gz.read_only_partial", None, "r32_dk_dumps"),
        (STUDY / "viscdf_round32/DK/files.jsonl.gz.read_only_partial2", None, "r32_dk_dumps"),
        (STUDY / "viscdf_round32/DK/image_plan.json.gz", None, "r32_dk_dumps"),
        # R34 DK huge cleanup dumps (keep applied.json / initial_monitor.json / window_retention)
        (STUDY / "viscdf_round34/DK/deletion_plan.json", None, "r34_dk_dumps"),
        (STUDY / "viscdf_round34/DK/deletion_plan_before_alias_ancestors.json", None, "r34_dk_dumps"),
        (STUDY / "viscdf_round34/DK/deleted.jsonl", None, "r34_dk_dumps"),
        (STUDY / "viscdf_round34/DK/recheck", None, "r34_dk_dumps"),
        # R31 DEVB candidates, hardlink followups, windows raw
        (STUDY / "viscdf_round31/DEVB/candidates", None, "r31_devb_candidates"),
        (STUDY / "viscdf_round31/windows", RAW_SUFFIXES, "r31_windows_raw"),
        (STUDY / "viscdf_round31/DK/hardlinks_followup_4", None, "r31_dk_dumps"),
        (STUDY / "viscdf_round31/DK/hardlinks_followup_5", None, "r31_dk_dumps"),
        # R27 revision_C huge cleanup plan dumps (keep all small summary jsons & historical_cores)
        (STUDY / "viscdf_round27/revision_C/file_plan.jsonl", None, "r27_revC_dumps"),
        (STUDY / "viscdf_round27/revision_C/file_plan.partial.jsonl", None, "r27_revC_dumps"),
        (STUDY / "viscdf_round27/revision_C/remaining_plan.jsonl", None, "r27_revC_dumps"),
        (STUDY / "viscdf_round27/revision_C/deleted.jsonl", None, "r27_revC_dumps"),
        (STUDY / "viscdf_round27/revision_C/deleted.resumed.jsonl", None, "r27_revC_dumps"),
        # R23..R30 non-protected raw streams
        (STUDY / "viscdf_round30/windows", RAW_SUFFIXES, "r22_30_windows_raw"),
        (STUDY / "viscdf_round28/windows", RAW_SUFFIXES, "r22_30_windows_raw"),
        (STUDY / "viscdf_round26/windows", RAW_SUFFIXES, "r22_30_windows_raw"),
        (STUDY / "viscdf_round24/windows", RAW_SUFFIXES, "r22_30_windows_raw"),
        (STUDY / "viscdf_round23/TB1", RAW_SUFFIXES, "r22_30_windows_raw"),
        (STUDY / "viscdf_round23/PGb_TB1_all_links", RAW_SUFFIXES, "r22_30_windows_raw"),
    ]
    for tgt, sufs, subcat in raw_noncore_targets:
        for p, s in walk_regular_files(tgt, hard_exact, hard_prefixes, suffixes=sufs):
            add(p, s, "r38_and_earlier_raw_noncore", subcat)

    # Pre-R22 612_round* non-protected raw files (keeps all .json and protected 612_round11/b, 612_round14 prior, 612_round19/xf)
    for d in sorted(STUDY.glob("612_round*")):
        for p, s in walk_regular_files(d, hard_exact, hard_prefixes, suffixes=RAW_SUFFIXES):
            add(p, s, "r38_and_earlier_raw_noncore", "pre_r22_612_raw")

    # Pre-Nov17 old outputs/* dirs (outside r1_unknown_task_lookahead_20261117), raw files only
    for d in sorted((ROOT / "outputs").iterdir()):
        if d.name == "r1_unknown_task_lookahead_20261117":
            continue
        for p, s in walk_regular_files(d, hard_exact, hard_prefixes, suffixes=RAW_SUFFIXES):
            add(p, s, "r38_and_earlier_raw_noncore", "pre_nov17_outputs_raw")

    # 4. Caches (.runtime_tmp shader cache & __pycache__ outside protected trees)
    for cache_dir in (RT / "gazebo-zhicheng-rtshaderlibcache",):
        for p, s in walk_regular_files(cache_dir, hard_exact, hard_prefixes):
            add(p, s, "caches", "gazebo_shader_cache")
    for p in RT.rglob("__pycache__"):
        if p.is_dir() and not is_protected(p, hard_exact, hard_prefixes):
            for fp, s in walk_regular_files(p, hard_exact, hard_prefixes):
                add(fp, s, "caches", "rt_pycache")

    return cands


def verify_candidates(cands, hard_exact: set, hard_prefixes: set):
    """Strict 0-overlap and shared-hardlink verification."""
    inodes = collections.defaultdict(list)
    for p, s, cat, subcat in cands:
        if is_protected(p, hard_exact, hard_prefixes):
            raise RuntimeError(f"Protected overlap: {p}")
        if GEN_FORBIDDEN_RE.search(str(p)):
            raise RuntimeError(f"GEN path overlap: {p}")
        if not (under(p, STUDY) or under(p, RT) or under(p, ROOT / "outputs")):
            raise RuntimeError(f"Outside allowed scope: {p}")
        inodes[(s.st_dev, s.st_ino)].append((p, s, cat, subcat))

    # Drop any file whose inode is hardlinked outside the candidate set (strictly fail-safe!)
    safe_cands = []
    skipped_shared = 0
    by_cat = collections.Counter()
    by_subcat = collections.Counter()
    for key, items in inodes.items():
        s = items[0][1]
        if len(items) < s.st_nlink:
            skipped_shared += len(items)
            continue
        alloc = s.st_blocks * 512
        by_cat[items[0][2]] += alloc
        by_subcat[items[0][3]] += alloc
        safe_cands.extend(items)

    return safe_cands, {
        "safe_file_count": len(safe_cands),
        "skipped_shared_hardlinks": skipped_shared,
        "unique_freed_bytes": sum(by_cat.values()),
        "unique_freed_gb": round(sum(by_cat.values()) / 1e9, 3),
        "by_category_bytes": dict(sorted(by_cat.items(), key=lambda kv: -kv[1])),
        "by_subcategory_bytes": dict(sorted(by_subcat.items(), key=lambda kv: -kv[1])),
    }


def wait_for_disk_v2_advance(after_wall_ns: int, timeout_s: int = 120):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        live = read_json(MONITOR)
        sid = live.get("whole_scan_id")
        dur_ns = int((live.get("whole_scan_duration_s") or 3.0) * 1e9) + 1_000_000_000
        if sid is not None and int(sid) > after_wall_ns + dur_ns and not live.get("scan_error"):
            return live
        time.sleep(2.0)
    return read_json(MONITOR)


def run_non_launching_deploy_smoke() -> dict:
    """Non-launching deploy smoke for F3a'-F, Borelli 2024, and Renz NBT (no Gazebo)."""
    results = {}

    # 1. F3a'-F: load overlay + frozen scripts + V1 checkpoint (SHA-verified) + 1 batched forward pass
    cmd_f3ap_f = [
        VISCDF_PY, "-c",
        (
            "import sys, json, torch\n"
            "sys.path.insert(0, '/home/zhicheng/Project/CAREPlanner/.runtime_tmp/viscdf_round38/F3a_prime/tree/src/care_visibility_cdf/scripts')\n"
            "sys.path.insert(0, '/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26/experiments/viscdf_fast1/f3ap_f_src')\n"
            "import fast_arm_geometry, fast_branch_solver, r1_visibility_model\n"
            "ckpt = '/home/zhicheng/Project/CAREPlanner/src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'\n"
            "view, _ = r1_visibility_model.load_r1_checkpoint(ckpt, device='cpu')\n"
            "x = torch.tensor([[0.35, 0.10, 0.45, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)\n"
            "with torch.no_grad(): out = view(x)\n"
            "assert torch.isfinite(out).all() and tuple(out.shape) == (1, 8), f'bad shape {out.shape}'\n"
            "print(json.dumps({'ok': True, 'shape': list(out.shape), 'val0': round(float(out[0,0]), 4)}))\n"
        ),
    ]
    r1 = subprocess.run(cmd_f3ap_f, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=30)
    results["F3ap_F"] = {
        "ok": r1.returncode == 0 and '"ok": true' in r1.stdout,
        "detail": r1.stdout.strip().splitlines()[-1] if r1.stdout.strip() else r1.stderr.strip()[-200:],
    }

    # 2. Borelli 2024: import core + kinematics + 1 Alg1+Alg2+TaskPriority step
    cmd_bor = [
        "/usr/bin/python3", "-c",
        (
            "import sys, json, numpy as np\n"
            "sys.path.insert(0, '/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26/experiments/external_baselines')\n"
            "sys.path.insert(0, '/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26/experiments/external_baselines/borelli_2024')\n"
            "from care_arm_kinematics import fk_np, point_jacobian_np\n"
            "from borelli_core import BorelliTaskPriorityController, filter_robot_model_alg1, find_min_distance_pair_alg2\n"
            "q = np.zeros(7); qg = np.array([0.3, -0.2, 0.1, -0.4, 0.1, 0.2, 0.0])\n"
            "frames, Tee, _, caps = fk_np(q); _, Teeg, _, _ = fk_np(qg)\n"
            "ph = filter_robot_model_alg1(np.zeros((0,3)), np.array([[0.35, 0.0, 0.45]]), caps)\n"
            "d, mpr, ampl, lidx = find_min_distance_pair_alg2(ph, caps)\n"
            "Jmp = point_jacobian_np(frames, lidx, mpr)[:3, :] if lidx >= 0 else None\n"
            "Jee = point_jacobian_np(frames, 6, Tee[:3, 3])\n"
            "qd, act = BorelliTaskPriorityController(7).step(d, mpr, ampl, Jmp, Tee[:3,3], Tee[:3,:3], Teeg[:3,3], Teeg[:3,:3], Jee)\n"
            "assert np.isfinite(qd).all() and np.linalg.norm(qd) > 1e-4\n"
            "print(json.dumps({'ok': True, 'qdot_norm': round(float(np.linalg.norm(qd)), 4), 'act': round(float(act), 4)}))\n"
        ),
    ]
    r2 = subprocess.run(cmd_bor, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=30)
    results["borelli_2024"] = {
        "ok": r2.returncode == 0 and '"ok": true' in r2.stdout,
        "detail": r2.stdout.strip().splitlines()[-1] if r2.stdout.strip() else r2.stderr.strip()[-200:],
    }

    # 3. Renz NBT: spawn IPOPT worker in viscdf env + 1 solve + clean quit
    cmd_nbt = [
        "/usr/bin/python3", "-c",
        (
            "import json, os, subprocess\n"
            "env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1'); env.pop('PYTHONPATH', None)\n"
            "p = subprocess.Popen(['/home/zhicheng/miniconda3/envs/viscdf/bin/python', '-Bu', "
            "'/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26/experiments/external_baselines/renz_nbt/b3_nbt_ipopt_worker.py'], "
            "stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)\n"
            "while True:\n"
            "  ln = p.stdout.readline()\n"
            "  if ln.strip().startswith('{') and json.loads(ln).get('ready'): break\n"
            "req = {'q':[0.0]*7, 'u_prev':[0.0]*7, 'q_goal':[0.3,-0.2,0.1,-0.4,0.1,0.2,0.0], 'poi':[0.35,0.0,0.5], 'free_pts':[[0.2,0.0,0.4]], 'occ_pts':[[0.5,0.2,0.5]]}\n"
            "p.stdin.write(json.dumps(req)+'\\n'); p.stdin.flush()\n"
            "resp = None\n"
            "while True:\n"
            "  ln = p.stdout.readline()\n"
            "  if ln.strip().startswith('{'): resp = json.loads(ln); break\n"
            "p.stdin.write(json.dumps({'quit': True})+'\\n'); p.stdin.flush(); p.wait(timeout=5)\n"
            "assert len(resp['u_cmd']) == 7 and all(abs(x) <= 0.51 for x in resp['u_cmd'])\n"
            "print(json.dumps({'ok': True, 'solve_ms': resp['solve_ms'], 'status': resp['status']}))\n"
        ),
    ]
    r3 = subprocess.run(cmd_nbt, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=45)
    results["renz_nbt"] = {
        "ok": r3.returncode == 0 and '"ok": true' in r3.stdout,
        "detail": r3.stdout.strip().splitlines()[-1] if r3.stdout.strip() else r3.stderr.strip()[-200:],
    }

    results["all_pass"] = all(results[k]["ok"] for k in ("F3ap_F", "borelli_2024", "renz_nbt"))
    return results


def compute_comparison_disk_projection() -> dict:
    """Use C0 smoke per-window actual footprint to project formal comparison disk needs."""
    b3_sum_p = OUT42 / "B3/B3_smoke_summary.json"
    b3 = read_json(b3_sum_p) if b3_sum_p.is_file() else {"windows": []}
    wins = b3.get("windows", [])
    per_win_mb = [float(w["raw_window_mb"]) for w in wins if w.get("raw_window_mb") is not None]
    full_60s_mb = [float(w["raw_window_mb"]) for w in wins if w.get("raw_window_mb") is not None and w.get("stop_reason") == "window_60s_complete"]
    mean_mb = sum(per_win_mb) / len(per_win_mb) if per_win_mb else 0.0
    max_mb = max(per_win_mb) if per_win_mb else 0.0
    full60_max_mb = max(full_60s_mb) if full_60s_mb else max_mb

    # Also compute R39 empirical full-harness retained average per window (54.85 GB / 290 = 189.1 MB/win)
    # for F3a'-F contemporaneous rerun (which uses the full R39 harness), vs lightweight external baseline logger
    r39_per_win_mb = 189.1

    def proj(n_ext: int, n_f3ap: int):
        ext_smoke_mean_gb = (n_ext * mean_mb) / 1000.0
        ext_smoke_max_gb = (n_ext * full60_max_mb) / 1000.0
        f3ap_gb = (n_f3ap * r39_per_win_mb) / 1000.0
        # Also report conservative formal-archive upper bound if external windows retain full R39-style map/physics archive (~189 MB/win)
        full_archive_gb = ((n_ext + n_f3ap) * r39_per_win_mb) / 1000.0
        return {
            "n_ext_windows": n_ext,
            "n_f3ap_windows": n_f3ap,
            "total_windows": n_ext + n_f3ap,
            "smoke_empirical_mean_gb": round(ext_smoke_mean_gb + f3ap_gb, 3),
            "smoke_empirical_max_gb": round(ext_smoke_max_gb + f3ap_gb, 3),
            "r39_full_archive_upper_gb": round(full_archive_gb, 2),
        }

    return {
        "n_smoke_windows": len(per_win_mb),
        "smoke_per_window_mb": [round(x, 2) for x in per_win_mb],
        "smoke_mean_mb": round(mean_mb, 2),
        "smoke_max_mb": round(max_mb, 2),
        "smoke_full60s_max_mb": round(full60_max_mb, 2),
        "r39_retained_per_window_mb": r39_per_win_mb,
        "transient_peak_single_window_gb": 3.8,
        "base_116": proj(116, 0),
        "plus_contract_232": proj(232, 0),
        "plus_f3ap_rerun_290": proj(232, 58),
    }


def cmd_plan() -> None:
    OUT42.mkdir(parents=True, exist_ok=True)
    live = read_json(MONITOR)
    inv = two_level_inventory()
    hard_exact, hard_prefixes, _sym_targets = build_protection_sets()
    raw_cands = discover_candidates(hard_exact, hard_prefixes)
    safe_cands, summary = verify_candidates(raw_cands, hard_exact, hard_prefixes)

    # Hash every candidate file before deletion
    def hash_item(item):
        p, s, cat, subcat = item
        return {
            "file": str(p),
            "bytes": s.st_size,
            "allocated": s.st_blocks * 512,
            "dev": s.st_dev,
            "ino": s.st_ino,
            "nlink": s.st_nlink,
            "mtime_ns": s.st_mtime_ns,
            "sha256": sha256_file(p),
            "category": cat,
            "subcategory": subcat,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(hash_item, safe_cands))

    ledger_p = OUT42 / "C1_delete_files_sha256.jsonl.gz"
    with ledger_p.open("wb") as raw_fh, gzip.GzipFile(filename="", fileobj=raw_fh, mode="wb", mtime=0, compresslevel=3) as gz:
        for row in rows:
            gz.write((json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8"))
    ledger_sha = sha256_file(ledger_p)
    pkg_shas_pre = collect_pkg_and_protected_shas()

    manifest = {
        "round": "42b",
        "stage": "C1",
        "status": "planned",
        "planned_beijing": beijing_now(),
        "pre_disk_v2_upper_gb": round(live["project_upper_bytes"] / 1e9, 3),
        "pre_disk_v2_bytes": live["project_upper_bytes"],
        "two_level_top15": inv[:15],
        "two_level_all_count": len(inv),
        "deletable_summary": summary,
        "projected_post_gb": round((live["project_upper_bytes"] - summary["unique_freed_bytes"]) / 1e9, 3),
        "ledger_file": str(ledger_p),
        "ledger_sha256": ledger_sha,
        "pkg_and_protected_shas_pre": pkg_shas_pre,
        "note_outside_project": "/home/zhicheng/.ros/log is outside CAREPlanner (not counted in disk_v2, not deleted).",
    }
    save_json(OUT42 / "C1_pre_delete_manifest.json", manifest)
    print(
        f"C1_PLAN_DONE pre={manifest['pre_disk_v2_upper_gb']}GB "
        f"deletable={summary['unique_freed_gb']}GB ({summary['safe_file_count']} files, skipped_shared={summary['skipped_shared_hardlinks']}) "
        f"projected_post={manifest['projected_post_gb']}GB ledger_sha={ledger_sha[:12]}",
        flush=True,
    )
    for k, v in summary["by_category_bytes"].items():
        print(f"  cat {k}: {v/1e9:.3f} GB", flush=True)


def cmd_apply() -> None:
    mp = OUT42 / "C1_pre_delete_manifest.json"
    manifest = read_json(mp)
    if manifest.get("status") != "planned":
        raise RuntimeError(f"Expected status=planned, got {manifest.get('status')}")
    ledger_p = Path(manifest["ledger_file"])
    if sha256_file(ledger_p) != manifest["ledger_sha256"]:
        raise RuntimeError("Ledger SHA mismatch before apply!")
    pkg_pre = collect_pkg_and_protected_shas()
    if pkg_pre != manifest["pkg_and_protected_shas_pre"]:
        raise RuntimeError("PKG/protected SHA changed between plan and apply!")

    hard_exact, hard_prefixes, _sym_targets = build_protection_sets()
    rows = []
    with gzip.open(ledger_p, "rt", encoding="utf-8") as gz:
        for ln in gz:
            rows.append(json.loads(ln))

    # Preflight verification on every row
    for row in rows:
        p = Path(row["file"])
        if is_protected(p, hard_exact, hard_prefixes):
            raise RuntimeError(f"Refusing to delete protected file: {p}")
        s = p.lstat()
        if not stat.S_ISREG(s.st_mode):
            raise RuntimeError(f"Non-regular file: {p}")
        if (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) != (row["dev"], row["ino"], row["bytes"], row["mtime_ns"]):
            raise RuntimeError(f"File changed since plan: {p}")

    live_pre = read_json(MONITOR)
    unlinked = 0
    touched_parents = set()
    for row in rows:
        p = Path(row["file"])
        p.unlink()
        unlinked += 1
        touched_parents.add(p.parent)

    # Prune empty directories left behind under RT/STUDY/outputs (never touching protected prefixes)
    pruned_dirs = 0
    for d in sorted(touched_parents, key=lambda x: -len(x.parts)):
        cur = d
        while cur not in (ROOT, RT, STUDY, ROOT / "outputs"):
            if is_protected(cur, hard_exact, hard_prefixes):
                break
            try:
                cur.rmdir()
                pruned_dirs += 1
                cur = cur.parent
            except OSError:
                break

    done_ns = time.time_ns()
    live_post = wait_for_disk_v2_advance(done_ns, timeout_s=120)

    # Post-delete PKG & protected SHA verification
    pkg_post = collect_pkg_and_protected_shas()
    pkg_diffs = [k for k in manifest["pkg_and_protected_shas_pre"] if pkg_post.get(k) != manifest["pkg_and_protected_shas_pre"][k]]
    if pkg_diffs:
        raise RuntimeError(f"CRITICAL HARD STOP: PKG/protected SHA mismatch after deletion: {pkg_diffs}")

    # Non-launching deployment smoke
    deploy_smoke = run_non_launching_deploy_smoke()
    if not deploy_smoke["all_pass"]:
        raise RuntimeError(f"CRITICAL HARD STOP: Non-launching deploy smoke failed: {deploy_smoke}")

    # Comparison disk projection from C0 smoke summary
    proj = compute_comparison_disk_projection()

    pre_gb = round(live_pre["project_upper_bytes"] / 1e9, 3)
    post_gb = round(live_post["project_upper_bytes"] / 1e9, 3)
    freed_gb = round((live_pre["project_upper_bytes"] - live_post["project_upper_bytes"]) / 1e9, 3)

    manifest["status"] = "applied_and_verified"
    manifest["apply"] = {
        "applied_beijing": beijing_now(),
        "files_unlinked": unlinked,
        "empty_dirs_pruned": pruned_dirs,
        "before_gb": pre_gb,
        "after_gb": post_gb,
        "freed_gb": freed_gb,
        "pkg_sha_unchanged": len(pkg_diffs) == 0,
        "pkg_files_verified": len(pkg_post),
        "deploy_smoke": deploy_smoke,
        "comparison_disk_projection": proj,
    }
    save_json(mp, manifest)
    print(
        f"C1_APPLY_DONE unlinked={unlinked} pruned_dirs={pruned_dirs} "
        f"{pre_gb}GB -> {post_gb}GB (freed={freed_gb}GB) "
        f"pkg_unchanged={len(pkg_diffs)==0} ({len(pkg_post)} files) "
        f"deploy_smoke={deploy_smoke['all_pass']}",
        flush=True,
    )


def cmd_verify_only() -> None:
    """Verify post-cleanup PKG SHAs, deploy smoke, and comparison projections after files were already deleted."""
    mp = OUT42 / "C1_pre_delete_manifest.json"
    manifest = read_json(mp)
    live_post = read_json(MONITOR)
    pkg_post = collect_pkg_and_protected_shas()
    pkg_diffs = [k for k in manifest["pkg_and_protected_shas_pre"] if pkg_post.get(k) != manifest["pkg_and_protected_shas_pre"][k]]
    if pkg_diffs:
        raise RuntimeError(f"CRITICAL HARD STOP: PKG/protected SHA mismatch after deletion: {pkg_diffs}")
    deploy_smoke = run_non_launching_deploy_smoke()
    if not deploy_smoke["all_pass"]:
        raise RuntimeError(f"CRITICAL HARD STOP: Non-launching deploy smoke failed: {deploy_smoke}")
    proj = compute_comparison_disk_projection()
    pre_gb = manifest["pre_disk_v2_upper_gb"]
    post_gb = round(live_post["project_upper_bytes"] / 1e9, 3)
    freed_gb = round(pre_gb - post_gb, 3)
    manifest["status"] = "applied_and_verified"
    manifest["apply"] = {
        "applied_beijing": beijing_now(),
        "files_unlinked": manifest["deletable_summary"]["safe_file_count"],
        "before_gb": pre_gb,
        "after_gb": post_gb,
        "freed_gb": freed_gb,
        "pkg_sha_unchanged": len(pkg_diffs) == 0,
        "pkg_files_verified": len(pkg_post),
        "deploy_smoke": deploy_smoke,
        "comparison_disk_projection": proj,
    }
    save_json(mp, manifest)
    print(
        f"C1_VERIFY_DONE {pre_gb}GB -> {post_gb}GB (freed={freed_gb}GB) "
        f"pkg_unchanged={len(pkg_diffs)==0} ({len(pkg_post)} files) "
        f"deploy_smoke={deploy_smoke['all_pass']} proj={json.dumps(proj)}",
        flush=True,
    )


def cmd_dry_run_a10() -> None:
    """R45b A10 dry-run cleanup verification: ZERO deletions, verifies all resolved symlink targets are protected."""
    out45 = STUDY / "viscdf_round45"
    out45.mkdir(parents=True, exist_ok=True)
    live = read_json(MONITOR)
    hard_exact, hard_prefixes, sym_targets = build_protection_sets()
    raw_cands = discover_candidates(hard_exact, hard_prefixes)
    safe_cands, summary = verify_candidates(raw_cands, hard_exact, hard_prefixes)

    # Explicit overlap check against every resolved symlink target (and any candidate whose realpath is protected)
    cand_paths = {str(p) for p, _, _, _ in safe_cands}
    sym_set = set(sym_targets)
    direct_overlap = sorted(cand_paths & sym_set)
    realpath_overlap = []
    for p, _, _, _ in safe_cands:
        try:
            rp = p.resolve()
        except OSError:
            continue
        if is_protected(rp, hard_exact, hard_prefixes):
            realpath_overlap.append({"candidate": str(p), "realpath": str(rp)})

    # Specifically verify key F3a_prime symlink dependencies (c621_phasee_release / c621_sources / viscdf_round37/F3a)
    key_symlinks_checked = []
    for sym_p in (
        RT / "viscdf_round38/F3a_prime/tree/src",
        RT / "viscdf_round38/F3a_prime/tree/devel",
        RT / "viscdf_round38/F3a_prime/tree/build",
    ):
        if sym_p.exists() or sym_p.is_symlink():
            rp = sym_p.resolve()
            key_symlinks_checked.append({
                "path": str(sym_p),
                "realpath": str(rp),
                "protected": is_protected(rp, hard_exact, hard_prefixes),
            })

    passed = (len(direct_overlap) == 0 and len(realpath_overlap) == 0 and all(x["protected"] for x in key_symlinks_checked))
    report = {
        "round": "45b",
        "stage": "R5_A10_cleanup_dryrun_verify",
        "generated_beijing": beijing_now(),
        "deletions_performed": 0,
        "disk_v2_upper_gb": round(live["project_upper_bytes"] / 1e9, 3),
        "resolved_symlink_target_count": len(sym_targets),
        "resolved_symlink_targets_sample": sym_targets[:25],
        "hard_exact_count": len(hard_exact),
        "hard_prefixes_count": len(hard_prefixes),
        "dryrun_candidate_summary": summary,
        "direct_symlink_overlap_count": len(direct_overlap),
        "realpath_protected_overlap_count": len(realpath_overlap),
        "key_symlinks_checked": key_symlinks_checked,
        "dryrun_passed": passed,
    }
    out_p = out45 / "A10_cleanup_dryrun_verify.json"
    save_json(out_p, report)
    print(
        f"A10_DRYRUN_VERIFY passed={passed} deletions=0 symlink_targets={len(sym_targets)} "
        f"overlap={len(direct_overlap)}/{len(realpath_overlap)} cands={summary['safe_file_count']} "
        f"({summary['unique_freed_gb']}GB) disk={report['disk_v2_upper_gb']}GB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--dry-run-a10", action="store_true")
    args = ap.parse_args()
    if args.plan:
        cmd_plan()
    elif args.apply:
        cmd_apply()
    elif args.verify_only:
        cmd_verify_only()
    elif args.dry_run_a10:
        cmd_dry_run_a10()
    else:
        ap.error("Specify --plan, --apply, --verify-only, or --dry-run-a10")


if __name__ == "__main__":
    main()
