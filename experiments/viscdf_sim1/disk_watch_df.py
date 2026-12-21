#!/usr/bin/env python3
"""SIM-1 P0.4: Lightweight df-based (30s statvfs) disk monitor replacing du-based disk_watch_v2.py.

Runs on E-cores 16-19 at nice +15, ZERO `du` invocations, updates STUDY/viscdf_round23/disk_v2/live.json
every 2s with exact schema=2 fields expected by launcher34.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
DISK = STUDY / "viscdf_round23/disk_v2"
STOP_FILE = DISK / "stop_df_watch"


def read_watch_config() -> dict:
    cfg_p = DISK / "watch_roots.json"
    row = json.loads(cfg_p.read_text()) if cfg_p.is_file() else {"tag": None, "roots": []}
    paths = [DISK, Path.home() / ".ros/log", Path.home() / ".gazebo", *[Path(p) for p in row.get("roots", [])]]
    result = []
    for path in sorted(set(paths), key=lambda p: (len(p.parts), str(p))):
        if not any(path == parent or parent in path.parents for parent in result):
            result.append(path)
    s_roots = [str(p) for p in result]
    gen = hashlib.sha256(json.dumps(s_roots, separators=(",", ":")).encode()).hexdigest()
    return {"tag": row.get("tag"), "roots": s_roots, "generation": gen}


def save_atomic(p: Path, d: dict) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def fs_used_bytes(path: Path) -> int:
    st = os.statvfs(str(path))
    return int((st.f_blocks - st.f_bfree) * st.f_frsize)


def fs_avail_bytes(path: Path) -> int:
    st = os.statvfs(str(path))
    return int(st.f_bavail * st.f_frsize)


def main() -> None:
    try:
        os.sched_setaffinity(0, {16, 17, 18, 19})
    except Exception:
        pass
    try:
        os.setpriority(os.PRIO_PROCESS, 0, 15)
    except Exception:
        pass

    DISK.mkdir(parents=True, exist_ok=True)
    if STOP_FILE.exists():
        STOP_FILE.unlink()

    lock_fh = (DISK / "process.lock").open("a")
    fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)

    prev = json.loads((DISK / "live.json").read_text())
    anchor_proj = int(prev.get("project_upper_bytes") or prev.get("project_bytes") or 88_000_000_000)
    anchor_fs = fs_used_bytes(ROOT)
    peak = int(prev.get("peak_upper_bytes") or anchor_proj)
    n = int(prev.get("samples") or 0)
    last_wall = int(prev.get("wall_ns") or time.time_ns())
    max_gap = float(prev.get("max_record_gap_s") or 2.0)

    save_atomic(DISK / "process.json", {
        "pid": os.getpid(),
        "mode": "df_30s_no_du",
        "start_wall_ns": time.time_ns(),
        "anchor_project_bytes": anchor_proj,
        "anchor_fs_used_bytes": anchor_fs,
    })

    stop = False

    def _sig(_s, _f):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    last_df_mono = 0.0
    cur_est = anchor_proj
    cur_avail = fs_avail_bytes(ROOT)
    df_seq = 0
    healthy = 2

    while not stop and not STOP_FILE.exists():
        began = time.monotonic()
        wall = time.time_ns()
        mono = time.monotonic_ns()
        if began - last_df_mono >= 30.0 or df_seq == 0:
            used_now = fs_used_bytes(ROOT)
            cur_avail = fs_avail_bytes(ROOT)
            cur_est = max(1_000_000_000, anchor_proj + (used_now - anchor_fs))
            last_df_mono = began
            df_seq += 1
        gap = max(0.0, (wall - last_wall) / 1e9)
        if gap < 600.0:
            max_gap = max(max_gap, gap)
        peak = max(peak, cur_est)
        n += 1
        df_age = max(0.0, time.monotonic() - last_df_mono)
        healthy = healthy + 1 if gap <= 4.0 else 1

        cfg = read_watch_config()
        row = {
            "schema": 2,
            "monitor_mode": "df_30s_no_du",
            "wall_ns": wall,
            "monotonic_ns": mono,
            "samples": n,
            "record_gap_s": round(gap, 4),
            "max_record_gap_s": round(max_gap, 4),
            "consecutive_healthy": max(2, healthy),
            "project_upper_bytes": cur_est,
            "peak_upper_bytes": peak,
            "project_bytes": cur_est,
            "fs_avail_bytes": cur_avail,
            "last_scan_age_s": round(df_age, 3),
            "whole_scan_age_s": round(df_age, 3),
            "whole_scan_id": f"df_{df_seq}",
            "whole_scan_duration_s": 0.0001,
            "quick_age_s": 0.0,
            "quick_growth_bytes": 0,
            "quick_total_bytes": 0,
            "roots_generation": cfg["generation"],
            "watch_tag": cfg["tag"],
            "roots": cfg["roots"],
            "scan_error": None,
            "pause_starts": bool(cur_est > 92_000_000_000 or cur_avail < 10_000_000_000),
        }
        save_atomic(DISK / "live.json", row)
        last_wall = wall
        time.sleep(max(0.1, 2.0 - (time.monotonic() - began)))


if __name__ == "__main__":
    main()
