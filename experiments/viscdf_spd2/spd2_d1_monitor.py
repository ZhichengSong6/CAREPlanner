#!/usr/bin/env python3
"""SPD-2 D1 External Low-Overhead Monitor (/proc at 2 Hz + 10 Hz RTF from supervisor_heartbeat).
Read-only external observation only. Zero ROS nodes, zero edits to frozen tree.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

CLK_TCK = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
ENV_KEYS_INTEREST = (
    "CONDA_DEFAULT_ENV",
    "CONDA_PREFIX",
    "VIRTUAL_ENV",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_TF32_OVERRIDE",
    "CARE_IMMUTABLE_MAP_SNAPSHOT",
    "CARE_NATIVE_VIEW_SELECTION",
    "CARE_TASK_FIRST_RESEARCH",
    "CARE_COMPLETION_PRUNE_ENABLED",
    "CARE_TASK_POSE_RANKING",
    "CARE_REPAIR_UNKNOWN_SOFT",
    "NCDF_ENV",
    "VISIBILITY_ENV",
    "NCDF_DEVICE",
)


def read_proc_stat_system() -> Dict[str, object]:
    per_core: Dict[str, List[int]] = {}
    ctxt = 0
    procs_running = 0
    procs_blocked = 0
    try:
        for ln in Path("/proc/stat").read_text().splitlines():
            if ln.startswith("cpu"):
                parts = ln.split()
                per_core[parts[0]] = [int(x) for x in parts[1:]]
            elif ln.startswith("ctxt "):
                ctxt = int(ln.split()[1])
            elif ln.startswith("procs_running "):
                procs_running = int(ln.split()[1])
            elif ln.startswith("procs_blocked "):
                procs_blocked = int(ln.split()[1])
    except Exception:
        pass
    return {
        "cpu": per_core,
        "ctxt": ctxt,
        "procs_running": procs_running,
        "procs_blocked": procs_blocked,
    }


def read_pid_stat(pid: int) -> Optional[Dict[str, object]]:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        rp = raw.rfind(")")
        if rp < 0:
            return None
        comm = raw[raw.find("(") + 1 : rp]
        rest = raw[rp + 2 :].split()
        # rest[0]=state, [1]=ppid, [11]=utime, [12]=stime, [17]=num_threads, [21]=rss
        return {
            "pid": pid,
            "comm": comm,
            "state": rest[0],
            "ppid": int(rest[1]),
            "utime": int(rest[11]),
            "stime": int(rest[12]),
            "threads": int(rest[17]),
            "rss_pages": int(rest[21]),
        }
    except Exception:
        return None


def read_pid_meta(pid: int) -> Optional[Dict[str, object]]:
    try:
        p = Path(f"/proc/{pid}")
        cmd_raw = (p / "cmdline").read_bytes()
        cmdline = " ".join(s.decode("utf-8", "replace") for s in cmd_raw.split(b"\x00") if s)
        if not cmdline:
            return None
        exe = ""
        try:
            exe = os.readlink(str(p / "exe"))
        except Exception:
            pass
        env_out: Dict[str, str] = {}
        try:
            env_raw = (p / "environ").read_bytes()
            for item in env_raw.split(b"\x00"):
                if b"=" in item:
                    k_b, v_b = item.split(b"=", 1)
                    k = k_b.decode("utf-8", "replace")
                    if k in ENV_KEYS_INTEREST:
                        env_out[k] = v_b.decode("utf-8", "replace")
        except Exception:
            pass
        cpus_allowed = ""
        v_ctxt = 0
        nv_ctxt = 0
        threads_status = 0
        try:
            for ln in (p / "status").read_text().splitlines():
                if ln.startswith("Cpus_allowed_list:"):
                    cpus_allowed = ln.split(":", 1)[1].strip()
                elif ln.startswith("Threads:"):
                    threads_status = int(ln.split(":", 1)[1].strip())
                elif ln.startswith("voluntary_ctxt_switches:"):
                    v_ctxt = int(ln.split(":", 1)[1].strip())
                elif ln.startswith("nonvoluntary_ctxt_switches:"):
                    nv_ctxt = int(ln.split(":", 1)[1].strip())
        except Exception:
            pass
        return {
            "pid": pid,
            "exe": exe,
            "cmdline": cmdline[:400],
            "env": env_out,
            "cpus_allowed_list": cpus_allowed,
            "threads_at_first_seen": threads_status,
            "v_ctxt_first": v_ctxt,
            "nv_ctxt_first": nv_ctxt,
        }
    except Exception:
        return None


def is_interesting_cmd(cmdline: str) -> bool:
    if not cmdline:
        return False
    needles = (
        "CAREPlanner",
        "gzserver",
        "rosmaster",
        "roslaunch",
        "rosbag",
        "rosout",
        "robot_state_publisher",
        "vbc_deadline_waypoint",
        "confidence_map_node",
        "local_sparse_scp",
        "collision_cdf",
        "trajectory_",
        "tof_fusion",
        "py-spy",
        "controller_manager",
        "spawner",
        "ncdf_l4c",
        "viscdf",
        "receding_horizon",
        "gcdf_primitive",
        "predicted_vbc",
        "optimized_trajectory",
        "c4_4_verified",
        "window_supervisor",
        "valid_ray_node",
    )
    return any(n in cmdline for n in needles)


def read_last_heartbeat_sim_ns(hb_path: Path) -> Optional[int]:
    if not hb_path.is_file():
        return None
    try:
        size = hb_path.stat().st_size
        if size <= 0:
            return None
        with hb_path.open("rb") as f:
            f.seek(max(0, size - 4096))
            chunk = f.read().decode("utf-8", "replace")
        for ln in reversed(chunk.splitlines()):
            ln = ln.strip()
            if ln.startswith("{") and ln.endswith("}"):
                obj = json.loads(ln)
                if "simulation_ns" in obj and obj["simulation_ns"] is not None:
                    return int(obj["simulation_ns"])
    except Exception:
        pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hb-path", required=True)
    ap.add_argument("--proc-hz", type=float, default=2.0)
    ap.add_argument("--rtf-hz", type=float, default=10.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hb_path = Path(args.hb_path)

    stop_ev = threading.Event()

    def _sig(_signum, _frame):
        stop_ev.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    pid_meta: Dict[int, Dict[str, object]] = {}
    pid_interesting: Dict[int, bool] = {}

    proc_fp = gzip.open(out_dir / "proc_samples.jsonl.gz", "wt", encoding="utf-8", compresslevel=3)
    rtf_fp = gzip.open(out_dir / "rtf_10hz.jsonl.gz", "wt", encoding="utf-8", compresslevel=3)

    def rtf_loop() -> None:
        period = 1.0 / max(1.0, args.rtf_hz)
        next_t = time.monotonic()
        while not stop_ev.is_set():
            mono_ns = time.monotonic_ns()
            sim_ns = read_last_heartbeat_sim_ns(hb_path)
            if sim_ns is not None:
                rtf_fp.write(json.dumps({"mono_ns": mono_ns, "sim_ns": sim_ns}) + "\n")
            next_t += period
            dt = next_t - time.monotonic()
            if dt > 0:
                stop_ev.wait(dt)
            else:
                next_t = time.monotonic()

    t_rtf = threading.Thread(target=rtf_loop, daemon=True)
    t_rtf.start()

    proc_period = 1.0 / max(0.5, args.proc_hz)
    next_p = time.monotonic()
    my_uid = os.getuid()
    while not stop_ev.is_set():
        mono_ns = time.monotonic_ns()
        sys_stat = read_proc_stat_system()
        procs = []
        try:
            entries = os.listdir("/proc")
        except Exception:
            entries = []
        for name in entries:
            if not name.isdigit():
                continue
            pid = int(name)
            if pid not in pid_interesting:
                try:
                    st_u = os.stat(f"/proc/{pid}")
                    if st_u.st_uid != my_uid:
                        pid_interesting[pid] = False
                        continue
                except Exception:
                    continue
                meta = read_pid_meta(pid)
                if meta is None:
                    continue
                ok = is_interesting_cmd(str(meta["cmdline"]))
                pid_interesting[pid] = ok
                if ok:
                    pid_meta[pid] = meta
            if not pid_interesting.get(pid):
                continue
            ps = read_pid_stat(pid)
            if ps is not None:
                procs.append(ps)
        proc_fp.write(json.dumps({
            "mono_ns": mono_ns,
            "clk_tck": CLK_TCK,
            "sys": sys_stat,
            "procs": procs,
        }) + "\n")
        next_p += proc_period
        dt = next_p - time.monotonic()
        if dt > 0:
            stop_ev.wait(dt)
        else:
            next_p = time.monotonic()

    t_rtf.join(timeout=2.0)
    proc_fp.close()
    rtf_fp.close()

    # Save static /proc metadata (conda env, OMP/MKL/OPENBLAS/torch, affinity, cmdline)
    (out_dir / "proc_static_meta.json").write_text(
        json.dumps(
            {
                "analysis_status": "揭盲后探索性 (post_unblinding_exploratory) | 演示重跑，不计分",
                "clk_tck": CLK_TCK,
                "n_pids": len(pid_meta),
                "pids": {str(k): v for k, v in sorted(pid_meta.items())},
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
