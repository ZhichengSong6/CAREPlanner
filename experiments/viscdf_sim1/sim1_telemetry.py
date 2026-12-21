#!/usr/bin/env python3
"""SIM-1 Rev2 P0.5 Non-Invasive Telemetry Module (Zero node/planner code edits).

Runs on E-cores (16-19) at nice +15 during each simulation window:
  1. 100 Hz critical-thread /proc/<pid>/task/<tid>/schedstat + stat sampler for VisCDF node
     -> slices each VisCDF call [start_mono_ns, end_mono_ns] into:
        wall_ns = cpu_ns + rq_wait_ns + blocked_ns (exact percentages + E-core share %)
  2. 10 Hz host-wide per-thread CPU & core-occupancy sampler
     -> attributes foreign (non-CARE) CPU occupation on critical P-cores (top 5 foreign procs)
     -> records Sunlogin (sunloginclient*) CPU%, owner, and active remote-connection status
     -> measures confidence_map_node per-thread CPU% (including live snapshot receipt thread for P0.3).
"""
from __future__ import annotations

import os
import pwd
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

CLK_TCK = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
E_CORES = frozenset((16, 17, 18, 19))

OUR_CMD_TOKENS = (
    "gzserver", "rosmaster", "rosout", "roslaunch", "rosbag", "rostopic",
    "CAREPlanner", "vbc_deadline_waypoint", "local_sparse_scp", "collision_cdf",
    "confidence_map_node", "tof_fusion_self_filter", "optimized_trajectory_continuity",
    "joint_velocity_rate_limiter", "trajectory_execution_manager", "trajectory_vbc_selector",
    "trajectory_risk_node", "c4_4_verified_regime_manager", "vbc_progress_reference_gate",
    "probe_single_flight_gate", "cpp_forbidden_voxel", "sensor_only_map_gate",
    "valid_ray_node", "phase_c4_3_continuous_trial", "robot_state_publisher",
    "controller_manager", "predicted_vbc_auditor", "gcdf_primitive_anchor",
    "receding_horizon_planner", "phase_e_grouped_csv", "window_supervisor",
    "static_scene_monitor", "static_contact_guard", "host_monitor",
    "disk_watch_df", "disk_watch_v2",
)


def _read_cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return " ".join(s.decode("utf-8", "replace") for s in raw.split(b"\x00") if s)
    except Exception:
        return ""


def _read_comm(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text(errors="replace").strip()
    except Exception:
        return ""


def _parse_stat_jiffies_and_cpu(stat_txt: str) -> Optional[Tuple[int, int]]:
    """Return (utime+stime jiffies, last_cpu_id) from /proc/.../stat."""
    rp = stat_txt.rfind(")")
    if rp < 0:
        return None
    parts = stat_txt[rp + 2:].split()
    if len(parts) < 37:
        return None
    try:
        # After ')', index 0 is state (field 3), utime=field 14 (idx 11), stime=field 15 (idx 12), processor=field 39 (idx 36)
        jiffies = int(parts[11]) + int(parts[12])
        cpu_id = int(parts[36])
        return jiffies, cpu_id
    except Exception:
        return None


def _short_label(pid: int, cmd: str, comm: str) -> str:
    if "sunloginclient_desktop" in cmd:
        return "sunloginclient_desktop"
    if "sunloginclient" in cmd:
        return "sunloginclient"
    if "oray_rundaemon" in cmd:
        return "oray_rundaemon"
    if "antigravity" in cmd.lower():
        return "antigravity"
    if "/pet " in cmd or "pet server" in cmd:
        return "pet"
    if "gnome-shell" in cmd:
        return "gnome-shell"
    if "Xorg" in cmd or "/xorg/" in cmd:
        return "Xorg"
    if "mihomo-party" in cmd:
        return "mihomo-party"
    if "mihomo" in cmd:
        return "mihomo"
    if "chrome" in cmd.lower():
        return "chrome"
    if "code" in comm.lower():
        return "vscode"
    return comm or f"pid_{pid}"


def detect_sunlogin_snapshot() -> Dict[str, Any]:
    """Read-only snapshot of Sunlogin processes, owners, and remote-desktop connection state."""
    procs = []
    has_desktop_agent = False
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        cmd = _read_cmdline(pid)
        if not cmd:
            continue
        low = cmd.lower()
        if "sunlogin" in low or "oray" in low:
            try:
                uid = os.stat(f"/proc/{pid}").st_uid
                user = pwd.getpwuid(uid).pw_name
            except Exception:
                user = "?"
            if "desktopagent" in low or "sunloginclient_desktop" in low:
                has_desktop_agent = True
            procs.append({"pid": pid, "user": user, "comm": _read_comm(pid), "cmd": cmd[:140]})
    # Check established socket on 16067 (Sunlogin desktopagent channel)
    estab_16067 = False
    try:
        out = subprocess.check_output(["ss", "-tnH"], text=True, timeout=2.0)
        for ln in out.splitlines():
            if "ESTAB" in ln and ":16067" in ln:
                estab_16067 = True
                break
    except Exception:
        pass
    return {
        "procs": procs,
        "owners": sorted({p["user"] for p in procs}),
        "has_desktop_agent": has_desktop_agent,
        "estab_16067": estab_16067,
        "remote_connected": bool(has_desktop_agent and estab_16067),
    }


class WindowTelemetryMonitor:
    """Combined 100 Hz VisCDF schedstat + 10 Hz host core-occupancy + Sunlogin monitor."""

    def __init__(self, critical_cores: Set[int], all_p_cores: Optional[Set[int]] = None) -> None:
        self.critical_cores = set(critical_cores)
        self.all_p_cores = set(all_p_cores) if all_p_cores is not None else set(range(0, 16))
        self._stop = threading.Event()
        self._t_sched: Optional[threading.Thread] = None
        self._t_host: Optional[threading.Thread] = None

        # Multi-thread VisCDF schedstat samples:
        # tid -> list of (mono_ns, cpu_ns, rq_ns, cpu_id)
        self.viscdf_pid: Optional[int] = None
        self.viscdf_thr_samples: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)

        # 10 Hz foreign core occupancy & Sunlogin & confidence_map thread stats
        self._foreign_crit_s: Dict[str, float] = defaultdict(float)
        self._foreign_p_s: Dict[str, float] = defaultdict(float)
        self._sunlogin_cpu_samples: List[float] = []
        self._sunlogin_desktop_cpu_samples: List[float] = []
        self._sunlogin_remote_ticks = 0
        self._host_ticks = 0
        self._host_wall_s = 0.0
        self._map_pid: Optional[int] = None
        self._map_thr_jiffies: Dict[int, Tuple[int, int, str]] = {}  # tid -> (first_j, last_j, comm)
        self._map_span_wall_s = 0.0

    def start(self) -> None:
        self._t_sched = threading.Thread(target=self._run_schedstat_100hz, daemon=True)
        self._t_host = threading.Thread(target=self._run_host_10hz, daemon=True)
        self._t_sched.start()
        self._t_host.start()

    def stop(self) -> None:
        self._stop.set()
        if self._t_sched is not None:
            self._t_sched.join(timeout=3.0)
        if self._t_host is not None:
            self._t_host.join(timeout=3.0)

    def _pin_self_ecore(self) -> None:
        try:
            os.sched_setaffinity(0, set(E_CORES))
        except Exception:
            pass

    def _find_pid_by_token(self, token: str) -> Optional[int]:
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            pid = int(name)
            cmd = _read_cmdline(pid)
            if token in cmd and "bash -lc" not in cmd and "/bin/sh" not in cmd:
                return pid
        return None

    def _run_schedstat_100hz(self) -> None:
        """Sample ALL threads of vbc_deadline_waypoint_online_node.py (rospy.Timer runs on worker TID != PID!)."""
        self._pin_self_ecore()
        vpid: Optional[int] = None
        last_scan = 0.0
        cached_tids: List[int] = []
        last_tid_refresh = 0.0
        while not self._stop.is_set():
            t_loop = time.monotonic()
            if vpid is None or not os.path.exists(f"/proc/{vpid}/schedstat"):
                if t_loop - last_scan >= 0.5:
                    vpid = self._find_pid_by_token("vbc_deadline_waypoint_online_node.py")
                    if vpid is not None:
                        self.viscdf_pid = vpid
                        cached_tids = []
                        last_tid_refresh = 0.0
                    last_scan = t_loop
                self._stop.wait(0.05)
                continue

            if t_loop - last_tid_refresh >= 0.25 or not cached_tids:
                try:
                    cached_tids = [int(x) for x in os.listdir(f"/proc/{vpid}/task") if x.isdigit()]
                    last_tid_refresh = t_loop
                except Exception:
                    vpid = None
                    continue

            mono_ns = time.monotonic_ns()
            for tid in cached_tids:
                try:
                    ss = Path(f"/proc/{vpid}/task/{tid}/schedstat").read_text().split()
                    st = Path(f"/proc/{vpid}/task/{tid}/stat").read_text()
                    parsed = _parse_stat_jiffies_and_cpu(st)
                    if len(ss) >= 2 and parsed is not None:
                        self.viscdf_thr_samples[tid].append((mono_ns, int(ss[0]), int(ss[1]), parsed[1]))
                except Exception:
                    pass

            elapsed = time.monotonic() - t_loop
            sleep_s = 0.015 - elapsed  # ~66-100 Hz across all threads of VisCDF node on E-cores
            if sleep_s > 0.0005:
                self._stop.wait(sleep_s)

    def _run_host_10hz(self) -> None:
        self._pin_self_ecore()
        prev_tid_jiffies: Dict[Tuple[int, int], int] = {}
        pid_meta_cache: Dict[int, Tuple[bool, str, bool, bool]] = {}  # pid -> (is_ours, label, is_sunlogin, is_sun_desktop)
        t_prev = time.monotonic()
        t_start_map: Optional[float] = None
        t_last_map: Optional[float] = None

        while not self._stop.is_set():
            t_now = time.monotonic()
            dt = t_now - t_prev
            if dt < 0.08:
                self._stop.wait(0.10 - dt)
                continue
            t_prev = t_now
            self._host_ticks += 1
            self._host_wall_s += dt

            sun_jiff_delta = 0
            sun_desk_jiff_delta = 0
            sun_desk_alive = False

            live_pids: Set[int] = set()
            for name in os.listdir("/proc"):
                if not name.isdigit():
                    continue
                pid = int(name)
                live_pids.add(pid)
                meta = pid_meta_cache.get(pid)
                if meta is None:
                    cmd = _read_cmdline(pid)
                    comm = _read_comm(pid)
                    is_ours = any(tok in cmd for tok in OUR_CMD_TOKENS)
                    low = cmd.lower()
                    is_sun = ("sunlogin" in low or "oray" in low)
                    is_sun_desk = ("desktopagent" in low or "sunloginclient_desktop" in low)
                    lbl = _short_label(pid, cmd, comm)
                    meta = (is_ours, lbl, is_sun, is_sun_desk)
                    pid_meta_cache[pid] = meta
                    if "confidence_map_node" in cmd and "/bin/sh" not in cmd:
                        self._map_pid = pid
                is_ours, lbl, is_sun, is_sun_desk = meta
                if is_sun_desk:
                    sun_desk_alive = True

                # Only inspect threads for foreign procs, sunlogin, or confidence_map_node (keeps 10 Hz sampler <2% E-core CPU!)
                if is_ours and pid != self._map_pid:
                    continue

                try:
                    tids = [int(x) for x in os.listdir(f"/proc/{pid}/task") if x.isdigit()]
                except Exception:
                    continue

                for tid in tids:
                    try:
                        st = Path(f"/proc/{pid}/task/{tid}/stat").read_text()
                    except Exception:
                        continue
                    parsed = _parse_stat_jiffies_and_cpu(st)
                    if parsed is None:
                        continue
                    jiff, cpu_id = parsed
                    key = (pid, tid)
                    old_j = prev_tid_jiffies.get(key)
                    prev_tid_jiffies[key] = jiff

                    if pid == self._map_pid:
                        if t_start_map is None:
                            t_start_map = t_now
                        t_last_map = t_now
                        if tid not in self._map_thr_jiffies:
                            tcomm = _read_comm(tid) if tid == pid else ""
                            try:
                                tcomm = Path(f"/proc/{pid}/task/{tid}/comm").read_text(errors="replace").strip()
                            except Exception:
                                pass
                            self._map_thr_jiffies[tid] = (jiff, jiff, tcomm)
                        else:
                            fj, _, tc = self._map_thr_jiffies[tid]
                            self._map_thr_jiffies[tid] = (fj, jiff, tc)
                        continue

                    if old_j is None or jiff <= old_j:
                        continue
                    dj = jiff - old_j
                    dsec = dj / float(CLK_TCK)
                    if is_sun:
                        sun_jiff_delta += dj
                        if is_sun_desk:
                            sun_desk_jiff_delta += dj
                    if not is_ours:
                        if cpu_id in self.critical_cores:
                            self._foreign_crit_s[lbl] += dsec
                        if cpu_id in self.all_p_cores:
                            self._foreign_p_s[lbl] += dsec

            if self._host_ticks > 1:
                sun_pct = 100.0 * (sun_jiff_delta / float(CLK_TCK)) / max(1e-6, dt)
                desk_pct = 100.0 * (sun_desk_jiff_delta / float(CLK_TCK)) / max(1e-6, dt)
                self._sunlogin_cpu_samples.append(sun_pct)
                self._sunlogin_desktop_cpu_samples.append(desk_pct)
                if sun_desk_alive and desk_pct >= 1.0:
                    self._sunlogin_remote_ticks += 1

            # Prune dead PIDs from cache periodically
            if self._host_ticks % 50 == 0:
                for p in list(pid_meta_cache.keys()):
                    if p not in live_pids:
                        pid_meta_cache.pop(p, None)

            if t_start_map is not None and t_last_map is not None:
                self._map_span_wall_s = max(0.0, t_last_map - t_start_map)

            self._stop.wait(0.095)

    def slice_viscdf_calls(self, viscdf_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Slice multi-thread schedstat timeline by each VisCDF call's [start_mono_ns, end_mono_ns].

        Identifies the exact executing thread (argmax delta_cpu_ns inside [m0, m1]) and also records
        total sibling-thread CPU inside the same VisCDF process (to expose GIL/in-process contention).
        """
        if not self.viscdf_thr_samples or not viscdf_calls:
            return []
        thr_arrays: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for tid, samps in self.viscdf_thr_samples.items():
            if len(samps) < 2:
                continue
            thr_arrays[tid] = (
                np.array([s[0] for s in samps], dtype=np.int64),
                np.array([s[1] for s in samps], dtype=np.int64),
                np.array([s[2] for s in samps], dtype=np.int64),
                np.array([s[3] for s in samps], dtype=np.int32),
            )
        if not thr_arrays:
            return []

        sliced = []
        for c in viscdf_calls:
            m0 = int(c.get("start_mono_ns") or 0)
            m1 = int(c.get("end_mono_ns") or 0)
            wall_ns = max(1, m1 - m0)
            if m0 <= 0 or m1 <= m0:
                continue

            best_tid = None
            best_cpu = -1.0
            best_rq = 0.0
            best_cids: List[int] = []
            tot_proc_cpu = 0.0
            tot_proc_rq = 0.0

            for tid, (ts, cpus, rqs, cids) in thr_arrays.items():
                if m1 < int(ts[0]) - 200_000_000 or m0 > int(ts[-1]) + 200_000_000:
                    continue
                cpu0 = float(np.interp(float(m0), ts.astype(np.float64), cpus.astype(np.float64)))
                cpu1 = float(np.interp(float(m1), ts.astype(np.float64), cpus.astype(np.float64)))
                rq0 = float(np.interp(float(m0), ts.astype(np.float64), rqs.astype(np.float64)))
                rq1 = float(np.interp(float(m1), ts.astype(np.float64), rqs.astype(np.float64)))
                dc = max(0.0, cpu1 - cpu0)
                dr = max(0.0, rq1 - rq0)
                tot_proc_cpu += dc
                tot_proc_rq += dr
                if dc > best_cpu:
                    best_cpu = dc
                    best_rq = dr
                    best_tid = tid
                    i0 = max(0, int(np.searchsorted(ts, m0, "right")) - 1)
                    i1 = min(len(ts) - 1, int(np.searchsorted(ts, m1, "left")))
                    best_cids = cids[i0:i1 + 1].tolist() if i1 >= i0 else [int(cids[i0])]

            if best_tid is None or best_cpu < 0.0:
                continue
            d_cpu = min(float(wall_ns), best_cpu)
            d_rq = min(float(wall_ns) - d_cpu, best_rq)
            d_blk = max(0.0, float(wall_ns) - d_cpu - d_rq)
            sibling_cpu_ms = max(0.0, tot_proc_cpu - best_cpu) * 1e-6
            e_frac = float(np.mean([1.0 if x in E_CORES else 0.0 for x in best_cids])) if best_cids else 0.0

            sliced.append({
                "exec_tid": int(best_tid),
                "wall_ms": round(wall_ns * 1e-6, 2),
                "cpu_ms": round(d_cpu * 1e-6, 2),
                "rq_ms": round(d_rq * 1e-6, 2),
                "blocked_ms": round(d_blk * 1e-6, 2),
                "sibling_cpu_ms": round(sibling_cpu_ms, 2),
                "cpu_pct": round(100.0 * d_cpu / wall_ns, 2),
                "rq_pct": round(100.0 * d_rq / wall_ns, 2),
                "blocked_pct": round(100.0 * d_blk / wall_ns, 2),
                "e_core_pct": round(100.0 * e_frac, 2),
                "cpus_seen": sorted(set(int(x) for x in best_cids)),
            })
        return sliced

    def summarize(self) -> Dict[str, Any]:
        wall_s = max(1e-6, self._host_wall_s)
        n_crit = max(1, len(self.critical_cores))
        n_p = max(1, len(self.all_p_cores))

        # Foreign occupancy as % of total critical-core capacity AND as single-core % (100% = 1 full core)
        crit_ranked = sorted(
            [
                {
                    "proc": k,
                    "cpu_pct_of_1core": round(100.0 * v / wall_s, 2),
                    "pct_of_critical_cores": round(100.0 * v / (wall_s * n_crit), 2),
                    "cpu_s": round(v, 3),
                }
                for k, v in self._foreign_crit_s.items()
            ],
            key=lambda x: x["cpu_s"],
            reverse=True,
        )
        p_ranked = sorted(
            [
                {
                    "proc": k,
                    "cpu_pct_of_1core": round(100.0 * v / wall_s, 2),
                    "pct_of_p_cores": round(100.0 * v / (wall_s * n_p), 2),
                }
                for k, v in self._foreign_p_s.items()
            ],
            key=lambda x: x["cpu_pct_of_1core"],
            reverse=True,
        )

        # Sunlogin summary
        sun_snap = detect_sunlogin_snapshot()
        sun_mean = round(float(np.mean(self._sunlogin_cpu_samples)), 2) if self._sunlogin_cpu_samples else 0.0
        sun_max = round(float(np.max(self._sunlogin_cpu_samples)), 2) if self._sunlogin_cpu_samples else 0.0
        desk_mean = round(float(np.mean(self._sunlogin_desktop_cpu_samples)), 2) if self._sunlogin_desktop_cpu_samples else 0.0
        remote_active = bool(sun_snap["remote_connected"] or desk_mean >= 3.0)

        # confidence_map_node per-thread CPU% (for P0.3 live snapshot overhead reporting!)
        map_threads = []
        if self._map_span_wall_s > 1.0:
            for tid, (j0, j1, comm) in self._map_thr_jiffies.items():
                pct_1core = round(100.0 * ((j1 - j0) / float(CLK_TCK)) / self._map_span_wall_s, 2)
                map_threads.append({"tid": tid, "is_main": tid == self._map_pid, "comm": comm, "cpu_pct": pct_1core})
            map_threads.sort(key=lambda x: x["cpu_pct"], reverse=True)

        return {
            "host_sample_wall_s": round(wall_s, 2),
            "critical_cores": sorted(self.critical_cores),
            "viscdf_schedstat_samples": sum(len(v) for v in self.viscdf_thr_samples.values()),
            "viscdf_tracked_threads": len(self.viscdf_thr_samples),
            "foreign_critical_top10": crit_ranked[:10],
            "foreign_critical_total_pct_of_cap": round(sum(x["pct_of_critical_cores"] for x in crit_ranked), 2),
            "foreign_p_cores_top10": p_ranked[:10],
            "sunlogin": {
                "owners": sun_snap["owners"],
                "mean_cpu_pct": sun_mean,
                "max_cpu_pct": sun_max,
                "desktopagent_mean_cpu_pct": desk_mean,
                "remote_connected": remote_active,
                "estab_16067": sun_snap["estab_16067"],
            },
            "confidence_map_threads": map_threads,
            "confidence_map_total_cpu_pct": round(sum(x["cpu_pct"] for x in map_threads), 2),
            "confidence_map_worker_threads_cpu_pct": round(sum(x["cpu_pct"] for x in map_threads if not x["is_main"]), 2),
        }
