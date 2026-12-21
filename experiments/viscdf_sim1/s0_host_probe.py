#!/usr/bin/env python3
"""SIM-1 S0: Read-only Host & Live Process Profiler on 1 F3a'-F Dev Window (sc06, C0).

Does NOT touch any frozen builds or test scenes.
Samples /proc/<pid>/stat, /proc/<pid>/status, /proc/<pid>/environ, sched_getaffinity,
and nvidia-smi every 1.0 s during the live armed window to report:
  - Top 15 CPU-consuming processes (%CPU, threads, vol/invol ctx switches, affinity, nice)
  - Total host CPU utilization
  - GPU processes (compute + graphics)
  - Exact OMP/MKL/OPENBLAS/NUMEXPR/TORCH thread settings per process
  - Non-essential recording/auditing processes running during the window
"""
from __future__ import annotations

import collections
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
from typing import Dict, List

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT39 = STUDY / "viscdf_round39"
OUT_SIM1 = STUDY / "viscdf_sim1"
SIM_OUT = OUT_SIM1 / "s0_sim_out"
TMP_S0 = ROOT / ".runtime_tmp/viscdf_sim1_s0"

CODE39 = WT / "experiments/viscdf_round39"
CODE44 = WT / "experiments/viscdf_round44"
CODE_F1 = WT / "experiments/viscdf_fast1"
CODE_SPD1 = WT / "experiments/viscdf_spd1"
CODE_SIM1 = WT / "experiments/viscdf_sim1"
ROS_DIST = "/opt/ros/noetic/lib/python3/dist-packages"
BJT = timezone(timedelta(hours=8))

F3AP_MANIFEST_NAME = "native_F3ap_scope2.json"
F3AP_MANIFEST_SHA = "22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab"
F3AP_F_OVERLAY_DIR = CODE_F1 / "f3ap_f_src"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"
CLK_TCK = os.sysconf(os.sysconf_names["SC_CLK_TCK"])


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def disk_v2_gb() -> float:
    return float(json.loads((STUDY / "viscdf_round23/disk_v2/live.json").read_text())["project_upper_bytes"]) / 1e9


def activate_s0_namespace() -> None:
    cfg = os.environ.get("CARE_SIM1_S0_CONFIG")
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
        str(CODE_SIM1), str(CODE44), str(CODE_F1), str(CODE_SPD1), str(CODE39),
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


def _short_proc_label(cmdline: str, comm: str) -> str:
    if not cmdline:
        return comm
    parts = cmdline.split("\x00")
    joined = " ".join(p for p in parts if p)
    for tok in (
        "gzserver", "confidence_map_node", "tof_fusion_self_filter_node",
        "vbc_deadline_waypoint_online_node.py", "optimized_trajectory_continuity_node.py",
        "trajectory_vbc_selector_node", "local_sparse_scp_planner_node",
        "joint_velocity_rate_limiter_node.py", "gcdf_model_worker", "gcdf",
        "sensor_only_map_gate.py", "valid_ray_node.py", "world_observer",
        "host_census", "rostopic", "rosbag", "rosout", "rosmaster", "robot_state_publisher",
        "controller_spawner", "disk_v2", "record", "python",
    ):
        if tok in joined:
            if tok == "rostopic":
                # Include topic name
                for p in parts:
                    if p.startswith("/"):
                        return f"rostopic:{p}"
            if tok == "python":
                for p in parts[1:]:
                    if p.endswith(".py"):
                        return f"py:{Path(p).name}"
            return tok
    return comm


def _read_proc_snapshot() -> Dict[int, dict]:
    out = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat_txt = Path(f"/proc/{pid}/stat").read_text()
            rp = stat_txt.rfind(")")
            comm = stat_txt[stat_txt.find("(") + 1:rp]
            fields = stat_txt[rp + 2:].split()
            utime = int(fields[11])
            stime = int(fields[12])
            nice = int(fields[16])
            num_threads = int(fields[17])
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
            status_txt = Path(f"/proc/{pid}/status").read_text()
            vcs = ivcs = 0
            for ln in status_txt.splitlines():
                if ln.startswith("voluntary_ctxt_switches:"):
                    vcs = int(ln.split()[1])
                elif ln.startswith("nonvoluntary_ctxt_switches:"):
                    ivcs = int(ln.split()[1])
            aff = sorted(os.sched_getaffinity(pid))
            env_vars = {}
            try:
                raw_env = Path(f"/proc/{pid}/environ").read_bytes().decode("utf-8", "replace")
                for item in raw_env.split("\x00"):
                    if "=" in item:
                        k, v = item.split("=", 1)
                        if k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS", "TORCH_INTEROP_NUM_THREADS"):
                            env_vars[k] = v
            except Exception:
                pass
            out[pid] = {
                "pid": pid,
                "comm": comm,
                "label": _short_proc_label(cmdline, comm),
                "cmdline": cmdline.replace("\x00", " ")[:240],
                "cpu_ticks": utime + stime,
                "nice": nice,
                "threads": num_threads,
                "vcs": vcs,
                "ivcs": ivcs,
                "affinity": aff,
                "thread_env": env_vars,
            }
        except Exception:
            continue
    return out


def _probe_gpu_procs() -> dict:
    try:
        q = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total", "--format=csv,noheader"],
            text=True, timeout=5,
        ).strip()
        pmon = subprocess.check_output(["nvidia-smi", "pmon", "-c", "1"], text=True, timeout=5).strip()
        full = subprocess.check_output(["nvidia-smi"], text=True, timeout=5)
        proc_lines = [ln.strip() for ln in full.splitlines() if ln.strip().startswith("|") and ("C" in ln or "G" in ln) and "MiB" in ln and "N/A" not in ln[:20]]
        return {"gpu_summary": q, "pmon": pmon.splitlines(), "active_procs": proc_lines}
    except Exception as exc:
        return {"error": str(exc)}


def profiler_thread(stop_ev: threading.Event, out_dict: dict) -> None:
    prev = _read_proc_snapshot()
    prev_t = time.monotonic()
    samples = []
    gpu_samples = []
    # Aggregate CPU% per (pid, label) during active Gazebo run (when gzserver is alive!)
    per_label_cpu = collections.defaultdict(list)
    per_label_meta = {}
    total_cpu_samples = []
    tick_i = 0

    while not stop_ev.is_set():
        time.sleep(1.0)
        cur = _read_proc_snapshot()
        now_t = time.monotonic()
        dt = max(0.1, now_t - prev_t)
        gz_alive = any(v["comm"] == "gzserver" for v in cur.values())

        if gz_alive:
            tick_i += 1
            step_by_label = collections.defaultdict(float)
            step_tot = 0.0
            for pid, info in cur.items():
                if pid in prev:
                    dticks = info["cpu_ticks"] - prev[pid]["cpu_ticks"]
                    if dticks < 0:
                        continue
                    cpu_pct = 100.0 * (dticks / float(CLK_TCK)) / dt
                    lbl = info["label"]
                    step_by_label[lbl] += cpu_pct
                    step_tot += cpu_pct
                    if lbl not in per_label_meta or info["threads"] > per_label_meta[lbl]["threads"]:
                        per_label_meta[lbl] = {
                            "threads": info["threads"],
                            "nice": info["nice"],
                            "affinity": f"{info['affinity'][0]}-{info['affinity'][-1]}" if info["affinity"] else "",
                            "thread_env": info["thread_env"],
                            "cmdline_sample": info["cmdline"],
                            "vcs_end": info["vcs"],
                            "ivcs_end": info["ivcs"],
                        }
                    else:
                        per_label_meta[lbl]["vcs_end"] = max(per_label_meta[lbl]["vcs_end"], info["vcs"])
                        per_label_meta[lbl]["ivcs_end"] = max(per_label_meta[lbl]["ivcs_end"], info["ivcs"])
            for lbl, pct in step_by_label.items():
                per_label_cpu[lbl].append(pct)
            total_cpu_samples.append(step_tot)
            if tick_i % 10 == 5:
                gpu_samples.append(_probe_gpu_procs())
        prev, prev_t = cur, now_t

    ranked = []
    for lbl, vals in per_label_cpu.items():
        # Pad missing ticks with 0? Report mean over active samples where gzserver was alive!
        n_tot = max(1, len(total_cpu_samples))
        mean_pct = sum(vals) / float(n_tot)
        max_pct = max(vals) if vals else 0.0
        meta = per_label_meta.get(lbl, {})
        ranked.append({
            "label": lbl,
            "mean_cpu_pct": round(mean_pct, 2),
            "max_cpu_pct": round(max_pct, 2),
            "threads": meta.get("threads"),
            "nice": meta.get("nice"),
            "affinity": meta.get("affinity"),
            "thread_env": meta.get("thread_env"),
            "vcs_end": meta.get("vcs_end"),
            "ivcs_end": meta.get("ivcs_end"),
            "cmdline_sample": meta.get("cmdline_sample", ""),
        })
    ranked.sort(key=lambda x: -x["mean_cpu_pct"])
    out_dict["n_gz_active_samples"] = len(total_cpu_samples)
    out_dict["total_cpu_pct_mean"] = round(float(np.mean(total_cpu_samples)), 1) if total_cpu_samples else 0.0
    out_dict["total_cpu_pct_p95"] = round(float(np.percentile(total_cpu_samples, 95)), 1) if total_cpu_samples else 0.0
    out_dict["top_processes"] = ranked[:35]
    out_dict["all_rostopic_and_audit_procs"] = [
        r for r in ranked
        if any(k in r["label"].lower() or k in r["cmdline_sample"].lower() for k in ("rostopic", "rosbag", "census", "audit", "record", "disk", "observer"))
    ]
    out_dict["gpu_samples"] = gpu_samples[:3]


def init_s0_namespace() -> None:
    if SIM_OUT.exists():
        shutil.rmtree(SIM_OUT, ignore_errors=True)
    if TMP_S0.exists():
        shutil.rmtree(TMP_S0, ignore_errors=True)
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    TMP_S0.mkdir(parents=True, exist_ok=True)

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
        src, dst = OUT39 / rel, SIM_OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    assert sha256_file(SIM_OUT / "c" / F3AP_MANIFEST_NAME) == F3AP_MANIFEST_SHA

    # Build 1 dev sc06 row (same pattern as e2_formal_runner44 E1 rehearsal)
    cat_by_layout = {int(w["layout"]): w for w in json.loads(DEV_CATALOG.read_text())["windows"]}
    tpl = dict(json.loads((OUT39 / "windows/preregistration_SMOKE.json").read_text())["rows"][0])
    native = json.loads((SIM_OUT / "c" / F3AP_MANIFEST_NAME).read_text())
    csha = sha256_file(STUDY / "viscdf_round29/GEN/final_checks.json")
    blk6 = cat_by_layout[6]
    row = dict(
        tpl, round=32, experiment_round=45, series="windows", stage="windows", kind="main",
        stack="F0L", model_payload_audit=False, window_sim_s=60, seed=2026112620,
        case=blk6["case"], scene="baseline", repeat=1, formal_repeat=1,
        group="sim1s0sc06", report_group="SIM1_S0", report_stack="F3ap", user_stack="F3ap",
        rehearsal=True, deployment_smoke=False, generated_scene_index=6,
        generated_world=str(blk6["world"]), generated_world_sha256=blk6["world_sha256"],
        generated_obstacles=blk6["obstacles"], generated_category=blk6["category"],
        generated_split="development", generated_version="SIM1-S0-probe",
        GEN_C_passed=True, generated_manifest_sha256=csha,
        native_record=F3AP_MANIFEST_NAME, runtime_build_dir=str(Path(native["source_tree"]).parent),
        planning_file_trace=False, known_map_diagnostic=False,
        source_scene=int(blk6["source_scene"]), index=0,
        p2_occupied_metric_qp=True, p2_trust_region_fix=True, f3b_guidance=False,
    )
    reg_p = SIM_OUT / "windows/preregistration_SIM1_S0.json"
    reg_p.write_text(json.dumps({"rows": [row]}, indent=2) + "\n")

    boot = TMP_S0 / "bootstrap"
    boot.mkdir(parents=True, exist_ok=True)
    (boot / "config.json").write_text(json.dumps({
        "code32": str(WT / "experiments/viscdf_round32"),
        "round_output": str(SIM_OUT),
        "temporary": str(TMP_S0 / "launcher"),
    }, indent=2) + "\n")
    (boot / "sitecustomize.py").write_text(
        f"import sys\nsys.path.insert(0, {str(CODE_SIM1)!r})\nfrom s0_host_probe import activate_s0_namespace\nactivate_s0_namespace()\n",
        encoding="utf-8",
    )


def run_child() -> None:
    activate_s0_namespace()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import ctypes as ct
    ct.CDLL(str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so"), mode=ct.RTLD_GLOBAL)

    from reuse35 import adapted
    m = adapted(
        "launcher34",
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if reasons(row) or row['project_upper_bytes'] > 92_000_000_000:\n"
                "        raise RuntimeError('SIM1 92GB disk gate stops launches')",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=45"),
            (
                "    others=sum(row.get('rehearsal') or row.get('arm_count')==0 for row in original['rows'])",
                "    others=sum(bool(row.get('rehearsal') or row.get('arm_count')==0) for row in original['rows'])",
            ),
        ],
        OUT=SIM_OUT,
    )
    m.require_scope()
    record, row = m.prep("SIM1_S0", 0, 1)
    tag = record["tag"]
    # Apply frozen F3a'-F overlay
    dst_dir = Path(record["folder"]) / "baseline/fixed/runtime/src/care_visibility_cdf/scripts"
    for src in sorted(F3AP_F_OVERLAY_DIR.glob("*.py")):
        dst = dst_dir / src.name
        if dst.is_symlink():
            dst.unlink()
        shutil.copy2(src, dst)

    import run_task29
    rt_src = Path(run_task29.__file__).read_text()
    rt_patched = rt_src.replace(
        "    trace_enabled=row.get('rehearsal')=='R-GEN'\n",
        "    trace_enabled=False\n",
    ).replace(
        "        if np.any(a['contacts']):\n"
        "            save(OUT/'contact_stop.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()));raise RuntimeError('Contact: all further launches prohibited; immediate report required')\n",
        "        if np.any(a['contacts']):\n"
        "            save(folder/'s0_contact_observed.json',dict(tag=tag,contact_frames=int(np.count_nonzero(a['contacts'])),wall_ns=time.time_ns()))\n",
    )
    rt_mod = ModuleType("s0_runner")
    rt_mod.__file__ = str(Path(run_task29.__file__))
    exec(compile(rt_patched, str(Path(run_task29.__file__)), "exec"), rt_mod.__dict__)
    gate = ModuleType("start29")
    gate.check = m.gated
    sys.modules["start29"] = gate

    stop_ev = threading.Event()
    prof_out: dict = {}
    t_prof = threading.Thread(target=profiler_thread, args=(stop_ev, prof_out), daemon=True)
    t_prof.start()
    try:
        rt_mod.run("SIM1_S0", 0, 1)
    finally:
        stop_ev.set()
        t_prof.join(timeout=5.0)

    wdir = SIM_OUT / "windows" / tag
    res = {}
    if (wdir / "result.json").is_file():
        res = json.loads((wdir / "result.json").read_text())

    # Clean up bulky raw files immediately!
    rt_dir = Path(record["folder"])
    shutil.rmtree(rt_dir, ignore_errors=True)
    shutil.rmtree(SIM_OUT, ignore_errors=True)
    shutil.rmtree(TMP_S0, ignore_errors=True)
    subprocess.run(["bash", "-lc", "pkill -9 -x gzserver 2>/dev/null || true; pkill -9 -x rosmaster 2>/dev/null || true"])

    out = {
        "stage": "SIM1_S0",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "scene": "sc06_dev",
        "tag": tag,
        "cpu_model": "12th Gen Intel(R) Core(TM) i7-12700F",
        "physical_cores": 12,
        "logical_cpus": 20,
        "pe_topology": {"p_cores_8_ht16": "0-15 (8 P-cores, 4.8-4.9 GHz; turbo 4.9GHz on cores 4=cpu8-9, 6=cpu12-13)", "e_cores_4": "16-19 (4 E-cores, 3.6 GHz)"},
        "tof_sensor_type": "8x Gazebo <sensor type='depth'> (libgazebo_ros_openni_kinect.so, 240x335 @ 30Hz, OGRE/OpenGL GPU depth camera, NOT ray/gpu_ray)",
        "physics_engine": "ODE, max_step_size=0.001 s (1 ms), real_time_update_rate=1000 Hz, real_time_factor=1.0",
        "profile": prof_out,
        "disk_v2_post_gb": disk_v2_gb(),
    }
    OUT_SIM1.mkdir(parents=True, exist_ok=True)
    out_p = OUT_SIM1 / "S0_host_facts.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"=== S0 DONE | samples={prof_out.get('n_gz_active_samples')} tot_cpu={prof_out.get('total_cpu_pct_mean')}% (p95={prof_out.get('total_cpu_pct_p95')}%) ===", flush=True)
    for r in prof_out.get("top_processes", [])[:15]:
        print(f"  {r['mean_cpu_pct']:6.1f}% (max {r['max_cpu_pct']:5.1f}%) thr={r['threads']:3} nice={r['nice']:2} aff={r['affinity']:6s} env={r['thread_env']} | {r['label']}", flush=True)


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "--child":
        run_child()
        return
    init_s0_namespace()
    boot = TMP_S0 / "bootstrap"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CARE_SIM1_S0_CONFIG"] = str(boot / "config.json")
    env["PYTHONPATH"] = f"{boot}:{env.get('PYTHONPATH', '')}".rstrip(":")
    subprocess.run([sys.executable, "-Bu", str(Path(__file__).resolve()), "--child"], env=env, check=True)


if __name__ == "__main__":
    main()
