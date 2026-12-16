#!/usr/bin/env python3
"""SPD-1 P2 Load Group: Gazebo running an idle dev scene (sc06) + GCDF GPU worker active,
measuring 40 calls each for Reference (CPU-12) and best 2 configs (CPU-1-pin, GPU+CPU1-pin),
while sampling GPU VRAM and utilization via nvidia-smi.

Strictly read-only on frozen builds & Round 39 records; uses ONLY dev scene 06.
Labeled 揭盲后探索性 (post_unblinding_exploratory).
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_P2 = STUDY / "viscdf_spd1" / "P2"
CALLS_JSON = OUT_P2 / "r39_f3ap_340_calls.json"
WORKER = WT / "experiments/viscdf_spd1/spd1_p2_replay_worker.py"
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
GCDF_CKPT = ROOT / "src/care_collision_cdf/checkpoints/yiming_cdf/model_dict_signed.pt"
DEV_CATALOG = STUDY / "viscdf_round37/P3/dev_scene_catalog.json"

NCDF_PY = "/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python"
VISCDF_PY = "/home/zhicheng/miniconda3/envs/viscdf/bin/python"

LOAD_CONFIGS = [
    dict(name="CPU-12", py=NCDF_PY, device="cpu", threads=12, cpu_list=None, tf32=None),
    dict(name="CPU-1-pin", py=NCDF_PY, device="cpu", threads=1, cpu_list="12,14", tf32=None),
    dict(name="GPU+CPU1-pin", py=VISCDF_PY, device="cuda", threads=1, cpu_list="12,14", tf32="0"),
]


class GpuSampler:
    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.samples: List[Dict[str, float]] = []
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._th.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        self._th.join(timeout=3.0)
        if not self.samples:
            return {"n_samples": 0, "vram_mib_max": None, "vram_mib_median": None, "gpu_util_pct_max": None, "gpu_util_pct_mean": None}
        vrams = sorted(s["vram_mib"] for s in self.samples)
        utils = [s["gpu_util_pct"] for s in self.samples]
        return {
            "n_samples": len(self.samples),
            "vram_mib_min": round(vrams[0], 1),
            "vram_mib_median": round(vrams[len(vrams) // 2], 1),
            "vram_mib_max": round(vrams[-1], 1),
            "gpu_util_pct_mean": round(sum(utils) / len(utils), 1),
            "gpu_util_pct_max": round(max(utils), 1),
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                    text=True, timeout=2.0,
                ).strip().splitlines()[0]
                vram_s, util_s = [x.strip() for x in out.split(",")]
                self.samples.append({"vram_mib": float(vram_s), "gpu_util_pct": float(util_s)})
            except Exception:
                pass
            self._stop.wait(self.interval_s)


def kill_pg(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def main() -> None:
    OUT_P2.mkdir(parents=True, exist_ok=True)
    cat = json.loads(DEV_CATALOG.read_text())
    sc06 = next(w for w in cat["windows"] if int(w["layout"]) == 6)
    world_file = sc06["world"]
    assert Path(world_file).is_file(), f"Missing dev scene 06 world: {world_file}"
    print(f"[LOAD] Dev scene 06 world: {world_file}", flush=True)

    # Display env (matches launcher34)
    disp_env = dict(os.environ)
    prep_p = STUDY / "viscdf_round32/windows/c642pc019e1retry1/prepared.json"
    if prep_p.is_file():
        pe = json.loads(prep_p.read_text())["environment"]
        for k in ("DISPLAY", "XAUTHORITY", "CARE_RENDERER"):
            if k in pe:
                disp_env[k] = pe[k]
    disp_env["ROS_MASTER_URI"] = "http://127.0.0.1:12977"
    disp_env["GAZEBO_MASTER_URI"] = "http://127.0.0.1:12978"

    tmp_dir = Path("/tmp/spd1_p2_load")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sock_path = tmp_dir / "gcdf_load.sock"
    for fn in (sock_path, tmp_dir / "gcdf_attest.json", tmp_dir / "gcdf_audit.json"):
        if fn.exists():
            fn.unlink()

    roscore_p = None
    gazebo_p = None
    gcdf_p = None

    try:
        # 1. Start isolated roscore
        roscore_p = subprocess.Popen(
            ["bash", "-lc", "source /opt/ros/noetic/setup.bash && exec roscore -p 12977"],
            env=disp_env, stdout=open(tmp_dir / "roscore.log", "w"), stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        time.sleep(2.0)

        # 2. Start headless Gazebo on dev scene 06
        gz_cmd = (
            f"source /opt/ros/noetic/setup.bash && source {ROOT}/devel/setup.bash && "
            f"exec roslaunch arm_description gazebo_velocity_control.launch "
            f"world_name:={world_file} gazebo_gui:=false use_rviz:=false"
        )
        gazebo_p = subprocess.Popen(
            ["bash", "-lc", gz_cmd],
            env=disp_env, stdout=open(tmp_dir / "gazebo.log", "w"), stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # 3. Start GCDF GPU worker in viscdf env on cuda
        gcdf_sha = hashlib.sha256(GCDF_CKPT.read_bytes()).hexdigest()
        gcdf_cmd = [
            VISCDF_PY, "-u",
            str(FROZEN_TREE / "src/care_collision_cdf/scripts/collision_cdf_gpu_worker.py"),
            "--checkpoint", str(GCDF_CKPT),
            "--activation", "relu",
            "--checkpoint-key", "latest",
            "--expected-checkpoint-sha256", gcdf_sha,
            "--model-attestation", str(tmp_dir / "gcdf_attest.json"),
            "--domain-audit", str(tmp_dir / "gcdf_audit.json"),
            "--device", "cuda",
            "--socket", str(sock_path),
            "--max-pairs", "8000",
            "--warmup-pairs", "2048",
        ]
        gcdf_p = subprocess.Popen(
            gcdf_cmd, env=disp_env,
            stdout=open(tmp_dir / "gcdf_worker.log", "w"), stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # Wait for GCDF socket and Gazebo /care_arm/joint_states
        t_wait = time.monotonic()
        gz_ready = False
        while time.monotonic() - t_wait < 45.0:
            if sock_path.exists() and not gz_ready:
                chk = subprocess.run(
                    ["bash", "-lc", "source /opt/ros/noetic/setup.bash && rostopic echo -n 1 /care_arm/joint_states >/dev/null 2>&1"],
                    env=disp_env, timeout=5,
                )
                if chk.returncode == 0:
                    gz_ready = True
                    break
            time.sleep(0.5)
        if not (sock_path.exists() and gz_ready):
            raise RuntimeError(f"Load env failed to become ready (sock={sock_path.exists()}, gz={gz_ready})")
        time.sleep(2.0)
        print("[LOAD] Gazebo (dev sc06) + GCDF GPU worker READY!", flush=True)

        # Sample baseline GPU VRAM/util before VisCDF calls
        base_sampler = GpuSampler(0.25)
        base_sampler.start()
        time.sleep(2.0)
        base_gpu = base_sampler.stop()
        print("[LOAD] Baseline (Gazebo + GCDF only) GPU:", base_gpu, flush=True)

        rows_out = []
        for cfg in LOAD_CONFIGS:
            out_p = OUT_P2 / f"load40_{cfg['name'].replace('+', '_')}.json"
            env = dict(os.environ)
            if cfg["name"] != "CPU-12":
                t = str(cfg["threads"])
                env["OMP_NUM_THREADS"] = t
                env["MKL_NUM_THREADS"] = t
                env["OPENBLAS_NUM_THREADS"] = t
                env["NUMEXPR_NUM_THREADS"] = t
            else:
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    env.pop(k, None)
            if cfg["tf32"] is not None:
                env["NVIDIA_TF32_OVERRIDE"] = cfg["tf32"]
            else:
                env.pop("NVIDIA_TF32_OVERRIDE", None)

            cmd = []
            if cfg["cpu_list"]:
                cmd.extend(["taskset", "-c", cfg["cpu_list"]])
            cmd.extend([
                cfg["py"], str(WORKER),
                "--calls-json", str(CALLS_JSON),
                "--out-json", str(out_p),
                "--config-name", cfg["name"] + "_load40",
                "--device", cfg["device"],
                "--threads", str(cfg["threads"]),
                "--limit", "40",
            ])

            sampler = GpuSampler(0.25)
            sampler.start()
            subprocess.run(cmd, env=env, check=True)
            gpu_stats = sampler.stop()

            res = json.loads(out_p.read_text())
            row = {
                "config_name": cfg["name"],
                "n_calls": res["n_calls"],
                "wall_p50_s": res["wall_p50_s"],
                "wall_p95_s": res["wall_p95_s"],
                "wall_max_s": res["wall_max_s"],
                "wall_mean_s": res["wall_mean_s"],
                "v2_pass": bool(res["wall_p95_s"] <= 1.0 and res["wall_max_s"] <= 2.0),
                "gpu_stats": gpu_stats,
            }
            rows_out.append(row)
            print(
                f"[LOAD] {cfg['name']:14s} | p50/p95/max={row['wall_p50_s']:.3f}/{row['wall_p95_s']:.3f}/{row['wall_max_s']:.3f}s "
                f"| V2={row['v2_pass']} | VRAM max={gpu_stats['vram_mib_max']} MiB | GPU util mean/max={gpu_stats['gpu_util_pct_mean']}/{gpu_stats['gpu_util_pct_max']}%",
                flush=True,
            )

        summary = {
            "analysis_status": "揭盲后探索性 (post_unblinding_exploratory)",
            "load_scene": "dev sc06 (idle Gazebo + active GCDF GPU worker)",
            "baseline_gpu_gazebo_plus_gcdf": base_gpu,
            "rows": rows_out,
        }
        (OUT_P2 / "P2_load_group.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    finally:
        kill_pg(gcdf_p)
        kill_pg(gazebo_p)
        kill_pg(roscore_p)
        # Belt-and-suspenders cleanup of any lingering gzserver on 12978
        subprocess.run(["bash", "-lc", "pkill -f '12977|12978|gcdf_load.sock' 2>/dev/null || true"], check=False)


if __name__ == "__main__":
    main()
