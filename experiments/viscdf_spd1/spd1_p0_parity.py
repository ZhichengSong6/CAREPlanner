#!/usr/bin/env python3
"""SPD-1 P0: Read-only fact check & 100-input forward parity between ncdf_l4c(CPU) and viscdf(CUDA).

Also computes pre-run SHA256 digest of frozen F3a' manifest/tree and Round 39 P5 outputs (for V6).
All outputs labeled 揭盲后探索性 (post_unblinding_exploratory).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_P0 = STUDY / "viscdf_spd1" / "P0"
CKPT = ROOT / "src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt"
FROZEN_F3AP_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
FROZEN_F3AP_MANIFEST = STUDY / "viscdf_round39/c/native_F3ap_scope2.json"

NCDF_PY = "/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python"
VISCDF_PY = "/home/zhicheng/miniconda3/envs/viscdf/bin/python"

DEFAULT_Q_MIN = np.array([-3.14, -2.30, -3.14, -2.65, -3.14, -3.14, -1.20], dtype=np.float32)
DEFAULT_Q_MAX = np.array([3.14, 2.30, 3.14, 2.65, 3.14, 3.14, 1.20], dtype=np.float32)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(root))
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(sha256_file(p).encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def snapshot_protected_shas() -> dict:
    r39_p5 = STUDY / "viscdf_round39/P5"
    r39_files = [
        "test_final_analysis.json",
        "test_final_analysis_original_def.json",
        "test_final_analysis_strict_def.json",
        "amendment_safety_metrics.json",
    ]
    return {
        "checkpoint_v1_sha256": sha256_file(CKPT),
        "frozen_f3ap_manifest_sha256": sha256_file(FROZEN_F3AP_MANIFEST),
        "frozen_f3ap_tree_sha256": sha256_tree(FROZEN_F3AP_TREE),
        "r39_p5_sha256": {fn: sha256_file(r39_p5 / fn) for fn in r39_files},
        "r39_prereg_r1_sha256": sha256_file(STUDY / "viscdf_round39/windows/preregistration_TEST_R1.json"),
        "r39_prereg_r2_sha256": sha256_file(STUDY / "viscdf_round39/windows/preregistration_TEST_R2.json"),
    }


def run_forward_worker(py_bin: str, device_str: str, tf32_override: str | None, inp_npz: Path, out_npy: Path) -> dict:
    code = f"""
import sys, os, json, hashlib, numpy as np, torch
sys.path.insert(0, {str(FROZEN_F3AP_TREE / 'src/care_visibility_cdf/scripts')!r})
from r1_visibility_model import load_r1_checkpoint
ckpt_path = {str(CKPT)!r}
ckpt_sha = hashlib.sha256(open(ckpt_path, 'rb').read()).hexdigest()
dev = torch.device({device_str!r})
model, _ = load_r1_checkpoint(ckpt_path, dev)
full = model.full_model.eval()
arr = np.load({str(inp_npz)!r})
x = torch.tensor(arr['inputs_10'], device=dev, dtype=torch.float32)
with torch.no_grad():
    union = full.forward_union(x).unsqueeze(-1)
    sensors = full.forward_sensors(x)
    out = torch.cat([union, sensors], dim=-1).detach().cpu().numpy()
np.save({str(out_npy)!r}, out)
info = dict(
    python=sys.executable,
    torch=torch.__version__,
    cuda=torch.version.cuda,
    cudnn=torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    device=str(dev),
    cuda_available=torch.cuda.is_available(),
    arch_list=torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
    tf32_override=os.environ.get('NVIDIA_TF32_OVERRIDE'),
    ckpt_sha=ckpt_sha,
    out_shape=list(out.shape),
)
print('WORKER_JSON:' + json.dumps(info))
"""
    env = dict(os.environ)
    if tf32_override is None:
        env.pop("NVIDIA_TF32_OVERRIDE", None)
    else:
        env["NVIDIA_TF32_OVERRIDE"] = tf32_override
    p = subprocess.run([py_bin, "-c", code], env=env, capture_output=True, text=True, check=True)
    for ln in p.stdout.splitlines():
        if ln.startswith("WORKER_JSON:"):
            return json.loads(ln[len("WORKER_JSON:"):])
    raise RuntimeError(f"Worker produced no JSON: {p.stdout}\n{p.stderr}")


def check_viscdf_imports() -> dict:
    mods = [
        "numpy", "scipy", "yaml", "torch", "rospy", "rospkg", "urdf_parser_py",
        "std_msgs.msg", "geometry_msgs.msg", "trajectory_msgs.msg",
        "care_confidence_map.srv",
        "r1_visibility_model", "hierarchical_visibility_cdf_model",
        "evaluate_direct_vs_projection_ascent", "per_sensor_visibility_runtime",
        "vbc_deadline_waypoint_node", "vbc_deadline_waypoint_rolling_impl",
        "vbc_blocker_aware_acquisition_impl", "vbc_deadline_waypoint_online_node",
        "observation_task_rejoin", "observation_corridor_cost",
        "candidate_replacement_runtime", "rolling_visibility_guidance",
    ]
    py_code = (
        f"import sys, importlib, json\n"
        f"sys.path.insert(0, {str(FROZEN_F3AP_TREE / 'src/care_visibility_cdf/scripts')!r})\n"
        f"mods = {mods!r}\n"
        f"res = {{}}\n"
        f"for m in mods:\n"
        f"    try:\n"
        f"        importlib.import_module(m)\n"
        f"        res[m] = 'OK'\n"
        f"    except Exception as e:\n"
        f"        res[m] = f'FAIL:{{type(e).__name__}}:{{e}}'\n"
        f"print('IMP_JSON:' + json.dumps(res))\n"
    )
    cmd = (
        "source /home/zhicheng/miniconda3/etc/profile.d/conda.sh && "
        "conda activate viscdf && "
        "source /home/zhicheng/Project/CAREPlanner/devel/setup.bash && "
        "python -"
    )
    p = subprocess.run(["bash", "-lc", cmd], input=py_code, capture_output=True, text=True, check=True)
    for ln in p.stdout.splitlines():
        if ln.startswith("IMP_JSON:"):
            return json.loads(ln[len("IMP_JSON:"):])
    raise RuntimeError(f"Import check failed: {p.stdout}\n{p.stderr}")


def main() -> None:
    OUT_P0.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261216)
    pts = rng.uniform(-0.8, 0.8, size=(100, 3)).astype(np.float32)
    pts[:, 2] = rng.uniform(0.05, 1.2, size=(100,)).astype(np.float32)
    qs = rng.uniform(DEFAULT_Q_MIN, DEFAULT_Q_MAX, size=(100, 7)).astype(np.float32)
    inputs_10 = np.concatenate([pts, qs], axis=1)
    inp_npz = OUT_P0 / "parity_inputs_100.npz"
    np.savez(inp_npz, inputs_10=inputs_10, pts=pts, qs=qs)

    out_ncdf_cpu = OUT_P0 / "out_ncdf_cpu.npy"
    out_vis_cuda_notf32 = OUT_P0 / "out_viscdf_cuda_notf32.npy"
    out_vis_cuda_tf32 = OUT_P0 / "out_viscdf_cuda_default.npy"
    out_vis_cpu = OUT_P0 / "out_viscdf_cpu.npy"

    w_ncdf = run_forward_worker(NCDF_PY, "cpu", None, inp_npz, out_ncdf_cpu)
    w_vis_cuda_notf32 = run_forward_worker(VISCDF_PY, "cuda", "0", inp_npz, out_vis_cuda_notf32)
    w_vis_cuda_tf32 = run_forward_worker(VISCDF_PY, "cuda", None, inp_npz, out_vis_cuda_tf32)
    w_vis_cpu = run_forward_worker(VISCDF_PY, "cpu", None, inp_npz, out_vis_cpu)

    a_ref = np.load(out_ncdf_cpu)
    a_notf32 = np.load(out_vis_cuda_notf32)
    a_tf32 = np.load(out_vis_cuda_tf32)
    a_vcpu = np.load(out_vis_cpu)

    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip()

    imports = check_viscdf_imports()
    missing = [k for k, v in imports.items() if v != "OK"]

    protected_pre = snapshot_protected_shas()
    (STUDY / "viscdf_spd1" / "protected_sha_pre.json").write_text(json.dumps(protected_pre, indent=2) + "\n")

    p0 = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory)",
        "frozen_runtime_envs": {
            "viscdf_node": "ncdf_l4c (torch 2.11.0+cpu), _device:=cpu, OMP/torch threads=12 (unset)",
            "gcdf_worker": "viscdf (torch 2.11.0+cu128, CUDA 12.8), device=cuda (RTX 4080)",
            "why_viscdf_on_cpu": (
                "Legacy default inherited from C4/C5 ncdf_l4c CPU smoke (commit 0b4bd2c: "
                "'C5: use CPU for ncdf_l4c collision CDF smoke'; run_phase_c4_4_verified_regime_smoke.sh:62-64 "
                "NCDF_ENV=ncdf_l4c NCDF_DEVICE=cpu; run_phase_e_case001_r1_mainline.sh:20); never switched "
                "in mainline harness even though later regression scripts (run_phase_e_fixes_1_2_regression.sh:25) "
                "already ran NCDF_ENV=viscdf NCDF_DEVICE=cuda."
            ),
        },
        "viscdf_env": {
            "python": w_vis_cuda_notf32["python"],
            "torch": w_vis_cuda_notf32["torch"],
            "cuda": w_vis_cuda_notf32["cuda"],
            "cudnn": w_vis_cuda_notf32["cudnn"],
            "arch_list": w_vis_cuda_notf32["arch_list"],
            "has_sm_120": any("120" in a for a in w_vis_cuda_notf32["arch_list"]),
            "nvidia_driver": driver,
            "imports_checked": len(imports),
            "missing_packages": missing,
        },
        "forward_parity_100": {
            "checkpoint": str(CKPT),
            "checkpoint_sha256_ncdf": w_ncdf["ckpt_sha"],
            "checkpoint_sha256_viscdf": w_vis_cuda_notf32["ckpt_sha"],
            "sha_match": w_ncdf["ckpt_sha"] == w_vis_cuda_notf32["ckpt_sha"],
            "ncdf_cpu_vs_viscdf_cuda_notf32": {
                "max_abs_diff_all9": float(np.max(np.abs(a_ref - a_notf32))),
                "mean_abs_diff_all9": float(np.mean(np.abs(a_ref - a_notf32))),
                "max_abs_diff_union": float(np.max(np.abs(a_ref[:, 0] - a_notf32[:, 0]))),
                "max_abs_diff_sensors": float(np.max(np.abs(a_ref[:, 1:] - a_notf32[:, 1:]))),
            },
            "ncdf_cpu_vs_viscdf_cuda_default_tf32": {
                "max_abs_diff_all9": float(np.max(np.abs(a_ref - a_tf32))),
                "mean_abs_diff_all9": float(np.mean(np.abs(a_ref - a_tf32))),
            },
            "ncdf_cpu_vs_viscdf_cpu": {
                "max_abs_diff_all9": float(np.max(np.abs(a_ref - a_vcpu))),
            },
        },
        "protected_sha_pre": protected_pre,
    }
    (OUT_P0 / "P0_facts.json").write_text(json.dumps(p0, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(p0, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
