#!/usr/bin/env python3
"""SPD-1 P1: Register F3a'-S (GPU) and F3a'-S-cpu (CPU fallback) profile fingerprints,
and verify frozen F3a' + Round 39 SHAs before/after (--verify-post).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_SPD1 = STUDY / "viscdf_spd1"
OUT_P1 = OUT_SPD1 / "P1"
PROF_DIR = WT / "experiments/viscdf_spd1/profiles"

F3AP_MANIFEST_SHA = "22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab"
BJT = timezone(timedelta(hours=8))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_env(p: Path) -> dict:
    out = {}
    for ln in p.read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        k, v = ln.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def register() -> None:
    OUT_P1.mkdir(parents=True, exist_ok=True)
    gpu_p = PROF_DIR / "F3ap_S_gpu.env"
    cpu_p = PROF_DIR / "F3ap_S_cpu.env"
    gpu_sha = sha256_file(gpu_p)
    cpu_sha = sha256_file(cpu_p)
    gpu_fp = hashlib.sha256(f"{F3AP_MANIFEST_SHA}+{gpu_sha}".encode()).hexdigest()
    cpu_fp = hashlib.sha256(f"{F3AP_MANIFEST_SHA}+{cpu_sha}".encode()).hexdigest()

    reg = {
        "analysis_status": "揭盲后探索性 (post_unblinding_exploratory)",
        "registered_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "base_build": "F3a'",
        "base_manifest_sha256": F3AP_MANIFEST_SHA,
        "profiles": {
            "F3a'-S": {
                "path": str(gpu_p.relative_to(WT)),
                "profile_sha256": gpu_sha,
                "composite_fingerprint": f"F3a'({F3AP_MANIFEST_SHA[:8]})+profile({gpu_sha[:8]})={gpu_fp[:16]}",
                "composite_sha256": gpu_fp,
                "settings": parse_env(gpu_p),
                "p2_status": "V1_FAIL (88.82% < 95%), V2_PASS (0.477/0.514s)",
            },
            "F3a'-S-cpu": {
                "path": str(cpu_p.relative_to(WT)),
                "profile_sha256": cpu_sha,
                "composite_fingerprint": f"F3a'({F3AP_MANIFEST_SHA[:8]})+profile({cpu_sha[:8]})={cpu_fp[:16]}",
                "composite_sha256": cpu_fp,
                "settings": parse_env(cpu_p),
                "p2_status": "V1_PASS (97.06% >= 95%), V2_PASS (0.419/0.439s)",
            },
        },
    }
    (OUT_P1 / "profile_fingerprints.json").write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(reg, indent=2, ensure_ascii=False))


def verify_post() -> None:
    import sys
    sys.path.insert(0, str(WT / "experiments/viscdf_spd1"))
    from spd1_p0_parity import snapshot_protected_shas

    pre = json.loads((OUT_SPD1 / "protected_sha_pre.json").read_text())
    post = snapshot_protected_shas()
    (OUT_SPD1 / "protected_sha_post.json").write_text(json.dumps(post, indent=2) + "\n")
    match = (pre == post)
    report = {
        "verified_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "v6_all_sha_identical": match,
        "pre": pre,
        "post": post,
    }
    (OUT_P1 / "v6_sha_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"V6_SHA_IDENTICAL={match}")
    if not match:
        raise RuntimeError("V6 FAIL: Protected SHA mismatch between pre and post!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-post", action="store_true")
    args = ap.parse_args()
    if args.verify_post:
        verify_post()
    else:
        register()


if __name__ == "__main__":
    main()
