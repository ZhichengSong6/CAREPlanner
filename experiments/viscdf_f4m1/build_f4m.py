#!/usr/bin/env python3
"""Build isolated F4M-1 runtime tree & C++ binaries into .runtime_tmp/f4m_dev/.

NEVER modifies frozen trees, frozen binaries, or main repository!
Compiles ONLY:
  - trajectory_execution_manager_node
  - local_sparse_scp_planner_node
into .runtime_tmp/f4m_dev/native/ using the exact frozen CMake flags/link recipes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT_F4M = ROOT / ".worktrees/viscdf-f4m-dev"
WT_R26 = ROOT / ".worktrees/viscdf-paper-round26"
F4M_SRC = WT_F4M / "experiments/viscdf_f4m1/f4m_src"
F3AP_F_SRC = WT_R26 / "experiments/viscdf_fast1/f3ap_f_src"
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
FROZEN_RUNTIME = ROOT / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
FROZEN_LIB = ROOT / ".runtime_tmp/c629_build/frozen_recovered"
F4M_TMP = ROOT / ".runtime_tmp/f4m_dev"

# Relative paths inside tree for each file in f4m_src/
SRC_DEST_MAP: Dict[str, str] = {
    "trajectory_execution_manager.hpp": "src/egocentric_arm_planner/include/egocentric_arm_planner/trajectory_execution_manager.hpp",
    "trajectory_execution_manager.cpp": "src/egocentric_arm_planner/src/trajectory_execution_manager.cpp",
    "local_sparse_scp_planner.hpp": "src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp",
    "local_sparse_scp_planner.cpp": "src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp",
    "optimized_trajectory_continuity_node.py": "src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py",
    "planner_c5_5_vbc_gcdf_regime.yaml": "src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml",
    "planner_phase1_c4_3_planner.yaml": "src/egocentric_arm_planner/config/planner_phase1_c4_3_planner.yaml",
    "vbc_deadline_waypoint_rolling_impl.py": "src/care_visibility_cdf/scripts/vbc_deadline_waypoint_rolling_impl.py",
    "c4_4_verified_regime_manager_node.py": "src/egocentric_arm_planner/scripts/c4_4_verified_regime_manager_node.py",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_runtime_str(s: str) -> str:
    return s.replace(
        str(FROZEN_RUNTIME).replace("r1_unknown_task_lookahead_", "r1_unknown_task_continuation_"),
        str(FROZEN_RUNTIME),
    )


def build_f4m_tree() -> Path:
    tree = F4M_TMP / "tree"
    if tree.exists():
        shutil.rmtree(tree)
    F4M_TMP.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        FROZEN_TREE,
        tree,
        symlinks=True,
        copy_function=lambda a, b: os.symlink(Path(a).resolve(), b),
    )
    # 1. Apply F3a'-F fast VisCDF overlay
    vis_dst = tree / "src/care_visibility_cdf/scripts"
    for src in sorted(F3AP_F_SRC.glob("*.py")):
        dst = vis_dst / src.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        shutil.copy2(src, dst)
    # 2. Apply F4M modified sources
    for fname, rel in SRC_DEST_MAP.items():
        src = F4M_SRC / fname
        if not src.is_file():
            continue
        dst = tree / rel
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        shutil.copy2(src, dst)
        if fname.endswith(".py"):
            os.chmod(dst, 0o755)
    return tree


def parse_flags_make(flags_file: Path, tree: Path):
    txt = normalize_runtime_str(flags_file.read_text(encoding="utf-8"))
    kv = dict(line.split(" = ", 1) for line in txt.splitlines() if " = " in line)
    defs = shlex.split(kv.get("CXX_DEFINES", ""))
    flags = shlex.split(kv.get("CXX_FLAGS", ""))
    orig_incs = shlex.split(kv.get("CXX_INCLUDES", ""))
    # Prioritize F4M tree includes ahead of any frozen/main include paths!
    tree_incs = [
        f"-I{tree / 'src' / pkg / 'include'}"
        for pkg in ("egocentric_arm_planner", "care_confidence_map", "care_velocity_controller", "arm_model", "arm_trajectory")
    ]
    tree_incs.append(f"-I{FROZEN_RUNTIME / 'devel/.private/care_confidence_map/include'}")
    incs = tree_incs + orig_incs
    return defs, incs, flags


def frozen_so_map() -> Dict[str, str]:
    return {p.name: str(p) for p in FROZEN_LIB.glob("*.so")}


def build_link_cmd(link_file: Path, obj_map: Dict[str, Path], out_bin: Path, extra_objs: Tuple[Path, ...] = (), extra_flags: Tuple[str, ...] = ()) -> List[str]:
    tokens = shlex.split(normalize_runtime_str(link_file.read_text(encoding="utf-8")))
    so_map = frozen_so_map()
    out: List[str] = []
    inserted_extra = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "-o" and i + 1 < len(tokens):
            out.extend(["-o", str(out_bin)])
            i += 2
            continue
        if tok in obj_map:
            out.append(str(obj_map[tok]))
            if not inserted_extra and extra_objs:
                out.extend(str(p) for p in extra_objs)
                inserted_extra = True
        elif tok.endswith(".so") and Path(tok).name in so_map:
            out.append(so_map[Path(tok).name])
        elif tok.startswith("-Wl,-rpath,"):
            out.append(f"-Wl,-rpath,{FROZEN_LIB}:/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu")
        else:
            out.append(tok)
        i += 1
    out.extend(extra_flags)
    return out


def verify_ldd(bin_path: Path) -> None:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{FROZEN_LIB}:/opt/ros/noetic/lib:{env.get('LD_LIBRARY_PATH', '')}"
    out = subprocess.check_output(["ldd", str(bin_path)], env=env, text=True)
    missing = [ln for ln in out.splitlines() if "not found" in ln]
    if missing:
        raise RuntimeError(f"Missing shared libraries for {bin_path}: {missing}")


def main() -> None:
    t0 = time.monotonic()
    tree = build_f4m_tree()
    native = F4M_TMP / "native"
    obj_dir = F4M_TMP / "obj"
    if obj_dir.exists():
        shutil.rmtree(obj_dir)
    native.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    from concurrent.futures import ThreadPoolExecutor

    # Compile all 5 translation units in parallel (~3x faster)
    trk_flags_file = ROOT / "build/egocentric_arm_planner/CMakeFiles/trajectory_execution_manager_node.dir/flags.make"
    trk_link_file = FROZEN_RUNTIME / "build/egocentric_arm_planner/CMakeFiles/trajectory_execution_manager_node.dir/link.txt"
    t_defs, t_incs, t_flags = parse_flags_make(trk_flags_file, tree)
    p_flags_file = ROOT / "build/egocentric_arm_planner/CMakeFiles/local_sparse_scp_planner_node.dir/flags.make"
    p_link_file = FROZEN_RUNTIME / "build/egocentric_arm_planner/CMakeFiles/local_sparse_scp_planner_node.dir/link.txt"
    p_defs, p_incs, p_flags = parse_flags_make(p_flags_file, tree)

    compile_jobs = []
    trk_obj_map: Dict[str, Path] = {}
    for unit in ("trajectory_execution_manager_node.cpp", "trajectory_execution_manager.cpp"):
        src = tree / "src/egocentric_arm_planner/src" / unit
        obj = obj_dir / (unit + ".o")
        cmd = ["/usr/bin/c++", *t_defs, *t_incs, *t_flags, "-c", str(src), "-o", str(obj)]
        compile_jobs.append((unit, cmd))
        trk_obj_map[f"CMakeFiles/trajectory_execution_manager_node.dir/src/{unit}.o"] = obj

    p_obj_map: Dict[str, Path] = {}
    for unit in ("local_sparse_scp_planner_node.cpp", "local_sparse_scp_planner.cpp", "primitive_observation_guard.cpp"):
        src = tree / "src/egocentric_arm_planner/src" / unit
        obj = obj_dir / (unit + ".o")
        extra = ["-include", "pinocchio/fwd.hpp"] if unit == "local_sparse_scp_planner.cpp" else []
        cmd = ["/usr/bin/c++", *p_defs, *p_incs, *p_flags, *extra, "-c", str(src), "-o", str(obj)]
        compile_jobs.append((unit, cmd))
        p_obj_map[f"CMakeFiles/local_sparse_scp_planner_node.dir/src/{unit}.o"] = obj

    def _run_compile(job):
        unit, cmd = job
        print(f"[F4M] Compiling {unit}...", flush=True)
        subprocess.run(cmd, check=True)
        return unit

    with ThreadPoolExecutor(max_workers=5) as ex:
        list(ex.map(_run_compile, compile_jobs))

    trk_bin = native / "trajectory_execution_manager_node"
    trk_tmp = native / "trajectory_execution_manager_node.new"
    trk_link = build_link_cmd(
        trk_link_file,
        {"CMakeFiles/trajectory_execution_manager_node.dir/src/trajectory_execution_manager_node.cpp.o": trk_obj_map["CMakeFiles/trajectory_execution_manager_node.dir/src/trajectory_execution_manager_node.cpp.o"]},
        trk_tmp,
        extra_objs=(trk_obj_map["CMakeFiles/trajectory_execution_manager_node.dir/src/trajectory_execution_manager.cpp.o"],),
        extra_flags=("-lcrypto", "-pthread"),
    )
    subprocess.run(trk_link, check=True)
    os.replace(trk_tmp, trk_bin)
    os.chmod(trk_bin, 0o755)
    verify_ldd(trk_bin)
    print(f"[F4M] Built trajectory_execution_manager_node sha={sha256(trk_bin)[:12]}", flush=True)

    p_bin = native / "local_sparse_scp_planner_node"
    p_tmp = native / "local_sparse_scp_planner_node.new"
    p_link = build_link_cmd(
        p_link_file,
        p_obj_map,
        p_tmp,
        extra_flags=("-lcrypto", "/opt/ros/noetic/lib/x86_64-linux-gnu/libhpp-fcl.so", "-pthread"),
    )
    subprocess.run(p_link, check=True)
    os.replace(p_tmp, p_bin)
    os.chmod(p_bin, 0o755)
    verify_ldd(p_bin)
    print(f"[F4M] Built local_sparse_scp_planner_node sha={sha256(p_bin)[:12]}", flush=True)

    # Clean intermediate .o files immediately
    shutil.rmtree(obj_dir)
    elapsed = round(time.monotonic() - t0, 1)
    manifest = {
        "built_s": elapsed,
        "tree": str(tree),
        "tracker_bin": str(trk_bin),
        "tracker_sha256": sha256(trk_bin),
        "planner_bin": str(p_bin),
        "planner_sha256": sha256(p_bin),
    }
    (F4M_TMP / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[F4M] Build complete in {elapsed}s -> {F4M_TMP / 'build_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
