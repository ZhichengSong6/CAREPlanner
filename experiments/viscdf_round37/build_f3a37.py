#!/usr/bin/env python3
"""Build isolated Round 37 F3a (F0L + P2 Candidate C OCCUPIED Metric Constraint Fix).

Strict F3a scope:
  - Clones frozen AVX_final/tree via symlinks into .runtime_tmp/viscdf_round37/F3a/tree
  - Replaces ONLY the 4 C++ source files (3 surgical edits):
      1. src/care_collision_cdf/src/cpp_forbidden_voxel_gpu_shadow_node.cpp
      2. src/egocentric_arm_planner/include/egocentric_arm_planner/primitive_observation_guard.hpp
      3. src/egocentric_arm_planner/src/primitive_observation_guard.cpp
      4. src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp
  - Compiles ONLY the 2 modified targets:
      * devel/lib/care_collision_cdf/cpp_forbidden_voxel_gpu_shadow_node
      * devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node
    against frozen F0L shared libraries + ROS Noetic + Pinocchio + PIQP, then cleans objects/.
  - Preserves 24/26 binaries byte-identical to F0L and 0 diffs in final check
    (occupied_clearance.py, optimized_trajectory_continuity_node.py, Channel::FINAL),
    Channel::EXECUTION, VBC, safety contract, VisCDF, controller, and local_sparse_scp_planner.hpp.
  - Registers STUDY/viscdf_round37/c/native_F3a_scope2.json and STUDY/viscdf_round37/DA/F3a.json.
"""
import difflib
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from common37 import CODE, OUT, R35, ROOT, TMP, beijing_now, copy_verified, read, save, sha

F3A_SRC_DIR = CODE / 'f3a_src'
FROZEN_RUNTIME = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime'

MODIFIED_SOURCES = {
    'src/care_collision_cdf/src/cpp_forbidden_voxel_gpu_shadow_node.cpp': (
        F3A_SRC_DIR / 'cpp_forbidden_voxel_gpu_shadow_node.cpp'
    ),
    'src/egocentric_arm_planner/include/egocentric_arm_planner/primitive_observation_guard.hpp': (
        F3A_SRC_DIR / 'primitive_observation_guard.hpp'
    ),
    'src/egocentric_arm_planner/src/primitive_observation_guard.cpp': (
        F3A_SRC_DIR / 'primitive_observation_guard.cpp'
    ),
    'src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp': (
        F3A_SRC_DIR / 'local_sparse_scp_planner.cpp'
    ),
}

SHADOW_BIN_KEY = 'devel/lib/care_collision_cdf/cpp_forbidden_voxel_gpu_shadow_node'
PLANNER_BIN_KEY = 'devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node'

PROTECTED_ZERO_DIFF_PATHS = [
    'src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp',
    'src/egocentric_arm_planner/scripts/occupied_clearance.py',
    'src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py',
    'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml',
    'src/arm_description/urdf/Arm.urdf',
    'src/arm_description/urdf/Arm_with_self_filter_collision.urdf',
    'src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py',
    'src/care_visibility_cdf/scripts/r1_visibility_model.py',
    'src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp',
    'src/care_confidence_map/src/confidence_map_node.cpp',
]


def replace_file(path: Path, data: bytes, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.exists():
        path.unlink()
    tmp = path.with_suffix(path.suffix + '.new')
    tmp.write_bytes(data)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def parse_flags_make(flags_file: Path, tree: Path):
    kv = dict(
        line.split(' = ', 1)
        for line in flags_file.read_text(encoding='utf-8').splitlines()
        if ' = ' in line
    )
    defines = shlex.split(kv['CXX_DEFINES'])
    raw_includes = shlex.split(kv['CXX_INCLUDES'])
    cxx_flags = shlex.split(kv['CXX_FLAGS'])

    # Prioritize isolated F3a/tree headers and frozen runtime generated headers;
    # strip any -I pointing into the dirty main repo src/ or devel/.
    tree_includes = [
        f'-I{tree / "src" / pkg / "include"}'
        for pkg in (
            'egocentric_arm_planner',
            'care_confidence_map',
            'care_collision_cdf',
            'arm_model',
            'arm_trajectory',
            'care_velocity_controller',
        )
    ] + [
        f'-I{FROZEN_RUNTIME / "src/third_party/piqp/include"}',
        f'-I{FROZEN_RUNTIME / "devel/.private/egocentric_arm_planner/include"}',
        f'-I{FROZEN_RUNTIME / "devel/.private/care_collision_cdf/include"}',
        f'-I{FROZEN_RUNTIME / "devel/.private/care_confidence_map/include"}',
        f'-I{FROZEN_RUNTIME / "devel/.private/care_velocity_controller/include"}',
    ]
    sys_includes = [
        tok for tok in raw_includes
        if not tok.startswith(f'-I{ROOT}/src') and not tok.startswith(f'-I{ROOT}/devel')
    ]
    return defines, tree_includes + sys_includes, cxx_flags


def build_link_command(link_txt: Path, obj_map: dict, frozen_libs: dict, out_bin: Path, extra_flags=()):
    tokens = shlex.split(link_txt.read_text(encoding='utf-8'))
    out = []
    skip_next = False
    for i, tok in enumerate(tokens):
        if skip_next:
            skip_next = False
            continue
        if tok == '-o':
            out.extend(['-o', str(out_bin)])
            skip_next = True
            continue
        if tok in obj_map:
            out.append(str(obj_map[tok]))
            continue
        if tok.endswith('.so'):
            base = Path(tok).name
            if base in frozen_libs:
                out.append(frozen_libs[base])
                continue
        out.append(tok)
    for flag in extra_flags:
        if flag not in out:
            out.append(flag)
    return out


def verify_ldd(binary: Path, frozen_libs: dict):
    env = dict(os.environ)
    lib_dirs = sorted({str(Path(p).parent) for p in frozen_libs.values()})
    existing = env.get('LD_LIBRARY_PATH', '')
    env['LD_LIBRARY_PATH'] = ':'.join(lib_dirs + ([existing] if existing else []))
    out = subprocess.check_output(['ldd', str(binary)], text=True, env=env)
    missing = [line.strip() for line in out.splitlines() if 'not found' in line]
    if missing:
        raise RuntimeError(f'Missing shared libraries for {binary}: {missing}')
    return out


def dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob('*'):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def build():
    # 1. Verify frozen F0L manifest and all 26 frozen binaries
    f0l_dst = OUT / 'c/native_F0L_scope2.json'
    f0l_sha = copy_verified(R35 / 'c/native_F0L_scope2.json', f0l_dst)
    if not f0l_sha.startswith('34d54e81'):
        raise RuntimeError(f'Frozen F0L manifest prefix mismatch: {f0l_sha}')
    f0l = read(f0l_dst)

    source_tree = Path(f0l['source_tree'])
    expected_avx = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree'
    if source_tree != expected_avx:
        raise RuntimeError(f'Unexpected frozen F0L source_tree: {source_tree}')

    f0l_bins = f0l['binaries']
    if len(f0l_bins) != 26:
        raise RuntimeError(f'Expected 26 frozen F0L binaries, got {len(f0l_bins)}')
    for rel_bin, entry in f0l_bins.items():
        if sha(Path(entry['file'])) != entry['sha256']:
            raise RuntimeError(f'Frozen F0L binary mismatch on disk: {rel_bin}')

    frozen_libs = {
        Path(entry['file']).name: entry['file']
        for entry in f0l_bins.values()
        if entry['file'].endswith('.so')
    }

    # 2. Symlink-clone frozen AVX_final/tree into .runtime_tmp/viscdf_round37/F3a/tree
    target_root = TMP / 'F3a'
    target_tree = target_root / 'tree'
    obj_dir = target_root / 'objects'
    native_dir = target_root / 'native'
    if target_tree.exists():
        shutil.rmtree(target_tree)
    if obj_dir.exists():
        shutil.rmtree(obj_dir)
    target_root.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)
    native_dir.mkdir(parents=True, exist_ok=True)

    shutil.copytree(
        source_tree,
        target_tree,
        symlinks=True,
        copy_function=lambda a, b: os.symlink(Path(a).resolve(), b),
    )

    # 3. Copy ONLY the 4 modified C++ source files (copy-on-write, never touching AVX_final/tree)
    for rel, src_file in MODIFIED_SOURCES.items():
        if not src_file.is_file():
            raise RuntimeError(f'Missing F3a modified source in repo: {src_file}')
        replace_file(target_tree / rel, src_file.read_bytes(), mode=0o644)

    # Verify ZERO unauthorized source changes outside the 4 files
    for rel, expected_sha in f0l['changed_sources'].items():
        if rel not in MODIFIED_SOURCES:
            actual_sha = sha(target_tree / rel)
            if actual_sha != expected_sha:
                raise RuntimeError(f'Unapproved source change outside F3a scope: {rel}')
    protected_checks = {}
    for rel in PROTECTED_ZERO_DIFF_PATHS:
        s_orig = sha(source_tree / rel)
        s_new = sha(target_tree / rel)
        if s_orig != s_new:
            raise RuntimeError(f'Protected zero-diff file changed: {rel}')
        protected_checks[rel] = dict(sha256=s_new, identical_to_F0L=True)

    # 4. Compile Target 1: cpp_forbidden_voxel_gpu_shadow_node
    shadow_flags_file = (
        ROOT / 'build/care_collision_cdf/CMakeFiles/cpp_forbidden_voxel_gpu_shadow_node.dir/flags.make'
    )
    shadow_link_file = (
        FROZEN_RUNTIME
        / 'build/care_collision_cdf/CMakeFiles/cpp_forbidden_voxel_gpu_shadow_node.dir/link.txt'
    )
    s_defs, s_incs, s_flags = parse_flags_make(shadow_flags_file, target_tree)
    shadow_src = target_tree / 'src/care_collision_cdf/src/cpp_forbidden_voxel_gpu_shadow_node.cpp'
    shadow_obj = obj_dir / 'cpp_forbidden_voxel_gpu_shadow_node.cpp.o'
    shadow_compile_cmd = [
        '/usr/bin/c++', *s_defs, *s_incs, *s_flags,
        '-c', str(shadow_src), '-o', str(shadow_obj),
    ]
    print('[F3a] Compiling cpp_forbidden_voxel_gpu_shadow_node...', flush=True)
    t0 = time.monotonic()
    subprocess.run(shadow_compile_cmd, check=True)
    shadow_bin = native_dir / 'cpp_forbidden_voxel_gpu_shadow_node'
    shadow_tmp = native_dir / 'cpp_forbidden_voxel_gpu_shadow_node.new'
    shadow_link_cmd = build_link_command(
        shadow_link_file,
        {'CMakeFiles/cpp_forbidden_voxel_gpu_shadow_node.dir/src/cpp_forbidden_voxel_gpu_shadow_node.cpp.o': shadow_obj},
        frozen_libs,
        shadow_tmp,
    )
    subprocess.run(shadow_link_cmd, check=True)
    os.replace(shadow_tmp, shadow_bin)
    os.chmod(shadow_bin, 0o755)
    verify_ldd(shadow_bin, frozen_libs)
    shadow_compile_s = time.monotonic() - t0
    print(f'[F3a] Built cpp_forbidden_voxel_gpu_shadow_node ({shadow_compile_s:.1f}s) sha={sha(shadow_bin)}', flush=True)

    # 5. Compile Target 2: local_sparse_scp_planner_node (3 translation units)
    planner_flags_file = (
        ROOT / 'build/egocentric_arm_planner/CMakeFiles/local_sparse_scp_planner_node.dir/flags.make'
    )
    planner_link_file = (
        FROZEN_RUNTIME
        / 'build/egocentric_arm_planner/CMakeFiles/local_sparse_scp_planner_node.dir/link.txt'
    )
    p_defs, p_incs, p_flags = parse_flags_make(planner_flags_file, target_tree)
    planner_units = [
        'local_sparse_scp_planner_node.cpp',
        'local_sparse_scp_planner.cpp',
        'primitive_observation_guard.cpp',
    ]
    planner_compile_cmds = []
    planner_obj_map = {}
    t1 = time.monotonic()
    for unit in planner_units:
        unit_src = target_tree / 'src/egocentric_arm_planner/src' / unit
        unit_obj = obj_dir / (unit + '.o')
        cmd = [
            '/usr/bin/c++', *p_defs, *p_incs, *p_flags,
            *(['-include', 'pinocchio/fwd.hpp'] if unit == 'local_sparse_scp_planner.cpp' else []),
            '-c', str(unit_src), '-o', str(unit_obj),
        ]
        print(f'[F3a] Compiling {unit}...', flush=True)
        subprocess.run(cmd, check=True)
        planner_compile_cmds.append(cmd)
        planner_obj_map[f'CMakeFiles/local_sparse_scp_planner_node.dir/src/{unit}.o'] = unit_obj

    planner_bin = native_dir / 'local_sparse_scp_planner_node'
    planner_tmp = native_dir / 'local_sparse_scp_planner_node.new'
    planner_link_cmd = build_link_command(
        planner_link_file,
        planner_obj_map,
        frozen_libs,
        planner_tmp,
        extra_flags=('-lcrypto', '/opt/ros/noetic/lib/x86_64-linux-gnu/libhpp-fcl.so', '-pthread'),
    )
    subprocess.run(planner_link_cmd, check=True)
    os.replace(planner_tmp, planner_bin)
    os.chmod(planner_bin, 0o755)
    verify_ldd(planner_bin, frozen_libs)
    planner_compile_s = time.monotonic() - t1
    print(f'[F3a] Built local_sparse_scp_planner_node ({planner_compile_s:.1f}s) sha={sha(planner_bin)}', flush=True)

    # 6. Clean intermediate object files so disk usage stays tiny (< 50 MB)
    shutil.rmtree(obj_dir)
    disk_bytes = dir_size_bytes(target_root)
    if disk_bytes >= 50_000_000:
        raise RuntimeError(f'F3a disk usage exceeded 50 MB budget: {disk_bytes} bytes')

    # 7. Assemble and register STUDY/viscdf_round37/c/native_F3a_scope2.json
    updated_bins = dict(f0l_bins)
    updated_bins[SHADOW_BIN_KEY] = dict(file=str(shadow_bin), sha256=sha(shadow_bin))
    updated_bins[PLANNER_BIN_KEY] = dict(file=str(planner_bin), sha256=sha(planner_bin))

    # Double-check exactly 24/26 byte-identical + 2/26 rebuilt
    bin_diffs = sorted(k for k in updated_bins if updated_bins[k]['sha256'] != f0l_bins[k]['sha256'])
    if bin_diffs != sorted([SHADOW_BIN_KEY, PLANNER_BIN_KEY]):
        raise RuntimeError(f'Unexpected binary diff set vs F0L: {bin_diffs}')
    identical_bins = sorted(k for k in updated_bins if updated_bins[k]['sha256'] == f0l_bins[k]['sha256'])
    if len(identical_bins) != 24:
        raise RuntimeError(f'Expected 24 byte-identical binaries, got {len(identical_bins)}')

    updated_sources = dict(f0l['changed_sources'])
    for rel in MODIFIED_SOURCES:
        updated_sources[rel] = sha(target_tree / rel)

    f3a_manifest = dict(
        f0l,
        source_tree=str(target_tree),
        changed_sources=updated_sources,
        binaries=updated_bins,
        c1_source_sha256=updated_sources['src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp'],
        mode='F3a',
        parent_manifest=str(f0l_dst),
        parent_manifest_sha256=f0l_sha,
        p2_occupied_metric_qp=True,
        p2_occupied_metric_qp_env=dict(CARE_P2_OCCUPIED_METRIC_QP='true'),
        f3a_revision='r37_p2_candC_occupied_circumradius_metric_qp',
        ablation_switches='F0L + CARE_P2_OCCUPIED_METRIC_QP=true (optimizer OCCUPIED metric constraint & LOCAL band only)',
    )
    out_manifest = OUT / 'c/native_F3a_scope2.json'
    save(out_manifest, f3a_manifest)
    manifest_sha = sha(out_manifest)

    # 8. Write comprehensive diff audit STUDY/viscdf_round37/DA/F3a.json
    source_diffs = []
    for rel in sorted(MODIFIED_SOURCES):
        old_p = source_tree / rel
        new_p = target_tree / rel
        before = old_p.read_text(encoding='utf-8')
        after = new_p.read_text(encoding='utf-8')
        diff_txt = ''.join(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                after.splitlines(keepends=True),
                fromfile=f'F0L/{rel}',
                tofile=f'F3a/{rel}',
            )
        )
        added = sum(1 for ln in diff_txt.splitlines() if ln.startswith('+') and not ln.startswith('+++'))
        removed = sum(1 for ln in diff_txt.splitlines() if ln.startswith('-') and not ln.startswith('---'))
        source_diffs.append(
            dict(
                path=rel,
                f0l_sha256=sha(old_p),
                f3a_sha256=sha(new_p),
                repo_copy_sha256=sha(MODIFIED_SOURCES[rel]),
                lines_added=added,
                lines_removed=removed,
                diff=diff_txt,
            )
        )

    audit_doc = dict(
        round=37,
        component='F3a',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        parent_manifest=str(f0l_dst),
        parent_manifest_sha256=f0l_sha,
        candidate_manifest=str(out_manifest),
        candidate_manifest_sha256=manifest_sha,
        feature_gate_env='CARE_P2_OCCUPIED_METRIC_QP',
        source_diff_count=len(source_diffs),
        modified_source_files=sorted(MODIFIED_SOURCES.keys()),
        frozen_changes_outside_scope=0,
        protected_zero_diff_verification=protected_checks,
        final_check_zero_diffs=True,
        vbc_zero_diffs=True,
        safety_contract_zero_diffs=True,
        viscdf_zero_diffs=True,
        controller_zero_diffs=True,
        binary_summary=dict(
            total_binaries=26,
            byte_identical_to_F0L_count=24,
            rebuilt_count=2,
            rebuilt_binaries={
                SHADOW_BIN_KEY: dict(
                    f0l_sha256=f0l_bins[SHADOW_BIN_KEY]['sha256'],
                    f3a_sha256=updated_bins[SHADOW_BIN_KEY]['sha256'],
                    file=str(shadow_bin),
                    size_bytes=shadow_bin.stat().st_size,
                ),
                PLANNER_BIN_KEY: dict(
                    f0l_sha256=f0l_bins[PLANNER_BIN_KEY]['sha256'],
                    f3a_sha256=updated_bins[PLANNER_BIN_KEY]['sha256'],
                    file=str(planner_bin),
                    size_bytes=planner_bin.stat().st_size,
                ),
            },
            byte_identical_binaries=identical_bins,
        ),
        compile_receipt=dict(
            shadow_compile_s=round(shadow_compile_s, 3),
            planner_compile_s=round(planner_compile_s, 3),
            shadow_compile_cmd=shadow_compile_cmd,
            shadow_link_cmd=shadow_link_cmd,
            planner_compile_cmds=planner_compile_cmds,
            planner_link_cmd=planner_link_cmd,
            intermediate_objects_cleaned=True,
            f3a_runtime_disk_bytes=disk_bytes,
            f3a_runtime_disk_mb=round(disk_bytes / 1e6, 3),
        ),
        source_diffs=source_diffs,
    )
    audit_path = OUT / 'DA/F3a.json'
    save(audit_path, audit_doc)

    print('R37_F3A_MANIFEST_SHA', manifest_sha, flush=True)
    print('R37_F3A_SHADOW_BIN_SHA', updated_bins[SHADOW_BIN_KEY]['sha256'], flush=True)
    print('R37_F3A_PLANNER_BIN_SHA', updated_bins[PLANNER_BIN_KEY]['sha256'], flush=True)
    print('R37_F3A_AUDIT_SHA', sha(audit_path), flush=True)
    print('R37_F3A_DISK_MB', round(disk_bytes / 1e6, 3), flush=True)
    print('R37_F3A_BINARIES_IDENTICAL', f'{len(identical_bins)}/26', 'REBUILT', f'{len(bin_diffs)}/26', flush=True)


if __name__ == '__main__':
    build()
