#!/usr/bin/env python3
"""Build & register isolated Round 38 F3a' (F3ap) and F3ab' (F3abp).

Strict P2 scope (MAX 1 CHANGE vs Round 37 F3a / F3ab):
  - Replaces ONLY 1 source file:
      src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp
    with WT/experiments/viscdf_round38/f3a_prime_src/local_sparse_scp_planner.cpp
    (removes the broken pre-expansion L5523-5525 0.05 rad clamp and inserts the single
    post-expansion, pre-solve final-iteration 0.015 rad trust-radius clamp at L4711,
    strictly gated by p2OccupiedMetricQpEnabled(), covering NORMAL/PROBE iter_cost=1
    and REPAIR !probe iter_cost=2).
  - Compiles ONLY 1 binary:
      .runtime_tmp/viscdf_round38/F3a_prime/native/local_sparse_scp_planner_node
    Reuses F3a's cpp_forbidden_voxel_gpu_shadow_node and all 24 frozen F0L binaries.
    Cleans objects/ immediately so disk footprint stays < 5 MB.
  - Builds both:
      1. .runtime_tmp/viscdf_round38/F3a_prime/tree  -> STUDY/viscdf_round38/c/native_F3ap_scope2.json & DA/F3ap.json
      2. .runtime_tmp/viscdf_round38/F3ab_prime/tree -> STUDY/viscdf_round38/c/native_F3abp_scope2.json & DA/F3abp.json
  - Verifies via full recursive tree diff that relative to F3a / F3ab:
      * ONLY 1 source file (local_sparse_scp_planner.cpp) differs
      * ONLY 1 binary (local_sparse_scp_planner_node) differs
      * ZERO diffs in final check, VBC, h=5mm, VisCDF, controller, F3a OCCUPIED constraint
        formula, kP2OccLipschitzBufferM=0.080m, cpp_forbidden_voxel_gpu_shadow_node,
        primitive_observation_guard.{hpp,cpp}, or f3b_rrt_bridge_node.py.
"""
import difflib
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from xml.etree import ElementTree as ET

from common38 import CODE, OUT, R37, ROOT, TMP, beijing_now, copy_verified, read, save, sha

FROZEN_RUNTIME = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime'
PLANNER_REL = 'src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp'
PLANNER_SRC_REPO = CODE / 'f3a_prime_src/local_sparse_scp_planner.cpp'

SHADOW_BIN_KEY = 'devel/lib/care_collision_cdf/cpp_forbidden_voxel_gpu_shadow_node'
PLANNER_BIN_KEY = 'devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node'

F3A_ALL_MODIFIED_SOURCES = (
    'src/care_collision_cdf/src/cpp_forbidden_voxel_gpu_shadow_node.cpp',
    'src/egocentric_arm_planner/include/egocentric_arm_planner/primitive_observation_guard.hpp',
    'src/egocentric_arm_planner/src/primitive_observation_guard.cpp',
    PLANNER_REL,
)
F3B_MODIFIED_FILES = (
    'src/egocentric_arm_planner/scripts/f3b_rrt_bridge_node.py',
    'src/egocentric_arm_planner/launch/phase1_planner.launch',
)
F3AB_ALL_MODIFIED_FILES = sorted(list(F3A_ALL_MODIFIED_SOURCES) + list(F3B_MODIFIED_FILES))

PROTECTED_ZERO_DIFF_VS_F0L = [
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

PROTECTED_ZERO_DIFF_VS_F3A = [
    'src/care_collision_cdf/src/cpp_forbidden_voxel_gpu_shadow_node.cpp',
    'src/egocentric_arm_planner/include/egocentric_arm_planner/primitive_observation_guard.hpp',
    'src/egocentric_arm_planner/src/primitive_observation_guard.cpp',
]

PROTECTED_ZERO_DIFF_VS_F3AB = PROTECTED_ZERO_DIFF_VS_F3A + list(F3B_MODIFIED_FILES)

P2_FINAL_ITER_TRUST_RAD = 0.015


def replace_bytes(path: Path, data: bytes, mode: int = 0o644):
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
    for tok in tokens:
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


def walk_tree_files(root: Path):
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != '__pycache__')
        dp = Path(dirpath)
        for fn in sorted(filenames):
            if fn.endswith('.pyc'):
                continue
            p = dp / fn
            out[str(p.relative_to(root))] = p
    return out


def diff_trees(base_tree: Path, cand_tree: Path):
    base_files = walk_tree_files(base_tree)
    cand_files = walk_tree_files(cand_tree)
    all_rels = sorted(set(base_files.keys()) | set(cand_files.keys()))
    diffs = []
    for rel in all_rels:
        p0 = base_files.get(rel)
        p1 = cand_files.get(rel)
        if p0 is None or p1 is None:
            diffs.append(rel)
            continue
        if p0.resolve() == p1.resolve():
            continue
        if sha(p0) != sha(p1):
            diffs.append(rel)
    return diffs, len(all_rels)


def dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob('*'):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def unified_diff_text(old_p: Path, new_p: Path, old_label: str, new_label: str):
    before = old_p.read_text(encoding='utf-8') if old_p.is_file() else ''
    after = new_p.read_text(encoding='utf-8')
    diff_txt = ''.join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=old_label,
            tofile=new_label,
        )
    )
    added = sum(1 for ln in diff_txt.splitlines() if ln.startswith('+') and not ln.startswith('+++'))
    removed = sum(1 for ln in diff_txt.splitlines() if ln.startswith('-') and not ln.startswith('---'))
    return diff_txt, added, removed


def assert_strict_p2_hunk(diff_txt: str, planner_text: str):
    """Fail-closed static gate audit on the F3a -> F3a' single trust-radius change."""
    added_lines = [ln[1:].strip() for ln in diff_txt.splitlines() if ln.startswith('+') and not ln.startswith('+++')]
    removed_lines = [ln[1:].strip() for ln in diff_txt.splitlines() if ln.startswith('-') and not ln.startswith('---')]

    expected_added = [
        'if (p2OccupiedMetricQpEnabled()) {',
        'const int iter_cost = (repair && !probe) ? 2 : 1;',
        'if (scp_iteration_ + iter_cost >= max_scp_iterations_) {',
        'trust_radius_ = std::min(trust_radius_, 0.015);',
        'trust = std::min(trust, 0.015);',
        '}',
        '}',
    ]
    expected_removed = [
        'if (p2_occ_enabled && scp_iteration_ + 1 == max_scp_iterations_) {',
        'trust_radius_ = std::min(trust_radius_, 0.05);',
        '}',
    ]
    if added_lines != expected_added:
        raise RuntimeError(f'Unexpected added lines in F3a -> F3a_prime diff: {added_lines}')
    if removed_lines != expected_removed:
        raise RuntimeError(f'Unexpected removed lines in F3a -> F3a_prime diff: {removed_lines}')
    # Verify protected F3a constants & formulas remain intact
    for needle in (
        'constexpr double kP2OccResolutionM = 0.05;',
        'constexpr double kP2OccHardMarginM = 0.0;',
        'constexpr double kP2OccPadM = 0.0005;',
        'constexpr double kP2OccLipschitzBufferM = 0.080;',
        'constexpr double kP2OccLipschitzStepInf = 0.020;',
        'geometry_guard.linearizeOccupiedCircumradius(',
        'geometry_guard.minOccupiedCircumradiusDistance(',
        'geometry_guard.maxPrimitiveDisplacementBound(',
    ):
        if needle not in planner_text:
            raise RuntimeError(f'Protected F3a formula/constant missing: {needle}')
    return dict(
        added_lines=added_lines,
        removed_lines=removed_lines,
        strictly_gated_by_p2OccupiedMetricQpEnabled=True,
        f3a_occupied_constraint_formula_untouched=True,
        kP2OccLipschitzBufferM_0_080_untouched=True,
        f0l_behavior_identical_when_disabled=True,
    )


def build():
    # 1. Verify frozen F0L, F3a, F3b, F3ab manifests (copied into R38 by namespace38)
    expected_refs = {
        'c/native_F0L_scope2.json': '34d54e81',
        'c/native_F3a_scope2.json': '285fda06',
        'c/native_F3b_scope2.json': 'e3cfd882',
        'c/native_F3ab_scope2.json': '7d7ff544',
    }
    ref_paths = {}
    ref_shas = {}
    ref_docs = {}
    for rel, prefix in expected_refs.items():
        dst = OUT / rel
        digest = copy_verified(R37 / rel, dst)
        if not digest.startswith(prefix):
            raise RuntimeError(f'Reference manifest prefix mismatch for {rel}: {digest}')
        ref_paths[rel] = dst
        ref_shas[rel] = digest
        ref_docs[rel] = read(dst)

    f0l = ref_docs['c/native_F0L_scope2.json']
    f3a = ref_docs['c/native_F3a_scope2.json']
    f3b = ref_docs['c/native_F3b_scope2.json']
    f3ab = ref_docs['c/native_F3ab_scope2.json']

    f0l_tree = Path(f0l['source_tree'])
    f3a_tree = Path(f3a['source_tree'])
    f3ab_tree = Path(f3ab['source_tree'])
    if f0l_tree != ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree':
        raise RuntimeError(f'Unexpected frozen F0L source_tree: {f0l_tree}')
    if not f3a_tree.is_dir() or not f3ab_tree.is_dir():
        raise RuntimeError(f'Missing R37 F3a/F3ab trees: {f3a_tree}, {f3ab_tree}')
    if not PLANNER_SRC_REPO.is_file():
        raise RuntimeError(f'Missing F3a_prime planner source in repo: {PLANNER_SRC_REPO}')

    # Verify all 26 frozen F0L binaries and F3a's shadow binary on disk
    f0l_bins = f0l['binaries']
    f3a_bins = f3a['binaries']
    f3ab_bins = f3ab['binaries']
    if len(f0l_bins) != 26 or len(f3a_bins) != 26 or len(f3ab_bins) != 26:
        raise RuntimeError('Expected 26 binaries in F0L, F3a, F3ab manifests')
    for rel_bin, entry in f0l_bins.items():
        if sha(Path(entry['file'])) != entry['sha256']:
            raise RuntimeError(f'Frozen F0L binary mismatch on disk: {rel_bin}')
    shadow_bin_f3a = Path(f3a_bins[SHADOW_BIN_KEY]['file'])
    shadow_bin_f3a_sha = sha(shadow_bin_f3a)
    if shadow_bin_f3a_sha != f3a_bins[SHADOW_BIN_KEY]['sha256'] or shadow_bin_f3a_sha != f3ab_bins[SHADOW_BIN_KEY]['sha256']:
        raise RuntimeError('F3a shadow binary mismatch on disk')

    frozen_libs = {
        Path(entry['file']).name: entry['file']
        for entry in f0l_bins.values()
        if entry['file'].endswith('.so')
    }

    # 2. Build F3a_prime/tree by symlink-cloning F3a/tree + replacing ONLY local_sparse_scp_planner.cpp
    f3ap_root = TMP / 'F3a_prime'
    f3ap_tree = f3ap_root / 'tree'
    f3ap_obj = f3ap_root / 'objects'
    f3ap_native = f3ap_root / 'native'
    for d in (f3ap_tree, f3ap_obj):
        if d.exists():
            shutil.rmtree(d)
    f3ap_root.mkdir(parents=True, exist_ok=True)
    f3ap_obj.mkdir(parents=True, exist_ok=True)
    f3ap_native.mkdir(parents=True, exist_ok=True)

    shutil.copytree(
        f3a_tree,
        f3ap_tree,
        symlinks=True,
        copy_function=lambda a, b: os.symlink(Path(a).resolve(), b),
    )
    for pyc in (f3ap_tree / 'src/egocentric_arm_planner/scripts/__pycache__',):
        if pyc.is_symlink():
            pyc.unlink()
        elif pyc.is_dir():
            shutil.rmtree(pyc)

    replace_bytes(f3ap_tree / PLANNER_REL, PLANNER_SRC_REPO.read_bytes(), mode=0o644)

    # Static diff audit F3a -> F3a' BEFORE compiling
    f3ap_vs_f3a_diffs, f3ap_scanned = diff_trees(f3a_tree, f3ap_tree)
    if f3ap_vs_f3a_diffs != [PLANNER_REL]:
        raise RuntimeError(f'F3a_prime vs F3a tree diff must be ONLY [{PLANNER_REL}], got {f3ap_vs_f3a_diffs}')
    f3ap_vs_f0l_diffs, f3ap_f0l_scanned = diff_trees(f0l_tree, f3ap_tree)
    if f3ap_vs_f0l_diffs != sorted(F3A_ALL_MODIFIED_SOURCES):
        raise RuntimeError(f'F3a_prime vs F0L tree diff mismatch: {f3ap_vs_f0l_diffs}')

    diff_vs_f3a_txt, diff_vs_f3a_add, diff_vs_f3a_rem = unified_diff_text(
        f3a_tree / PLANNER_REL,
        f3ap_tree / PLANNER_REL,
        f'F3a/{PLANNER_REL}',
        f'F3a_prime/{PLANNER_REL}',
    )
    gate_audit = assert_strict_p2_hunk(diff_vs_f3a_txt, (f3ap_tree / PLANNER_REL).read_text(encoding='utf-8'))

    # 3. Compile ONLY local_sparse_scp_planner_node into .runtime_tmp/viscdf_round38/F3a_prime/native/
    planner_flags_file = ROOT / 'build/egocentric_arm_planner/CMakeFiles/local_sparse_scp_planner_node.dir/flags.make'
    planner_link_file = FROZEN_RUNTIME / 'build/egocentric_arm_planner/CMakeFiles/local_sparse_scp_planner_node.dir/link.txt'
    p_defs, p_incs, p_flags = parse_flags_make(planner_flags_file, f3ap_tree)
    planner_units = [
        'local_sparse_scp_planner_node.cpp',
        'local_sparse_scp_planner.cpp',
        'primitive_observation_guard.cpp',
    ]
    planner_compile_cmds = []
    planner_obj_map = {}
    t0 = time.monotonic()
    for unit in planner_units:
        unit_src = f3ap_tree / 'src/egocentric_arm_planner/src' / unit
        unit_obj = f3ap_obj / (unit + '.o')
        cmd = [
            '/usr/bin/c++', *p_defs, *p_incs, *p_flags,
            *(['-include', 'pinocchio/fwd.hpp'] if unit == 'local_sparse_scp_planner.cpp' else []),
            '-c', str(unit_src), '-o', str(unit_obj),
        ]
        print(f'[F3a_prime] Compiling {unit}...', flush=True)
        subprocess.run(cmd, check=True)
        planner_compile_cmds.append(cmd)
        planner_obj_map[f'CMakeFiles/local_sparse_scp_planner_node.dir/src/{unit}.o'] = unit_obj

    planner_bin = f3ap_native / 'local_sparse_scp_planner_node'
    planner_tmp = f3ap_native / 'local_sparse_scp_planner_node.new'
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
    planner_compile_s = time.monotonic() - t0
    planner_bin_sha = sha(planner_bin)
    if planner_bin_sha == f3a_bins[PLANNER_BIN_KEY]['sha256']:
        raise RuntimeError('Rebuilt F3a_prime planner binary unexpectedly identical to F3a')
    print(f'[F3a_prime] Built local_sparse_scp_planner_node ({planner_compile_s:.1f}s) sha={planner_bin_sha}', flush=True)

    # Symlink F3a's frozen shadow binary into F3a_prime/native/ for symmetry with round25_windows.py
    shadow_link_ap = f3ap_native / 'cpp_forbidden_voxel_gpu_shadow_node'
    if shadow_link_ap.is_symlink() or shadow_link_ap.exists():
        shadow_link_ap.unlink()
    shadow_link_ap.symlink_to(shadow_bin_f3a)
    assert sha(shadow_link_ap) == shadow_bin_f3a_sha

    # Clean intermediate objects immediately -> disk footprint < 5 MB!
    shutil.rmtree(f3ap_obj)

    # 4. Build F3ab_prime/tree by symlink-cloning F3ab/tree + replacing ONLY local_sparse_scp_planner.cpp
    f3abp_root = TMP / 'F3ab_prime'
    f3abp_tree = f3abp_root / 'tree'
    f3abp_native = f3abp_root / 'native'
    if f3abp_tree.exists():
        shutil.rmtree(f3abp_tree)
    f3abp_root.mkdir(parents=True, exist_ok=True)
    f3abp_native.mkdir(parents=True, exist_ok=True)

    shutil.copytree(
        f3ab_tree,
        f3abp_tree,
        symlinks=True,
        copy_function=lambda a, b: os.symlink(Path(a).resolve(), b),
    )
    for pyc in (f3abp_tree / 'src/egocentric_arm_planner/scripts/__pycache__',):
        if pyc.is_symlink():
            pyc.unlink()
        elif pyc.is_dir():
            shutil.rmtree(pyc)

    replace_bytes(f3abp_tree / PLANNER_REL, (f3ap_tree / PLANNER_REL).read_bytes(), mode=0o644)
    assert sha(f3abp_tree / PLANNER_REL) == sha(f3ap_tree / PLANNER_REL)

    # Symlink the 2 non-F0L binaries into F3ab_prime/native/ (required by round25_windows.py)
    for dst_name, src_target in (
        ('local_sparse_scp_planner_node', planner_bin),
        ('cpp_forbidden_voxel_gpu_shadow_node', shadow_bin_f3a),
    ):
        lnk = f3abp_native / dst_name
        if lnk.is_symlink() or lnk.exists():
            lnk.unlink()
        lnk.symlink_to(src_target)

    # Verify disk usage across F3a_prime + F3ab_prime < 5 MB
    f3ap_disk_bytes = dir_size_bytes(f3ap_root)
    f3abp_disk_bytes = dir_size_bytes(f3abp_root)
    total_disk_bytes = f3ap_disk_bytes + f3abp_disk_bytes
    if total_disk_bytes >= 5_000_000:
        raise RuntimeError(f'F3a_prime + F3ab_prime disk usage exceeded 5 MB budget: {total_disk_bytes} bytes')

    # Full recursive tree diff audit for F3ab_prime vs F3ab and vs F0L
    f3abp_vs_f3ab_diffs, f3abp_scanned = diff_trees(f3ab_tree, f3abp_tree)
    if f3abp_vs_f3ab_diffs != [PLANNER_REL]:
        raise RuntimeError(f'F3ab_prime vs F3ab tree diff must be ONLY [{PLANNER_REL}], got {f3abp_vs_f3ab_diffs}')
    f3abp_vs_f0l_diffs, f3abp_f0l_scanned = diff_trees(f0l_tree, f3abp_tree)
    if f3abp_vs_f0l_diffs != F3AB_ALL_MODIFIED_FILES:
        raise RuntimeError(f'F3ab_prime vs F0L tree diff mismatch: {f3abp_vs_f0l_diffs}')

    # Verify XML & no_leak.planning() on F3ab_prime launch file
    launch_rel = 'src/egocentric_arm_planner/launch/phase1_planner.launch'
    parsed = ET.fromstring((f3abp_tree / launch_rel).read_text(encoding='utf-8'))
    f3b_nodes = [n for n in parsed.iter('node') if n.get('name') == 'receding_horizon_f3b_rrt_bridge']
    assert len(f3b_nodes) == 1 and f3b_nodes[0].get('if') == '$(optenv CARE_F3B_GUIDANCE_ENABLED false)'

    # Verify protected zero-diff files
    def check_protected(base, cand, rels):
        res = {}
        for rel in rels:
            s0 = sha(base / rel)
            s1 = sha(cand / rel)
            if s0 != s1:
                raise RuntimeError(f'Protected zero-diff file changed: {rel}')
            res[rel] = dict(sha256=s1, identical=True)
        return res

    prot_ap_f0l = check_protected(f0l_tree, f3ap_tree, PROTECTED_ZERO_DIFF_VS_F0L)
    prot_ap_f3a = check_protected(f3a_tree, f3ap_tree, PROTECTED_ZERO_DIFF_VS_F3A)
    prot_abp_f0l = check_protected(f0l_tree, f3abp_tree, PROTECTED_ZERO_DIFF_VS_F0L)
    prot_abp_f3ab = check_protected(f3ab_tree, f3abp_tree, PROTECTED_ZERO_DIFF_VS_F3AB)

    # 5. Assemble binary tables (24 F0L frozen + 1 F3a shadow reused + 1 F3a_prime planner rebuilt)
    updated_bins = dict(f0l_bins)
    updated_bins[SHADOW_BIN_KEY] = dict(file=str(shadow_bin_f3a), sha256=shadow_bin_f3a_sha)
    updated_bins[PLANNER_BIN_KEY] = dict(file=str(planner_bin), sha256=planner_bin_sha)

    bin_diffs_vs_f3a = sorted(k for k in updated_bins if updated_bins[k]['sha256'] != f3a_bins[k]['sha256'])
    bin_diffs_vs_f3ab = sorted(k for k in updated_bins if updated_bins[k]['sha256'] != f3ab_bins[k]['sha256'])
    bin_diffs_vs_f0l = sorted(k for k in updated_bins if updated_bins[k]['sha256'] != f0l_bins[k]['sha256'])
    if bin_diffs_vs_f3a != [PLANNER_BIN_KEY] or bin_diffs_vs_f3ab != [PLANNER_BIN_KEY]:
        raise RuntimeError(f'Binary diff vs F3a/F3ab must be ONLY [{PLANNER_BIN_KEY}]')
    if bin_diffs_vs_f0l != sorted([SHADOW_BIN_KEY, PLANNER_BIN_KEY]):
        raise RuntimeError(f'Binary diff vs F0L unexpected: {bin_diffs_vs_f0l}')

    identical_vs_f0l = sorted(k for k in updated_bins if updated_bins[k]['sha256'] == f0l_bins[k]['sha256'])
    identical_vs_f3a = sorted(k for k in updated_bins if updated_bins[k]['sha256'] == f3a_bins[k]['sha256'])
    assert len(identical_vs_f0l) == 24 and len(identical_vs_f3a) == 25

    # 6. Register STUDY/viscdf_round38/c/native_F3ap_scope2.json
    f3ap_changed_sources = dict(f3a['changed_sources'])
    f3ap_changed_sources[PLANNER_REL] = sha(f3ap_tree / PLANNER_REL)
    f3ap_manifest = dict(
        f3a,
        source_tree=str(f3ap_tree),
        changed_sources=f3ap_changed_sources,
        binaries=updated_bins,
        c1_source_sha256=f3ap_changed_sources[PLANNER_REL],
        mode='F3ap',
        parent_manifest=str(ref_paths['c/native_F0L_scope2.json']),
        parent_manifest_sha256=ref_shas['c/native_F0L_scope2.json'],
        parent_f3a_manifest=str(ref_paths['c/native_F3a_scope2.json']),
        parent_f3a_manifest_sha256=ref_shas['c/native_F3a_scope2.json'],
        p2_occupied_metric_qp=True,
        p2_trust_region_fix=True,
        p2_final_iter_trust_rad=P2_FINAL_ITER_TRUST_RAD,
        p2_occupied_metric_qp_env=dict(CARE_P2_OCCUPIED_METRIC_QP='true'),
        f3a_revision='r38_p2_f3a_prime_final_iter_trust_0p015_post_grow',
        ablation_switches=(
            'F0L + CARE_P2_OCCUPIED_METRIC_QP=true '
            '(F3a OCCUPIED metric QP + R38 P2 post-grow final-iter trust<=0.015 rad for NORMAL/PROBE/REPAIR)'
        ),
    )
    f3ap_manifest_path = OUT / 'c/native_F3ap_scope2.json'
    save(f3ap_manifest_path, f3ap_manifest)
    f3ap_manifest_sha = sha(f3ap_manifest_path)

    # 7. Register STUDY/viscdf_round38/c/native_F3abp_scope2.json
    f3abp_changed_sources = dict(f3ab['changed_sources'])
    f3abp_changed_sources[PLANNER_REL] = sha(f3abp_tree / PLANNER_REL)
    f3abp_manifest = dict(
        f3ab,
        source_tree=str(f3abp_tree),
        changed_sources=f3abp_changed_sources,
        binaries=updated_bins,
        c1_source_sha256=f3abp_changed_sources[PLANNER_REL],
        mode='F3abp',
        parent_manifest=str(ref_paths['c/native_F0L_scope2.json']),
        parent_manifest_sha256=ref_shas['c/native_F0L_scope2.json'],
        parent_f3a_manifest=str(ref_paths['c/native_F3a_scope2.json']),
        parent_f3a_manifest_sha256=ref_shas['c/native_F3a_scope2.json'],
        parent_f3b_manifest=str(ref_paths['c/native_F3b_scope2.json']),
        parent_f3b_manifest_sha256=ref_shas['c/native_F3b_scope2.json'],
        parent_f3ab_manifest=str(ref_paths['c/native_F3ab_scope2.json']),
        parent_f3ab_manifest_sha256=ref_shas['c/native_F3ab_scope2.json'],
        parent_f3ap_manifest=str(f3ap_manifest_path),
        parent_f3ap_manifest_sha256=f3ap_manifest_sha,
        p2_occupied_metric_qp=True,
        p2_trust_region_fix=True,
        p2_final_iter_trust_rad=P2_FINAL_ITER_TRUST_RAD,
        p2_occupied_metric_qp_env=dict(CARE_P2_OCCUPIED_METRIC_QP='true'),
        f3a_revision=f3ap_manifest['f3a_revision'],
        f3b_guidance=True,
        f3b_guidance_layer=True,
        round38_stack='F3abp_f3a_prime_final_iter_trust_0p015_plus_f3b_online_optimistic_rrt_guidance',
        ablation_switches=(
            'F0L + CARE_P2_OCCUPIED_METRIC_QP=true '
            '(F3a OCCUPIED metric QP + R38 P2 post-grow final-iter trust<=0.015 rad) '
            '+ CARE_F3B_GUIDANCE_ENABLED=true (online optimistic RRT-Connect guidance bridge)'
        ),
    )
    f3abp_manifest_path = OUT / 'c/native_F3abp_scope2.json'
    save(f3abp_manifest_path, f3abp_manifest)
    f3abp_manifest_sha = sha(f3abp_manifest_path)

    # 8. Write Diff Audits: STUDY/viscdf_round38/DA/F3ap.json & STUDY/viscdf_round38/DA/F3abp.json
    diff_entry_vs_parent = dict(
        path=PLANNER_REL,
        parent_sha256=sha(f3a_tree / PLANNER_REL),
        prime_sha256=sha(f3ap_tree / PLANNER_REL),
        repo_copy_sha256=sha(PLANNER_SRC_REPO),
        lines_added=diff_vs_f3a_add,
        lines_removed=diff_vs_f3a_rem,
        diff=diff_vs_f3a_txt,
    )

    common_bin_summary = dict(
        total_binaries=26,
        byte_identical_to_parent_F3_count=25,
        rebuilt_vs_parent_F3_count=1,
        rebuilt_vs_parent_F3_binaries=[PLANNER_BIN_KEY],
        byte_identical_to_F0L_count=24,
        reused_from_F3a_count=1,
        reused_from_F3a_binaries={
            SHADOW_BIN_KEY: dict(
                file=str(shadow_bin_f3a),
                sha256=shadow_bin_f3a_sha,
                identical_to_F3a=True,
            )
        },
        rebuilt_binaries={
            PLANNER_BIN_KEY: dict(
                f0l_sha256=f0l_bins[PLANNER_BIN_KEY]['sha256'],
                f3a_sha256=f3a_bins[PLANNER_BIN_KEY]['sha256'],
                prime_sha256=planner_bin_sha,
                file=str(planner_bin),
                size_bytes=planner_bin.stat().st_size,
            )
        },
        byte_identical_to_F0L_binaries=identical_vs_f0l,
    )

    f3ap_audit = dict(
        round=38,
        component='F3ap',
        display_name="F3a'",
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        parent_F0L_manifest=str(ref_paths['c/native_F0L_scope2.json']),
        parent_F0L_manifest_sha256=ref_shas['c/native_F0L_scope2.json'],
        parent_F3a_manifest=str(ref_paths['c/native_F3a_scope2.json']),
        parent_F3a_manifest_sha256=ref_shas['c/native_F3a_scope2.json'],
        candidate_manifest=str(f3ap_manifest_path),
        candidate_manifest_sha256=f3ap_manifest_sha,
        source_tree=str(f3ap_tree),
        feature_gate_env='CARE_P2_OCCUPIED_METRIC_QP',
        source_diff_count_vs_F3a=len(f3ap_vs_f3a_diffs),
        modified_source_files_vs_F3a=f3ap_vs_f3a_diffs,
        full_tree_files_scanned_vs_F3a=f3ap_scanned,
        source_diff_count_vs_F0L=len(f3ap_vs_f0l_diffs),
        modified_source_files_vs_F0L=f3ap_vs_f0l_diffs,
        full_tree_files_scanned_vs_F0L=f3ap_f0l_scanned,
        frozen_changes_outside_scope=0,
        protected_zero_diff_vs_F0L=prot_ap_f0l,
        protected_zero_diff_vs_F3a=prot_ap_f3a,
        final_check_zero_diffs=True,
        vbc_zero_diffs=True,
        h_5mm_zero_diffs=True,
        safety_contract_zero_diffs=True,
        viscdf_zero_diffs=True,
        controller_zero_diffs=True,
        occupied_constraint_formula_zero_diffs=True,
        p2_static_gate_audit=gate_audit,
        binary_summary=common_bin_summary,
        compile_receipt=dict(
            planner_compile_s=round(planner_compile_s, 3),
            planner_compile_cmds=planner_compile_cmds,
            planner_link_cmd=planner_link_cmd,
            intermediate_objects_cleaned=True,
            f3ap_runtime_disk_bytes=f3ap_disk_bytes,
            f3ap_runtime_disk_mb=round(f3ap_disk_bytes / 1e6, 3),
        ),
        source_diff_vs_F3a=diff_entry_vs_parent,
    )
    f3ap_audit_path = OUT / 'DA/F3ap.json'
    save(f3ap_audit_path, f3ap_audit)

    f3abp_audit = dict(
        round=38,
        component='F3abp',
        display_name="F3ab'",
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        parent_F0L_manifest=str(ref_paths['c/native_F0L_scope2.json']),
        parent_F0L_manifest_sha256=ref_shas['c/native_F0L_scope2.json'],
        parent_F3ab_manifest=str(ref_paths['c/native_F3ab_scope2.json']),
        parent_F3ab_manifest_sha256=ref_shas['c/native_F3ab_scope2.json'],
        parent_F3ap_manifest=str(f3ap_manifest_path),
        parent_F3ap_manifest_sha256=f3ap_manifest_sha,
        candidate_manifest=str(f3abp_manifest_path),
        candidate_manifest_sha256=f3abp_manifest_sha,
        source_tree=str(f3abp_tree),
        feature_gate_envs=['CARE_P2_OCCUPIED_METRIC_QP', 'CARE_F3B_GUIDANCE_ENABLED'],
        source_diff_count_vs_F3ab=len(f3abp_vs_f3ab_diffs),
        modified_source_files_vs_F3ab=f3abp_vs_f3ab_diffs,
        full_tree_files_scanned_vs_F3ab=f3abp_scanned,
        source_diff_count_vs_F0L=len(f3abp_vs_f0l_diffs),
        modified_source_files_vs_F0L=f3abp_vs_f0l_diffs,
        full_tree_files_scanned_vs_F0L=f3abp_f0l_scanned,
        frozen_changes_outside_scope=0,
        protected_zero_diff_vs_F0L=prot_abp_f0l,
        protected_zero_diff_vs_F3ab=prot_abp_f3ab,
        final_check_zero_diffs=True,
        vbc_zero_diffs=True,
        h_5mm_zero_diffs=True,
        safety_contract_zero_diffs=True,
        viscdf_zero_diffs=True,
        controller_zero_diffs=True,
        occupied_constraint_formula_zero_diffs=True,
        f3b_bridge_zero_diffs=True,
        p2_static_gate_audit=gate_audit,
        binary_summary=common_bin_summary,
        disk_receipt=dict(
            f3ap_runtime_disk_bytes=f3ap_disk_bytes,
            f3abp_runtime_disk_bytes=f3abp_disk_bytes,
            combined_runtime_disk_bytes=total_disk_bytes,
            combined_runtime_disk_mb=round(total_disk_bytes / 1e6, 3),
        ),
        source_diff_vs_F3ab=diff_entry_vs_parent,
    )
    f3abp_audit_path = OUT / 'DA/F3abp.json'
    save(f3abp_audit_path, f3abp_audit)

    print('R38_F3AP_MANIFEST_SHA', f3ap_manifest_sha, flush=True)
    print('R38_F3ABP_MANIFEST_SHA', f3abp_manifest_sha, flush=True)
    print('R38_F3AP_PLANNER_BIN_SHA', planner_bin_sha, flush=True)
    print('R38_F3AP_SHADOW_BIN_SHA', shadow_bin_f3a_sha, '(reused from F3a)', flush=True)
    print('R38_F3AP_AUDIT_SHA', sha(f3ap_audit_path), flush=True)
    print('R38_F3ABP_AUDIT_SHA', sha(f3abp_audit_path), flush=True)
    print(
        'R38_DIFF_AUDIT',
        f'F3ap_vs_F3a=1src/1bin',
        f'F3abp_vs_F3ab=1src/1bin',
        f'disk_mb={total_disk_bytes / 1e6:.3f}',
        flush=True,
    )


if __name__ == '__main__':
    build()
