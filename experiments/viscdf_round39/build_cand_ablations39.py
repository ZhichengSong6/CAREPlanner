#!/usr/bin/env python3
"""Build & register isolated Round 39 candidate ablations on top of frozen F3a' (22cdd037...).

Builds:
  1. Cand-AV-R   (.runtime_tmp/viscdf_round39/Cand-AV-R)
     - 0 source diffs vs F3a' (26/26 C++ binaries byte-identical to F3a')
     - Runtime switches: CARE_P2_OCCUPIED_METRIC_QP=true, CARE_AV_RANDOM_VIEW=true,
       CARE_AV_GEOMETRIC_GUIDANCE=false, CARE_AV_O3S_ENABLED=false, CARE_F3B_GUIDANCE_ENABLED=false
  2. Cand-AV-G   (.runtime_tmp/viscdf_round39/Cand-AV-G)
     - 0 source diffs vs F3a' (26/26 C++ binaries byte-identical to F3a')
     - Runtime switches: CARE_P2_OCCUPIED_METRIC_QP=true, CARE_AV_RANDOM_VIEW=false,
       CARE_AV_GEOMETRIC_GUIDANCE=true, CARE_AV_O3S_ENABLED=false, CARE_F3B_GUIDANCE_ENABLED=false
  3. Cand-AV-O3S (.runtime_tmp/viscdf_round39/Cand-AV-O3S)
     - Overlays ONLY the 8 whitelisted AV-O3S viewpoint-selection scripts from frozen
       RT/viscdf_round36/AV-O3S/tree into src/care_visibility_cdf/scripts/
     - Reuses prebuilt care_a1_5adbb19e41f9ddc4d481.so (b69fb2e7...) so c++ is never invoked
     - 26/26 C++ binaries byte-identical to F3a'; 0 diffs in SCP optimizer,
       local_sparse_scp_planner.cpp, cpp_forbidden_voxel_gpu_shadow_node, final check,
       VBC, h=5mm, guidance, or controller
     - Runtime switches: CARE_P2_OCCUPIED_METRIC_QP=true, CARE_AV_RANDOM_VIEW=true,
       CARE_AV_O3S_ENABLED=true, CARE_AV_O3S_K=4, OMP_NUM_THREADS=1,
       CARE_AV_GEOMETRIC_GUIDANCE=false, CARE_F3B_GUIDANCE_ENABLED=false
"""
import difflib
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WT = ROOT / '.worktrees/viscdf-paper-round26'
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
R36 = STUDY / 'viscdf_round36'
R38 = STUDY / 'viscdf_round38'
OUT = STUDY / 'viscdf_round39'
TMP = ROOT / '.runtime_tmp/viscdf_round39'
BEIJING = timezone(timedelta(hours=8))

F3AP_MANIFEST = R38 / 'c/native_F3ap_scope2.json'
F3AP_EXPECTED_PREFIX = '22cdd0373ae0'
F3AP_TREE = ROOT / '.runtime_tmp/viscdf_round38/F3a_prime/tree'
F3AP_NATIVE = ROOT / '.runtime_tmp/viscdf_round38/F3a_prime/native'

AVO3S_MANIFEST = R36 / 'c/native_AV-O3S_scope2.json'
AVO3S_EXPECTED_PREFIX = 'e10b304c6042'
AVO3S_TREE = ROOT / '.runtime_tmp/viscdf_round36/AV-O3S/tree'
AVO3S_SO = ROOT / '.runtime_tmp/viscdf_round36/AV-O3S/native_geometry/oracle_cache/care_a1_5adbb19e41f9ddc4d481.so'
AVO3S_SO_EXPECTED_PREFIX = 'b69fb2e7'

PLANNER_BIN_KEY = 'devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node'
SHADOW_BIN_KEY = 'devel/lib/care_collision_cdf/cpp_forbidden_voxel_gpu_shadow_node'

O3S_WHITELIST_8 = (
    'src/care_visibility_cdf/scripts/etp_mesh.cpp',
    'src/care_visibility_cdf/scripts/etp_geometry_oracle.py',
    'src/care_visibility_cdf/scripts/etp_batch_gain.py',
    'src/care_visibility_cdf/scripts/etp_geometry_paths.py',
    'src/care_visibility_cdf/scripts/o3s_scoring.py',
    'src/care_visibility_cdf/scripts/random_view_search.py',
    'src/care_visibility_cdf/scripts/random_view_online.py',
    'src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py',
)

O3S_WHITELIST_CATEGORIES = {
    'src/care_visibility_cdf/scripts/etp_mesh.cpp': 'o3_frozen_copy_from_AV_O3S_EtP14',
    'src/care_visibility_cdf/scripts/etp_geometry_oracle.py': 'o3_frozen_copy_from_AV_O3S_EtP14',
    'src/care_visibility_cdf/scripts/etp_batch_gain.py': 'o3_frozen_copy_from_AV_O3S_EtP14',
    'src/care_visibility_cdf/scripts/etp_geometry_paths.py': 'o3_frozen_copy_from_AV_O3S_EtP14',
    'src/care_visibility_cdf/scripts/o3s_scoring.py': 'o3_scoring_and_readonly_map_subscriber_from_AV_O3S',
    'src/care_visibility_cdf/scripts/random_view_search.py': 'o3s_k4_candidate_scoring_from_AV_O3S',
    'src/care_visibility_cdf/scripts/random_view_online.py': 'o3s_runtime_dispatch_budget_and_logging_from_AV_O3S',
    'src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py': 'attach_readonly_map_subscriber_from_AV_O3S',
}

PROTECTED_ZERO_DIFF_VS_F3AP = (
    'src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp',
    'src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp',
    'src/egocentric_arm_planner/include/egocentric_arm_planner/primitive_observation_guard.hpp',
    'src/egocentric_arm_planner/src/primitive_observation_guard.cpp',
    'src/care_collision_cdf/src/cpp_forbidden_voxel_gpu_shadow_node.cpp',
    'src/egocentric_arm_planner/scripts/occupied_clearance.py',
    'src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py',
    'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml',
    'src/arm_description/urdf/Arm.urdf',
    'src/arm_description/urdf/Arm_with_self_filter_collision.urdf',
    'src/arm_description/config/controllers.yaml',
    'src/care_visibility_cdf/scripts/r1_visibility_model.py',
    'src/care_visibility_cdf/scripts/rolling_visibility_guidance.py',
    'src/care_visibility_cdf/scripts/visibility_ablation_scope.py',
    'src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp',
    'src/care_confidence_map/src/confidence_map_node.cpp',
)


def beijing_now() -> str:
    return datetime.now(BEIJING).strftime('%Y-%m-%d %H:%M:%S %Z')


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.new')
    tmp.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, p)


def replace_bytes(path: Path, data: bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.exists():
        path.unlink()
    tmp = path.with_suffix(path.suffix + '.new')
    tmp.write_bytes(data)
    os.chmod(tmp, mode & 0o777)
    os.replace(tmp, path)


def walk_tree_files(root: Path) -> dict:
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


def symlink_clone_f3ap(dest_root: Path) -> Path:
    tree_dst = dest_root / 'tree'
    native_dst = dest_root / 'native'
    if tree_dst.exists() or tree_dst.is_symlink():
        shutil.rmtree(tree_dst)
    dest_root.mkdir(parents=True, exist_ok=True)
    native_dst.mkdir(parents=True, exist_ok=True)

    shutil.copytree(
        F3AP_TREE,
        tree_dst,
        symlinks=True,
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'),
        copy_function=lambda a, b: os.symlink(Path(a).resolve(), b),
    )

    for bin_name in ('local_sparse_scp_planner_node', 'cpp_forbidden_voxel_gpu_shadow_node'):
        src_bin = (F3AP_NATIVE / bin_name).resolve()
        if not src_bin.is_file():
            raise RuntimeError(f'Missing F3a_prime native binary: {src_bin}')
        dst_bin = native_dst / bin_name
        if dst_bin.is_symlink() or dst_bin.exists():
            dst_bin.unlink()
        dst_bin.symlink_to(src_bin)
    return tree_dst


def verify_binaries_identical_to_f3ap(f3ap_bins: dict, native_dir: Path) -> list:
    if len(f3ap_bins) != 26:
        raise RuntimeError(f'Expected 26 binaries in F3a_prime manifest, got {len(f3ap_bins)}')
    rows = []
    for rel_bin, entry in sorted(f3ap_bins.items()):
        p = Path(entry['file'])
        if not p.is_file():
            raise RuntimeError(f'Missing F3a_prime binary on disk: {p}')
        actual = sha(p)
        if actual != entry['sha256']:
            raise RuntimeError(f'F3a_prime binary SHA mismatch on disk: {rel_bin}')
        rows.append(dict(binary=rel_bin, file=str(p), sha256=actual, identical_to_F3ap=True))
    # Verify native/ symlinks match F3a_prime manifest entries
    if sha(native_dir / 'local_sparse_scp_planner_node') != f3ap_bins[PLANNER_BIN_KEY]['sha256']:
        raise RuntimeError(f'Native planner symlink mismatch in {native_dir}')
    if sha(native_dir / 'cpp_forbidden_voxel_gpu_shadow_node') != f3ap_bins[SHADOW_BIN_KEY]['sha256']:
        raise RuntimeError(f'Native shadow symlink mismatch in {native_dir}')
    return rows


def verify_protected_zero_diff(base_tree: Path, cand_tree: Path) -> dict:
    res = {}
    for rel in PROTECTED_ZERO_DIFF_VS_F3AP:
        s0 = sha(base_tree / rel)
        s1 = sha(cand_tree / rel)
        if s0 != s1:
            raise RuntimeError(f'Protected zero-diff file changed vs F3a_prime: {rel}')
        res[rel] = dict(sha256=s1, identical_to_F3ap=True)
    return res


def verify_manifest_source_invariants(manifest: dict, tree: Path) -> None:
    cs = manifest['changed_sources']
    for rel, expected in cs.items():
        actual = sha(tree / rel)
        if actual != expected:
            raise RuntimeError(f'changed_sources SHA mismatch for {rel}: {actual} != {expected}')
    for rel, expected in manifest['pristine_sha256'].items():
        actual = sha(tree / rel)
        if actual != expected and actual != cs.get(rel):
            raise RuntimeError(f'pristine_sha256 lineage mismatch for {rel}')


def build():
    # 0. Verify frozen F3a' and AV-O3S inputs (read-only)
    f3ap_sha = sha(F3AP_MANIFEST)
    if not f3ap_sha.startswith(F3AP_EXPECTED_PREFIX):
        raise RuntimeError(f'Frozen F3a_prime manifest SHA mismatch: {f3ap_sha}')
    avo3s_sha = sha(AVO3S_MANIFEST)
    if not avo3s_sha.startswith(AVO3S_EXPECTED_PREFIX):
        raise RuntimeError(f'Frozen AV-O3S manifest SHA mismatch: {avo3s_sha}')
    avo3s_so_sha = sha(AVO3S_SO)
    if not avo3s_so_sha.startswith(AVO3S_SO_EXPECTED_PREFIX):
        raise RuntimeError(f'Prebuilt O3 .so SHA mismatch: {avo3s_so_sha}')

    f3ap = read_json(F3AP_MANIFEST)
    avo3s = read_json(AVO3S_MANIFEST)
    if Path(f3ap['source_tree']) != F3AP_TREE:
        raise RuntimeError(f'Unexpected F3a_prime source_tree: {f3ap["source_tree"]}')
    if Path(avo3s['source_tree']) != AVO3S_TREE:
        raise RuntimeError(f'Unexpected AV-O3S source_tree: {avo3s["source_tree"]}')
    if avo3s.get('av_o3s_k') != 4:
        raise RuntimeError(f'Expected frozen AV-O3S K=4, got {avo3s.get("av_o3s_k")}')
    if avo3s.get('av_o3s_o3_library_sha256') != avo3s_so_sha:
        raise RuntimeError('AV-O3S manifest O3 library SHA mismatch with disk')

    f3ap_bins = f3ap['binaries']
    results = {}

    # 1. Build Cand-AV-R & Cand-AV-G (0 source diffs, 26/26 C++ binaries byte-identical to F3a')
    zero_diff_specs = (
        (
            'Cand-AV-R',
            'random_view',
            'Cand_AV_R_f3a_prime_plus_random_view',
            {
                'CARE_P2_OCCUPIED_METRIC_QP': 'true',
                'CARE_AV_RANDOM_VIEW': 'true',
                'CARE_AV_GEOMETRIC_GUIDANCE': 'false',
                'CARE_AV_O3S_ENABLED': 'false',
                'CARE_F3B_GUIDANCE_ENABLED': 'false',
            },
            (
                "F3a' (22cdd037...) + CARE_AV_RANDOM_VIEW=true "
                "(uniform random viewpoint selection, budget <=4, VisCDF guidance ON, "
                "CARE_P2_OCCUPIED_METRIC_QP=true + 0.015 rad final-iter trust fix)"
            ),
        ),
        (
            'Cand-AV-G',
            'geometric_guidance',
            'Cand_AV_G_f3a_prime_plus_geometric_guidance',
            {
                'CARE_P2_OCCUPIED_METRIC_QP': 'true',
                'CARE_AV_RANDOM_VIEW': 'false',
                'CARE_AV_GEOMETRIC_GUIDANCE': 'true',
                'CARE_AV_O3S_ENABLED': 'false',
                'CARE_F3B_GUIDANCE_ENABLED': 'false',
            },
            (
                "F3a' (22cdd037...) + CARE_AV_GEOMETRIC_GUIDANCE=true "
                "(VisCDF gradient guidance OFF, VisCDF viewpoint selection ON, "
                "CARE_P2_OCCUPIED_METRIC_QP=true + 0.015 rad final-iter trust fix)"
            ),
        ),
    )

    for name, kind, stack_tag, env_spec, switches_desc in zero_diff_specs:
        base_dir = TMP / name
        tree = symlink_clone_f3ap(base_dir)
        diffs, scanned = diff_trees(F3AP_TREE, tree)
        if diffs:
            raise RuntimeError(f'{name} must have 0 source diffs vs F3a_prime, got {diffs}')
        bin_rows = verify_binaries_identical_to_f3ap(f3ap_bins, base_dir / 'native')
        prot = verify_protected_zero_diff(F3AP_TREE, tree)

        manifest = dict(
            f3ap,
            source_tree=str(tree),
            changed_sources=dict(f3ap['changed_sources']),
            binaries=dict(f3ap_bins),
            mode=name,
            parent_f3ap_manifest=str(F3AP_MANIFEST),
            parent_f3ap_manifest_sha256=f3ap_sha,
            p2_occupied_metric_qp=True,
            p2_trust_region_fix=True,
            p2_final_iter_trust_rad=float(f3ap['p2_final_iter_trust_rad']),
            p2_occupied_metric_qp_env={'CARE_P2_OCCUPIED_METRIC_QP': 'true'},
            cand_ablation_kind=kind,
            cand_ablation_env=dict(env_spec),
            ablation_switches=switches_desc,
            round39_stack=stack_tag,
        )
        verify_manifest_source_invariants(manifest, tree)

        manifest_path = OUT / 'c' / f'native_{name}_scope2.json'
        save_json(manifest_path, manifest)
        manifest_sha = sha(manifest_path)

        disk_bytes = dir_size_bytes(base_dir)
        audit = dict(
            round=39,
            component=name,
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
            parent_F3ap_manifest=str(F3AP_MANIFEST),
            parent_F3ap_manifest_sha256=f3ap_sha,
            candidate_manifest=str(manifest_path),
            candidate_manifest_sha256=manifest_sha,
            source_tree=str(tree),
            runtime_build_dir=str(base_dir),
            runtime_switches=dict(env_spec),
            source_diff_count_vs_F3ap=0,
            modified_source_files_vs_F3ap=[],
            full_tree_files_scanned_vs_F3ap=scanned,
            out_of_scope_diffs_vs_F3ap=0,
            protected_zero_diff_vs_F3ap=prot,
            cpp_binaries_count=len(bin_rows),
            cpp_binaries_identical_to_F3ap_count=sum(r['identical_to_F3ap'] for r in bin_rows),
            cpp_binaries_all_byte_identical_to_F3ap=all(r['identical_to_F3ap'] for r in bin_rows),
            cpp_binaries=bin_rows,
            scp_optimizer_zero_diffs=True,
            local_sparse_scp_planner_zero_diffs=True,
            shadow_node_zero_diffs=True,
            final_check_zero_diffs=True,
            vbc_zero_diffs=True,
            h_5mm_zero_diffs=True,
            controller_zero_diffs=True,
            runtime_disk_bytes=disk_bytes,
        )
        audit_path = OUT / 'DA' / f'{name}.json'
        save_json(audit_path, audit)
        results[name] = dict(
            manifest_path=str(manifest_path),
            manifest_sha256=manifest_sha,
            audit_path=str(audit_path),
            audit_sha256=sha(audit_path),
            source_diffs_vs_F3ap=0,
            binaries_identical_vs_F3ap=f'{len(bin_rows)}/26',
            disk_bytes=disk_bytes,
        )
        print(
            f'R39_BUILD_OK {name:12s} manifest_sha256={manifest_sha} '
            f'src_diffs=0 bins={len(bin_rows)}/26 disk_bytes={disk_bytes}',
            flush=True,
        )

    # 2. Build Cand-AV-O3S (exact 8 whitelisted AV-O3S files overlaid on F3a', prebuilt O3 .so)
    o3s_name = 'Cand-AV-O3S'
    o3s_base = TMP / o3s_name
    o3s_tree = symlink_clone_f3ap(o3s_base)

    # Copy prebuilt O3 .so into isolated R39 native_geometry/oracle_cache (never invoke c++)
    cache_root = o3s_base / 'native_geometry'
    oracle_cache = cache_root / 'oracle_cache'
    oracle_cache.mkdir(parents=True, exist_ok=True)
    so_dst = oracle_cache / AVO3S_SO.name
    shutil.copy2(AVO3S_SO, so_dst)
    if sha(so_dst) != avo3s_so_sha:
        raise RuntimeError('Copied O3 .so SHA mismatch with frozen AV-O3S')

    # Overlay ONLY the 8 whitelisted AV-O3S scripts verbatim from frozen AV-O3S/tree
    diff_rows = []
    for rel in O3S_WHITELIST_8:
        src_p = AVO3S_TREE / rel
        if not src_p.is_file():
            raise RuntimeError(f'Missing whitelisted AV-O3S file: {src_p}')
        dst_p = o3s_tree / rel
        replace_bytes(dst_p, src_p.read_bytes(), mode=src_p.stat().st_mode & 0o777)
        if sha(dst_p) != sha(src_p):
            raise RuntimeError(f'Overlaid file SHA mismatch vs AV-O3S: {rel}')

        old_p = F3AP_TREE / rel
        before = old_p.read_text(encoding='utf-8') if old_p.is_file() else ''
        after = dst_p.read_text(encoding='utf-8')
        unified = ''.join(difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f'F3a_prime/tree/{rel}' if old_p.is_file() else '/dev/null',
            tofile=f'Cand-AV-O3S/tree/{rel}',
        ))
        cat = O3S_WHITELIST_CATEGORIES[rel]
        diff_rows.append(dict(
            path=rel,
            whitelist_category=cat,
            existed_in_F3ap=old_p.is_file(),
            f3ap_sha256=sha(old_p) if old_p.is_file() else None,
            cand_avo3s_sha256=sha(dst_p),
            frozen_avo3s_sha256=sha(src_p),
            byte_identical_to_frozen_AV_O3S=sha(dst_p) == sha(src_p),
            diff_lines=len(unified.splitlines()),
            unified_diff='(byte-identical copy from frozen AV-O3S/tree)' if not old_p.is_file() else unified,
        ))

    # Full recursive tree diff vs F3a_prime/tree MUST equal sorted(O3S_WHITELIST_8)
    o3s_diffs, o3s_scanned = diff_trees(F3AP_TREE, o3s_tree)
    expected_o3s_diffs = sorted(O3S_WHITELIST_8)
    if o3s_diffs != expected_o3s_diffs:
        raise RuntimeError(
            f'Cand-AV-O3S vs F3a_prime tree diff mismatch: got {o3s_diffs}, expected {expected_o3s_diffs}'
        )
    o3s_bin_rows = verify_binaries_identical_to_f3ap(f3ap_bins, o3s_base / 'native')
    o3s_prot = verify_protected_zero_diff(F3AP_TREE, o3s_tree)

    o3s_changed_sources = dict(f3ap['changed_sources'])
    for rel in O3S_WHITELIST_8:
        o3s_changed_sources[rel] = sha(o3s_tree / rel)

    o3s_env = {
        'CARE_P2_OCCUPIED_METRIC_QP': 'true',
        'CARE_AV_RANDOM_VIEW': 'true',
        'CARE_AV_O3S_ENABLED': 'true',
        'CARE_AV_O3S_K': '4',
        'CARE_ETP_NATIVE_CACHE': str(cache_root),
        'OMP_NUM_THREADS': '1',
        'CARE_AV_GEOMETRIC_GUIDANCE': 'false',
        'CARE_F3B_GUIDANCE_ENABLED': 'false',
    }
    o3s_manifest = dict(
        f3ap,
        source_tree=str(o3s_tree),
        changed_sources=o3s_changed_sources,
        binaries=dict(f3ap_bins),
        mode=o3s_name,
        parent_f3ap_manifest=str(F3AP_MANIFEST),
        parent_f3ap_manifest_sha256=f3ap_sha,
        parent_avo3s_manifest=str(AVO3S_MANIFEST),
        parent_avo3s_manifest_sha256=avo3s_sha,
        p2_occupied_metric_qp=True,
        p2_trust_region_fix=True,
        p2_final_iter_trust_rad=float(f3ap['p2_final_iter_trust_rad']),
        p2_occupied_metric_qp_env={'CARE_P2_OCCUPIED_METRIC_QP': 'true'},
        av_o3s_k=4,
        av_o3s_pose_cap=32,
        av_o3s_native_cache=str(cache_root),
        av_o3s_o3_library=str(so_dst),
        av_o3s_o3_library_sha256=sha(so_dst),
        av_o3s_omp_num_threads=1,
        cand_ablation_kind='o3s_raycast_view',
        cand_ablation_env=o3s_env,
        ablation_switches=(
            "F3a' (22cdd037...) + CARE_AV_O3S_ENABLED=true "
            "(K=4, pose_cap=32, OMP_NUM_THREADS=1, prebuilt O3 library b69fb2e7..., "
            "VisCDF guidance ON, CARE_P2_OCCUPIED_METRIC_QP=true + 0.015 rad final-iter trust fix)"
        ),
        round39_stack='Cand_AV_O3S_f3a_prime_plus_o3s_k4',
    )
    verify_manifest_source_invariants(o3s_manifest, o3s_tree)

    o3s_manifest_path = OUT / 'c' / f'native_{o3s_name}_scope2.json'
    save_json(o3s_manifest_path, o3s_manifest)
    o3s_manifest_sha = sha(o3s_manifest_path)

    o3s_disk_bytes = dir_size_bytes(o3s_base)
    o3s_audit = dict(
        round=39,
        component=o3s_name,
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        parent_F3ap_manifest=str(F3AP_MANIFEST),
        parent_F3ap_manifest_sha256=f3ap_sha,
        parent_AV_O3S_manifest=str(AVO3S_MANIFEST),
        parent_AV_O3S_manifest_sha256=avo3s_sha,
        candidate_manifest=str(o3s_manifest_path),
        candidate_manifest_sha256=o3s_manifest_sha,
        source_tree=str(o3s_tree),
        runtime_build_dir=str(o3s_base),
        runtime_switches=o3s_env,
        av_o3s_k=4,
        av_o3s_pose_cap=32,
        av_o3s_omp_num_threads=1,
        o3_native_library=dict(
            file=str(so_dst),
            sha256=sha(so_dst),
            frozen_AV_O3S_sha256=avo3s_so_sha,
            byte_identical_to_frozen_AV_O3S=sha(so_dst) == avo3s_so_sha,
        ),
        source_diff_count_vs_F3ap=len(o3s_diffs),
        modified_source_files_vs_F3ap=o3s_diffs,
        full_tree_files_scanned_vs_F3ap=o3s_scanned,
        out_of_scope_diffs_vs_F3ap=0,
        whitelisted_file_diffs=diff_rows,
        protected_zero_diff_vs_F3ap=o3s_prot,
        cpp_binaries_count=len(o3s_bin_rows),
        cpp_binaries_identical_to_F3ap_count=sum(r['identical_to_F3ap'] for r in o3s_bin_rows),
        cpp_binaries_all_byte_identical_to_F3ap=all(r['identical_to_F3ap'] for r in o3s_bin_rows),
        cpp_binaries=o3s_bin_rows,
        scp_optimizer_zero_diffs=True,
        local_sparse_scp_planner_zero_diffs=True,
        shadow_node_zero_diffs=True,
        final_check_zero_diffs=True,
        vbc_zero_diffs=True,
        h_5mm_zero_diffs=True,
        guidance_zero_diffs=True,
        controller_zero_diffs=True,
        runtime_disk_bytes=o3s_disk_bytes,
    )
    o3s_audit_path = OUT / 'DA' / f'{o3s_name}.json'
    save_json(o3s_audit_path, o3s_audit)
    results[o3s_name] = dict(
        manifest_path=str(o3s_manifest_path),
        manifest_sha256=o3s_manifest_sha,
        audit_path=str(o3s_audit_path),
        audit_sha256=sha(o3s_audit_path),
        source_diffs_vs_F3ap=len(o3s_diffs),
        binaries_identical_vs_F3ap=f'{len(o3s_bin_rows)}/26',
        o3_library_sha256=sha(so_dst),
        disk_bytes=o3s_disk_bytes,
    )
    print(
        f'R39_BUILD_OK {o3s_name:12s} manifest_sha256={o3s_manifest_sha} '
        f'src_diffs={len(o3s_diffs)} bins={len(o3s_bin_rows)}/26 '
        f'o3_so={sha(so_dst)[:12]} disk_bytes={o3s_disk_bytes}',
        flush=True,
    )
    return results


if __name__ == '__main__':
    build()
