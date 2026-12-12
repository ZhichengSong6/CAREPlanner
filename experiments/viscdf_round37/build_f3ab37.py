#!/usr/bin/env python3
"""Compose and register isolated Round 37 F3ab (F3a + F3b).

Strict F3ab scope:
  - Combines F3a (4 modified C++ sources + 2 rebuilt binaries in .runtime_tmp/viscdf_round37/F3a/native/,
    24/26 binaries byte-identical to F0L) + F3b (f3b_rrt_bridge_node.py + phase1_planner.launch
    gating on CARE_F3B_GUIDANCE_ENABLED) into .runtime_tmp/viscdf_round37/F3ab/tree.
  - Verifies via full recursive tree diff against F0L (AVX_final/tree) that ONLY those 6 files
    differ (0 out-of-scope diffs; 0 diffs in final check, VBC, safety contract, VisCDF, controller).
  - Verifies all 26 binary SHAs (2 == F3a rebuilt binaries, 24 == F0L frozen binaries).
  - Registers STUDY/viscdf_round37/c/native_F3ab_scope2.json (with p2_occupied_metric_qp=true
    and f3b_guidance=true / f3b_guidance_layer=true) and writes STUDY/viscdf_round37/DA/F3ab.json.
"""
import difflib
import os
import shutil
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET

CODE = Path(__file__).resolve().parent
for _p in reversed((CODE, CODE.parent / 'viscdf_round36', CODE.parent / 'viscdf_round35', CODE.parent / 'viscdf_round34', CODE.parent / 'viscdf_round32')):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_f3a37 import (
    MODIFIED_SOURCES as F3A_MODIFIED_SOURCES,
    PLANNER_BIN_KEY,
    PROTECTED_ZERO_DIFF_PATHS,
    SHADOW_BIN_KEY,
)
from build_f3b37 import (
    BRIDGE_NODE_XML,
    BRIDGE_REL,
    LAUNCH_END_ANCHOR,
    LAUNCH_REL,
    REMAP_ADD,
    REMAP_ANCHOR,
)
from common37 import OUT, R35, ROOT, TMP, beijing_now, copy_verified, read, save, sha

F3A_REBUILT_BIN_KEYS = (SHADOW_BIN_KEY, PLANNER_BIN_KEY)
F3B_MODIFIED_FILES = (BRIDGE_REL, LAUNCH_REL)
ALL_ALLOWED_DIFFS = sorted(list(F3A_MODIFIED_SOURCES.keys()) + list(F3B_MODIFIED_FILES))


def replace_bytes(path: Path, data: bytes, mode: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.exists():
        path.unlink()
    tmp = path.with_suffix(path.suffix + '.new')
    tmp.write_bytes(data)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def norm_xml(elem):
    return (
        elem.tag,
        tuple(sorted(elem.attrib.items())),
        (elem.text or '').strip(),
        tuple(norm_xml(c) for c in elem),
    )


def walk_tree_files(root: Path):
    """Return sorted dict of relpath -> Path for all files (excluding __pycache__/*.pyc)."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != '__pycache__')
        dp = Path(dirpath)
        for fn in sorted(filenames):
            if fn.endswith('.pyc'):
                continue
            p = dp / fn
            rel = str(p.relative_to(root))
            out[rel] = p
    return out


def build():
    # 1. Verify frozen F0L, F3a, and F3b manifests
    f0l_dst = OUT / 'c/native_F0L_scope2.json'
    f0l_sha = copy_verified(R35 / 'c/native_F0L_scope2.json', f0l_dst)
    if not f0l_sha.startswith('34d54e81'):
        raise RuntimeError(f'Frozen F0L manifest prefix mismatch: {f0l_sha}')
    f0l = read(f0l_dst)

    f3a_path = OUT / 'c/native_F3a_scope2.json'
    f3b_path = OUT / 'c/native_F3b_scope2.json'
    if not f3a_path.is_file():
        raise RuntimeError(f'Missing F3a manifest: {f3a_path}')
    if not f3b_path.is_file():
        raise RuntimeError(f'Missing F3b manifest: {f3b_path}')
    f3a_sha = sha(f3a_path)
    f3b_sha = sha(f3b_path)
    f3a = read(f3a_path)
    f3b = read(f3b_path)

    if f3a.get('p2_occupied_metric_qp') is not True:
        raise RuntimeError('F3a manifest missing p2_occupied_metric_qp=True')
    if not (f3b.get('f3b_guidance') is True or f3b.get('f3b_guidance_layer') is True):
        raise RuntimeError('F3b manifest missing f3b_guidance / f3b_guidance_layer=True')

    source_tree = Path(f0l['source_tree'])
    expected_avx = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree'
    if source_tree != expected_avx:
        raise RuntimeError(f'Unexpected frozen F0L source_tree: {source_tree}')

    f3a_tree = Path(f3a['source_tree'])
    f3b_tree = Path(f3b['source_tree'])
    if f3a_tree != TMP / 'F3a/tree' or not f3a_tree.is_dir():
        raise RuntimeError(f'Unexpected or missing F3a tree: {f3a_tree}')
    if f3b_tree != TMP / 'F3b/tree' or not f3b_tree.is_dir():
        raise RuntimeError(f'Unexpected or missing F3b tree: {f3b_tree}')

    # 2. Verify all 26 binaries on disk (2 == F3a rebuilt, 24 == F0L frozen)
    f0l_bins = f0l['binaries']
    f3a_bins = f3a['binaries']
    f3b_bins = f3b['binaries']
    if len(f0l_bins) != 26 or len(f3a_bins) != 26 or len(f3b_bins) != 26:
        raise RuntimeError(f'Unexpected binary counts: F0L={len(f0l_bins)} F3a={len(f3a_bins)} F3b={len(f3b_bins)}')

    f3ab_bins = {}
    binary_checks = []
    f3a_rebuilt_dir = TMP / 'F3a/native'
    for rel_bin in sorted(f0l_bins.keys()):
        f0l_entry = f0l_bins[rel_bin]
        f3a_entry = f3a_bins[rel_bin]
        f3b_entry = f3b_bins[rel_bin]
        f0l_bin_sha = sha(Path(f0l_entry['file']))
        if f0l_bin_sha != f0l_entry['sha256']:
            raise RuntimeError(f'Frozen F0L binary mismatch on disk: {rel_bin}')
        if f3b_entry['sha256'] != f0l_bin_sha:
            raise RuntimeError(f'F3b binary does not match F0L: {rel_bin}')

        if rel_bin in F3A_REBUILT_BIN_KEYS:
            f3a_bin_path = Path(f3a_entry['file'])
            if f3a_bin_path.parent.resolve() != f3a_rebuilt_dir.resolve():
                raise RuntimeError(f'F3a rebuilt binary not in {f3a_rebuilt_dir}: {f3a_bin_path}')
            actual_sha = sha(f3a_bin_path)
            if actual_sha != f3a_entry['sha256']:
                raise RuntimeError(f'F3a rebuilt binary SHA mismatch on disk: {rel_bin}')
            if actual_sha == f0l_bin_sha:
                raise RuntimeError(f'Expected F3a rebuilt binary to differ from F0L: {rel_bin}')
            f3ab_bins[rel_bin] = dict(file=str(f3a_bin_path), sha256=actual_sha)
            binary_checks.append(
                dict(
                    binary=rel_bin,
                    file=str(f3a_bin_path),
                    sha256=actual_sha,
                    f0l_sha256=f0l_bin_sha,
                    f3a_sha256=f3a_entry['sha256'],
                    matches_F3a=True,
                    byte_identical_to_F0L=False,
                    origin='F3a_rebuilt',
                )
            )
        else:
            actual_sha = sha(Path(f3a_entry['file']))
            if actual_sha != f0l_bin_sha or f3a_entry['sha256'] != f0l_bin_sha:
                raise RuntimeError(f'Non-rebuilt binary differs from F0L: {rel_bin}')
            f3ab_bins[rel_bin] = dict(file=f0l_entry['file'], sha256=f0l_bin_sha)
            binary_checks.append(
                dict(
                    binary=rel_bin,
                    file=f0l_entry['file'],
                    sha256=f0l_bin_sha,
                    f0l_sha256=f0l_bin_sha,
                    f3a_sha256=f3a_entry['sha256'],
                    matches_F3a=True,
                    byte_identical_to_F0L=True,
                    origin='F0L_frozen',
                )
            )

    rebuilt_bins = sorted(b['binary'] for b in binary_checks if not b['byte_identical_to_F0L'])
    identical_bins = sorted(b['binary'] for b in binary_checks if b['byte_identical_to_F0L'])
    if rebuilt_bins != sorted(F3A_REBUILT_BIN_KEYS) or len(identical_bins) != 24:
        raise RuntimeError(f'Binary verification failed: rebuilt={rebuilt_bins}, identical={len(identical_bins)}')

    # 3. Build .runtime_tmp/viscdf_round37/F3ab/tree by symlink-cloning F3a/tree
    #    (copy-on-write for F3a's 4 C++ files + F3b's 2 files; never mutates AVX_final, F3a, or F3b).
    target_root = TMP / 'F3ab'
    target_tree = target_root / 'tree'
    native_dir = target_root / 'native'
    if target_tree.exists():
        shutil.rmtree(target_tree)
    target_root.mkdir(parents=True, exist_ok=True)
    native_dir.mkdir(parents=True, exist_ok=True)

    shutil.copytree(
        f3a_tree,
        target_tree,
        symlinks=True,
        copy_function=lambda a, b: os.symlink(Path(a).resolve(), b),
    )

    # Unlink scripts/__pycache__ if symlinked so Python never writes bytecode into AVX_final/F3a
    pycache_dir = target_tree / 'src/egocentric_arm_planner/scripts/__pycache__'
    if pycache_dir.is_symlink():
        pycache_dir.unlink()
    elif pycache_dir.is_dir():
        shutil.rmtree(pycache_dir)

    # Materialize F3a's 4 modified C++ sources as regular files and cross-check vs F3a/tree & repo
    for rel, repo_src in F3A_MODIFIED_SOURCES.items():
        f3a_file = f3a_tree / rel
        if sha(f3a_file) != sha(repo_src):
            raise RuntimeError(f'F3a tree source drift vs repo copy: {rel}')
        if sha(f3a_file) != f3a['changed_sources'][rel]:
            raise RuntimeError(f'F3a tree source drift vs F3a manifest: {rel}')
        replace_bytes(target_tree / rel, f3a_file.read_bytes(), mode=0o644)

    # Install F3b's f3b_rrt_bridge_node.py (0755) and cross-check vs F3b/tree & repo
    bridge_repo = CODE / 'f3b_rrt_bridge_node.py'
    bridge_f3b = f3b_tree / BRIDGE_REL
    if sha(bridge_f3b) != sha(bridge_repo) or sha(bridge_f3b) != f3b['changed_sources'][BRIDGE_REL]:
        raise RuntimeError('F3b bridge script drift between F3b tree, repo, and F3b manifest')
    bridge_target = target_tree / BRIDGE_REL
    replace_bytes(bridge_target, bridge_f3b.read_bytes(), mode=0o755)

    # Apply F3b's phase1_planner.launch patch and verify byte-equality with F3b/tree
    launch_f0l = source_tree / LAUNCH_REL
    launch_before = launch_f0l.read_text(encoding='utf-8')
    if launch_before.count(REMAP_ANCHOR) != 1 or launch_before.count(LAUNCH_END_ANCHOR) != 1:
        raise RuntimeError('Unexpected phase1_planner.launch structure in F0L')
    launch_after = launch_before.replace(REMAP_ANCHOR, REMAP_ANCHOR + REMAP_ADD, 1)
    launch_after = launch_after.replace(LAUNCH_END_ANCHOR, BRIDGE_NODE_XML, 1)
    launch_target = target_tree / LAUNCH_REL
    replace_bytes(launch_target, launch_after.encode('utf-8'), mode=0o644)
    if sha(launch_target) != sha(f3b_tree / LAUNCH_REL) or sha(launch_target) != f3b['changed_sources'][LAUNCH_REL]:
        raise RuntimeError('F3ab phase1_planner.launch does not byte-match F3b')

    # Verify XML parses cleanly, gating is strict, no_leak.planning() matches, and disabled == F0L
    parsed = ET.fromstring(launch_after)
    f3b_nodes = [n for n in parsed.iter('node') if n.get('name') == 'receding_horizon_f3b_rrt_bridge']
    if len(f3b_nodes) != 1:
        raise RuntimeError(f'Expected 1 receding_horizon_f3b_rrt_bridge node in launch, got {len(f3b_nodes)}')
    f3b_node_xml = f3b_nodes[0]
    gate = '$(optenv CARE_F3B_GUIDANCE_ENABLED false)'
    if f3b_node_xml.get('if') != gate or f3b_node_xml.get('type') != 'f3b_rrt_bridge_node.py':
        raise RuntimeError('Unexpected F3b launch node gating or script type in F3ab')
    from no_leak import planning as no_leak_planning
    if not no_leak_planning(f3b_node_xml.get('name', '') + ' ' + f3b_node_xml.get('type', '')):
        raise RuntimeError('receding_horizon_f3b_rrt_bridge NOT matched by no_leak.planning()!')

    # Strip elements gated by CARE_F3B_GUIDANCE_ENABLED -> must structurally equal F0L launch XML
    stripped = ET.fromstring(launch_after)
    gated_count = 0
    for parent in stripped.iter():
        for child in list(parent):
            if child.get('if') == gate:
                parent.remove(child)
                gated_count += 1
    if gated_count != 2:
        raise RuntimeError(f'Expected exactly 2 CARE_F3B_GUIDANCE_ENABLED XML elements, got {gated_count}')
    if norm_xml(stripped) != norm_xml(ET.fromstring(launch_before)):
        raise RuntimeError('F3ab launch XML with CARE_F3B_GUIDANCE_ENABLED=false differs from F0L!')

    # 4. Symlink F3a's 2 rebuilt binaries into F3ab/native/ (required by round25_windows.py)
    for rel_bin in F3A_REBUILT_BIN_KEYS:
        src_bin = Path(f3ab_bins[rel_bin]['file'])
        dst_link = native_dir / src_bin.name
        if dst_link.is_symlink() or dst_link.exists():
            dst_link.unlink()
        dst_link.symlink_to(src_bin)
        if sha(dst_link) != f3ab_bins[rel_bin]['sha256']:
            raise RuntimeError(f'F3ab/native symlink SHA mismatch: {dst_link}')

    # 5. Full recursive tree diff audit vs F0L (AVX_final/tree)
    f0l_files = walk_tree_files(source_tree)
    f3ab_files = walk_tree_files(target_tree)
    all_rels = sorted(set(f0l_files.keys()) | set(f3ab_files.keys()))
    diff_rels = []
    for rel in all_rels:
        p0 = f0l_files.get(rel)
        p1 = f3ab_files.get(rel)
        if p0 is None or p1 is None:
            diff_rels.append(rel)
            continue
        if p0.resolve() == p1.resolve():
            continue
        if sha(p0) != sha(p1):
            diff_rels.append(rel)

    if diff_rels != ALL_ALLOWED_DIFFS:
        extra = sorted(set(diff_rels) - set(ALL_ALLOWED_DIFFS))
        missing = sorted(set(ALL_ALLOWED_DIFFS) - set(diff_rels))
        raise RuntimeError(f'F3ab tree diff mismatch vs F0L! extra={extra}, missing={missing}')

    # Also verify every f0l changed_source outside whitelist matches f0l manifest SHA
    for rel, expected_sha in f0l['changed_sources'].items():
        if rel not in ALL_ALLOWED_DIFFS:
            if sha(target_tree / rel) != expected_sha:
                raise RuntimeError(f'Unapproved source change outside F3ab scope: {rel}')

    # Verify all protected zero-diff files (final check, VBC, safety, VisCDF, controller, planner.hpp)
    protected_checks = {}
    for rel in PROTECTED_ZERO_DIFF_PATHS:
        s_orig = sha(source_tree / rel)
        s_new = sha(target_tree / rel)
        if s_orig != s_new:
            raise RuntimeError(f'Protected zero-diff file changed in F3ab: {rel}')
        protected_checks[rel] = dict(sha256=s_new, identical_to_F0L=True)

    # 6. Register STUDY/viscdf_round37/c/native_F3ab_scope2.json
    updated_sources = dict(f0l['changed_sources'])
    for rel in ALL_ALLOWED_DIFFS:
        updated_sources[rel] = sha(target_tree / rel)

    f3ab_manifest = dict(
        f0l,
        source_tree=str(target_tree),
        changed_sources=updated_sources,
        binaries=f3ab_bins,
        c1_source_sha256=updated_sources['src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp'],
        mode='F3ab',
        parent_manifest=str(f0l_dst),
        parent_manifest_sha256=f0l_sha,
        parent_f3a_manifest=str(f3a_path),
        parent_f3a_manifest_sha256=f3a_sha,
        parent_f3b_manifest=str(f3b_path),
        parent_f3b_manifest_sha256=f3b_sha,
        p2_occupied_metric_qp=True,
        p2_occupied_metric_qp_env=dict(CARE_P2_OCCUPIED_METRIC_QP='true'),
        f3a_revision=f3a['f3a_revision'],
        f3b_guidance=True,
        f3b_guidance_layer=True,
        f3b_guidance_env_gate='CARE_F3B_GUIDANCE_ENABLED',
        f3b_bridge_node_name=f3b['f3b_bridge_node_name'],
        f3b_bridge_script=BRIDGE_REL,
        f3b_bridge_sha256=sha(bridge_target),
        f3b_planner_spec=f3b['f3b_planner_spec'],
        f3b_triggers=list(f3b['f3b_triggers']),
        round37_stack='F3ab_p2_occupied_metric_qp_plus_f3b_online_optimistic_rrt_guidance',
        ablation_switches=(
            'F0L + CARE_P2_OCCUPIED_METRIC_QP=true (optimizer OCCUPIED metric constraint & LOCAL band only) '
            '+ CARE_F3B_GUIDANCE_ENABLED=true (online optimistic RRT-Connect guidance bridge)'
        ),
    )
    out_manifest = OUT / 'c/native_F3ab_scope2.json'
    save(out_manifest, f3ab_manifest)
    manifest_sha = sha(out_manifest)

    # 7. Write comprehensive diff audit STUDY/viscdf_round37/DA/F3ab.json
    source_diffs = []
    for rel in ALL_ALLOWED_DIFFS:
        old_p = source_tree / rel
        new_p = target_tree / rel
        origin = 'F3a' if rel in F3A_MODIFIED_SOURCES else 'F3b'
        parent_p = (f3a_tree / rel) if origin == 'F3a' else (f3b_tree / rel)
        before = old_p.read_text(encoding='utf-8') if old_p.is_file() else ''
        after = new_p.read_text(encoding='utf-8')
        diff_txt = ''.join(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                after.splitlines(keepends=True),
                fromfile=f'F0L/{rel}' if old_p.is_file() else '/dev/null',
                tofile=f'F3ab/{rel}',
            )
        )
        added = sum(1 for ln in diff_txt.splitlines() if ln.startswith('+') and not ln.startswith('+++'))
        removed = sum(1 for ln in diff_txt.splitlines() if ln.startswith('-') and not ln.startswith('---'))
        source_diffs.append(
            dict(
                path=rel,
                origin=origin,
                existed_in_F0L=old_p.is_file(),
                f0l_sha256=sha(old_p) if old_p.is_file() else None,
                parent_component_sha256=sha(parent_p),
                f3ab_sha256=sha(new_p),
                matches_parent_component=(sha(new_p) == sha(parent_p)),
                lines_added=added,
                lines_removed=removed,
                diff=diff_txt,
            )
        )

    audit_doc = dict(
        round=37,
        component='F3ab',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        parent_F0L_manifest=str(f0l_dst),
        parent_F0L_manifest_sha256=f0l_sha,
        parent_F3a_manifest=str(f3a_path),
        parent_F3a_manifest_sha256=f3a_sha,
        parent_F3b_manifest=str(f3b_path),
        parent_F3b_manifest_sha256=f3b_sha,
        candidate_manifest=str(out_manifest),
        candidate_manifest_sha256=manifest_sha,
        source_tree=str(target_tree),
        feature_gate_envs=['CARE_P2_OCCUPIED_METRIC_QP', 'CARE_F3B_GUIDANCE_ENABLED'],
        source_diff_count=len(source_diffs),
        f3a_source_diff_count=len(F3A_MODIFIED_SOURCES),
        f3b_source_diff_count=len(F3B_MODIFIED_FILES),
        modified_source_files=ALL_ALLOWED_DIFFS,
        full_tree_diff_files_vs_F0L=diff_rels,
        full_tree_files_scanned=len(all_rels),
        frozen_changes_outside_scope=0,
        protected_zero_diff_verification=protected_checks,
        final_check_zero_diffs=True,
        vbc_zero_diffs=True,
        safety_contract_zero_diffs=True,
        viscdf_zero_diffs=True,
        controller_zero_diffs=True,
        no_leak_planning_matched=True,
        f0l_untouched_when_disabled=True,
        binary_summary=dict(
            total_binaries=26,
            byte_identical_to_F0L_count=len(identical_bins),
            matching_F3a_rebuilt_count=len(rebuilt_bins),
            all_26_binaries_verified=True,
            rebuilt_binaries={
                k: dict(
                    f0l_sha256=f0l_bins[k]['sha256'],
                    f3a_sha256=f3a_bins[k]['sha256'],
                    f3ab_sha256=f3ab_bins[k]['sha256'],
                    matches_F3a=(f3ab_bins[k]['sha256'] == f3a_bins[k]['sha256']),
                    file=f3ab_bins[k]['file'],
                    size_bytes=Path(f3ab_bins[k]['file']).stat().st_size,
                )
                for k in F3A_REBUILT_BIN_KEYS
            },
            byte_identical_binaries=identical_bins,
            binaries=binary_checks,
        ),
        source_diffs=source_diffs,
    )
    audit_path = OUT / 'DA/F3ab.json'
    save(audit_path, audit_doc)

    print('R37_F3AB_MANIFEST_SHA', manifest_sha, flush=True)
    print('R37_F3AB_AUDIT_SHA', sha(audit_path), flush=True)
    print('R37_F3AB_SOURCE_DIFFS', len(source_diffs), 'OUT_OF_SCOPE', 0, 'SCANNED', len(all_rels), flush=True)
    print('R37_F3AB_BINARIES', f'rebuilt_eq_F3a={len(rebuilt_bins)}/26', f'identical_eq_F0L={len(identical_bins)}/26', flush=True)


if __name__ == '__main__':
    build()
