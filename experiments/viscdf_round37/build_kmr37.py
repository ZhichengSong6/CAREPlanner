"""Build isolated Round 37 F0L-KMR tree (binary-identical to F0L-KM) and register native_F0L_KMR.json."""
import difflib
import os
import shutil
import time
from pathlib import Path

from common37 import CODE, OUT, R35, R36, ROOT, TMP, copy_verified, read, save, sha

BRIDGE_REL = 'src/egocentric_arm_planner/scripts/kmr_route_bridge_node.py'
LAUNCH_REL = 'src/egocentric_arm_planner/launch/phase1_planner.launch'

REMAP_ANCHOR = (
    '    <param if="$(optenv CARE_OCCLUSION_REROUTE_ENABLED false)"\n'
    '           name="topics/task_trajectory" value="/care_planner/nominal_task_trajectory" />\n'
)
REMAP_ADD = (
    '    <!-- Diagnostic-only KM-R route bridge: remaps nominal task reference only when enabled. -->\n'
    '    <param if="$(optenv CARE_KMR_ROUTE_ENABLED false)"\n'
    '           name="topics/task_trajectory" value="/care_planner/kmr_nominal_task_trajectory" />\n'
)

LAUNCH_END_ANCHOR = '</launch>\n'
BRIDGE_NODE_XML = (
    '  <!-- ========================= -->\n'
    '  <!-- KM-R route bridge node    -->\n'
    '  <!-- ========================= -->\n'
    '\n'
    '  <node if="$(optenv CARE_KMR_ROUTE_ENABLED false)"\n'
    '        pkg="egocentric_arm_planner"\n'
    '        type="kmr_route_bridge_node.py"\n'
    '        name="receding_horizon_kmr_route_bridge"\n'
    '        output="screen">\n'
    '    <rosparam command="load" file="$(arg config_file)" />\n'
    '  </node>\n'
    '\n'
    '</launch>\n'
)


def replace_file(path, text, mode=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.new')
    tmp.write_text(text, encoding='utf-8')
    if mode is None:
        mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def build():
    # Ensure frozen F0L and F0L-KM manifests exist in Round 37 c/ and match frozen R35/R36 records
    f0l_dst = OUT / 'c/native_F0L_scope2.json'
    km_dst = OUT / 'c/native_F0L_KM.json'
    copy_verified(R35 / 'c/native_F0L_scope2.json', f0l_dst)
    copy_verified(R35 / 'c/native_F0L_KM.json', km_dst)

    km_manifest = read(km_dst)
    f0l_manifest = read(f0l_dst)
    source_tree = Path(km_manifest['source_tree'])
    if source_tree != ROOT / '.runtime_tmp/viscdf_round34/KM/tree':
        raise RuntimeError(f'Unexpected KM source tree: {source_tree}')

    target_root = TMP / 'F0L-KMR'
    target_tree = target_root / 'tree'
    if target_tree.exists():
        shutil.rmtree(target_tree)
    target_root.mkdir(parents=True, exist_ok=True)

    # Symlink-clone frozen KM/tree into .runtime_tmp/viscdf_round37/F0L-KMR/tree
    shutil.copytree(
        source_tree,
        target_tree,
        symlinks=True,
        copy_function=lambda a, b: os.symlink(Path(a).resolve(), b),
    )

    # 1. Install Round 37 kmr_route_bridge_node.py (0755)
    bridge_repo = CODE / 'kmr_route_bridge_node.py'
    bridge_text = bridge_repo.read_text(encoding='utf-8')
    bridge_target = target_tree / BRIDGE_REL
    if bridge_target.is_symlink() or bridge_target.exists():
        bridge_target.unlink()
    replace_file(bridge_target, bridge_text, mode=0o755)

    # 2. Patch phase1_planner.launch (copy-on-write, never modifying KM/tree)
    launch_source = source_tree / LAUNCH_REL
    launch_before = launch_source.read_text(encoding='utf-8')
    if launch_before.count(REMAP_ANCHOR) != 1 or launch_before.count(LAUNCH_END_ANCHOR) != 1:
        raise RuntimeError('Unexpected phase1_planner.launch structure')
    launch_after = launch_before.replace(REMAP_ANCHOR, REMAP_ANCHOR + REMAP_ADD, 1)
    launch_after = launch_after.replace(LAUNCH_END_ANCHOR, BRIDGE_NODE_XML, 1)
    launch_target = target_tree / LAUNCH_REL
    if launch_target.is_symlink() or launch_target.exists():
        launch_target.unlink()
    replace_file(launch_target, launch_after, mode=0o644)

    # 3. Link native/local_sparse_scp_planner_node (exact frozen binary from KM)
    native_dir = target_root / 'native'
    native_dir.mkdir(exist_ok=True)
    planner_link = native_dir / 'local_sparse_scp_planner_node'
    frozen_planner = Path(
        km_manifest['binaries']['devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node']['file']
    )
    if planner_link.is_symlink() or planner_link.exists():
        planner_link.unlink()
    planner_link.symlink_to(frozen_planner)

    # 4. Verify ALL 26 binaries are byte-identical to F0L-KM, and 25/26 match F0L
    km_bins = km_manifest['binaries']
    f0l_bins = f0l_manifest['binaries']
    if len(km_bins) != 26 or set(km_bins) != set(f0l_bins):
        raise RuntimeError(f'Unexpected binary count: KM={len(km_bins)} F0L={len(f0l_bins)}')
    for rel_bin, entry in km_bins.items():
        actual_sha = sha(Path(entry['file']))
        if actual_sha != entry['sha256']:
            raise RuntimeError(f'Frozen binary hash mismatch on disk: {rel_bin}')
    f0l_diffs = {k for k in km_bins if km_bins[k]['sha256'] != f0l_bins[k]['sha256']}
    if f0l_diffs != {'devel/lib/care_confidence_map/confidence_map_node'}:
        raise RuntimeError(f'Unexpected binary diff vs F0L: {f0l_diffs}')

    # 5. Verify NO other file in changed_sources differs from KM/tree
    changed_files = [BRIDGE_REL, LAUNCH_REL]
    for rel, expected_sha in km_manifest['changed_sources'].items():
        if rel not in changed_files:
            if sha(target_tree / rel) != expected_sha:
                raise RuntimeError(f'Unapproved change in F0L-KMR tree: {rel}')

    # 6. Register STUDY/viscdf_round37/c/native_F0L_KMR.json
    kmr_manifest = dict(
        km_manifest,
        source_tree=str(target_tree),
        changed_sources=dict(km_manifest['changed_sources']),
        binaries=dict(km_bins),
        mode='F0L',
        known_map_diagnostic=True,
        kmr_route_bridge=True,
        kmr_bridge_fix_revision='r37_fix4_monotonic_nearest_l2_handoff_linf_015',
        parent_manifest=str(km_dst),
        parent_manifest_sha256=sha(km_dst),
    )
    kmr_manifest['changed_sources'][BRIDGE_REL] = sha(bridge_target)
    kmr_manifest['changed_sources'][LAUNCH_REL] = sha(launch_target)

    out_manifest = OUT / 'c/native_F0L_KMR.json'
    save(out_manifest, kmr_manifest)

    r36_bridge = CODE.parent / 'viscdf_round36/kmr_route_bridge_node.py'
    bridge_diff_vs_r36 = ''.join(
        difflib.unified_diff(
            r36_bridge.read_text(encoding='utf-8').splitlines(keepends=True),
            bridge_text.splitlines(keepends=True),
            fromfile='R36/kmr_route_bridge_node.py',
            tofile='R37/kmr_route_bridge_node.py',
        )
    )

    diffs = []
    for rel in changed_files:
        old_p = source_tree / rel
        new_p = target_tree / rel
        before = old_p.read_text(encoding='utf-8') if old_p.is_file() else ''
        after = new_p.read_text(encoding='utf-8')
        diffs.append(
            dict(
                path=rel,
                source_sha256=sha(old_p) if old_p.is_file() else None,
                diagnostic_sha256=sha(new_p),
                diff=''.join(
                    difflib.unified_diff(
                        before.splitlines(keepends=True),
                        after.splitlines(keepends=True),
                        fromfile=f'F0L-KM/{rel}',
                        tofile=f'F0L-KMR-R37/{rel}',
                    )
                ),
            )
        )

    audit_path = OUT / 'DA/F0L_KMR.json'
    save(
        audit_path,
        dict(
            round=37,
            wall_ns=time.time_ns(),
            parent_manifest_sha256=sha(km_dst),
            f0l_manifest_sha256=sha(f0l_dst),
            r36_kmr_manifest_sha256=sha(R36 / 'c/native_F0L_KMR.json'),
            candidate_manifest_sha256=sha(out_manifest),
            binary_count=len(km_bins),
            all_26_binaries_identical_to_F0L_KM=True,
            planner_controller_guard_identical_to_F0L=True,
            f0l_binary_diffs=sorted(f0l_diffs),
            bridge_repo_sha256=sha(bridge_repo),
            bridge_tree_sha256=sha(bridge_target),
            launch_tree_sha256=sha(launch_target),
            bridge_diff_vs_r36=bridge_diff_vs_r36,
            diff=diffs,
            frozen_changes_outside_scope=0,
            diagnostic_only=True,
        ),
    )

    print('R37_F0L_KMR_MANIFEST_SHA', sha(out_manifest), flush=True)
    print('R37_F0L_KM_MANIFEST_SHA', sha(km_dst), flush=True)
    print('R37_F0L_KMR_BRIDGE_SHA', sha(bridge_target), flush=True)
    print('R37_F0L_KMR_LAUNCH_SHA', sha(launch_target), flush=True)
    print('R37_F0L_KMR_BINARIES_VERIFIED', len(km_bins), 'all_match_F0L_KM=True', flush=True)


if __name__ == '__main__':
    build()
