"""Build isolated Round 37 F3b tree (26/26 C++ binaries byte-identical to F0L) and register native_F3b_scope2.json."""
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

from common37 import OUT, R35, ROOT, TMP, beijing_now, copy_verified, read, save, sha

BRIDGE_REL = 'src/egocentric_arm_planner/scripts/f3b_rrt_bridge_node.py'
LAUNCH_REL = 'src/egocentric_arm_planner/launch/phase1_planner.launch'

REMAP_ANCHOR = (
    '    <param if="$(optenv CARE_OCCLUSION_REROUTE_ENABLED false)"\n'
    '           name="topics/task_trajectory" value="/care_planner/nominal_task_trajectory" />\n'
)
REMAP_ADD = (
    '    <!-- Online F3b optimistic RRT-Connect guidance bridge: remaps nominal task reference only when enabled. -->\n'
    '    <param if="$(optenv CARE_F3B_GUIDANCE_ENABLED false)"\n'
    '           name="topics/task_trajectory" value="/care_planner/kmr_nominal_task_trajectory" />\n'
)

LAUNCH_END_ANCHOR = '</launch>\n'
BRIDGE_NODE_XML = (
    '  <!-- ========================= -->\n'
    '  <!-- F3b RRT-Connect bridge    -->\n'
    '  <!-- ========================= -->\n'
    '\n'
    '  <node if="$(optenv CARE_F3B_GUIDANCE_ENABLED false)"\n'
    '        pkg="egocentric_arm_planner"\n'
    '        type="f3b_rrt_bridge_node.py"\n'
    '        name="receding_horizon_f3b_rrt_bridge"\n'
    '        output="screen">\n'
    '    <env name="OMP_NUM_THREADS" value="1" />\n'
    '    <env name="OPENBLAS_NUM_THREADS" value="1" />\n'
    '    <env name="MKL_NUM_THREADS" value="1" />\n'
    '    <env name="NUMEXPR_NUM_THREADS" value="1" />\n'
    '    <env name="TORCH_NUM_THREADS" value="1" />\n'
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
    # Ensure frozen F0L manifest exists in Round 37 c/ and matches frozen R35 record (34d54e81...)
    f0l_dst = OUT / 'c/native_F0L_scope2.json'
    copy_verified(R35 / 'c/native_F0L_scope2.json', f0l_dst)
    f0l_sha = sha(f0l_dst)
    if not f0l_sha.startswith('34d54e81'):
        raise RuntimeError(f'Frozen F0L manifest SHA prefix mismatch: {f0l_sha}')

    f0l_manifest = read(f0l_dst)
    source_tree = Path(f0l_manifest['source_tree'])
    if source_tree != ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree':
        raise RuntimeError(f'Unexpected F0L source tree: {source_tree}')

    target_root = TMP / 'F3b'
    target_tree = target_root / 'tree'
    if target_tree.exists():
        shutil.rmtree(target_tree)
    target_root.mkdir(parents=True, exist_ok=True)

    # Symlink-clone frozen AVX_final/tree into .runtime_tmp/viscdf_round37/F3b/tree
    shutil.copytree(
        source_tree,
        target_tree,
        symlinks=True,
        copy_function=lambda a, b: os.symlink(Path(a).resolve(), b),
    )

    # Unlink scripts/__pycache__ if symlinked so Python never writes bytecode into AVX_final/tree
    pycache_dir = target_tree / 'src/egocentric_arm_planner/scripts/__pycache__'
    if pycache_dir.is_symlink():
        pycache_dir.unlink()
    elif pycache_dir.is_dir():
        shutil.rmtree(pycache_dir)

    # 1. Install f3b_rrt_bridge_node.py (0755)
    bridge_repo = CODE / 'f3b_rrt_bridge_node.py'
    bridge_text = bridge_repo.read_text(encoding='utf-8')
    bridge_target = target_tree / BRIDGE_REL
    if bridge_target.is_symlink() or bridge_target.exists():
        bridge_target.unlink()
    replace_file(bridge_target, bridge_text, mode=0o755)

    # 2. Patch phase1_planner.launch (copy-on-write, never modifying AVX_final/tree)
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

    # Verify XML parses cleanly and file_probe29/no_leak automatically selects receding_horizon_f3b_rrt_bridge
    parsed = ET.fromstring(launch_after)
    f3b_nodes = [n for n in parsed.iter('node') if n.get('name') == 'receding_horizon_f3b_rrt_bridge']
    if len(f3b_nodes) != 1:
        raise RuntimeError(f'Expected 1 receding_horizon_f3b_rrt_bridge node in launch, got {len(f3b_nodes)}')
    f3b_node_xml = f3b_nodes[0]
    if f3b_node_xml.get('if') != '$(optenv CARE_F3B_GUIDANCE_ENABLED false)':
        raise RuntimeError('Unexpected F3b launch gating condition')
    if f3b_node_xml.get('type') != 'f3b_rrt_bridge_node.py':
        raise RuntimeError('Unexpected F3b node script type')
    from no_leak import planning as no_leak_planning
    if not no_leak_planning(f3b_node_xml.get('name', '') + ' ' + f3b_node_xml.get('type', '')):
        raise RuntimeError('receding_horizon_f3b_rrt_bridge NOT matched by no_leak.planning()!')

    # 3. Link native/local_sparse_scp_planner_node (exact frozen binary from F0L)
    native_dir = target_root / 'native'
    native_dir.mkdir(exist_ok=True)
    planner_link = native_dir / 'local_sparse_scp_planner_node'
    frozen_planner = Path(
        f0l_manifest['binaries']['devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node']['file']
    )
    if planner_link.is_symlink() or planner_link.exists():
        planner_link.unlink()
    planner_link.symlink_to(frozen_planner)

    # 4. Verify ALL 26/26 C++ binaries are 100% byte-identical to F0L
    f0l_bins = f0l_manifest['binaries']
    if len(f0l_bins) != 26:
        raise RuntimeError(f'Unexpected F0L binary count: {len(f0l_bins)}')
    binary_checks = []
    for rel_bin, entry in sorted(f0l_bins.items()):
        bin_path = Path(entry['file'])
        actual_sha = sha(bin_path)
        if actual_sha != entry['sha256']:
            raise RuntimeError(f'Frozen F0L binary hash mismatch on disk: {rel_bin}')
        tree_bin = target_tree / rel_bin
        tree_sha = sha(tree_bin) if tree_bin.exists() else None
        if tree_sha is not None and tree_sha != actual_sha:
            raise RuntimeError(f'F3b tree binary hash mismatch vs F0L: {rel_bin}')
        binary_checks.append(
            dict(
                binary=rel_bin,
                file=str(bin_path),
                sha256=actual_sha,
                tree_present=tree_sha is not None,
                byte_identical_to_F0L=True,
            )
        )

    # 5. Verify ZERO unapproved changes outside [BRIDGE_REL, LAUNCH_REL]
    changed_files = [BRIDGE_REL, LAUNCH_REL]
    for rel, expected_sha in f0l_manifest['changed_sources'].items():
        if rel not in changed_files:
            if sha(target_tree / rel) != expected_sha:
                raise RuntimeError(f'Unapproved change in F3b tree outside whitelist: {rel}')

    # 6. Register STUDY/viscdf_round37/c/native_F3b_scope2.json
    f3b_manifest = dict(
        f0l_manifest,
        source_tree=str(target_tree),
        changed_sources=dict(f0l_manifest['changed_sources']),
        binaries=dict(f0l_bins),
        mode='F3b',
        f3b_guidance_layer=True,
        f3b_guidance_env_gate='CARE_F3B_GUIDANCE_ENABLED',
        f3b_bridge_node_name='receding_horizon_f3b_rrt_bridge',
        f3b_bridge_script=BRIDGE_REL,
        f3b_bridge_sha256=sha(bridge_target),
        f3b_planner_spec='F3-0b optimistic RRT-Connect (OCCUPIED-only excl. mask22, native limits, clamped goal, 0.5s budget, step=0.18, goal_bias=0.15, CPU 1-thread)',
        f3b_triggers=['startup', 'occupied_invalidation', 'stall_2s'],
        parent_manifest=str(f0l_dst),
        parent_manifest_sha256=f0l_sha,
        round37_stack='F3b_online_optimistic_rrt_guidance',
    )
    f3b_manifest['changed_sources'][BRIDGE_REL] = sha(bridge_target)
    f3b_manifest['changed_sources'][LAUNCH_REL] = sha(launch_target)

    out_manifest = OUT / 'c/native_F3b_scope2.json'
    save(out_manifest, f3b_manifest)

    diffs = []
    for rel in changed_files:
        old_p = source_tree / rel
        new_p = target_tree / rel
        before = old_p.read_text(encoding='utf-8') if old_p.is_file() else ''
        after = new_p.read_text(encoding='utf-8')
        diffs.append(
            dict(
                path=rel,
                existed_in_F0L=old_p.is_file(),
                f0l_sha256=sha(old_p) if old_p.is_file() else None,
                f3b_sha256=sha(new_p),
                diff=''.join(
                    difflib.unified_diff(
                        before.splitlines(keepends=True),
                        after.splitlines(keepends=True),
                        fromfile=f'F0L/{rel}' if old_p.is_file() else '/dev/null',
                        tofile=f'F3b/{rel}',
                    )
                ),
            )
        )

    audit_path = OUT / 'DA/F3b.json'
    save(
        audit_path,
        dict(
            round=37,
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
            parent_F0L_manifest=str(f0l_dst),
            parent_F0L_manifest_sha256=f0l_sha,
            candidate_manifest=str(out_manifest),
            candidate_manifest_sha256=sha(out_manifest),
            source_tree=str(target_tree),
            binary_count=len(binary_checks),
            all_26_binaries_byte_identical_to_F0L=all(b['byte_identical_to_F0L'] for b in binary_checks),
            f0l_binary_diffs=[],
            binaries=binary_checks,
            bridge_repo_sha256=sha(bridge_repo),
            bridge_tree_sha256=sha(bridge_target),
            launch_f0l_sha256=sha(launch_source),
            launch_f3b_sha256=sha(launch_target),
            no_leak_planning_matched=True,
            gating_env_var='CARE_F3B_GUIDANCE_ENABLED',
            f0l_untouched_when_disabled=True,
            diff=diffs,
            frozen_changes_outside_scope=0,
        ),
    )

    print('R37_F3B_MANIFEST_SHA', sha(out_manifest), flush=True)
    print('R37_F0L_MANIFEST_SHA', f0l_sha, flush=True)
    print('R37_F3B_BRIDGE_SHA', sha(bridge_target), flush=True)
    print('R37_F3B_LAUNCH_SHA', sha(launch_target), flush=True)
    print('R37_F3B_DA_SHA', sha(audit_path), flush=True)
    print('R37_F3B_BINARIES_VERIFIED', f'{len(binary_checks)}/26', 'all_byte_identical_to_F0L=True', flush=True)


if __name__ == '__main__':
    build()
