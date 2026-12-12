"""Round 37 P4 Generator Dev-Set Limit Check & P3 30-Window Dev Scene Catalog (DEV SET ONLY)."""
import time
from pathlib import Path

import numpy as np

from common37 import (
    ALL_ORIGINAL_DEV,
    DEVC_VARIANTS,
    HARD_ORIGINAL_DEV,
    JOINT_NAMES,
    NATIVE_LIMITS,
    OUT,
    R34,
    ROOT,
    SIMPLE_DEV,
    STUDY,
    URDF_LIMITS,
    beijing_now,
    read,
    save,
    sha,
)
from devc import BASE, CHECKS, load_scene

TASKS_FILE = (
    ROOT
    / 'experiments/phase_e_static_baseline_20261030/template/fixed/runtime_inputs/'
    / 'phase_e_goal_sampling/phase_e_obstacle_goal_pool_30.json'
)
DEV_GUARD_FILE = STUDY / 'viscdf_round31/P1/search/actual_guard_development.json'


def check_pose_limits(q, limits):
    violations = []
    min_margin = float('inf')
    min_joint = None
    for j, (name, val, (lo, hi)) in enumerate(zip(JOINT_NAMES, q, limits)):
        v = float(val)
        margin = min(v - lo, hi - v)
        if margin < min_margin:
            min_margin = margin
            min_joint = name
        if v < lo or v > hi:
            bound = lo if v < lo else hi
            exceedance = (lo - v) if v < lo else (v - hi)
            violations.append(
                dict(
                    joint_index=j,
                    joint_name=name,
                    value_rad=v,
                    limit_lo_rad=lo,
                    limit_hi_rad=hi,
                    violated_bound_rad=bound,
                    exceedance_rad=float(exceedance),
                )
            )
    return dict(
        within_limits=(len(violations) == 0),
        min_margin_rad=float(min_margin),
        min_margin_joint=min_joint,
        violations=violations,
    )


def load_dev_endpoints():
    """Load q_start and q_goal for all 10 dev scenes strictly from dev-only manifests."""
    checks_doc = read(CHECKS)
    dev_rows = [r for r in checks_doc['rows'] if r['split'] == 'development']
    dev_indices = tuple(sorted(r['index'] for r in dev_rows))
    if dev_indices != ALL_ORIGINAL_DEV:
        raise RuntimeError(f'Unexpected development scene indices: {dev_indices} != {ALL_ORIGINAL_DEV}')
    if len(dev_rows) != 10:
        raise RuntimeError(f'Expected 10 development scenes, found {len(dev_rows)}')
    if 4 not in SIMPLE_DEV:
        raise RuntimeError('Scene 04 must be in SIMPLE_DEV')

    tasks_cases = read(TASKS_FILE)['cases']
    ag_rows = {r['index']: r for r in read(DEV_GUARD_FILE)['rows']}
    if tuple(sorted(ag_rows)) != ALL_ORIGINAL_DEV:
        raise RuntimeError('actual_guard_development.json does not match the 10 dev scenes')

    out = {}
    for r in sorted(dev_rows, key=lambda x: x['index']):
        idx = r['index']
        case_str = r['case']
        case_int = int(case_str)
        desc, _ = load_scene(idx)  # verifies split=='development' and world_sha256

        # Cross-verify witness endpoints from actual_guard_development.json against task pool
        rec = next(x for x in ag_rows[idx]['records'] if x['qualified'])
        data = rec['result']
        witness_path = Path(data.get('path_file', Path(rec['file']).with_suffix('.npz')))
        with np.load(witness_path) as npz:
            q_witness = np.asarray(npz['q'], dtype=float)
        task_case = tasks_cases[case_int]
        q_start_task = np.asarray(task_case['initial_q'], dtype=float)
        q_goal_task = np.asarray(task_case['terminal_best_q'], dtype=float)

        start_diff = float(np.max(np.abs(q_witness[0] - q_start_task)))
        goal_diff = float(np.max(np.abs(q_witness[-1] - q_goal_task)))
        if start_diff > 1e-12 or goal_diff > 1e-12:
            raise RuntimeError(
                f'Dev scene {idx:02d} witness vs task pool mismatch: start_diff={start_diff}, goal_diff={goal_diff}'
            )

        out[idx] = dict(
            layout=idx,
            name=f'{idx:02d}',
            group='hard_original' if idx in HARD_ORIGINAL_DEV else 'simple_dev',
            source_scene=idx,
            case=case_str,
            case_id=task_case['case_id'],
            category=desc['category'],
            intended_band=None,
            actual_band=None,
            world=str(BASE / f'{idx:02d}' / 'scene.world'),
            world_sha256=desc['world_sha256'],
            obstacles=desc['obstacles'],
            q_start=[float(v) for v in q_start_task],
            q_goal=[float(v) for v in q_goal_task],
            witness_file=str(witness_path),
            witness_sha256=sha(witness_path),
            witness_knots=int(len(q_witness)),
        )
    return out


def load_devc_variants(orig_dev):
    out = {}
    for fam in HARD_ORIGINAL_DEV:
        src = orig_dev[fam]
        for b in (1, 2, 3, 4):
            target = f'B{b}'
            meta_path = R34 / 'DEVC' / f'{fam:02d}_{target}.json'
            meta = read(meta_path)
            world_path = Path(meta['world'])
            if sha(world_path) != meta['world_sha256']:
                raise RuntimeError(f'DEVC world SHA mismatch: {world_path}')
            if not meta.get('endpoints_unchanged'):
                raise RuntimeError(f'DEVC variant endpoints changed: {meta_path}')
            if meta['source_scene'] != fam or meta['case'] != src['case']:
                raise RuntimeError(f'DEVC variant metadata mismatch: {meta_path}')
            layout_id = 1000 + fam * 10 + b
            out[layout_id] = dict(
                layout=layout_id,
                name=f'{fam:02d}-{target}',
                group='dev_c_variant',
                source_scene=fam,
                case=meta['case'],
                case_id=src['case_id'],
                category=meta['source_category'],
                intended_band=target,
                actual_band=meta['actual_band'],
                world=str(world_path),
                world_sha256=meta['world_sha256'],
                obstacles=meta['boxes'],
                q_start=list(src['q_start']),
                q_goal=list(src['q_goal']),
                devc_record=str(meta_path),
                devc_record_sha256=sha(meta_path),
            )
    if tuple(sorted(out)) != DEVC_VARIANTS:
        raise RuntimeError(f'DEVC variant set mismatch: {sorted(out)}')
    return out


def run():
    orig_dev = load_dev_endpoints()
    variants = load_devc_variants(orig_dev)

    # Ordered list of all 26 unique dev layouts
    ordered_layouts = (
        [orig_dev[i] for i in HARD_ORIGINAL_DEV]
        + [variants[i] for i in DEVC_VARIANTS]
        + [orig_dev[i] for i in SIMPLE_DEV]
    )

    audit_rows = []
    exceeding_layouts = []
    group_counts = {}
    for item in ordered_layouts:
        grp = item['group']
        group_counts.setdefault(grp, dict(total=0, q_start_exceeds=0, q_goal_exceeds=0, urdf_exceeds=0))
        start_native = check_pose_limits(item['q_start'], NATIVE_LIMITS)
        goal_native = check_pose_limits(item['q_goal'], NATIVE_LIMITS)
        start_urdf = check_pose_limits(item['q_start'], URDF_LIMITS)
        goal_urdf = check_pose_limits(item['q_goal'], URDF_LIMITS)

        group_counts[grp]['total'] += 1
        if not start_native['within_limits']:
            group_counts[grp]['q_start_exceeds'] += 1
        if not goal_native['within_limits']:
            group_counts[grp]['q_goal_exceeds'] += 1
        if not start_urdf['within_limits'] or not goal_urdf['within_limits']:
            group_counts[grp]['urdf_exceeds'] += 1

        row = dict(
            layout=item['layout'],
            name=item['name'],
            group=grp,
            source_scene=item['source_scene'],
            case=item['case'],
            case_id=item['case_id'],
            category=item['category'],
            intended_band=item['intended_band'],
            actual_band=item['actual_band'],
            world=item['world'],
            world_sha256=item['world_sha256'],
            q_start=item['q_start'],
            q_goal=item['q_goal'],
            q_start_native_check=start_native,
            q_goal_native_check=goal_native,
            q_start_urdf_check=start_urdf,
            q_goal_urdf_check=goal_urdf,
            exceeds_native_limits=(not start_native['within_limits']) or (not goal_native['within_limits']),
        )
        audit_rows.append(row)
        if row['exceeds_native_limits']:
            exceeding_layouts.append(
                dict(
                    layout=item['layout'],
                    name=item['name'],
                    group=grp,
                    case=item['case'],
                    q_start_violations=start_native['violations'],
                    q_goal_violations=goal_native['violations'],
                )
            )

    p4_report = dict(
        round=37,
        task='P4_generator_dev_set_limit_check',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        development_only=True,
        no_test_scenes_accessed=True,
        test_scenes_sealed_count=29,
        joint_names=list(JOINT_NAMES),
        native_execution_limits=[list(b) for b in NATIVE_LIMITS],
        urdf_limits=[list(b) for b in URDF_LIMITS],
        native_margin_rad=0.01,
        sources=dict(
            gen_checks=str(CHECKS),
            gen_checks_sha256=sha(CHECKS),
            dev_guard=str(DEV_GUARD_FILE),
            dev_guard_sha256=sha(DEV_GUARD_FILE),
            task_pool=str(TASKS_FILE),
            task_pool_sha256=sha(TASKS_FILE),
        ),
        dev_scene_breakdown=dict(
            total_original_dev_scenes=10,
            hard_original_dev=list(HARD_ORIGINAL_DEV),
            simple_dev=list(SIMPLE_DEV),
            scene_04_in_simple_dev=(4 in SIMPLE_DEV),
            dev_c_variants=list(DEVC_VARIANTS),
            total_unique_dev_layouts=len(audit_rows),
        ),
        summary=dict(
            total_layouts_checked=len(audit_rows),
            q_start_exceeds_native_count=sum(not r['q_start_native_check']['within_limits'] for r in audit_rows),
            q_goal_exceeds_native_count=sum(not r['q_goal_native_check']['within_limits'] for r in audit_rows),
            urdf_exceeds_count=sum(
                (not r['q_start_urdf_check']['within_limits']) or (not r['q_goal_urdf_check']['within_limits'])
                for r in audit_rows
            ),
            by_group=group_counts,
            exceeding_cases=sorted({e['case'] for e in exceeding_layouts}),
        ),
        exceeding_layouts=exceeding_layouts,
        layouts=audit_rows,
        program_sha256=sha(Path(__file__)),
    )
    p4_path = OUT / 'P4/dev_goal_limits.json'
    save(p4_path, p4_report)

    # Build verified 30-window dev scene catalog for P3 (8 hard + 16 dev-C + 6 simple)
    audit_by_layout = {r['layout']: r for r in audit_rows}
    p3_windows = []
    # 8 hard original windows: 06/19/26/39 x repeats 1, 2
    for rep in (1, 2):
        for idx in HARD_ORIGINAL_DEV:
            item = orig_dev[idx]
            p3_windows.append(
                dict(
                    window_slot=len(p3_windows) + 1,
                    bucket='hard_original',
                    layout=item['layout'],
                    name=item['name'],
                    source_scene=item['source_scene'],
                    repeat=rep,
                    case=item['case'],
                    case_id=item['case_id'],
                    category=item['category'],
                    intended_band=None,
                    actual_band=None,
                    world=item['world'],
                    world_sha256=item['world_sha256'],
                    obstacles=item['obstacles'],
                    q_start=item['q_start'],
                    q_goal=item['q_goal'],
                    q_goal_exceeds_native_limit=audit_by_layout[idx]['exceeds_native_limits'],
                )
            )
    # 16 dev-C variant windows: repeat 1
    for vid in DEVC_VARIANTS:
        item = variants[vid]
        p3_windows.append(
            dict(
                window_slot=len(p3_windows) + 1,
                bucket='dev_c_variant',
                layout=item['layout'],
                name=item['name'],
                source_scene=item['source_scene'],
                repeat=1,
                case=item['case'],
                case_id=item['case_id'],
                category=item['category'],
                intended_band=item['intended_band'],
                actual_band=item['actual_band'],
                world=item['world'],
                world_sha256=item['world_sha256'],
                obstacles=item['obstacles'],
                q_start=item['q_start'],
                q_goal=item['q_goal'],
                q_goal_exceeds_native_limit=audit_by_layout[vid]['exceeds_native_limits'],
            )
        )
    # 6 simple dev windows: repeat 1
    for idx in SIMPLE_DEV:
        item = orig_dev[idx]
        p3_windows.append(
            dict(
                window_slot=len(p3_windows) + 1,
                bucket='simple_dev',
                layout=item['layout'],
                name=item['name'],
                source_scene=item['source_scene'],
                repeat=1,
                case=item['case'],
                case_id=item['case_id'],
                category=item['category'],
                intended_band=None,
                actual_band=None,
                world=item['world'],
                world_sha256=item['world_sha256'],
                obstacles=item['obstacles'],
                q_start=item['q_start'],
                q_goal=item['q_goal'],
                q_goal_exceeds_native_limit=audit_by_layout[idx]['exceeds_native_limits'],
            )
        )

    assert len(p3_windows) == 30, f'Expected 30 P3 windows per arm, got {len(p3_windows)}'
    p3_catalog = dict(
        round=37,
        task='P3_dev_scene_catalog',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        development_only=True,
        no_test_scenes_accessed=True,
        windows_per_arm=30,
        bucket_counts=dict(hard_original=8, dev_c_variant=16, simple_dev=6),
        hard_original_dev=list(HARD_ORIGINAL_DEV),
        dev_c_variants=list(DEVC_VARIANTS),
        simple_dev=list(SIMPLE_DEV),
        p4_report_file=str(p4_path),
        p4_report_sha256=sha(p4_path),
        windows=p3_windows,
        program_sha256=sha(Path(__file__)),
    )
    p3_path = OUT / 'P3/dev_scene_catalog.json'
    save(p3_path, p3_catalog)

    print('P4_REPORT', p4_path, 'sha=', sha(p4_path), flush=True)
    print('P3_CATALOG', p3_path, 'sha=', sha(p3_path), 'windows=', len(p3_windows), flush=True)
    print('SIMPLE_DEV_SCENES:')
    for idx in SIMPLE_DEV:
        it = orig_dev[idx]
        ex = audit_by_layout[idx]['exceeds_native_limits']
        print(f"  {idx:02d} case={it['case']} cat={it['category']:22s} exceeds_native={ex} world={it['world']}")
    print('EXCEEDING_LAYOUTS:', len(exceeding_layouts), '/', len(audit_rows))
    for e in exceeding_layouts:
        vstr = ', '.join(
            f"{v['joint_name']}={v['value_rad']:.4f} (bound={v['violated_bound_rad']:+.2f}, +{v['exceedance_rad']:.4f})"
            for v in e['q_goal_violations']
        )
        print(f"  layout={e['layout']:4d} ({e['name']:5s}) group={e['group']:13s} case={e['case']} -> {vstr}")


if __name__ == '__main__':
    run()
