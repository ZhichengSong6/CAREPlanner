"""Complete P5.2 H2 offline analysis and regenerate/retime all 20 F3-0 known-map RRT paths.

Produces:
  - ``STUDY/viscdf_round36/F3/known_paths/<layout>.json`` (20 known-map RRT-Connect paths)
  - ``STUDY/viscdf_round36/H2/h2_complete.json``

Does NOT modify any existing file in ``PKG/v9/manifest.json``.
"""
from collections import Counter
import json
import math
import os
import sys
import time

sys.path.extend([
    '/home/zhicheng/Project/CAREPlanner/devel/lib/python3/dist-packages',
    '/opt/ros/noetic/lib/python3/dist-packages',
    '/usr/lib/python3/dist-packages',
])

import numpy as np

from common36 import OUT, ROOT, SEED, read, save, sha
from map_resolution import FrozenGeometry, occupied_lattice
from native_motion36 import ACCEL, JOINTS, POSITION, chunk, original_methods, trajectory
from routes36 import layouts
from search36 import DEADLINES, STEP, DeadlineReached, LatticeCheck, Tree


def segment_arc_fractions(path):
    """Return list of (start, end, arc_start_frac, arc_end_frac, arc_mid_frac) matching native_motion36.chunk."""
    segs = chunk(path)
    lens = np.asarray([float(np.linalg.norm(b - a)) for a, b in segs], dtype=float)
    total = float(lens.sum())
    cum = np.concatenate(([0.0], np.cumsum(lens)))
    out = []
    for i, (a, b) in enumerate(segs):
        s0 = float(cum[i] / total) if total > 0 else 0.0
        s1 = float(cum[i + 1] / total) if total > 0 else 1.0
        out.append((a, b, s0, s1, 0.5 * (s0 + s1)))
    return out, total


def trace_tree(tree, idx):
    out = []
    cur = idx
    while cur != -1:
        out.append(tree.nodes[cur])
        cur = tree.parent[cur]
    return out[::-1]


def search_with_path(geometry, xyz, start, goal, limit, seed):
    """Exact replica of search36.search() that also reconstructs the winning path."""
    begin = time.perf_counter()
    guard = LatticeCheck(geometry, xyz, begin + limit)
    rng = np.random.default_rng(seed)
    result = dict(success=False, reason='budget', margin_m=None)
    path = None
    tree_a_nodes = 1
    tree_b_nodes = 1
    try:
        for name, q in [('start', start), ('goal', goal)]:
            clearance, learned, *_ = guard.metric(q)
            result[name + '_geometry_margin_m'] = clearance
            result[name + '_learned'] = learned
            if clearance < 0 or (learned is not None and learned < .01):
                result['reason'] = f'{name}_guard_rejected'
                break
        if result['reason'] == 'budget':
            margin = guard.edge(start, goal)
            if margin is not None:
                result.update(success=True, reason='certified_direct', margin_m=margin)
                path = [start.copy(), goal.copy()]
            else:
                a, b = Tree(start), Tree(goal)
                a_is_start = True
                while time.perf_counter() < guard.deadline:
                    sample = (
                        b.nodes[0]
                        if rng.random() < .15
                        else rng.uniform(geometry.limits[:, 0], geometry.limits[:, 1])
                    )
                    i, _ = a.add(sample, guard)
                    if i is not None:
                        while True:
                            j, reached = b.add(a.nodes[i], guard)
                            if j is None or reached:
                                break
                        if reached:
                            result.update(
                                success=True,
                                reason='certified_connect',
                                margin_m=min(a.margins[i], b.margins[j]),
                            )
                            pa = trace_tree(a, i)
                            pb = trace_tree(b, j)
                            if np.linalg.norm(pa[-1] - pb[-1]) <= 1e-10:
                                combined = pa + pb[-2::-1]
                            else:
                                combined = pa + pb[::-1]
                            path = combined if a_is_start else combined[::-1]
                            tree_a_nodes = len(a.nodes) if a_is_start else len(b.nodes)
                            tree_b_nodes = len(b.nodes) if a_is_start else len(a.nodes)
                            break
                    a, b = b, a
                    a_is_start = not a_is_start
                else:
                    tree_a_nodes = len(a.nodes) if a_is_start else len(b.nodes)
                    tree_b_nodes = len(b.nodes) if a_is_start else len(a.nodes)
    except DeadlineReached:
        pass
    elapsed = time.perf_counter() - begin
    if elapsed > limit and result['success']:
        result.update(success=False, reason='completed_after_limit', margin_m=None)
        path = None
    trial = dict(
        result,
        wall_s=elapsed,
        limit_s=limit,
        queries=len(guard.cache),
        seed=seed,
        tree_start_nodes=tree_a_nodes,
        tree_goal_nodes=tree_b_nodes,
        path_knots=None if path is None else len(path),
    )
    return trial, None if path is None else np.asarray(path, dtype=float)


def run_native_retiming(checker, now, path):
    """Run exact native_motion36 prefix/brake/hold retiming on every chunked segment of path."""
    import candidate_admission

    seg_meta, total_arc_rad = segment_arc_fractions(path)
    total_segs = len(seg_meta)
    segments = []
    for i, (start, end, arc0, arc1, arcm) in enumerate(seg_meta, 1):
        checker._latest_measured_stamp_ns = now.to_nsec() - 1_000_000
        checker._latest_actuator_stamp_ns = checker._latest_measured_stamp_ns
        checker._latest_measured_q_by_name = dict(zip(JOINTS, start.tolist()))
        checker._latest_measured_velocity_by_name = dict.fromkeys(JOINTS, 0.)
        checker._latest_actuator_velocity = dict.fromkeys(JOINTS, 0.)
        raw = trajectory(start, end, now)
        output = checker._repair_prefix_with_braking_tail(raw, normal_velocity_reference=True)
        context = candidate_admission.lease_context(
            '', 'offline36', i, 'offline36', now.to_nsec() - 1, now.to_nsec() + 750_000_000
        )
        digest = candidate_admission.payload_sha256(raw, context)
        offer = candidate_admission.transfer_message(
            'offer', 'offline36', i, 'offline36', raw, digest, .75, context
        )
        _, issued, deadline = candidate_admission.read_candidate_lease(offer)
        clock_ok = (issued <= now.to_nsec() < deadline)
        end_error = (
            float(max(abs(np.asarray(output.points[-1].positions) - end)))
            if output is not None
            else None
        )
        endpoint_margin = np.minimum(
            np.minimum(start, end) - POSITION[:, 0],
            POSITION[:, 1] - np.maximum(start, end),
        ) - .01
        minimum_joint = int(endpoint_margin.argmin())
        seg_frac = i / total_segs
        segments.append(dict(
            segment=i,
            total_segments=total_segs,
            segment_fraction=seg_frac,
            arc_start_fraction=arc0,
            arc_end_fraction=arc1,
            arc_mid_fraction=arcm,
            retiming_ok=output is not None,
            reason=checker._last_prefix_build_reason,
            constructed_end_error_rad=end_error,
            native_position_margin_joint=JOINTS[minimum_joint],
            native_position_margin_rad=float(endpoint_margin[minimum_joint]),
            exceedance_rad=float(max(0.0, -endpoint_margin[minimum_joint])),
            in_last_10_pct_by_segment=(seg_frac >= 0.90),
            in_last_10_pct_by_arc=(arc0 >= 0.90 and arc1 >= 0.90),
            nodal_motion=bool(checker._last_normal_nodal_motion),
            generated_lease_format_pass=clock_ok,
        ))
    return segments, total_arc_rad


def build_joint_limit_comparison():
    urdf_lines = dict(
        joint1=68, joint2=98, joint3=296, joint4=494,
        wrist_joint1=692, wrist_joint2=722, wrist_joint3=752,
    )
    yaml_lines = dict(
        joint1=291, joint2=292, joint3=293, joint4=294,
        wrist_joint1=295, wrist_joint2=296, wrist_joint3=297,
    )
    rows = []
    for name, (lo, hi) in zip(JOINTS, POSITION.tolist()):
        rows.append(dict(
            joint=name,
            urdf_raw=[lo, hi],
            urdf_source=f'src/arm_description/urdf/Arm.urdf#L{urdf_lines[name]}',
            certificate_solver=dict(
                limits=[lo, hi],
                margin_rad=0.0,
                source='experiments/viscdf_round33/map_resolution.py#L77-L78',
            ),
            f3_0_rrt=dict(
                limits=[lo, hi],
                margin_rad=0.0,
                source='experiments/viscdf_round36/search36.py#L74 (via map_resolution.py#L77-L78)',
            ),
            native_execution=dict(
                raw_config_limits=[lo, hi],
                margin_rad=0.01,
                effective_limits=[round(lo + 0.01, 6), round(hi - 0.01, 6)],
                sources=[
                    f'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml#L289,L{yaml_lines[name]}',
                    'src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp#L798-L800,L900-L927,L6318-L6323',
                    'src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py#L220-L223,L380-L381,L1333-L1337,L1799-L1809',
                    'src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py#L73-L74',
                    'experiments/viscdf_round36/native_motion36.py#L18,L84-L85',
                ],
            ),
        ))
    return rows


def run():
    if os.environ.get('OMP_NUM_THREADS') != '1' or os.environ.get('OPENBLAS_NUM_THREADS') != '1':
        raise RuntimeError('Set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 before running')

    # 1. Analyze existing H2/native_motion_fixture.json (20 certificate + 2 direct paths)
    fixture_path = OUT / 'H2/native_motion_fixture.json'
    fixture = read(fixture_path)
    failing_segments_table = []
    certificate_layout_summary = []

    for row in fixture['rows']:
        layout = row['layout']
        kind = row['kind']
        route_data = read(OUT / 'H2/routes' / f'{layout}.json')
        q_route = np.asarray(route_data['route']['route_q'], dtype=float)
        path = q_route if kind == 'certificate' else q_route[[0, -1]]
        seg_meta, total_arc = segment_arc_fractions(path)
        if len(seg_meta) != len(row['segments']):
            raise RuntimeError(f'Segment count mismatch for {layout} {kind}')
        tot = len(row['segments'])
        fails_this = []
        for s, (_, _, arc0, arc1, arcm) in zip(row['segments'], seg_meta):
            if not s['retiming_ok']:
                seg_frac = s['segment'] / tot
                rec = dict(
                    layout=layout,
                    source_scene=route_data['source_scene'],
                    kind=kind,
                    segment_index=s['segment'],
                    total_segments=tot,
                    segment_fraction=seg_frac,
                    arc_start_fraction=arc0,
                    arc_end_fraction=arc1,
                    arc_mid_fraction=arcm,
                    failing_joint=s['native_position_margin_joint'],
                    native_position_margin_rad=s['native_position_margin_rad'],
                    exceedance_rad=float(max(0.0, -s['native_position_margin_rad'])),
                    reason=s['reason'],
                    in_last_10_pct_by_segment=(seg_frac >= 0.90),
                    in_last_10_pct_by_arc=(arc0 >= 0.90 and arc1 >= 0.90),
                )
                failing_segments_table.append(rec)
                fails_this.append(rec)

        if kind == 'certificate':
            if not fails_this:
                kmr_rule = 'rule1_full_route'
                trunc_before = None
            elif all(f['in_last_10_pct_by_segment'] and f['in_last_10_pct_by_arc'] for f in fails_this):
                kmr_rule = 'rule2_truncate_before_first_fail'
                trunc_before = fails_this[0]['segment_index']
            else:
                kmr_rule = 'rule3_midpath_resolve_needed'
                trunc_before = fails_this[0]['segment_index']
            certificate_layout_summary.append(dict(
                layout=layout,
                source_scene=route_data['source_scene'],
                total_segments=tot,
                total_arc_rad=total_arc,
                failing_segments=len(fails_this),
                first_failing_segment=None if not fails_this else fails_this[0]['segment_index'],
                first_failing_segment_fraction=None if not fails_this else fails_this[0]['segment_fraction'],
                first_failing_arc_start_fraction=None if not fails_this else fails_this[0]['arc_start_fraction'],
                all_fails_in_last_10_pct=(True if not fails_this else all(
                    f['in_last_10_pct_by_segment'] and f['in_last_10_pct_by_arc'] for f in fails_this
                )),
                kmr_route_rule=kmr_rule,
                kmr_truncate_before_segment=trunc_before,
            ))

    # 2. Task 026 goal distance to wrist_joint1 execution limit (+ all 20 layouts endpoint check)
    task026_layouts = []
    all_endpoint_margins = []
    for file in sorted((OUT / 'H2/routes').glob('*.json')):
        data = read(file)
        q_route = np.asarray(data['route']['route_q'], dtype=float)
        q_start, q_goal = q_route[0], q_route[-1]
        start_native_m = np.minimum(q_start - (POSITION[:, 0] + 0.01), (POSITION[:, 1] - 0.01) - q_start)
        goal_native_m = np.minimum(q_goal - (POSITION[:, 0] + 0.01), (POSITION[:, 1] - 0.01) - q_goal)
        goal_urdf_m = np.minimum(q_goal - POSITION[:, 0], POSITION[:, 1] - q_goal)
        w1_val = float(q_goal[4])
        all_endpoint_margins.append(dict(
            layout=data['index'],
            source_scene=data['source_scene'],
            start_min_native_margin_rad=float(start_native_m.min()),
            start_min_joint=JOINTS[int(start_native_m.argmin())],
            goal_min_native_margin_rad=float(goal_native_m.min()),
            goal_min_joint=JOINTS[int(goal_native_m.argmin())],
            goal_wrist_joint1_rad=w1_val,
            goal_wrist_joint1_native_margin_rad=float(3.13 - abs(w1_val)),
            goal_wrist_joint1_urdf_margin_rad=float(3.14 - abs(w1_val)),
        ))
        if data['source_scene'] in (19, 39):
            task026_layouts.append(dict(
                layout=data['index'],
                source_scene=data['source_scene'],
                q_goal_wrist_joint1_rad=w1_val,
                urdf_raw_limit=[-3.14, 3.14],
                native_execution_limit=[-3.13, 3.13],
                signed_margin_to_urdf_limit_rad=float(3.14 - w1_val),
                signed_margin_to_native_limit_rad=float(3.13 - w1_val),
                exceedance_over_native_limit_rad=float(w1_val - 3.13),
            ))

    task026_w1_vals = sorted({round(x['q_goal_wrist_joint1_rad'], 12) for x in task026_layouts})
    task026_summary = dict(
        task='task_026 (families 19 and 39: 10 layouts)',
        layouts=[x['layout'] for x in task026_layouts],
        unique_q_goal_wrist_joint1_rad=task026_w1_vals,
        q_goal_wrist_joint1_rad=task026_layouts[0]['q_goal_wrist_joint1_rad'],
        urdf_raw_limit_rad=[-3.14, 3.14],
        native_execution_limit_rad=[-3.13, 3.13],
        native_margin_parameter='mpc/joint_position_margin = 0.01 rad',
        signed_margin_to_urdf_raw_limit_rad=float(3.14 - task026_layouts[0]['q_goal_wrist_joint1_rad']),
        signed_margin_to_native_execution_limit_rad=float(3.13 - task026_layouts[0]['q_goal_wrist_joint1_rad']),
        exceedance_beyond_native_execution_limit_rad=float(task026_layouts[0]['q_goal_wrist_joint1_rad'] - 3.13),
        per_layout=task026_layouts,
        all_20_layouts_endpoint_margins=all_endpoint_margins,
    )

    # 3. Joint limit source comparison table
    joint_limit_comparison = build_joint_limit_comparison()

    # 4. Regenerate all 20 F3-0 known-map RRT paths, verify against F3/results.json, and run native retiming
    f3_results_path = OUT / 'F3/results.json'
    f3_ref = read(f3_results_path)
    ref_known_by_layout = {
        r['layout']: r for r in f3_ref['rows'] if r['kind'] == 'known'
    }

    geometry = FrozenGeometry()
    node_cls, now, continuity_sha = original_methods()
    os.environ['CARE_SIM_CLOCK_DEADLINES'] = 'true'
    from task_deadlines import simulation_deadlines
    if not simulation_deadlines():
        raise RuntimeError('Native simulated clock lease was not enabled')

    checker = node_cls()
    checker.repair_motion_consistency_enabled = True
    checker.repair_execution_prefix_s = .25
    checker.repair_brake_dt_s = .05
    checker.repair_hold_s = .10
    checker.repair_brake_max_steps = 20
    checker.repair_acceleration_limits = ACCEL.tolist()
    checker.recovery_velocity_limits = dict(zip(JOINTS, [1.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5]))
    checker.recovery_position_limits = {n: dict(lower=a, upper=b) for n, (a, b) in zip(JOINTS, POSITION)}
    checker.joint_position_margin = .01

    known_paths_dir = OUT / 'F3/known_paths'
    known_paths_dir.mkdir(parents=True, exist_ok=True)

    rrt_regen_summary = []
    rrt_failing_segments_all = []
    scalar_comparison_rows = []

    for item in layouts():
        idx = item['index']
        xyz, *_ = occupied_lattice(item['obstacles'], 1)
        route_data = read(OUT / 'H2/routes' / f'{idx}.json')
        start, goal = np.asarray(route_data['route']['route_q'], dtype=float)[[0, -1]]
        seed = SEED + idx

        trials = []
        paths_by_budget = {}
        for budget in DEADLINES:
            tr, p = search_with_path(geometry, xyz, start, goal, budget, seed)
            trials.append(tr)
            paths_by_budget[budget] = p

        ref_trials = {t['limit_s']: t for t in ref_known_by_layout[idx]['trials']}
        budget_diffs = []
        for tr in trials:
            b = tr['limit_s']
            rt = ref_trials[b]
            diffs = {}
            for key in ('success', 'reason', 'queries', 'seed'):
                if tr[key] != rt[key]:
                    diffs[key] = dict(ref=rt[key], regen=tr[key])
            for key in ('margin_m', 'start_geometry_margin_m', 'goal_geometry_margin_m', 'start_learned', 'goal_learned'):
                v_ref, v_reg = rt[key], tr[key]
                if (v_ref is None) != (v_reg is None):
                    diffs[key] = dict(ref=v_ref, regen=v_reg)
                elif v_ref is not None and abs(v_ref - v_reg) > 1e-12:
                    diffs[key] = dict(ref=v_ref, regen=v_reg, abs_diff=abs(v_ref - v_reg))
            scalar_comparison_rows.append(dict(
                layout=idx,
                budget_s=b,
                exact_scalar_match=(len(diffs) == 0),
                ref_success=rt['success'],
                regen_success=tr['success'],
                ref_reason=rt['reason'],
                regen_reason=tr['reason'],
                ref_queries=rt['queries'],
                regen_queries=tr['queries'],
                ref_margin_m=rt['margin_m'],
                regen_margin_m=tr['margin_m'],
                ref_wall_s=rt['wall_s'],
                regen_wall_s=tr['wall_s'],
                diffs=diffs,
            ))
            if diffs:
                budget_diffs.append(dict(budget_s=b, diffs=diffs))

        # Use the 10.0 s budget path (also check equality with 2.0 s path)
        path_10 = paths_by_budget[10.0]
        path_2 = paths_by_budget[2.0]
        if path_10 is None:
            raise RuntimeError(f'Regenerated F3-0 known path failed at 10.0s for layout {idx}')
        same_as_2s = (path_2 is not None and path_2.shape == path_10.shape and bool(np.allclose(path_2, path_10)))
        if not np.allclose(path_10[0], start) or not np.allclose(path_10[-1], goal):
            raise RuntimeError(f'Path endpoint mismatch for layout {idx}')

        # Save path JSON to STUDY/F3/known_paths/<layout>.json
        path_file = known_paths_dir / f'{idx}.json'
        path_payload = dict(
            layout=idx,
            source_scene=item['source_scene'],
            band=item.get('target'),
            world_sha256=item['world_sha256'],
            seed=seed,
            budget_s=10.0,
            same_path_at_2s=same_as_2s,
            trial_10s=trials[-1],
            all_budget_trials=trials,
            route_q=path_10.tolist(),
            path_knots=int(len(path_10)),
            scalar_match_10s=(len([d for d in budget_diffs if d['budget_s'] == 10.0]) == 0),
            budget_diffs_vs_results_json=budget_diffs,
            program_sha256=sha(__file__),
        )
        save(path_file, path_payload)

        # Run native retiming on the regenerated RRT path
        retime_segs, rrt_arc_rad = run_native_retiming(checker, now, path_10)
        fails = [s for s in retime_segs if not s['retiming_ok']]
        min_margin_seg = min(retime_segs, key=lambda s: s['native_position_margin_rad'])
        for f in fails:
            rrt_failing_segments_all.append(dict(layout=idx, source_scene=item['source_scene'], **f))

        rrt_regen_summary.append(dict(
            layout=idx,
            source_scene=item['source_scene'],
            seed=seed,
            reason=trials[-1]['reason'],
            margin_m=trials[-1]['margin_m'],
            queries=trials[-1]['queries'],
            path_knots=int(len(path_10)),
            path_arc_rad=rrt_arc_rad,
            wall_s_10s_trial=trials[-1]['wall_s'],
            exact_match_10s=(len([d for d in budget_diffs if d['budget_s'] == 10.0]) == 0),
            exact_match_2s=(len([d for d in budget_diffs if d['budget_s'] == 2.0]) == 0),
            exact_match_0_5s=(len([d for d in budget_diffs if d['budget_s'] == 0.5]) == 0),
            path_file=str(path_file),
            path_sha256=sha(path_file),
            retiming_pass=(len(fails) == 0),
            total_segments=len(retime_segs),
            failing_segments=len(fails),
            failing_reasons=dict(Counter(f['reason'] for f in fails)),
            failing_joints=sorted({f['native_position_margin_joint'] for f in fails}),
            first_failing_segment=None if not fails else fails[0]['segment'],
            first_failing_segment_fraction=None if not fails else fails[0]['segment_fraction'],
            first_failing_arc_start_fraction=None if not fails else fails[0]['arc_start_fraction'],
            all_fails_in_last_10_pct=(True if not fails else all(
                f['in_last_10_pct_by_segment'] and f['in_last_10_pct_by_arc'] for f in fails
            )),
            min_native_position_margin_rad=min_margin_seg['native_position_margin_rad'],
            min_native_position_margin_joint=min_margin_seg['native_position_margin_joint'],
            max_exceedance_rad=max((f['exceedance_rad'] for f in fails), default=0.0),
        ))
        print(
            f"RRT_RETIME layout={idx:4d} reason={trials[-1]['reason']:17s} "
            f"match(0.5/2/10)=({rrt_regen_summary[-1]['exact_match_0_5s']}/{rrt_regen_summary[-1]['exact_match_2s']}/{rrt_regen_summary[-1]['exact_match_10s']}) "
            f"knots={len(path_10):2d} segs={len(retime_segs):3d} fails={len(fails):2d} "
            f"min_m={min_margin_seg['native_position_margin_rad']:+.6f}({min_margin_seg['native_position_margin_joint']})",
            flush=True,
        )

    # Summary counts for RRT comparison & retiming
    scalar_summary = {}
    for b in DEADLINES:
        sub = [r for r in scalar_comparison_rows if r['budget_s'] == b]
        scalar_summary[str(b)] = dict(
            total=len(sub),
            exact_matches=sum(r['exact_scalar_match'] for r in sub),
            mismatched_layouts=[r['layout'] for r in sub if not r['exact_scalar_match']],
            ref_found=sum(r['ref_success'] for r in sub),
            regen_found=sum(r['regen_success'] for r in sub),
        )

    rrt_retime_agg = dict(
        total_layouts=len(rrt_regen_summary),
        retiming_pass_layouts=sum(r['retiming_pass'] for r in rrt_regen_summary),
        retiming_fail_layouts=sum(not r['retiming_pass'] for r in rrt_regen_summary),
        total_failing_segments=len(rrt_failing_segments_all),
        failing_layouts_all_in_last_10_pct=sum(
            (not r['retiming_pass']) and r['all_fails_in_last_10_pct'] for r in rrt_regen_summary
        ),
        failing_layouts_with_midpath_fails=sum(
            (not r['retiming_pass']) and (not r['all_fails_in_last_10_pct']) for r in rrt_regen_summary
        ),
        failing_joints_counts=dict(Counter(f['native_position_margin_joint'] for f in rrt_failing_segments_all)),
        failing_reasons_counts=dict(Counter(f['reason'] for f in rrt_failing_segments_all)),
    )

    output = dict(
        source_fixture=str(fixture_path),
        source_fixture_sha256=sha(fixture_path),
        source_f3_results=str(f3_results_path),
        source_f3_results_sha256=sha(f3_results_path),
        continuity_source_sha256=continuity_sha,
        certificate_failing_segments_table=failing_segments_table,
        certificate_layout_summary=certificate_layout_summary,
        task_026_goal_limit_analysis=task026_summary,
        joint_limit_source_comparison=joint_limit_comparison,
        f3_known_scalar_comparison_summary=scalar_summary,
        f3_known_scalar_comparison_rows=scalar_comparison_rows,
        f3_known_rrt_retiming_aggregates=rrt_retime_agg,
        f3_known_rrt_retiming_table=rrt_regen_summary,
        f3_known_rrt_failing_segments=rrt_failing_segments_all,
        program_sha256=sha(__file__),
    )
    out_path = OUT / 'H2/h2_complete.json'
    save(out_path, output)
    print('H2_COMPLETE_DONE', out_path)
    print('SCALAR_SUMMARY:', json.dumps(scalar_summary))
    print('RRT_RETIME_AGG:', json.dumps(rrt_retime_agg))


if __name__ == '__main__':
    run()
