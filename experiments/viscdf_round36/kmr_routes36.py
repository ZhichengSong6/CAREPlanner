"""Round 36 P5.3 KM-R route selection, truncation, and native retiming verification."""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

for _p in ('/opt/ros/noetic/lib/python3/dist-packages', '/usr/lib/python3/dist-packages'):
    if _p not in sys.path:
        sys.path.append(_p)

from common36 import CODE, OUT, R35, ROOT, SEED, STUDY, read, save, sha
from enroll import read_variants, scene
from map_resolution import FrozenGeometry, Roadmap, scenario_paths
from native_motion36 import ACCEL, JOINTS, POSITION, chunk, original_methods, trajectory
from reuse35 import adapted

FORMAL_ORIGINALS = (6, 19, 26, 39)
FORMAL_VARIANTS = (1061, 1191, 1192, 1393)
FORMAL_LAYOUTS = FORMAL_ORIGINALS + FORMAL_VARIANTS
REHEARSAL_LAYOUT = 4
NATIVE_MARGIN = 0.01


def verify_variant_mapping():
    """Explicitly verify variant ID <-> name mapping from Round 35 v8 artifacts and enroll."""
    layouts_v8 = {r['scene_idx']: r for r in read(R35 / 'PKG/v8/layouts.json')}
    km_v8 = read(R35 / 'PKG/v8/known_map.json')['windows']
    km_by_idx = {}
    for w in km_v8:
        km_by_idx.setdefault(w['scene_idx'], []).append(w)
    variants_enroll = {v['index']: v for v in read_variants()}

    mapping = {}
    for idx in FORMAL_ORIGINALS:
        sc = scene(idx)
        km_rows = km_by_idx[idx]
        if any(w['reached'] for w in km_rows):
            raise RuntimeError(f'Expected original {idx} to fail under KM')
        mapping[str(idx)] = dict(
            layout=idx,
            name=f'{idx:02d}',
            kind='original',
            source_scene=idx,
            case=sc['case'],
            intended_band=None,
            actual_band=None,
            km_v8_arrived=sum(bool(w['reached']) for w in km_rows),
            km_v8_windows=len(km_rows),
            world_sha256=sc['world_sha256'],
        )

    expected_names = {1061: '06-B1', 1191: '19-B1', 1192: '19-B2', 1393: '39-B3'}
    for idx in FORMAL_VARIANTS:
        v = variants_enroll[idx]
        lrow = layouts_v8[idx]
        km_rows = km_by_idx[idx]
        name = f'{v["source_scene"]:02d}-{v["target"]}'
        if name != expected_names[idx]:
            raise RuntimeError(f'Variant mapping mismatch for {idx}: got {name}, expected {expected_names[idx]}')
        if lrow['source_scene'] != v['source_scene'] or lrow['variant'] != v['target']:
            raise RuntimeError(f'layouts.json mismatch for {idx}')
        if any(w['reached'] for w in km_rows):
            raise RuntimeError(f'Expected failed variant {idx} to have 0 arrivals under KM')
        mapping[str(idx)] = dict(
            layout=idx,
            name=name,
            kind='failed_variant',
            source_scene=v['source_scene'],
            case=v['case'],
            intended_band=v['target'],
            actual_band=v['actual_band'],
            km_v8_arrived=sum(bool(w['reached']) for w in km_rows),
            km_v8_windows=len(km_rows),
            world_sha256=v['world_sha256'],
        )

    sc4 = scene(REHEARSAL_LAYOUT)
    mapping[str(REHEARSAL_LAYOUT)] = dict(
        layout=REHEARSAL_LAYOUT,
        name=f'{REHEARSAL_LAYOUT:02d}',
        kind='rehearsal',
        source_scene=REHEARSAL_LAYOUT,
        case=sc4['case'],
        intended_band=None,
        actual_band=None,
        km_v8_arrived=None,
        km_v8_windows=0,
        world_sha256=sc4['world_sha256'],
    )
    return mapping


def make_checker():
    node_cls, fake_now, native_sha = original_methods()
    os.environ['CARE_SIM_CLOCK_DEADLINES'] = 'true'
    checker = node_cls()
    checker.repair_motion_consistency_enabled = True
    checker.repair_execution_prefix_s = 0.25
    checker.repair_brake_dt_s = 0.05
    checker.repair_hold_s = 0.10
    checker.repair_brake_max_steps = 20
    checker.repair_acceleration_limits = ACCEL.tolist()
    checker.recovery_velocity_limits = dict(zip(JOINTS, [1.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5]))
    checker.recovery_position_limits = {n: dict(lower=float(a), upper=float(b)) for n, (a, b) in zip(JOINTS, POSITION)}
    checker.joint_position_margin = NATIVE_MARGIN
    return checker, fake_now, native_sha


def check_route_retiming(checker, fake_now, path):
    """Run exact native_motion36 prefix/brake/hold retiming on every 0.03-rad chunk."""
    path = np.asarray(path, dtype=float)
    segs = chunk(path)
    results = []
    min_margin = math.inf
    min_joint = None
    for i, (start, end) in enumerate(segs, 1):
        checker._latest_measured_stamp_ns = fake_now.to_nsec() - 1_000_000
        checker._latest_actuator_stamp_ns = checker._latest_measured_stamp_ns
        checker._latest_measured_q_by_name = dict(zip(JOINTS, start.tolist()))
        checker._latest_measured_velocity_by_name = dict.fromkeys(JOINTS, 0.0)
        checker._latest_actuator_velocity = dict.fromkeys(JOINTS, 0.0)
        raw = trajectory(start, end, fake_now)
        output = checker._repair_prefix_with_braking_tail(raw, normal_velocity_reference=True)
        endpoint_margin = np.minimum(
            np.minimum(start, end) - POSITION[:, 0],
            POSITION[:, 1] - np.maximum(start, end),
        ) - NATIVE_MARGIN
        jmin = int(endpoint_margin.argmin())
        mval = float(endpoint_margin[jmin])
        if mval < min_margin:
            min_margin = mval
            min_joint = JOINTS[jmin]
        results.append(dict(
            segment=i,
            retiming_ok=output is not None,
            reason=checker._last_prefix_build_reason,
            native_position_margin_joint=JOINTS[jmin],
            native_position_margin_rad=mval,
            start=start,
            end=end,
        ))
    knot_margins = np.minimum(path - POSITION[:, 0], POSITION[:, 1] - path) - NATIVE_MARGIN
    return dict(
        total_segments=len(segs),
        failed_segments=[r['segment'] for r in results if not r['retiming_ok']],
        failures=[dict(segment=r['segment'], reason=r['reason'],
                       joint=r['native_position_margin_joint'],
                       margin_rad=r['native_position_margin_rad'])
                  for r in results if not r['retiming_ok']],
        min_segment_margin_rad=float(min_margin),
        min_segment_margin_joint=min_joint,
        min_knot_margin_rad=float(knot_margins.min()),
        segments=results,
    )


def truncate_before_segment(route_q, first_fail_seg_1based):
    """Truncate route polyline immediately before 1-based chunk segment index."""
    route_q = np.asarray(route_q, dtype=float)
    seg_idx = 0
    kept = [route_q[0].copy()]
    for k in range(len(route_q) - 1):
        a, b = route_q[k], route_q[k + 1]
        count = max(1, int(np.ceil(np.max(np.abs(b - a)) / 0.03)))
        knots = np.linspace(a, b, count + 1)
        for s in range(count):
            seg_idx += 1
            if seg_idx == first_fail_seg_1based:
                # Truncate immediately before this segment: endpoint is knots[s]
                if np.max(np.abs(knots[s] - kept[-1])) > 1e-12:
                    kept.append(knots[s].copy())
                return np.asarray(kept, dtype=float)
        kept.append(b.copy())
    return np.asarray(kept, dtype=float)


def verify_geometry(geometry, obstacles, route_q):
    """Verify dense samples along selected route against frozen occupied geometry and GCDF."""
    from layout35 import samples
    from h2_36 import load_native
    from types import SimpleNamespace

    native_occ = load_native()
    road = Roadmap(geometry, obstacles, 1)
    dense = samples(np.asarray(route_q, dtype=float))
    geoms = [road.metric(q) for q in dense]
    batch = SimpleNamespace(
        num_pairs=len(geoms),
        source_type=[1] * len(geoms),
        approx_body_clearance_m=[r[0] + road.radius for r in geoms],
    )
    rejected, clearance = native_occ(batch, 0.05, 0.0)
    learned = [r[1] for r in geoms if r[1] is not None]
    min_learned = min(learned) if learned else None
    return dict(
        dense_samples=len(dense),
        occupied_geometry_pass=not rejected,
        occupied_failed_samples=len(rejected),
        occupied_min_m=float(clearance),
        gcdf_sampled_pass=all(d >= 0.01 for d in learned),
        gcdf_min_model_units=None if min_learned is None else float(min_learned),
    )


def build_scene04_route(geometry, checker, fake_now):
    """Build and verify a certified route for scene 04 rehearsal truncated at ~90%."""
    sc4 = scene(REHEARSAL_LAYOUT)
    source_npz, prior_lb = scenario_paths(dict(index=REHEARSAL_LAYOUT, split='development'))
    with np.load(source_npz) as archive:
        witness = np.ascontiguousarray(archive['q'], dtype=float)

    module = adapted('map_resolution', [
        ('attempted_edges=len(visited),certified_edges=certified,route_nodes=len(route))',
         'attempted_edges=len(visited),certified_edges=certified,route_nodes=len(route),route_q=nodes[route].tolist())'),
    ])
    cert = module.Roadmap(geometry, sc4['obstacles'], 1).run(witness, SEED)
    if cert['best_lower_m'] is None or not cert['route_q']:
        raise RuntimeError('Failed to build certified roadmap route for scene 04 rehearsal')
    full_q = np.asarray(cert['route_q'], dtype=float)
    full_check = check_route_retiming(checker, fake_now, full_q)
    total_segs = full_check['total_segments']
    first_fail = full_check['failed_segments'][0] if full_check['failed_segments'] else None

    # Truncate at 90% of segment count (strictly before any failure segment AND well before goal
    # tolerance so rehearsal exercises both route_hints_consumed > 0 and handoff_events >= 1).
    target_seg = int(math.floor(0.90 * total_segs)) + 1
    if first_fail is not None:
        target_seg = min(target_seg, first_fail)
    trunc_q = truncate_before_segment(full_q, target_seg)
    trunc_check = check_route_retiming(checker, fake_now, trunc_q)
    if trunc_check['failed_segments'] or trunc_check['min_knot_margin_rad'] < 0.0:
        raise RuntimeError('Scene 04 truncated rehearsal route failed native retiming check')
    geom_check = verify_geometry(geometry, sc4['obstacles'], trunc_q)
    if not geom_check['occupied_geometry_pass'] or not geom_check['gcdf_sampled_pass']:
        raise RuntimeError('Scene 04 truncated rehearsal route failed geometry/GCDF check')

    return dict(
        layout=REHEARSAL_LAYOUT,
        name='04',
        kind='rehearsal',
        rule='rehearsal_truncate_last_10pct',
        excluded=False,
        truncated=True,
        source_route_file=str(source_npz),
        source_route_sha256=sha(source_npz),
        certificate_lower_m=float(cert['best_lower_m']),
        original_knots=int(len(full_q)),
        original_segments=int(total_segs),
        original_failed_segments=full_check['failed_segments'],
        first_failure_fraction=None if first_fail is None else float(first_fail / total_segs),
        truncation_before_segment=int(target_seg),
        retained_fraction=float((target_seg - 1) / total_segs),
        selected_knots=int(len(trunc_q)),
        selected_segments=int(trunc_check['total_segments']),
        selected_failed_segments=len(trunc_check['failed_segments']),
        min_knot_native_margin_rad=float(trunc_check['min_knot_margin_rad']),
        min_segment_native_margin_rad=float(trunc_check['min_segment_margin_rad']),
        min_segment_native_margin_joint=trunc_check['min_segment_margin_joint'],
        truncation_to_goal_linf_rad=float(np.max(np.abs(trunc_q[-1] - full_q[-1]))),
        geometry_verification=geom_check,
        q_start=full_q[0].tolist(),
        q_goal=full_q[-1].tolist(),
        route_q=trunc_q.tolist(),
    )


def run():
    mapping = verify_variant_mapping()
    fixture_path = OUT / 'H2/native_motion_fixture.json'
    fixture = read(fixture_path)
    fixture_by_layout = {
        r['layout']: r for r in fixture['rows'] if r['kind'] == 'certificate'
    }
    cases = {sc['index']: sc for sc in [*(scene(i) for i in FORMAL_ORIGINALS), *read_variants()]}

    checker, fake_now, continuity_sha = make_checker()
    geometry = FrozenGeometry()

    routes_dir = OUT / 'KMR/routes'
    routes_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for layout in FORMAL_LAYOUTS:
        route_file = OUT / f'H2/routes/{layout}.json'
        route_data = read(route_file)
        full_q = np.asarray(route_data['route']['route_q'], dtype=float)
        fix_row = fixture_by_layout[layout]
        segs = fix_row['segments']
        total_segs = len(segs)
        fail_segs = [s for s in segs if not s['retiming_ok']]
        fail_indices = [s['segment'] for s in fail_segs]

        if not fail_indices:
            rule = 'rule1_full_certificate'
            truncated = False
            selected_q = full_q
            trunc_before_seg = None
            retained_frac = 1.0
            first_fail_frac = None
        else:
            first_fail = min(fail_indices)
            first_fail_frac = float(first_fail / total_segs)
            # Last 10%: all failing segments have (seg - 1) / total_segs >= 0.90 (or seg / total_segs > 0.90)
            in_last_10pct = all((s - 1) / total_segs >= 0.90 for s in fail_indices)
            if in_last_10pct:
                rule = 'rule2_truncate_before_first_failure'
                truncated = True
                trunc_before_seg = int(first_fail)
                selected_q = truncate_before_segment(full_q, first_fail)
                retained_frac = float((first_fail - 1) / total_segs)
            else:
                # Rule 3 fallback: would re-solve with native limits; record explicitly if triggered
                raise RuntimeError(f'Unexpected middle-path failure in layout {layout}: {fail_indices}')

        # Independent verification with native_motion36 retiming + joint limits + occupied/GCDF geometry
        recheck = check_route_retiming(checker, fake_now, selected_q)
        if recheck['failed_segments']:
            raise RuntimeError(f'Selected KM-R route for {layout} still has retiming failures: {recheck["failed_segments"]}')
        if recheck['min_knot_margin_rad'] < 0.0 or recheck['min_segment_margin_rad'] < 0.0:
            raise RuntimeError(f'Selected KM-R route for {layout} violates native joint limits')

        geom_check = verify_geometry(geometry, cases[layout]['obstacles'], selected_q)
        if not geom_check['occupied_geometry_pass'] or not geom_check['gcdf_sampled_pass']:
            raise RuntimeError(f'Selected KM-R route for {layout} failed frozen geometry/GCDF check')

        packet = dict(
            schema_version=1,
            diagnostic_only=True,
            layout=layout,
            name=mapping[str(layout)]['name'],
            kind=mapping[str(layout)]['kind'],
            case=mapping[str(layout)]['case'],
            source_scene=mapping[str(layout)]['source_scene'],
            intended_band=mapping[str(layout)]['intended_band'],
            actual_band=mapping[str(layout)]['actual_band'],
            rule=rule,
            excluded=False,
            truncated=truncated,
            joint_names=JOINTS,
            native_joint_margin_rad=NATIVE_MARGIN,
            source_route_file=str(route_file),
            source_route_sha256=sha(route_file),
            certificate_lower_m=float(route_data['route']['best_lower_m']),
            original_knots=int(len(full_q)),
            original_segments=int(total_segs),
            original_failed_segments=fail_indices,
            original_failure_details=[
                dict(segment=s['segment'], frac=round(s['segment'] / total_segs, 6),
                     reason=s['reason'], joint=s['native_position_margin_joint'],
                     margin_rad=s['native_position_margin_rad'])
                for s in fail_segs
            ],
            first_failure_fraction=first_fail_frac,
            truncation_before_segment=trunc_before_seg,
            retained_fraction=retained_frac,
            selected_knots=int(len(selected_q)),
            selected_segments=int(recheck['total_segments']),
            selected_failed_segments=len(recheck['failed_segments']),
            min_knot_native_margin_rad=float(recheck['min_knot_margin_rad']),
            min_segment_native_margin_rad=float(recheck['min_segment_margin_rad']),
            min_segment_native_margin_joint=recheck['min_segment_margin_joint'],
            truncation_to_goal_linf_rad=float(np.max(np.abs(selected_q[-1] - full_q[-1]))),
            geometry_verification=geom_check,
            q_start=full_q[0].tolist(),
            q_goal=full_q[-1].tolist(),
            route_q=selected_q.tolist(),
        )
        out_file = routes_dir / f'{layout}.json'
        save(out_file, packet)
        row_summary = {k: v for k, v in packet.items() if k != 'route_q'}
        row_summary['route_file'] = str(out_file)
        row_summary['route_sha256'] = sha(out_file)
        summary_rows.append(row_summary)
        print(f'KMR_ROUTE layout={layout} ({packet["name"]}) rule={rule} '
              f'knots={packet["original_knots"]}->{packet["selected_knots"]} '
              f'segs={packet["original_segments"]}->{packet["selected_segments"]} '
              f'fails={len(fail_indices)}->0 min_margin={packet["min_segment_native_margin_rad"]:+.6f} '
              f'trunc_to_goal={packet["truncation_to_goal_linf_rad"]:.4f}', flush=True)

    # Rehearsal scene 04
    rh_packet = build_scene04_route(geometry, checker, fake_now)
    rh_packet.update(
        schema_version=1,
        diagnostic_only=True,
        case=mapping['4']['case'],
        source_scene=4,
        intended_band=None,
        actual_band=None,
        joint_names=JOINTS,
        native_joint_margin_rad=NATIVE_MARGIN,
    )
    rh_file = routes_dir / f'{REHEARSAL_LAYOUT}.json'
    save(rh_file, rh_packet)
    rh_summary = {k: v for k, v in rh_packet.items() if k != 'route_q'}
    rh_summary['route_file'] = str(rh_file)
    rh_summary['route_sha256'] = sha(rh_file)
    print(f'KMR_ROUTE layout=4 (04 rehearsal) rule={rh_packet["rule"]} '
          f'knots={rh_packet["original_knots"]}->{rh_packet["selected_knots"]} '
          f'segs={rh_packet["original_segments"]}->{rh_packet["selected_segments"]} '
          f'fails={len(rh_packet["original_failed_segments"])}->0 '
          f'min_margin={rh_packet["min_segment_native_margin_rad"]:+.6f} '
          f'trunc_to_goal={rh_packet["truncation_to_goal_linf_rad"]:.4f}', flush=True)

    selection = dict(
        wall_ns=time.time_ns(),
        diagnostic_only=True,
        development_only=True,
        continuity_source_sha256=continuity_sha,
        native_motion_fixture_sha256=sha(fixture_path),
        program_sha256=sha(Path(__file__)),
        variant_mapping=mapping,
        excluded_layouts=[r['layout'] for r in summary_rows if r['excluded']],
        included_formal_layouts=[r['layout'] for r in summary_rows if not r['excluded']],
        formal_routes=summary_rows,
        rehearsal_route=rh_summary,
    )
    save(OUT / 'KMR/route_selection.json', selection)
    print('KMR_ROUTE_SELECTION_SHA', sha(OUT / 'KMR/route_selection.json'), flush=True)


if __name__ == '__main__':
    run()
