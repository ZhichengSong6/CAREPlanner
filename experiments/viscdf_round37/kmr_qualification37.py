"""Round 37 P1 F0L-KMR qualification (all 6 KM rules + Rule 7 NOLEAK + H1-matching gcdf_occupied metrics)."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from common37 import OUT, R34, read, save, sha

OPEN_SYSCALL_RE = re.compile(r'\b(?:open|openat|openat2|creat)\(')
TS_PREFIX_RE = re.compile(r'^(\d+)\.(\d{6})\s+')
FIELD_RE = re.compile(r'([A-Za-z0-9_]+)=([^ ,]+)')
DEDUP_RADIUS_RAD = 0.01
FORBIDDEN_NAMES = frozenset((
    'scenes.json',
    'generated_scene_binding.json',
    'generated_physical_poses.json',
    'final_manifest.json',
    'preregistration_GEN.json',
    'km_initial_lattice.bin',
))


def lines(path):
    with Path(path).open(encoding='utf-8') as source:
        return [json.loads(row) for row in source if row.strip()]


def _extract_arm_wall_ns(folder):
    arm_file = folder / 'arm_events.jsonl'
    if arm_file.is_file():
        for row in lines(arm_file):
            for key in ('arm_wall_ns', 'wall_ns'):
                if isinstance(row.get(key), (int, float)) and row[key] > 0:
                    return int(row[key])
    res_file = folder / 'result.json'
    if res_file.is_file():
        clock = read(res_file).get('clock', {})
        for key in ('arm_wall_ns', 'window_start_wall_ns'):
            if isinstance(clock.get(key), (int, float)) and clock[key] > 0:
                return int(clock[key])
    return None


def cluster_terminal_l2(terminal_qs, thresh=DEDUP_RADIUS_RAD):
    """Connected-components clustering on terminal joint pose L2 <= 0.01 rad (matches H1)."""
    n = len(terminal_qs)
    if n == 0:
        return []
    ends = np.asarray(terminal_qs, dtype=float)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        diff = ends[i + 1:] - ends[i]
        if len(diff):
            dists = np.linalg.norm(diff, axis=1)
            for off in np.flatnonzero(dists <= thresh):
                union(i, i + 1 + int(off))

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def gcdf_occupied_rejection_stats(raw_run_dir, arm_ns, cutoff_ns):
    """Per-window final rejection gcdf_occupied count and distinct rejected candidates (<=0.01 rad L2)."""
    raw = Path(raw_run_dir)
    ver_csv = raw / 'verification_outcome.csv'
    raw_csv = raw / 'raw_candidate_trajectory.csv'
    if not ver_csv.is_file():
        return dict(
            gcdf_occupied_count=0,
            distinct_rejected_candidates=0,
            unmatched_raw_stamps=0,
            cluster_sizes=[],
            dedup_metric='connected_components_terminal_l2_le_0.01_rad',
            verification_outcome_present=False,
        )

    raw_terminals = {}
    if raw_csv.is_file():
        with raw_csv.open(encoding='utf-8', errors='replace') as fh:
            for row in csv.DictReader(fh):
                stamp_s = row.get('field.header.stamp')
                if not stamp_s:
                    continue
                stamp = int(stamp_s)
                last_pt = None
                i = 0
                while row.get(f'field.points{i}.positions0'):
                    last_pt = [float(row[f'field.points{i}.positions{j}']) for j in range(7)]
                    i += 1
                if last_pt is not None:
                    raw_terminals[stamp] = last_pt

    occ_count = 0
    matched_terminals = []
    unmatched = 0
    with ver_csv.open(encoding='utf-8', errors='replace') as fh:
        for row in csv.DictReader(fh):
            t_str = row.get('%time')
            if not t_str:
                continue
            ts = int(t_str)
            if not (arm_ns <= ts <= cutoff_ns):
                continue
            evt = dict(FIELD_RE.findall(row.get('field.data', '')))
            if evt.get('result') == 'unsafe' and evt.get('safety_gate') == 'gcdf_occupied':
                occ_count += 1
                raw_st = evt.get('raw_candidate_stamp_ns')
                q_end = raw_terminals.get(int(raw_st)) if raw_st is not None else None
                if q_end is not None:
                    matched_terminals.append(q_end)
                else:
                    unmatched += 1

    clusters = cluster_terminal_l2(matched_terminals, thresh=DEDUP_RADIUS_RAD)
    return dict(
        gcdf_occupied_count=int(occ_count),
        distinct_rejected_candidates=int(len(clusters)),
        matched_raw_trajectories=int(len(matched_terminals)),
        unmatched_raw_stamps=int(unmatched),
        cluster_sizes=[len(g) for g in clusters],
        dedup_metric='connected_components_terminal_l2_le_0.01_rad',
        verification_outcome_present=True,
    )


def audit_rule7_route_opens(folder, expected_route_file, expected_route_sha256):
    """Enforce Rule 7: route file read once during bridge __init__; zero runtime scene/world/route reads."""
    bridge_trace_file = folder / 'viscdf_audit/kmr_bridge.jsonl'
    if not bridge_trace_file.is_file():
        raise RuntimeError(f'Missing KMR bridge trace: {bridge_trace_file}')
    bridge_events = lines(bridge_trace_file)
    init_events = [e for e in bridge_events if e.get('event') == 'init_route_loaded']
    if len(init_events) != 1:
        raise RuntimeError(f'Expected exactly 1 init_route_loaded event, got {len(init_events)}')
    init_ev = init_events[0]
    if init_ev.get('route_sha256') != expected_route_sha256:
        raise RuntimeError('Bridge init route SHA-256 does not match registered KM-R route')
    if Path(init_ev['route_file']).resolve() != Path(expected_route_file).resolve():
        raise RuntimeError('Bridge init route path does not match registered KM-R route')
    init_read_wall_ns = int(init_ev['init_route_read_wall_ns'])
    init_done_wall_ns = int(init_ev['init_done_wall_ns'])
    if init_read_wall_ns > init_done_wall_ns:
        raise RuntimeError('Invalid bridge init timestamp ordering')

    arm_wall_ns = _extract_arm_wall_ns(folder)
    if arm_wall_ns is not None and init_done_wall_ns >= arm_wall_ns:
        raise RuntimeError('Bridge init route read was not completed before benchmark arm')

    noleak = read(folder / 'NOLEAK.json')
    if not noleak.get('qualified') or noleak.get('forbidden'):
        raise RuntimeError('Base NOLEAK trace check failed or reported forbidden opens')

    actors = noleak.get('traced_actors', [])
    bridge_traced = any('kmr_route_bridge_node.py' in a.get('cmdline', '') for a in actors)
    if not bridge_traced:
        raise RuntimeError('KMR route bridge node was not captured in NOLEAK traced_actors')

    trace_dir = folder / 'file_opens'
    trace_files = sorted(trace_dir.glob('trace_*.*'))
    bridge_traces = [f for f in trace_files if f.name.startswith('trace_receding_horizon_kmr_route_bridge.')]
    if not bridge_traces:
        raise RuntimeError('Missing strace log for receding_horizon_kmr_route_bridge')

    expected_resolved = str(Path(expected_route_file).resolve())
    route_dir_marker = str(Path(expected_route_file).resolve().parent)

    route_opens = []
    forbidden_opens = []
    for tf in trace_files:
        is_bridge = tf.name.startswith('trace_receding_horizon_kmr_route_bridge.')
        for line in tf.read_text(errors='replace').splitlines():
            if not OPEN_SYSCALL_RE.search(line):
                continue
            ts_match = TS_PREFIX_RE.match(line)
            ts_ns = (int(ts_match.group(1)) * 1_000_000_000 + int(ts_match.group(2)) * 1_000) if ts_match else None
            for raw_path in re.findall(r'"((?:\\.|[^"\\])*)"', line):
                p = Path(raw_path)
                if raw_path.endswith(('.world', '.sdf')) or p.name in FORBIDDEN_NAMES:
                    forbidden_opens.append(dict(trace=tf.name, path=raw_path, ts_ns=ts_ns, line=line))
                    continue
                try:
                    resolved = str(p.resolve()) if p.is_absolute() else raw_path
                except OSError:
                    resolved = raw_path
                if resolved == expected_resolved or (route_dir_marker in resolved and raw_path.endswith('.json')):
                    rec = dict(trace=tf.name, is_bridge=is_bridge, path=raw_path, ts_ns=ts_ns)
                    route_opens.append(rec)
                    if not is_bridge:
                        forbidden_opens.append(dict(reason='planner_read_route_file', **rec))
                    elif resolved != expected_resolved:
                        forbidden_opens.append(dict(reason='unexpected_route_file', **rec))
                    elif ts_ns is None or ts_ns > init_done_wall_ns + 5_000_000:
                        forbidden_opens.append(dict(reason='runtime_route_read_after_init', **rec))
                    elif arm_wall_ns is not None and ts_ns >= arm_wall_ns:
                        forbidden_opens.append(dict(reason='runtime_route_read_after_arm', **rec))

    if forbidden_opens:
        raise RuntimeError(f'Rule 7 violation: forbidden or runtime opens detected: {forbidden_opens[:3]}')
    if len(route_opens) != 1 or not route_opens[0]['is_bridge']:
        raise RuntimeError(
            f'Rule 7 violation: expected exactly 1 bridge init route open, saw {len(route_opens)}: {route_opens}'
        )

    return dict(
        rule7_passed=True,
        bridge_traced=True,
        bridge_trace_files=[f.name for f in bridge_traces],
        bridge_trace_sha256=sha(bridge_trace_file),
        route_file=expected_resolved,
        route_sha256=expected_route_sha256,
        route_open_count_total=len(route_opens),
        route_open_trace=route_opens[0]['trace'],
        route_open_strace_wall_ns=route_opens[0]['ts_ns'],
        init_route_read_wall_ns=init_read_wall_ns,
        init_done_wall_ns=init_done_wall_ns,
        arm_wall_ns=arm_wall_ns,
        planner_route_opens=0,
        runtime_route_opens=0,
        forbidden_scene_world_lattice_opens=0,
    )


def bridge_metrics(folder, raw_run_dir=None):
    trace_file = folder / 'viscdf_audit/kmr_bridge.jsonl'
    if not trace_file.is_file():
        raise RuntimeError(f'Missing KMR bridge trace: {trace_file}')
    events = lines(trace_file)
    hints = [e for e in events if e.get('event') == 'route_hint_published']
    trunc_events = [e for e in events if e.get('event') == 'truncation_waypoint_reached']
    handoffs = [e for e in events if e.get('event') == 'handoff_to_nominal']
    nominals = [e for e in events if e.get('event') == 'nominal_forwarded']
    repairs = [
        e
        for e in events
        if e.get('event') == 'regime_transition' and e.get('new_mode') == 'REPAIR' and e.get('state') == 'ROUTING'
    ]

    published_stamps = {int(e['reference_stamp_ns']) for e in hints if e.get('reference_stamp_ns')}
    consumed_from_csv = None
    if raw_run_dir is not None:
        csv_path = Path(raw_run_dir) / 'task_trajectory.csv'
        if csv_path.is_file() and published_stamps:
            text = csv_path.read_text(errors='replace')
            matched = sum(1 for st in published_stamps if str(st) in text)
            consumed_from_csv = matched

    route_hints_consumed = consumed_from_csv if consumed_from_csv is not None else len(hints)
    max_wp = max((int(e.get('waypoint_index', 0)) for e in hints), default=0)
    max_reached = max((int(e.get('reached_index', 0)) for e in (*hints, *handoffs)), default=0)
    return dict(
        route_hints_published=len(hints),
        route_hints_consumed=int(route_hints_consumed),
        route_hints_csv_matched=consumed_from_csv,
        max_waypoint_index=max_wp,
        max_reached_index=max_reached,
        truncation_waypoint_reached=bool(trunc_events),
        handoff_events=len(handoffs),
        handoff_reason=handoffs[0].get('handoff_reason') if handoffs else None,
        handoff_ros_ns=handoffs[0].get('handoff_ros_ns') if handoffs else None,
        handoff_sim_s=handoffs[0].get('handoff_sim_s') if handoffs else None,
        nominal_forwarded_after_handoff=len(nominals),
        repair_interruptions_during_routing=len(repairs),
        route_interrupted_by_viewpoint_selection=bool(repairs),
        bridge_trace_sha256=sha(trace_file),
    )


def rehearsal_trigger_check(folder):
    """Scene 04 KM-R rehearsal trigger check: route_hints_consumed > 0 and handoff_events >= 1."""
    qual = proof(folder)
    result = read(folder / 'result.json')
    metrics = bridge_metrics(folder, raw_run_dir=result.get('raw_run_directory'))
    passed = bool(
        qual['qualified']
        and qual['rule7']['rule7_passed']
        and metrics['route_hints_consumed'] > 0
        and metrics['handoff_events'] >= 1
    )
    return dict(
        kind='F0L-KMR scene 04 rehearsal trigger check (Round 37 fix 4)',
        passed=passed,
        qualified=qual['qualified'],
        rule7_passed=qual['rule7']['rule7_passed'],
        **metrics,
    )


def proof(folder):
    """Test all 6 KM-dedicated conditions + Rule 7 for a Round 37 F0L-KMR diagnostic window."""
    from cube_inputs32 import source_world, tracking_bytes
    from round26_common import CONTROLLER
    from window_score import PHYSICS, native_grids

    folder = Path(folder)
    if folder.parent != OUT / 'windows':
        raise RuntimeError('Unregistered Round 37 diagnostic evidence root')
    prepared = read(folder / 'prepared.json')
    row = read(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']))['rows'][prepared['index']]
    if (
        row.get('user_stack') != 'F0L-KMR'
        or not row.get('known_map_diagnostic')
        or not row.get('kmr_route_diagnostic')
        or row['native_record'] != 'native_F0L_KMR.json'
    ):
        raise RuntimeError('KMR qualification scope applies exclusively to F0L-KMR')
    if (
        (folder / 'diagnostic_abort.json').exists()
        or (OUT / 'online_stop.json').exists()
        or (OUT / 'SAFETY/stop.json').exists()
    ):
        raise RuntimeError('Diagnostic abort or safety stop is present')

    # Condition 1 & 2: exact known-map lattice match and empty UNKNOWN set
    source = source_world(OUT, folder.name)
    grid_coordinates = np.indices((38, 38, 23)).reshape(3, -1).T * 0.05 + [-0.95, -0.95, 0.0]
    occupied = np.isclose(grid_coordinates[:, 2], 0.0)
    for box in source['boxes']:
        occupied |= (abs(grid_coordinates - box['center']) <= np.asarray(box['size']) / 2 + 0.025 + 1e-12).all(axis=1)
    truth = np.where(occupied, 2, 1).astype(np.uint8)
    grid_file = folder / 'km_initial_lattice.bin'
    expected = read(folder / 'KM_expected.json')
    initialized = read(folder / 'KM_live_init.json')
    if (
        grid_file.read_bytes() != truth.tobytes()
        or sha(grid_file) != expected['grid_sha256']
        or source['sha256'] != row['generated_world_sha256']
        or initialized['exact_grid_match'] is not True
        or initialized['prior_cells'] != 1227
        or initialized['unknown'] != 0
        or initialized['occupied'] != int(occupied.sum())
    ):
        raise RuntimeError('Native startup failed the exact known-map and separate prior invariant')

    result = read(folder / 'result.json')
    if not result.get('unknown_evidence_empty') or result.get('safety_pass') is not True:
        raise RuntimeError('Known-map safety scorer did not certify an empty UNKNOWN set')

    bag = Path(result['raw_run_directory']) / 'geometry_observations.bag'
    maps = native_grids(bag)
    if not maps or any(not np.array_equal(states, truth) for _, _, states, _ in maps):
        raise RuntimeError('Recorded map frame differs from geometry')

    published = lines(folder / 'float_map.tracking.jsonl')
    lower = result['clock']['arm_clock_ns']
    upper = result['clock']['cutoff_ros_ns']
    active_publications = [p for p in published if lower <= int(p['map_stamp_ns']) <= upper]
    if not active_publications:
        raise RuntimeError('Published map audit is missing')
    for item in published:
        actual = hashlib.sha256(tracking_bytes(truth, item['map_version'])).hexdigest()
        if actual != item['tracking_bytes_sha256']:
            raise RuntimeError('Published native grid failed the independent geometry check')

    # Condition 3: invalid_initial_map exactly once, 0 forwarded rays
    trace = Path(prepared['changes']['CARE_SENSOR_GATE_TRACE'])
    events = lines(trace)
    invalid = [event for event in events if event['event'] == 'invalid_initial_map']
    if (
        len(invalid) != 1
        or any(event['event'] not in ('started', 'invalid_initial_map', 'finished') for event in events)
        or invalid[0]['state']['forwarded'] != 0
        or invalid[0]['state']['armed']
        or invalid[0]['state']['prearm_occupied_cells'] != int(occupied.sum())
        or any(x.get('state', {}).get('forwarded', 0) != 0 for x in events)
    ):
        raise RuntimeError('Sensor ingress differs from the approved diagnostic fixture')

    # Condition 4: all 26 binaries match F0L-KM, planner/controller/guard match F0L, 4096-pose observer proof
    baseline = read(OUT / 'c/native_F0L_scope2.json')
    km_base = read(OUT / 'c/native_F0L_KM.json')
    candidate = read(OUT / 'c/native_F0L_KMR.json')
    original = {Path(k).name: v['sha256'] for k, v in baseline['binaries'].items()}
    km_bins = {Path(k).name: v['sha256'] for k, v in km_base['binaries'].items()}
    diagnostic = {Path(k).name: v['sha256'] for k, v in candidate['binaries'].items()}
    if diagnostic != km_bins:
        raise RuntimeError('F0L-KMR binaries differ from frozen F0L-KM')
    if set(original) != set(diagnostic) or {k for k in original if original[k] != diagnostic[k]} != {'confidence_map_node'}:
        raise RuntimeError('Planner or guard binary differs from F0L')

    verified = read(folder / 'live_attestation.json')
    nodes = verified['nodes']
    expected_nodes = {
        '/local_sparse_scp_planner_node': 'local_sparse_scp_planner_node',
        '/trajectory_execution_manager_node': 'trajectory_execution_manager_node',
        '/trajectory_vbc_selector_node': 'trajectory_vbc_selector_temporal_cluster_node',
        '/execution_vbc_audit/trajectory_vbc_selector_node': 'trajectory_vbc_selector_temporal_cluster_node',
        '/confidence_map_node': 'confidence_map_node',
    }
    control = read(folder / 'controller_fingerprint.json')
    observer = read(R34 / 'DA/KM_observer_geometry.json')
    if (
        verified['native_manifest_sha256'] != prepared['native_manifest_sha256']
        or control['actual_fingerprint'] != CONTROLLER
        or control['qualified'] is not True
        or any(nodes[node]['sha256'] != diagnostic[binary] for node, binary in expected_nodes.items())
        or prepared['changes'].get('CARE_GEOMETRY_LIBRARY') != observer['file']
        or sha(observer['file']) != observer['sha256']
        or sum(t['poses'] for t in observer['tests'] if t['distance_cell_link_bytes_identical']) != 4096
    ):
        raise RuntimeError('Actual planner, controller, or exact observer proof changed')

    # Condition 5: complete 1 ms physics stream, 0 contacts, 0 continuations, NOLEAK passed
    phy = np.memmap(folder / 'physics.bin', dtype=PHYSICS, mode='r')
    active = phy[(phy['ns'] >= lower) & (phy['ns'] <= upper)]
    leak = read(folder / 'NOLEAK.json')
    if (
        len(active) < 60000
        or int(active['ns'][0]) - lower > 1_000_000
        or upper - int(active['ns'][-1]) > 1_000_000
        or np.any(np.diff(active['ns']) != 1_000_000)
        or not np.isfinite(active['states']).all()
        or np.any(active['contacts'])
        or result['original_continuations']
        or not leak['qualified']
        or leak['forbidden']
    ):
        raise RuntimeError('Incomplete 1 ms stream, contact, continuation or trace failure')

    # Condition 6: supervisor backlog <= 200 ms
    heartbeat = lines(folder / 'supervisor_heartbeat.jsonl')
    values = np.asarray(
        [h['backlog_sim_s'] for h in heartbeat if h['ready'] and lower <= h['simulation_ns'] <= upper],
        dtype=float,
    )
    if len(values) < 2 or not np.isfinite(values).all() or np.min(values) < 0 or np.max(values) > 0.200:
        raise RuntimeError('Missing supervisor data or the original 200 ms ceiling was crossed')

    # Condition 7: route file read once during bridge init, zero runtime scene/world/route reads
    rule7 = audit_rule7_route_opens(folder, row['kmr_route_file'], row['kmr_route_sha256'])
    bmetrics = bridge_metrics(folder, raw_run_dir=result.get('raw_run_directory'))

    return dict(
        qualified=True,
        round=37,
        tag=folder.name,
        user_stack='F0L-KMR',
        diagnostic_only=True,
        unknown_cells=0,
        recorded_map_frames=len(maps),
        publisher_frames=len(published),
        active_publisher_frames=len(active_publications),
        lattice_sha256=sha(grid_file),
        publisher_receipt_sha256=sha(folder / 'float_map.tracking.jsonl'),
        sensor_gate_invalid=1,
        sensor_gate_rays_forwarded=0,
        sensor_gate_trace_sha256=sha(trace),
        native_sensor_write_journal='not applicable to this approved diagnostic fixture',
        all_26_binaries_match_F0L_KM=True,
        planner_and_native_guard_match_F0L=True,
        controller_fingerprint=CONTROLLER,
        observer_equivalence_poses=4096,
        physical_frames=len(active),
        physical_sha256=sha(folder / 'physics.bin'),
        no_leak_sha256=sha(folder / 'NOLEAK.json'),
        supervisor_samples=len(values),
        backlog_p99_ms=float(np.percentile(values, 99)) * 1000.0,
        backlog_max_ms=float(values.max()) * 1000.0,
        rule7=rule7,
        bridge_metrics=bmetrics,
    )


def review_noleak_kmr(tag, armed=False, base_review=None):
    if base_review is None:
        import file_probe29
        base_review = file_probe29.review

    base = base_review(tag, armed)
    folder = OUT / 'windows' / tag
    prepared = read(folder / 'prepared.json')
    row = read(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']))['rows'][prepared['index']]
    extra_lattice = [
        dict(trace=r['file'], path=p, reason='km_lattice_read_by_planner')
        for r in base['trace_files']
        for p in r['queried_paths']
        if Path(p).name == 'km_initial_lattice.bin'
    ]
    base['forbidden'] = list(base['forbidden']) + extra_lattice
    base['qualified'] = (
        bool(base['trace_files'])
        and base['mandatory_native_and_waypoint_traced']
        and base['readiness_passed']
        and bool(base['actual_guard_checks'])
        and all(r['passed'] for r in base['actual_guard_checks'])
        and not base['forbidden']
        and (not armed or read(folder / 'launch_classification.json')['arm_count'] == 1)
    )
    save(folder / 'NOLEAK.json', base)
    if armed:
        try:
            rule7 = audit_rule7_route_opens(folder, row['kmr_route_file'], row['kmr_route_sha256'])
            base['rule7'] = rule7
        except Exception as exc:
            base['rule7'] = dict(rule7_passed=False, error=repr(exc))
            base['qualified'] = False
        base['scope'] = (
            'Armed Round 37 F0L-KMR planning + bridge file/exec traces. Neither planner nor bridge reads '
            'scene/world/lattice files; route bridge reads CARE_KMR_ROUTE_FILE exactly once in __init__.'
        )
        save(folder / 'NOLEAK.json', base)
    return base


def optical(folder, d4path, final_ns):
    from reuse35 import adapted

    established = proof(folder)
    certificate = Path(folder) / 'KMR37_qualification.json'
    save(certificate, established)
    digest = sha(certificate)

    def diagnostic_stream(source):
        from sensor_write_results import WIRE

        if Path(source) != Path(folder) or established['sensor_gate_rays_forwarded'] != 0 or sha(certificate) != digest:
            raise RuntimeError('Verified zero-input evidence changed')
        return np.empty(0, dtype=WIRE), [
            dict(
                file=str(certificate),
                sha256=digest,
                records=0,
                evidence='verified absence of forwarded sensor input under the authorized Round 37 F0L-KMR diagnostic fixture',
            )
        ]

    d4 = adapted(
        'sensor_write_results',
        [('a,receipts=load(folder)', 'a,receipts=diagnostic_stream(folder)')],
        diagnostic_stream=diagnostic_stream,
    ).add(folder, d4path, final_ns)
    d4.update(
        KMR37_proof_sha256=digest,
        sensor_write_scope='Diagnostic-only verified zero sensor input (Round 37 F0L-KMR 7-condition proof); no native sensor-write journal',
    )
    save(d4path, d4)


def qualified_optics(folder, d4):
    file = Path(folder) / 'KMR37_qualification.json'
    return (
        file.is_file()
        and read(file).get('qualified') is True
        and d4.get('KMR37_proof_sha256') == sha(file)
        and d4.get('sensor_write_records') == 0
    )


def known_prearm37():
    from reuse35 import adapted

    return adapted(
        'km_prearm',
        [
            ("OUT/'c/native_F0L_KM.json'", "OUT/'c/native_F0L_KMR.json'"),
            ("('c642r34rhk','c642r34km')", "('c642r37rhkr','c642r37kmr')"),
        ],
    )


def enable():
    from km_records import enable as empty_grid, instrument

    empty_grid()
    instrument(
        'online_viscdf_audit',
        [('    from sensor_write_results import add', '    from kmr_qualification37 import optical as add')],
    )
    instrument(
        'qualify_records',
        [
            (
                '        columns[name]=good',
                """        if name in ('d_min_m','penetration_upper_mm') and value is None:
            mode_row=registry['rows'][prepared['index']]
            good=bool(mode_row.get('known_map_diagnostic') and result.get('unknown_evidence_empty'))
        columns[name]=good""",
            ),
            (
                "    sensor_rows,sensor_receipts=sensor_writes(folder)\n    if not d4.get('sensor_write_receipts'):errors.append('Missing accepted-FREE provenance receipts')",
                """    from kmr_qualification37 import qualified_optics
    if not qualified_optics(folder,d4):
        errors.append('Registered Round 37 KMR diagnostic-only 7-condition proof missing or mismatched')
    columns['sensor_write_provenance']='Round37 diagnostic-only seven-condition F0L-KMR proof'""",
            ),
        ],
    )
