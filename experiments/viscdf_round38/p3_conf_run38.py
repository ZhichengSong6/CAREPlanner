#!/usr/bin/env python3
"""Round 38 P3 2-Arm Confirmation Runner (F3a' [F3ap] vs F3ab' [F3abp]).

Supports:
  --dry-run                  Dual-directory (WT + ROOT) no-Gazebo dry-run for F3AP_RH, F3ABP_RH,
                             and 1 slot of each arm (F3ap, F3abp) in P3_CONF, followed by
                             clean removal of dry-run prep directories (prevents stale prepared.json).
  --rehearsal {F3ap,F3abp}   Run Scene 04 online rehearsal, qualify, retain, and save
                             STUDY/viscdf_round38/qualification/R38_{F3ap,F3abp}.json.
  --formal                   Resumable serial runner over the 68 preregistered P3_CONF slots
                             (--start-slot, --max-windows, --attempt).
  --finish TAG               Postprocess, audit, qualify, and retain a completed window.
"""
import argparse
import collections
import csv
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
for _p in reversed((
    CODE,
    CODE.parent / 'viscdf_round37',
    CODE.parent / 'viscdf_round36',
    CODE.parent / 'viscdf_round35',
    CODE.parent / 'viscdf_round34',
)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common38 import (
    DISK_HARD_STOP_BYTES,
    FORMAL_LIMIT,
    MONITOR,
    NONFORMAL_LIMIT,
    OUT,
    ROOT,
    TMP,
    V8,
    WORKTREE,
    beijing_now,
    check_disk_gate,
    read,
    save,
    sha,
)
from kmr_qualification37 import DEDUP_RADIUS_RAD, FIELD_RE, cluster_terminal_l2, lines
from reuse35 import adapted

ROS_DIST_PACKAGES = '/opt/ros/noetic/lib/python3/dist-packages'
P3_ARMS = ('F3ap', 'F3abp')
VALID_P3_COHORTS = ('F3AP_RH', 'F3ABP_RH', 'P3_CONF')
EXPECTED_MANIFESTS = {
    'F3ap': ('native_F3ap_scope2.json', '22cdd037'),
    'F3abp': ('native_F3abp_scope2.json', 'e5a2e944'),
}
EXTRA_FORBIDDEN_NAMES = frozenset((
    'km_initial_lattice.bin',
    'dev_scene_catalog.json',
    'preregistration_GEN.json',
    'preregistration_P3_EVAL.json',
    'preregistration_P3_CONF.json',
    'preregistration_F3B_RH.json',
    'preregistration_F3AB_RH.json',
    'preregistration_F3AP_RH.json',
    'preregistration_F3ABP_RH.json',
))
ROUTE_CORRIDOR_THRESH_M = 0.10


def rel_self_script():
    return str(Path(__file__).resolve().relative_to(WORKTREE.resolve()))


def ensure_ros_pythonpath():
    cur = [p for p in os.environ.get('PYTHONPATH', '').split(':') if p]
    if ROS_DIST_PACKAGES not in cur:
        cur.append(ROS_DIST_PACKAGES)
        os.environ['PYTHONPATH'] = ':'.join(cur)
    if ROS_DIST_PACKAGES not in sys.path:
        sys.path.append(ROS_DIST_PACKAGES)


def ensure_namespace():
    if os.environ.get('CARE_ROUND38_NAMESPACE_ACTIVE') != '1':
        os.environ['CARE_ROUND38_LAUNCH_CONFIG'] = str(TMP / 'bootstrap/config.json')
        from namespace38 import activate
        activate()


def subprocess_env():
    """Explicit Round 38 namespace env so child processes behave identically from WT or ROOT."""
    env = dict(os.environ)
    boot = TMP / 'bootstrap'
    env['CARE_ROUND38_LAUNCH_CONFIG'] = str(boot / 'config.json')
    env.pop('CARE_ROUND37_LAUNCH_CONFIG', None)
    env.pop('CARE_ROUND36_LAUNCH_CONFIG', None)
    py_parts = [
        str(boot),
        str(CODE),
        str(CODE.parent / 'viscdf_round37'),
        str(CODE.parent / 'viscdf_round36'),
        str(CODE.parent / 'viscdf_round35'),
        str(CODE.parent / 'viscdf_round34'),
        ROS_DIST_PACKAGES,
    ]
    existing = [p for p in env.get('PYTHONPATH', '').split(':') if p and p not in py_parts]
    env['PYTHONPATH'] = ':'.join(py_parts + existing)
    return env


def save_launch_counts(counts):
    payload = dict(counts)
    payload['formal_limit'] = FORMAL_LIMIT
    payload['nonformal_limit'] = NONFORMAL_LIMIT
    payload['updated_wall_ns'] = time.time_ns()
    payload['updated_beijing'] = beijing_now()
    save(OUT / 'LC/round38.json', payload)


def verify_v8():
    rows = read(V8)['outputs']
    if len(rows) != 94 or any(sha(r['file']) != r['sha256'] for r in rows):
        raise RuntimeError('Protected v8 file differs')
    save(OUT / 'DK/v8_verified.json', dict(qualified=True, files=len(rows), manifest_sha256=sha(V8)))


def verify_p3_registration(cohort):
    from register_windows import registration_file

    dr_path = OUT / 'DR/p3_order_registration.json'
    if not dr_path.is_file():
        raise RuntimeError(f'Missing P3 order registration DR: {dr_path}')
    dr = read(dr_path)
    reg_path = registration_file(cohort)
    key_map = {
        'F3AP_RH': 'preregistration_F3AP_RH_sha256',
        'F3ABP_RH': 'preregistration_F3ABP_RH_sha256',
        'P3_CONF': 'preregistration_P3_CONF_sha256',
    }
    if sha(reg_path) != dr[key_map[cohort]]:
        raise RuntimeError(f'Registered Round 38 {cohort} preregistration SHA mismatch')
    for arm, (fname, prefix) in EXPECTED_MANIFESTS.items():
        mp = OUT / 'c' / fname
        h = sha(mp)
        if not h.startswith(prefix) or h != dr['arm_manifests'][arm]['sha256']:
            raise RuntimeError(f'Registered manifest SHA mismatch for {arm}: {h}')
    return dr


def verify_arm_qualification(mode, record):
    arm = mode['user_stack']
    expected_manifest_sha = record['native_manifest_sha256']
    qual_map = {
        'F3ap': OUT / 'qualification/R38_F3ap.json',
        'F3abp': OUT / 'qualification/R38_F3abp.json',
    }
    rh = qual_map.get(arm)
    if rh is None or not rh.is_file():
        raise RuntimeError(f'Qualification receipt missing for {arm}: {rh}')
    doc = read(rh)
    if doc.get('qualified') is not True:
        raise RuntimeError(f'Actor qualification is not passed for {arm}: {rh}')
    if doc.get('native_manifest_sha256') != expected_manifest_sha:
        raise RuntimeError(
            f'Qualification manifest SHA mismatch for {arm}: '
            f'{doc.get("native_manifest_sha256")} != {expected_manifest_sha}'
        )


def check_no_orphan_sim_processes():
    out = subprocess.check_output(['ps', '-eo', 'pid,stat,args'], text=True)
    patterns = (
        'gzserver',
        'gzclient',
        'rosmaster',
        'roslaunch',
        'local_sparse_scp_planner_node',
        'vbc_deadline_waypoint',
        'f3b_rrt_bridge_node',
        'kmr_route_bridge_node',
    )
    orphans = []
    my_pid = str(os.getpid())
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, stat, cmd = parts
        if pid == my_pid or 'Z' in stat:
            continue
        if any(pat in cmd for pat in patterns):
            orphans.append(f'{pid}({stat}): {cmd[:140]}')
    if orphans:
        raise RuntimeError('Orphan Gazebo/ROS processes detected before launch:\n' + '\n'.join(orphans))


def check_safety_stops():
    stops = [
        OUT / 'online_stop.json',
        OUT / 'contact_stop.json',
        OUT / 'SAFETY/stop.json',
        OUT / 'P3/safety_stop.json',
    ]
    active = [str(p) for p in stops if p.exists()]
    if active:
        raise RuntimeError('Safety stop is latched: ' + ', '.join(active))


def verify_arm_controls(arm, tag, record, ec):
    assert ec.get('CARE_AV_SCOPE_VERSION') == '2', f'{arm}: scope version != 2'
    assert ec.get('CARE_AV_RANDOM_VIEW') == 'false', f'{arm}: random view unexpectedly enabled'
    assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'false', f'{arm}: geometric guidance unexpectedly enabled'
    assert ec.get('CARE_AV_NO_VIEW_SEARCH') == 'false', f'{arm}: no_view_search unexpectedly enabled'
    assert ec.get('CARE_AV_ANALYTIC_SCORE') == 'false', f'{arm}: analytic_score unexpectedly enabled'
    assert ec.get('CARE_ETP_BASELINE') == 'false', f'{arm}: EtP unexpectedly enabled'
    assert ec.get('CARE_BRAKE_AWARE_SIGNOFF') == 'false', f'{arm}: brake signoff active'
    assert ec.get('CARE_BRAKE_AWARE_MONITOR') == 'false', f'{arm}: brake monitor active'
    assert ec.get('CARE_STOP_OUTPUT_LATCH') == 'false', f'{arm}: stop latch active'
    assert ec.get('CARE_REALTIME_GLOBAL_STOP') == 'false', f'{arm}: realtime global stop active'
    assert ROS_DIST_PACKAGES in record['environment'].get('PYTHONPATH', ''), f'{arm}: missing ROS pythonpath'

    expected_trace = str(OUT / 'windows' / tag / 'viscdf_audit/f3b_bridge.jsonl')
    if arm == 'F3ap':
        assert ec.get('CARE_P2_OCCUPIED_METRIC_QP') == 'true', 'F3ap: P2 QP disabled'
        assert ec.get('CARE_F3B_GUIDANCE_ENABLED') == 'false', 'F3ap: F3b guidance unexpectedly enabled'
        assert 'CARE_F3B_TRACE_FILE' not in ec, 'F3ap: leaked CARE_F3B_TRACE_FILE'
        for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NUM_THREADS'):
            assert k not in ec, f'F3ap: unexpected {k}={ec.get(k)}'
    elif arm == 'F3abp':
        assert ec.get('CARE_P2_OCCUPIED_METRIC_QP') == 'true', 'F3abp: P2 QP disabled'
        assert ec.get('CARE_F3B_GUIDANCE_ENABLED') == 'true', 'F3abp: F3b guidance disabled'
        assert ec.get('CARE_F3B_TRACE_FILE') == expected_trace, f'F3abp: bad trace path {ec.get("CARE_F3B_TRACE_FILE")}'
        for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NUM_THREADS'):
            assert ec.get(k) == '1', f'F3abp: {k}={ec.get(k)} != 1'
    else:
        raise RuntimeError(f'Unknown Round 38 P3 arm: {arm}')


def harness():
    return adapted(
        'launcher34',
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if (reasons(row) or row['project_upper_bytes']>=98_000_000_000 or "
                "row['project_upper_bytes']+8_000_000_000 > 100_000_000_000):\n"
                "        raise RuntimeError('Round 38 disk gate (<=92 GB prelaunch / 98 GB hard stop) stops launches')",
            ),
            (
                "if (ledger['pending'] or (mode['rehearsal'] and ledger['nonformal']>=8) or\n"
                "            (not mode['rehearsal'] and (ledger['formal']>=65 or ledger['nonformal']>=8))):",
                f"if (ledger['pending'] or (mode['rehearsal'] and ledger['nonformal']>={NONFORMAL_LIMIT}) or\n"
                f"            (not mode['rehearsal'] and (ledger['formal']>={FORMAL_LIMIT} or ledger['nonformal']>{NONFORMAL_LIMIT}))):",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=38"),
            (
                "    if not mode['rehearsal']:\n"
                "        rh=OUT/'qualification'/('R34_'+mode['user_stack']+'.json')\n"
                "        if not rh.is_file() or not read(rh)['qualified']:\n"
                "            raise RuntimeError('Current actor rehearsal is not qualified')",
                "    if not mode['rehearsal']:\n"
                "        verify_arm_qualification(mode, record)",
            ),
        ],
        OUT=OUT,
        verify_arm_qualification=verify_arm_qualification,
    )


def review_noleak_p3(tag, arm, armed=False, base_review=None):
    if base_review is None:
        import file_probe29
        base_review = file_probe29.review

    base = base_review(tag, armed)
    folder = OUT / 'windows' / tag
    extra_forbidden = [
        dict(trace=r['file'], path=p, reason='forbidden_round38_manifest_or_lattice')
        for r in base['trace_files']
        for p in r['queried_paths']
        if Path(p).name in EXTRA_FORBIDDEN_NAMES
    ]
    base['forbidden'] = list(base['forbidden']) + extra_forbidden

    bridge_required = arm == 'F3abp'
    actors = base.get('traced_actors', [])
    bridge_traced = any('f3b_rrt_bridge_node.py' in a.get('cmdline', '') for a in actors)
    bridge_trace_files = [
        Path(r['file']).name
        for r in base['trace_files']
        if Path(r['file']).name.startswith('trace_receding_horizon_f3b_rrt_bridge.')
    ]
    if bridge_required:
        bridge_ok = bridge_traced and bool(bridge_trace_files)
    else:
        bridge_ok = (not bridge_traced) and (not bridge_trace_files)
    base['f3b_bridge_required'] = bridge_required
    base['f3b_bridge_traced'] = bridge_traced
    base['f3b_bridge_trace_files'] = bridge_trace_files

    base['qualified'] = (
        bool(base['trace_files'])
        and base['mandatory_native_and_waypoint_traced']
        and bridge_ok
        and base['readiness_passed']
        and bool(base['actual_guard_checks'])
        and all(r['passed'] for r in base['actual_guard_checks'])
        and not base['forbidden']
        and (not armed or read(folder / 'launch_classification.json')['arm_count'] == 1)
    )
    if armed:
        base['scope'] = (
            f'Armed Round 38 P3 ({arm}) planning + bridge file/exec traces. '
            'Zero scene/world/manifest/lattice reads permitted across all planning and guidance bridge nodes.'
        )
        save(folder / 'NOLEAK.json', base)
    return base


def p3_inherited_runner(m, row, tag):
    import file_probe29

    orig_review = file_probe29.review
    module = m.inherited_runner(row, tag)
    arm = row['user_stack']

    def wrapped_review(traced_tag, armed=False):
        if traced_tag != tag:
            raise RuntimeError('Trace result belongs to a different window')
        return review_noleak_p3(traced_tag, arm=arm, armed=armed, base_review=orig_review)

    file_probe29.review = wrapped_review
    return module


# ---------------------------------------------------------------------------
# Per-Window Metrics: Supervisor Backlog, F3b Bridge, VisCDF-on-Route FK,
# P2 C++ Triggers, and Repeated Rejection Ratio
# ---------------------------------------------------------------------------


def supervisor_backlog_stats(folder, arm_ns, cutoff_ns):
    hb_path = Path(folder) / 'supervisor_heartbeat.jsonl'
    if not hb_path.is_file():
        return dict(supervisor_samples=0, supervisor_backlog_p99_ms=None, supervisor_backlog_max_ms=None)
    hb_vals = [
        float(h['backlog_sim_s'])
        for h in lines(hb_path)
        if h.get('ready') and arm_ns <= int(h['simulation_ns']) <= cutoff_ns
    ]
    if not hb_vals:
        return dict(supervisor_samples=0, supervisor_backlog_p99_ms=None, supervisor_backlog_max_ms=None)
    return dict(
        supervisor_samples=len(hb_vals),
        supervisor_backlog_p99_ms=float(np.percentile(hb_vals, 99)) * 1000.0,
        supervisor_backlog_max_ms=float(max(hb_vals)) * 1000.0,
    )


def f3b_bridge_metrics(folder, raw_run_dir=None):
    trace_file = Path(folder) / 'viscdf_audit/f3b_bridge.jsonl'
    if not trace_file.is_file():
        return dict(
            present=False,
            replans_total=0,
            replans_requested=0,
            replans_found=0,
            startup_replan_requested=0,
            startup_replan_found=False,
            occupied_invalidations=0,
            stall_2s_triggers=0,
            route_hints_published=0,
            route_hints_consumed=0,
            route_hints_csv_matched=None,
            handoff_events=0,
            handoff_reasons=[],
            first_handoff_sim_s=None,
            nominal_forwarded_count=0,
            repair_interruptions_during_routing=0,
            runtime_error_count=0,
            max_replan_wall_s=None,
            triggers_breakdown={},
            bridge_trace_sha256=None,
        )

    events = lines(trace_file)
    replan_reqs = [e for e in events if e.get('event') == 'replan_requested']
    replan_done = [e for e in events if e.get('event') == 'replan_completed']
    replan_found = [e for e in replan_done if e.get('found') is True]
    startup_reqs = [e for e in replan_reqs if e.get('trigger') == 'startup']
    startup_found = any(e.get('trigger') == 'startup' and e.get('found') is True for e in replan_done)
    occ_inv = [e for e in events if e.get('event') == 'occupied_invalidation']
    stall_2s = [e for e in events if e.get('event') == 'stall_2s_triggered']
    hints = [e for e in events if e.get('event') == 'route_hint_published']
    handoffs = [e for e in events if e.get('event') == 'handoff_to_nominal']
    nominals = [e for e in events if e.get('event') == 'nominal_forwarded']
    repairs = [
        e
        for e in events
        if e.get('event') == 'regime_transition' and e.get('new_mode') == 'REPAIR' and e.get('state') == 'ROUTING'
    ]
    runtime_errors = [e for e in events if e.get('event') == 'runtime_error']

    published_stamps = {int(e['reference_stamp_ns']) for e in hints if e.get('reference_stamp_ns')}
    consumed_from_csv = None
    if raw_run_dir is not None:
        csv_path = Path(raw_run_dir) / 'task_trajectory.csv'
        if csv_path.is_file() and published_stamps:
            text = csv_path.read_text(errors='replace')
            consumed_from_csv = sum(1 for st in published_stamps if str(st) in text)
    route_hints_consumed = consumed_from_csv if consumed_from_csv is not None else len(hints)

    breakdown = {}
    all_triggers = sorted({e.get('trigger', 'unknown') for e in (*replan_reqs, *replan_done)})
    for trig in all_triggers:
        breakdown[trig] = dict(
            requested=sum(e.get('trigger') == trig for e in replan_reqs),
            completed=sum(e.get('trigger') == trig for e in replan_done),
            found=sum(e.get('trigger') == trig and e.get('found') is True for e in replan_done),
        )
    wall_vals = [float(e['wall_s']) for e in replan_done if e.get('wall_s') is not None]
    return dict(
        present=True,
        replans_total=len(replan_done),
        replans_requested=len(replan_reqs),
        replans_found=len(replan_found),
        startup_replan_requested=len(startup_reqs),
        startup_replan_found=bool(startup_found),
        occupied_invalidations=len(occ_inv),
        stall_2s_triggers=len(stall_2s),
        route_hints_published=len(hints),
        route_hints_consumed=int(route_hints_consumed),
        route_hints_csv_matched=consumed_from_csv,
        max_waypoint_index=max((int(e.get('waypoint_index', 0)) for e in hints), default=0),
        max_reached_index=max((int(e.get('reached_index', 0)) for e in (*hints, *handoffs)), default=0),
        handoff_events=len(handoffs),
        handoff_reasons=[e.get('handoff_reason') for e in handoffs],
        first_handoff_sim_s=handoffs[0].get('handoff_sim_s') if handoffs else None,
        nominal_forwarded_count=len(nominals),
        repair_interruptions_during_routing=len(repairs),
        runtime_error_count=len(runtime_errors),
        max_replan_wall_s=max(wall_vals) if wall_vals else None,
        triggers_breakdown=breakdown,
        bridge_trace_sha256=sha(trace_file),
    )


def _sample_route_poses(route_q, max_step_l2_rad=0.04):
    knots = [np.asarray(q, dtype=np.float64).reshape(7) for q in route_q]
    if not knots:
        return []
    samples = [np.ascontiguousarray(knots[0], dtype=np.float64)]
    for a, b in zip(knots[:-1], knots[1:]):
        dist = float(np.linalg.norm(b - a))
        steps = max(1, int(math.ceil(dist / max_step_l2_rad)))
        for s in range(1, steps + 1):
            frac = s / steps
            samples.append(np.ascontiguousarray(a + frac * (b - a), dtype=np.float64))
    return samples


def compute_viscdf_targets_on_route(folder, arm_ns, cutoff_ns, threshold_m=ROUTE_CORRIDOR_THRESH_M):
    """Compute fraction of VisCDF viewpoint target points within <=0.10 m of active guidance route via FK."""
    from f3b_rrt_bridge_node import (
        DEFAULT_D1_GEOMETRY_SO,
        _load_d1_library_once,
        resolve_urdf_path,
    )

    folder = Path(folder)
    trace_file = folder / 'viscdf_audit/f3b_bridge.jsonl'
    selected_rows = []
    for p in sorted((folder / 'viscdf_audit').glob('selected_*.jsonl')):
        for r in lines(p):
            t = r.get('ros_ns')
            if t is not None and arm_ns <= int(t) <= cutoff_ns:
                selected_rows.append(r)
    selected_rows.sort(key=lambda r: int(r['ros_ns']))

    emission_count = 0
    for p in sorted((folder / 'viscdf_audit').glob('target_emissions_*.jsonl')):
        for r in lines(p):
            if r.get('kind') == 'enrolled':
                continue
            t = r.get('ros_ns')
            if t is not None and arm_ns <= int(t) <= cutoff_ns:
                emission_count += 1

    if not trace_file.is_file():
        return dict(
            bridge_trace_present=False,
            threshold_m=float(threshold_m),
            total_selections=len(selected_rows),
            target_emissions=emission_count,
            total_target_points=sum(len(r.get('points') or []) for r in selected_rows),
            viscdf_targets_on_route_ratio=None,
            routing_targets_on_route_ratio=None,
        )

    bridge_events = lines(trace_file)
    routes = []
    handoff_ns_list = []
    for e in bridge_events:
        if e.get('event') == 'replan_completed' and e.get('found') is True and e.get('route_q'):
            routes.append(
                dict(
                    ros_ns=int(e.get('ros_ns', 0)),
                    replan_idx=int(e.get('replan_idx', -1)),
                    trigger=e.get('trigger'),
                    route_q=e['route_q'],
                )
            )
        elif e.get('event') == 'handoff_to_nominal':
            handoff_ns_list.append(int(e.get('handoff_ros_ns') or e.get('ros_ns', 0)))
    routes.sort(key=lambda r: r['ros_ns'])
    handoff_ns_list.sort()

    if not selected_rows or not routes:
        return dict(
            bridge_trace_present=True,
            threshold_m=float(threshold_m),
            routes_available=len(routes),
            total_selections=len(selected_rows),
            target_emissions=emission_count,
            total_target_points=sum(len(r.get('points') or []) for r in selected_rows),
            points_within_005m=0,
            points_within_010m=0,
            points_within_015m=0,
            viscdf_targets_on_route_ratio=None,
            routing_selections=0,
            routing_target_points=0,
            routing_points_within_010m=0,
            routing_targets_on_route_ratio=None,
            min_dist_m_median=None,
            min_dist_m_p90=None,
            min_dist_m_max=None,
            per_selection=[],
        )

    lib, _ = _load_d1_library_once(DEFAULT_D1_GEOMETRY_SO, resolve_urdf_path())
    sampled_cache = {}

    def get_samples(replan_idx, route_q):
        if replan_idx not in sampled_cache:
            sampled_cache[replan_idx] = _sample_route_poses(route_q)
        return sampled_cache[replan_idx]

    all_dists = []
    routing_dists = []
    routing_selections = 0
    per_selection = []

    for sel in selected_rows:
        sel_ns = int(sel['ros_ns'])
        pts = np.ascontiguousarray(np.asarray(sel.get('points') or [], dtype=np.float64).reshape(-1, 3))
        if len(pts) == 0:
            continue
        prior_routes = [rt for rt in routes if rt['ros_ns'] <= sel_ns]
        if prior_routes:
            active_rt = prior_routes[-1]
            handed_off_before_sel = any(active_rt['ros_ns'] <= h_ns <= sel_ns for h_ns in handoff_ns_list)
            in_routing = not handed_off_before_sel
        else:
            active_rt = routes[0]
            in_routing = False

        q_samples = get_samples(active_rt['replan_idx'], active_rt['route_q'])
        min_d = np.full(len(pts), np.inf, dtype=np.float64)
        d_buf = np.empty(len(pts), dtype=np.float32)
        owner_buf = np.empty(len(pts), dtype=np.int32)
        for q_s in q_samples:
            if lib.d1_centers(q_s, pts, len(pts), d_buf, owner_buf):
                raise RuntimeError(lib.d1_error().decode())
            np.minimum(min_d, d_buf.astype(np.float64), out=min_d)

        dists_list = [float(x) for x in min_d]
        all_dists.extend(dists_list)
        if in_routing:
            routing_selections += 1
            routing_dists.extend(dists_list)
        per_selection.append(
            dict(
                ros_ns=sel_ns,
                n_points=len(pts),
                within_010m=int(sum(x <= threshold_m for x in dists_list)),
                min_dist_m=float(min(dists_list)),
                max_dist_m=float(max(dists_list)),
                in_routing_phase=bool(in_routing),
                active_replan_idx=active_rt['replan_idx'],
            )
        )

    total_pts = len(all_dists)
    within_005 = int(sum(x <= 0.05 for x in all_dists))
    within_010 = int(sum(x <= threshold_m for x in all_dists))
    within_015 = int(sum(x <= 0.15 for x in all_dists))
    rt_pts = len(routing_dists)
    rt_within_010 = int(sum(x <= threshold_m for x in routing_dists))

    return dict(
        bridge_trace_present=True,
        fk_geometry='d1_geometry.so (Pinocchio 21 moving-body collision primitives, dense 0.04 rad route interpolation)',
        threshold_m=float(threshold_m),
        routes_available=len(routes),
        total_selections=len(selected_rows),
        target_emissions=emission_count,
        total_target_points=total_pts,
        points_within_005m=within_005,
        points_within_010m=within_010,
        points_within_015m=within_015,
        viscdf_targets_on_route_ratio=(within_010 / total_pts) if total_pts > 0 else None,
        routing_selections=routing_selections,
        routing_target_points=rt_pts,
        routing_points_within_010m=rt_within_010,
        routing_targets_on_route_ratio=(rt_within_010 / rt_pts) if rt_pts > 0 else None,
        min_dist_m_median=float(np.median(all_dists)) if all_dists else None,
        min_dist_m_p90=float(np.percentile(all_dists, 90)) if all_dists else None,
        min_dist_m_max=float(max(all_dists)) if all_dists else None,
        per_selection=per_selection,
    )


def p2_cpp_trigger_metrics(tag, private_dir, raw_run_dir=None, arm_ns=None, cutoff_ns=None):
    """Inspect planner/ROS logs for [P2_F3a], [P2_OCC_METRIC_QP], and summary CSV for P2 exhausted holds."""
    private = Path(private_dir)
    runtime = private / 'baseline/fixed/runtime'
    candidates = set()
    for path in (
        private / 'supervisor.log',
        *(runtime / 'logs').rglob('*.log'),
        *(runtime / 'outputs/cdf_model_ab' / f'{tag}_ros_logs').rglob('*.log'),
        *(private / 'baseline/runs').glob('*.log'),
    ):
        if path.is_file():
            candidates.add(path.resolve())

    f3a_count = 0
    f3a_samples = []
    qp_count = 0
    qp_modes = collections.Counter()
    qp_nl_ok = 0
    qp_nl_fail = 0
    qp_lip_ok = 0
    qp_lip_fail = 0
    qp_samples = []
    log_hits = collections.Counter()

    mode_re = re.compile(r'\[P2_OCC_METRIC_QP\]\s+mode=(\w+)')
    nl_re = re.compile(r'nl_ok=([01])')
    lip_re = re.compile(r'lip_ok=([01])')

    for log_path in sorted(candidates):
        try:
            text = log_path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        if '[P2_F3a]' not in text and '[P2_OCC_METRIC_QP]' not in text:
            continue
        for line in text.splitlines():
            if '[P2_F3a]' in line:
                f3a_count += 1
                log_hits[log_path.name] += 1
                if len(f3a_samples) < 3:
                    f3a_samples.append(line.strip()[:240])
            if '[P2_OCC_METRIC_QP]' in line:
                qp_count += 1
                log_hits[log_path.name] += 1
                m = mode_re.search(line)
                if m:
                    qp_modes[m.group(1)] += 1
                mn = nl_re.search(line)
                if mn:
                    if mn.group(1) == '1':
                        qp_nl_ok += 1
                    else:
                        qp_nl_fail += 1
                ml = lip_re.search(line)
                if ml:
                    if ml.group(1) == '1':
                        qp_lip_ok += 1
                    else:
                        qp_lip_fail += 1
                if len(qp_samples) < 3:
                    qp_samples.append(line.strip()[:240])

    # Inspect local_planner_summary.csv for P2 exhausted-hold events within [arm_ns, cutoff_ns]
    p2_hold_events = collections.Counter()
    if raw_run_dir is not None:
        lp_csv = Path(raw_run_dir) / 'local_planner_summary.csv'
        if lp_csv.is_file():
            with lp_csv.open(encoding='utf-8', errors='replace') as fh:
                for row in csv.DictReader(fh):
                    t_str = row.get('%time')
                    if not t_str:
                        continue
                    ts = int(t_str)
                    if arm_ns is not None and cutoff_ns is not None and not (arm_ns <= ts <= cutoff_ns):
                        continue
                    evt = dict(FIELD_RE.findall(row.get('field.data', '')))
                    ev_name = evt.get('event', '')
                    if ev_name.startswith('p2_occ_'):
                        p2_hold_events[ev_name] += 1

    return dict(
        logs_scanned=len(candidates),
        p2_f3a_active_count=int(f3a_count),
        p2_occ_metric_qp_count=int(qp_count),
        p2_occ_metric_qp_modes=dict(qp_modes),
        p2_occ_metric_qp_nl_ok=int(qp_nl_ok),
        p2_occ_metric_qp_nl_fail=int(qp_nl_fail),
        p2_occ_metric_qp_lip_ok=int(qp_lip_ok),
        p2_occ_metric_qp_lip_fail=int(qp_lip_fail),
        p2_occ_lipschitz_exhausted_hold_count=int(p2_hold_events.get('p2_occ_lipschitz_exhausted_hold', 0)),
        p2_occ_repair_candidate_wait_count=int(p2_hold_events.get('p2_occ_repair_candidate_replacement_wait', 0)),
        p2_occ_nonlinear_exhausted_hold_count=int(p2_hold_events.get('p2_occ_nonlinear_recheck_exhausted_hold', 0)),
        p2_occ_summary_events=dict(p2_hold_events),
        log_file_hits=dict(log_hits),
        f3a_samples=f3a_samples,
        qp_samples=qp_samples,
    )


def final_rejection_repeat_stats(raw_run_dir, arm_ns, cutoff_ns):
    """Compute total & gcdf_occupied final rejections, distinct candidates (<=0.01 rad L2), and repeated ratio."""
    raw = Path(raw_run_dir)
    ver_csv = raw / 'verification_outcome.csv'
    raw_csv = raw / 'raw_candidate_trajectory.csv'
    if not ver_csv.is_file():
        return dict(
            verification_outcome_present=False,
            total_final_rejections=0,
            gcdf_occupied_rejections=0,
            distinct_rejected_candidates=0,
            repeated_rejection_ratio=None,
            gcdf_occupied_distinct_candidates=0,
            gcdf_occupied_repeated_ratio=None,
            by_safety_gate={},
            unmatched_raw_stamps=0,
            dedup_metric='connected_components_terminal_l2_le_0.01_rad',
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

    total_rej = 0
    occ_rej = 0
    by_gate = collections.Counter()
    all_matched = []
    all_unmatched = 0
    occ_matched = []
    occ_unmatched = 0

    with ver_csv.open(encoding='utf-8', errors='replace') as fh:
        for row in csv.DictReader(fh):
            t_str = row.get('%time')
            if not t_str:
                continue
            ts = int(t_str)
            if not (arm_ns <= ts <= cutoff_ns):
                continue
            evt = dict(FIELD_RE.findall(row.get('field.data', '')))
            if evt.get('result') != 'safe':
                total_rej += 1
                gate = evt.get('safety_gate', 'unknown')
                by_gate[gate] += 1
                raw_st = evt.get('raw_candidate_stamp_ns')
                q_end = raw_terminals.get(int(raw_st)) if raw_st is not None else None
                if q_end is not None:
                    all_matched.append(q_end)
                else:
                    all_unmatched += 1
                if gate == 'gcdf_occupied':
                    occ_rej += 1
                    if q_end is not None:
                        occ_matched.append(q_end)
                    else:
                        occ_unmatched += 1

    all_clusters = cluster_terminal_l2(all_matched, thresh=DEDUP_RADIUS_RAD)
    occ_clusters = cluster_terminal_l2(occ_matched, thresh=DEDUP_RADIUS_RAD)
    distinct_all = len(all_clusters) + all_unmatched
    distinct_occ = len(occ_clusters) + occ_unmatched

    return dict(
        verification_outcome_present=True,
        total_final_rejections=int(total_rej),
        gcdf_occupied_rejections=int(occ_rej),
        distinct_rejected_candidates=int(distinct_all),
        repeated_rejection_ratio=((total_rej - distinct_all) / total_rej) if total_rej > 0 else None,
        matched_raw_trajectories=int(len(all_matched)),
        unmatched_raw_stamps=int(all_unmatched),
        cluster_sizes=[len(g) for g in all_clusters[:20]],
        gcdf_occupied_distinct_candidates=int(distinct_occ),
        gcdf_occupied_repeated_ratio=((occ_rej - distinct_occ) / occ_rej) if occ_rej > 0 else None,
        gcdf_occupied_cluster_sizes=[len(g) for g in occ_clusters[:20]],
        by_safety_gate=dict(by_gate),
        dedup_metric='connected_components_terminal_l2_le_0.01_rad',
    )


def p3_trigger_check(arm, folder, row, result, raw, private_dir):
    from query_role_counts import counts as query_counts

    folder = Path(folder)
    arm_ns = int(result['clock']['arm_clock_ns'])
    cutoff_ns = int(result['clock']['cutoff_ros_ns'])
    qual = read(folder / 'record_qualification.json')
    noleak = read(folder / 'NOLEAK.json')
    roles = query_counts(folder, arm_ns, cutoff_ns)
    hb = supervisor_backlog_stats(folder, arm_ns, cutoff_ns)
    p2_cpp = p2_cpp_trigger_metrics(folder.name, private_dir, raw_run_dir=raw, arm_ns=arm_ns, cutoff_ns=cutoff_ns)
    rej = final_rejection_repeat_stats(raw, arm_ns, cutoff_ns)
    bmetrics = f3b_bridge_metrics(folder, raw_run_dir=raw)
    bridge_traced = bool(noleak.get('f3b_bridge_traced'))

    backlog_ok = hb['supervisor_backlog_p99_ms'] is not None and hb['supervisor_backlog_p99_ms'] <= 200.0
    viscdf_selection_active = bool(roles.get('selection_VisCDF_queries', 0) > 0)
    viscdf_active = bool(
        viscdf_selection_active
        or roles.get('guidance_VisCDF_queries', 0) > 0
        or int(result.get('observation_count', 0)) > 0
    )

    if arm == 'F3ap':
        bridge_inactive = (not bridge_traced) and (not bmetrics['present']) and (bmetrics['replans_total'] == 0)
        if row.get('rehearsal'):
            passed = bool(
                qual.get('qualified')
                and noleak.get('qualified')
                and bridge_inactive
                and backlog_ok
                and viscdf_selection_active
                and p2_cpp['p2_f3a_active_count'] >= 1
                and p2_cpp['p2_occ_metric_qp_count'] > 0
            )
        else:
            passed = bool(
                qual.get('qualified')
                and noleak.get('qualified')
                and bridge_inactive
                and backlog_ok
                and p2_cpp['p2_f3a_active_count'] >= 1
            )
        return dict(
            kind="P3 F3a' (F3a P2 occupied-metric QP + R38 final-iter 0.015 rad trust-radius clamp; no guidance bridge)",
            passed=passed,
            record_qualified=bool(qual.get('qualified')),
            noleak_qualified=bool(noleak.get('qualified')),
            f3b_bridge_traced=bridge_traced,
            f3b_bridge_inactive=bridge_inactive,
            roles=roles,
            viscdf_active=viscdf_active,
            viscdf_selection_active=viscdf_selection_active,
            backlog=hb,
            f3b_bridge=bmetrics,
            p2_cpp=p2_cpp,
            rejection_stats=rej,
        )

    if arm == 'F3abp':
        on_route = compute_viscdf_targets_on_route(folder, arm_ns, cutoff_ns)
        if row.get('rehearsal'):
            passed = bool(
                qual.get('qualified')
                and noleak.get('qualified')
                and bridge_traced
                and backlog_ok
                and bmetrics['present']
                and bmetrics['startup_replan_found']
                and bmetrics['replans_found'] > 0
                and bmetrics['route_hints_consumed'] > 0
                and bmetrics['handoff_events'] >= 1
                and viscdf_active
                and p2_cpp['p2_f3a_active_count'] >= 1
                and p2_cpp['p2_occ_metric_qp_count'] > 0
            )
        else:
            passed = bool(
                qual.get('qualified')
                and noleak.get('qualified')
                and bridge_traced
                and backlog_ok
                and bmetrics['present']
                and p2_cpp['p2_f3a_active_count'] >= 1
            )
        return dict(
            kind="P3 F3ab' (F3a' P2 occupied-metric QP + F3b online optimistic RRT-Connect guidance bridge)",
            passed=passed,
            record_qualified=bool(qual.get('qualified')),
            noleak_qualified=bool(noleak.get('qualified')),
            f3b_bridge_traced=bridge_traced,
            roles=roles,
            viscdf_active=viscdf_active,
            viscdf_selection_active=viscdf_selection_active,
            backlog=hb,
            f3b_bridge=bmetrics,
            viscdf_targets_on_route=on_route,
            p2_cpp=p2_cpp,
            rejection_stats=rej,
        )

    raise RuntimeError(f'Unknown Round 38 P3 arm in trigger check: {arm}')


def p3_extra_fields(folder, row, result, raw, activated):
    from window_metrics35 import first_ten, seeing

    folder = Path(folder)
    arm_ns = int(result['clock']['arm_clock_ns'])
    d4 = read(OUT / 'VisCDF_online' / folder.name / 'D4.json')
    qual = read(folder / 'record_qualification.json')
    noleak_path = folder / 'NOLEAK.json'
    noleak_doc = read(noleak_path) if noleak_path.is_file() else {}
    hb = activated['backlog']
    return dict(
        round=38,
        p3_slot=row.get('p3_slot'),
        p3_block=row.get('p3_block'),
        p3_bucket=row.get('p3_bucket'),
        p3_layout_name=row.get('p3_layout_name'),
        repeat=row.get('formal_repeat', row.get('repeat')),
        layout=row.get('generated_scene_index'),
        arm=row.get('user_stack'),
        intended_band=row.get('channel_intended_band'),
        diagnostic_only=False,
        rehearsal=bool(row.get('rehearsal')),
        selected_sensor_3s=seeing(d4),
        near_static_before_success_s=result.get('near_static_before_success_s'),
        longest_stagnation_before_success_s=result.get('longest_stagnation_before_success_s'),
        waiting_count=result.get('waiting_count'),
        final_distance_cm=result.get('final_distance_cm'),
        rtf_median=result.get('RTF_median'),
        rtf_min=result.get('RTF_min'),
        host_max_census_gap_s=(result.get('HOST') or {}).get('max_census_gap_s'),
        viscdf_roles=activated['roles'],
        record_qualified=bool(qual.get('qualified')),
        noleak_qualified=bool(noleak_doc.get('qualified')),
        f3b_bridge_traced=noleak_doc.get('f3b_bridge_traced'),
        f3b_bridge=activated.get('f3b_bridge'),
        viscdf_targets_on_route=activated.get('viscdf_targets_on_route'),
        p2_cpp=activated.get('p2_cpp'),
        rejection_stats=activated.get('rejection_stats'),
        trigger_passed=bool(activated.get('passed')),
        first_10_s=first_ten(
            (Path(raw) / 'local_planner_summary.csv').read_bytes(),
            (Path(raw) / 'candidate_vbc_summary.csv').read_bytes(),
            arm_ns,
        ),
        **hb,
    )


def retain_p3(tag, audit):
    retention = adapted(
        'window_retention',
        [("tag.startswith('c642r34')", "tag.startswith('c642r38')")],
        OUT=OUT,
        TMP=TMP,
    )
    retention.process(tag, audit, round_number=38, retire_private=True)


def postprocess(tag):
    ensure_namespace()
    ensure_ros_pythonpath()
    from p3_filter_history37 import enable as enable_p3_filter_history
    enable_p3_filter_history()

    def run_p3_trigger(folder, r, result, raw, active, summary, audit):
        activated = p3_trigger_check(r['user_stack'], folder, r, result, raw, active['folder'])
        summary.update(p3_extra_fields(folder, r, result, raw, activated))
        save(OUT / 'RESULTS' / f'{tag}.json', summary)
        save(OUT / 'TRIGGER' / f'{tag}.json', activated)
        save(audit / 'p3_trigger_audit.json', activated)
        bridge_trace = folder / 'viscdf_audit/f3b_bridge.jsonl'
        if bridge_trace.is_file():
            (audit / 'f3b_bridge.jsonl').write_bytes(bridge_trace.read_bytes())
        return activated

    m = adapted(
        'finalize34',
        [
            (
                "    save(OUT/'RESULTS'/f'{tag}.json',summary)\n"
                "    activated=trigger(r['user_stack'],tag,raw)\n"
                "    save(OUT/'TRIGGER'/f'{tag}.json',activated)\n"
                "    if r['rehearsal'] and not activated['passed']:\n"
                "        raise RuntimeError('Rehearsal does not demonstrate the new component')\n"
                "    audit=OUT/'decision_audit'/tag\n",
                "    audit=OUT/'decision_audit'/tag\n"
                "    audit.mkdir(parents=True,exist_ok=True)\n"
                "    activated=run_p3_trigger(folder,r,result,raw,active,summary,audit)\n"
                "    if r['rehearsal'] and not activated['passed']:\n"
                "        raise RuntimeError('Rehearsal does not demonstrate the new component')\n",
            ),
            (
                "    manifest=audit/'round34_retained_audit.json'",
                "    manifest=audit/'round38_retained_audit.json'",
            ),
            (
                "    import window_retention\n"
                "    window_retention.OUT,window_retention.TMP=OUT,TMP\n"
                "    process(tag,manifest,round_number=34,retire_private=True)",
                '    retain_p3(tag,manifest)',
            ),
            ("('R34_'+r['user_stack']+'.json')", "('R38_'+r['user_stack']+'.json')"),
            ("'R34_SCORED'", "'R38_P3_SCORED'"),
        ],
        OUT=OUT,
        TMP=TMP,
        run_p3_trigger=run_p3_trigger,
        retain_p3=retain_p3,
    )
    try:
        m.finish(tag)
    except Exception as exc:
        if (OUT / 'SAFETY/stop.json').exists() or (OUT / 'contact_stop.json').exists():
            save(
                OUT / 'P3/safety_stop.json',
                dict(tag=tag, wall_ns=time.time_ns(), beijing_time=beijing_now(), error=repr(exc)),
            )
        raise


def run_single(mode, cohort, index, attempt):
    ensure_namespace()
    if os.environ.get('CARE_ROUND38_NAMESPACE_ACTIVE') != '1':
        raise RuntimeError('Round 38 deployment namespace required')
    ensure_ros_pythonpath()
    check_safety_stops()
    verify_v8()
    verify_p3_registration(cohort)
    m = harness()
    m.require_scope()
    record, row = m.prep(cohort, index, attempt)
    tag = record['tag']
    arm = row['user_stack']
    if arm not in P3_ARMS:
        raise RuntimeError(f'Unexpected Round 38 P3 arm: {arm}')
    expected_prefixes = {'F3AP_RH': 'c642r38f3aprh', 'F3ABP_RH': 'c642r38f3abprh', 'P3_CONF': 'c642r38p3'}
    if not tag.startswith(expected_prefixes[cohort]):
        raise RuntimeError(f'Unexpected tag {tag} for cohort {cohort}')

    ec = read(OUT / 'windows' / tag / 'effective_controls.json')
    verify_arm_controls(arm, tag, record, ec)

    if mode == 'dry':
        import urdf_parser_py.urdf  # noqa: F401

        m.check_chain(record, row)
        runtime = Path(record['folder']) / 'baseline/fixed/runtime'
        native = read(OUT / 'c' / row['native_record'])
        for rel_bin in (
            'devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node',
            'devel/lib/care_collision_cdf/cpp_forbidden_voxel_gpu_shadow_node',
        ):
            installed = runtime / rel_bin
            assert installed.is_file(), f'{arm}: missing installed binary {installed}'
            assert sha(installed) == native['binaries'][rel_bin]['sha256'], (
                f'{arm}: installed binary SHA mismatch for {rel_bin}'
            )
        bridge_installed = runtime / 'src/egocentric_arm_planner/scripts/f3b_rrt_bridge_node.py'
        launch_installed = runtime / 'src/egocentric_arm_planner/launch/phase1_planner.launch'
        launch_txt = launch_installed.read_text(encoding='utf-8')
        if arm == 'F3abp':
            assert bridge_installed.is_file() and os.access(bridge_installed, os.X_OK), (
                f'{arm}: bridge script missing or not executable in private runtime'
            )
            assert 'receding_horizon_f3b_rrt_bridge' in launch_txt, (
                f'{arm}: phase1_planner.launch missing receding_horizon_f3b_rrt_bridge'
            )
        else:
            assert not bridge_installed.exists(), f'{arm}: unexpected f3b_rrt_bridge_node.py in F3ap runtime'
            assert 'receding_horizon_f3b_rrt_bridge' not in launch_txt, (
                f'{arm}: unexpected receding_horizon_f3b_rrt_bridge in F3ap launch file'
            )
        print(
            'R38_P3_DRY_PASS',
            cohort,
            f'slot={row.get("p3_slot")}',
            arm,
            tag,
            Path.cwd(),
            flush=True,
        )
    else:
        if not row.get('rehearsal'):
            verify_arm_qualification(row, record)
        check_no_orphan_sim_processes()
        try:
            p3_inherited_runner(m, row, tag).run(cohort, index, attempt)
        finally:
            save_launch_counts(m.launch_counts())
        print('R38_P3_LAUNCH_DONE', cohort, f'slot={row.get("p3_slot")}', arm, tag, flush=True)


def cleanup_dry_run_prep_dirs(tags):
    """Remove unstarted dry-run prep dirs cleanly so no stale prepared.json lingers."""
    starts_path = OUT / 'windows/starts.jsonl'
    started_tags = set()
    if starts_path.is_file():
        for line in starts_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                started_tags.add(json.loads(line).get('tag'))

    removed = []
    for tag in tags:
        if tag in started_tags:
            raise RuntimeError(f'Refusing to clean up started window tag: {tag}')
        for path in (
            OUT / 'windows' / tag,
            ROOT / '.runtime_tmp' / tag,
            OUT / 'contacts' / tag,
            OUT / 'windows/timing' / tag,
            OUT / 'decision_audit' / tag,
            OUT / 'VisCDF_online' / tag,
        ):
            if path.is_symlink() or path.is_file():
                path.unlink()
                removed.append(str(path))
            elif path.is_dir():
                shutil.rmtree(path)
                removed.append(str(path))
    return removed


def run_dual_dry_all():
    """Dual-directory (WT + ROOT) dry-run for F3AP_RH, F3ABP_RH, and 1 slot of each arm in P3_CONF + cleanup."""
    ensure_namespace()
    from register_windows import register
    from run_round11_b import tag_for

    verify_v8()
    for c in VALID_P3_COHORTS:
        verify_p3_registration(c)

    p3_rows = register('P3_CONF')
    first_by_arm = {}
    for idx, r in enumerate(p3_rows):
        arm = r['user_stack']
        if arm not in first_by_arm:
            first_by_arm[arm] = idx
    if set(first_by_arm) != set(P3_ARMS):
        raise RuntimeError(f'Missing arms in P3_CONF: {set(P3_ARMS) - set(first_by_arm)}')

    targets = [
        ('F3AP_RH', 0, 'F3ap'),
        ('F3ABP_RH', 0, 'F3abp'),
        ('P3_CONF', first_by_arm['F3ap'], 'F3ap'),
        ('P3_CONF', first_by_arm['F3abp'], 'F3abp'),
    ]
    starts_path = OUT / 'windows/starts.jsonl'
    started_tags = set()
    if starts_path.is_file():
        for line in starts_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                started_tags.add(json.loads(line).get('tag'))

    target_specs = []
    tags_to_clean = []
    for cohort, idx, arm in targets:
        row = register(cohort)[idx]
        att = 1
        while tag_for(row, att) in started_tags:
            att += 1
        tag = tag_for(row, att)
        target_specs.append((cohort, idx, arm, att, tag))
        tags_to_clean.append(tag)

    env = subprocess_env()
    for cwd in (WORKTREE, ROOT):
        script_arg = rel_self_script() if cwd == WORKTREE else str(CODE / 'p3_conf_run38.py')
        for cohort, idx, arm, att, _ in target_specs:
            subprocess.run(
                [
                    sys.executable,
                    '-Bu',
                    script_arg,
                    '--dry-run-single',
                    '--cohort',
                    cohort,
                    '--index',
                    str(idx),
                    '--attempt',
                    str(att),
                ],
                cwd=cwd,
                env=env,
                check=True,
            )

    receipts = []
    for cohort, idx, arm, att, tag in target_specs:
        wdir = OUT / 'windows' / tag
        wt_doc = read(wdir / 'dry_run_worktree.json')
        rt_doc = read(wdir / 'dry_run_root.json')
        ec = read(wdir / 'effective_controls.json')
        assert wt_doc.get('qualified') is True and wt_doc.get('simulator_started') is False
        assert rt_doc.get('qualified') is True and rt_doc.get('simulator_started') is False
        receipts.append(
            dict(
                cohort=cohort,
                index=idx,
                attempt=att,
                arm=arm,
                tag=tag,
                worktree_qualified=True,
                root_qualified=True,
                manifest_sha256=wt_doc['manifest_sha256'],
                CARE_P2_OCCUPIED_METRIC_QP=ec.get('CARE_P2_OCCUPIED_METRIC_QP'),
                CARE_F3B_GUIDANCE_ENABLED=ec.get('CARE_F3B_GUIDANCE_ENABLED'),
                CARE_F3B_TRACE_FILE=ec.get('CARE_F3B_TRACE_FILE'),
                OMP_NUM_THREADS=ec.get('OMP_NUM_THREADS'),
            )
        )

    removed_paths = cleanup_dry_run_prep_dirs(tags_to_clean)
    summary = dict(
        round=38,
        stage='P3_dual_dir_dry_run',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        qualified=True,
        simulator_started=False,
        lc_snapshot=read(OUT / 'LC/round38.json'),
        targets=receipts,
        cleaned_up_prep_dirs=True,
        removed_paths_count=len(removed_paths),
        removed_paths=removed_paths,
    )
    save(OUT / 'DK/r38_p3_dual_dry_run.json', summary)
    print(
        f'R38_P3_DUAL_DRY_ALL_PASS targets={len(receipts)} cleaned_paths={len(removed_paths)}',
        flush=True,
    )


def slot_is_done(tag):
    res = OUT / 'RESULTS' / f'{tag}.json'
    ret = OUT / 'DK/window_retention' / f'{tag}.json'
    if not res.is_file() or not ret.is_file():
        return False
    ret_doc = read(ret)
    if ret_doc.get('kept_originals'):
        return True
    core = OUT / 'paper_windows/round38' / f'{tag}.zip'
    return ret_doc.get('status') == 'raw_retirement_recorded' and core.is_file()


def tag_for_p3_row(r, attempt=1):
    sc = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd', 'nonblocking_box': 'n'}[r['scene']]
    stem = f"c6{10 + r['round']}{r['group'].lower()}{r['case']}{sc}{r['repeat']}"
    return stem + (f'retry{attempt - 1}' if attempt > 1 else '')


def resolve_done_tag(r, max_attempts=6):
    for att in range(1, max_attempts + 1):
        tag = tag_for_p3_row(r, att)
        if slot_is_done(tag):
            return tag
    return None


def write_p3_running_summary(stage_start_beijing, disk_tracker):
    rows = read(OUT / 'windows/preregistration_P3_CONF.json')['rows']

    completed = []
    per_arm_rows = {a: [] for a in P3_ARMS}
    for r in rows:
        tag = resolve_done_tag(r)
        if tag is None:
            continue
        res_path = OUT / 'RESULTS' / f'{tag}.json'
        ret_path = OUT / 'DK/window_retention' / f'{tag}.json'
        if not res_path.is_file() or not ret_path.is_file():
            continue
        res = read(res_path)
        ps = res.get('physical_safety') or {}
        rej = res.get('rejection_stats') or {}
        fb = res.get('f3b_bridge') or {}
        onr = res.get('viscdf_targets_on_route') or {}
        p2 = res.get('p2_cpp') or {}
        entry = dict(
            slot=r['p3_slot'],
            block=r['p3_block'],
            bucket=r['p3_bucket'],
            layout=r['generated_scene_index'],
            name=r['p3_layout_name'],
            repeat=r['formal_repeat'],
            arm=r['user_stack'],
            tag=tag,
            reached=bool(res.get('reached')),
            arrival_sim_s=res.get('arrival_sim_s'),
            min_goal_distance_cm=res.get('min_goal_distance_cm'),
            near_static_before_success_s=res.get('near_static_before_success_s'),
            failure=res.get('failure'),
            observations=res.get('observations'),
            real_object_min_m=ps.get('minimum_m'),
            unknown_min_m=ps.get('unknown_min_m'),
            contacts=ps.get('contacts'),
            supervisor_backlog_p99_ms=res.get('supervisor_backlog_p99_ms'),
            noleak_qualified=res.get('noleak_qualified'),
            record_qualified=res.get('record_qualified'),
            total_final_rejections=rej.get('total_final_rejections'),
            gcdf_occupied_rejections=rej.get('gcdf_occupied_rejections'),
            distinct_rejected_candidates=rej.get('distinct_rejected_candidates'),
            repeated_rejection_ratio=rej.get('repeated_rejection_ratio'),
            replans_total=fb.get('replans_total'),
            replans_found=fb.get('replans_found'),
            route_hints_consumed=fb.get('route_hints_consumed'),
            handoff_events=fb.get('handoff_events'),
            viscdf_targets_on_route_ratio=onr.get('viscdf_targets_on_route_ratio'),
            p2_occ_metric_qp_count=p2.get('p2_occ_metric_qp_count'),
            p2_occ_lipschitz_exhausted_hold_count=p2.get('p2_occ_lipschitz_exhausted_hold_count'),
            p2_occ_repair_candidate_wait_count=p2.get('p2_occ_repair_candidate_wait_count'),
        )
        completed.append(entry)
        per_arm_rows[r['user_stack']].append(entry)

    per_arm = {}
    for arm in P3_ARMS:
        ar = per_arm_rows[arm]
        arr_times = [x['arrival_sim_s'] for x in ar if x['reached'] and x['arrival_sim_s'] is not None]
        waits = [x['near_static_before_success_s'] for x in ar if x['near_static_before_success_s'] is not None]
        tot_rej = sum(int(x['total_final_rejections'] or 0) for x in ar)
        tot_dist = sum(int(x['distinct_rejected_candidates'] or 0) for x in ar)
        reals = [x['real_object_min_m'] for x in ar if x['real_object_min_m'] is not None]
        unks = [x['unknown_min_m'] for x in ar if x['unknown_min_m'] is not None]
        b99s = [x['supervisor_backlog_p99_ms'] for x in ar if x['supervisor_backlog_p99_ms'] is not None]
        buckets = {}
        for bk in ('hard_original', 'simple_dev', 'dev_c_variant'):
            sub = [x for x in ar if x['bucket'] == bk]
            buckets[bk] = dict(completed=len(sub), arrived=sum(1 for x in sub if x['reached']))
        per_arm[arm] = dict(
            completed=len(ar),
            arrived=sum(1 for x in ar if x['reached']),
            buckets=buckets,
            median_arrival_sim_s=statistics.median(arr_times) if arr_times else None,
            median_wait_s=statistics.median(waits) if waits else None,
            total_final_rejections=tot_rej,
            total_distinct_rejected_candidates=tot_dist,
            aggregate_repeated_rejection_ratio=((tot_rej - tot_dist) / tot_rej) if tot_rej > 0 else None,
            min_real_object_m=min(reals) if reals else None,
            min_unknown_m=min(unks) if unks else None,
            contacts=sum(int(x['contacts'] or 0) for x in ar),
            max_backlog_p99_ms=max(b99s) if b99s else None,
            noleak_passed=sum(1 for x in ar if x['noleak_qualified'] is True),
            record_qualified=sum(1 for x in ar if x['record_qualified'] is True),
            p2_occ_lipschitz_exhausted_holds=sum(
                int(x['p2_occ_lipschitz_exhausted_hold_count'] or 0) for x in ar
            ),
        )

    all_reals = [x['real_object_min_m'] for x in completed if x['real_object_min_m'] is not None]
    all_unks = [x['unknown_min_m'] for x in completed if x['unknown_min_m'] is not None]
    summary = dict(
        round=38,
        cohort='P3_CONF',
        stage_start_beijing=stage_start_beijing,
        updated_beijing=beijing_now(),
        completed_count=len(completed),
        total_slots=len(rows),
        remaining_count=len(rows) - len(completed),
        launch_counts=read(OUT / 'LC/round38.json'),
        safety_summary=dict(
            global_min_real_object_m=min(all_reals) if all_reals else None,
            global_min_unknown_m=min(all_unks) if all_unks else None,
            total_contacts=sum(int(x['contacts'] or 0) for x in completed),
            noleak_passed=sum(1 for x in completed if x['noleak_qualified'] is True),
            record_qualified=sum(1 for x in completed if x['record_qualified'] is True),
        ),
        disk=disk_tracker,
        per_arm=per_arm,
        windows=completed,
    )
    save(OUT / 'P3/p3_conf_summary.json', summary)
    return summary


def run_serial(cohort, start_slot=1, max_windows=None, attempt=1):
    ensure_namespace()
    from register_windows import register
    from run_round11_b import tag_for
    from workflow34 import stable_disk_after

    ensure_ros_pythonpath()
    check_safety_stops()
    verify_v8()
    verify_p3_registration(cohort)

    rows = register(cohort)
    is_formal = cohort == 'P3_CONF'
    summary_path = OUT / 'P3/p3_conf_summary.json'
    prev_summary = read(summary_path) if (is_formal and summary_path.is_file()) else {}
    stage_start_beijing = prev_summary.get('stage_start_beijing') or beijing_now()
    disk_tracker = dict(prev_summary.get('disk') or {})
    disk_tracker.setdefault('max_prelaunch_bytes', 0)
    disk_tracker.setdefault('peak_observed_bytes', 0)
    disk_tracker.setdefault('windows_retained_count', 0)

    env = subprocess_env()
    rel_script = rel_self_script()
    ran = 0
    for idx, row in enumerate(rows):
        slot = int(row.get('p3_slot', idx + 1))
        if is_formal and slot < start_slot:
            continue
        if max_windows is not None and ran >= max_windows:
            break
        done_tag = resolve_done_tag(row)
        if done_tag is not None:
            print(f'R38_P3_SKIP_DONE {cohort} slot={slot} {row["user_stack"]} {done_tag}', flush=True)
            continue
        att = attempt if ran == 0 else 1
        tag = tag_for(row, att)

        check_safety_stops()
        check_no_orphan_sim_processes()
        before = check_disk_gate(tag=tag)
        b_bytes = int(before['project_upper_bytes'])
        disk_tracker['max_prelaunch_bytes'] = max(disk_tracker['max_prelaunch_bytes'], b_bytes)
        disk_tracker['peak_observed_bytes'] = max(disk_tracker['peak_observed_bytes'], b_bytes)

        print(
            f'R38_P3_START {cohort} slot={slot} {row["user_stack"]} '
            f'layout={row["generated_scene_index"]}({row["p3_layout_name"]}) '
            f'{tag} disk_gb={b_bytes / 1e9:.3f} time={beijing_now()}',
            flush=True,
        )

        classified = OUT / 'windows' / tag / 'launch_classification.json'
        if not classified.exists():
            subprocess.run(
                [
                    sys.executable,
                    '-Bu',
                    rel_script,
                    '--launch-single',
                    '--cohort',
                    cohort,
                    '--index',
                    str(idx),
                    '--attempt',
                    str(att),
                ],
                cwd=WORKTREE,
                env=env,
                check=True,
            )

        mid = read(MONITOR)
        mid_bytes = int(mid.get('project_upper_bytes') or 0)
        disk_tracker['peak_observed_bytes'] = max(disk_tracker['peak_observed_bytes'], mid_bytes)
        if mid_bytes >= DISK_HARD_STOP_BYTES:
            check_disk_gate(tag=tag)

        cls_doc = read(classified)
        if cls_doc.get('arm_count') != 1:
            raise RuntimeError(f'Unarmed attempt requires explicit review: {tag} ({cls_doc})')

        subprocess.run(
            [sys.executable, '-Bu', rel_script, '--finish', tag],
            cwd=WORKTREE,
            env=env,
            check=True,
        )

        receipt_path = OUT / 'DK/window_retention' / f'{tag}.json'
        after = stable_disk_after(receipt_path.stat().st_mtime_ns, limit_s=90)
        a_bytes = int(after['project_upper_bytes'])
        disk_tracker['latest_post_window_bytes'] = a_bytes
        disk_tracker['peak_observed_bytes'] = max(disk_tracker['peak_observed_bytes'], a_bytes)
        disk_tracker['windows_retained_count'] += 1
        if a_bytes >= DISK_HARD_STOP_BYTES:
            check_disk_gate(tag=tag)

        save(
            OUT / 'DK/net_window' / f'{tag}.json',
            dict(
                round=38,
                cohort=cohort,
                slot=slot,
                arm=row['user_stack'],
                tag=tag,
                layout=row['generated_scene_index'],
                name=row['p3_layout_name'],
                before=before,
                mid=mid,
                after=after,
                bytes_delta=a_bytes - b_bytes,
                peak_window_bytes=max(b_bytes, mid_bytes, a_bytes),
                wall_ns=time.time_ns(),
                beijing_time=beijing_now(),
            ),
        )

        res_doc = read(OUT / 'RESULTS' / f'{tag}.json')
        ps = res_doc.get('physical_safety') or {}
        if (
            int(ps.get('contacts') or 0) > 0
            or (ps.get('unknown_min_m') is None or float(ps['unknown_min_m']) < 0.005)
            or (ps.get('minimum_m') is None or float(ps['minimum_m']) < 0.005)
        ):
            save(
                OUT / 'P3/safety_stop.json',
                dict(tag=tag, wall_ns=time.time_ns(), beijing_time=beijing_now(), physical_safety=ps),
            )
            raise RuntimeError(f'SAFETY HARD STOP on {tag}: {ps}')

        if is_formal:
            write_p3_running_summary(stage_start_beijing, disk_tracker)

        print(
            f'R38_P3_COMPLETE {cohort} slot={slot} {row["user_stack"]} {tag} '
            f'reached={res_doc.get("reached")} arr={res_doc.get("arrival_sim_s")} '
            f'unk_min={ps.get("unknown_min_m")} real_min={ps.get("minimum_m")} '
            f'contacts={ps.get("contacts")} disk_gb={a_bytes / 1e9:.3f} time={beijing_now()}',
            flush=True,
        )
        ran += 1


def main():
    ap = argparse.ArgumentParser(description="Round 38 P3 2-Arm Confirmation Runner (F3a' vs F3ab')")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--dry-run', action='store_true', help='Dual-dir dry-run for F3AP_RH, F3ABP_RH, and 2 P3_CONF arms + cleanup')
    group.add_argument('--dry-run-single', action='store_true', help='Single-dir dry-run (internal)')
    group.add_argument('--launch-single', action='store_true', help='Single-window live launch (internal)')
    group.add_argument('--rehearsal', choices=('F3ap', 'F3abp'), help="Run Scene 04 rehearsal for F3a' (F3ap) or F3ab' (F3abp)")
    group.add_argument('--formal', action='store_true', help='Run resumable 68-window P3_CONF cohort')
    group.add_argument('--finish', metavar='TAG', help='Postprocess, qualify, and retain a completed window')
    ap.add_argument('--cohort', choices=VALID_P3_COHORTS, default=None)
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--start-slot', type=int, default=1)
    ap.add_argument('--max-windows', type=int, default=None)
    ap.add_argument('--attempt', type=int, default=1)
    args = ap.parse_args()

    if args.rehearsal or args.formal:
        # Ensure waiting parent scheduler argv never contains "CAREPlanner/" (which host_monitor.py
        # classifies as an unowned project Python process because the child --launch-single is owner_pid).
        if 'CAREPlanner/' in sys.argv[0] or Path.cwd().resolve() != WORKTREE.resolve():
            os.chdir(WORKTREE)
            os.execv(sys.executable, [sys.executable, '-Bu', rel_self_script(), *sys.argv[1:]])

    if args.finish:
        postprocess(args.finish)
    elif args.dry_run:
        run_dual_dry_all()
    elif args.dry_run_single:
        run_single('dry', args.cohort or 'F3AP_RH', args.index, args.attempt)
    elif args.launch_single:
        run_single('launch', args.cohort or 'F3AP_RH', args.index, args.attempt)
    elif args.rehearsal:
        cohort = 'F3AP_RH' if args.rehearsal == 'F3ap' else 'F3ABP_RH'
        run_serial(cohort, start_slot=0, max_windows=1, attempt=args.attempt)
    elif args.formal:
        run_serial('P3_CONF', start_slot=args.start_slot, max_windows=args.max_windows, attempt=args.attempt)


if __name__ == '__main__':
    main()
