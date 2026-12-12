"""Round 36 P3 Resumable 4-Arm Synchronous Ablation Runner (F0L / AV-R / AV-G / AV-O3S)."""
import argparse
import collections
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parent
for _p in (CODE, CODE.parent / 'viscdf_round35', CODE.parent / 'viscdf_round34'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common36 import MONITOR, OUT, R34, R35, ROOT, TMP, V8, WORKTREE, read, save, sha
from reuse35 import adapted

BEIJING = timezone(timedelta(hours=8))
ROS_DIST_PACKAGES = '/opt/ros/noetic/lib/python3/dist-packages'
ARMS = ('F0L', 'AV-R', 'AV-G', 'AV-O3S')
EXPECTED_MANIFEST_PREFIX = {
    'F0L': ('native_F0L_scope2.json', '34d54e81'),
    'AV-R': ('native_AV-R_scope2.json', 'cc0d8d23'),
    'AV-G': ('native_AV-G_scope2.json', 'd932f360'),
    'AV-O3S': ('native_AV-O3S_scope2.json', 'e10b304c'),
}
DISK_LIMIT_BYTES = 100_000_000_000
DISK_RESERVE_BYTES = 14_000_000_000
DISK_MAX_PRELAUNCH_BYTES = DISK_LIMIT_BYTES - DISK_RESERVE_BYTES  # 86.0 GB


def beijing_now():
    return datetime.now(BEIJING).strftime('%Y-%m-%d %H:%M:%S %Z')


def ensure_ros_pythonpath():
    cur = [p for p in os.environ.get('PYTHONPATH', '').split(':') if p]
    if ROS_DIST_PACKAGES not in cur:
        cur.append(ROS_DIST_PACKAGES)
        os.environ['PYTHONPATH'] = ':'.join(cur)
    if ROS_DIST_PACKAGES not in sys.path:
        sys.path.append(ROS_DIST_PACKAGES)


def ensure_namespace():
    if os.environ.get('CARE_ROUND34_NAMESPACE_ACTIVE') != '1':
        os.environ['CARE_ROUND36_LAUNCH_CONFIG'] = str(TMP / 'bootstrap/config.json')
        from namespace36 import activate
        activate()


def subprocess_env():
    """Build explicit Round 36 namespace env so child processes work identically from WT or ROOT."""
    env = dict(os.environ)
    boot = TMP / 'bootstrap'
    env['CARE_ROUND36_LAUNCH_CONFIG'] = str(boot / 'config.json')
    py_parts = [
        str(boot),
        str(CODE),
        str(CODE.parent / 'viscdf_round35'),
        str(CODE.parent / 'viscdf_round34'),
        ROS_DIST_PACKAGES,
    ]
    existing = [p for p in env.get('PYTHONPATH', '').split(':') if p and p not in py_parts]
    env['PYTHONPATH'] = ':'.join(py_parts + existing)
    return env


def verify_v8():
    rows = read(V8)['outputs']
    if len(rows) != 94 or any(sha(r['file']) != r['sha256'] for r in rows):
        raise RuntimeError('Protected v8 file differs')
    save(OUT / 'DK/v8_verified.json', dict(qualified=True, files=len(rows), manifest_sha256=sha(V8)))


def verify_v9_manifest_intact():
    v9_path = OUT / 'PKG/v9/manifest.json'
    v9 = read(v9_path)
    rows = v9['outputs']
    if len(rows) != 104:
        raise RuntimeError(f'Expected 104 PKG/v9 outputs, got {len(rows)}')
    for r in rows:
        if sha(r['file']) != r['sha256']:
            raise RuntimeError(f'Protected PKG/v9 file changed: {r["name"]}')
    return len(rows)


def verify_order_revision(cohort):
    from register_windows import registration_file

    rev = read(OUT / 'DR/order_revision_r36.json')
    orig_path = OUT / 'DR/ablations_order.json'
    revised_path = OUT / 'DR/ablations_order_r36_revised.json'
    if sha(orig_path) != rev['original_order_sha256']:
        raise RuntimeError('Original ablations_order.json SHA mismatch')
    if sha(revised_path) != rev['revised_order_sha256']:
        raise RuntimeError('Revised ablations_order_r36_revised.json SHA mismatch')
    reg_path = registration_file(cohort)
    if sha(reg_path) != rev['preregistrations'][cohort]['sha256']:
        raise RuntimeError(f'Registered {cohort} preregistration SHA mismatch')
    for arm, (fname, prefix) in EXPECTED_MANIFEST_PREFIX.items():
        p = OUT / 'c' / fname
        h = sha(p)
        if not h.startswith(prefix) or h != rev['arm_manifests'][arm]['sha256']:
            raise RuntimeError(f'Frozen/registered arm manifest SHA mismatch for {arm}: {h}')
    return rev


def verify_arm_qualification(mode, record):
    arm = mode['user_stack']
    expected_manifest_sha = record['native_manifest_sha256']
    qual_map = {
        'AV-G': OUT / 'qualification/R36_AV-G.json',
        'AV-O3S': OUT / 'qualification/R36_AV-O3S.json',
        'AV-R': R35 / 'qualification/R35_AV-R.json',
        'F0L': R34 / 'qualification/R34_F0L.json',
    }
    rh = qual_map.get(arm)
    if rh is None or not rh.is_file():
        raise RuntimeError(f'Qualification receipt missing for {arm}: {rh}')
    doc = read(rh)
    if doc.get('qualified') is not True:
        raise RuntimeError(f'Actor qualification is not passed for {arm}: {rh}')
    if doc.get('native_manifest_sha256') != expected_manifest_sha:
        raise RuntimeError(
            f'Qualification manifest SHA mismatch for {arm}: {doc.get("native_manifest_sha256")} != {expected_manifest_sha}'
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
        OUT / 'ABL/safety_stop.json',
    ]
    active = [str(p) for p in stops if p.exists()]
    if active:
        raise RuntimeError('Safety stop is latched: ' + ', '.join(active))


def check_prelaunch_disk(tag):
    row = read(MONITOR)
    used = row.get('project_upper_bytes')
    if used is None or row.get('scan_error') is not None or row.get('pause_starts'):
        raise RuntimeError(f'Disk monitor unhealthy before {tag}: {row}')
    if used + DISK_RESERVE_BYTES > DISK_LIMIT_BYTES:
        stop_doc = dict(
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
            tag=tag,
            project_upper_bytes=used,
            limit_bytes=DISK_MAX_PRELAUNCH_BYTES,
            reason='P7.3 prelaunch disk gate violated (> 86.0 GB)',
            monitor=row,
        )
        save(OUT / 'ABL/disk_stop.json', stop_doc)
        raise RuntimeError(f'P7.3 Disk gate failed before {tag}: {used / 1e9:.3f} GB > 86.0 GB')
    return row


def harness():
    return adapted(
        'launcher34',
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            ("ledger['formal']>=65", "ledger['formal']>=148"),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=36"),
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


def enable_avr_o3s_provenance():
    mod = adapted(
        'avr_provenance35',
        [("mode=='AV-R'", "mode in ('AV-R','AV-O3S')")],
    )
    mod.enable()


def supervisor_backlog_stats(folder, arm_ns, cutoff_ns):
    import numpy as np

    hb_path = Path(folder) / 'supervisor_heartbeat.jsonl'
    if not hb_path.is_file():
        return dict(supervisor_samples=0, supervisor_backlog_p99_ms=None, supervisor_backlog_max_ms=None)
    hb_vals = [
        float(h['backlog_sim_s'])
        for h in (json.loads(line) for line in hb_path.read_text().splitlines() if line.strip())
        if h.get('ready') and arm_ns <= int(h['simulation_ns']) <= cutoff_ns
    ]
    if not hb_vals:
        return dict(supervisor_samples=0, supervisor_backlog_p99_ms=None, supervisor_backlog_max_ms=None)
    return dict(
        supervisor_samples=len(hb_vals),
        supervisor_backlog_p99_ms=float(np.percentile(hb_vals, 99)) * 1000.0,
        supervisor_backlog_max_ms=float(max(hb_vals)) * 1000.0,
    )


def arm_trigger_check(mode, folder, arm_ns, cutoff_ns):
    from query_role_counts import counts
    from window_metrics35 import random_trigger
    from avo3s_rehearsal36 import trigger_o3s

    folder = Path(folder)
    qual = read(folder / 'record_qualification.json')
    roles = counts(folder, arm_ns, cutoff_ns)
    if mode == 'F0L':
        return dict(
            kind='unchanged_frozen_F0L',
            roles=roles,
            passed=bool(qual['qualified']),
        )
    if mode == 'AV-G':
        return dict(
            kind='AV-G native geometry guidance and VisCDF candidate selection',
            roles=roles,
            passed=bool(qual['qualified'] and roles['guidance_VisCDF_queries'] == 0),
        )
    if mode == 'AV-R':
        rt = random_trigger(folder, arm_ns)
        rt['roles'] = roles
        rt['passed'] = bool(qual['qualified'] and rt['candidate_poses'] > 0 and roles['selection_VisCDF_queries'] == 0)
        return rt
    if mode == 'AV-O3S':
        t = trigger_o3s(folder, arm_ns, cutoff_ns)
        t['passed'] = bool(qual['qualified'] and t['passed'])
        return t
    raise RuntimeError(f'Unknown ablation arm: {mode}')


def abl_extra_fields(folder, row, result, raw):
    from window_metrics35 import first_ten, seeing

    folder = Path(folder)
    arm_ns = int(result['clock']['arm_clock_ns'])
    cutoff_ns = int(result['clock']['cutoff_ros_ns'])
    d4 = read(OUT / 'VisCDF_online' / folder.name / 'D4.json')
    qual = read(folder / 'record_qualification.json')
    noleak_path = folder / 'NOLEAK.json'
    noleak_doc = read(noleak_path) if noleak_path.is_file() else {}
    hb = supervisor_backlog_stats(folder, arm_ns, cutoff_ns)
    role_keys = (
        'selection_VisCDF_queries',
        'guidance_VisCDF_queries',
        'safety_VisCDF_queries',
        'measurement_VisCDF_queries',
        'warmup_VisCDF_queries',
        'unclassified_VisCDF_queries',
    )
    return dict(
        slot=row.get('slot'),
        repeat=row.get('formal_repeat', row.get('repeat')),
        layout=row.get('generated_scene_index'),
        family=row.get('family', row.get('source_scene')),
        variant=row.get('variant', row.get('channel_intended_band')),
        arm=row.get('user_stack'),
        intended_band=row.get('channel_intended_band'),
        diagnostic_only=False,
        rehearsal=False,
        selected_sensor_3s=seeing(d4),
        near_static_before_success_s=result.get('near_static_before_success_s'),
        longest_stagnation_before_success_s=result.get('longest_stagnation_before_success_s'),
        waiting_count=result.get('waiting_count'),
        final_distance_cm=result.get('final_distance_cm'),
        rtf_median=result.get('RTF_median'),
        rtf_min=result.get('RTF_min'),
        host_max_census_gap_s=(result.get('HOST') or {}).get('max_census_gap_s'),
        viscdf_roles={k: result.get(k) for k in role_keys if k in result},
        record_qualified=bool(qual.get('qualified')),
        noleak_qualified=bool(noleak_doc.get('qualified')),
        first_10_s=first_ten(
            (Path(raw) / 'local_planner_summary.csv').read_bytes(),
            (Path(raw) / 'candidate_vbc_summary.csv').read_bytes(),
            arm_ns,
        ),
        **hb,
    )


def retain_abl(tag, audit):
    retention = adapted(
        'window_retention',
        [("tag.startswith('c642r34')", "tag.startswith('c642r36')")],
        OUT=OUT,
        TMP=TMP,
    )
    retention.process(tag, audit, round_number=36, retire_private=True)


def check_first_avr_act(tag, row, activated, active):
    if row['user_stack'] != 'AV-R':
        return
    out_path = OUT / 'qualification/R36_AVR_first_window.json'
    if out_path.exists():
        return
    folder = OUT / 'windows' / tag
    qual = read(folder / 'record_qualification.json')
    noleak = read(folder / 'NOLEAK.json')
    cposes = int(activated.get('candidate_poses', 0))
    passed = bool(cposes > 0 and qual.get('qualified') and noleak.get('qualified'))
    proof = dict(
        qualified=passed,
        tag=tag,
        slot=row.get('slot'),
        layout=row.get('generated_scene_index'),
        arm='AV-R',
        random_sampling_candidate_poses=cposes,
        trigger=activated,
        noleak_qualified=bool(noleak.get('qualified')),
        record_qualified=bool(qual.get('qualified')),
        native_manifest_sha256=active['native_manifest_sha256'],
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
    )
    save(out_path, proof)
    if not passed:
        raise RuntimeError(
            f'ACT check failed on first AV-R formal window {tag}: candidate_poses={cposes}, '
            f'qual={qual.get("qualified")}, noleak={noleak.get("qualified")}'
        )
    print('R36_AVR_FIRST_WINDOW_ACT_PASS', tag, 'candidate_poses=', cposes, flush=True)


def postprocess(tag):
    ensure_ros_pythonpath()
    m = adapted(
        'finalize34',
        [
            (
                '    import finalize_window',
                '    enable_avr_o3s_provenance()\n    import finalize_window',
            ),
            (
                "    if r['user_stack']=='EtP':",
                "    summary.update(abl_extra_fields(folder,r,result,raw))\n    if r['user_stack']=='EtP':",
            ),
            (
                "    activated=trigger(r['user_stack'],tag,raw)",
                "    activated=arm_trigger_check(r['user_stack'],folder,result['clock']['arm_clock_ns'],result['clock']['cutoff_ros_ns'])\n"
                "    summary['trigger']=activated\n"
                "    save(OUT/'RESULTS'/f'{tag}.json',summary)\n"
                "    check_first_avr_act(tag,r,activated,active)",
            ),
            (
                "    manifest=audit/'round34_retained_audit.json'",
                "    manifest=audit/'round36_retained_audit.json'",
            ),
            (
                "    import window_retention\n"
                "    window_retention.OUT,window_retention.TMP=OUT,TMP\n"
                "    process(tag,manifest,round_number=34,retire_private=True)",
                '    retain_abl(tag,manifest)',
            ),
            ("('R34_'+r['user_stack']+'.json')", "('R36_'+r['user_stack']+'.json')"),
            ("'R34_SCORED'", "'R36_ABL_SCORED'"),
        ],
        OUT=OUT,
        TMP=TMP,
        enable_avr_o3s_provenance=enable_avr_o3s_provenance,
        abl_extra_fields=abl_extra_fields,
        arm_trigger_check=arm_trigger_check,
        check_first_avr_act=check_first_avr_act,
        retain_abl=retain_abl,
    )
    try:
        m.finish(tag)
    except Exception as exc:
        if (OUT / 'SAFETY/stop.json').exists() or (OUT / 'contact_stop.json').exists():
            save(
                OUT / 'ABL/safety_stop.json',
                dict(
                    tag=tag,
                    wall_ns=time.time_ns(),
                    beijing_time=beijing_now(),
                    error=repr(exc),
                ),
            )
        raise


def verify_arm_controls(arm, record, ec):
    assert ec.get('CARE_AV_SCOPE_VERSION') == '2', f'{arm}: scope version != 2'
    assert ec.get('CARE_BRAKE_AWARE_SIGNOFF') == 'false', f'{arm}: brake signoff active'
    assert ec.get('CARE_BRAKE_AWARE_MONITOR') == 'false', f'{arm}: brake monitor active'
    assert ec.get('CARE_STOP_OUTPUT_LATCH') == 'false', f'{arm}: stop latch active'
    assert ec.get('CARE_REALTIME_GLOBAL_STOP') == 'false', f'{arm}: realtime global stop active'
    assert ROS_DIST_PACKAGES in record['environment'].get('PYTHONPATH', ''), f'{arm}: missing ROS pythonpath'
    if arm == 'F0L':
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'false'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'false'
    elif arm == 'AV-R':
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'true'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'false'
    elif arm == 'AV-G':
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'false'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'true'
    elif arm == 'AV-O3S':
        expected_k = str(read(OUT / 'c/native_AV-O3S_scope2.json')['av_o3s_k'])
        assert expected_k == '4', f'AV-O3S expected K=4, got {expected_k}'
        assert ec.get('CARE_AV_RANDOM_VIEW') == 'true'
        assert ec.get('CARE_AV_GEOMETRIC_GUIDANCE') == 'false'
        assert ec.get('CARE_AV_O3S_ENABLED') == 'true'
        assert ec.get('CARE_AV_O3S_K') == expected_k
        assert ec.get('OMP_NUM_THREADS') == '1'
        assert Path(ec['CARE_ETP_NATIVE_CACHE']).is_dir()
    else:
        raise RuntimeError(f'Unexpected arm {arm}')


def run_single(mode, cohort, index, attempt):
    if os.environ.get('CARE_ROUND34_NAMESPACE_ACTIVE') != '1':
        raise RuntimeError('Round 36 deployment namespace required')
    ensure_ros_pythonpath()
    check_safety_stops()
    verify_v8()
    verify_order_revision(cohort)
    m = harness()
    m.require_scope()
    record, row = m.prep(cohort, index, attempt)
    tag = record['tag']
    arm = row['user_stack']
    if not tag.startswith('c642r36a') or arm not in ARMS:
        raise RuntimeError(f'Unexpected Round 36 ablation identity: {tag} / {arm}')
    verify_arm_qualification(row, record)
    if mode == 'dry':
        import urdf_parser_py.urdf  # noqa: F401

        m.check_chain(record, row)
        ec = read(OUT / 'windows' / tag / 'effective_controls.json')
        verify_arm_controls(arm, record, ec)
        print(
            'R36_ABL_DRY_PASS',
            cohort,
            f'slot={row["slot"]}',
            arm,
            tag,
            Path.cwd(),
            flush=True,
        )
    else:
        check_no_orphan_sim_processes()
        ec = read(OUT / 'windows' / tag / 'effective_controls.json')
        verify_arm_controls(arm, record, ec)
        m.inherited_runner(row, tag).run(cohort, index, attempt)
        save(OUT / 'LC/round36.json', m.launch_counts())
        print('R36_ABL_LAUNCH_DONE', cohort, f'slot={row["slot"]}', arm, tag, flush=True)


def run_dry_all_arms(repeat):
    cohort = f'ABL_R{repeat}'
    rows = read(OUT / 'windows' / f'preregistration_{cohort}.json')['rows']
    # Pick the first slot of each of the 4 arms
    first_by_arm = {}
    for idx, r in enumerate(rows):
        arm = r['user_stack']
        if arm not in first_by_arm:
            first_by_arm[arm] = idx
    if set(first_by_arm) != set(ARMS):
        raise RuntimeError(f'Missing arms in {cohort}: {set(ARMS) - set(first_by_arm)}')
    env = subprocess_env()
    for cwd in (WORKTREE, ROOT):
        for arm in ARMS:
            idx = first_by_arm[arm]
            subprocess.run(
                [
                    sys.executable,
                    '-Bu',
                    str(CODE / 'ablation_run36.py'),
                    '--dry-run-single',
                    '--repeat',
                    str(repeat),
                    '--index',
                    str(idx),
                    '--attempt',
                    '1',
                ],
                cwd=cwd,
                env=env,
                check=True,
            )
    print(f'R36_ABL_DUAL_DRY_ALL_PASS cohort={cohort} arms={list(ARMS)}', flush=True)


def slot_is_done(tag):
    res = OUT / 'RESULTS' / f'{tag}.json'
    ret = OUT / 'DK/window_retention' / f'{tag}.json'
    if not res.is_file() or not ret.is_file():
        return False
    ret_doc = read(ret)
    if ret_doc.get('kept_originals'):
        return True
    core = OUT / 'paper_windows/round36' / f'{tag}.zip'
    return ret_doc.get('status') == 'raw_retirement_recorded' and core.is_file()


def write_running_summary(repeat, stage_start_beijing, disk_tracker):
    cohort = f'ABL_R{repeat}'
    rows = read(OUT / 'windows' / f'preregistration_{cohort}.json')['rows']

    def tag_for_row(r):
        sc = {'baseline': 'e', 'height_clutter': 'h', 'detour_box': 'd', 'nonblocking_box': 'n'}[r['scene']]
        return f"c6{10 + r['round']}{r['group'].lower()}{r['case']}{sc}{r['repeat']}"

    completed_rows = []
    per_arm_rows = {a: [] for a in ARMS}
    for r in rows:
        tag = tag_for_row(r)
        res_path = OUT / 'RESULTS' / f'{tag}.json'
        ret_path = OUT / 'DK/window_retention' / f'{tag}.json'
        if not res_path.is_file() or not ret_path.is_file():
            continue
        res = read(res_path)
        ps = res.get('physical_safety') or {}
        s3 = res.get('selected_sensor_3s') or {}
        entry = dict(
            slot=r['slot'],
            index=r['index'],
            tag=tag,
            arm=r['user_stack'],
            layout=r['generated_scene_index'],
            family=r['family'],
            variant=r['variant'],
            reached=bool(res.get('reached')),
            arrival_sim_s=res.get('arrival_sim_s'),
            min_goal_distance_cm=res.get('min_goal_distance_cm'),
            last_progress_s=res.get('last_progress_s'),
            first_motion_s=res.get('first_motion_s'),
            last_hold_type=res.get('last_hold_type'),
            failure=res.get('failure'),
            observations=res.get('observations'),
            selected_sensor_3s=s3,
            near_static_before_success_s=res.get('near_static_before_success_s'),
            real_object_min_m=ps.get('minimum_m'),
            unknown_min_m=ps.get('unknown_min_m'),
            contacts=ps.get('contacts'),
            free_cells_intersecting_box=ps.get('free_cells_intersecting_box'),
            supervisor_backlog_p99_ms=res.get('supervisor_backlog_p99_ms'),
            host_max_census_gap_s=res.get('host_max_census_gap_s'),
            noleak_qualified=res.get('noleak_qualified'),
            record_qualified=res.get('record_qualified'),
        )
        completed_rows.append(entry)
        per_arm_rows[r['user_stack']].append(entry)

    per_arm = {}
    for arm in ARMS:
        ar = per_arm_rows[arm]
        arr_times = [x['arrival_sim_s'] for x in ar if x['reached'] and x['arrival_sim_s'] is not None]
        seen = sum((x['selected_sensor_3s'] or {}).get('seen', 0) for x in ar)
        obs = sum((x['selected_sensor_3s'] or {}).get('observed', 0) for x in ar)
        reals = [x['real_object_min_m'] for x in ar if x['real_object_min_m'] is not None]
        unks = [x['unknown_min_m'] for x in ar if x['unknown_min_m'] is not None]
        waits = [x['near_static_before_success_s'] for x in ar if x['near_static_before_success_s'] is not None]
        b99s = [x['supervisor_backlog_p99_ms'] for x in ar if x['supervisor_backlog_p99_ms'] is not None]
        holds = collections.Counter(x['last_hold_type'] for x in ar if x['last_hold_type'])
        fails = collections.Counter(x['failure'] for x in ar if x['failure'])
        per_arm[arm] = dict(
            completed=len(ar),
            arrivals=sum(1 for x in ar if x['reached']),
            arrival_rate=(sum(1 for x in ar if x['reached']) / len(ar)) if ar else None,
            median_arrival_sim_s=statistics.median(arr_times) if arr_times else None,
            selected_sensor_3s_seen=seen,
            selected_sensor_3s_observed=obs,
            selected_sensor_3s_rate=(seen / obs) if obs else None,
            min_real_object_m=min(reals) if reals else None,
            min_unknown_m=min(unks) if unks else None,
            contacts=sum(int(x['contacts'] or 0) for x in ar),
            max_free_cells_intersecting_box=max((int(x['free_cells_intersecting_box'] or 0) for x in ar), default=0),
            median_wait_s=statistics.median(waits) if waits else None,
            mean_wait_s=(sum(waits) / len(waits)) if waits else None,
            total_wait_s=sum(waits) if waits else 0.0,
            hold_counts=dict(holds),
            failure_counts=dict(fails),
            max_supervisor_backlog_p99_ms=max(b99s) if b99s else None,
            median_supervisor_backlog_p99_ms=statistics.median(b99s) if b99s else None,
            noleak_passed=sum(1 for x in ar if x['noleak_qualified'] is True),
            record_qualified=sum(1 for x in ar if x['record_qualified'] is True),
        )

    all_reals = [x['real_object_min_m'] for x in completed_rows if x['real_object_min_m'] is not None]
    all_unks = [x['unknown_min_m'] for x in completed_rows if x['unknown_min_m'] is not None]
    all_gaps = [x['host_max_census_gap_s'] for x in completed_rows if x['host_max_census_gap_s'] is not None]
    avr_act_path = OUT / 'qualification/R36_AVR_first_window.json'
    lc = read(OUT / 'LC/round36.json') if (OUT / 'LC/round36.json').is_file() else {}
    summary = dict(
        round=36,
        cohort=cohort,
        repeat=repeat,
        stage_start_beijing=stage_start_beijing,
        updated_beijing=beijing_now(),
        completed_count=len(completed_rows),
        total_slots=len(rows),
        remaining_count=len(rows) - len(completed_rows),
        launch_counts=lc,
        avr_first_window_act=read(avr_act_path) if avr_act_path.is_file() else None,
        safety_summary=dict(
            global_min_real_object_m=min(all_reals) if all_reals else None,
            global_min_unknown_m=min(all_unks) if all_unks else None,
            total_contacts=sum(int(x['contacts'] or 0) for x in completed_rows),
            noleak_passed=sum(1 for x in completed_rows if x['noleak_qualified'] is True),
            record_qualified=sum(1 for x in completed_rows if x['record_qualified'] is True),
            max_host_census_gap_s=max(all_gaps) if all_gaps else None,
        ),
        disk=disk_tracker,
        per_arm=per_arm,
        windows=completed_rows,
    )
    out_file = OUT / 'ABL' / f'repeat{repeat}_summary.json'
    save(out_file, summary)
    return summary


def run_serial(repeat, start_slot, max_windows, attempt):
    ensure_namespace()
    from register_windows import register
    from run_round11_b import tag_for
    from workflow34 import stable_disk_after

    cohort = f'ABL_R{repeat}'
    ensure_ros_pythonpath()
    check_safety_stops()
    verify_v8()
    verify_order_revision(cohort)

    rows = register(cohort)
    if len(rows) != 64:
        raise RuntimeError(f'Expected 64 rows in {cohort}, got {len(rows)}')

    summary_path = OUT / 'ABL' / f'repeat{repeat}_summary.json'
    prev_summary = read(summary_path) if summary_path.is_file() else {}
    stage_start_beijing = prev_summary.get('stage_start_beijing') or beijing_now()
    disk_tracker = dict(prev_summary.get('disk') or {})
    cleanup_path = OUT / 'DK/rehearsal_raw_cleanup_pre_abl.json'
    if cleanup_path.is_file():
        cdoc = read(cleanup_path)
        disk_tracker.setdefault('pre_cleanup_bytes', cdoc.get('disk_before_bytes'))
        disk_tracker.setdefault('post_cleanup_bytes', cdoc.get('disk_after_bytes'))
        disk_tracker.setdefault('cleanup_freed_bytes', cdoc.get('disk_freed_bytes'))
    disk_tracker.setdefault('max_prelaunch_bytes', 0)
    disk_tracker.setdefault('peak_observed_bytes', 0)
    disk_tracker.setdefault('max_record_gap_s_observed', 0.0)
    disk_tracker.setdefault('total_retention_private_freed_bytes', 0)
    disk_tracker.setdefault('total_retention_unlinked_logical_bytes', 0)
    disk_tracker.setdefault('windows_retained_count', 0)

    env = subprocess_env()
    ret_log = OUT / 'ABL/retention_log.jsonl'
    ret_log.parent.mkdir(parents=True, exist_ok=True)

    ran = 0
    for idx, row in enumerate(rows):
        slot = row['slot']
        if slot < start_slot:
            continue
        if max_windows is not None and ran >= max_windows:
            break
        att = attempt if (ran == 0 and slot == start_slot) else 1
        tag = tag_for(row, att)
        if slot_is_done(tag):
            print(f'R36_ABL_SKIP_DONE {cohort} slot={slot} ({idx+1}/64) {row["user_stack"]} {tag}', flush=True)
            continue

        check_safety_stops()
        check_no_orphan_sim_processes()
        before = check_prelaunch_disk(tag)
        b_bytes = int(before['project_upper_bytes'])
        disk_tracker['max_prelaunch_bytes'] = max(disk_tracker['max_prelaunch_bytes'], b_bytes)
        disk_tracker['peak_observed_bytes'] = max(disk_tracker['peak_observed_bytes'], b_bytes)
        disk_tracker['max_record_gap_s_observed'] = max(
            disk_tracker['max_record_gap_s_observed'],
            float(before.get('record_gap_s', 0.0)),
        )

        print(
            f'R36_ABL_START {cohort} slot={slot} ({idx+1}/64) {row["user_stack"]} '
            f'layout={row["generated_scene_index"]} {tag} disk_gb={b_bytes/1e9:.3f} '
            f'time={beijing_now()}',
            flush=True,
        )

        classified = OUT / 'windows' / tag / 'launch_classification.json'
        if not classified.exists():
            subprocess.run(
                [
                    sys.executable,
                    '-Bu',
                    str(CODE / 'ablation_run36.py'),
                    '--launch-single',
                    '--repeat',
                    str(repeat),
                    '--index',
                    str(idx),
                    '--attempt',
                    str(att),
                ],
                cwd=WORKTREE,
                env=env,
                check=True,
            )

        # Sample disk right after launch (captures near-peak before retention)
        mid = read(MONITOR)
        if mid.get('project_upper_bytes') is not None:
            disk_tracker['peak_observed_bytes'] = max(
                disk_tracker['peak_observed_bytes'], int(mid['project_upper_bytes'])
            )
        disk_tracker['max_record_gap_s_observed'] = max(
            disk_tracker['max_record_gap_s_observed'],
            float(mid.get('record_gap_s', 0.0)),
        )

        cls_doc = read(classified)
        if cls_doc.get('arm_count') != 1:
            raise RuntimeError(f'Unarmed attempt requires explicit review: {tag} ({cls_doc})')

        subprocess.run(
            [sys.executable, '-Bu', str(CODE / 'ablation_run36.py'), '--finish', tag],
            cwd=WORKTREE,
            env=env,
            check=True,
        )

        receipt_path = OUT / 'DK/window_retention' / f'{tag}.json'
        after = stable_disk_after(receipt_path.stat().st_mtime_ns, limit_s=90)
        a_bytes = int(after['project_upper_bytes'])
        disk_tracker['latest_post_window_bytes'] = a_bytes
        disk_tracker['peak_observed_bytes'] = max(disk_tracker['peak_observed_bytes'], a_bytes)
        disk_tracker['max_record_gap_s_observed'] = max(
            disk_tracker['max_record_gap_s_observed'],
            float(after.get('record_gap_s', 0.0)),
        )

        ret_doc = read(receipt_path)
        paper_ret_path = OUT / 'paper_retirement/round36' / f'{tag}.json'
        paper_ret_doc = read(paper_ret_path) if paper_ret_path.is_file() else {}
        priv_freed = int(ret_doc.get('private_allocated_bytes') or 0)
        unlinked_logical = int(paper_ret_doc.get('unlinked_logical_bytes') or 0)
        disk_tracker['total_retention_private_freed_bytes'] += priv_freed
        disk_tracker['total_retention_unlinked_logical_bytes'] += unlinked_logical
        disk_tracker['windows_retained_count'] += 1

        ret_entry = dict(
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
            cohort=cohort,
            slot=slot,
            arm=row['user_stack'],
            layout=row['generated_scene_index'],
            tag=tag,
            before_bytes=b_bytes,
            mid_bytes=int(mid.get('project_upper_bytes') or 0),
            after_bytes=a_bytes,
            bytes_delta=a_bytes - b_bytes,
            private_allocated_bytes=priv_freed,
            unlinked_logical_bytes=unlinked_logical,
            core_bytes=int(ret_doc.get('core_bytes') or 0),
            kept_originals=bool(ret_doc.get('kept_originals', False)),
            status=ret_doc.get('status'),
        )
        with ret_log.open('a') as f:
            f.write(json.dumps(ret_entry) + '\n')
            f.flush()

        save(
            OUT / 'DK/net_window' / f'{tag}.json',
            dict(
                cohort=cohort,
                slot=slot,
                arm=row['user_stack'],
                layout=row['generated_scene_index'],
                tag=tag,
                before=before,
                after=after,
                bytes_delta=a_bytes - b_bytes,
                private_allocated_bytes=priv_freed,
                unlinked_logical_bytes=unlinked_logical,
                wall_ns=time.time_ns(),
            ),
        )

        summary = write_running_summary(repeat, stage_start_beijing, disk_tracker)
        res = read(OUT / 'RESULTS' / f'{tag}.json')
        ps = res['physical_safety']
        print(
            f'R36_ABL_COMPLETE {cohort} slot={slot} ({summary["completed_count"]}/64) '
            f'{row["user_stack"]} {tag} reached={res["reached"]} '
            f't={res["arrival_sim_s"]} real_min={ps["minimum_m"]:.4f}m '
            f'unk_min={ps["unknown_min_m"]:.4f}m contacts={ps["contacts"]} '
            f'disk_gb={a_bytes/1e9:.3f} time={beijing_now()}',
            flush=True,
        )
        ran += 1

    # Always write final summary at end
    summary = write_running_summary(repeat, stage_start_beijing, disk_tracker)
    print(
        f'R36_ABL_BATCH_DONE {cohort} completed={summary["completed_count"]}/64 '
        f'ran_this_call={ran} time={beijing_now()}',
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description='Round 36 4-Arm Synchronous Ablation Runner')
    ap.add_argument('--repeat', type=int, choices=(1, 2), default=1)
    ap.add_argument('--dry-run', action='store_true', help='Dual-dir no-Gazebo dry-run across all 4 arms')
    ap.add_argument('--dry-run-single', action='store_true', help='Internal single-slot dry-run in current cwd')
    ap.add_argument('--launch-single', action='store_true', help='Internal single-slot live launch')
    ap.add_argument('--finish', metavar='TAG', help='Finalize, qualify, and retain a completed window')
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--start-slot', type=int, default=1)
    ap.add_argument('--max-windows', type=int, default=None)
    ap.add_argument('--attempt', type=int, default=1)
    args = ap.parse_args()

    cohort = f'ABL_R{args.repeat}'
    if args.finish:
        postprocess(args.finish)
    elif args.dry_run:
        run_dry_all_arms(args.repeat)
    elif args.dry_run_single:
        run_single('dry', cohort, args.index, args.attempt)
    elif args.launch_single:
        run_single('launch', cohort, args.index, args.attempt)
    else:
        run_serial(args.repeat, args.start_slot, args.max_windows, args.attempt)


if __name__ == '__main__':
    main()
