"""Round 37 P1 F0L-KMR runner: dry-run, Scene 04 rehearsal (KMR_RH), and 12 formal diagnostic windows (KMR)."""
import argparse
import collections
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
for _p in reversed((CODE, CODE.parent / 'viscdf_round36', CODE.parent / 'viscdf_round35', CODE.parent / 'viscdf_round34')):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common37 import (
    DISK_HARD_STOP_BYTES,
    DISK_LIMIT_BYTES,
    DISK_RESERVE_BYTES,
    FORMAL_LIMIT,
    MONITOR,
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
from reuse35 import adapted

ROS_DIST_PACKAGES = '/opt/ros/noetic/lib/python3/dist-packages'
VALID_KMR_COHORTS = ('KMR_RH', 'KMR')


def ensure_ros_pythonpath():
    cur = [p for p in os.environ.get('PYTHONPATH', '').split(':') if p]
    if ROS_DIST_PACKAGES not in cur:
        cur.append(ROS_DIST_PACKAGES)
        os.environ['PYTHONPATH'] = ':'.join(cur)
    if ROS_DIST_PACKAGES not in sys.path:
        sys.path.append(ROS_DIST_PACKAGES)


def ensure_namespace():
    if os.environ.get('CARE_ROUND37_NAMESPACE_ACTIVE') != '1':
        os.environ['CARE_ROUND37_LAUNCH_CONFIG'] = str(TMP / 'bootstrap/config.json')
        from namespace37 import activate
        activate()


def subprocess_env():
    """Build explicit Round 37 namespace env so child processes work identically from WT or ROOT."""
    env = dict(os.environ)
    boot = TMP / 'bootstrap'
    env['CARE_ROUND37_LAUNCH_CONFIG'] = str(boot / 'config.json')
    env.pop('CARE_ROUND36_LAUNCH_CONFIG', None)
    py_parts = [
        str(boot),
        str(CODE),
        str(CODE.parent / 'viscdf_round36'),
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


def verify_kmr_registration(cohort):
    from register_windows import registration_file

    reg_path = registration_file(cohort)
    dr = read(OUT / 'DR/kmr_order_registration.json')
    key = 'preregistration_KMR_RH_sha256' if cohort == 'KMR_RH' else 'preregistration_KMR_sha256'
    if sha(reg_path) != dr[key]:
        raise RuntimeError(f'Registered Round 37 {cohort} manifest SHA mismatch')
    if sha(OUT / 'c/native_F0L_KMR.json') != dr['native_F0L_KMR_sha256']:
        raise RuntimeError('Registered Round 37 native_F0L_KMR.json SHA mismatch')
    return dr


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
                "        raise RuntimeError('Round 37 disk gate (<=92 GB prelaunch / 98 GB hard stop) stops launches')",
            ),
            ("ledger['formal']>=65", f"ledger['formal']>={FORMAL_LIMIT}"),
            ("('R34_'+mode['user_stack']+'.json')", "('R37_'+mode['user_stack']+'.json')"),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=37"),
            (
                '        from km_prearm import install, verify_live',
                '        from kmr_qualification37 import known_prearm37\n'
                '        module=known_prearm37()\n'
                '        install,verify_live=module.install,module.verify_live',
            ),
            ('        from km_records import enable', '        from kmr_qualification37 import enable'),
            (
                "            controls['environment']['CARE_GEOMETRY_LIBRARY']=str(observer_file)\n"
                "            save(OUT/'windows'/tag/'effective_controls.json',controls['environment'])",
                "            controls['environment']['CARE_GEOMETRY_LIBRARY']=str(observer_file)\n"
                "            if row.get('kmr_route_diagnostic'):\n"
                "                controls['environment']['CARE_KMR_ROUTE_ENABLED']='true'\n"
                "                controls['environment']['CARE_KMR_ROUTE_FILE']=row['kmr_route_file']\n"
                "                controls['environment']['CARE_KMR_TRACE_FILE']=str(OUT/'windows'/tag/'viscdf_audit/kmr_bridge.jsonl')\n"
                "            save(OUT/'windows'/tag/'effective_controls.json',controls['environment'])",
            ),
        ],
        OUT=OUT,
    )


def prep_kmr(m, cohort, index, attempt):
    from register_windows import register
    from run_round11_b import tag_for

    row = register(cohort)[index]
    tag = tag_for(row, attempt)
    if row.get('user_stack') != 'F0L-KMR' or not row.get('kmr_route_diagnostic'):
        raise RuntimeError(f'kmr_run37 only accepts F0L-KMR rows, got {row.get("user_stack")}')
    route_file = Path(row['kmr_route_file'])
    if not route_file.is_file() or sha(route_file) != row['kmr_route_sha256']:
        raise RuntimeError(f'KM-R route file missing or SHA mismatch: {route_file}')
    os.environ['CARE_KMR_ROUTE_ENABLED'] = 'true'
    os.environ['CARE_KMR_ROUTE_FILE'] = str(route_file)
    os.environ['CARE_KMR_TRACE_FILE'] = str(OUT / 'windows' / tag / 'viscdf_audit/kmr_bridge.jsonl')
    record, row = m.prep(cohort, index, attempt)
    ec = read(OUT / 'windows' / tag / 'effective_controls.json')
    if (
        ec.get('CARE_KMR_ROUTE_ENABLED') != 'true'
        or ec.get('CARE_KMR_ROUTE_FILE') != str(route_file)
        or ec.get('CARE_KMR_TRACE_FILE') != str(OUT / 'windows' / tag / 'viscdf_audit/kmr_bridge.jsonl')
    ):
        raise RuntimeError('KM-R route bridge controls were not persisted into effective_controls.json')
    return record, row


def kmr_inherited_runner(m, row, tag):
    import file_probe29
    from kmr_qualification37 import review_noleak_kmr

    orig_review = file_probe29.review
    module = m.inherited_runner(row, tag)

    def wrapped_review(traced_tag, armed=False):
        if traced_tag != tag:
            raise RuntimeError('Trace result belongs to a different window')
        return review_noleak_kmr(traced_tag, armed=armed, base_review=orig_review)

    file_probe29.review = wrapped_review
    return module


def first_10s_extended(raw_dir, arm_ns):
    from window_metrics35 import first_ten, rows

    raw = Path(raw_dir)
    end = arm_ns + 10_000_000_000
    local_bytes = (raw / 'local_planner_summary.csv').read_bytes()
    cand_vbc_bytes = (raw / 'candidate_vbc_summary.csv').read_bytes()
    metrics = first_ten(local_bytes, cand_vbc_bytes, arm_ns)
    published = sum(r.get('event') == 'candidate_published' for r in rows(local_bytes, arm_ns, end))
    verification = collections.Counter()
    ver_csv = raw / 'verification_outcome.csv'
    if ver_csv.is_file():
        for row in rows(ver_csv.read_bytes(), arm_ns, end):
            if row.get('result') != 'safe':
                verification[f"{row.get('result', 'missing')}:{row.get('safety_gate', 'unpublished')}"] += 1
    admission = collections.Counter()
    adm_csv = raw / 'candidate_admission_status.csv'
    if adm_csv.is_file():
        for row in rows(adm_csv.read_bytes(), arm_ns, end):
            if row.get('admission_stage') == 'rejected':
                admission[row.get('reason', 'unpublished')] += 1
    metrics.update(
        cdf_requests=metrics.get('candidate_proposals', 0),
        candidates_published=published,
        final_verification_rejections=dict(verification),
        transport_admission_rejections=dict(admission),
    )
    return metrics


def kmr_extra_fields(folder, row, result, raw):
    from kmr_qualification37 import bridge_metrics, gcdf_occupied_rejection_stats, lines
    from window_metrics35 import seeing

    folder = Path(folder)
    arm_ns = int(result['clock']['arm_clock_ns'])
    cutoff_ns = int(result['clock']['cutoff_ros_ns'])
    outcome = read(OUT / 'VisCDF_online' / folder.name / 'D4.json')
    bmetrics = bridge_metrics(folder, raw_run_dir=raw)
    gcdf_occ = gcdf_occupied_rejection_stats(raw, arm_ns, cutoff_ns)
    handoff_ros_ns = bmetrics.get('handoff_ros_ns')

    selection_ros_ns = []
    for p in sorted((folder / 'viscdf_audit').glob('selected_*.jsonl')):
        for r in lines(p):
            t = r.get('ros_ns')
            if t is not None and arm_ns <= int(t) <= cutoff_ns:
                selection_ros_ns.append(int(t))
    selections_during_routing = (
        sum(1 for t in selection_ros_ns if t < int(handoff_ros_ns))
        if handoff_ros_ns is not None
        else len(selection_ros_ns)
    )
    route_interrupted = bool(bmetrics['repair_interruptions_during_routing'] > 0 or selections_during_routing > 0)

    qual_file = folder / 'KMR37_qualification.json'
    qual_doc = read(qual_file) if qual_file.is_file() else {}
    rule7 = qual_doc.get('rule7', {})

    return dict(
        round=37,
        intended_band=row.get('channel_intended_band'),
        repeat=row['formal_repeat'],
        diagnostic_only=True,
        not_a_candidate=True,
        rehearsal=bool(row['rehearsal']),
        kmr_block=row.get('kmr_block'),
        kmr_layout_name=row.get('kmr_layout_name'),
        kmr_route_rule=row.get('kmr_route_rule'),
        kmr_route_truncated=bool(row.get('kmr_route_truncated')),
        kmr_route_file=row.get('kmr_route_file'),
        kmr_route_sha256=row.get('kmr_route_sha256'),
        selected_sensor_3s=seeing(outcome),
        first_10_s=first_10s_extended(raw, arm_ns),
        gcdf_occupied_rejections=gcdf_occ,
        viewpoint_selection_count=int(result['observation_count']),
        selections_during_routing=int(selections_during_routing),
        route_interrupted_by_viewpoint_selection=route_interrupted,
        kmr_bridge=dict(
            bmetrics,
            selections_during_routing=int(selections_during_routing),
            route_interrupted_by_viewpoint_selection=route_interrupted,
        ),
        kmr_qualification=dict(
            qualified=bool(qual_doc.get('qualified')),
            backlog_p99_ms=qual_doc.get('backlog_p99_ms'),
            backlog_max_ms=qual_doc.get('backlog_max_ms'),
            supervisor_samples=qual_doc.get('supervisor_samples'),
            sensor_gate_invalid=qual_doc.get('sensor_gate_invalid'),
            sensor_gate_rays_forwarded=qual_doc.get('sensor_gate_rays_forwarded'),
            rule7_passed=bool(rule7.get('rule7_passed')),
            route_open_count_total=rule7.get('route_open_count_total'),
            planner_route_opens=rule7.get('planner_route_opens'),
            runtime_route_opens=rule7.get('runtime_route_opens'),
            forbidden_scene_world_lattice_opens=rule7.get('forbidden_scene_world_lattice_opens'),
            KMR37_qualification_sha256=sha(qual_file) if qual_file.is_file() else None,
        ),
    )


def kmr_trigger(folder, row, raw):
    from kmr_qualification37 import bridge_metrics, rehearsal_trigger_check

    if row.get('rehearsal'):
        return rehearsal_trigger_check(folder)
    bmetrics = bridge_metrics(folder, raw_run_dir=raw)
    qual = read(Path(folder) / 'KMR37_qualification.json')
    return dict(
        kind='F0L-KMR formal diagnostic window (Round 37 fix 4)',
        passed=bool(qual.get('qualified') and qual.get('rule7', {}).get('rule7_passed')),
        qualified=bool(qual.get('qualified')),
        rule7_passed=bool(qual.get('rule7', {}).get('rule7_passed')),
        **bmetrics,
    )


def retain_kmr(tag, audit):
    retention = adapted('window_retention', [("tag.startswith('c642r34')", "tag.startswith('c642r37')")], OUT=OUT, TMP=TMP)
    retention.process(tag, audit, round_number=37, retire_private=True)


def postprocess(tag):
    ensure_namespace()
    ensure_ros_pythonpath()
    m = adapted(
        'finalize34',
        [
            ('        from km_records import enable', '        from kmr_qualification37 import enable'),
            (
                "    if r['user_stack']=='EtP':",
                "    summary.update(kmr_extra_fields(folder,r,result,raw))\n    if r['user_stack']=='EtP':",
            ),
            (
                "    activated=trigger(r['user_stack'],tag,raw)",
                "    activated=kmr_trigger(folder,r,raw)",
            ),
            (
                "    manifest=audit/'round34_retained_audit.json'",
                "    kmr_proof=folder/'KMR37_qualification.json'\n"
                "    save(audit/'KMR37_qualification.json',read(kmr_proof))\n"
                "    bridge_trace=folder/'viscdf_audit/kmr_bridge.jsonl'\n"
                "    if bridge_trace.is_file():\n"
                "        (audit/'kmr_bridge.jsonl').write_bytes(bridge_trace.read_bytes())\n"
                "    manifest=audit/'round37_retained_audit.json'",
            ),
            (
                "    import window_retention\n"
                "    window_retention.OUT,window_retention.TMP=OUT,TMP\n"
                "    process(tag,manifest,round_number=34,retire_private=True)",
                '    retain_kmr(tag,manifest)',
            ),
            ("('R34_'+r['user_stack']+'.json')", "('R37_'+r['user_stack']+'.json')"),
            ("'R34_SCORED'", "'R37_SCORED'"),
        ],
        OUT=OUT,
        TMP=TMP,
        kmr_extra_fields=kmr_extra_fields,
        kmr_trigger=kmr_trigger,
        retain_kmr=retain_kmr,
    )
    m.finish(tag)


def run_single(mode, cohort, index, attempt):
    ensure_namespace()
    if os.environ.get('CARE_ROUND37_NAMESPACE_ACTIVE') != '1':
        raise RuntimeError('Round 37 deployment namespace required')
    ensure_ros_pythonpath()
    verify_v8()
    verify_kmr_registration(cohort)
    m = harness()
    m.require_scope()
    record, row = prep_kmr(m, cohort, index, attempt)
    tag = record['tag']
    expected_prefix = 'c642r37rhkr' if cohort == 'KMR_RH' else 'c642r37kmr'
    if not tag.startswith(expected_prefix) or row['user_stack'] != 'F0L-KMR':
        raise RuntimeError(f'Unexpected Round 37 KM-R run identity: {tag} / {row["user_stack"]}')
    if mode == 'dry':
        import urdf_parser_py.urdf  # noqa: F401

        m.check_chain(record, row)
        ec = read(OUT / 'windows' / tag / 'effective_controls.json')
        assert ec['CARE_KMR_ROUTE_ENABLED'] == 'true'
        assert ec['CARE_KMR_ROUTE_FILE'] == row['kmr_route_file']
        assert ec['CARE_KMR_TRACE_FILE'] == str(OUT / 'windows' / tag / 'viscdf_audit/kmr_bridge.jsonl')
        assert Path(ec['CARE_R34_KM_GRID']).is_file()
        assert Path(ec['CARE_GEOMETRY_LIBRARY']).is_file()
        assert ROS_DIST_PACKAGES in record['environment'].get('PYTHONPATH', '')
        print('R37_KMR_DRY_PASS', cohort, tag, Path.cwd(), 'route=' + row['kmr_layout_name'], flush=True)
    else:
        kmr_inherited_runner(m, row, tag).run(cohort, index, attempt)
        save(OUT / 'LC/round37.json', m.launch_counts())
        print('R37_KMR_LAUNCH_DONE', cohort, tag, flush=True)


def run_dual_dry(cohort, index, attempt):
    env = subprocess_env()
    for cwd in (WORKTREE, ROOT):
        subprocess.run(
            [
                sys.executable,
                '-Bu',
                str(CODE / 'kmr_run37.py'),
                '--dry-run-single',
                '--cohort',
                cohort,
                '--index',
                str(index),
                '--attempt',
                str(attempt),
            ],
            cwd=cwd,
            env=env,
            check=True,
        )


def run_serial(cohort, first, count, attempt):
    ensure_namespace()
    from register_windows import register
    from run_round11_b import tag_for
    from workflow34 import stable_disk_after

    ensure_ros_pythonpath()
    verify_v8()
    verify_kmr_registration(cohort)
    rows = register(cohort)
    stop = len(rows) if count is None else min(len(rows), first + count)
    env = subprocess_env()
    for idx in range(first, stop):
        att = attempt if idx == first else 1
        row = rows[idx]
        tag = tag_for(row, att)
        receipt = OUT / 'DK/window_retention' / f'{tag}.json'
        if receipt.exists():
            print('R37_KMR_SKIP_DONE', cohort, idx + 1, len(rows), tag, flush=True)
            continue
        before = check_disk_gate(tag=tag)
        classified = OUT / 'windows' / tag / 'launch_classification.json'
        if not classified.exists():
            if row.get('rehearsal'):
                run_dual_dry(cohort, idx, att)
            subprocess.run(
                [
                    sys.executable,
                    '-Bu',
                    str(CODE / 'kmr_run37.py'),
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
        if read(classified)['arm_count'] != 1:
            raise RuntimeError(f'Unarmed attempt requires explicit review: {tag}')
        subprocess.run(
            [sys.executable, '-Bu', str(CODE / 'kmr_run37.py'), '--finish', tag],
            cwd=WORKTREE,
            env=env,
            check=True,
        )
        after = stable_disk_after(receipt.stat().st_mtime_ns)
        if after['project_upper_bytes'] >= DISK_HARD_STOP_BYTES:
            check_disk_gate(tag=tag)
        save(
            OUT / 'DK/net_window' / f'{tag}.json',
            dict(
                round=37,
                cohort=cohort,
                tag=tag,
                layout=row['generated_scene_index'],
                name=row['kmr_layout_name'],
                before=before,
                after=after,
                bytes_delta=after['project_upper_bytes'] - before['project_upper_bytes'],
                wall_ns=time.time_ns(),
                beijing_time=beijing_now(),
            ),
        )
        print(
            'R37_KMR_COMPLETE',
            cohort,
            idx + 1,
            len(rows),
            tag,
            'disk_gb=',
            round(after['project_upper_bytes'] / 1e9, 3),
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser(description='Round 37 P1 F0L-KMR runner')
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--dry-run', action='store_true', help='Dual-directory no-Gazebo smoke check')
    group.add_argument('--dry-run-single', action='store_true', help='Single-directory dry-run in current cwd')
    group.add_argument('--launch-single', action='store_true', help='Single-window live launch (internal)')
    group.add_argument('--rehearsal', action='store_true', help='Run Scene 04 KMR_RH rehearsal')
    group.add_argument('--formal', action='store_true', help='Run formal 12-window KMR cohort')
    group.add_argument('--finish', metavar='TAG', help='Postprocess, qualify, and retain a completed window')
    ap.add_argument('--cohort', choices=VALID_KMR_COHORTS, default=None)
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--first', type=int, default=0)
    ap.add_argument('--count', type=int, default=None)
    ap.add_argument('--attempt', type=int, default=1)
    args = ap.parse_args()

    if args.finish:
        postprocess(args.finish)
    elif args.dry_run:
        run_dual_dry(args.cohort or 'KMR_RH', args.index, args.attempt)
    elif args.dry_run_single:
        run_single('dry', args.cohort or 'KMR_RH', args.index, args.attempt)
    elif args.launch_single:
        run_single('launch', args.cohort or 'KMR_RH', args.index, args.attempt)
    elif args.rehearsal:
        run_serial('KMR_RH', 0, 1, args.attempt)
    elif args.formal:
        run_serial('KMR', args.first, args.count, args.attempt)


if __name__ == '__main__':
    main()
