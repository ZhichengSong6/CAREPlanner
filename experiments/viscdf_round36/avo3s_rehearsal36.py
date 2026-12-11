"""Enroll and dry-run/run the separately qualified AV-O3S Scene 04 rehearsal."""
import json
import os
from pathlib import Path
import shutil
import sys

from common36 import CODE, OUT, R32, R35, ROOT, TMP, V8, freeze, read, save, sha
from enroll import scene
from reuse35 import adapted

COHORT = 'AVO3S_RH'


def enroll():
    o3s_manifest = OUT / 'c/native_AV-O3S_scope2.json'
    if not o3s_manifest.is_file():
        raise RuntimeError('native_AV-O3S_scope2.json must be registered before enrolling AVO3S_RH')
    roster = adapted('enroll', [], OUT=OUT)
    references = [
        'build/stock_output_gate.json', 'controller/baseline.json', 'checks/readiness_pipe.json',
        'runtime_inputs/legacy_protocol.json', 'revision_C/legacy_missing_dependencies.json',
        'NOLEAK/low_overhead_probe.json', 'windows/preregistration_SMOKE.json', 'PREFLT/latest_static.json',
    ]
    references.extend(str(p.relative_to(R35)) for p in (R35 / 'SMOKE/qualified').glob('*.json'))
    for label in references:
        source = R35 / label
        target = OUT / label
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        if sha(target) != sha(source):
            raise RuntimeError(f'Frozen input changed {label}')
    row = roster.plan(COHORT, 'AV-O3S', scene(4), 'ro', 1, rehearsal='R-AVO3S', trace=True)
    row.update(group='r36ro', experiment_round=36, generated_version='R36-development-only', formal_repeat=1, index=0)
    freeze(OUT / 'windows' / f'preregistration_{COHORT}.json', dict(
        round=36, cohort=COHORT, rows=[row],
        formal_start_limit=148, non_motion_start_limit=8, no_test=True,
    ))
    boot = TMP / 'bootstrap'
    boot.mkdir(parents=True, exist_ok=True)
    save(boot / 'config.json', dict(
        code32=str(CODE.parent / 'viscdf_round32'),
        round_output=str(OUT),
        temporary=str(TMP / 'launcher'),
    ))
    (boot / 'sitecustomize.py').write_text(
        f'import sys\nsys.path.insert(0,{str(CODE)!r})\n'
        'from namespace36 import activate\nactivate()\n'
    )
    print('AVO3S_RH_ENROLLED', sha(OUT / 'windows' / f'preregistration_{COHORT}.json'), flush=True)


def runner():
    return adapted('launcher34', [
        ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
        ("ledger['formal']>=65", "ledger['formal']>=148"),
        ("slot=mode['index'],round=34", "slot=mode['index'],round=36"),
    ], OUT=OUT)


def trigger_o3s(folder, arm_ns, cutoff_ns):
    from query_role_counts import counts
    roles = counts(folder, arm_ns, cutoff_ns)
    random_rows = []
    for p in sorted((folder / 'viscdf_audit').glob('random_search_*.jsonl')):
        with p.open() as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get('ros_ns') is None or r['ros_ns'] >= arm_ns:
                        random_rows.append(r)
    candidate_poses = sum(int(r.get('choice', {}).get('candidate_poses', 0)) for r in random_rows)
    o3_calls = sum(int(r.get('choice', {}).get('o3_calls', 0)) for r in random_rows)
    max_map_msgs = max((int(r.get('choice', {}).get('map_msgs_received', 0)) for r in random_rows), default=0)
    passed = (
        candidate_poses > 0
        and o3_calls > 0
        and roles['selection_VisCDF_queries'] == 0
        and roles['guidance_VisCDF_queries'] > 0
        and max_map_msgs > 0
    )
    return dict(
        kind='AV-O3S random sampling, O3 scoring, read-only map subscription, V1 guidance',
        roles=roles,
        decision_count=len(random_rows),
        candidate_poses=candidate_poses,
        o3_calls=o3_calls,
        max_map_msgs_received=max_map_msgs,
        passed=passed,
    )


def retain(tag, audit):
    retention = adapted('window_retention', [("tag.startswith('c642r34')", "tag.startswith('c642r36')")], OUT=OUT, TMP=TMP)
    retention.process(tag, audit, round_number=36, retire_private=True)


def postprocess(tag):
    m = adapted('finalize34', [
        ("    activated=trigger(r['user_stack'],tag,raw)", """    qualification=read(folder/'record_qualification.json')
    activated=trigger_o3s(folder,result['clock']['arm_clock_ns'],result['clock']['cutoff_ros_ns'])
    activated['passed']=bool(qualification['qualified'] and activated['passed'])"""),
        ("    manifest=audit/'round34_retained_audit.json'", "    manifest=audit/'round36_retained_audit.json'"),
        ("    import window_retention\n    window_retention.OUT,window_retention.TMP=OUT,TMP\n    process(tag,manifest,round_number=34,retire_private=True)",
         "    retain_o3s(tag,manifest)"),
        ("('R34_'+r['user_stack']+'.json')", "('R36_'+r['user_stack']+'.json')"),
        ("'R34_SCORED'", "'R36_SCORED'"),
    ], OUT=OUT, TMP=TMP, retain_o3s=retain, trigger_o3s=trigger_o3s)
    m.finish(tag)


def verify_v8():
    rows = read(V8)['outputs']
    if len(rows) != 94 or any(sha(r['file']) != r['sha256'] for r in rows):
        raise RuntimeError('Protected v8 file differs')
    save(OUT / 'DK/v8_verified.json', dict(qualified=True, files=len(rows), manifest_sha256=sha(V8)))


def action(mode, attempt):
    if os.environ.get('CARE_ROUND34_NAMESPACE_ACTIVE') != '1':
        raise RuntimeError('Round 36 deployment namespace required')
    verify_v8()
    m = runner()
    m.require_scope()
    record, row = m.prep(COHORT, 0, attempt)
    tag = record['tag']
    if not tag.startswith('c642r36ro') or row['user_stack'] != 'AV-O3S':
        raise RuntimeError('Unregistered Round 36 AV-O3S run identity')
    if mode == 'dry':
        m.check_chain(record, row)
        ec = read(OUT / 'windows' / tag / 'effective_controls.json')
        expected_k = str(read(OUT / 'c/native_AV-O3S_scope2.json')['av_o3s_k'])
        assert ec['CARE_AV_RANDOM_VIEW'] == 'true'
        assert ec['CARE_AV_GEOMETRIC_GUIDANCE'] == 'false'
        assert ec['CARE_AV_O3S_ENABLED'] == 'true'
        assert ec['CARE_AV_O3S_K'] == expected_k
        assert ec['OMP_NUM_THREADS'] == '1'
        assert Path(ec['CARE_ETP_NATIVE_CACHE']).is_dir()
        print('R36_AVO3S_DRY_PASS', tag, Path.cwd(), 'K=' + expected_k, flush=True)
    else:
        m.inherited_runner(row, tag).run(COHORT, 0, attempt)
        save(OUT / 'LC/round36.json', m.launch_counts())
        postprocess(tag)


if __name__ == '__main__':
    if sys.argv[1] == 'enroll':
        enroll()
    elif sys.argv[1] == 'finish':
        postprocess(sys.argv[2])
    else:
        action(sys.argv[1], int(sys.argv[2]))
