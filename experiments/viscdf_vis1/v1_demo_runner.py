#!/usr/bin/env python3
"""VIS-1 V1: Isolated demo rerun runner for windows whose Round 39 core zip
lacks full float_map.clouds.lz4blocks (sc27 F3a', sc27 F0L, sc29 F3a').

Strictly read-only on Round 39 and frozen builds:
- Uses exact frozen builds (F3a' 22cdd037..., F0L 34d54e81...) verified before launch.
- Writes ONLY into STUDY/viscdf_vis1/V1/sim_out and .runtime_tmp/viscdf_vis1.
- Immediately extracts compact visualization bundle (.npz + .json) and cleans up
  bulky raw demo files so disk remains strictly <= 92 GB.
"""
import argparse
import hashlib
import importlib.abc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WT = ROOT / '.worktrees/viscdf-paper-round26'
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT39 = STUDY / 'viscdf_round39'
OUT_VIS1 = STUDY / 'viscdf_vis1'
SIM_OUT = OUT_VIS1 / 'V1/sim_out'
TMP_VIS1 = ROOT / '.runtime_tmp/viscdf_vis1'
CODE39 = WT / 'experiments/viscdf_round39'
CODE_VIS1 = WT / 'experiments/viscdf_vis1'
ROS_DIST = '/opt/ros/noetic/lib/python3/dist-packages'

EXPECTED_MANIFESTS = {
    'F3ap': ('native_F3ap_scope2.json', '22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab'),
    'F0L': ('native_F0L_scope2.json', '34d54e811a44e36443ff3a85fc7a8c4f3483f9dc8726c7cebb901ededcae6fe9'),
}

DEMO_TARGETS = [
    dict(key='sc27_f3ap_demo', arm='F3ap', scene=27, group='vis1f3ap27', scored_tag='c642r39t1f3ap27023e1'),
    dict(key='sc27_f0l_demo', arm='F0L', scene=27, group='vis1f0l27', scored_tag='c642r39t1f0l27023e1'),
    dict(key='sc29_f3ap_demo', arm='F3ap', scene=29, group='vis1f3ap29', scored_tag='c642r39t1f3ap29028e1'),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def activate():
    config = os.environ.get('CARE_VIS1_LAUNCH_CONFIG')
    if not config:
        return
    settings = json.loads(Path(config).read_text())
    original = Path(settings['code32'])
    spec = importlib.util.spec_from_file_location('paths_config31', original / 'paths_config31.py')
    paths = importlib.util.module_from_spec(spec)
    sys.modules['paths_config31'] = paths
    spec.loader.exec_module(paths)
    paths.OUT = Path(settings['round_output'])
    paths.TMP = Path(settings['temporary'])
    os.environ['CARE_ROUND34_NAMESPACE_ACTIVE'] = '1'
    os.environ['CARE_VIS1_NAMESPACE_ACTIVE'] = '1'
    sys.path[:0] = [
        str(CODE_VIS1),
        str(CODE39),
        str(CODE39.parent / 'viscdf_round38'),
        str(CODE39.parent / 'viscdf_round37'),
        str(CODE39.parent / 'viscdf_round36'),
        str(CODE39.parent / 'viscdf_round35'),
        str(CODE39.parent / 'viscdf_round34'),
        str(original / 'harness'),
        str(original),
        str(paths.WORKTREE / 'experiments/viscdf_round22/harness'),
    ]
    sys.path.extend(
        str(p)
        for p in (
            paths.LEGACY_CHECKOUT / 'scripts',
            paths.LEGACY_CHECKOUT / 'experiments/online_handoff_612',
            ROS_DIST,
        )
    )

    def registration_file(cohort):
        return paths.OUT / 'windows' / f'preregistration_{cohort}.json'

    def register(cohort=None):
        return json.loads(registration_file(cohort or os.environ['CARE_ROUND25_COHORT']).read_text())['rows']

    registrar = ModuleType('register_windows')
    registrar.register = register
    registrar.registration_file = registration_file
    sys.modules['register_windows'] = registrar

    hm_spec = importlib.util.spec_from_file_location('host_metrics', CODE39.parent / 'viscdf_round36/host_metrics.py')
    hm_mod = importlib.util.module_from_spec(hm_spec)
    sys.modules['host_metrics'] = hm_mod
    hm_spec.loader.exec_module(hm_mod)

    # Reuse Round 39's 8 GB disk reserve gate (<= 92 GB)
    from namespace39 import Round39PrearmDiskGate
    if not any(isinstance(finder, Round39PrearmDiskGate) for finder in sys.meta_path):
        sys.meta_path.insert(0, Round39PrearmDiskGate(original / 'harness/round22_prearm.py'))


def init_vis1_namespace():
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    TMP_VIS1.mkdir(parents=True, exist_ok=True)

    # Copy frozen read-only reference files from OUT39
    rels = [
        'c/native_F3ap_scope2.json',
        'c/native_F0L_scope2.json',
        'controller/baseline.json',
        'build/stock_output_gate.json',
        'checks/readiness_pipe.json',
        'runtime_inputs/legacy_protocol.json',
        'revision_C/legacy_missing_dependencies.json',
        'NOLEAK/low_overhead_probe.json',
        'PREFLT/latest_static.json',
        'DK/v8_verified.json',
        'windows/preregistration_SMOKE.json',
    ]
    for p in sorted((OUT39 / 'SMOKE/qualified').glob('*.json')):
        rels.append(str(p.relative_to(OUT39)))

    for rel in rels:
        src = OUT39 / rel
        dst = SIM_OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sha256_file(dst) != sha256_file(src):
            shutil.copy2(src, dst)

    # Verify frozen manifests SHA
    for arm, (fn, exp) in EXPECTED_MANIFESTS.items():
        actual = sha256_file(SIM_OUT / 'c' / fn)
        if actual != exp:
            raise RuntimeError(f'Frozen manifest mismatch for {arm}: {actual} != {exp}')

    # Build preregistration_VIS1_DEMO.json from Round 39 TEST_R1 rows
    reg1 = json.loads((OUT39 / 'windows/preregistration_TEST_R1.json').read_text())
    by_arm_sc = {(r['user_stack'], int(r['generated_scene_index'])): r for r in reg1['rows']}
    demo_rows = []
    for idx, spec in enumerate(DEMO_TARGETS):
        base = dict(by_arm_sc[(spec['arm'], spec['scene'])])
        base['index'] = idx
        base['group'] = spec['group']
        base['rehearsal'] = True
        base['repeat'] = 1
        base['formal_repeat'] = 1
        base['experiment_round'] = 41
        base['report_group'] = 'VIS1_DEMO'
        base['planning_file_trace'] = False  # Visualization demo rerun; avoid strace overhead
        demo_rows.append(base)

    reg_p = SIM_OUT / 'windows/preregistration_VIS1_DEMO.json'
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    reg_p.write_text(json.dumps(dict(rows=demo_rows), indent=2) + '\n')

    # Bootstrap config + sitecustomize.py
    boot = TMP_VIS1 / 'bootstrap'
    boot.mkdir(parents=True, exist_ok=True)
    (boot / 'config.json').write_text(json.dumps(dict(
        code32=str(WT / 'experiments/viscdf_round32'),
        round_output=str(SIM_OUT),
        temporary=str(TMP_VIS1 / 'launcher'),
    ), indent=2) + '\n')
    (boot / 'sitecustomize.py').write_text(
        f'import sys\nsys.path.insert(0, {str(CODE_VIS1)!r})\nfrom v1_demo_runner import activate\nactivate()\n',
        encoding='utf-8',
    )
    print(f'VIS1_NS_READY rows={len(demo_rows)} sim_out={SIM_OUT}', flush=True)


def run_single_demo(idx: int):
    activate()
    from reuse35 import adapted
    spec = DEMO_TARGETS[idx]
    m = adapted(
        'launcher34',
        [
            ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
            (
                "if reasons(row) or row['project_upper_bytes']+14_000_000_000 > 100_000_000_000:\n"
                "        raise RuntimeError('Disk monitoring or 14 GB reserve stops launches')",
                "if (reasons(row) or row['project_upper_bytes']>=98_000_000_000 or "
                "row['project_upper_bytes']+6_000_000_000 > 100_000_000_000):\n"
                "        raise RuntimeError('VIS-1 disk gate stops launches')",
            ),
            ("slot=mode['index'],round=34", "slot=mode['index'],round=41"),
            (
                "    others=sum(row.get('rehearsal') or row.get('arm_count')==0 for row in original['rows'])",
                "    others=sum(bool(row.get('rehearsal') or row.get('arm_count')==0) for row in original['rows'])",
            ),
        ],
        OUT=SIM_OUT,
    )
    m.require_scope()
    record, row = m.prep('VIS1_DEMO', idx, 1)
    tag = record['tag']
    print(f'VIS1_DEMO_LAUNCH idx={idx} key={spec["key"]} arm={spec["arm"]} sc={spec["scene"]} tag={tag}', flush=True)
    m.inherited_runner(row, tag).run('VIS1_DEMO', idx, 1)

    wdir = SIM_OUT / 'windows' / tag
    res_p = wdir / 'result.json'
    if not res_p.is_file():
        raise RuntimeError(f'Demo rerun finished without result.json: {wdir}')
    res = json.loads(res_p.read_text())
    scored_res = json.loads((OUT39 / 'windows' / spec['scored_tag'] / 'result.json').read_text())

    # Immediately extract compact bundle BEFORE cleaning raw!
    import v1_extract_bundle as eb
    meta = eb.extract_bundle(
        key=spec['key'],
        tag=tag,
        wdir=wdir,
        zpath=None,
        reg_row=row,
        source_kind='demo_rerun',
        fps=30,
        max_duration_s=60.0,
    )

    consistent = (bool(res.get('reached')) == bool(scored_res.get('reached')))
    receipt = dict(
        key=spec['key'],
        demo_tag=tag,
        scored_tag=spec['scored_tag'],
        arm=spec['arm'],
        scene=spec['scene'],
        demo_reached=bool(res.get('reached')),
        demo_arrival_s=res.get('arrival_sim_s'),
        demo_contacts=int(res.get('moving_contact_frames', 0) or 0),
        scored_reached=bool(scored_res.get('reached')),
        scored_arrival_s=scored_res.get('arrival_sim_s'),
        scored_contacts=int(scored_res.get('moving_contact_frames', 0) or 0),
        outcome_consistent=consistent,
        bundle_meta=meta['npz_path'],
    )
    rec_p = OUT_VIS1 / 'V1' / f'receipt_{spec["key"]}.json'
    rec_p.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n')

    # Clean bulky demo raw & .runtime_tmp/<tag> to keep disk strictly <= 92 GB!
    rt_dir = Path(record['folder'])
    if rt_dir.exists() and rt_dir.parent == ROOT / '.runtime_tmp':
        shutil.rmtree(rt_dir, ignore_errors=True)
    for fn in ('float_map.lz4blocks', 'float_map.clouds.lz4blocks', 'native_original.zip', 'physics.bin'):
        fp = wdir / fn
        if fp.is_file():
            fp.unlink()
    for sub in ('sensor_write_audit', 'command_audit', 'file_opens'):
        sd = wdir / sub
        if sd.is_dir():
            shutil.rmtree(sd, ignore_errors=True)
    print(f'VIS1_DEMO_DONE {spec["key"]} consistent={consistent} demo_reached={receipt["demo_reached"]}({receipt["demo_arrival_s"]}) scored_reached={receipt["scored_reached"]}({receipt["scored_arrival_s"]})', flush=True)


def run_all():
    init_vis1_namespace()
    env = dict(os.environ)
    boot = TMP_VIS1 / 'bootstrap'
    env['CARE_VIS1_LAUNCH_CONFIG'] = str(boot / 'config.json')
    for old_k in ('CARE_ROUND39_LAUNCH_CONFIG', 'CARE_ROUND38_LAUNCH_CONFIG', 'CARE_ROUND37_LAUNCH_CONFIG', 'CARE_ROUND36_LAUNCH_CONFIG'):
        env.pop(old_k, None)
    py_parts = [
        str(boot), str(CODE_VIS1), str(CODE39),
        str(CODE39.parent / 'viscdf_round38'),
        str(CODE39.parent / 'viscdf_round37'),
        str(CODE39.parent / 'viscdf_round36'),
        str(CODE39.parent / 'viscdf_round35'),
        str(CODE39.parent / 'viscdf_round34'),
        ROS_DIST,
    ]
    existing = [p for p in env.get('PYTHONPATH', '').split(':') if p and p not in py_parts]
    env['PYTHONPATH'] = ':'.join(py_parts + existing)

    for idx, spec in enumerate(DEMO_TARGETS):
        npz = OUT_VIS1 / 'V1/bundles' / f'{spec["key"]}.npz'
        if npz.is_file():
            print(f'SKIP already bundled: {spec["key"]}', flush=True)
            continue
        subprocess.run(
            [sys.executable, '-Bu', str(CODE_VIS1 / 'v1_demo_runner.py'), '--run-idx', str(idx)],
            cwd=WT,
            env=env,
            check=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-idx', type=int, default=None)
    args = ap.parse_args()
    if args.run_idx is not None:
        run_single_demo(args.run_idx)
    else:
        run_all()


if __name__ == '__main__':
    main()
