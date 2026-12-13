#!/usr/bin/env python3
"""Matrix unit test for Round 38 runtime env isolation across frozen, R37, and R38 (F3ap / F3abp) modes."""
import json
import os
import sys
import tempfile
from pathlib import Path

CODE = Path(__file__).resolve().parent
WORKTREE = CODE.parents[1]
HARNESS32 = WORKTREE / 'experiments/viscdf_round32/harness'
R32 = WORKTREE / 'experiments/viscdf_round32'
HARNESS22 = WORKTREE / 'experiments/viscdf_round22/harness'
for p in reversed((
    CODE,
    CODE.parent / 'viscdf_round37',
    CODE.parent / 'viscdf_round36',
    CODE.parent / 'viscdf_round35',
    CODE.parent / 'viscdf_round34',
    HARNESS32,
    R32,
    HARNESS22,
)):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common38 import OUT as R38_OUT, R35, R36, R37, ROOT
for p in (
    ROOT / '.worktrees/online-planner-612/experiments/online_handoff_612',
    ROOT / '.worktrees/online-planner-612/scripts',
):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import round22_runtime
assert Path(round22_runtime.__file__).resolve() == (HARNESS32 / 'round22_runtime.py').resolve(), (
    f'Imported wrong round22_runtime: {round22_runtime.__file__}'
)


def make_env(tmp_root: Path):
    fake_out = tmp_root / 'out'
    (fake_out / 'c').mkdir(parents=True)
    (fake_out / 'build').mkdir(parents=True)
    os.symlink(R38_OUT / 'build/stock_output_gate.json', fake_out / 'build/stock_output_gate.json')

    manifest_sources = {
        'native_F0L_scope2.json': R38_OUT / 'c/native_F0L_scope2.json',
        'native_AV-R_scope2.json': R38_OUT / 'c/native_AV-R_scope2.json',
        'native_AV-G_scope2.json': R38_OUT / 'c/native_AV-G_scope2.json',
        'native_F0L_KMR.json': R37 / 'c/native_F0L_KMR.json',
        'native_F3a_scope2.json': R38_OUT / 'c/native_F3a_scope2.json',
        'native_F3b_scope2.json': R38_OUT / 'c/native_F3b_scope2.json',
        'native_F3ab_scope2.json': R38_OUT / 'c/native_F3ab_scope2.json',
        'native_F3ap_scope2.json': R38_OUT / 'c/native_F3ap_scope2.json',
        'native_F3abp_scope2.json': R38_OUT / 'c/native_F3abp_scope2.json',
        'native_AV-O3S_scope2.json': R36 / 'c/native_AV-O3S_scope2.json',
        'native_EtP_v13.json': R35 / 'c/native_EtP_v13.json',
    }
    for name, src in manifest_sources.items():
        assert src.is_file(), f'Missing real manifest: {src}'
        os.symlink(src, fake_out / 'c' / name)

    world_file = tmp_root / 'dummy.world'
    world_file.write_text('<sdf version="1.6"><world name="default"></world></sdf>\n', encoding='utf-8')
    return fake_out, world_file


def invoke(fake_out: Path, tmp_root: Path, world_file: Path, tag: str, row: dict, pre_env=None):
    run_parent = tmp_root / f'run_{tag}'
    runtime = run_parent / 'tree'
    (runtime / 'scripts').mkdir(parents=True)
    (runtime / 'outputs').mkdir(parents=True)
    (run_parent / 'scenes.json').write_text(
        json.dumps({'configurations': {'baseline': {'world': str(world_file)}}}),
        encoding='utf-8',
    )
    controls = {'environment': dict(pre_env or {})}
    old_out = round22_runtime.OUT
    old_clock = os.environ.get('CARE_WINDOW_CLOCK_DIRECTORY')
    try:
        round22_runtime.OUT = fake_out
        os.environ['CARE_WINDOW_CLOCK_DIRECTORY'] = str(tmp_root / 'clock' / tag)
        round22_runtime.install(run_parent, runtime, row, controls)
    finally:
        round22_runtime.OUT = old_out
        if old_clock is None:
            os.environ.pop('CARE_WINDOW_CLOCK_DIRECTORY', None)
        else:
            os.environ['CARE_WINDOW_CLOCK_DIRECTORY'] = old_clock
    return controls['environment'], fake_out / 'windows' / tag


def check_finalize_and_qualify_modes():
    fw_src = (R32 / 'finalize_window.py').read_text(encoding='utf-8')
    qr_src = (R32 / 'qualify_records.py').read_text(encoding='utf-8')
    for mode in ('F3a', 'F3b', 'F3ab', 'F3ap', 'F3abp'):
        assert f"'{mode}'" in fw_src, f'finalize_window.py missing mode {mode}'
        assert f"'{mode}'" in qr_src, f'qualify_records.py missing mode {mode}'
    print('HARNESS_MODE_CHECK_OK finalize_window.py & qualify_records.py cover F3a/F3b/F3ab/F3ap/F3abp', flush=True)


def main():
    check_finalize_and_qualify_modes()
    with tempfile.TemporaryDirectory(prefix='r38_runtime_matrix_') as td:
        tmp_root = Path(td)
        fake_out, world_file = make_env(tmp_root)

        # Positive matrix: frozen + R37 + R38 F3ap / F3abp (both report_stack and user_stack styles)
        cases = [
            ('F0L', dict(stack='F0L', report_stack='F0L', user_stack='F0L', native_record='native_F0L_scope2.json'), 'false', 'false', False),
            ('AV-R', dict(stack='F0L', report_stack='AV-R', user_stack='AV-R', native_record='native_AV-R_scope2.json'), 'false', 'false', False),
            ('AV-G', dict(stack='F0L', report_stack='AV-G', user_stack='AV-G', native_record='native_AV-G_scope2.json'), 'false', 'false', False),
            ('AV-O3S', dict(stack='F0L', report_stack='AV-O3S', user_stack='AV-O3S', native_record='native_AV-O3S_scope2.json'), 'false', 'false', False),
            ('EtP', dict(stack='F0L', report_stack='EtP', user_stack='EtP', native_record='native_EtP_v13.json'), 'false', 'false', False),
            ('F0L-KMR', dict(stack='F0L', report_stack='F0L', user_stack='F0L-KMR', native_record='native_F0L_KMR.json'), 'false', 'false', False),
            ('F3a', dict(stack='F0L', report_stack='F3a', user_stack='F3a', native_record='native_F3a_scope2.json'), 'true', 'false', False),
            ('F3b', dict(stack='F0L', report_stack='F3b', user_stack='F3b', native_record='native_F3b_scope2.json'), 'false', 'true', True),
            ('F3ab', dict(stack='F0L', report_stack='F3ab', user_stack='F3ab', native_record='native_F3ab_scope2.json'), 'true', 'true', True),
            ('F3ap', dict(stack='F0L', report_stack='F3ap', user_stack='F3ap', native_record='native_F3ap_scope2.json'), 'true', 'false', False),
            ('F3ap_user', dict(stack='F0L', report_stack='F0L', user_stack='F3ap', native_record='native_F3ap_scope2.json'), 'true', 'false', False),
            ('F3abp', dict(stack='F0L', report_stack='F3abp', user_stack='F3abp', native_record='native_F3abp_scope2.json'), 'true', 'true', True),
            ('F3abp_user', dict(stack='F0L', report_stack='F0L', user_stack='F3abp', native_record='native_F3abp_scope2.json'), 'true', 'true', True),
        ]

        for label, extra, exp_p2, exp_f3b, exp_f3b_extras in cases:
            row = dict(scene='baseline', model_payload_audit=False, **extra)
            stale = {
                'CARE_P2_OCCUPIED_METRIC_QP': 'true',
                'CARE_F3B_GUIDANCE_ENABLED': 'true',
                'CARE_F3B_TRACE_FILE': '/tmp/stale_leaked.jsonl',
            }
            env, folder = invoke(fake_out, tmp_root, world_file, f'pos_{label}', row, pre_env=stale)
            assert env['CARE_P2_OCCUPIED_METRIC_QP'] == exp_p2, f'{label}: P2={env["CARE_P2_OCCUPIED_METRIC_QP"]} != {exp_p2}'
            assert env['CARE_F3B_GUIDANCE_ENABLED'] == exp_f3b, f'{label}: F3B={env["CARE_F3B_GUIDANCE_ENABLED"]} != {exp_f3b}'
            if exp_f3b_extras:
                assert env['CARE_F3B_TRACE_FILE'] == str(folder / 'viscdf_audit/f3b_bridge.jsonl'), f'{label}: bad CARE_F3B_TRACE_FILE'
                for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NUM_THREADS'):
                    assert env.get(k) == '1', f'{label}: {k}={env.get(k)} != 1'
            else:
                assert 'CARE_F3B_TRACE_FILE' not in env, f'{label}: leaked CARE_F3B_TRACE_FILE'
                if label != 'AV-O3S':
                    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NUM_THREADS'):
                        assert k not in env, f'{label}: unexpected {k}={env.get(k)}'
                else:
                    assert env.get('CARE_AV_O3S_ENABLED') == 'true'
            ec = json.loads((folder / 'effective_controls.json').read_text(encoding='utf-8'))
            assert ec == env, f'{label}: effective_controls.json drift'
            print(
                f'MATRIX_OK {label:11s} P2={env["CARE_P2_OCCUPIED_METRIC_QP"]:5s} '
                f'F3B={env["CARE_F3B_GUIDANCE_ENABLED"]:5s} '
                f'trace={"set" if "CARE_F3B_TRACE_FILE" in env else "unset":5s} '
                f'omp={env.get("OMP_NUM_THREADS", "-")}',
                flush=True,
            )

        # Negative fail-closed manifest mismatch checks (including R37 vs R38 prime manifest guards!)
        fail_closed_cases = [
            ('F3a_with_F0L', dict(stack='F0L', report_stack='F3a', user_stack='F3a', native_record='native_F0L_scope2.json'), 'p2_occupied_metric_qp'),
            ('F3b_with_F0L', dict(stack='F0L', report_stack='F3b', user_stack='F3b', native_record='native_F0L_scope2.json'), 'f3b_guidance'),
            ('F3ab_with_F3a', dict(stack='F0L', report_stack='F3ab', user_stack='F3ab', native_record='native_F3a_scope2.json'), 'f3b_guidance'),
            ('F3ap_with_F0L', dict(stack='F0L', report_stack='F3ap', user_stack='F3ap', native_record='native_F0L_scope2.json'), 'p2_occupied_metric_qp'),
            ('F3ap_with_F3a', dict(stack='F0L', report_stack='F3ap', user_stack='F3ap', native_record='native_F3a_scope2.json'), 'p2_trust_region_fix'),
            ('F3ap_with_F3b', dict(stack='F0L', report_stack='F3ap', user_stack='F3ap', native_record='native_F3b_scope2.json'), 'p2_occupied_metric_qp'),
            ('F3ap_with_F3ab', dict(stack='F0L', report_stack='F3ap', user_stack='F3ap', native_record='native_F3ab_scope2.json'), 'p2_trust_region_fix'),
            ('F3abp_with_F0L', dict(stack='F0L', report_stack='F3abp', user_stack='F3abp', native_record='native_F0L_scope2.json'), 'p2_occupied_metric_qp'),
            ('F3abp_with_F3a', dict(stack='F0L', report_stack='F3abp', user_stack='F3abp', native_record='native_F3a_scope2.json'), 'p2_trust_region_fix'),
            ('F3abp_with_F3b', dict(stack='F0L', report_stack='F3abp', user_stack='F3abp', native_record='native_F3b_scope2.json'), 'p2_occupied_metric_qp'),
            ('F3abp_with_F3ab', dict(stack='F0L', report_stack='F3abp', user_stack='F3abp', native_record='native_F3ab_scope2.json'), 'p2_trust_region_fix'),
            ('F3abp_with_F3ap', dict(stack='F0L', report_stack='F3abp', user_stack='F3abp', native_record='native_F3ap_scope2.json'), 'f3b_guidance'),
        ]
        for label, extra, expected_substr in fail_closed_cases:
            row = dict(scene='baseline', model_payload_audit=False, **extra)
            try:
                invoke(fake_out, tmp_root, world_file, f'neg_{label}', row)
            except RuntimeError as exc:
                assert expected_substr in str(exc), f'{label}: unexpected error {exc}'
                print(f'FAIL_CLOSED_OK {label:16s} -> {exc}', flush=True)
            else:
                raise AssertionError(f'{label}: expected RuntimeError, succeeded instead!')

        print(f'R38_RUNTIME_MATRIX_PASS positive={len(cases)} fail_closed={len(fail_closed_cases)}', flush=True)


if __name__ == '__main__':
    main()
