#!/usr/bin/env python3
"""Comprehensive Round 39 runtime env isolation + qualification unit test matrix.

Covers:
  1. Positive runtime env isolation across frozen, R37, R38 (F3ap/F3abp), and R39
     (Cand-AV-R, Cand-AV-O3S, Cand-AV-G) modes with stale env scrubbing.
  2. Negative fail-closed manifest/mode/K/switch checks for all Cand-AV-* & F3* modes.
  3. End-to-end synthetic qualify_records.qualify() positive & negative verification for
     Cand-AV-R, Cand-AV-O3S (K=4), and Cand-AV-G (including rehearsal ACT checks).
"""
import csv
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
ROOT = Path('/home/zhicheng/Project/CAREPlanner')
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
R35 = STUDY / 'viscdf_round35'
R36 = STUDY / 'viscdf_round36'
R37 = STUDY / 'viscdf_round37'
R38 = STUDY / 'viscdf_round38'
R39 = STUDY / 'viscdf_round39'
RT39 = ROOT / '.runtime_tmp/viscdf_round39'

for p in reversed((
    CODE,
    CODE.parent / 'viscdf_round38',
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

for p in (
    ROOT / '.worktrees/online-planner-612/experiments/online_handoff_612',
    ROOT / '.worktrees/online-planner-612/scripts',
):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import qualify_records
import round22_runtime

assert Path(round22_runtime.__file__).resolve() == (HARNESS32 / 'round22_runtime.py').resolve()
assert Path(qualify_records.__file__).resolve() == (R32 / 'qualify_records.py').resolve()


def make_env(tmp_root: Path):
    fake_out = tmp_root / 'out'
    (fake_out / 'c').mkdir(parents=True)
    (fake_out / 'build').mkdir(parents=True)
    os.symlink(R38 / 'build/stock_output_gate.json', fake_out / 'build/stock_output_gate.json')

    manifest_sources = {
        'native_F0L_scope2.json': R38 / 'c/native_F0L_scope2.json',
        'native_AV-R_scope2.json': R38 / 'c/native_AV-R_scope2.json',
        'native_AV-G_scope2.json': R38 / 'c/native_AV-G_scope2.json',
        'native_F0L_KMR.json': R37 / 'c/native_F0L_KMR.json',
        'native_F3a_scope2.json': R38 / 'c/native_F3a_scope2.json',
        'native_F3b_scope2.json': R38 / 'c/native_F3b_scope2.json',
        'native_F3ab_scope2.json': R38 / 'c/native_F3ab_scope2.json',
        'native_F3ap_scope2.json': R38 / 'c/native_F3ap_scope2.json',
        'native_F3abp_scope2.json': R38 / 'c/native_F3abp_scope2.json',
        'native_AV-O3S_scope2.json': R36 / 'c/native_AV-O3S_scope2.json',
        'native_EtP_v13.json': R35 / 'c/native_EtP_v13.json',
        'native_Cand-AV-R_scope2.json': R39 / 'c/native_Cand-AV-R_scope2.json',
        'native_Cand-AV-O3S_scope2.json': R39 / 'c/native_Cand-AV-O3S_scope2.json',
        'native_Cand-AV-G_scope2.json': R39 / 'c/native_Cand-AV-G_scope2.json',
    }
    for name, src in manifest_sources.items():
        assert src.is_file(), f'Missing real manifest: {src}'
        os.symlink(src, fake_out / 'c' / name)

    # Synthetic bad-K manifest for Cand-AV-O3S fail-closed check
    bad_o3s = json.loads((R39 / 'c/native_Cand-AV-O3S_scope2.json').read_text(encoding='utf-8'))
    bad_o3s['av_o3s_k'] = 16
    (fake_out / 'c/native_Cand-AV-O3S_badK.json').write_text(json.dumps(bad_o3s), encoding='utf-8')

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


def write_jsonl(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def build_synthetic_window(
    fake_out: Path,
    tag: str,
    mode: str,
    controls: dict,
    *,
    rehearsal: bool = True,
    selection_q: int = 0,
    guidance_q: int = 0,
    random_rows=None,
    legacy_frontier: bool = False,
):
    lo = 1_000_000_000_000
    t1 = lo + 1_000_000_000
    folder = fake_out / 'windows' / tag
    va = folder / 'viscdf_audit'
    ma = folder / 'map_use_audit'
    sa = folder / 'sensor_write_audit'
    raw = folder / 'raw_run'
    d4_dir = fake_out / 'VisCDF_online' / tag
    for d in (va, ma, sa, raw, d4_dir):
        d.mkdir(parents=True, exist_ok=True)

    reg_path = folder / 'reg.json'
    reg_path.write_text(
        json.dumps({'rows': [{'report_stack': mode, 'rehearsal': 'RH' if rehearsal else False}]}),
        encoding='utf-8',
    )
    (folder / 'prepared.json').write_text(
        json.dumps({'index': 0, 'environment': {'CARE_ROUND25_REGISTRATION_FILE': str(reg_path)}}),
        encoding='utf-8',
    )
    (folder / 'effective_controls.json').write_text(json.dumps(controls), encoding='utf-8')

    # Queries: selection + guidance roles inside [lo, lo+60s]
    qrows = []
    seq = 0
    for _ in range(selection_q):
        seq += 1
        qrows.append(dict(
            pid=101, sequence=seq, ros_ns=t1 + seq, source='viscdf', role='selection',
            inputs_p_then_q=[[0.1] * 10], head_ids=[0], outputs=[[0.5]],
        ))
    for _ in range(guidance_q):
        seq += 1
        qrows.append(dict(
            pid=101, sequence=seq, ros_ns=t1 + seq, source='viscdf', role='guidance',
            inputs_p_then_q=[[0.2] * 10], head_ids=[0], outputs=[[0.3]],
        ))
    write_jsonl(va / 'queries_101.jsonl', qrows)
    write_jsonl(va / 'target_emissions_101.jsonl', [dict(kind='enrolled', pid=101)])

    if random_rows is not None:
        write_jsonl(va / 'random_search_101.jsonl', random_rows)
    if legacy_frontier:
        write_jsonl(va / 'guidance_scope_101.jsonl', [dict(kind='legacy_frontier', ros_ns=t1 + 50)])

    # Minimal valid sensor write receipt & D4 (0 selections)
    (sa / 'sensor_free_101.bin').write_bytes(b'')
    (sa / 'sensor_free_101.bin.schema.json').write_text(
        json.dumps(dict(schema=2, record_bytes=32)), encoding='utf-8'
    )
    (d4_dir / 'D4.json').write_text(
        json.dumps(dict(
            selections=0,
            arrivals=0,
            all_arrivals_have_O2_O3_O4=True,
            sensor_write_receipts=[dict(ok=True)],
            rows=[],
        )),
        encoding='utf-8',
    )

    # Minimal direct_identity bind: 1 candidate_vbc_summary + matching evaluation_link + map_receipt_join
    traj_ns = t1 + 500
    snap_sha = 'a' * 64
    (folder / 'map_receipt_join.json').write_text(
        json.dumps(dict(
            passed=True,
            rows=[dict(
                snapshot_key='snap_1',
                snapshot_sha256=snap_sha,
                receipt=dict(
                    node='/trajectory_vbc_selector_node',
                    pid=101,
                    sequence=1,
                    candidate_stamp_ns=traj_ns,
                    request_sha256='b' * 64,
                    response_sha256='c' * 64,
                ),
            )],
        )),
        encoding='utf-8',
    )
    write_jsonl(
        ma / 'evaluation_links_101.events',
        [dict(
            node='/trajectory_vbc_selector_node',
            pid=101,
            evaluation=1,
            query_sequence=1,
            candidate_stamp_ns=traj_ns,
        )],
    )
    with (raw / 'candidate_vbc_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['%time', 'field.data'])
        w.writerow([
            str(traj_ns),
            f'trajectory_stamp_ns={traj_ns} map_audit_pid=101 map_audit_evaluation=1 map_audit_query=1',
        ])
    with (raw / 'execution_vbc_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['%time', 'field.data'])

    result = dict(
        clock=dict(arm_clock_ns=lo, cutoff_ros_ns=lo + 60_000_000_000),
        raw_run_directory=str(raw),
        reached=True,
        arrival_sim_s=12.5,
        final_distance_cm=0.5,
        near_static_before_success_s=1.0,
        waiting_count=1,
        longest_stagnation_before_success_s=1.0,
        d_min_m=0.05,
        penetration_upper_mm=0.0,
        moving_contact_frames=0,
        original_continuations=0,
        observation_count=0,
        observation_arrivals=0,
        observation_hits=0,
        prior_dependency_cells=0,
        S6_passed=True,
        S1_rejections=0,
        monitor_brakes=0,
        monitor_mean_recovery_s=0.0,
        selected_then_seen_any=0,
        selected_then_seen_sensor=0,
        selected_then_seen_any_censored=0,
        selected_then_seen_sensor_censored=0,
        RTF_median=1.0,
        RTF_min=0.9,
        RTF_complete_bins=10,
        background_compute_present=False,
        new_safety_layer_events=[],
        brake_scope='excluded_from_first_paper',
        filter_calls=0,
        selection_VisCDF_queries=selection_q,
        guidance_VisCDF_queries=guidance_q,
        safety_VisCDF_queries=0,
        measurement_VisCDF_queries=0,
        warmup_VisCDF_queries=0,
        unclassified_VisCDF_queries=0,
    )
    (folder / 'result.json').write_text(json.dumps(result), encoding='utf-8')
    return folder


def run_qualify_with_fake_out(fake_out: Path, tag: str):
    old_out = qualify_records.OUT
    try:
        qualify_records.OUT = fake_out
        return qualify_records.qualify(tag)
    finally:
        qualify_records.OUT = old_out


def check_finalize_and_qualify_sources():
    fw_src = (R32 / 'finalize_window.py').read_text(encoding='utf-8')
    qr_src = (R32 / 'qualify_records.py').read_text(encoding='utf-8')
    for mode in ('F3a', 'F3b', 'F3ab', 'F3ap', 'F3abp', 'Cand-AV-R', 'Cand-AV-O3S', 'Cand-AV-G'):
        assert f"'{mode}'" in fw_src, f'finalize_window.py missing mode {mode}'
        assert f"'{mode}'" in qr_src, f'qualify_records.py missing mode {mode}'
    print('HARNESS_MODE_CHECK_OK finalize_window.py & qualify_records.py cover F3* and Cand-AV-{R,O3S,G}', flush=True)


def main():
    check_finalize_and_qualify_sources()
    with tempfile.TemporaryDirectory(prefix='r39_runtime_matrix_') as td:
        tmp_root = Path(td)
        fake_out, world_file = make_env(tmp_root)

        # 1. Positive runtime env isolation matrix (all frozen + R37 + R38 + R39 modes)
        # (label, row_extra, exp_p2, exp_f3b, exp_rand, exp_geom, exp_o3s, exp_o3s_k, exp_omp)
        cases = [
            ('F0L', dict(stack='F0L', report_stack='F0L', user_stack='F0L', native_record='native_F0L_scope2.json'),
             'false', 'false', 'false', 'false', 'false', None, None),
            ('AV-R', dict(stack='F0L', report_stack='AV-R', user_stack='AV-R', native_record='native_AV-R_scope2.json'),
             'false', 'false', 'true', 'false', 'false', None, None),
            ('AV-G', dict(stack='F0L', report_stack='AV-G', user_stack='AV-G', native_record='native_AV-G_scope2.json'),
             'false', 'false', 'false', 'true', 'false', None, None),
            ('AV-O3S', dict(stack='F0L', report_stack='AV-O3S', user_stack='AV-O3S', native_record='native_AV-O3S_scope2.json'),
             'false', 'false', 'true', 'false', 'true', '4', '1'),
            ('EtP', dict(stack='F0L', report_stack='EtP', user_stack='EtP', native_record='native_EtP_v13.json'),
             'false', 'false', 'true', 'true', 'false', None, None),
            ('F0L-KMR', dict(stack='F0L', report_stack='F0L', user_stack='F0L-KMR', native_record='native_F0L_KMR.json'),
             'false', 'false', 'false', 'false', 'false', None, None),
            ('F3a', dict(stack='F0L', report_stack='F3a', user_stack='F3a', native_record='native_F3a_scope2.json'),
             'true', 'false', 'false', 'false', 'false', None, None),
            ('F3b', dict(stack='F0L', report_stack='F3b', user_stack='F3b', native_record='native_F3b_scope2.json'),
             'false', 'true', 'false', 'false', 'false', None, '1'),
            ('F3ab', dict(stack='F0L', report_stack='F3ab', user_stack='F3ab', native_record='native_F3ab_scope2.json'),
             'true', 'true', 'false', 'false', 'false', None, '1'),
            ('F3ap', dict(stack='F0L', report_stack='F3ap', user_stack='F3ap', native_record='native_F3ap_scope2.json'),
             'true', 'false', 'false', 'false', 'false', None, None),
            ('F3abp', dict(stack='F0L', report_stack='F3abp', user_stack='F3abp', native_record='native_F3abp_scope2.json'),
             'true', 'true', 'false', 'false', 'false', None, '1'),
            ('Cand-AV-R', dict(stack='F0L', report_stack='Cand-AV-R', user_stack='Cand-AV-R', native_record='native_Cand-AV-R_scope2.json'),
             'true', 'false', 'true', 'false', 'false', None, None),
            ('Cand-AV-O3S', dict(stack='F0L', report_stack='Cand-AV-O3S', user_stack='Cand-AV-O3S', native_record='native_Cand-AV-O3S_scope2.json'),
             'true', 'false', 'true', 'false', 'true', '4', '1'),
            ('Cand-AV-G', dict(stack='F0L', report_stack='Cand-AV-G', user_stack='Cand-AV-G', native_record='native_Cand-AV-G_scope2.json'),
             'true', 'false', 'false', 'true', 'false', None, None),
        ]

        captured_envs = {}
        for label, extra, exp_p2, exp_f3b, exp_rand, exp_geom, exp_o3s, exp_k, exp_omp in cases:
            row = dict(scene='baseline', model_payload_audit=False, **extra)
            stale = {
                'CARE_P2_OCCUPIED_METRIC_QP': 'true',
                'CARE_F3B_GUIDANCE_ENABLED': 'true',
                'CARE_F3B_TRACE_FILE': '/tmp/stale_leaked.jsonl',
                'CARE_AV_O3S_ENABLED': 'true',
                'CARE_AV_O3S_K': '99',
                'CARE_ETP_NATIVE_CACHE': '/tmp/stale_cache',
            }
            env, folder = invoke(fake_out, tmp_root, world_file, f'pos_{label}', row, pre_env=stale)
            captured_envs[label] = env
            assert env['CARE_P2_OCCUPIED_METRIC_QP'] == exp_p2, f'{label}: P2 mismatch'
            assert env['CARE_F3B_GUIDANCE_ENABLED'] == exp_f3b, f'{label}: F3B mismatch'
            assert env['CARE_AV_RANDOM_VIEW'] == exp_rand, f'{label}: RANDOM_VIEW mismatch'
            assert env['CARE_AV_GEOMETRIC_GUIDANCE'] == exp_geom, f'{label}: GEOM mismatch'
            assert env['CARE_AV_O3S_ENABLED'] == exp_o3s, f'{label}: O3S mismatch'
            if exp_k is None:
                assert 'CARE_AV_O3S_K' not in env, f'{label}: leaked CARE_AV_O3S_K'
            else:
                assert env.get('CARE_AV_O3S_K') == exp_k, f'{label}: CARE_AV_O3S_K={env.get("CARE_AV_O3S_K")}'
            if exp_o3s == 'true':
                cache = Path(env['CARE_ETP_NATIVE_CACHE'])
                if label == 'Cand-AV-O3S':
                    assert cache == RT39 / 'Cand-AV-O3S/native_geometry', f'bad cache: {cache}'
                    assert (cache / 'oracle_cache/care_a1_5adbb19e41f9ddc4d481.so').is_file()
            elif label != 'EtP':
                assert 'CARE_ETP_NATIVE_CACHE' not in env, f'{label}: leaked CARE_ETP_NATIVE_CACHE'
            if exp_omp is None:
                assert 'OMP_NUM_THREADS' not in env, f'{label}: unexpected OMP_NUM_THREADS'
            else:
                assert env.get('OMP_NUM_THREADS') == exp_omp, f'{label}: OMP={env.get("OMP_NUM_THREADS")}'
            if exp_f3b == 'false':
                assert 'CARE_F3B_TRACE_FILE' not in env, f'{label}: leaked CARE_F3B_TRACE_FILE'
            ec = json.loads((folder / 'effective_controls.json').read_text(encoding='utf-8'))
            assert ec == env
            print(
                f'MATRIX_OK {label:12s} P2={env["CARE_P2_OCCUPIED_METRIC_QP"]:5s} '
                f'RAND={env["CARE_AV_RANDOM_VIEW"]:5s} GEOM={env["CARE_AV_GEOMETRIC_GUIDANCE"]:5s} '
                f'O3S={env["CARE_AV_O3S_ENABLED"]:5s} K={env.get("CARE_AV_O3S_K", "-"):2s} '
                f'F3B={env["CARE_F3B_GUIDANCE_ENABLED"]:5s} OMP={env.get("OMP_NUM_THREADS", "-")}',
                flush=True,
            )

        # 2. Negative fail-closed manifest/switch checks
        fail_closed_cases = [
            ('Cand-AV-R_with_F0L', dict(stack='F0L', report_stack='Cand-AV-R', user_stack='Cand-AV-R', native_record='native_F0L_scope2.json'), 'p2_occupied_metric_qp'),
            ('Cand-AV-R_with_AVR', dict(stack='F0L', report_stack='Cand-AV-R', user_stack='Cand-AV-R', native_record='native_AV-R_scope2.json'), 'p2_occupied_metric_qp'),
            ('Cand-AV-R_with_F3a', dict(stack='F0L', report_stack='Cand-AV-R', user_stack='Cand-AV-R', native_record='native_F3a_scope2.json'), 'p2_trust_region_fix'),
            ('Cand-AV-R_with_F3ap', dict(stack='F0L', report_stack='Cand-AV-R', user_stack='Cand-AV-R', native_record='native_F3ap_scope2.json'), 'Manifest mode mismatch'),
            ('Cand-AV-R_with_CandG', dict(stack='F0L', report_stack='Cand-AV-R', user_stack='Cand-AV-R', native_record='native_Cand-AV-G_scope2.json'), 'Manifest mode mismatch'),
            ('Cand-AV-R_with_f3b', dict(stack='F0L', report_stack='Cand-AV-R', user_stack='Cand-AV-R', native_record='native_Cand-AV-R_scope2.json', f3b_guidance=True), 'CARE_F3B_GUIDANCE_ENABLED'),
            ('Cand-AV-G_with_F0L', dict(stack='F0L', report_stack='Cand-AV-G', user_stack='Cand-AV-G', native_record='native_F0L_scope2.json'), 'p2_occupied_metric_qp'),
            ('Cand-AV-G_with_AVG', dict(stack='F0L', report_stack='Cand-AV-G', user_stack='Cand-AV-G', native_record='native_AV-G_scope2.json'), 'p2_occupied_metric_qp'),
            ('Cand-AV-G_with_F3a', dict(stack='F0L', report_stack='Cand-AV-G', user_stack='Cand-AV-G', native_record='native_F3a_scope2.json'), 'p2_trust_region_fix'),
            ('Cand-AV-G_with_F3ap', dict(stack='F0L', report_stack='Cand-AV-G', user_stack='Cand-AV-G', native_record='native_F3ap_scope2.json'), 'Manifest mode mismatch'),
            ('Cand-AV-G_with_CandR', dict(stack='F0L', report_stack='Cand-AV-G', user_stack='Cand-AV-G', native_record='native_Cand-AV-R_scope2.json'), 'Manifest mode mismatch'),
            ('Cand-AV-O3S_with_F0L', dict(stack='F0L', report_stack='Cand-AV-O3S', user_stack='Cand-AV-O3S', native_record='native_F0L_scope2.json'), 'p2_occupied_metric_qp'),
            ('Cand-AV-O3S_with_AVO3S', dict(stack='F0L', report_stack='Cand-AV-O3S', user_stack='Cand-AV-O3S', native_record='native_AV-O3S_scope2.json'), 'p2_occupied_metric_qp'),
            ('Cand-AV-O3S_with_F3a', dict(stack='F0L', report_stack='Cand-AV-O3S', user_stack='Cand-AV-O3S', native_record='native_F3a_scope2.json'), 'p2_trust_region_fix'),
            ('Cand-AV-O3S_with_F3ap', dict(stack='F0L', report_stack='Cand-AV-O3S', user_stack='Cand-AV-O3S', native_record='native_F3ap_scope2.json'), 'Manifest mode mismatch'),
            ('Cand-AV-O3S_with_badK', dict(stack='F0L', report_stack='Cand-AV-O3S', user_stack='Cand-AV-O3S', native_record='native_Cand-AV-O3S_badK.json'), 'av_o3s_k==4'),
            ('F3ap_with_F3a', dict(stack='F0L', report_stack='F3ap', user_stack='F3ap', native_record='native_F3a_scope2.json'), 'p2_trust_region_fix'),
            ('F3abp_with_F3ap', dict(stack='F0L', report_stack='F3abp', user_stack='F3abp', native_record='native_F3ap_scope2.json'), 'f3b_guidance'),
        ]
        for label, extra, expected_substr in fail_closed_cases:
            row = dict(scene='baseline', model_payload_audit=False, **extra)
            try:
                invoke(fake_out, tmp_root, world_file, f'neg_{label}', row)
            except RuntimeError as exc:
                assert expected_substr in str(exc), f'{label}: unexpected error {exc}'
                print(f'FAIL_CLOSED_OK {label:22s} -> {exc}', flush=True)
            else:
                raise AssertionError(f'{label}: expected RuntimeError, succeeded instead!')

        # 3. Synthetic qualify_records.qualify() positive & negative tests for Cand-AV-{R,O3S,G}
        q_pos = 0
        q_neg = 0

        # 3a. Cand-AV-R positive rehearsal
        build_synthetic_window(
            fake_out, 'q_pos_cand_avr', 'Cand-AV-R', captured_envs['Cand-AV-R'],
            rehearsal=True, selection_q=0, guidance_q=2,
            random_rows=[dict(VisCDF_queries=0, choice=dict(candidate_poses=3, filter_calls=3))],
        )
        res = run_qualify_with_fake_out(fake_out, 'q_pos_cand_avr')
        assert res['qualified'] is True, f'q_pos_cand_avr failed: {res["errors"]}'
        q_pos += 1

        # 3b. Cand-AV-R negative (budget > 4, P2 off)
        bad_avr_env = dict(captured_envs['Cand-AV-R'], CARE_P2_OCCUPIED_METRIC_QP='false')
        build_synthetic_window(
            fake_out, 'q_neg_cand_avr', 'Cand-AV-R', bad_avr_env,
            rehearsal=True, selection_q=1, guidance_q=2,
            random_rows=[dict(VisCDF_queries=0, choice=dict(candidate_poses=5, filter_calls=5))],
        )
        res = run_qualify_with_fake_out(fake_out, 'q_neg_cand_avr')
        assert res['qualified'] is False
        assert any('Non-neural selection queried V1' in e for e in res['errors'])
        assert any('budget/query contract violated' in e for e in res['errors'])
        assert any('P2 occupied metric QP switch not active' in e for e in res['errors'])
        q_neg += 1

        # 3c. Cand-AV-O3S positive rehearsal (K=4, pose_cap=32)
        build_synthetic_window(
            fake_out, 'q_pos_cand_avo3s', 'Cand-AV-O3S', captured_envs['Cand-AV-O3S'],
            rehearsal=True, selection_q=0, guidance_q=2,
            random_rows=[dict(VisCDF_queries=0, choice=dict(candidate_poses=12, filter_calls=4, o3_calls=1, map_msgs_received=3))],
        )
        res = run_qualify_with_fake_out(fake_out, 'q_pos_cand_avo3s')
        assert res['qualified'] is True, f'q_pos_cand_avo3s failed: {res["errors"]}'
        q_pos += 1

        # 3d. Cand-AV-O3S negative (K=16, no O3 calls, no map msgs)
        bad_o3s_env = dict(captured_envs['Cand-AV-O3S'], CARE_AV_O3S_K='16')
        build_synthetic_window(
            fake_out, 'q_neg_cand_avo3s', 'Cand-AV-O3S', bad_o3s_env,
            rehearsal=True, selection_q=0, guidance_q=2,
            random_rows=[dict(VisCDF_queries=0, choice=dict(candidate_poses=4, filter_calls=4, o3_calls=0, map_msgs_received=0))],
        )
        res = run_qualify_with_fake_out(fake_out, 'q_neg_cand_avo3s')
        assert res['qualified'] is False
        assert any('CARE_AV_O3S_K must equal 4' in e for e in res['errors'])
        assert any('never invoked O3 scoring' in e for e in res['errors'])
        assert any('received no read-only map messages' in e for e in res['errors'])
        q_neg += 1

        # 3e. Cand-AV-G positive rehearsal
        build_synthetic_window(
            fake_out, 'q_pos_cand_avg', 'Cand-AV-G', captured_envs['Cand-AV-G'],
            rehearsal=True, selection_q=3, guidance_q=0, legacy_frontier=True,
        )
        res = run_qualify_with_fake_out(fake_out, 'q_pos_cand_avg')
        assert res['qualified'] is True, f'q_pos_cand_avg failed: {res["errors"]}'
        q_pos += 1

        # 3f. Cand-AV-G negative (guidance queried V1, no legacy_frontier, O3S enabled)
        bad_avg_env = dict(captured_envs['Cand-AV-G'], CARE_AV_O3S_ENABLED='true')
        build_synthetic_window(
            fake_out, 'q_neg_cand_avg', 'Cand-AV-G', bad_avg_env,
            rehearsal=True, selection_q=3, guidance_q=1, legacy_frontier=False,
        )
        res = run_qualify_with_fake_out(fake_out, 'q_neg_cand_avg')
        assert res['qualified'] is False
        assert any('Geometry guidance queried V1' in e for e in res['errors'])
        assert any('legacy frontier' in e for e in res['errors'])
        assert any('CARE_AV_O3S_ENABLED disabled' in e for e in res['errors'])
        q_neg += 1

        print(
            f'R39_RUNTIME_MATRIX_PASS positive={len(cases)} fail_closed={len(fail_closed_cases)} '
            f'qualify_pos={q_pos} qualify_neg={q_neg}',
            flush=True,
        )


if __name__ == '__main__':
    main()
