"""Rebuild the Round32 paper package from closed evidence, including all v4 tables."""
import collections
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

from common32 import HERE, OUT, R31, STUDY, SYSTEM_PYTHON, WORKTREE, save, sha


def historical_recheck():
    # The historical replay loads the original Round31 module namespace in a
    # fresh interpreter. Neither its inputs nor its output receipts are edited.
    label = 'v5_' + str(time.time_ns())
    subprocess.run([str(SYSTEM_PYTHON), '-u', str(HERE / 'paper_recheck32.py'), label],
                   cwd=WORKTREE, check=True)
    return OUT / 'DK/paper_rechecks' / label / 'completed.json'


def draft(used, parent_hash, model_sha):
    schemes = []
    for name, stacks in (
        ('A', ['F2', 'AV-R2', 'AV-RG2', 'EtP2']),
        ('B', ['F2', 'AV-R2', 'AV-RG2', 'EtP2', 'AV-O3']),
    ):
        count = 29 * len(stacks)
        images = 51_000_000 * len(stacks)
        persistent = used + 58_000_000 * count + images
        schemes.append(dict(scheme=name, count=count, stacks=stacks, image_bytes=images,
                            window_bytes=58_000_000, persistent_bytes=persistent,
                            estimated_peak_bytes=persistent + 4_000_000_000,
                            budget_with_start_reserve_bytes=persistent + 14_000_000_000))
    return dict(draft_only=True, effective=False, user_approval_required=True,
                provisional_reference_sha256=parent_hash, F2_final_certified=False,
                model='V1', model_sha256=model_sha, window_sim_s=60, schemes=schemes,
                primary='F2 vs AV-R2. Claim faster only when ratio < 1, paired CI excludes 1 and two-sided p < 0.05.',
                secondary='F2 vs EtP2, F2 vs AV-RG2 and, for B, F2 vs AV-O3. Holm within these comparisons.',
                analysis='Scene-level bootstrap of time ratio, 10,000 samples. Unreached windows are 60 s. Wall time is a separate measure.',
                scene_policy='Use the full frozen test set unless provably illegal starts or goals are documented and approved. Preserve the existing test seal.',
                preconditions=['Complete F2-4 and decide remaining component work', 'Pass F2 development gate',
                               'Audit and qualify controls', 'Meet storage reserve', 'Obtain approval of this draft'])


def run():
    proof_path = historical_recheck()
    destination = OUT / 'PKG/v5'
    sources = {}
    outputs = []

    def source(path):
        path = Path(path)
        sources[str(path)] = dict(file=str(path), sha256=sha(path))
        return path

    def read(path):
        return json.loads(source(path).read_text())

    def emit(name, value):
        path = destination / (name + '.json')
        save(path, value)
        outputs.append(dict(name=name, file=str(path), sha256=sha(path)))

    historical = read(proof_path)
    assert historical['qualified'] and historical['original58_recomputed_equal'] == 58
    for row in historical['rows']:
        emit('v4/' + row['name'], read(row['file']))
        assert outputs[-1]['sha256'] == row['expected']

    reference = read(OUT / 'P1/reference_facts.json')
    emit('round32_reference', reference)
    cube_files = ('P2_closed', 'CUBE1_literal_cell_depth', 'CUBE1_native_mask22',
                  'CUBE2_delta0_libfcl', 'CUBE2_delta_measured', 'CUBE3_delta_measured',
                  'CUBE4_libfcl_mesh_reference')
    emit('round32_cube', {name: read(OUT / 'CUBE' / f'{name}.json') for name in cube_files})
    disk_stop = read(OUT / 'DR/F2_4_disk_stop.json')
    registrations = read(OUT / 'LC/current.json')
    emit('round32_storage', dict(stop=disk_stop,
         schedule=[read(OUT / variant / 'stage_peak_estimate.json') for variant in ('F2_1r1','F2_3','F2_4')],
         saved_parent=read(OUT / 'DK/images_completed.json')))

    from paper_bundle import replay
    by_cohort = collections.defaultdict(list)
    replayed = []
    candidates = {'REF', 'F2_1r1_DEV', 'F2_3_DEV', 'F2_4_DEV'}
    progress = [json.loads(line) for line in source(OUT / 'windows/starts.jsonl').read_text().splitlines()]
    # Retained core verification recomputes the measurements into v5, with the
    # handoff path used only for comparing the original derived receipt.
    for start in progress:
        cohort, tag = start['cohort'], start['tag']
        if cohort not in candidates:
            continue
        compression = OUT / 'compression29' / f'{tag}.json'
        if not compression.exists():
            continue
        retained = read(compression)
        assert retained['status'] == 'completed'
        package = source(retained['core'])
        assert sha(package) == retained['core_sha256']
        previous = read(package.with_suffix('.replay.json'))
        target = destination / 'replayed' / f'{tag}.json'
        def keep_original(path, data):
            if path == package.with_suffix('.replay.json'):
                save(target, data)
            else:
                save(path, data)
        with patch('paper_bundle.save', keep_original):
            actual = replay(32, tag)
        for field in ('actual_recomputed_fields', 'target_denominators'):
            assert actual[field] == previous[field], (tag, field)
        replayed.append(dict(tag=tag, replay_sha256=sha(target), matched_previous=True))

        with zipfile.ZipFile(package) as packet:
            result = json.loads(packet.read('window/result.json'))
            metrics = 'window/F2_decision_metrics.json'
            metrics = json.loads(packet.read(metrics)) if metrics in packet.namelist() else None
            advisory = collections.Counter()
            for path in packet.namelist():
                if '/f1_decisions_' in path and path.endswith('.jsonl'):
                    advisory.update(v['kind'] for v in map(json.loads, packet.read(path).splitlines()))
        cause_file = OUT / 'failure_causes' / f'{tag}.json'
        cause = None if result['reached'] else read(cause_file)
        by_cohort[cohort].append(dict(index=start['index'],tag=tag,task=result['case'],
             layout=result['scene'],dev_scene=result.get('generated_scene_index'),
             reached=result['reached'],sim_s=result['arrival_sim_s'],final_distance_cm=result['final_distance_cm'],
             d_min_mm=result['d_min_m']*1000,contacts=result['moving_contact_frames'],
             continuations=result['original_continuations'],RTF_min=result['RTF_min'],
             RTF_median=result['RTF_median'],cause=cause,decision_metrics=metrics,advisory_events=dict(advisory)))

    decisions = {name: read(OUT / name / 'retention_decision.json')
                 for name in ('F2_1r1', 'F2_3')}
    emit('round32_incremental', dict(groups=by_cohort, retention_decisions=decisions,
         F2_2='Skipped by CUBE conditions', F2_4='Incomplete under disk hold',
         F2_5='Pending final evidence assessment', authorized_component_retests=3,
         component_retests_used=0, further_starts_on_hold=True))
    emit('round32_dev17', read(OUT / 'P3/dev17_exact_map_timing.json'))
    model_sha = '4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002'
    parent_hash = sha(source(OUT / 'c/native_F0L_scope2.json'))
    plan = draft(disk_stop['disk']['project_upper_bytes'], parent_hash, model_sha)
    emit('round32_test_draft', plan)
    save(OUT / 'P5/test_amendment_draft.json', plan)
    emit('round32_start_counts', {k: v for k,v in registrations.items() if k != 'rows'})
    emit('round32_replay_proof', dict(rows=replayed, count=len(replayed), all_matched=True))
    missing = ['F2-4 dev39 and old9 blocked before arm by disk reserve', 'F2-5 decision pending complete evidence',
               'Final F2 and dev-B followup pending', 'Control stacks and EtP2 have no qualifying F2',
               'Test set excluded from this round']
    for path in (Path(__file__), HERE/'paper_recheck32.py', HERE/'paper_bundle.py', HERE/'dev17_map_join32.py'):
        source(path)
    manifest = dict(version='v5', historical_tables_rebuilt_equal=58, round32_core_replays=len(replayed),
                    inputs=list(sources.values()), outputs=outputs, missing=missing,
                    round_complete=False, offline_only=True,
                    one_command='cd .worktrees/viscdf-paper-round26 && /usr/bin/python3 experiments/viscdf_round32/package32.py')
    save(destination / 'manifest.json', manifest)
    print('PAPER_V5',len(outputs),'tables',len(replayed),'current core replays',sha(destination/'manifest.json'),flush=True)


if __name__ == '__main__':
    run()
