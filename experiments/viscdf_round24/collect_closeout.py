"""Read-only round24 closeout checks and inline-report data, never task authority.

This deliberately accepts the authorized failed-M branch. A failed model is
reported as failed; historical bench receipts cannot qualify a corrected model.
"""
import json
import subprocess
from round24_common import *


def read(path):
    return json.loads(Path(path).read_text())


def allocated(roots):
    seen = set()
    total = 0
    for root in roots:
        if not root.exists():
            continue
        for path in [root, *root.rglob('*')]:
            if path.is_symlink():
                continue
            info = path.stat()
            key = (info.st_dev, info.st_ino)
            if key not in seen:
                seen.add(key)
                total += info.st_blocks * 512
    return total


def run():
    protocol = read(OUT/'protocol.json')
    assessment = read(OUT/'TB2/V4/assessment.json')
    M = sha(OUT/'TB2/e_M.json')
    S = sha(OUT/'TB2/e_S.json')
    assert not assessment['qualified']
    assert assessment['role_sha256'] == dict(M=M, S=S)
    assert assessment['coverage']['all']['M']['passed'] == 479
    assert not read(OUT/'qualification/TB2_M.json')['qualified']
    assert read(OUT/'TB2/M_correction_once.json')['used'] == 1
    windows = []
    for file in sorted((OUT/'windows').glob('c634av*/result.json')):
        result = read(file)
        tag = result['tag']
        log = read(file.parent/'record_qualification.json')
        assert result['valid'] and result['safety_pass'] and log['qualified']
        assert not result['reached']
        assert result['S6_passed'] and not result['original_continuations']
        binding = read(file.parent/'controller_fingerprint.json')
        assert binding['qualified'] and binding['actual_fingerprint'] == CONTROLLER
        assert read(file.parent/'live_attestation.json')['native_manifest_sha256'] == '2c3f07b79091386645192a156ca010a73e2f54370776fa761314ccc17834f8b5'
        revised = read(OUT/'CF_AV_corrected_M/CF'/tag/'result.json')
        assert revised['parameter_sha256'] == M
        assert revised['original_task_result_sha256'] == sha(file)
        assert revised['all_requested_samples_evaluated']
        roots = [OUT/name/tag for name in ('windows', 'CF', 'VisCDF_online', 'contacts', 'current_retention')]
        roots.append(OUT/'CF_AV_corrected_M/CF'/tag)
        windows.append(dict(tag=tag, case=result['case'], scene=result['scene'], stack=result['stack'],
                            first_valid_result_sha256=sha(file), reached=result['reached'],
                            final_distance_cm=result['final_distance_cm'],
                            waiting_s=result['near_static_before_success_s'], waiting_count=result['waiting_count'],
                            longest_stagnation_s=result['longest_stagnation_before_success_s'],
                            d_min_mm=1000*result['d_min_m'], penetration_upper_mm=result['penetration_upper_mm'],
                            observation_targets=result['observation_count'], arrivals=result['observation_arrivals'],
                            seen_any=result['selected_then_seen_any'], seen_selected=result['selected_then_seen_sensor'],
                            seen_censored=result['selected_then_seen_any_censored'], prior_cells=result['prior_dependency_cells'],
                            CF_M_candidate_fraction=revised['modes'][0]['tube_below_h_fraction_interval'],
                            CF_M_unsupported_fraction=revised['unsupported_fail_closed_fraction'],
                            retained_allocated_bytes=allocated(roots),
                            retained_size_scope='Current evidence trees windows/CF/VisCDF_online/contacts/current_retention and versioned corrected-CF side output; inode-deduplicated allocated bytes. Shared builds and private ROS log replicas excluded.',
                            LOG_filter_candidates=log['native_filter_candidates'], LOG_filters_complete=log['nonempty_filter_fields'],
                            LOG_unbound=log['direct_DR_unbound']))
    assert len(windows) == 18
    original_N = read(OUT/'qualification/AVA_CONDITION.json')['AVN_results_sha256']
    assert sorted(original_N) == sorted(r['first_valid_result_sha256'] for r in windows if r['stack']=='AV-N')
    cf = read(OUT/'CF_tables_final.json')
    assert cf['e_M_sha256'] == M
    assert len(cf['CF_S']) == 18
    generation = read(OUT/'GEN/manifest.json')
    loading = read(OUT/'GEN/loading.json')
    assert len(generation['scenes']) == 40 and generation['loading_complete']
    assert loading['qualified'] and len(loading['rows']) == 40
    design = {r['index']:r for r in read(OUT/'GEN/design.json')['rows']}
    for scene in generation['scenes']:
        assert scene['feasible'] and scene['loaded']
        for key in ('seed','category','case','split'):
            assert scene[key] == design[scene['index']][key]
        folder = OUT/'GEN'/('%02d'%scene['index'])
        assert sha(folder/'scene.world') == scene['scene_sha256']
        assert sha(folder/'feasible_path.npz') == scene['path_sha256']
    assert sum(r['split']=='development' for r in generation['scenes']) == 10
    assert sum(r['split']=='test' for r in generation['scenes']) == 30
    stop = STUDY/'612_round21/online_stop.json'
    assert sha(stop) == protocol['protected612_sha256']
    peak = max_gap = max_age = 0
    samples = paused = scan_errors = 0
    for line in (DISK/'every_2s.jsonl').open():
        row = json.loads(line)
        if row['wall_ns'] < protocol['start_wall_ns']:
            continue
        samples += 1
        peak = max(peak, row.get('project_upper_bytes') or 0)
        max_gap = max(max_gap, row.get('record_gap_s') or 0)
        max_age = max(max_age, row.get('whole_scan_age_s') or 0)
        paused += bool(row.get('pause_starts'))
        scan_errors += bool(row.get('scan_error'))
    launch_ages = [read(p)['disk']['whole_scan_age_s'] for p in (OUT/'windows').glob('c634*/prearm_disk.json')]
    current = read(DISK/'live.json')
    first = read(OUT/'windows/first_task_disk.json')
    assert peak < 100_000_000_000 and max_gap <= 4 and max(launch_ages) <= 120
    assert first['project_upper_bytes'] <= 75_000_000_000
    assert read(OUT/'LC/current.json')['formal'] == 18
    assert read(OUT/'LC/current.json')['non_motion'] == 4
    protected_heads = {}
    for name, expected in [('online-planner-612','5c520975dee8a2ad1cff47147fe9511d14d2997b'),
                           ('viscdf-tb1-round23','43532ef2630ab6d8bd2e7c83032ce6ad72f3552c')]:
        folder = ROOT/'.worktrees'/name
        if not folder.exists():
            if name == 'viscdf-tb1-round23':
                # The previous branch may have a descriptive worktree name;
                # find its existing checkout without creating or modifying one.
                listing = subprocess.check_output(['git','worktree','list','--porcelain'],cwd=ROOT,text=True)
                entries = [dict(line.split(' ',1) for line in block.splitlines() if ' ' in line)
                           for block in listing.strip().split('\n\n')]
                folder = Path(next(e['worktree'] for e in entries if e.get('HEAD') == expected))
            else:
                raise RuntimeError('Protected612 worktree missing')
        actual = subprocess.check_output(['git','rev-parse','HEAD'],cwd=folder,text=True).strip()
        assert actual == expected
        protected_heads[str(folder)] = actual
    value = dict(completed_wall_ns=time.time_ns(), failed_model_branch_complete=True, current_M_qualified=False,
                 M_sha256=M, S_sha256=S, windows=windows, GEN=generation['scenes'],
                 disk=dict(start_bytes=protocol['start_disk']['project_upper_bytes'],
                           first_formal_bytes=first['project_upper_bytes'],
                           first_formal_prearm_upper_bytes=read(OUT/'windows/c634avn002e1/prearm_disk.json')['disk']['project_upper_bytes'],
                           peak_upper_bytes=peak, end_upper_bytes=current['project_upper_bytes'],
                           heartbeat_max_gap_s=max_gap, whole_scan_max_age_s=max_age,
                           launch_scan_max_age_s=max(launch_ages), samples=samples,
                           paused_samples=paused, scan_error_samples=scan_errors),
                 protected612_stop_sha256=sha(stop),
                 protected_branch_heads=protected_heads,
                 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORKTREE,text=True).strip(),
                 no_component_release=True, V2_not_trained=True)
    save(OUT/'checks/closeout.json',value)
    print(json.dumps(dict(windows=len(windows),GEN=len(generation['scenes']),disk=value['disk'],M_qualified=False),indent=2))


if __name__ == '__main__':
    run()
