"""Reproduce round-seven physical receipts from the retained evidence alone."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from brake_start_trials import STUDY, read
from calibrate_tracking_envelope import save_json, sha
from retain_round2 import check_case
from score_start_motion import score as score_starts


def select_windows(report, expected):
    rows = report['windows']
    tags = {row['tag'] for row in rows}
    slots = {(row['stage'], row['scene'], row['repeat']) for row in rows}
    if not report['complete'] or len(rows) != 12 or len(slots) != 12 or len(tags) != 12 or tags != set(expected):
        raise ValueError('Report differs from independent physical startup cohort')
    return {row['tag']: row['stage'] for row in rows}


def verify_window(output, scratch, tag, phase):
    online = output / 'online'
    source = output / phase / 'window_inputs' / tag
    manifest = check_case(source)
    score_file = online / 'windows' / (tag + '.json')
    row = read(score_file)
    if manifest['archive_sha256'] != row['archive_sha256']:
        raise ValueError('Original archive digest differs from scored window: ' + tag)

    replay = score_starts(scratch, tag, scratch / 'replay')
    if replay != read(output / phase / (tag + '_start_motion.json')):
        raise ValueError('Issued trajectory ownership differs after archival replay: ' + tag)
    for key in ('contact_audit', 'r_audit', 'h_audit'):
        if not (online / row['safety_evidence'][key]).is_file():
            raise FileNotFoundError(row['safety_evidence'][key])

    parts = row['portions']
    portions = parts['M2']
    total = row['metrics']['M2_near_static_s']
    estimates = [sum(portions[k] for k in ('hold_s', 'executing_slow_s',
                                            'executing_tracking_lag_s', 'missing_evidence_s'))]
    estimates.extend(sum(v['wall_s'] for v in parts[k].values()) for k in ('A_E_time', 'A_E_source'))
    deviation = max(abs(v - total) for v in estimates)
    if deviation > .0005:
        raise ValueError('Near-static time partitions differ by more than 0.5 ms: ' + tag)
    commits = row['metrics']['M9_commits']
    if not commits and (row['metrics']['M9_mean_committed_prefix_ros_s'] is not None
                        or row['S3']['execution_contract_status'] != 'no_opportunity'
                        or row['start']['Z1'] != 'no_opportunity'):
        raise ValueError('Zero signatures counted as an observed execution: ' + tag)
    return dict(tag=tag, archive_sha256=manifest['archive_sha256'], retained_files_verified=len(manifest['files']),
                retained_bag_sha256=manifest['raw_bag_sha256'], score_sha256=sha(score_file),
                all_per_owner_results_independently_replayed_from_sealed_inputs=True,
                commits=commits, M2_balancing_error_s=deviation, physical_frames=row['S2']['physical_frames'],
                issued_trajectory_owners=len(replay['owners']),
                contact_evidence_sha256=sha(online / row['safety_evidence']['contact_audit']))


def verify(workspace):
    output = workspace.resolve() / STUDY / '612_round7'
    online = output / 'online'
    startup = read(output / 'startup/scheduling_cohorts.json')
    cohorts = {}
    cases = {}
    for name, key, folder in (('original', 'original', online), ('clean_host', 'uniform_background', online / 'clean_host')):
        selected = select_windows(read(folder / 'online_results.json'), startup[key])
        cases.update(selected)
        cohorts[name] = dict(tags=sorted(selected), same_as_collection_receipts=True,
                             table_sha256=sha(folder / 'windows.csv'),
                             range_table_sha256=sha(folder / 'scenario_metric_ranges.csv'))
    if len(cases) != 15 or len(set(cohorts['original']['tags']) & set(cohorts['clean_host']['tags'])) != 9:
        raise ValueError('Expected three clean-load repeats and nine shared windows')
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        for phase in ('baseline', 'g2'):
            isolated = scratch / STUDY / '612_round7' / phase
            isolated.mkdir(parents=True)
            (isolated / 'window_inputs').symlink_to(output / phase / 'window_inputs', target_is_directory=True)
        results = [verify_window(output, scratch, tag, cases[tag]) for tag in sorted(cases)]
    return dict(complete=True, shared_unique_windows=len(cases), sets=cohorts, windows=results,
                protocol='Independent startup cohorts, every retained file digest, complete trajectory-owner '
                         'replay from sealed inputs only and three independent near-static time partitions.',
                verification_source_sha256=sha(Path(__file__)),
                source_command='experiments/online_handoff_612/verify_round7_delivery.py --workspace ROOT')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    workspace = parser.parse_args().workspace
    report = verify(workspace)
    save_json(workspace / STUDY / '612_round7/online/delivery_check.json', report)
    print('Verified %d independent physical windows.' % report['shared_unique_windows'])
