"""Supplement P2 retained-receipt scorer agreement with P1' count-scoring key.

Recomputes O3 candidate ranking on the exact same retained, filter-passing
moments as ``scores36.py`` (``SCORE/retained_receipt_pilot.json``) using the
P1' lexicographic count-scoring key:
  1. own_sid_visible_count   (maximize)
  2. any_sensor_visible_count (maximize)
  3. -||q_cand - q_current||_2 (maximize, i.e. closer to q_current)
  4. -orig_index             (maximize, i.e. earlier native filter receipt)

Does NOT modify ``SCORE/retained_receipt_pilot.json`` or any v9 manifest file.
"""
from collections import Counter
import json
import sys
import time
import zipfile

import numpy as np

from common36 import OUT, R34, ROOT, read, save, sha
from h2_36 import oracle_model
from map_resolution import prepare_lattice
from scores36 import observed_pools, window_maps


def q_current_lookup(packet, events_ros_ns):
    """Return exact q_current at each selection ros_ns from window/physical_distances.npz."""
    out = {}
    with zipfile.ZipFile(packet) as archive:
        with archive.open('window/physical_distances.npz') as stream:
            npz = np.load(stream)
            t_ns = npz['t_ns']
            q_arr = npz['q']
            for ros_ns in events_ros_ns:
                idx = int(np.searchsorted(t_ns, ros_ns, side='right')) - 1
                if idx < 0:
                    raise RuntimeError(f'No causal q_current sample at ros_ns={ros_ns}')
                diff_ns = int(ros_ns) - int(t_ns[idx])
                out[int(ros_ns)] = (q_arr[idx].astype(float), int(t_ns[idx]), diff_ns)
    return out


def classify_disagreement(candidates, idx_viscdf, idx_o3_count):
    cv = candidates[idx_viscdf]
    co = candidates[idx_o3_count]
    if co['own_sid_visible_count'] > cv['own_sid_visible_count']:
        return 'o3_strictly_more_own_sid'
    if co['own_sid_visible_count'] < cv['own_sid_visible_count']:
        return 'unexpected_o3_fewer_own_sid'
    if co['any_sensor_visible_count'] > cv['any_sensor_visible_count']:
        return 'tie_own_sid_o3_more_any_sensor'
    if co['any_sensor_visible_count'] < cv['any_sensor_visible_count']:
        return 'unexpected_o3_fewer_any_sensor'
    if co['joint_dist_to_q_current_rad'] < cv['joint_dist_to_q_current_rad']:
        return 'tie_visibility_joint_dist_tiebreak'
    if co['joint_dist_to_q_current_rad'] > cv['joint_dist_to_q_current_rad']:
        return 'unexpected_o3_farther_joint_dist'
    return 'tie_all_orig_index'


def evaluate():
    import torch
    from types import SimpleNamespace

    torch.set_num_threads(1)
    native = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/care_visibility_cdf/scripts'
    sys.path.insert(0, str(native))
    from r1_visibility_model import load_r1_checkpoint

    model_path = ROOT / 'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
    weight_sha = sha(model_path)
    if weight_sha != '4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002':
        raise RuntimeError('Frozen V1 weights changed')
    model, _ = load_r1_checkpoint(model_path, 'cpu')
    model = model.full_model
    oracle, batch = oracle_model()
    _, _, grid, mask = prepare_lattice(1)

    pilot_path = OUT / 'SCORE/retained_receipt_pilot.json'
    pilot = read(pilot_path)
    pilot_sha = sha(pilot_path)
    pilot_by_key = {(r['tag'], r['event']): r for r in pilot['rows']}

    trials = read(R34 / 'PKG/v7/corridor_results.json')
    results = []
    exclusions = Counter()
    max_q_dt_ns = 0

    for trial in trials:
        tag = trial['tag']
        packet = R34 / 'paper_windows/round34' / f'{tag}.zip'
        groups = observed_pools(packet)
        valid_ros = {g['selected']['ros_ns'] for g in groups if g['pool']}
        maps = window_maps(tag, valid_ros)
        q_curr_map = q_current_lookup(packet, [t for t in valid_ros if t in maps])

        for g in groups:
            entry = g['selected']
            event = entry['selection_event']
            pool = g['pool']
            if not pool:
                exclusions[g['reason']] += 1
                continue
            stamp = entry['ros_ns']
            if stamp not in maps:
                exclusions['no_recent_causal_online_snapshot'] += 1
                continue

            labels, identity, age = maps[stamp]
            q_current, q_curr_t_ns, q_curr_dt_ns = q_curr_map[int(stamp)]
            max_q_dt_ns = max(max_q_dt_ns, abs(q_curr_dt_ns))

            occupied = grid[(labels == 2) & ~mask]
            gain = SimpleNamespace(
                oracle=oracle,
                boxes=np.column_stack((occupied - .025, occupied + .025)),
            )
            target = np.asarray(entry['points'], dtype=float)
            poses = np.asarray([r['q'] for r in pool], dtype=float)
            sensors = [int(r['sensor_id']) for r in pool]

            x = np.concatenate((
                np.broadcast_to(target, (len(pool), len(target), 3)),
                np.broadcast_to(poses[:, None, :], (len(pool), len(target), 7)),
            ), axis=2)
            begin = time.perf_counter_ns()
            with torch.inference_mode():
                net = model(torch.as_tensor(x, dtype=torch.float32).reshape(-1, 10)).numpy().reshape(
                    len(pool), len(target), -1
                )
            model_ns = time.perf_counter_ns() - begin
            if net.shape[-1] != 9:
                raise RuntimeError('Unexpected V1 head layout')
            measured = net[np.arange(len(pool)), :, np.asarray(sensors) + 1]

            begin = time.perf_counter_ns()
            ray = batch(gain, poses, target)  # shape: (N_cand, N_pts, 8) bool
            ray_ns = time.perf_counter_ns() - begin

            # Original 0/1 scoring (for exact parity check)
            score0 = measured.min(axis=1)
            own_vis = ray[np.arange(len(pool)), :, sensors]  # (N_cand, N_pts)
            score1_binary = own_vis.all(axis=1).astype(int)
            first0 = int(score0.argmax())
            first1_binary = int(score1_binary.argmax())

            # P1' count-scoring key:
            # (own_sid_visible_count, any_sensor_visible_count, -joint_dist_to_q_current, -orig_index)
            own_counts = own_vis.sum(axis=1).astype(int)
            any_counts = ray.any(axis=2).sum(axis=1).astype(int)
            joint_dists = np.linalg.norm(poses - q_current[None, :], axis=1)

            count_keys = [
                (int(own_counts[i]), int(any_counts[i]), -float(joint_dists[i]), -int(i))
                for i in range(len(pool))
            ]
            first1_count = max(range(len(pool)), key=lambda i: count_keys[i])

            # Parity check against retained_receipt_pilot.json
            ref = pilot_by_key.get((tag, event))
            if ref is None:
                raise RuntimeError(f'Row missing in retained_receipt_pilot.json: {(tag, event)}')
            if ref['first_viscdf'] != first0 or ref['first_o3'] != first1_binary:
                raise RuntimeError(
                    f'Original 0/1 parity mismatch at {(tag, event)}: '
                    f'ref=({ref["first_viscdf"]},{ref["first_o3"]}) vs new=({first0},{first1_binary})'
                )
            if ref['snapshot_sha256'] != identity or len(ref['candidates']) != len(pool):
                raise RuntimeError(f'Snapshot or pool mismatch at {(tag, event)}')

            cands = []
            for i, r in enumerate(pool):
                cands.append(dict(
                    orig_index=i,
                    sensor=int(r['sensor_id']),
                    q=r['q'],
                    native_sequence=r['sequence'],
                    viscdf=float(score0[i]),
                    o3_binary=int(score1_binary[i]),
                    own_sid_visible_count=int(own_counts[i]),
                    any_sensor_visible_count=int(any_counts[i]),
                    joint_dist_to_q_current_rad=float(joint_dists[i]),
                ))

            agrees_binary = (first0 == first1_binary)
            agrees_count = (first0 == first1_count)
            disagree_reason = None if agrees_count else classify_disagreement(cands, first0, first1_count)

            results.append(dict(
                tag=tag,
                family=trial['source_scene'],
                event=event,
                ros_ns=int(stamp),
                n_target_points=int(len(target)),
                q_current=q_current.tolist(),
                q_current_sample_ns=int(q_curr_t_ns),
                q_current_dt_ns=int(q_curr_dt_ns),
                candidates=cands,
                snapshot_sha256=identity,
                snapshot_age_s=age,
                first_viscdf=first0,
                first_o3_binary=first1_binary,
                first_o3_count=first1_count,
                agrees_binary=agrees_binary,
                agrees_count=agrees_count,
                o3_pick_changed=(first1_binary != first1_count),
                count_disagreement_reason=disagree_reason,
                scoring_viscdf_ns=model_ns,
                scoring_o3_ns=ray_ns,
            ))

    if len(results) != len(pilot['rows']):
        raise RuntimeError(f'Row count mismatch: {len(results)} vs {len(pilot["rows"])}')
    if dict(exclusions) != pilot['exclusions']:
        raise RuntimeError(f'Exclusions mismatch: {dict(exclusions)} vs {pilot["exclusions"]}')

    side_by_side = []
    for name in ('all', 6, 19, 26, 39):
        subset = [r for r in results if (name == 'all' or name == r['family']) and len(r['candidates']) > 1]
        singletons = sum(len(r['candidates']) == 1 for r in results if name == 'all' or name == r['family'])
        agreed_bin = sum(r['agrees_binary'] for r in subset)
        agreed_cnt = sum(r['agrees_count'] for r in subset)
        n = len(subset)
        dis_counts = Counter(r['count_disagreement_reason'] for r in subset if not r['agrees_count'])
        side_by_side.append(dict(
            family=name,
            multicandidate=n,
            singletons=singletons,
            binary_agreed=agreed_bin,
            binary_rate=agreed_bin / n if n else None,
            count_agreed=agreed_cnt,
            count_rate=agreed_cnt / n if n else None,
            o3_pick_changed_vs_binary=sum(r['o3_pick_changed'] for r in subset),
            flipped_agree_to_disagree=sum(r['agrees_binary'] and not r['agrees_count'] for r in subset),
            flipped_disagree_to_agree=sum((not r['agrees_binary']) and r['agrees_count'] for r in subset),
            count_disagreement_breakdown=dict(dis_counts),
            multi_point_moments=sum(r['n_target_points'] > 1 for r in subset),
        ))

    multi_all = [r for r in results if len(r['candidates']) > 1]
    disagreement_breakdown_all = dict(Counter(
        r['count_disagreement_reason'] for r in multi_all if not r['agrees_count']
    ))
    binary_disagreement_all = sum(not r['agrees_binary'] for r in multi_all)
    # Also check how binary disagreements decompose
    binary_dis_detail = Counter()
    for r in multi_all:
        if not r['agrees_binary']:
            cv = r['candidates'][r['first_viscdf']]
            co = r['candidates'][r['first_o3_binary']]
            if co['o3_binary'] > cv['o3_binary']:
                binary_dis_detail['o3_binary_strictly_better'] += 1
            else:
                binary_dis_detail['o3_binary_tie_orig_index'] += 1

    total_cands_multi = sum(len(r['candidates']) for r in multi_all)
    full_own_cands_multi = sum(
        c['own_sid_visible_count'] == r['n_target_points']
        for r in multi_all for c in r['candidates']
    )
    moments_diff_own = sum(
        len({c['own_sid_visible_count'] for c in r['candidates']}) > 1 for r in multi_all
    )
    moments_diff_any = sum(
        len({c['any_sensor_visible_count'] for c in r['candidates']}) > 1 for r in multi_all
    )

    output = dict(
        pilot_source=str(pilot_path),
        pilot_sha256=pilot_sha,
        exact_pilot_parity_verified=True,
        total_retained_moments=len(results),
        multicandidate_moments=len(multi_all),
        singleton_moments=len(results) - len(multi_all),
        total_candidates_in_multicandidate=total_cands_multi,
        candidates_full_own_visibility=full_own_cands_multi,
        moments_with_strict_own_visibility_diff=moments_diff_own,
        moments_with_strict_any_visibility_diff=moments_diff_any,
        o3_strictly_more_visible_disagreements=int(
            disagreement_breakdown_all.get('o3_strictly_more_own_sid', 0)
            + disagreement_breakdown_all.get('tie_own_sid_o3_more_any_sensor', 0)
        ),
        tiebreak_only_disagreements=int(
            disagreement_breakdown_all.get('tie_visibility_joint_dist_tiebreak', 0)
            + disagreement_breakdown_all.get('tie_all_orig_index', 0)
        ),
        max_q_current_dt_ns=int(max_q_dt_ns),
        side_by_side=side_by_side,
        original_binary_analysis=pilot['analysis'],
        count_disagreement_breakdown_all=disagreement_breakdown_all,
        binary_disagreement_breakdown_all=dict(binary_dis_detail),
        exclusions=dict(exclusions),
        excluded_total=sum(exclusions.values()),
        mandatory_notes=[
            'Retained and filter-passing subset only: evaluates only retained, exact-matching native Filter receipts that passed fov_pass, los_pass, and final_pass (128 moments: 77 multi-candidate, 51 singletons), not a full online candidate-generator replay.',
            '40 moments excluded with reasons: carried_receipt_outside_exact_interval=20, no_unique_carried_receipt=10, no_recent_causal_online_snapshot=10.',
            'Optics/depth mismatch: O3 uses native EtP v14 optics (hfov=55 deg / 0.9599 rad, vfov=72 deg / 1.2567 rad, depth 0.02-0.75 m, robot self-occlusion + current OCCUPIED voxel cubes, UNKNOWN transparent), which differs from VisCDF V1 training labels.',
        ],
        count_scoring_key=[
            '1. own_sid_visible_count (maximize; target points visible to candidate own sensor_id)',
            '2. any_sensor_visible_count (maximize; target points visible to any of the 8 sensors)',
            '3. -joint_space_l2_dist_to_q_current (maximize; q_current extracted from window/physical_distances.npz at exact ros_ns, max |dt|=0 ns)',
            '4. -orig_index (maximize; original native Filter receipt order)',
        ],
        optics=dict(hfov_rad=oracle.hfov, vfov_rad=oracle.vfov, depth_m=[.02, .75]),
        V1_sha256=weight_sha,
        program_sha256=sha(__file__),
        rows=results,
    )
    out_path = OUT / 'SCORE/retained_receipt_count_supplement.json'
    save(out_path, output)
    print('P2_COUNT_SUPPLEMENT_DONE', out_path)
    for row in side_by_side:
        print(json.dumps(row))
    print('DISAGREE_COUNT_ALL:', disagreement_breakdown_all)
    print('DISAGREE_BINARY_ALL:', dict(binary_dis_detail))


if __name__ == '__main__':
    evaluate()
