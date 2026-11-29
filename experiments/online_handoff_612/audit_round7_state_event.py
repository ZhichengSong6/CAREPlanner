"""Reconcile a non-geometric execution VBC refusal with its original owner and native grids."""

import argparse
from datetime import datetime, timezone
import hashlib
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag, replay
from brake_start_trials import STUDY, MODEL, kinematics, read
from calibrate_tracking_envelope import save_json, sha
from compute_fixed_mount_mask import RobotGeometry
from monitor_grid_replay import GRID, states_from_grid
from score_hard_floor import HARD_FLOOR_M, nearest_unknown
from slow_motion_attribution import messages
from slow_motion_solves import trajectories


def curve_box(master, measured):
    q, v, t = master[:, :7], master[:, 7:14], master[:, -1] * 1e-9
    dt = np.diff(t)[:, None]
    if len(master) < 2 or (dt <= 0).any():
        raise ValueError('Incomplete committed master or nonpositive interval')
    # Original trapezoidal curves bow by <= dt |v1-v0|/8. Allow a second full bow
    # for the first interpolation of an arbitrary cut suffix, including linear knots.
    padding = dt * np.abs(np.diff(v, axis=0)) / 4
    return (np.vstack((measured, q, np.minimum(q[:-1], q[1:]) - padding)).min(axis=0),
            np.vstack((measured, q, np.maximum(q[:-1], q[1:]) + padding)).max(axis=0))


def observed(f, ids):
    if not len(ids):
        return None
    j, k = np.unravel_index(f['distances_m'][ids].argmin(), (len(ids), len(f['links'])))
    i = ids[j]
    cell = f['nearest_cells'][i, k]
    return dict(physical_frames=len(ids), first_ns=int(f['t_ns'][ids[0]]), last_ns=int(f['t_ns'][ids[-1]]),
                minimum_m=float(f['distances_m'][i, k]), witness_ns=int(f['t_ns'][i]), link=str(f['links'][k]),
                cell=cell.tolist(), point_m=(replay.LO + cell * replay.RES).tolist(),
                native_grid_stamp_ns=int(f['map_stamp_ns'][i]), native_grid_seq=int(f['map_seq'][i]))


def examine(stage, tag, audit_stamp):
    case = stage / 'window_inputs' / tag
    manifest = read(case / 'round2_evidence.json')
    archive = case / manifest['archive']
    physical = stage / (tag + '_physical.npz')
    if sha(archive) != manifest['archive_sha256']:
        raise ValueError('Archive digest mismatch')
    g = RobotGeometry(case / 'baseline/fixed/runtime' / MODEL)
    links, levers = kinematics(g)
    with ZipFile(archive) as z, np.load(physical) as f:
        evidence = [(t, r) for t, r in messages(z, 'execution_vbc_summary') if int(r['trajectory_stamp_ns']) == audit_stamp]
        failures = [(t, r) for t, r in evidence if r.get('unified_check') == 'state_evidence' and r['has_violation'] == '1']
        anchors = {int(r['execution_stamp_ns']) for t, r in messages(z, 'execution_audit_identity')
                   if int(r['audit_trajectory_stamp_ns']) == audit_stamp}
        if len(failures) != 1 or len(anchors) != 1:
            raise ValueError('Expected one state-evidence event with unique native owner')
        event, refusal = failures[0]
        owner = anchors.pop()
        stop_ns = [t for t, r in messages(z, 'execution_vbc_stop_request') if int(r['execution_stamp_ns']) == owner]
        masters = trajectories(z, 'committed_trajectory')
        next_owner = min((t for t in masters if t > owner), default=None)
        summaries = [(int(r['sample_ros_ns']), r['execution_state']) for t, r in messages(z, 'tracker_summary')
                     if r.get('execution_stamp_ns') == str(owner) and r.get('sample_ros_ns')]
        transitions = {}
        for ns, state in sorted(set(summaries)):
            if ns >= event:
                transitions.setdefault(state, ns)
        stop_lines = [s for s in z.read('logs/low_level_tracker.log').decode(errors='replace').splitlines()
                      if 'execution VBC stop token=' + str(owner) in s]
        utc = []
        for s in stop_lines:
            match = re.search(r'\[(\d+)\.(\d{9}), (\d+\.\d+)\]', s)
            if match:
                stamp = datetime.fromtimestamp(int(match[1]), timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')
                utc.append(dict(utc=stamp + '.' + match[2] + 'Z', ros_s=match[3], native_log_line=s))
        t = f['t_ns']
        i = int(np.searchsorted(t, event, side='right')) - 1
        relevant = np.flatnonzero((t >= event - 150000000) & (t <= event + 50000000))
        lo, hi = curve_box(masters[owner], f['q'][relevant])
        map_headers = {int(r['map_stamp_ns']) for _, r in evidence}
        grids = {}
        with open_bag(z.read('run/geometry_observations.bag')) as bag:
            from genpy import Time
            for _, m, _ in bag.read_messages(topics=[GRID], start_time=Time.from_sec((min(map_headers) - 250000000) * 1e-9),
                                             end_time=Time.from_sec((max(map_headers) + 250000000) * 1e-9)):
                ns = m.header.stamp.to_nsec()
                if ns not in map_headers:
                    continue
                grid = states_from_grid(m)
                if ns in grids and grids[ns]['state_sha256'] != hashlib.sha256(grid.tobytes()).hexdigest():
                    raise ValueError('Conflicting native grids for same event stamp')
                q = np.vstack(((lo + hi) / 2, f['q'][i], f['q'][i + 1]))
                d, cells = nearest_unknown(g, links, q, grid[None, :], np.zeros(len(q), dtype=int))
                lower = d[0] - np.asarray([levers[link] for link in links]) @ ((hi - lo) / 2.)
                frames = []
                for j in (1, 2):
                    k = int(d[j].argmin())
                    frames.append(dict(joint_stamp_ns=int(t[i+j-1]), link=links[k], d_m=float(d[j, k]),
                                       cell=cells[j, k].tolist(), point_m=(replay.LO + replay.RES*cells[j, k]).tolist()))
                grids[ns] = dict(seq=int(m.header.seq), state_sha256=hashlib.sha256(grid.tobytes()).hexdigest(),
                                 signed_and_measured_box_lower_m_by_link=dict(zip(links, lower.tolist())),
                                 all_link_signed_and_measured_box_lower_m=float(lower.min()), measured_neighbours=frames)
        if set(grids) != map_headers:
            raise ValueError('Missing actual grid from audited map identity')
        after = np.flatnonzero(t >= event)
        owner_after = after[t[after] < next_owner] if next_owner is not None else after
        return dict(schema='care_round7_state_evidence_event_v1', tag=tag, archive_sha256=manifest['archive_sha256'],
                    analysis_source_sha256=sha(Path(__file__)),
                    geometry_bag_sha256=manifest['raw_bag_sha256'], measured_geometry_sha256=sha(physical),
                    urdf_sha256=g.sha, audit_stamp_ns=audit_stamp, execution_owner_ns=owner, next_signed_ns=next_owner,
                    hard_floor_m=HARD_FLOOR_M, report_recorded_ros_ns=event, tracker_stop_wall_clock=utc,
                    same_wire_callbacks=[dict(received_ros_ns=t, **r) for t, r in evidence],
                    owner_stop_request_wire_ros_ns=stop_ns, tracker_state_first_at_or_after_decision=transitions,
                    geometric_blocker_link=None, geometric_blocker_cell=None, native_geometric_violation_count=int(refusal['violation_count']),
                    q_lower=lo.tolist(), q_upper=hi.tolist(), measured_pose_range_ns=[int(t[relevant[0]]), int(t[relevant[-1]])],
                    measured_pose_count=len(relevant), verified_grids=grids, physical_before=observed(f, [i]),
                    physical_after=observed(f, [i+1]), measured_until_next_signature=observed(f, owner_after),
                    later_measured_entire_window=observed(f, after),
                    independently_excludes_h_penetration=all(g['all_link_signed_and_measured_box_lower_m'] >= HARD_FLOOR_M for g in grids.values()),
                    native_evidence_limit='The fail-closed callback retains no private measured joint header, callback-entry clock or state-evidence subreason. '
                                          'The integer age against the recorder is not that callback age. The following timer callback on the same wire passed.',
                    coverage='All moving collision solids and all native UNKNOWN centres including grid exterior. For each native audit grid, '
                             'a joint box encloses the entire signed master, any executable suffix and recorded nearby measured states. '
                             'Distance at its centre minus the sum of material levers times joint half widths bounds the entire box. '
                             'Physical frame minima use contemporaneous original grids. UTC comes from the actual tracker stop log.')


def reconcile(stage, native, dest):
    """Preserve native acceptance and independently narrow the geometric upper bound."""
    tag = native['tag']
    refusals = [r for r in native['unsafe_reports'] if r.get('unified_check') == 'state_evidence']
    result = dict(native, state_event_replays=[],
                  floor_violation_upper_before_state_replay=native['floor_violation_upper'],
                  native_state_evidence_refusals=len(refusals) if stage.name == 'g2' else None)
    if stage.name != 'g2':
        return result
    for row in refusals:
        audit_ns = row['audit_stamp_ns']
        name = tag + '_state_evidence' + ('' if len(refusals) == 1 else '_' + str(audit_ns)) + '.json'
        file = dest / 'execution_floor' / name
        event = read(file) if file.exists() else {}
        if (event.get('analysis_source_sha256') != sha(Path(__file__)) or event.get('audit_stamp_ns') != audit_ns
                or event.get('archive_sha256') != native['archive_sha256'] or event.get('measured_geometry_sha256') != native['physical_sha256']):
            try:
                event = examine(stage, tag, audit_ns)
            except (OSError, ValueError, KeyError) as exc:
                result['state_event_replays'].append(dict(audit_stamp_ns=audit_ns, unresolved=str(exc)))
                continue
            save_json(file, event)
        exact = [v for v in event['same_wire_callbacks'] if v['unified_check'] == 'state_evidence'
                 and v['received_ros_ns'] == row['received_ros_ns'] and v['success'] == '1'
                 and float(v['unified_h_m']) == HARD_FLOOR_M
                 and v['unified_envelope_sha256'] == native['expected_g2_table_sha256']]
        covered = len(exact) == 1 and event['independently_excludes_h_penetration']
        result['state_event_replays'].append(dict(audit_stamp_ns=audit_ns, independently_above_h=covered,
                                                  receipt=str(file.relative_to(dest)), sha256=sha(file)))
        if covered:
            result['floor_violation_upper'] -= 1
    if result['native_reports'] and result['floor_violation_upper'] == 0:
        result['status'] = 'pass'
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('tag')
    p.add_argument('audit_stamp_ns', type=int)
    a = p.parse_args()
    result = examine(a.workspace / STUDY / '612_round7/g2', a.tag, a.audit_stamp_ns)
    dest = a.workspace / STUDY / '612_round7/online/execution_floor' / (a.tag + '_state_evidence.json')
    save_json(dest, result)
    print(dest, [(key, v['all_link_signed_and_measured_box_lower_m']) for key, v in result['verified_grids'].items()])
