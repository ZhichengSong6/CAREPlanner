"""Measure the scope of the native contact stream and ground clearance of measured links."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag
from brake_start_trials import kinematics
from calibrate_tracking_envelope import save_json, sha
from compute_fixed_mount_mask import RobotGeometry

METHOD_SHA256 = sha(Path(__file__))


def vertical_extent(primitive, rotation_z):
    g = primitive['geometry']
    if primitive['type'] == 'sphere':
        return g.radius
    if primitive['type'] == 'cylinder':
        return g.radius * np.linalg.norm(rotation_z[:, :2], axis=1) + .5 * g.length * abs(rotation_z[:, 2])
    return abs(rotation_z) @ (np.asarray(g.size) / 2)


def ground_clearance(urdf, physical):
    g = RobotGeometry(urdf, frame='world')
    links, levers = kinematics(g)
    vlim = np.asarray([next(j.limit.velocity for j in g.parents.values() if j.name == n) for n in g.joints])
    with np.load(physical) as data:
        t, q, dq = data['t_ns'], data['q'], data['dq']
    transforms = g.poses(links, q)
    by_link = {}
    dt = np.diff(t) * 1e-9
    for link in links:
        low = np.full(len(q), np.inf)
        for prim in g.geometry_by_link[link]:
            mat = transforms[link] @ prim['origin']
            low = np.minimum(low, mat[:, 2, 3] - vertical_extent(prim, mat[:, 2, :3]))
        # Two-sided nearest-time enclosure. Between recorded poses the analytical
        # bound applies only if the physical joints obey the declared speed caps.
        max_speed = np.dot(levers[link], vlim)
        interval_lower = np.minimum(low[:-1], low[1:]) - max_speed * dt / 2
        i = int(np.argmin(low))
        by_link[link] = dict(minimum_sample_m=float(low[i]), lowest_sample_ns=int(t[i]),
                             conditional_continuous_lower_m=float(interval_lower.min()),
                             sampled_at_or_below_ground=int((low <= 0).sum()))
    return dict(frame_count=len(t), world_plane_z_m=0., physical_model_sha256=g.sha,
                by_link=by_link, minimum_sample_m=min(x['minimum_sample_m'] for x in by_link.values()),
                conditional_continuous_lower_m=min(x['conditional_continuous_lower_m'] for x in by_link.values()),
                sampled_joint_speed_limit_excess_rad_s=float(np.maximum(abs(dq) - vlim, 0).max()),
                max_joint_frame_gap_s=float(dt.max()),
                scope='Exact support of each physical moving URDF solid at measured joint headers against z=0. The intersample lower bound is conditional on all joints obeying their declared URDF speed caps. Fixed mounting surfaces are excluded. This does not record Gazebo contact impulses or self-contact.')


def classify_boxes(obstacles, guard, scene, spans_task):
    if guard.get('nonempty_messages', 0) or scene.get('nonempty_contact_messages', 0):
        return 'reported_contact'
    if not obstacles:
        return 'no_obstacle_objects' if obstacles == [] else 'missing_configuration'
    if (spans_task and guard.get('armed') and guard.get('connected') and not guard.get('tripped')
        and guard.get('contact_messages', 0) > 0 and scene.get('contact_messages', 0) > 0
        and guard.get('nonempty_messages') == 0 and scene.get('nonempty_contact_messages') == 0):
        return 'instrumented_zero'
    return 'missing_contact_stream'


def world_contact_scope(payload, bounds, fixed, moving):
    if not payload:
        return dict(coverage='unrecorded', all_contacts='unresolved', moving_contacts='unresolved', pairs=[])
    if (payload['window_start_ros_ns'] != bounds['start_ros_ns'] or
        payload['window_end_ros_ns'] != bounds['end_ros_ns']):
        raise ValueError('World contact window and physical scorer interval differ')
    full = (payload.get('whole_window_source_verified') is True and payload.get('cross_checks_pass') is True
            and payload.get('whole_physics_window_observed') is True and payload['expected_ticks'] > 0
            and payload['observed_ticks'] == payload['expected_ticks'] and payload['missing_ticks'] == 0)
    def role(name):
        parts = name.split('::')
        if 'care_arm' not in parts:
            return 'external'
        link = next((p for p in parts[parts.index('care_arm')+1:] if p in fixed or p in moving), None)
        return 'moving' if link in moving else 'fixed' if link in fixed else 'unassigned_arm'
    classified = []
    for pair in payload.get('contacts_groups', []):
        roles = [role(pair['collision1']), role(pair['collision2'])]
        classified.append(dict(pair, roles=roles))
    count = payload['observed_nonempty_frames']
    if count == 0 and classified:
        raise ValueError('Nonempty world pair list without nonempty contact frames')
    moving_hit = any('moving' in p['roles'] for p in classified)
    ambiguous = (count > 0 and not classified) or any('unassigned_arm' in p['roles'] for p in classified)
    native_moving = payload.get('moving_robot_contact_frames')
    if native_moving is not None and not ambiguous and bool(native_moving) != moving_hit:
        raise ValueError('Native pair label and physical URDF link identity disagree')
    valid = payload.get('cross_checks_pass') is True
    expected = payload['expected_ticks']
    moving_pairs = [p for p in classified if 'moving' in p['roles']]
    observed_lower = int(native_moving) if native_moving is not None else max((p.get('physics_frames', 1) for p in moving_pairs), default=0)
    observed_upper = count if ambiguous else int(native_moving) if native_moving is not None else min(
        count, sum(p.get('physics_frames', count) for p in moving_pairs))
    lower = observed_lower if valid else 0
    upper = min(expected, observed_upper + payload['missing_ticks']) if valid and (full or payload['missing_ticks'] > 0) else expected
    return dict(coverage='all_physics_ticks' if full else 'partial' if payload['observed_ticks'] else 'no_world_frames',
                all_contacts='observed_contact' if valid and count else 'verified_zero' if full else 'unresolved',
                moving_contacts='observed_contact' if valid and moving_hit else 'verified_zero' if full and not ambiguous else 'unresolved',
                expected_ticks=payload['expected_ticks'], observed_ticks=payload['observed_ticks'],
                missing_ticks=payload['missing_ticks'], max_internal_gap_ns=payload.get('max_internal_gap_ns'),
                observed_nonempty_frames=count, moving_arm_contact_frames=native_moving,
                moving_arm_contact_frames_lower=lower, moving_arm_contact_frames_upper=upper,
                observed_categories=payload.get('observed_contact_frames_by_category', {}),
                clock_and_source_checks_pass=valid, pairs=classified)


def contact_audit(root, case, tag, ar, bounds, receipt, physical, dest, world_record=None):
    folder = dest / 'contacts' / tag
    folder.mkdir(parents=True, exist_ok=True)
    result_file = folder / 'contact_scope.json'
    signature = receipt['result']['archive_sha256']
    method = METHOD_SHA256
    world_record = world_record or dest.parent / 'startup/world_contacts' / tag / 'window.json'
    world_sha = sha(world_record) if world_record.is_file() else None
    if result_file.exists():
        previous = json.loads(result_file.read_bytes())
        if (previous.get('schema') == 'care_round7_contacts_v3' and previous.get('method_sha256') == method and previous.get('archive_sha256') == signature
            and previous.get('world_contact_receipt_sha256') == world_sha):
            return previous
    traces = Path('baseline/fixed/runtime/outputs/cdf_model_ab')
    def keep(suffix):
        name = tag + suffix
        f = folder / name
        raw = next((p for p in ((root/'.runtime_tmp'/tag)/traces/name, case/traces/name) if p.is_file()), None)
        if raw:
            if f.exists() and sha(raw) != sha(f):
                raise ValueError('Conflicting original contact recordings for ' + tag)
            if not f.exists():
                f.write_bytes(raw.read_bytes())
        return f if f.is_file() else None
    scene_file = keep('_scene.jsonl')
    guard_file = keep('_guard_state.json')
    guard_trace = keep('_guard_trace.jsonl')
    if scene_file is None or guard_file is None or guard_trace is None:
        raise FileNotFoundError('Missing original contact guard or task scene evidence for ' + tag)
    if sha(scene_file) != receipt['result']['scene_trace_sha256']:
        raise ValueError('Contact scene trace differs from finalized receipt ' + tag)
    guard = json.loads(guard_file.read_bytes())
    if guard != receipt['result']['contact_guard']:
        raise ValueError('Contact latch differs from finalized receipt ' + tag)
    scene_events = [json.loads(line) for line in scene_file.read_text().splitlines()]
    start = next((v for v in scene_events if v['event'] == 'started'), {})
    end = next((v for v in reversed(scene_events) if v['event'] == 'finished'), {})
    spans_task = (start.get('monotonic_ns', float('inf')) <= bounds['start_monotonic_s'] * 1e9
                  and end.get('monotonic_ns', 0) >= bounds['end_monotonic_s'] * 1e9)
    world_source = Path(start.get('world', ''))
    world = folder / 'world.sdf'
    if not world.is_file() and world_source.is_file():
        world.write_bytes(world_source.read_bytes())
    if not world.is_file() or sha(world) != start.get('world_sha256'):
        raise ValueError('Missing or mismatched deployed world geometry for ' + tag)
    with ZipFile(ar) as z:
        with open_bag(z.read('run/geometry_observations.bag')) as bag:
            _, topics = bag.get_type_and_topic_info()
            contact_topics = {topic: v.message_count for topic, v in topics.items()
                              if v.msg_type == 'gazebo_msgs/ContactsState'}
    obstacles = start.get('obstacles')
    counts = end.get('counts', {})
    boxes = classify_boxes(obstacles, guard, counts, spans_task)
    urdf = case / 'baseline/fixed/runtime/src/arm_description/urdf/Arm.urdf'
    ground = ground_clearance(urdf, physical)
    moving = set(ground['by_link'])
    fixed = RobotGeometry(urdf).fixed_links
    replay = json.loads(world_record.read_bytes()) if world_sha else {}
    if replay and (replay.get('urdf_sha256') != ground['physical_model_sha256'] or replay.get('tag') != tag):
        raise ValueError('World recorder and physical geometry identities differ: ' + tag)
    native = world_contact_scope(replay, bounds, fixed, moving)
    result = dict(schema='care_round7_contacts_v3', tag=tag, method_sha256=method, archive_sha256=signature,
                  physically_measured_sha256=sha(physical), world_sha256=sha(world),
                  scene_trace_sha256=sha(scene_file), guard_state_sha256=sha(guard_file),
                  guard_trace_sha256=sha(guard_trace), task_obstacle_count=len(obstacles),
                  scene_record_spans_task=spans_task, scene_stream_lifetime_counts=counts,
                  guard_stream_lifetime_messages=guard.get('contact_messages'),
                  guard_stream_lifetime_nonempty=guard.get('nonempty_messages'),
                  guard_final_contact_age_s=guard.get('contact_age_s'),
                  raw_contact_state_topics_in_geometry_bag=contact_topics,
                  configured_obstacle_contact_status=boxes,
                  world_contact_receipt_sha256=world_sha, world_contacts=native,
                  universal_physical_contact_status=native['all_contacts'], moving_arm_physical_contact_status=native['moving_contacts'],
                  measured_ground=ground,
                  scope='Static obstacles use dedicated bumpers; their counts span the monitor lifetime. The optional world contact subscriber records Gazebo contact pairs against physics iteration timestamps independently of these bumpers. Ground geometry is a separate calculation.')
    save_json(result_file, result)
    return result
