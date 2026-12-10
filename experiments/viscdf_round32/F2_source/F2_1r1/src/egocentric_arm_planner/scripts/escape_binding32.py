"""F2-only native certificate binding; never computes map/visibility permission."""
import copy
import hashlib
import json
import math
import os
import struct


def enabled():
    return os.environ.get('CARE_F2_INITIAL_ESCAPE') == 'true'


def content_hash(t):
    h = hashlib.sha256()
    def integer(x):
        h.update(struct.pack('<Q', int(x)))
    def string(s):
        b = s.encode('utf8'); integer(len(b)); h.update(b)
    def vector(v):
        integer(len(v))
        for x in v:
            h.update(struct.pack('<d', float(x)))
    string('care_f2_exact_content_v1'); string(t.header.frame_id)
    integer(len(t.joint_names))
    for name in t.joint_names:
        string(name)
    integer(len(t.points))
    for p in t.points:
        integer(p.time_from_start.secs); integer(p.time_from_start.nsecs)
        for field in ('positions', 'velocities', 'accelerations', 'effort'):
            vector(getattr(p, field))
    return h.hexdigest()


def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError('duplicate key')
        result[k] = v
    return result


def validate(raw, candidate, now_ns, state_stamp_ns, measured, velocity,
             actuator_stamp_ns, actuator, expected):
    """A stationary onset must still be exactly the native proven start.

    No positive tolerance grants unproved motion. Moving onsets retain the
    original verifier; this first component deliberately supports held starts.
    """
    if len(raw) > 256*1024:
        raise ValueError('oversized')
    e = json.loads(raw, object_pairs_hook=unique)
    if (e['schema'] != 32 or e['kind'] != 'stationary_monotone_initial_escape' or
            int(e['trajectory_stamp_ns']) != candidate.header.stamp.to_nsec() or
            e['content_sha256'] != content_hash(candidate) or
            (e['request_session'], int(e['request_sequence'])) != tuple(expected)):
        raise ValueError('identity')
    stamps = (int(e['measured_stamp_ns']), int(e['map_stamp_ns']), state_stamp_ns, actuator_stamp_ns)
    if not all(0 < stamp <= now_ns and now_ns-stamp <= 50000000 for stamp in stamps):
        raise ValueError('freshness')
    if state_stamp_ns < stamps[0] or not e['map_instance']:
        raise ValueError('state_order_or_map')
    names = list(candidate.joint_names)
    if len(names) != 7 or len(set(names)) != 7 or len(e['measured_q']) != 7 or e['joint_names'] != names:
        raise ValueError('joint_identity')
    for j, name in enumerate(names):
        q, v, a = measured[name], velocity[name], actuator[name]
        if (not all(math.isfinite(x) for x in (q, v, a, e['measured_q'][j])) or
                q != e['measured_q'][j] or abs(v) > 1e-6 or abs(a) > 1e-6):
            raise ValueError('stationary_onset_changed')
    if not 1 <= len(e['points']) <= 32:
        raise ValueError('point_count')
    seen = set()
    for point in e['points']:
        xyz = tuple(point['point'])
        if len(xyz) != 3 or xyz in seen or not all(math.isfinite(x) for x in xyz):
            raise ValueError('point_identity')
        seen.add(xyz)
        floor, start, end = (point[k] for k in ('floor_m', 'start_m', 'end_m'))
        if (not all(math.isfinite(x) for x in (floor, start, end)) or
                not .005 <= floor <= .010 or start < floor or end <= start+1e-6):
            raise ValueError('point_contract')
    return e


def note_committed(actor, msg):
    """Called only after the ORIGINAL committed_pub.publish succeeds."""
    if not enabled():return
    import time
    try:
        owner=int(msg.header.stamp.to_nsec());e=actor._f2_owners.get(owner)
        if e is None:return
        path=os.environ.get('CARE_F2_ESCAPE_EVIDENCE_FILE')
        if not path:return
        row=dict(event='committed_escape',execution_owner_ns=str(owner),content_sha256=content_hash(msg),
            native_audit_stamp_ns=e['trajectory_stamp_ns'],map_instance=e['map_instance'],points=e['points'],
            wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns())
        with open(path+'_continuity.jsonl','a')as stream:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    except (OSError,KeyError,ValueError,TypeError) as exc:
        actor._f2_audit_error=str(exc)


def install(cls):
    if not enabled():
        return
    import rospy
    from std_msgs.msg import String
    original_init = cls.__init__
    original_check = cls._shell_commit_valid_locked
    original_publish = cls._publish_committed
    original_audit = cls._publish_execution_audit

    def init(self, *args, **kwargs):
        self._f2_pending = {}
        self._f2_owners = {}
        original_init(self, *args, **kwargs)
        self._f2_pub = rospy.Publisher(self.execution_audit_identity_topic+'/f2_escape', String, queue_size=64)

    def check(self, raw, stamp, now, diagnostics):
        try:
            parsed = json.loads(raw)
        except (ValueError, TypeError):
            return original_check(self, raw, stamp, now, diagnostics)
        if not isinstance(parsed, dict) or parsed.get('schema') != 32:
            return original_check(self, raw, stamp, now, diagnostics)
        try:
            diag = self._outstanding_diag or {}
            expected = diag.get('transfer_key') or (self._admission_boot_id, self._outstanding_seq)
            e = validate(raw, self._outstanding, now.to_nsec(), self._latest_measured_stamp_ns,
                self._latest_measured_q_by_name, self._latest_measured_velocity_by_name,
                getattr(self, '_latest_actuator_stamp_ns', 0), getattr(self, '_latest_actuator_velocity', {}), expected)
            if len(self._f2_pending) > 64:
                self._f2_pending.clear()
            self._f2_pending[e['content_sha256']] = e
            diagnostics.update(reason='native_f2_stationary_monotone_exact_bound', failure_kind='none')
            return True
        except (KeyError, ValueError, TypeError, OverflowError, AttributeError) as exc:
            diagnostics.update(reason='f2_escape_'+str(exc), failure_kind='f2_escape_commit_rejected')
            return False

    def forward(self, msg, owner):
        e = self._f2_owners.get(int(owner))
        if e is None:
            return
        bound = copy.deepcopy(e)
        bound.update(audit_stamp_ns=str(msg.header.stamp.to_nsec()), execution_owner_ns=str(owner),
                     audit_content_sha256=content_hash(msg))
        self._f2_pub.publish(String(data=json.dumps(bound, separators=(',', ':'), allow_nan=False)))

    def publish(self, msg, source, age_s):
        if msg is not None and msg.points and source == 'candidate_verified_safe_committed':
            with self._state_guard('f2_bind_commit'):
                e = self._f2_pending.pop(content_hash(msg), None)
                if e is not None and 0 <= rospy.Time.now().to_nsec()-int(e['measured_stamp_ns']) <= 50000000:
                    self._f2_owners[int(msg.header.stamp.to_nsec())] = e
                    while len(self._f2_owners) > 64:
                        self._f2_owners.pop(min(self._f2_owners))
                    forward(self, msg, msg.header.stamp.to_nsec())
        return original_publish(self, msg, source, age_s)

    def audit(self, msg, execution_stamp_ns):
        with self._state_guard('f2_bind_audit'):
            forward(self, msg, execution_stamp_ns)
        return original_audit(self, msg, execution_stamp_ns)

    cls.__init__ = init
    cls._shell_commit_valid_locked = check
    cls._publish_committed = publish
    cls._publish_execution_audit = audit
