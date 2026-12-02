#!/usr/bin/env python3
"""Associate native full-path monitoring results with the executable trajectory submitted for VBC."""

import hashlib
import math
import os
import struct
from collections import OrderedDict


JOINTS = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "wrist_joint1",
    "wrist_joint2",
    "wrist_joint3",
)


def csv_values(values):
    return ",".join(format(v, ".17g") for v in values)


def vector(value, count=7):
    try:
        t = tuple(float(x) for x in value.split(","))
    except (AttributeError, TypeError, ValueError):
        return ()
    return t if len(t) == count and all(math.isfinite(x) for x in t) else ()


def stamp(value):
    text = str(value)
    return int(text) if text.isascii() and text.isdigit() and len(text) <= 20 else 0


def signature(trajectory):
    """Hash every named joint, time, q, dq and ddq. Header identity is carried separately."""
    names = tuple(trajectory.joint_names)
    points = trajectory.points
    if len(names) != 7 or set(names) != set(JOINTS) or not points:
        raise ValueError("invalid_joint_trajectory")
    order = [names.index(n) for n in JOINTS]
    exact = hashlib.sha256()
    shape = hashlib.sha256()

    def add_both(data):
        exact.update(data)
        shape.update(data)

    add_both(b"CARE G2 path v1\0" + str(len(points)).encode() + b"\0")
    for n in names:
        data = n.encode("utf-8")
        add_both(struct.pack("<I", len(data)) + data)
    initial = tuple(points[0].positions)
    if len(initial) != 7:
        raise ValueError("missing_audited_start")
    previous = -1
    for p in points:
        t = p.time_from_start.to_nsec()
        if t < 0 or t <= previous:
            raise ValueError("invalid_execution_times")
        previous = t
        add_both(struct.pack("<Q", t))
        for i, values in enumerate((p.positions, p.velocities, p.accelerations)):
            if (len(values) != 7 if i == 0 else len(values) not in (0, 7)) or not all(
                map(math.isfinite, values)
            ):
                raise ValueError("invalid_audited_knots")
            add_both(struct.pack("<B", len(values)))
            if values:
                exact.update(struct.pack("<7d", *values))
                relative = (
                    [round(x - initial[j], 9) for j, x in enumerate(values)]
                    if i == 0
                    else list(values)
                )
                shape.update(
                    struct.pack("<7d", *(0.0 if x == 0.0 else x for x in relative))
                )
    return exact.hexdigest(), shape.hexdigest(), order


class UnifiedVerification:
    def __init__(self, table_sha, hard_floor=0.005, phase_sha=None):
        self.table_sha = table_sha
        self.phase_sha = phase_sha
        self.hard_floor = hard_floor
        self.rejected = {}
        self.signed = OrderedDict()

    @classmethod
    def load(cls, path, urdf):
        from unified_margin import UnifiedMargin

        # The schema, supported speeds, joint ordering and actual collision URDF are checked once.
        # Native verification evaluates the geometry; retaining its exact table hash suffices here.
        envelope = UnifiedMargin.load(path, urdf, list(JOINTS), hard_floor_m=0.005)
        if os.environ.get("CARE_PHASE_ENVELOPE") == "true":
            from phase_envelope import PhaseEnvelope
            phases = PhaseEnvelope.load(os.environ["CARE_PHASE_ENVELOPE_FILE"], urdf, JOINTS)
            for link, (lever, cap, _) in envelope.rows.items():
                row = phases.rows[link]
                if tuple(row["lever_m"]) != lever or row["max_calibrated_speed_mps"] != cap:
                    raise ValueError("Phase and velocity evidence domains differ")
            return cls(envelope.sha256, phase_sha=phases.sha256)
        return cls(envelope.sha256)

    def prepare(self, candidate, measured, hint, measured_ns):
        signed, shape, order = signature(candidate)
        initial = tuple(candidate.points[0].positions[i] for i in order)
        measured_valid = (
            measured is not None
            and len(measured) == 7
            and all(map(math.isfinite, measured))
        )
        return dict(
            path_signature=signed,
            unified_shape=shape,
            audited_start_q=csv_values(initial),
            start_q=csv_values([measured[i] for i in order])
            if measured_valid
            else "none",
            path_hint_q=csv_values([hint[i] for i in order]),
            measured_stamp_ns=int(measured_ns),
        )

    def _prior(self, d):
        start = vector(d.get("start_q"))
        if not start:
            return []
        return [
            r
            for r in self.rejected.get(d.get("unified_shape"), ())
            if max(abs(a - b) for a, b in zip(r["q"], start)) < 0.001
        ]

    def deny(self, d):
        start = vector(d.get("start_q"))
        shape = d.get("unified_shape")
        if not start or not shape:
            return
        record = dict(
            q=start,
            point=d.get("blocker_point_m", "none"),
            cell=d.get("blocker_cell", "none"),
            blocker=d.get("blocker", "none"),
            map_ns=stamp(d.get("map_stamp_ns")),
        )
        records = self.rejected.setdefault(shape, [])
        for old in records:
            if (
                old["q"] == start
                and old["cell"] == record["cell"]
                and old["blocker"] == record["blocker"]
            ):
                old["map_ns"] = max(old["map_ns"], record["map_ns"])
                return
        records.append(record)

    def committed(self, d, execution_ns):
        if not execution_ns:
            return
        self.signed[execution_ns] = {
            k: d[k]
            for k in ("path_signature", "unified_shape", "start_q", "path_hint_q")
        }
        # Only the latest actual commitment can receive a tracker onset in this process.
        # Keep prior publication identities for reordered ROS callbacks.
        if len(self.signed) > 512:
            self.signed.popitem(last=False)
        prior = self._prior(d)
        if prior:
            name = d["unified_shape"]
            self.rejected[name] = [r for r in self.rejected[name] if r not in prior]
            if not self.rejected[name]:
                self.rejected.pop(name)

    def execution_refused(self, fields):
        execution = stamp(fields.get("execution_stamp_ns"))
        prior = self.signed.get(execution)
        start = vector(fields.get("start_q"))
        if (
            not prior
            or not stamp(fields.get("measured_stamp_ns"))
            or not start
            or not vector(fields.get("path_hint_q"))
            or fields.get("path_signature", prior["path_signature"])
            != prior["path_signature"]
        ):
            return False
        self.deny(
            dict(
                prior,
                **{
                    k: fields.get(k, "none")
                    for k in (
                        "start_q",
                        "blocker",
                        "blocker_cell",
                        "blocker_point_m",
                        "map_stamp_ns",
                    )
                },
            )
        )
        return True

    @staticmethod
    def map_issue(d, now_ns):
        grid = stamp(d.get("map_stamp_ns"))
        if not grid or not now_ns:
            return "unified_map_stamp_missing"
        if grid > now_ns:
            return "unified_map_stamp_in_future"
        if now_ns - grid > 100000000:
            return "unified_map_stamp_stale"
        return ""

    def check(self, f, d, audit, now_ns):
        """Consume one exact native summary while the owner holds the outstanding audit lock."""
        check = f.get("unified_check", "missing")
        d.update(
            unified_check=check,
            unified_envelope_sha256=f.get("unified_envelope_sha256", "none"),
            unified_h_m=f.get("unified_h_m", "none"),
            map_stamp_ns=stamp(f.get("map_stamp_ns")),
            blocker=f.get("blocker", "none"),
            blocker_cell=f.get("blocker_cell", "none"),
            blocker_point_m=f.get("blocker_point_m", "none"),
        )
        if os.getenv('CARE_AUDIT_SNAPSHOT_VERSIONS')=='true':
            d['map_version']=stamp(f.get('map_version'))

        def failed(gate, why):
            d["unified_gate"] = gate
            d["failure_kind"] = why
            return gate

        if (
            not d.get("path_signature")
            or not vector(d.get("start_q"))
            or not vector(d.get("path_hint_q"))
            or not d.get("measured_stamp_ns")
        ):
            return failed("state_evidence", "missing_unified_path_or_measured_start")
        if stamp(f.get("trajectory_stamp_ns")) != audit or not audit:
            return failed("state_evidence", "unified_path_identity_mismatch")
        if d["unified_envelope_sha256"] != self.table_sha:
            return failed("state_evidence", "unified_envelope_hash_mismatch")
        if self.phase_sha is not None or f.get("phase_envelope_sha256") is not None:
            d["phase_envelope_sha256"] = f.get("phase_envelope_sha256")
            if d["phase_envelope_sha256"] != self.phase_sha:
                return failed("state_evidence", "phase_envelope_hash_mismatch")
            if check=="pass":
                mask=stamp(f.get("measured_issued_phase_mask"))
                source=stamp(f.get("measured_phase_source_ns"))
                checked=stamp(f.get("measured_phase_checked_ns"))
                command=stamp(f.get("measured_reference_stamp_ns"))
                if not (0<mask<=31 and 0<source<=checked<=stamp(now_ns) and checked-source<=50_000_000 and
                        (mask==31 or (0<command<=checked and checked-command<=50_000_000))):
                    return failed("state_evidence","unproven_issued_reference_phase")
                d.update(measured_issued_phase_mask=mask,measured_phase_source_ns=source,
                         measured_phase_checked_ns=checked,measured_reference_stamp_ns=command,
                         measured_reference_owner_ns=stamp(f.get("measured_reference_owner_ns")))
        try:
            floor = float(d["unified_h_m"])
        except (ValueError, TypeError):
            floor = float("nan")
        if not math.isfinite(floor) or abs(floor - self.hard_floor) > 1e-10:
            return failed("state_evidence", "unified_hard_floor_mismatch")
        if check == "state_evidence":
            return failed("state_evidence", "unified_state_evidence_unavailable")
        if check in ("unsupported_speed","speed_envelope_rejected"):
            self.deny(d)
            return failed("monitor_infeasible", "unified_" + check)
        if not d["map_stamp_ns"] or check not in (
            "pass",
            "monitor_infeasible",
            "tracking_clearance",
        ):
            return failed("state_evidence", "unified_audit_incomplete")
        issue = self.map_issue(d, now_ns)
        if issue:
            return failed("state_evidence", issue)
        if check != "pass":
            try:
                cell = tuple(int(v) for v in d["blocker_cell"].split(","))
            except (TypeError, ValueError):
                cell = ()
            if (
                d["blocker"] == "none"
                or len(cell) != 3
                or not vector(d["blocker_point_m"], 3)
            ):
                return failed("state_evidence", "unified_missing_blocker_identity")
            self.deny(d)
            return failed(
                "monitor_infeasible" if check == "monitor_infeasible" else "vbc",
                "unified_" + check,
            )
        for prior in self._prior(d):
            if d["map_stamp_ns"] <= prior["map_ns"]:
                # Re-evaluating the unchanged path is allowed. A stale safety result cannot sign it again.
                d.update(
                    blocker=prior["blocker"],
                    blocker_cell=prior["cell"],
                    blocker_point_m=prior["point"],
                    previous_rejection_map_ns=prior["map_ns"],
                )
                return failed(
                    "monitor_infeasible",
                    "previous_rejection_requires_new_full_path_evidence",
                )
        d["unified_gate"] = "pass"
        return "pass"
