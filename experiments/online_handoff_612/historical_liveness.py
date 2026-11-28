"""Bound the historical case014 planner-idle HOLD condition from native, timed evidence."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import os
import re
import sys
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from compute_fixed_mount_mask import RobotGeometry, write_json
from directional_guards import STUDY, read
from unknown_distance_tracking import endpoint_transform
from attribute_envelope_evidence import ros_fields


def union(spans):
    result = []
    for a, b in sorted((a, b) for a, b in spans if b > a):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def intersection(x, y):
    x, y = union(x), union(y)
    result = []
    i = j = 0
    while i < len(x) and j < len(y):
        a, b = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if b > a:
            result.append((a, b))
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return result


def subtract(x, y):
    result = []
    work = union(y)
    for a, b in union(x):
        for lo, hi in work:
            if hi <= a:
                continue
            if lo >= b:
                break
            if lo > a:
                result.append((a, lo))
            a = max(a, hi)
        if a < b:
            result.append((a, b))
    return result


class Clock:
    """Bracket ROS times with adjacent monotonic anchors, retaining plateaus."""

    def __init__(self, archive, observation, bounds, sensor_pairs):
        from audit_original_window_time import clock_anchors

        w0, w1 = bounds["start_monotonic_s"], bounds["end_monotonic_s"]
        r0, r1 = bounds["start_ros_s"], bounds["end_ros_s"]
        selected = [
            row
            for row in observation
            if w0 <= row["monotonic_s"] <= w1 and r0 <= row["ros_s"] <= r1
        ]
        coarse, _ = clock_anchors(
            archive,
            [
                row
                for row in selected
                if row["stage"] not in ("replacement_tick", "r1_cycle_timing")
            ],
            bounds,
        )
        # P0's sparse observation callbacks alone can leave half-second gaps. The controlled
        # native run recorded clock pairs even while the acquisition callbacks were waiting.
        rx = re.compile(rb"\[([0-9]+\.[0-9]+),\s*([0-9]+\.[0-9]+)\]")
        ratio = (w1 - w0) / (bounds["end_wall_unix_s"] - bounds["start_wall_unix_s"])
        native = []
        for member in (
            "logs/controlled.log",
            "logs/low_level_tracker.log",
            "logs/waypoint_generator.log",
        ):
            for wall, ros in rx.findall(archive.read(member)):
                wall = (float(wall) - bounds["start_wall_unix_s"]) * ratio
                ros = float(ros)
                if 0 <= wall <= w1 - w0 and r0 <= ros <= r1:
                    native.append((wall, ros))
        values = np.array(native)
        predicted = np.interp(values[:, 0], coarse[:, 0], coarse[:, 1]) + r0
        # Mixed/partially interleaved stdout lines occasionally pair unrelated timestamps.
        values = values[np.abs(values[:, 1] - predicted) < 0.15]
        values = values[np.argsort(values[:, 0], kind="stable")]
        buckets = np.floor(values[:, 0] / 0.005).astype(np.int64)
        boundaries = np.flatnonzero(np.r_[True, np.diff(buckets) != 0, True])
        reduced = [
            np.median(values[i:j], axis=0) for i, j in zip(boundaries, boundaries[1:])
        ]
        native_direct = [(row["monotonic_s"] - w0, row["ros_s"]) for row in selected]
        sensor_in_window = [
            (wall - w0, ros)
            for wall, ros in sensor_pairs
            if w0 <= wall <= w1 and r0 <= ros <= r1
        ]
        points = np.vstack(
            (
                coarse + [0, r0],
                reduced,
                native_direct,
                np.asarray(sensor_in_window).reshape(-1, 2),
            )
        )
        points = points[np.argsort(points[:, 0], kind="stable")]
        self.ros_high = np.maximum.accumulate(points[:, 1])
        self.ros_low = np.minimum.accumulate(points[::-1, 1])[::-1]
        self.clock_correction_s = float(np.max(self.ros_high - self.ros_low))
        self.wall = points[:, 0]
        self.start = float(w0)
        self.duration = float(w1 - w0)
        self.unix = bounds["start_wall_unix_s"]
        self.scale = self.duration / (bounds["end_wall_unix_s"] - self.unix)

    def bracket(self, t):
        # Strict neighboring anchors bound all wall times mapped to a repeated ROS stamp.
        left = np.clip(
            np.searchsorted(self.ros_high, t, side="left") - 1, 0, len(self.wall) - 1
        )
        right = np.clip(
            np.searchsorted(self.ros_low, t, side="right"), 0, len(self.wall) - 1
        )
        return self.wall[left], self.wall[right]

    def inner(self, r0, r1):
        return self.bracket(r0)[1], self.bracket(r1)[0]

    def outer(self, r0, r1):
        return self.bracket(r0)[0], self.bracket(r1)[1]


def recorded_state_runs(clock, times, truth, max_gap, ros_freshness=False):
    """Lower spans have consecutive fresh positive samples. Negative spans exclude possibilities."""
    t = np.asarray(times)
    v = np.asarray(truth, bool)
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    prev_wall, next_wall = clock.bracket(t)
    gaps = np.diff(t) if ros_freshness else next_wall[1:] - prev_wall[:-1]
    split = np.where((v[1:] != v[:-1]) | (gaps > max_gap))[0] + 1
    yes, no = [], []
    for idx in np.split(np.arange(len(t)), split):
        if len(idx):
            bounds = clock.inner(t[idx[0]], t[idx[-1]])
            (yes if v[idx[0]] else no).append(bounds)
    return union(yes), subtract([(0, clock.duration)], no)


def work_by_sequence(local, clock, extra_running=()):
    running, idle = defaultdict(list), defaultdict(list)
    for r, row in local:
        (running if row["running"] == "1" else idle)[row["plan_seq"]].append(r)
    for stamp, plan in extra_running:
        running[plan].append(stamp)
    # A false->true plan start always increments plan_sequence_; a live sequence
    # cannot stop and resume between two recorded running snapshots of that identity.
    return union(clock.inner(min(xs), max(xs)) for xs in running.values()), union(
        clock.inner(min(xs), max(xs))
        for k, xs in idle.items()
        if k not in running or min(xs) >= max(running[k])
    )


def goals(z, geom, bounds, clock):
    from audit_original_window_time import joint_samples

    with z.open("run/ee_target_pose.csv") as stream:
        rows = list(
            csv.DictReader(
                line.decode()
                for line in stream
                if line[:1].isdigit() or line.startswith(b"%time")
            )
        )
    ros = np.array([int(row["field.header.stamp"]) * 1e-9 for row in rows])
    xyz = np.array(
        [[float(row["field.pose.position." + k]) for k in "xyz"] for row in rows]
    )
    rot = Rotation.from_quat(
        np.array(
            [
                [float(row["field.pose.orientation." + k]) for k in "xyzw"]
                for row in rows
            ]
        )
    )
    if any(row["field.header.frame_id"] != geom.frame for row in rows) or np.any(
        np.diff(ros) < 0
    ):
        raise ValueError("Goal frame or ordering mismatch")
    measured = joint_samples(z)
    ix = np.searchsorted(ros, measured[:, 0], side="right") - 1
    relevant = (
        (ix >= 0)
        & (measured[:, 0] >= bounds["start_ros_s"] - 0.2)
        & (measured[:, 0] <= bounds["end_ros_s"] + 0.2)
    )
    ix = ix[relevant]
    m = measured[relevant]
    wrist, extrinsic, _ = endpoint_transform(geom)
    pose = geom.poses([wrist], m[:, 1:8])[wrist] @ extrinsic
    dist = np.linalg.norm(pose[:, :3, 3] - xyz[ix], axis=1)
    angle = (rot[ix].inv() * Rotation.from_matrix(pose[:, :3, :3])).magnitude()
    outside = (dist > 0.02) | (angle > 0.2)
    positive, possible = recorded_state_runs(
        clock, m[:, 0], outside, 0.2, ros_freshness=True
    )
    within = (m[:, 0] >= bounds["start_ros_s"]) & (m[:, 0] <= bounds["end_ros_s"])
    return (
        positive,
        possible,
        dict(
            measured_samples=int(within.sum()),
            outside_samples=int(outside[within].sum()),
            minimum_position_error_m=float(dist[within].min()),
            minimum_angle_rad=float(angle[within].min()),
        ),
    )


def native_grants(z, local, clock):
    grants = {
        int(row["request_id"]): row
        for _, row in ros_fields(z, "candidate_replacement_grant")
        if row["granted"] == "1"
    }
    finishes = defaultdict(list)
    reservations = {}
    for stamp, row in ros_fields(z, "candidate_replacement_request"):
        if row["action"] == "finish":
            finishes[int(row["request_id"])].append(stamp * 1e-9)
        if row["action"] == "reserve":
            reservations[int(row["request_id"])] = row
    regime = [(t * 1e-9, row["state"]) for t, row in ros_fields(z, "regime_summary")]
    state_failures = [
        t * 1e-9
        for t, row in ros_fields(z, "verification_outcome")
        if row.get("safety_gate") == "state_evidence"
    ]
    recent_repair, _ = recorded_state_runs(
        clock, *zip(*[(r, state == "REPAIR") for r, state in regime]), 1.0
    )

    events = list(
        map(json.loads, z.open("run/projector_traces/candidate_replacement.jsonl"))
    )
    receipts = {
        int(e["request_id"]): e
        for e in events
        if e["event"] == "grant_received" and str(e["grant"]["granted"]) == "1"
    }
    # These generation calls occur before the send(action=finish). An owner pre-release
    # also precedes that send, but only use it when ordered within this request's outcome.
    pre = {
        "reservation_first_processed",
        "grant_first_processed",
        "generation_stable_seed_ready",
        "generation_waiting_for_stable_seed",
        "grant_first_stable_seed",
        "grant_first_publication_lock",
    }
    supported = []
    for key, g in grants.items():
        if key not in receipts or key not in reservations or len(finishes[key]) != 1:
            continue
        request = reservations[key]
        if (
            request["mode_epoch"] != g["mode_epoch"]
            or request["query_stamp_ns"] != g["query_stamp_ns"]
        ):
            raise ValueError("Grant identity differs from its reservation")
        start = receipts[key]["monotonic_s"] - clock.start
        finish = finishes[key][0]
        outcomes = [
            e
            for e in events
            if e.get("request_id") == key
            and "new_token" in e
            and e["event"] != "grant_received"
        ]
        milestones = [
            e for e in events if e.get("request_id") == key and e["event"] in pre
        ]
        if outcomes:
            outcome = outcomes[0]
            # There is only one live generated owner; pair its release by result and trace order.
            position = events.index(outcome)
            if (
                position
                and events[position - 1]["event"] == "qp_replacement_owner_released"
                and events[position - 1].get("reason") == outcome["event"]
            ):
                milestones.append(events[position - 1])
        if not milestones or start > clock.duration:
            continue
        last = max(milestones, key=lambda e: e["monotonic_s"])
        end = min(
            last["monotonic_s"] - clock.start,
            (int(g["deadline_wall_ns"]) * 1e-9 - clock.unix) * clock.scale,
            clock.bracket(finish)[0],
        )
        if end <= start:
            continue
        # A pre-existing state-evidence retry outranks the replacement gate in
        # requestPlanLocked. Exclude every reservation with that concurrent ambiguity.
        blockers = [
            (r, row)
            for r, row in local
            if start - 0.55 <= clock.bracket(r)[1]
            and clock.bracket(r)[0] <= end
            and (
                "state_evidence" in row["event"]
                or row.get("plan_block_reason") == "state_evidence_retry_pending"
            )
        ]
        if blockers or any(
            start - 0.55 <= clock.bracket(r)[1] and clock.bracket(r)[0] <= end
            for r in state_failures
        ):
            continue
        # A mode change, explicit replacement exit or contradictory positive running
        # sample before the last pre-send witness would break the continuity proof.
        violations = [
            r
            for r, row in local
            if start < clock.bracket(r)[0]
            and clock.bracket(r)[1] < end
            and (row["running"] == "1" or row["candidate_replacement_pending"] == "0")
        ]
        if violations:
            continue
        for a, b in intersection(
            [(max(0.0, start), min(clock.duration, end))], recent_repair
        ):
            supported.append(
                dict(
                    request_id=key,
                    from_wall_s=a,
                    to_wall_s=b,
                    last_pre_send_event=last["event"],
                    trigger_reason=request["reason"],
                    mode_epoch=int(g["mode_epoch"]),
                )
            )
    return supported


def native_planner_evidence(case, clock, score):
    requested = []
    replacement = []
    other_zero = []
    busy = set()
    starts = set()
    blocks = set()
    block_re = re.compile(
        r"\[PLAN_BLOCKED\] reason=(\S+) wall_s_start=(\S+) wall_s_end=(\S+) duration_s=(\S+) mode_epoch=(\d+) requested=([01])"
    )
    for line in (case / "native_tracker_events.log").read_text().splitlines():
        ts, sep, msg = line.partition(" ")
        if not sep:
            continue
        if msg.startswith("[PLAN_BLOCKED]"):
            match = block_re.search(msg)
            if not match:
                raise ValueError("Malformed native block interval")
            reason, a, b, duration, epoch, req = match.groups()
            a = max(0.0, (float(a) - clock.unix) * clock.scale)
            b = min(clock.duration, (float(b) - clock.unix) * clock.scale)
            if a < b:
                blocks.add((a, b, reason, int(req), int(epoch)))
        elif msg.startswith("[SMOOTH_BUSY]"):
            values = dict(w.split("=", 1) for w in msg.split() if "=" in w)
            busy.add(
                (float(ts), values["plan_seq"], values["running"], values["queued"])
            )
        elif "[LocalSparseSCPPlanner] plan " in msg:
            match = re.search(
                r"\[LocalSparseSCPPlanner\] plan (\d+) started reason=", msg
            )
            if match:
                starts.add((float(ts), match[1]))
    archived = {
        (r["from_wall_s"], r["to_wall_s"], r["reason"], r["requested"], r["epoch"])
        for r in score["blocked_intervals"]
    }
    if archived != blocks:
        raise ValueError(
            "Signed native [PLAN_BLOCKED] intervals differ from the retained score"
        )
    for a, b, reason, req, epoch in blocks:
        if req:
            requested.append((a, b))
        elif reason == "replacement_pending":
            replacement.append((a, b))
        else:
            other_zero.append((a, b))
    running = starts | {(t, seq) for t, seq, active, queued in busy if active == "1"}
    return union(requested), union(replacement), union(other_zero), running, len(busy)


def summaries(possible, definite, threshold=2.0):
    possible = union(possible)
    definite = intersection(definite, possible)
    long = [p for p in possible if p[1] - p[0] > threshold]
    exact = [p for p in definite if p[1] - p[0] > threshold]
    # Several lower-bound islands may be fragments of the same possible episode.
    minimum = sum(any(max(a, c) < min(b, d) for c, d in exact) for a, b in long)
    maximum = sum(max(0, int(np.ceil((b - a) / threshold)) - 1) for a, b in long)

    def describe(spans):
        return [
            dict(start_wall_s=float(a), end_wall_s=float(b), wall_s=float(b - a))
            for a, b in spans
        ]

    return dict(
        episodes_lower_bound=int(minimum),
        episodes_upper_bound=int(maximum),
        unresolved_possible_contiguous_intervals=len(long),
        longest_lower_s=float(max((b - a for a, b in definite), default=0)),
        longest_upper_s=float(max((b - a for a, b in possible), default=0)),
        confirmed_long_spans=describe(exact),
        possible_long_spans=describe(long),
    )


def add_span_receipts(spans, grants, closed, definite):
    for span in spans:
        window = [(span["start_wall_s"], span["end_wall_s"])]
        span["confirmed_l1_overlap_s"] = sum(
            b - a for a, b in intersection(window, definite)
        )
        span["closed_replacement_no_queue_overlap_s"] = sum(
            b - a for a, b in intersection(window, closed)
        )
        span["replacement_grant_receipts"] = [
            dict(
                request_id=g["request_id"],
                trigger_reason=g["trigger_reason"],
                mode_epoch=g["mode_epoch"],
                overlap_s=sum(b - a for a, b in match),
            )
            for g in grants
            for match in [intersection(window, [(g["from_wall_s"], g["to_wall_s"])])]
            if match
        ]


def sensor_clock_sources(case, tag, receipt, out):
    # The already archived adapter pins the actual input bytes. Each matching forwarded
    # event carries time.monotonic_ns and rospy.Time.now at emission, independently of the
    # planner; this clocks even the long stretches where the planner stopped logging.
    from retain_round2 import link

    dest = out / "liveness_anchor_sources" / (tag + "_sensor_gate.jsonl")
    original = Path(receipt["actual_environment"]["CARE_SENSOR_GATE_TRACE"])
    if not dest.is_file():
        link(original, dest)
    bridge = next(
        case.glob("baseline/fixed/runtime/logs/*/*/run/valid_interval_rays.jsonl")
    )
    pairs = {
        (int(e["input_stamp_ns"]), e["input_sha256"])
        for e in map(json.loads, bridge.read_text().splitlines())
    }
    forwarded = [
        e
        for e in map(json.loads, dest.read_text().splitlines())
        if e["event"] == "forwarded"
    ]
    supported = [e for e in forwarded if (int(e["stamp_ns"]), e["sha256"]) in pairs]
    if len(supported) == 0:
        raise ValueError(
            "No clock anchors share a packet identity with the retained ToF adapter"
        )
    return [(e["monotonic_ns"] * 1e-9, e["ros_ns"] * 1e-9) for e in supported], dict(
        file=str(dest.relative_to(out)),
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        forwarded=len(forwarded),
        matched_to_adapter=len(supported),
    )


def audit(previous, tag, geom, out):
    case = previous / "window_inputs" / tag
    runtime = case / "baseline/fixed/runtime"
    score = read(previous / "window_scores" / (tag + ".json"))
    receipt = read(case / "baseline/runs" / (tag + ".json"))
    bounds = receipt["result"]["benchmark_window"]
    trace = map(
        json.loads,
        (runtime / "outputs/cdf_model_ab" / (tag + "_observation.jsonl"))
        .read_text()
        .splitlines(),
    )
    sensor, sensor_meta = sensor_clock_sources(case, tag, receipt, out)
    with ZipFile(next(runtime.glob("*live_" + tag + ".zip"))) as z:
        stop = json.loads(z.read("run/goal_stop_status.json"))
        clock = Clock(z, trace, bounds, sensor)
        if (
            stop["reason"] != "max_timeout"
            or stop.get("scene_guard_abort")
            or receipt["result"]["contact_events"]
        ):
            raise ValueError(f"{tag}: explicit task termination requires its timestamp")
        local = [(t * 1e-9, r) for t, r in ros_fields(z, "local_planner_summary")]
        if not local:
            raise ValueError("Missing native planner summaries")
        tracker = [
            (int(r["sample_ros_ns"]) * 1e-9, "HOLD" in r["execution_state"])
            for _, r in ros_fields(z, "tracker_summary")
        ]
        holding, maybe_hold = recorded_state_runs(clock, *zip(*tracker), 0.5)
        outside, maybe_out, goal_stats = goals(z, geom, bounds, clock)
        queued, pending, refused, run_receipts, busy_receipts = native_planner_evidence(
            case, clock, score
        )
        busy, idle = work_by_sequence(local, clock, run_receipts)
        grants = native_grants(z, local, clock)
    no_work = union(
        pending
        + [(r["from_wall_s"], r["to_wall_s"]) for r in grants]
        + intersection(idle, refused)
    )
    possible = subtract(intersection(maybe_hold, maybe_out), busy + queued)
    definite = intersection(intersection(holding, outside), no_work)
    result = summaries(possible, definite)
    for key in ("confirmed_long_spans", "possible_long_spans"):
        add_span_receipts(
            result[key], grants, pending, intersection(possible, definite)
        )
    last = [
        (r, row)
        for r, row in local
        if bounds["start_ros_s"] <= r <= bounds["end_ros_s"]
    ][-1]
    last_bounds = clock.bracket(last[0])
    last_event = last[1]["event"]
    trailing = (float(last_bounds[1]), clock.duration)
    certified_holding = intersection([trailing], holding)
    possible_suffix = max(
        (b - a for a, b in intersection([trailing], possible)), default=0
    )
    result.update(
        tag=tag,
        scene=score["scene"],
        group={"b": "611 repeat", "t": "P0", "a": "P1a timer", "d": "P1a dispatch"}[
            tag[4]
        ],
        window_s=clock.duration,
        goal=goal_stats,
        archive_sha256=receipt["result"]["archive_sha256"],
        evidence=dict(
            sensor_clock_source=sensor_meta,
            observation_clock_max_anchor_gap_s=float(np.diff(clock.wall).max()),
            clock_anchor_count=len(clock.wall),
            max_clock_anchor_disagreement_ros_s=clock.clock_correction_s,
            tracker_samples=len(tracker),
            planner_samples=len(local),
            native_grant_proofs=grants,
            closed_p0_queue_true=len(queued),
            closed_p0_replacement_zero=len(pending),
            direct_running_pieces=len(busy),
            start_or_busy_running_receipts=len(run_receipts),
            all_native_busy_receipts=busy_receipts,
            outcome=stop["reason"],
        ),
        terminal_suffix=dict(
            last_native_event=last_event,
            plan_seq=int(last[1]["plan_seq"]),
            running=int(last[1]["running"]),
            block_reason=last[1].get("plan_block_reason"),
            block_requested=last[1].get("plan_block_requested"),
            block_field_meaning="Timing gate sample. No continuously recorded planner queue after window's last native planner event.",
            start_wall_range_s=list(map(float, last_bounds)),
            duration_after_last_event_s=float(clock.duration - last_bounds[1]),
            confirmed_recorded_hold_after_s=float(
                sum(b - a for a, b in certified_holding)
            ),
            possible_contiguous_l1_after_s=float(possible_suffix),
            exhausted_long_tail=bool(
                "exhausted_hold" in last_event
                and clock.duration - last_bounds[1] >= 5
                and possible_suffix >= 5
            ),
        ),
    )
    return result


def compare_previous(rows, previous):
    labels = {
        "611 repeat": "611_replay",
        "P0": "P0",
        "P1a timer": "P1a_timer",
        "P1a dispatch": "P1a_dispatch",
    }
    old = {
        r["tag"]: bool(r["no_plan_exhausted_near_static_5s"])
        for r in previous["window_counts"]
    }
    if set(old) != {r["tag"] for r in rows}:
        raise ValueError(
            "Previous silent-tail comparison does not contain the identical window set"
        )
    mismatch = [
        r["tag"]
        for r in rows
        if r["terminal_suffix"]["exhausted_long_tail"] != old[r["tag"]]
    ]
    return dict(
        old_P1a_terminal_comparison="612_round2/p1a_terminal_hold_attribution.json",
        old_terminal_counts={
            k: previous["groups"][v]["terminal_5s"] for k, v in labels.items()
        },
        reconstructed_terminal_counts={
            k: sum(
                r["terminal_suffix"]["exhausted_long_tail"]
                for r in rows
                if r["group"] == k
            )
            for k in labels
        },
        mismatched_windows=mismatch,
        meaning="Separately reproduces the legacy exhausted, no-new-plan, >=5 s near-static tail diagnosis. Last queue state in these tails is unknown.",
    )


def baseline_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["group"] in {"611 repeat", "P0"}:
            groups[row["scene"]].append(row)
    return {
        scene: dict(
            window_count=len(items),
            episodes_lower_bound=sum(r["episodes_lower_bound"] for r in items),
            episodes_upper_bound=sum(r["episodes_upper_bound"] for r in items),
            windows_with_confirmed_episode=sum(
                r["episodes_lower_bound"] > 0 for r in items
            ),
            windows_with_possible_episode=sum(
                r["episodes_upper_bound"] > 0 for r in items
            ),
            longest_lower_s=max(r["longest_lower_s"] for r in items),
            longest_upper_s=max(r["longest_upper_s"] for r in items),
        )
        for scene, items in groups.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if os.environ.get("CARE_HISTORICAL_LIVENESS") != "true":
        parser.exit(0, "CARE_HISTORICAL_LIVENESS is off.\n")
    root = args.workspace.resolve()
    prev = (args.previous or root / STUDY / "612_round2").resolve()
    out = (args.output or root / STUDY / "612_round3").resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(
        0,
        str(
            root
            / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
        ),
    )
    geom = RobotGeometry(
        prev
        / "replay_runtime/src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    )
    rows = []
    for phase in "btad":
        for scene in ("clutter", "empty"):
            for i in range(1, 4):
                r = audit(prev, f"c612{phase}{scene}{i}", geom, out)
                rows.append(r)
                print(
                    r["tag"],
                    r["episodes_lower_bound"],
                    r["episodes_upper_bound"],
                    round(r["longest_lower_s"], 3),
                    round(r["longest_upper_s"], 3),
                    flush=True,
                )
    dossier = dict(
        definition="Tracker HOLD, measured FK outside 20 mm position OR 0.2 rad orientation tolerances, no running or queued planner work, prior to explicit task termination, continuously longer than 2 monotonic seconds.",
        methods=[
            "Joint-state FK uses the deployed solids and calibrated EE_link at all native samples; HOLD uses the original tracker execution_state.",
            "ROS state boundary times are shrunk for lower and expanded for upper evidence with the original monotonic/ROS clock anchors. Reordered anchors use the envelope of forward maximum and backward minimum ROS stamps; both endpoints also span ties. Freshness gaps exceeding 0.5 wall s for tracker or 0.2 ROS s for joints interrupt a lower proof. Each matched sensor-gate forwarded event adds a native monotonic/ROS pair, verified against recorded packet SHA and source stamp. Original observation anchors are also supplemented with dual-clock log pairs from tracker, waypoint and controlled nodes (5 ms wall buckets, .15 s original outlier rejection).",
            "Lower no-work evidence uses successful native grants that clear both latches through a matching pre-finish R1 milestone, with timer/start guard and no contradictory state retry; or closed P0 replacement_pending/requested=0 intervals. Other refused intervals require two native not-running snapshots of one unchanged plan number.",
            "Upper evidence removes proven non-HOLDs, goal-tolerant intervals, runs positively seen at two snapshots of the same sequence, and closed P0 queue-true spans. Unobserved latch states remain possible. An open P0 reason with no closing record is insufficient to prove no queue continuously through the window end.",
            "Episode count lower bound counts separated possible regions containing a confirmed run >2 s; upper bound is the number of >2 s runs that can fit, allowing silent request toggles inside each possible region. Evidence bounds describe the sampled monotonic/ROS reconstruction; subscriber-local historical receipt lag was not recorded.",
            "state_evidence_retry_exhausted_hold and repair_candidate_replacement_exhausted_hold are recovery dispositions. Explicit benchmark termination checked separately using goal_stop_status and contact receipts.",
        ],
        baseline_by_scene=baseline_groups(rows),
        validation=compare_previous(
            rows, read(prev / "p1a_terminal_hold_attribution.json")
        ),
        windows=rows,
    )
    write_json(out / "liveness_historical.json", dossier)
    with (out / "liveness_historical.csv").open("w", newline="") as stream:
        cols = [
            "tag",
            "group",
            "scene",
            "episodes_lower_bound",
            "episodes_upper_bound",
            "unresolved_possible_contiguous_intervals",
            "longest_lower_s",
            "longest_upper_s",
            "last_native_event",
            "possible_terminal_suffix_s",
            "exhausted_long_tail",
        ]
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            tail = r["terminal_suffix"]
            item = {k: r[k] for k in cols if k in r}
            writer.writerow(
                dict(
                    item,
                    last_native_event=tail["last_native_event"],
                    possible_terminal_suffix_s=tail["possible_contiguous_l1_after_s"],
                    exhausted_long_tail=tail["exhausted_long_tail"],
                )
            )


if __name__ == "__main__":
    main()
