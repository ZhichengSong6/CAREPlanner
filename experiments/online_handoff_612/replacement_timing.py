"""Measure grant latency and comparable R1 publication cycles in a scored case014 window."""

from collections import Counter
import json
import sys
from zipfile import ZipFile

import numpy as np


def distribution(samples):
    if not len(samples):
        return dict(n=0, p50=None, p90=None, p99=None, max=None)
    q = np.percentile(samples, [50, 90, 99, 100])
    return dict(
        n=len(samples),
        p50=float(q[0]),
        p90=float(q[1]),
        p99=float(q[2]),
        max=float(q[3]),
    )


def censored_p90(completed, unserved):
    ordered = sorted(completed)
    count = len(ordered) + unserved
    rank = 0.9 * (count - 1)
    if count and int(np.ceil(rank)) < len(ordered):
        return float(np.interp(rank, np.arange(len(ordered)), ordered))
    return None


def native_grant_times(lines, window):
    """The wall_v2 C++ reservation sets deadline_wall_ns to the grant time plus 10 s."""
    first_wall = window["start_wall_unix_s"]
    first_mono = window["start_monotonic_s"]
    scale = (window["end_monotonic_s"] - first_mono) / (
        window["end_wall_unix_s"] - first_wall
    )
    grants = {}
    for line in lines:
        if not line[:1].isdigit():
            continue
        payload = line.partition(b",")[2].decode()
        fields = dict(w.split("=", 1) for w in payload.split() if "=" in w)
        if fields.get("granted") != "1":
            continue
        if fields.get("lease_timing") != "wall_v2":
            raise ValueError(
                "Cannot recover native grant time without a wall_v2 reservation"
            )
        native = (int(fields["deadline_wall_ns"]) - 10_000_000_000) * 1e-9
        key = int(fields["request_id"])
        clock = (native - first_wall) * scale + first_mono
        if key in grants and grants[key] != (clock, fields["deadline_wall_ns"]):
            raise ValueError("Conflicting native grant identities")
        grants[key] = (clock, fields["deadline_wall_ns"])
    return grants


def native_processing(events, native_grants, callback_results, start, end):
    """Measure from the common C++ grant clock, including ROS delivery and receiver lock wait."""
    callbacks = {r["id"]: r for r in callback_results["requests"]}
    received = {
        r["request_id"]: r
        for r in events
        if r["event"] == "grant_received" and str(r["grant"]["granted"]) == "1"
    }
    details = []
    values = []
    late = []
    censored = []
    for key, (stamp, deadline) in native_grants.items():
        if not start <= stamp <= end:
            continue
        entry = dict(id=key, native_grant_wall=stamp)
        details.append(entry)
        recv = received.get(key)
        if recv and recv["grant"]["deadline_wall_ns"] != deadline:
            raise ValueError("Subscriber and native planner identify different grants")
        rx = recv.get("received_wall", recv["monotonic_s"]) if recv else None
        callback = callbacks.get(key, {})
        first = None
        if callback.get("latency_s") is not None:
            first = rx + callback["latency_s"]
            entry["evidence"] = "first_processing_event"
        elif recv:
            # Some historical reservations were first inspected before their grant.
            # A later grant-specific action gives an upper bound on first handling.
            proof = [
                r
                for r in events
                if r.get("request_id") == key
                and rx <= r["monotonic_s"] <= end
                and r["event"]
                in (
                    "generation_waiting_for_stable_seed",
                    "generation_stable_seed_ready",
                    "grant_dispatch_rejected",
                    "generation_expired",
                    "owner_promotion_applied_requires_existing_gates",
                    "ancestor_owner_restored_requires_existing_gates",
                )
            ]
            if proof:
                record = min(proof, key=lambda r: r["monotonic_s"])
                first = record["monotonic_s"]
                entry["evidence"] = "upper_bound:" + record["event"]
        if first is None:
            entry.update(evidence="right_censored", observed_lower_bound_s=end - stamp)
            (censored if end - stamp < 0.05 else late).append(key)
            continue
        if first < stamp - 0.0001:
            raise ValueError("Processing predates native authorization")
        delay = max(0.0, first - stamp)
        entry.update(latency_s=delay, subscriber_record_s=rx - stamp)
        values.append(delay)
    return dict(
        distribution=distribution(values),
        requests=details,
        unserviced_50ms=late,
        right_censored=censored,
        p90_upper_bound_s=censored_p90(values, len(late)),
    )


def set_grant_metrics(metrics, timing):
    metrics["M4_grant_to_first_s"] = timing["native_grants"]["distribution"]
    metrics["M4_receiver_to_first_s"] = timing["grants"]["distribution"]
    metrics["M4_native_unserviced_50ms"] = timing["native_grants"]["unserviced_50ms"]


def grant_latencies(events, start, end, dedicated):
    grants = {}
    grant_logs = {}
    processed = {}
    milestones = {}
    late = []
    censored = []
    details = []
    reason = "grant_first_processed" if dedicated else "reservation_first_processed"
    for row in events:
        key = row.get("request_id")
        t = row["monotonic_s"]
        if row["event"] == "grant_received" and str(row["grant"]["granted"]) == "1":
            grants.setdefault(key, row.get("received_wall", t))
            grant_logs.setdefault(key, t)
        elif row["event"] == reason:
            processed.setdefault(key, []).append((t, row))
        elif row["event"] in (
            "generation_stable_seed_ready",
            "generation_waiting_for_stable_seed",
            "grant_first_stable_seed",
            "grant_first_publication_lock",
            "grant_dispatch_rejected",
        ):
            milestones.setdefault(key, []).append((t, row))
    values = []
    for key, grant in sorted(grants.items()):
        if not start <= grant <= end:
            continue
        entry = dict(id=key, grant_wall=grant, grant_log_s=grant_logs[key] - grant)
        details.append(entry)
        for t, record in milestones.get(key, []):
            if grant <= t <= end:
                field = {
                    "generation_stable_seed_ready": "generation_seed_ready_s",
                    "generation_waiting_for_stable_seed": "first_seed_wait_report_s",
                    "grant_first_stable_seed": "first_stable_seed_s",
                    "grant_first_publication_lock": "first_publication_lock_s",
                    "grant_dispatch_rejected": "rejection_s",
                }[record["event"]]
                entry.setdefault(
                    field, record.get("processing_delay_wall_s", t - grant)
                )
                if field == "rejection_s":
                    entry["rejection_reason"] = record.get("reason")
        after = next(
            ((t, r) for t, r in processed.get(key, []) if grant <= t <= end), None
        )
        if after is None:
            (censored if end - grant < 0.05 else late).append(key)
            entry.update(first_wall=None, observed_lower_bound_s=end - grant)
            continue
        first, rec = after
        delay = rec["processing_delay_wall_s"] if dedicated else first - grant
        if delay < 0 or delay > first - grant + 0.0001:
            raise ValueError(f"Inconsistent grant timing for request {key}")
        values.append(delay)
        entry.update(
            first_wall=first,
            latency_s=delay,
            operation=rec.get("operation"),
            seed_at_first_check=rec.get("seed_check"),
        )
    # Right-censored requests with <50 ms of follow-up are reported separately.
    # A remaining unserved grant belongs in the slow tail. Its unmeasured
    # upper bound affects the p90 only if the quantile uses its rank.
    milestone_stats = {
        field: distribution([row[field] for row in details if field in row])
        for field in (
            "grant_log_s",
            "first_seed_wait_report_s",
            "first_stable_seed_s",
            "generation_seed_ready_s",
            "first_publication_lock_s",
            "rejection_s",
        )
    }
    return dict(
        distribution=distribution(values),
        p90_upper_bound_s=censored_p90(values, len(late)),
        milestones=milestone_stats,
        unserviced_50ms=late,
        right_censored=censored,
        requests=details,
    )


def measure(root, trial, tag, dedicated):
    sys.path.insert(
        0,
        str(
            root
            / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
        ),
    )
    from audit_original_window_time import clock_anchors

    runtime = trial / "baseline/fixed/runtime"
    trace_path = runtime / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")
    with ZipFile(next(runtime.glob("*live_" + tag + ".zip"))) as archive:
        win = json.loads(archive.read("run/goal_stop_status.json"))["benchmark_window"]
        a, b = win["start_monotonic_s"], win["end_monotonic_s"]
        lo, hi = win["start_ros_s"], win["end_ros_s"]
        trace = [
            x
            for x in map(json.loads, trace_path.read_text().splitlines())
            if a <= x["monotonic_s"] <= b and lo <= x["ros_s"] <= hi
        ]
        reference = [
            x
            for x in trace
            if x["stage"] not in ("replacement_tick", "r1_cycle_timing")
        ]
        anchors, _ = clock_anchors(archive, reference, win)
        ros, first = np.unique(anchors[:, 1], return_index=True)
        cycles = []
        for line in archive.open("run/waypoint_summary.csv"):
            if (
                not line[:1].isdigit()
                or b"reason=c47_visibility_acquisition " not in line
            ):
                continue
            stamp = int(line.partition(b",")[0]) * 1e-9
            if lo <= stamp <= hi:
                cycles.append(stamp)
        if len(cycles) < 2 or any(t < s for s, t in zip(cycles, cycles[1:])):
            raise ValueError(f"No ordered R1 cycle publication stream in {tag}")
        clocks = np.interp(np.array(cycles) - lo, ros, anchors[first, 0])
        delta = np.diff(clocks)
        last_snapshot = None
        for line in archive.open("run/local_planner_summary.csv"):
            if not line[:1].isdigit():
                continue
            t, _, payload = line.partition(b",")
            stamp = int(t) * 1e-9
            if lo <= stamp <= hi:
                fields = dict(w.split(b"=", 1) for w in payload.split() if b"=" in w)
                last_snapshot = dict(
                    ros_s=stamp,
                    wall_s=float(np.interp(stamp - lo, ros, anchors[first, 0])),
                    event=fields[b"event"].decode(),
                    plan=int(fields[b"plan_seq"]),
                )
        replacements = [
            json.loads(line)
            for line in archive.open("run/projector_traces/candidate_replacement.jsonl")
        ]
        native = native_grant_times(
            archive.open("run/candidate_replacement_grant.csv"), win
        )
    grants = grant_latencies(replacements, a, b, dedicated)
    ticks = [x["fields"] for x in trace if x["stage"] == "replacement_tick"]
    direct = [x["fields"] for x in trace if x["stage"] == "r1_cycle_timing"]
    skipped = Counter(t["skip_reason"] for t in ticks if t["skipped"])
    return dict(
        grants=grants,
        native_grants=native_processing(replacements, native, grants, a, b),
        cycle_completion_wall_s=distribution(delta),
        cycle_abs_jitter_from_20ms_ros_s=distribution(abs(np.diff(cycles) - 0.02)),
        cycle_start_wall_s=distribution(
            [x["period_wall_s"] for x in direct if x.get("period_wall_s") is not None]
        ),
        tick_wall_s=distribution([x["tick_wall_s"] for x in ticks]),
        skips=dict(skipped),
        tick_errors=sum(t["skip_reason"] == "error" for t in ticks),
        skipped_fraction=sum(skipped.values()) / len(ticks) if ticks else None,
        tick_count=len(ticks),
        cycle_publications=len(cycles),
        last_planner_snapshot=last_snapshot,
    )
