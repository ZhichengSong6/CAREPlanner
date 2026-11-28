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


def grant_latencies(events, start, end, dedicated):
    grants = {}
    processed = {}
    late = []
    censored = []
    details = []
    reason = "grant_first_processed" if dedicated else "reservation_first_processed"
    for row in events:
        key = row.get("request_id")
        t = row["monotonic_s"]
        if row["event"] == "grant_received" and str(row["grant"]["granted"]) == "1":
            grants.setdefault(key, row.get("received_wall", t))
        elif row["event"] == reason:
            processed.setdefault(key, []).append((t, row))
    values = []
    for key, grant in sorted(grants.items()):
        if not start <= grant <= end:
            continue
        after = next(
            ((t, r) for t, r in processed.get(key, []) if grant <= t <= end), None
        )
        if after is None:
            (censored if end - grant < 0.05 else late).append(key)
            details.append(
                dict(
                    id=key,
                    grant_wall=grant,
                    first_wall=None,
                    observed_lower_bound_s=end - grant,
                )
            )
            continue
        first, rec = after
        delay = rec["processing_delay_wall_s"] if dedicated else first - grant
        if delay < 0 or delay > first - grant + 0.0001:
            raise ValueError(f"Inconsistent grant timing for request {key}")
        values.append(delay)
        details.append(
            dict(id=key, grant_wall=grant, first_wall=first, latency_s=delay)
        )
    return dict(
        distribution=distribution(values),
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
        replacements = [
            json.loads(line)
            for line in archive.open("run/projector_traces/candidate_replacement.jsonl")
        ]
    grants = grant_latencies(replacements, a, b, dedicated)
    ticks = [x["fields"] for x in trace if x["stage"] == "replacement_tick"]
    direct = [x["fields"] for x in trace if x["stage"] == "r1_cycle_timing"]
    skipped = Counter(t["skip_reason"] for t in ticks if t["skipped"])
    return dict(
        grants=grants,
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
    )
