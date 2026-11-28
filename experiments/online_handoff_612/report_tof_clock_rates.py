"""Compare observed ToF packets over each original wall-clock and simulator-clock window."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from directional_guards import STUDY, SWITCH, read
from retain_round2 import link


def packet_counts(events, bounds):
    wall_start, wall_end = (bounds[name + "_monotonic_ns"] for name in ("start", "end"))
    ros_start, ros_end = (bounds[name + "_ros_ns"] for name in ("start", "end"))
    if wall_end <= wall_start or ros_end <= ros_start:
        raise ValueError("Cannot compute a packet rate for a nonpositive window")
    sent = [e for e in events if e["event"] == "forwarded"]
    if not sent:
        raise ValueError("No native forwarded sensor events")
    by_wall = [e for e in sent if wall_start <= e["monotonic_ns"] <= wall_end]
    return dict(
        wall_s=(wall_end - wall_start) * 1e-9,
        ros_s=(ros_end - ros_start) * 1e-9,
        start_wall_monotonic_ns=wall_start,
        end_wall_monotonic_ns=wall_end,
        start_ros_ns=ros_start,
        end_ros_ns=ros_end,
        gate_forwarded_wall_window=len(by_wall),
        gate_forwarded_unique_wall_window=len(
            {(e["stamp_ns"], e["sha256"]) for e in by_wall}
        ),
        gate_forwarded_ros_window=sum(
            ros_start <= e["ros_ns"] <= ros_end for e in sent
        ),
    )


def row(current, previous, c0_path):
    c0 = read(c0_path)
    tag = c0["tag"]
    study = next(
        p
        for p in (current, previous)
        if (p / "window_inputs" / tag / "baseline/runs" / (tag + ".json")).is_file()
    )
    record = read(study / "window_inputs" / tag / "baseline/runs" / (tag + ".json"))
    body = read(study / "repeated_body" / (tag + "_whole_body.json"))
    if not (
        body["archive_sha256"]
        == record["result"]["archive_sha256"]
        == c0["archive_sha256"]
        and body["raw_bag_source"]["sha256"] == c0["bag_sha256"]
    ):
        raise ValueError(tag + ": window inputs refer to distinct recordings")
    name = tag + "_sensor_gate.jsonl"
    trace = current / "liveness_anchor_sources" / name
    if not trace.is_file():
        trace = current / "tof_clock_sources" / name
        if not trace.is_file():
            link(Path(record["actual_environment"]["CARE_SENSOR_GATE_TRACE"]), trace)
    raw = trace.read_bytes()
    bounds = record["result"]["benchmark_window"]
    counts = packet_counts(map(json.loads, raw.splitlines()), bounds)
    if any(
        abs(round(v * 1e9) - bounds[edge + "_ros_ns"]) > 1
        for v, edge in zip(body["window_ros_s"], ("start", "end"))
    ):
        raise ValueError(tag + ": whole-body and run windows differ")
    guard = c0["relative"]["metrics"]["tof_packets"]
    matched = body["exact_task_source_packets"]
    if (
        guard["value"] != matched
        or c0["unknown_distance"]["source"]["source_verified_task_packets"] != matched
    ):
        raise ValueError(
            tag + ": observed source matches and scored packet count differ"
        )
    return dict(
        tag=tag,
        scene=c0["scene"],
        baseline_pool_member=tag in c0["baseline_tags"],
        **counts,
        ros_per_wall_s=counts["ros_s"] / counts["wall_s"],
        bag_received_in_ros_window=body["task_packets"],
        source_matched_in_ros_window=matched,
        unmatched_received_packets=body["task_packets"] - matched,
        matched_per_wall_s=matched / counts["wall_s"],
        matched_per_ros_s=matched / counts["ros_s"],
        count_baseline_min=guard["baseline"]["min"],
        count_baseline_median=guard["baseline"]["median"],
        count_baseline_max=guard["baseline"]["max"],
        count_required_min=guard["threshold"],
        count_gate_passed=guard["passed"],
        sensor_gate_trace=str(trace.relative_to(current)),
        sensor_gate_sha256=hashlib.sha256(raw).hexdigest(),
        bag_sha256=c0["bag_sha256"],
        body_provenance_source=body["packet_provenance_source"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--current", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    if os.environ.get(SWITCH) != "true":
        parser.exit(0, SWITCH + " is off.\n")
    study = args.workspace.resolve() / STUDY
    current = (args.current or study / "612_round3").resolve()
    previous = (args.previous or study / "612_round2").resolve()
    rows = [row(current, previous, p) for p in sorted((current / "c0").glob("*.json"))]
    if not rows:
        parser.error("No completed C0 windows to report")
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", dir=current, delete=False
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(stream.name, current / "c0_tof_clock_rates.csv")
    method = dict(
        windows=len(rows),
        counted="Each valid-interval ray packet recorded inside the inclusive ROS bag-receipt window has a source stamp and byte-identity match through the adapter to the fused sensor message. The count gate compares this numerator to the unmodified scene-pool minimum.",
        sent="The sensor gate timestamps each forwarded event after native publish() using monotonic time and ROS time. The table counts both emission windows separately, and deduplicates source stamp plus payload SHA only for the explicit unique column.",
        rates="The same source-matched packet numerator is divided by either the benchmark monotonic duration or the benchmark ROS duration. Source emission and bag receipt have distinct timestamps; their independent boundary counts can differ.",
        summaries={},
    )
    for label, members in (
        ("all", rows),
        ("reference_pool", [r for r in rows if r["baseline_pool_member"]]),
    ):
        if not members:
            continue
        ros = np.array([r["ros_s"] for r in members])
        count = np.array([r["source_matched_in_ros_window"] for r in members])
        rate = count / ros
        method["summaries"][label] = dict(
            windows=len(members),
            correlation_count_with_ros_duration=float(np.corrcoef(ros, count)[0, 1])
            if np.ptp(ros) > 0 and np.ptp(count) > 0
            else None,
            packets_per_ros_s=dict(
                min=float(rate.min()),
                median=float(np.median(rate)),
                max=float(rate.max()),
            ),
            total_source_matched=int(count.sum()),
            total_unmatched_received=sum(
                r["unmatched_received_packets"] for r in members
            ),
        )
    with tempfile.NamedTemporaryFile(mode="w", dir=current, delete=False) as stream:
        json.dump(method, stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(stream.name, current / "c0_tof_clock_rates_method.json")
    print(
        f"{len(rows)} windows scored. Count gates stay on source-matched packets per original window."
    )


if __name__ == "__main__":
    main()
