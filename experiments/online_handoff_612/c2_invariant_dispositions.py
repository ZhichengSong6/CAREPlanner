"""Trace each 100 ms demand fault through the original shared ROS request callback."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
from decimal import Decimal
import gzip
import json
from pathlib import Path
import re

from c1_hold_timeline import fields
from c2_score_window import TOPIC, HEARTBEAT_NS
from c_intervention_provenance import file_hash


PARENT = TOPIC.rsplit("/", 1)[0]
BOOL_TOPIC = PARENT + "/replan_request"
SENDS = {
    "violated_and_requested",
    "requested_before_deadline",
    "unconfirmed_processing_requested",
    "unconfirmed_deadline_and_requested",
}
PLAN = re.compile(r"\[LocalSparseSCPPlanner\] plan (\d+) started reason=(\S+)")
MARKER = "[REPLAN_REQUEST_DISPOSITION]"
LATCHES = {"replan_exhausted", "repair_failed_candidate_hold"}


class Series:
    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda row: row["ros_ns"])
        self.times = [r["ros_ns"] for r in self.rows]

    def previous(self, t):
        index = bisect_right(self.times, t) - 1
        return self.rows[index] if index >= 0 else None

    def among(self, t, end):
        return self.rows[bisect_left(self.times, t) : bisect_right(self.times, end)]

    def next(self, t):
        index = bisect_left(self.times, t)
        return self.rows[index] if index < len(self.rows) else None


def origins(logs):
    callbacks, starts = [], []
    for path in logs:
        with path.open(errors="replace") as stream:
            for line in stream:
                if "/local_sparse_scp_planner_node " not in line:
                    continue
                if MARKER not in line and "[LocalSparseSCPPlanner] plan " not in line:
                    continue
                number = line.partition(" ")[0]
                if not number.replace(".", "", 1).isdigit():
                    continue
                t = int(Decimal(number) * 1_000_000_000)
                if MARKER in line:
                    callbacks.append(dict(fields(line.partition(MARKER)[2]), ros_ns=t))
                elif PLAN.search(line):
                    match = PLAN.search(line)
                    starts.append(dict(ros_ns=t, plan=int(match[1]), reason=match[2]))
    return callbacks, starts


def correlate(events, snapshots, callbacks, starts, start, end):
    signals = Series(events)
    probe, received, launched = map(Series, (snapshots, callbacks, starts))
    processing = Series([row for row in events if row["processing"] == "True"])
    sends = [
        dict(row, send_rank=rank)
        for rank, row in enumerate(
            (row for row in signals.rows if row["event"] in SENDS), 1
        )
    ]
    result = []
    for index, event in enumerate(sends):
        t = event["ros_ns"]
        if event["event"] != "violated_and_requested" or not start <= t < end:
            continue
        cutoff = min(t + HEARTBEAT_NS, end)
        snap = probe.previous(t)
        recent = snap if snap and t - snap["ros_ns"] <= 50_000_000 else None
        candidates = received.among(t, cutoff)
        cb = candidates[0] if candidates else None
        nxt = launched.next(t)
        busy = processing.next(t)
        result.append(
            dict(
                event=event,
                sender="/care_request_invariant",
                callback_sender_verified=None,
                held_pre_send=recent,
                shared_callbacks_in_following_100ms=candidates,
                first_callback_delay_ms=(cb["ros_ns"] - t) / 1e6 if cb else None,
                first_callback_same_native_pre_send_block=(
                    recent["request_reason"] == cb["reason"] if cb and recent else None
                ),
                first_callback_kept_queued=(cb["requested"] == "1") if cb else None,
                first_callback_had_running_plan=(cb["running"] == "1") if cb else None,
                next_native_plan_start=(nxt if nxt and nxt["ros_ns"] < end else None),
                next_native_plan_delay_ms=(nxt["ros_ns"] - t) / 1e6
                if nxt and nxt["ros_ns"] < end
                else None,
                native_start_within_100ms=bool(nxt and nxt["ros_ns"] <= cutoff),
                next_observed_processing=busy
                if busy and busy["ros_ns"] < end
                else None,
                observed_processing_within_100ms=bool(
                    busy and busy["ros_ns"] <= cutoff
                ),
                next_c2_send=sends[index + 1]
                if index + 1 < len(sends) and sends[index + 1]["ros_ns"] < end
                else None,
                cutoff_ros_ns=cutoff,
            )
        )
    return result


def latch_bounds(ticks, snapshots, callbacks):
    probe, dispositions = Series(snapshots), Series(callbacks)
    counts = Counter()
    for tick in ticks:
        if (
            tick["cause"] != "ready_without_request"
            or tick["near_static_hold"] != "True"
        ):
            continue
        a, b = int(tick["start_ros_ns"]), int(tick["end_ros_ns"])
        counts["original_ready_ns"] += b - a
        sample = probe.previous(int(tick["measurement_ros_ns"]))
        if not sample or sample["request_reason"] not in LATCHES:
            continue
        key = sample["request_reason"]
        counts["bins_with_prior_unchanged_last_disposition_ns"] += b - a
        for cb in dispositions.among(a, b - 1):
            if (
                cb["requested"] == "0"
                and cb["reason"] == key
                and cb["plan_seq"] == sample["plan"]
                and cb["mode_epoch"] == sample["epoch"]
            ):
                counts["bins_containing_direct_refusal_ns"] += b - a
                break
    return dict(
        counts,
        scope="10 ms bins. A native refusal proves its own instant. A latched last request reason without a contemporaneous callback cannot prove the state held throughout the bin. Ready time is retained unchanged in the preregistered score.",
    )


def score(root, directory, tag):
    import rosbag

    rt = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
    bag = next(rt.glob("outputs/*/*live_" + tag + "/run/geometry_observations.bag"))
    logs = sorted(
        (rt / "outputs/cdf_model_ab" / (tag + "_ros_logs")).rglob("rosout.log*")
    )
    c2 = json.loads((directory / "c2" / (tag + ".json")).read_bytes())
    holds = directory / "c1" / tag / "ticks.csv.gz"
    callbacks, starts = origins(logs)
    events, snapshots = [], []
    with rosbag.Bag(str(bag)) as original:
        source_bool = BOOL_TOPIC in original.get_type_and_topic_info().topics
        for name, msg, _ in original.read_messages(
            topics=[TOPIC, PARENT + "/hold_accounting"]
        ):
            row = fields(msg.data)
            row["ros_ns"] = int(row["ros_ns"])
            (events if name == TOPIC else snapshots).append(row)
    with gzip.open(holds, "rt") as inp:
        ready = latch_bounds(csv.DictReader(inp), snapshots, callbacks)
    audited = correlate(events, snapshots, callbacks, starts, *c2["window_ros_ns"])
    if len(audited) != c2["event_counts"]["violated_and_requested"]:
        raise ValueError("C2 source sequence and confirmed faults disagree")
    counts = Counter(
        r["shared_callbacks_in_following_100ms"][0]["reason"]
        if r["shared_callbacks_in_following_100ms"]
        else "no_callback"
        for r in audited
    )
    result = dict(
        tag=tag,
        window_ros_ns=c2["window_ros_ns"],
        faults=len(audited),
        callbacks_by_first_reason=dict(counts),
        callback_channel_source_recorded=source_bool,
        source_rank_scope="C2 send rank within the recorded gate stream. Shared native Bool disposition has no callerid; temporal association never assigns a sender or a plan to C2.",
        starts_within_100ms=sum(r["native_start_within_100ms"] for r in audited),
        processing_within_100ms=sum(
            r["observed_processing_within_100ms"] for r in audited
        ),
        ready_latch_sensitivity=ready,
        records=audited,
        sources={
            "rosout": {str(p): file_hash(p) for p in logs},
            "bag": str(bag),
            "parent_archive": json.loads(
                (directory / "inputs" / (tag + ".json")).read_bytes()
            ),
            "c1_ticks_sha256": file_hash(holds),
        },
    )
    out = directory / "c2_dispositions"
    out.mkdir(exist_ok=True, parents=True)
    (out / (tag + ".json")).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    with (out / (tag + ".csv")).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "source_seq",
                "source_send_rank",
                "ros_ns",
                "latest_native_request_reason",
                "latest_native_plan",
                "shared_callback_count_100ms",
                "first_shared_callback_delay_ms",
                "native_reason",
                "native_queued",
                "native_running",
                "start_100ms",
                "first_native_plan",
                "first_start_delay_ms",
                "processing_100ms",
                "sender_identified",
            )
        )
        for row in audited:
            ev = row["event"]
            snap = row["held_pre_send"] or {}
            cb = (row["shared_callbacks_in_following_100ms"] or [{}])[0]
            writer.writerow(
                (
                    ev["seq"],
                    ev["send_rank"],
                    ev["ros_ns"],
                    snap.get("request_reason"),
                    snap.get("plan"),
                    len(row["shared_callbacks_in_following_100ms"]),
                    row["first_callback_delay_ms"],
                    cb.get("reason"),
                    row["first_callback_kept_queued"],
                    row["first_callback_had_running_plan"],
                    row["native_start_within_100ms"],
                    (row["next_native_plan_start"] or {}).get("plan"),
                    row["next_native_plan_delay_ms"],
                    row["observed_processing_within_100ms"],
                    None,
                )
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    for tag in args.tags:
        print(
            tag,
            score(args.root, args.directory, tag)["callbacks_by_first_reason"],
            flush=True,
        )
