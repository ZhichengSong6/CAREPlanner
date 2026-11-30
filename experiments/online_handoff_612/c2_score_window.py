"""Check the 100 ms demand invariant on the simulator clock of one armed window."""

import argparse
from bisect import bisect_right
import json
from pathlib import Path
from zipfile import ZipFile

from audit_mount_envelope import open_bag
from c1_hold_timeline import armed_bounds, fields, read

TOPIC = "/care_planner/local_planner/request_invariant"
HEARTBEAT_NS = 100_000_000
TICK_NS = 10_000_000


def score_records(records, start, end, c1):
    if end <= start:
        raise ValueError("armed ROS clock boundaries are reversed")
    records = sorted(records, key=lambda r: (int(r["ros_ns"]), int(r["seq"])))
    times = [int(r["ros_ns"]) for r in records]
    # Include the gate state effective at the left edge and the next publication
    # for sequence continuity. A later state never backfills an earlier condition.
    i = bisect_right(times, start)
    j = bisect_right(times, end)
    block = records[max(0, i - 1) : min(len(records), j + 1)]
    inside = [r for r in block if start <= int(r["ros_ns"]) <= end]
    counts = {
        name: sum(r["event"] == name for r in inside)
        for name in (
            "violated_and_requested",
            "unconfirmed_deadline_and_requested",
            "requested_before_deadline",
            "unconfirmed_processing_requested",
        )
    }
    seq_gaps = sum(int(b["seq"]) != int(a["seq"]) + 1 for a, b in zip(block, block[1:]))
    uncovered = 0
    eligibility_unknown = 0
    unverified_deadline_state_ns = 0
    longest_unknown = unknown_run = eligible = 0
    possible_idle_run = 0
    contains_gap = False
    longest_ambiguous_deadline = 0
    # The deadline is 100 ms on the native clock. A midpoint grid can round a
    # 99.4 ms gap up to 100 ms or hide a 100.4 ms gap. Integrate the actual
    # state transitions and the time at which each recorded gate becomes stale.
    max_age = HEARTBEAT_NS + 2 * TICK_NS
    cuts = {start, end}
    for row in block:
        stamp = int(row["ros_ns"])
        for t in (stamp, stamp + max_age):
            if start < t < end:
                cuts.add(t)
    edges = sorted(cuts)
    for t, right in zip(edges, edges[1:]):
        width = right - t
        ix = bisect_right(times, t) - 1
        record = records[ix] if ix >= 0 and t - times[ix] < max_age else None
        if record is None:
            uncovered += width
        if record and record["eligible"] == "True":
            eligible += width
        unknown = (
            record is None
            or record["eligible"] == "None"
            or (record["eligible"] == "True" and record["processing"] == "None")
        )
        # A real pending or running request fulfills the deadline even while
        # actuator eligibility is unresolved. Only a gap permitting both demand
        # and absence of processing can obscure an invariant violation.
        could_be_idle = record is None or (
            record["eligible"] != "False" and record["processing"] != "True"
        )
        if could_be_idle:
            possible_idle_run += width
            if unknown:
                unverified_deadline_state_ns += width
                contains_gap = True
            if contains_gap:
                longest_ambiguous_deadline = max(
                    longest_ambiguous_deadline, possible_idle_run
                )
        else:
            possible_idle_run = 0
            contains_gap = False
        if unknown:
            eligibility_unknown += width
            unknown_run += width
            longest_unknown = max(longest_unknown, unknown_run)
        else:
            unknown_run = 0
    counter_mismatch = []
    for a, b in zip(block, block[1:]):
        for key, event in (
            ("violations", "violated_and_requested"),
            ("unconfirmed_deadlines", "unconfirmed_deadline_and_requested"),
        ):
            if int(b[key]) - int(a[key]) != int(b["event"] == event):
                counter_mismatch.append(
                    {"from_seq": a["seq"], "to_seq": b["seq"], "counter": key}
                )
    idle = c1.get("q2_ready_without_request_s") if c1 else None
    failed = counts["violated_and_requested"] or (idle is not None and idle > 1.0)
    undecidable = (
        not inside
        or seq_gaps
        or counter_mismatch
        or longest_ambiguous_deadline >= HEARTBEAT_NS
        or counts["unconfirmed_deadline_and_requested"]
        or idle is None
        or not c1.get("q1_pass")
        or not eligible
    )
    return dict(
        topic=TOPIC,
        window_ros_ns=[start, end],
        interval_clock="Exact native gate transitions and heartbeat expiry, clipped to the armed ROS interval.",
        events_in_window=len(inside),
        eligible_sim_s=eligible / 1e9,
        no_fresh_record_sim_s=uncovered / 1e9,
        uncertain_condition_sim_s=eligibility_unknown / 1e9,
        uncertain_condition_permitting_idle_sim_s=unverified_deadline_state_ns / 1e9,
        longest_uncertain_condition_sim_s=longest_unknown / 1e9,
        longest_potential_idle_run_touching_uncertainty_sim_s=longest_ambiguous_deadline
        / 1e9,
        sequence_gaps=seq_gaps,
        counter_mismatch=counter_mismatch,
        event_counts=counts,
        ready_without_request_sim_s=idle,
        q2_pass=False if failed else None if undecidable else True,
    )


def score(root, stage, out, c1out, tag):
    case = stage / "window_inputs" / tag
    if not case.exists():
        case = root / ".runtime_tmp" / tag
    rt = case / "baseline/fixed/runtime"
    rec = read(case / "baseline/runs" / (tag + ".json"))
    window = armed_bounds(stage, tag, rec)
    saved = c1out / tag / "summary.json"
    bags = list(rt.glob("outputs/*/*live_" + tag + "/run/geometry_observations.bag"))
    if bags:
        import rosbag

        bag = rosbag.Bag(str(bags[0]))
    else:
        (arc,) = rt.glob("*live_" + tag + ".zip")
        with ZipFile(arc) as z:
            bag = open_bag(z.read("run/geometry_observations.bag"))
    with bag:
        entries = [fields(msg.data) for _, msg, _ in bag.read_messages(topics=[TOPIC])]
    result = score_records(
        entries,
        int(window["start_ros_ns"]),
        int(window["end_ros_ns"]),
        read(saved) if saved.exists() else {},
    )
    result.update(tag=tag, stage=stage.name)
    out.mkdir(exist_ok=True, parents=True)
    (out / (tag + ".json")).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("workspace", "stage", "output", "c1"):
        p.add_argument("--" + flag, required=True, type=Path)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    for tag in a.tags:
        print(
            tag, score(a.workspace, a.stage, a.output, a.c1, tag)["q2_pass"], flush=True
        )
