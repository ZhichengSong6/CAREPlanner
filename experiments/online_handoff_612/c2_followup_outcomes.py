"""Join temporally adjacent native starts to their independently identified terminal plans."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from c_intervention_provenance import file_hash
from c_stage_report import read, save


def joined_dispositions(trace, plan_report):
    if trace["tag"] != plan_report["tag"]:
        raise ValueError("Request and plan evidence belong to different runs")
    records = []
    for event in trace["records"]:
        start = event["next_native_plan_start"]
        plan = plan_report["plan_results"].get(str(start["plan"])) if start else None
        terminal = plan.get("class_of_last_terminal") if plan else None
        recv = event["shared_callbacks_in_following_100ms"]
        records.append(
            dict(
                tag=trace["tag"],
                c2_sequence=int(event["event"]["seq"]),
                c2_source_ros_ns=event["event"]["ros_ns"],
                first_shared_callback_ros_ns=recv[0]["ros_ns"] if recv else None,
                callback_count_100ms=len(recv),
                first_callback_ms=event["first_callback_delay_ms"],
                first_shared_reason=recv[0]["reason"] if recv else None,
                first_shared_queued=event["first_callback_kept_queued"],
                first_shared_consistent_with_pre_send_state=event[
                    "first_callback_same_native_pre_send_block"
                ],
                first_plan=start["plan"] if start else None,
                native_plan_start_ros_ns=start["ros_ns"] if start else None,
                first_plan_trigger=start["reason"] if start else None,
                next_start_delay_ms=event["next_native_plan_delay_ms"],
                started_within_100ms=event["native_start_within_100ms"],
                source_confirmed_processing_within_100ms=event[
                    "observed_processing_within_100ms"
                ],
                reached_an_identified_solve=plan is not None,
                solved_ros_ns=plan.get("solved_ros_ns") if plan else None,
                eventual_outcome=terminal
                or (
                    "no_new_plan_in_armed_window"
                    if not start
                    else "native_start_without_matched_solve"
                ),
                raw_stamps=plan.get("raw_stamps", []) if plan else [],
                owns_next_plan=None,
            )
        )
    return records


def report(directory, tags, output):
    all_rows = []
    source = {}
    for tag in tags:
        first = directory / "c2_dispositions" / (tag + ".json")
        second = directory / "c4" / (tag + ".json")
        all_rows.extend(joined_dispositions(read(first), read(second)))
        source[tag] = {
            "request_dispositions": file_hash(first),
            "native_plan_outcomes": file_hash(second),
        }
    fast = [r for r in all_rows if r["started_within_100ms"]]
    times = [
        r["first_callback_ms"] for r in all_rows if r["first_callback_ms"] is not None
    ]
    result = dict(
        faults=len(all_rows),
        sources=source,
        first_callback_ms_percentile={
            str(p): float(np.percentile(times, p)) if times else None
            for p in (0, 50, 90, 99, 100)
        },
        callback_multiplicity_100ms=dict(
            Counter(r["callback_count_100ms"] for r in all_rows)
        ),
        first_callback_known_queued=sum(
            r["first_shared_queued"] is True for r in all_rows
        ),
        first_callback_known_refused=sum(
            r["first_shared_queued"] is False for r in all_rows
        ),
        already_named_pre_send=sum(
            r["first_shared_consistent_with_pre_send_state"] is True for r in all_rows
        ),
        starts_within_100ms=len(fast),
        first_nearby_plan_eventual_outcomes=dict(
            Counter(r["eventual_outcome"] for r in fast)
        ),
        distinct_nearby_plan_ids=len({(r["tag"], r["first_plan"]) for r in fast}),
        rows=all_rows,
        unit="C2 confirmed demand-fault publications. A shared callback or a later plan can appear after multiple publications. The following native plan is identified by its own plan ID, without assigning it to C2. 'Without matched solve' means the recorded native SCP stream does not establish successful completion.",
    )
    output.mkdir(exist_ok=True, parents=True)
    save(output / "result.json", result)
    if all_rows:
        with (output / "requests.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("tags", nargs="+")
    a = cli.parse_args()
    result = report(a.directory, a.tags, a.output)
    print(result["faults"], result["first_nearby_plan_eventual_outcomes"])
