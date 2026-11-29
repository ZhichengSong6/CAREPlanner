#!/usr/bin/env python3
"""Choose paired case014 windows by pre-goal actuator evidence and keep task-time latches."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from run_baseline import verify_calibration_controller

STATE = "/care_arm/arm_group_velocity_controller/state"


def native_frame(row):
    return dict(
        ros_ns=int(row["field.header.stamp"]),
        mode=int(row["field.mode"]),
        clock_fault=bool(int(row["field.clock_fault"])),
        command_ns=int(row["field.command_stamp"]),
        fault_ns=int(row["field.fault_stamp"]),
        stopped_ns=int(row["field.stopped_stamp"]),
        rearm_successes=int(row["field.rearm_successes"]),
        applied_peak=max(
            abs(float(row["field.applied_velocity" + str(j)])) for j in range(7)
        ),
        measured_peak=max(
            abs(float(row["field.measured_velocity" + str(j)])) for j in range(7)
        ),
    )


def decision(start, before, after, pregoal_receipt):
    # The native fault time orders a stop even when the 100 Hz status topic
    # has no sample on the exact goal timestamp.
    if after and after["mode"] in (2, 3) and 0 < after["fault_ns"] < start:
        if (
            before
            and before["mode"] in (2, 3)
            and before["fault_ns"] == after["fault_ns"]
            and before["rearm_successes"] == after["rearm_successes"]
        ):
            return "excluded_pre_goal_native_latch"
    if pregoal_receipt:
        return "included_true_actuator_start"
    return "unverified_actuator_at_start"


def summarize(root, tag):
    local = root / ".runtime_tmp" / tag
    path = local / "baseline/runs" / (tag + ".json")
    row = json.loads(path.read_bytes())
    archive = next(
        (local / "baseline/fixed/runtime").glob("CAREPlanner_C5_RESULT_*.zip"), None
    )
    result = row.get("result", {})
    runtime_outputs = local / "baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime"
    goal_path = next(runtime_outputs.glob("*/run/goal_stop_status.json"), None)
    goal = json.loads(goal_path.read_bytes()) if goal_path else {}
    # A failing supervisor can omit result after a real, already armed task.
    w = result.get("benchmark_window") or goal.get("benchmark_window", {})
    record = dict(
        tag=tag,
        scene=row.get("configuration"),
        trial_receipt=str(path),
        trial_receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        archive=str(archive) if archive else None,
        archive_sha256=result.get("archive_sha256"),
        status=row["status"],
        goal_stop_source=str(goal_path) if goal_path else None,
        registered_wall_start_s=w.get("start_wall_unix_s"),
        registered_wall_end_s=w.get("end_wall_unix_s"),
        task_start_ros_ns=w.get("start_ros_ns"),
        task_end_ros_ns=w.get("end_ros_ns"),
        armed=bool(w.get("valid")),
    )
    if not w.get("valid"):
        return dict(
            record,
            admission="excluded_benchmark_not_armed"
            if (
                not w.get("start_ros_ns")
                and goal.get("startup_error", "").startswith("benchmark_not_armed:")
            )
            else "no_verifiable_task_window",
            source_error=goal.get("startup_error") or row.get("error"),
        )
    ready = w.get("actuator_readiness", {})
    record.update(
        native_pre_goal_application=ready.get("controller_application"),
        actual_receiver_topics=[a["topic"] for a in ready.get("receiver_counts", [])],
    )
    try:
        verify_calibration_controller({"result": {"benchmark_window": w}})
        matched = True
    except (KeyError, ValueError):
        matched = False
    path = next(
        (local / "baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime").glob(
            "*/run/actuator_watchdog_state.csv"
        ),
        None,
    )
    if not path:
        kind = (
            "excluded_controller_used_unstamped_command"
            if "/care_arm/arm_group_velocity_controller/command"
            in record["actual_receiver_topics"]
            else "unverified_missing_native_state"
        )
        return dict(record, admission=kind, native_topic=STATE)
    with path.open() as f:
        rows = [native_frame(v) for v in csv.DictReader(f)]
    lo = w["start_ros_ns"]
    hi = w.get("end_ros_ns") or (rows[-1]["ros_ns"] if rows else lo)
    before = next((v for v in reversed(rows) if v["ros_ns"] <= lo), None)
    task = [v for v in rows if lo <= v["ros_ns"] <= hi]
    first = task[0] if task else None
    outcome = decision(lo, before, first, matched)
    faults = sorted(
        {x["fault_ns"] for x in task if lo <= x["fault_ns"] <= hi and x["fault_ns"] > 0}
    )
    return dict(
        record,
        admission=outcome,
        native_topic=STATE,
        native_source=str(path),
        native_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        preceding_or_exact_physical_frame=before,
        first_in_window_physical_frame=first,
        physical_mode_counts_in_window=dict(Counter(str(v["mode"]) for v in task)),
        task_fault_ros_ns=faults,
        native_samples_in_window=len(task),
        task_max_applied_rad_s=max((v["applied_peak"] for v in task), default=None),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    rows = [summarize(args.workspace.resolve(), tag) for tag in args.tags]
    rows.sort(key=lambda row: row["registered_wall_start_s"] or 0.0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".writing")
    tmp.write_text(
        json.dumps(
            dict(
                windows=rows,
                admission_counts=dict(Counter(x["admission"] for x in rows)),
            ),
            indent=2,
        )
        + "\n"
    )
    tmp.replace(args.output)
    for row in rows:
        print(row["tag"], row["admission"], row.get("task_fault_ros_ns"), flush=True)
