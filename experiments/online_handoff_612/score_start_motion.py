"""Join signed trajectories, tracker acceptance, physical actuator commands and first safety stops."""

import argparse
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from slow_motion_attribution import archive_case, read, rows
from slow_motion_solves import trajectories
from score_tracking_stops import joined_stop_events

ACCEPTED_OWNER = r"accepted committed trajectory seq=\d+ execution_stamp_ns=(\d+)\s+duration="
ACCEPT = re.compile(r",\s*([0-9.]+)\]:[^\r\n]*?" + ACCEPTED_OWNER)
REFUSAL = re.compile(r"\[EXECUTION_START_REFUSED\]\s+([^\r\n]+)")
COMMAND_EPS = 1e-6


def applied_samples(records, clock, value_prefix):
    samples = {}
    for item in records:
        t = int(item[clock])
        values = tuple(float(item[value_prefix + str(j)]) for j in range(7))
        if not all(np.isfinite(values)):
            raise ValueError("Invalid actuator command sample")
        if clock == 'field.header.stamp' and t in samples and samples[t] != values:
            raise ValueError("Conflicting Gazebo applied commands for one native timestamp")
        # A recorder can receive two messages at one ROS timestamp. Retain
        # their combined nonzero witness without inventing an order.
        if t in samples and clock != 'field.header.stamp':
            samples[t] = tuple(max(abs(a), abs(b)) for a, b in zip(samples[t], values))
        else:
            samples[t] = values
    times = sorted(samples)
    if not times:
        raise ValueError("Missing physical actuator command stream")
    return np.asarray(times), np.asarray([max(map(abs, samples[t])) for t in times])


def command_owners(signed, accepted, commands, lo, hi):
    """Each owner has disjoint time up to replacement or its signed endpoint."""
    t, v = commands
    accepted = sorted((at, owner) for owner, at in accepted.items() if at <= hi)
    output = []
    for i, (start, owner) in enumerate(accepted):
        if owner not in signed:
            raise ValueError("No signed trajectory for tracker owner " + str(owner))
        path = signed[owner]
        duration = int(path[-1, -1])
        end = min(hi, start + duration, accepted[i + 1][0] if i + 1 < len(accepted) else hi)
        left = max(lo, start)
        if left >= end:
            continue
        use = (t >= left) & (t < end)
        samples = t[use]
        gap = np.diff(np.r_[left, samples, end])
        covered = len(samples) > 0 and gap.max() <= 50000000
        motion = np.any(np.abs(path[:, :7] - path[0, :7]) > 1e-6) or np.any(np.abs(path[:, 7:14]) > COMMAND_EPS)
        moved = samples[v[use] > COMMAND_EPS]
        output.append(dict(execution_stamp_ns=owner, received_ns=start, observed_begin_ns=left,
                           observed_end_ns=end, motion_reference=bool(motion), sample_count=len(samples),
                           max_sample_gap_ms=float(gap.max()/1e6), complete=bool(covered),
                           span_ros_s=(end-left)*1e-9, first_nonzero_command_ns=int(moved[0]) if len(moved) else None,
                           signed_to_first_nonzero_s=(int(moved[0])-owner)*1e-9 if len(moved) else None,
                           all_commands_zero=(False if len(moved) else True if covered else None)))
    return output


def score(root, tag, out, interval_ns=None):
    case, archive, observation = archive_case(root, tag)
    r = read(case / "baseline/runs" / (tag + ".json"))
    win = r["result"]["benchmark_window"]
    lo, hi = interval_ns or (win["start_ros_ns"], win["end_ros_ns"])
    if not win["valid"] or sha(archive) != r["result"]["archive_sha256"]:
        raise ValueError("Unqualified input")
    stop_logs, native_owners, refusal_logs = [], {}, []
    owner_re = re.compile(ACCEPTED_OWNER)
    for file in (observation.parent / (tag + "_ros_logs")).glob("*/rosout.log*"):
        if file.parent.name == "latest" or not file.is_file():
            continue
        with file.open(errors="replace") as stream:
            for line in stream:
                if "[TRACKING_STOP_SWEEP]" in line:
                    stop_logs.append(line)
                if "[EXECUTION_START_REFUSED]" in line:
                    refusal_logs.append(line)
                m = owner_re.search(line)
                if m and "/trajectory_execution_manager_node " in line:
                    native_owners[int(m[1])] = round(float(line.partition(" ")[0])*1e9)
    with ZipFile(archive) as z:
        log = z.read("logs/low_level_tracker.log").decode(errors="replace")
        accepted = {int(owner):round(float(t)*1e9) for t, owner in ACCEPT.findall(log)}
        accepted.update(native_owners)
        signed = trajectories(z, "committed_trajectory")
        recorded = applied_samples(rows(z, 'actuator_command'), '%time', 'field.data')
        native = r.get('actual_environment', {}).get('CARE_CALIBRATION_CONTROLLER') == 'true'
        commands = (applied_samples(rows(z, 'actuator_watchdog_state'), 'field.header.stamp',
                                    'field.applied_velocity') if native else recorded)
    records = command_owners(signed, accepted, commands, lo, hi)
    original = command_owners(signed, accepted, recorded, lo, hi) if native else records
    if native:
        for owner, old in zip(records, original):
            if owner['execution_stamp_ns'] != old['execution_stamp_ns']:
                raise ValueError('Physical and recorder command owners differ')
            owner['recorder_time_all_commands_zero'] = old['all_commands_zero']
            owner['recorder_time_sample_count'] = old['sample_count']
            owner['recorder_time_max_sample_gap_ms'] = old['max_sample_gap_ms']
    decisions = {}
    for msg in REFUSAL.findall(log + "\n" + "".join(refusal_logs)):
        fields = dict(word.split("=", 1) for word in msg.split() if "=" in word)
        decisions[fields["execution_stamp_ns"]] = fields
    in_window = [d for d in decisions.values() if lo <= int(d["decision_ns"]) <= hi]
    # Count the same between-release span used for the historical 43-owner
    # deadlock. Contrast it with exposure under still-valid signed references.
    stops = joined_stop_events(log, "".join(stop_logs))
    blocked_at = {int(d["execution_stamp_ns"]): int(d["decision_ns"]) for d in in_window}
    for e in stops:
        if (e.get("native_stop_t_s") == 0 and len(e.get("used_dq", [])) == 7
                and max(map(abs, e["used_dq"])) <= COMMAND_EPS and lo <= e["stamp_ns"] <= hi):
            blocked_at[e["execution_stamp_ns"]] = e.get("decision_ros_ns", e["stamp_ns"])
    t, v = commands
    groups, current = [], []
    for row in records:
        stamp = blocked_at.get(row["execution_stamp_ns"])
        if stamp is None or row["all_commands_zero"] is not True or not row["motion_reference"]:
            if current:
                groups.append(current)
            current = []
            continue
        between = v[(t >= current[-1]) & (t <= stamp)] if current else []
        if current and (not len(between) or np.max(between) > COMMAND_EPS):
            groups.append(current)
            current = []
        current.append(stamp)
    if current:
        groups.append(current)
    missing = sorted(stamp for stamp in signed if lo <= stamp < hi and stamp not in accepted)
    measure = dict(
        tag=tag, archive_sha256=r["result"]["archive_sha256"], interval_ros_ns=[lo,hi], command_threshold_rad_s=COMMAND_EPS,
        source=("Native Gazebo CommandStatus.header.stamp / applied_velocity from the calibrated "
                "controller. Per-owner counts from the applied-command recorder clock are retained."
                if native else "Active command stream at the ROS recorder timestamp."),
        actuator_clock='physical_command_status_header' if native else 'recorder_ros_time',
        recorder_time_signed_moving_zero_ros_s=sum(row['span_ros_s'] for row in original
            if row['motion_reference'] and row['all_commands_zero'] is True),
        recorder_time_missing_ros_s=sum(row['span_ros_s'] for row in original
            if row['all_commands_zero'] is None),
        signed_in_window=sum(lo <= stamp < hi for stamp in signed),
        tracker_accepted_in_window=sum(lo <= at < hi for at in accepted.values()),
        signed_without_acceptance=missing, explicit_start_refusals=in_window,
        refused_owners=len({r["execution_stamp_ns"] for r in in_window}),
        repeated_refusal_zero_ros_s=sum((g[-1]-g[0])*1e-9 for g in groups),
        repeated_refusal_intervals=[dict(owners=len(g), first_ns=g[0], last_ns=g[-1]) for g in groups],
        signed_moving_zero_ros_s=sum(a["span_ros_s"] for a in records if a["motion_reference"] and a["all_commands_zero"] is True),
        signed_including_stationary_zero_ros_s=sum(a["span_ros_s"] for a in records if a["all_commands_zero"] is True),
        time_without_actuator_coverage_ros_s=sum(a["span_ros_s"] for a in records if a["all_commands_zero"] is None),
        owners=records)
    save_json(out / (tag + "_start_motion.json"), measure)
    return measure


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    for tag in a.tags:
        r = score(a.workspace, tag, a.output)
        print(tag, r["signed_in_window"], r["signed_moving_zero_ros_s"],
              r["time_without_actuator_coverage_ros_s"], flush=True)
