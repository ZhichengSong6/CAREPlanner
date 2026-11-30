"""Measure the two-second liveness condition directly on source ROS timestamps."""

import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

from audit_final_failure_recovery import PLANS, markers, physical_hold, silent_coverage
from compute_fixed_mount_mask import RobotGeometry
from historical_liveness import goals, intersection, recorded_state_runs, subtract, union
from score_round8_gates import closure_spans, command_ready, live_tracker
from slow_motion_attribution import messages, rows


class SimulationInterval:
    def __init__(self, start_ns, end_ns):
        self.start = start_ns / 1e9
        self.duration = (end_ns - start_ns) / 1e9

    def bracket(self, absolute_seconds):
        relative = np.asarray(absolute_seconds, dtype=float) - self.start
        return relative, relative

    def inner(self, start, end):
        return max(0.0, start - self.start), min(self.duration, end - self.start)


def disposition_stamps(runtime, tag, events):
    """Older intent messages lack a ROS time field; recover their original rosout header."""
    missing = {e["wall_ns"] for e in events if "ros_ns" not in e}
    stamps = {e["wall_ns"]: int(e["ros_ns"]) for e in events if "ros_ns" in e}
    if missing:
        dirs = runtime / "outputs/cdf_model_ab" / (tag + "_ros_logs")
        pattern = re.compile(
            rb"^([0-9]+)[.]([0-9]{9}) .*?\[TASK_DISPOSITION\] .*?\bwall_ns=([0-9]+)\b"
        )
        for log in dirs.glob("*/rosout.log*"):
            with log.open("rb") as stream:
                for line in stream:
                    if b"[TASK_DISPOSITION]" not in line:
                        continue
                    match = pattern.search(line)
                    if match and match[3].decode() in missing:
                        stamps[match[3].decode()] = int(match[1]) * 10**9 + int(
                            match[2]
                        )
    return stamps


def named_transitions(runtime, tag):
    """Keep named-state changes on the original robot clock, including before arm."""
    logs = runtime / "outputs/cdf_model_ab" / (tag + "_ros_logs") / "latest"
    transitions = set()
    files = sorted(logs.glob("rosout.log*"))
    kinds = (b"[REPLAN_LADDER]", b"[MONITOR_REFUSAL]", b"[TASK_DISPOSITION]")
    for path in files:
        with path.open("rb") as stream:
            for line in stream:
                if not any(kind in line for kind in kinds):
                    continue
                stamp, _, rest = line.partition(b" ")
                seconds, dot, ns = stamp.partition(b".")
                if not dot or not (seconds.isdigit() and ns.isdigit()):
                    continue
                fields = dict(re.findall(rb"(\w+)=([^\s]+)", rest))
                state = fields.get(b"state", b"")
                if kinds[0] in line and state:
                    active = state != b"task_planning"
                elif kinds[1] in line and fields.get(b"action") == b"start_refused_hold":
                    active = True
                elif kinds[2] in line and fields.get(b"stage") == b"intent":
                    active = state.startswith(b"task_terminal_") or state == b"task_continue_known_space"
                else:
                    continue
                stamp_ns = int(seconds) * 10**9 + int(ns.ljust(9, b"0")[:9])
                transitions.add((stamp_ns, active))
    return sorted(transitions), bool(files)


def readiness_intervals(sim, hardware, tracker, outside, possible_outside, transitions, pending):
    hw, maybe_hw = recorded_state_runs(sim, *zip(*hardware), 0.15, ros_freshness=True)
    idle, maybe_idle = recorded_state_runs(sim, *zip(*tracker), 0.5, ros_freshness=True)
    # A name and a clearing receipt can share the same ROS clock tick. Keep both orders.
    longest_named = closure_spans(sorted(transitions, key=lambda v: (v[0], v[1])), sim)
    shortest_named = closure_spans(sorted(transitions, key=lambda v: (v[0], not v[1])), sim)
    lower = subtract(intersection(intersection(hw, idle), outside), union(longest_named + pending))
    upper = subtract(intersection(intersection(maybe_hw, maybe_idle), possible_outside), shortest_named)
    threshold = lambda spans: [[a, b] for a, b in spans if round((b - a) * 1e9) >= 10**9]
    definite, possible = threshold(lower), threshold(upper)
    return dict(
        confirmed_episodes=len(definite), possible_intervals=len(possible),
        confirmed_spans_sim_s=definite, possible_spans_sim_s=possible,
        verdict="fail" if definite else "unresolved" if possible else "pass",
    )


def readiness(z, runtime, tag, sim, lo, tracker, outside, possible_outside):
    if "run/actuator_watchdog_state.csv" not in z.namelist():
        return dict(verdict="missing_actuator_ready_receipts")
    transitions, logs_present = named_transitions(runtime, tag)
    if not logs_present:
        return dict(verdict="missing_native_state_records")
    hardware = [
        (int(r["field.header.stamp"]) / 1e9, command_ready(r))
        for r in rows(z, "actuator_watchdog_state")
    ]
    if not hardware:
        return dict(verdict="missing_actuator_ready_receipts")
    received = {}
    idle = []
    for _, r in tracker:
        t = int(r["sample_ros_ns"])
        has_owner = live_tracker(r)
        idle.append((t / 1e9, not has_owner))
        if has_owner:
            owner = int(r["execution_stamp_ns"])
            received[owner] = min(t, received.get(owner, t))
    names = [((t - lo) / 1e9, active) for t, active in transitions]
    pending = []
    for published, r in messages(z, "verification_outcome"):
        if r.get("committed") != "1":
            continue
        owner = int(r.get("execution_stamp_ns") or 0)
        # The freshly stamped signature can precede publication of the summary. While
        # it could be in transit, absence of a signed successor cannot be proven.
        stamp = min(published, owner) if owner > 0 else published
        names.append(((published - lo) / 1e9, False))
        ack = received.get(owner)
        if ack is None:
            ack = min((t for newer, t in received.items() if newer > owner and t >= stamp), default=None)
        pending.append(((stamp - lo) / 1e9, sim.duration if ack is None else (max(published, ack) - lo) / 1e9))
    return readiness_intervals(sim, hardware, idle, outside, possible_outside, names, pending)


def simulation_liveness(root, folder, native, clock):
    tag = folder.name
    trial = root / ".runtime_tmp" / tag
    runtime = trial / "baseline/fixed/runtime"
    (archive,) = runtime.glob("*live_" + tag + ".zip")
    bounds = json.loads((trial / "baseline/runs" / (tag + ".json")).read_bytes())[
        "result"
    ]["benchmark_window"]
    model = runtime / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    lo = clock["arm_clock_ns"]
    hi = lo + 60_000_000_000
    sim = SimulationInterval(lo, hi)
    sys.path.insert(
        0,
        str(
            root
            / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
        ),
    )
    with ZipFile(archive) as z:
        logged = markers(runtime, tag, z, bounds)
        started = {int(i["ros_ns"]) for i in native["actual_starts"]}
        started.update(
            int(e["ros_ns"]) for e in logged if e["event"] == "F1_PLAN_STARTED"
        )
        if native["actual_start_source"] == "legacy_solver_start":
            started.update(
                round(float(t) * 1e9)
                for _, t, _, _ in PLANS.findall(z.read("logs/controlled.log"))
            )
            started.update(
                t
                for t, r in messages(z, "local_planner_summary")
                if r.get("event") == "plan_started"
            )
        tracker_rows = list(messages(z, "tracker_summary"))
        tracker = [
            (
                int(row["sample_ros_ns"]) / 1e9,
                physical_hold(row["execution_state"], row["source"]),
            )
            for _, row in tracker_rows
        ]
        if not tracker:
            raise ValueError("No physical tracker source")
        confirmed_hold, possible_hold = recorded_state_runs(
            sim, *zip(*tracker), 0.5, ros_freshness=True
        )
        outside, possible_out, goal = goals(
            z, RobotGeometry(model), dict(start_ros_s=lo / 1e9, end_ros_s=hi / 1e9), sim
        )
        z3 = readiness(z, runtime, tag, sim, lo, tracker_rows, outside, possible_out)
    terminal = []
    samples = [e for e in logged if e["event"] == "F1_LIVENESS"]
    intents = [
        e
        for e in logged
        if e["event"] == "TASK_DISPOSITION" and e.get("stage") == "intent"
    ]
    stamps = disposition_stamps(runtime, tag, intents)
    missing = []
    for e in intents:
        if e["wall_ns"] not in stamps:
            missing.append(e["wall_ns"])
            continue
        t = (stamps[e["wall_ns"]] - lo) / 1e9
        if e["state"].startswith("task_terminal_"):
            terminal.append([t, sim.duration])
        elif terminal:
            terminal[-1][1] = min(terminal[-1][1], t)
    for a, b in zip(samples, samples[1:]):
        begin, end = [(int(e["ros_ns"]) - lo) / 1e9 for e in (a, b)]
        if a.get("terminal") == b.get("terminal") == "1" and 0 <= end - begin <= 0.65:
            terminal.append([begin, end])
    definite, possible = silent_coverage(
        sim,
        [(t - lo) / 1e9 for t in started],
        terminal if not missing else [],
        intersection(confirmed_hold, outside),
        intersection(possible_hold, possible_out),
    )
    if missing:
        definite = []
    return dict(
        Z3_robot_clock=z3,
        interval_ns=[lo, hi],
        confirmed_sim_s=sum(b - a for a, b in definite),
        possible_sim_s=sum(b - a for a, b in possible),
        confirmed_spans_sim_s=definite,
        possible_spans_sim_s=possible,
        goal_samples=goal,
        source=native["actual_start_source"],
        missing_terminal_clock_identities=missing,
        native_alarm_samples=sum(
            s.get("silent") == "1" for s in samples if lo <= int(s["ros_ns"]) <= hi
        ),
        interpretation="Measured hold outside target, more than two robot seconds since an actual solve start, "
        "excluding a named terminal. Positive lower bounds use consecutive fresh tracker and pose samples.",
    )
