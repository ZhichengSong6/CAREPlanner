"""Measure the two-second liveness condition directly on source ROS timestamps."""

import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

from audit_final_failure_recovery import PLANS, markers, physical_hold, silent_coverage
from compute_fixed_mount_mask import RobotGeometry
from historical_liveness import goals, intersection, recorded_state_runs
from slow_motion_attribution import messages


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
        tracker = [
            (
                int(row["sample_ros_ns"]) / 1e9,
                physical_hold(row["execution_state"], row["source"]),
            )
            for _, row in messages(z, "tracker_summary")
        ]
        if not tracker:
            raise ValueError("No physical tracker source")
        confirmed_hold, possible_hold = recorded_state_runs(
            sim, *zip(*tracker), 0.5, ros_freshness=True
        )
        outside, possible_out, goal = goals(
            z, RobotGeometry(model), dict(start_ros_s=lo / 1e9, end_ros_s=hi / 1e9), sim
        )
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
