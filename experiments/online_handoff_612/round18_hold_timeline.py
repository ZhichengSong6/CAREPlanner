"""Attribute each 10 ms simulation bin of measured near-static tracker hold to one native owner."""

import argparse
from bisect import bisect_right
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from c1_install_probe import TOPIC
from slow_motion_attribution import messages, rows

STEP = 10_000_000
FRESH = 50_000_000
GROUPS = (
    "monitor_braking",
    "tracker_receipt",
    "map_snapshot",
    "gcdf_review",
    "vbc_review",
    "same_shape",
    "named_state",
    "solving",
    "ready_without_request",
    "other",
)


def fields(text):
    return dict(v.split("=", 1) for v in text.split() if "=" in v)


def read(path):
    return json.loads(path.read_bytes())


def armed_bounds(stage, tag, receipt):
    """Prefer the registered simulation clock window, including a partially observed diagnostic attempt."""
    measured = receipt["result"]["benchmark_window"]
    timing = stage / "timing" / tag / "task_clock.json"
    if not timing.is_file():
        return measured
    record = read(timing)
    duration_ns = round(float(record["target_sim_duration_s"]) * 1e9)
    if record.get("clock_domain") != "sim" or duration_ns not in (20_000_000_000,60_000_000_000,120_000_000_000):
        raise ValueError("window does not have its registered20/60/120 s simulation clock")
    start = int(record["arm_clock_ns"])
    end = start + duration_ns
    if int(record.get("cutoff_ros_ns", end)) != end:
        raise ValueError(
            "Recorded exact cutoff disagrees with the registered ROS duration"
        )
    return dict(measured, start_ros_ns=start, end_ros_ns=end)


def load_messages(z, topic):
    return list(messages(z, topic)) if "run/" + topic + ".csv" in z.namelist() else []


class Stream:
    def __init__(self, pairs):
        # Prefer the last physically published datum for equal source timestamps.
        data = dict((int(t), v) for t, v in pairs if int(t) > 0)
        self.times = sorted(data)
        self.values = [data[k] for k in self.times]

    def at(self, t, age=FRESH):
        j = bisect_right(self.times, t) - 1
        return None if j < 0 or t - self.times[j] > age else self.values[j]


def review_intervals(stages, end):
    open_stage = {}
    result = []
    for t, r in sorted(stages, key=lambda x: x[0]):
        key = tuple(r.get(x) for x in ("session", "sequence", "raw_candidate_stamp_ns"))
        s = r.get("admission_stage")
        if not s or not all(key):
            continue
        if key in open_stage:
            a, state = open_stage.pop(key)
            if t > a:
                result.append((a, t, state, "/".join(key)))
        if s in ("offered", "received", "gcdf", "vbc"):
            open_stage[key] = (t, s)
    # A missing terminal stamp is not evidence of indefinitely continuing review.
    return sorted(result)


def native_evidence(z, runtime, tag, historical):
    name = "run/c1_hold_accounting.csv"
    if name in z.namelist():
        return list(messages(z, "c1_hold_accounting")), "native_CSV"
    if historical:
        return [], "no_probe_historical"
    from audit_mount_envelope import open_bag

    matches = list(
        runtime.glob("outputs/*/*live_" + tag + "/run/geometry_observations.bag")
    )
    path = (
        matches[0]
        if matches
        else runtime
        / "outputs/cdf_model_ab"
        / (tag + "_live")
        / "geometry_observations.bag"
    )
    member = "run/geometry_observations.bag"
    if path.is_file():
        import rosbag

        bag = rosbag.Bag(str(path))
    elif member in z.namelist():
        bag = open_bag(z.read(member))
    else:
        return [], "bag_missing"
    with bag:
        return [
            (m.get("ros_ns", str(at.to_nsec())), m)
            for _, msg, at in bag.read_messages(topics=[TOPIC])
            for m in [fields(msg.data)]
        ], "native_BAG"


def resolve(probe, tracker, actuator, review, signed, sched, fallback=None):
    # Source priority follows execution precedence. A safety stop owns the stop
    # while commanded. A previously stopped tracker sitting at its hold point
    # can resume after a new signed segment; attribute simultaneous active work then.
    mode = (actuator or {}).get("field.mode")
    if mode in ("2", "3") or tracker.get("execution_state") == "STOPPING":
        return (
            "monitor_braking",
            "controller_mode_" + str(mode)
            if mode in ("2", "3")
            else "tracker_STOPPING",
            True,
        )
    if signed:
        return "tracker_receipt", "safe_commit_to_native_tracker/" + signed, True
    if sched and sched.get("preflight_waiting") == "1":
        name = sched.get("preflight_reason", "")
        if "snapshot" in name or "map_" in name:
            return "map_snapshot", "preflight/" + name, True
        if name not in ("", "none"):
            return "named_state", "preflight/" + name, True
    for a, b, s, identity in review:
        if s in ("gcdf", "vbc"):
            return ("gcdf_review" if s == "gcdf" else "vbc_review"), identity, True
    h = probe or {}
    reason = h.get("native_block", "none")
    if h.get("monitor_paused") == "1":
        reason = h.get("monitor_reason") or "monitor_paused"
    if reason not in ("none", ""):
        if "duplicate" in reason or "same_shape" in reason:
            return "same_shape", reason, True
        if "snapshot" in reason or "map_stale" in reason:
            return "map_snapshot", reason, True
        if reason == "running_plan":
            return "solving", "native_plan_" + h.get("plan", "unknown"), True
        return "named_state", reason, True
    if h.get("terminal") not in (None, "", "none"):
        return "named_state", "terminal/" + h["terminal"], True
    if h.get("running") == "1":
        # A latched no-progress condition affects future starts. A plan already
        # running can still produce this handoff in the absence of a recorded block.
        return (
            "solving",
            ("local_cdf/" if h.get("await_local_cdf") == "1" else "local_plan/")
            + h.get("plan", "?"),
            True,
        )
    for flag in (
        "fixed_state_hold",
        "ground_wait",
        "ground_resource",
        "replace",
        "replace_trigger",
        "state_retry",
        "execution_block",
        "vbc_no_progress",
        "repair_no_progress",
        "frontier",
        "vbc_hold",
        "gcdf_hold",
    ):
        if (
            flag in ("vbc_no_progress", "repair_no_progress", "frontier")
            and h.get("repair") != "1"
        ):
            continue
        if flag == "frontier" and h.get("probe") == "1":
            continue
        if h.get(flag) == "1":
            return "named_state", flag, True
    if review:
        return (
            "other",
            "candidate_in_admission/" + review[0][2] + "/" + review[0][3],
            True,
        )
    if h.get("requested") == "1":
        return (
            "other",
            "accepted_request_queued/" + h.get("request_reason", "unspecified"),
            True,
        )
    if h.get("running") == h.get("requested") == "0":
        if h.get("joint_ready") == "0" or h.get("reference_ready") == "0":
            return (
                "named_state",
                "missing_"
                + ("joint" if h.get("joint_ready") == "0" else "active_reference"),
                True,
            )
        if h.get("joint_ready") == h.get("reference_ready") == "1":
            return (
                "ready_without_request",
                "native_ready_no_queued_or_running_plan",
                True,
            )
    if fallback:
        state, why = fallback
        if state in ("running", "queued"):
            return ("solving" if state == "running" else "other"), why, True
    return "other", "missing_native_planner_snapshot_and_no_time_bound_activity", False


def acceptance_intervals(decisions, tracker, end):
    acceptance = {}
    for t, r in tracker:
        owner = r.get("execution_stamp_ns", "0")
        if owner != "0":
            acceptance.setdefault(owner, t)
    issued = sorted(
        (t, r["execution_stamp_ns"])
        for t, r in decisions
        if r.get("result") == "safe"
        and r.get("committed") == "1"
        and r.get("execution_stamp_ns", "0") != "0"
    )
    out = []
    for i, (t, owner) in enumerate(issued):
        # A terminal safety verdict alone does not prove that an unsighted tracker owner is
        # still waiting (the controller can refuse it). Only positively paired acceptance is
        # attributed to this category; unsupported intervals remain identifiable in diagnostics.
        observed = acceptance.get(owner)
        if observed is not None and observed > t:
            next_signed = issued[i + 1][0] if i + 1 < len(issued) else end
            stop = min(observed, next_signed, end)
            if stop > t:
                out.append((t, stop, owner))
    return out


def historical_solves(events):
    result = []
    active = {}
    for t, r in events:
        event = r.get("event", "")
        plan = r.get("plan_seq")
        if not plan:
            continue
        if event == "plan_started":
            active[plan] = t
        elif plan in active and (
            event.endswith("candidate_published")
            or event in ("candidate_withheld", "scp_solved")
        ):
            result.append(
                (
                    active.pop(plan),
                    t,
                    "running",
                    "historical_plan_start_to_" + event + "/" + plan,
                )
            )
    return result


def windows(rows):
    k = 0
    while k < len(rows):
        j = k + 1
        while (
            j < len(rows)
            and rows[j]["cause"] == rows[k]["cause"]
            and rows[j]["reason"] == rows[k]["reason"]
        ):
            j += 1
        yield rows[k], rows[j - 1], j - k
        k = j


def process(z, window, probe_rows, source):
    begin = int(window["start_ros_ns"])
    end = int(window["end_ros_ns"])
    if begin <= 0 or end <= begin:
        raise ValueError("No armed simulation bounds")
    tr = [
        (int(r.get("sample_ros_ns") or t), r)
        for t, r in load_messages(z, "tracker_summary")
    ]
    tracker = Stream(tr)
    native = Stream((int(r.get("ros_ns") or t), r) for t, r in probe_rows)
    act = (
        Stream(
            (int(r["field.header.stamp"]), r)
            for r in rows(z, "actuator_watchdog_state")
        )
        if "run/actuator_watchdog_state.csv" in z.namelist()
        else Stream([])
    )
    sched = Stream(load_messages(z, "commit_summary"))
    review = review_intervals(load_messages(z, "candidate_admission_status"), end)
    commits = acceptance_intervals(load_messages(z, "verification_outcome"), tr, end)
    local = historical_solves(load_messages(z, "local_planner_summary"))
    data = {}
    for r in rows(z, "joint_states"):
        ns = int(r["field.header.stamp"])
        v = np.array([float(r["field.velocity%d" % j]) for j in range(7)])
        names = [r.get("field.name%d" % j) for j in range(7)]
        if len(set(names)) == 7 and all(names) and np.isfinite(v).all():
            data[ns] = v
    ts = np.array(sorted(data), dtype=np.int64)
    v = np.array([data[k] for k in ts])
    ticks = []
    sums = Counter()
    sub = Counter()
    roles = Counter()
    bins = Counter()
    for t0 in range(begin, end, STEP):
        t1 = min(t0 + STEP, end)
        t = (t0 + t1) // 2
        weight = t1 - t0
        i = int(np.searchsorted(ts, t))
        motion_known = 0 < i < len(ts) and t - ts[i - 1] <= FRESH and ts[i] - t <= FRESH
        measured = None
        if motion_known:
            factor = (t - ts[i - 1]) / float(ts[i] - ts[i - 1])
            measured = float(np.max(np.abs((1 - factor) * v[i - 1] + factor * v[i])))
        tracking = tracker.at(t)
        h = native.at(t)
        held = (
            None
            if tracking is None
            else (
                tracking.get("execution_state") == "HOLD"
                or tracking.get("source", "").endswith("_hold")
            )
        )
        coast = bool(held and motion_known and measured <= 0.01)
        label = ""
        why = ""
        covered = False
        if coast:
            aud = [r for r in review if r[0] <= t < r[1]]
            live = next((r[2:] for r in local if r[0] <= t < r[1]), None)
            signed = next((c for a, b, c in commits if a <= t < b), None)
            label, why, covered = resolve(
                h, tracking, act.at(t), aud, signed, sched.at(t), live
            )
            sums[label] += weight
            sub[(label, why)] += weight
            roles["held"] += weight
            if covered:
                roles["attributed"] += weight
        elif (not motion_known and held is not False) or (
            held is None and (measured is None or measured <= 0.01)
        ):
            roles["unmeasured_potential_hold"] += weight
        else:
            roles["other_physical_state"] += weight
        bins[(coast, covered)] += 1
        ticks.append(
            dict(
                start_ros_ns=t0,
                end_ros_ns=t1,
                measurement_ros_ns=t,
                peak_measured_rad_s=measured,
                held=held,
                near_static_hold=coast,
                covered=covered,
                cause=label,
                reason=why,
                planner_snapshot_ros_ns=h.get("ros_ns") if h else None,
                tracker_execution_stamp_ns=tracking.get("execution_stamp_ns")
                if tracking
                else None,
            )
        )
    held = roles["held"]
    unknown = roles["unmeasured_potential_hold"]
    if (
        sum(sums.values()) != held
        or held + unknown + roles["other_physical_state"] != end - begin
    ):
        raise ValueError("C1 attribution is not exclusive or exhaustive")
    coverage = roles["attributed"] / held if held else None
    conservative = roles["attributed"] / (held + unknown) if held + unknown else None
    return dict(
        window_start_ros_ns=begin,
        window_end_ros_ns=end,
        step_ros_ns=STEP,
        mode_qualified_latch_attribution=True,
        source=source,
        final_gcdf_bracketed_stages=sum(
            s == "gcdf" and a < end and b > begin for a, b, s, _ in review
        ),
        planner_samples=len(native.times),
        tracker_samples=len(tracker.times),
        hold_sim_s=held / 1e9,
        assigned_known_sim_s=roles["attributed"] / 1e9,
        missing_motion_or_tracker_possible_hold_s=unknown / 1e9,
        hold_cause_coverage=coverage,
        conservative_coverage_if_all_missing_physically_held=conservative,
        q1_point_estimate_pass=None if coverage is None else coverage >= 0.99,
        q1_pass=None if conservative is None else conservative >= 0.99,
        q2_ready_without_request_s=sums["ready_without_request"] / 1e9,
        exclusive_sim_s={c: sums[c] / 1e9 for c in GROUPS},
        subreasons=[
            dict(cause=c, reason=r, sim_s=ns / 1e9) for (c, r), ns in sub.most_common()
        ],
        priority=[
            "native_brake",
            "own_safe_commit_to_tracker",
            "active_preflight",
            "owner_matched_final_gcdf_or_vbc",
            "active_native_block",
            "named_terminal",
            "native_solve",
            "mode_qualified_native_wait",
            "admission_or_queued",
            "explicit_ready_idle",
            "historic_anchored_solve",
            "unresolved",
        ],
        groups_scope="Final and handoff GCDF plus VBC admission ownership. Local CDF inside an active local solve counts under solving. A STOPPED_HOLD with an active new attempt is attributed to its current owner. An absent fresh planner sample with no positively bracketed activity is unresolved and excluded from the coverage numerator.",
    ), ticks


def score(root, stage, output, tag, historical=False):
    case = stage / "window_inputs" / tag
    if not case.exists():
        case = root / ".runtime_tmp" / tag
    rt = case / "baseline/fixed/runtime"
    (arc,) = rt.glob("*live_" + tag + ".zip")
    receipt = read(case / "baseline/runs" / (tag + ".json"))
    with zipfile.ZipFile(arc) as z:
        probe, source = native_evidence(z, rt, tag, historical)
        result, ticks = process(z, armed_bounds(stage, tag, receipt), probe, source)
    result.update(tag=tag, stage=stage.name, scene=receipt["configuration"])
    dest = output / tag
    dest.mkdir(exist_ok=True, parents=True)
    with gzip.open(dest / "ticks.csv.gz", "wt") as f:
        out = csv.DictWriter(f, fieldnames=list(ticks[0]))
        out.writeheader()
        out.writerows(ticks)
    result["ticks_sha256"] = hashlib.sha256(
        (dest / "ticks.csv.gz").read_bytes()
    ).hexdigest()
    (dest / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--historical-without-probe", action="store_true")
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    for tag in a.tags:
        r = score(a.workspace, a.stage, a.output, tag, a.historical_without_probe)
        print(tag, r["hold_sim_s"], r["hold_cause_coverage"], r["q1_pass"], flush=True)
