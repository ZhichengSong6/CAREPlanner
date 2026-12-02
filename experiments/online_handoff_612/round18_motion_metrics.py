"""Measure hold, low-speed execution and tracking lag over exactly 60 seconds of simulation."""

import json
from collections import Counter
import sys
from zipfile import ZipFile

import numpy as np
from round11_dual_clock import ClockPairs
from slow_motion_attribution import classify, messages, rows, stream_lookup


def runs(t0, step, flags):
    a = np.flatnonzero(flags & ~np.r_[False, flags[:-1]])
    b = np.flatnonzero(flags & ~np.r_[flags[1:], False]) + 1
    return [(int(t0 + x * step), int(t0 + y * step)) for x, y in zip(a, b)]


def quant(xs):
    v = np.asarray([x for x in xs if x is not None and np.isfinite(x)], dtype=float)
    return dict(
        n=len(v),
        p50=float(np.median(v)) if len(v) else None,
        p90=float(np.percentile(v, 90)) if len(v) else None,
        maximum=float(v.max()) if len(v) else None,
    )


def timing_projection(base, clock, arm_monotonic_ns):
    ev = base["timeline"]["replacement_events"]
    grant = {}
    first = []
    stable = []
    for r in ev:
        token = r["request_id"]
        if r["event"] == "grant_received":
            grant[token] = r["ros_s"]
        if token not in grant:
            continue
        if r["event"] in ("grant_first_processed", "reservation_first_processed"):
            first.append(r["ros_s"] - grant[token])
        elif r["event"] == "generation_stable_seed_ready":
            stable.append(r["ros_s"] - grant[token])
    waits = base["state_evidence_waits"]
    req = [r["req_to_own_ros_s"] for r in base["timeline"]["requests"]]
    durations = Counter()
    unbracketed = Counter()
    for block in base["blocked_intervals"]:
        lo = arm_monotonic_ns + round(block["from_wall_s"] * 1e9)
        hi = arm_monotonic_ns + round(block["to_wall_s"] * 1e9)
        key = str(block["requested"]) + " " + block["reason"]
        if lo < clock.wall[0] or hi > clock.wall[-1]:
            unbracketed[key] += 1
        else:
            stamps = np.interp([lo, hi], clock.wall, clock.ros)
            durations[key] += float(stamps[1] - stamps[0]) * 1e-9
    return dict(
        M4_grant_to_first_ros_s=quant(first),
        M5_grant_to_seed_ros_s=quant(stable),
        M7_retry_wait_ros_s=quant([r["end_ros_s"] - r["start_ros_s"] for r in waits]),
        M8_own_commit_ros_s=quant(req),
        M10_recorded_intervals_ros_s=dict(durations),
        M10_unbracketed_intervals=dict(unbracketed),
    )


def motion(workspace, archive, timing, base):
    sys.path.insert(
        0,
        str(
            workspace
            / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
        ),
    )
    from audit_original_window_time import joint_samples

    task = json.loads((timing / "task_clock.json").read_bytes())
    epoch = task["arm_clock_ns"]
    duration = round(task["target_sim_duration_s"]*1e9)
    step = 10_000_000
    edges = np.arange(epoch, epoch + duration + 1, step, dtype=np.int64)
    mid = (edges[:-1] + edges[1:]) * 0.5e-9
    with ZipFile(archive) as z:
        joints = joint_samples(z)
        track = sorted(
            (int(d["sample_ros_ns"]) * 1e-9, d["source"], d.get("execution_state", ""))
            for _, d in messages(z, "tracker_summary")
            if d.get("sample_ros_ns", "0").isdigit()
        )
        commands = {}
        for r in rows(z, "low_level_reference_state"):
            commands[int(r["field.header.stamp"])] = max(
                abs(float(r["field.velocity" + str(i)])) for i in range(7)
            )
    if len(joints) < 2 or not track or not commands:
        raise ValueError("Missing source-stamped measured, tracker or reference stream")
    instants = np.array(sorted(commands))
    ref = np.array([commands[t] for t in instants])
    track_t, source, state = map(np.asarray, zip(*track))
    ix, valid = stream_lookup(track_t.astype(float), mid)
    rix, ref_ok = stream_lookup(instants * 1e-9, mid)
    joints = joints[np.argsort(joints[:, 0], kind="stable")]
    j = np.searchsorted(joints[:, 0], mid)
    j0 = np.clip(j - 1, 0, len(joints) - 1)
    j1 = np.clip(j, 0, len(joints) - 1)
    measured = (
        (j > 0) & (j < len(joints)) & ((joints[j1, 0] - joints[j0, 0]) <= 0.0500001)
    )
    max_dq = np.max(
        [abs(np.interp(mid, joints[:, 0], v)) for v in joints[:, 8:15].T], axis=0
    )
    labels = classify(max_dq, source[ix], state[ix], valid, ref[rix], ref_ok)
    labels[~measured] = "no_physical_sample"
    near = measured & (max_dq <= 0.01)
    segments = runs(epoch, step, near)
    long = [(a, b) for a, b in segments if b - a >= 1000000000]
    amounts = {k: round(int(n) * 0.01, 6) for k, n in Counter(labels).items()}
    clock = ClockPairs.load(timing / "clock_pairs.csv")
    wall = np.interp(edges, clock.ros, clock.wall)
    covered = (edges[:-1] >= clock.ros[0]) & (edges[1:] <= clock.ros[-1])
    wall_step = np.diff(wall) * 1e-9
    wall_s = {
        v: float(np.sum(wall_step[(labels == v) & covered]))
        for v in sorted(set(labels))
    }
    pending = np.zeros(len(mid), dtype=bool)
    for entry in base["timeline"]["replacement_windows"]:
        pending |= (mid >= entry["from_ros_s"]) & (mid < entry["to_ros_s"])
    return dict(
        interval_ros_ns=[epoch, epoch + duration],
        sample_grid_ros_s=0.01,
        source_max_age_ros_s=0.05,
        durations_ros_s=amounts,
        durations_wall_s_at_covered_clock_pairs=wall_s,
        wall_clock_unbracketed_bins=int((~covered).sum()),
        physical_missing_bins=int((~measured).sum()),
        M2_near_static_ros_s=float(near.sum() * 0.01),
        M2_near_static_bounds_ros_s=[
            float(near.sum() * 0.01),
            float((near | ~measured).sum() * 0.01),
        ],
        M2_hold_ros_s=amounts.get("hold", 0.0),
        M2_slow_ros_s=amounts.get("executing_slow", 0.0),
        M2_lag_ros_s=amounts.get("executing_tracking_lag", 0.0),
        M2_unclassified_near_static_ros_s=amounts.get("missing_evidence", 0.0),
        M3_count_ros=len(long),
        M3_total_ros_s=sum((b - a) * 1e-9 for a, b in long),
        M3_max_ros_s=max(((b - a) * 1e-9 for a, b in segments), default=0.0),
        M3_episodes_ros_ns=long,
        M6_replacement_near_static_ros_s=float((pending & near).sum() * 0.01),
        M9_commits_per_sim_s=base["metrics"]["M9_commits"] / 60,
        **timing_projection(base, clock, task["arm_monotonic_ns"]),
    )
