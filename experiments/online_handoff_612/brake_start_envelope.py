"""Measure complete moving-link geometry on native 1 ms ODE commands and brake receipts."""

import csv
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from brake_start_trials import (
    EDGES,
    FLOOR,
    KINDS,
    MODEL,
    RobotGeometry,
    joint_limits,
    read,
)
from calibrate_tracking_envelope import displacements, primitive_samples, save_json, sha

PHYSICS = np.dtype(
    [
        ("ns", "<i8"),
        ("q", "<f8", 7),
        ("v", "<f8", 7),
        ("post_q", "<f8", 7),
        ("post_v", "<f8", 7),
        ("contacts", "<u4"),
    ]
)
N = len(EDGES)
METHOD_SHA = sha(Path(__file__))


def speed_bin(v):
    return np.searchsorted(EDGES, np.asarray(v), side="left")


def physics_slice(path, lo, hi):
    # No assumption that a ROS timer fired on the expected nominal phase.
    n = path.stat().st_size // PHYSICS.itemsize
    raw = np.memmap(path, dtype=PHYSICS, mode="r", shape=(n,))
    stamps = raw["ns"]
    start = stamps.searchsorted(lo)
    end = stamps.searchsorted(hi, "right")
    if start == end or end > n or stamps[start] != lo or stamps[end - 1] != hi:
        raise ValueError("Real ODE states must bracket both event times exactly")
    a = np.array(raw[start:end])
    if np.any(np.diff(a["ns"]) != 1_000_000):
        raise ValueError("Incomplete 1 ms physics recording")
    return a


def last_executing_reference(ref, trigger, first_stop):
    cutoff = min(trigger, first_stop - 1)
    i = np.searchsorted(ref[:, 0], cutoff, side="right") - 1
    if i < 0:
        raise ValueError("No reference history preceding the physical stop")
    return cutoff, ref[i, 8:15]


def physical_command_times(record, arrays):
    tok = record["execution_stamp_ns"]
    trig = record["trigger_ros_ns"]
    end = record["settled_native_ros_ns"]
    matching = [
        r
        for r in record["tracker"]
        if r[1] == tok and r[2] in ("STOPPING", "STOPPED_HOLD")
    ]
    if not matching or matching[0][0] < trig:
        raise ValueError("Absent token-matched native STOPPING")
    t_native = matching[0][0]
    if not any(
        r[1] == tok and r[2] == "STOPPED_HOLD" and r[0] == end for r in matching
    ):
        raise ValueError("Absent native settled receipt")
    receiver = [
        r[0]
        for r in record["native_log"]
        if r[1].endswith("execution VBC stop token=" + str(tok))
    ]
    if not receiver:
        # rosout is batched and the transport can arrive after native settlement.
        # The signed tracker STOPPING state still proves the scoped stop; omitted
        # callback stamp is retained as missing rather than filled from the send.
        receiver = None
    elif len(receiver) != 1 or receiver[0] < trig:
        raise ValueError("Inconsistent native callback")
    else:
        receiver = receiver[0]
    lim = arrays["limited"]
    sel = np.flatnonzero((lim[:, 0] >= t_native) & (lim[:, 0] <= end))

    def first_monotone_trace(x, sel, start, position):
        val = np.abs(x[:, start : start + 7]).max(axis=1)
        for i in sel:
            if (
                val[i] <= 1e-10 or (i > 0 and val[i] < val[i - 1] - 1e-10)
            ) and not np.any(np.diff(val[sel[sel >= i]]) > 1e-8):
                return int(x[i, position])
        raise ValueError(
            "No issued brake/decreasing magnitude or settled zero in trace"
        )

    limited = first_monotone_trace(lim, sel, 1, 0)
    phy = arrays["plugin"]
    sel = np.flatnonzero(
        (phy[:, 0] >= limited) & (phy[:, 0] <= end) & (phy[:, 2] >= limited)
    )
    applied = first_monotone_trace(phy, sel, 4, 0)
    return dict(
        trigger_ns=trig,
        token_received_ns=receiver,
        first_tracker_zero_ns=t_native,
        first_limiter_braking_command_ns=limited,
        first_confirmed_actuator_braking_command_by_ns=applied,
        native_settled_ns=end,
        tau_s=(applied - trig) * 1e-9,
    )


def max_by_bin(out, metric, values, t, vectors, role):
    bins = speed_bin(vectors)
    if (bins >= N).any():
        raise ValueError("Speed exceeds the lookup edges")
    for b in np.unique(bins):
        ids = np.flatnonzero(bins == b)
        i = int(ids[np.argmax(values[ids])])
        entry = out[metric][int(b)]
        role_stats = entry.setdefault("roles", {}).setdefault(
            role, dict(samples=0, max_speed_mps=0.0, value=None)
        )
        role_stats["samples"] += len(ids)
        role_stats["max_speed_mps"] = max(
            role_stats["max_speed_mps"], float(vectors[ids].max())
        )
        if role_stats["value"] is None or values[i] > role_stats["value"]:
            role_stats.update(
                value=float(values[i]),
                witness_ros_ns=int(t[i]),
                witness_speed_mps=float(vectors[i]),
            )
        entry["samples"] += len(ids)
        entry["min_speed_mps"] = min(entry["min_speed_mps"], float(vectors[ids].min()))
        entry["max_speed_mps"] = max(entry["max_speed_mps"], float(vectors[ids].max()))
        if entry["value"] is None or values[i] > entry["value"]:
            entry.update(
                value=float(values[i]),
                witness_ros_ns=int(t[i]),
                witness_speed_mps=float(vectors[i]),
                role=role,
            )


def empty_link():
    return {
        k: [
            dict(value=None, samples=0, min_speed_mps=1e6, max_speed_mps=0.0)
            for _ in EDGES
        ]
        for k in ("e", "s", "tau")
    }


@lru_cache(maxsize=1)
def geometry(path):
    g = RobotGeometry(path)
    points = {
        link: list(map(primitive_samples, prims))
        for link, prims in g.geometry_by_link.items()
        if link not in g.fixed_links
    }
    return g, points


def measure(args):
    root, w, out, cohort, path = args
    co = out / cohort
    dest = co / "measured" / path.name
    rec = read(path)
    if dest.is_file():
        old = read(dest)
        if (
            old["input_trial_sha256"] == sha(path)
            and old["method_sha256"] == METHOD_SHA
            and "pre_stop_issued_reference_lookup_ns" in old.get("pending", {})
        ):
            return old
    design_file = co / "design.json"
    d = read(design_file)
    row = next(x for x in d["rows"] if x["index"] == rec["index"])
    session = co / "sessions" / rec["session"]
    if not (session / "live_components.json").is_file():
        raise ValueError("No native hardware-simulation receipt")
    zpath = path.with_suffix(".npz")
    if rec["raw_npz_sha256"] != sha(zpath):
        raise ValueError("Changed control evidence")
    with np.load(zpath) as ar:
        arrays = {k: ar[k] for k in ar}
    normalization = None
    if d.get('diagnostic_normalize_native_preemption', False):
        approved = d.get('control_acceleration_limits_rad_s2') == [3.,3.,4.,4.,6.,6.,6.]
        approved = approved or (d.get('round17_full_source_measurement') is True and
                                d.get('control_acceleration_limits_rad_s2') == [.5]*7)
        if not d.get('diagnostic_only') or not approved:
            raise ValueError('Native preemption normalization is restricted to declared Round16 calibration')
        from h2_phase_measurement import native_stop
        actual=native_stop(rec)
        if actual['preempted_before_injection']:
            normalization=dict(registered_trigger_ns=rec['trigger_ros_ns'],actual=actual)
            rec=dict(rec,trigger_ros_ns=actual['trigger_ns'],settled_native_ros_ns=actual['settled_ns'],
                     trigger_phase_s=(actual['trigger_ns']-rec['begin_ros_ns'])*1e-9,native_log=[])
    death = physical_command_times(rec, arrays)
    begin = rec["begin_ros_ns"]
    trig = rec["trigger_ros_ns"]
    end = rec["settled_native_ros_ns"]
    pg = physics_slice(session / "physics.bin", begin, end)
    if row["kind"] == "early_stop" and not (0 <= rec["trigger_phase_s"] <= 0.30000001):
        raise ValueError("Early stop did not occur in the required 0-300ms interval")
    g, points = geometry(w / MODEL)
    je = arrays["joint"]
    ref = arrays["ref"]
    st = arrays["plugin"]
    live = read(session / "live_components.json")
    verified = read(session / "provenance.json")
    if (
        g.sha != d["urdf_sha256"]
        or live["controller_loaded_so_sha256"] != verified["controller_so_sha256"]
    ):
        raise ValueError("Model or controller identity does not match calibration")
    jmask = (je[:, 0] >= begin) & (je[:, 0] <= end)
    match = pg["ns"].searchsorted(je[jmask, 0])
    q_consistency = float(np.abs(je[jmask, 1:8] - pg["q"][match]).max())
    dq_consistency = float(np.abs(je[jmask, 8:15] - pg["v"][match]).max())
    if q_consistency > 1e-6 or dq_consistency > 1e-6:
        raise ValueError("JointState and independent ODE raw joint read disagree")
    lim = joint_limits(g)
    track = ref[(ref[:, 0] >= begin) & (ref[:, 0] <= end)]
    ts = track[:, 0].astype("int64")
    idx = pg["ns"].searchsorted(ts)
    if not len(ts) or np.any(pg["ns"][idx] != ts):
        raise ValueError("No exact measured physics state at a tracker timestamp")
    tracker = [
        r
        for r in rec["tracker"]
        if r[1] == rec["execution_stamp_ns"] and begin <= r[0] <= end
    ]
    time_gap = max(np.diff([begin, *ts, end])) * 1e-9
    t_rows = len(tracker)
    partial = np.flatnonzero((pg["ns"] >= trig) & (pg["ns"] <= end))
    i0 = int(partial[0])
    stop_ns = pg["ns"][partial]
    if pg["ns"][i0] != trig:
        raise ValueError("Missing trigger state")
    # Latest Gazebo JointState and actual 1 ms body measurements can differ at
    # a control callback; cover both exact speed and source sampling clocks.
    joint_ix = np.searchsorted(je[:, 0], ts, "right") - 1
    jt_stop = np.searchsorted(je[:, 0], trig, "right") - 1
    if min(joint_ix) < 0 or jt_stop < 0:
        raise ValueError("Missing delivered previous measured state")
    first_stop_tick = death["first_tracker_zero_ns"]
    true_phase = (pg["ns"] - begin) * 1e-9
    ramp = row["peak_rad_s"] / row["acceleration"]
    cruise = (true_phase >= ramp + 0.010) & (pg["ns"] < trig)
    speed = np.abs(pg["v"]).max(axis=1)
    cruise_frames = int(cruise.sum())
    target = row["peak_rad_s"]
    plateau_min = float(np.min(speed[cruise])) if cruise_frames else None
    plateau_max = float(np.max(speed[cruise])) if cruise_frames else None
    # A start and a cruise stop must physically reach the requested *feasible*
    # tier and spend at least two independent control periods near constant speed.
    plateau_frames = int(
        np.sum(cruise & (speed >= 0.9 * target) & (speed <= 1.1 * target))
    )
    support = (
        not int(pg["contacts"].max())
        and np.all(pg["q"] >= lim[:, 0] - 1e-6)
        and np.all(pg["q"] <= lim[:, 1] + 1e-6)
    )
    if not support:
        raise ValueError("Raw joint range or moving Gazebo contact during trial")
    if row["kind"] != "early_stop" and plateau_frames < 20 and normalization is None:
        raise ValueError("No measured steady-speed plateau")
    if np.any(st[(st[:, 0] >= begin) & (st[:, 0] <= end), 1] != 1):
        raise ValueError("Command watchdog fault during physical calibration")
    if time_gap > 0.0250001 or abs(len(ts) - t_rows) > 2:
        raise ValueError("Unobserved tracker control period")
    hard_rest = np.abs(pg["v"][0]).max()
    if hard_rest > 0.001 or abs(pg["q"][0] - row["q_initial"]).max() > 0.0005:
        raise ValueError("Initial pose was not measured stationary")
    poses = g.poses(
        d["links"],
        np.vstack(
            (track[:, 1:8], pg["q"][idx], pg["q"][partial], pg["post_q"][partial])
        ),
    )
    cut = len(track)
    nb = len(partial)
    links = {}
    geom_gap = 0.0
    phase_stats = {}
    stopped = np.flatnonzero((np.abs(pg["v"][partial]).max(axis=1) > 0.001))
    sustained_stop = int(
        stop_ns[min(int(stopped[-1]) + 1, len(stop_ns) - 1)] if len(stopped) else trig
    )

    def recent(stream, when, fields):
        rows = arrays[stream]
        i = np.searchsorted(rows[:, 0], when, side="right") - 1
        if i < 0:
            raise ValueError("Missing prior " + stream)
        return rows[i, fields]

    def commands(when):
        return {
            name: float(np.max(np.abs(recent(name, when, fields))))
            for name, fields in (
                ("desired", slice(1, 8)),
                ("limited", slice(1, 8)),
                ("plugin", slice(4, 11)),
            )
        }

    knots = rec["reference_knots"]
    kt = [k["t_s"] for k in knots]
    kv = np.array([k["v"] for k in knots])

    def signed_velocity(t):
        return np.column_stack(
            [np.interp((t - begin) * 1e-9, kt, kv[:, j]) for j in range(7)]
        )

    signed = signed_velocity(ts)
    signed[ts >= first_stop_tick] = 0.0
    trig_signed = signed_velocity(np.array([trig]))[0]
    raw_same_stamp_reference = recent("ref", trig, slice(8, 15))
    # A native safety stop sometimes sends its zero reference in exactly the
    # same ROS millisecond as the injected request. That command is a result of
    # braking. Only a reference from an executing pre-stop tick can index s.
    issued_lookup_ns, trig_issued = last_executing_reference(ref, trig, first_stop_tick)
    pending = dict(
        initial_commands_rad_s=commands(begin),
        braking_tick_shares_trigger_ros_time=bool(first_stop_tick == trig),
        raw_reference_at_trigger_including_first_stop_max_rad_s=float(
            np.max(np.abs(raw_same_stamp_reference))
        ),
        pre_stop_issued_reference_lookup_ns=int(issued_lookup_ns),
        trigger_commands_rad_s=commands(trig),
        trigger_true_max_dq_rad_s=float(np.max(np.abs(pg["v"][i0]))),
        trigger_latest_issued_reference_max_rad_s=float(np.max(np.abs(trig_issued))),
        trigger_signed_reference_max_rad_s=float(np.max(np.abs(trig_signed))),
    )
    stationary = {}
    e_upper = []
    e_lower = []
    s_upper = []
    s_lower = []
    for link in d["links"]:
        sample = poses[link]
        lev = np.asarray(d["lever_m"][link])
        entry = empty_link()
        eref = sample[:cut]
        emeas = sample[cut : 2 * cut]
        elo, e = displacements(eref, emeas, points[link])
        geom_gap = max(geom_gap, float(np.max(e - elo)))
        e_upper.append(e)
        e_lower.append(elo)
        actual_speed = np.abs(pg["v"][idx]) @ lev
        delivered_speed = np.abs(je[joint_ix, 8:15]) @ lev
        for vv, role in (
            (actual_speed, "synchronous_physics"),
            (delivered_speed, "latest_joint_header"),
            (np.abs(track[:, 8:15]) @ lev, "issued_reference"),
            (np.abs(signed) @ lev, "signed_reference"),
        ):
            max_by_bin(entry, "e", e, ts, vv, role)
        # Native physical integration has a before and after pose for every
        # 1 ms step including the trigger; the reference point is pre-update.
        start = sample[2 * cut : 2 * cut + 1]
        stop_pose = sample[2 * cut :]
        slow, shigh = displacements(
            np.broadcast_to(start, stop_pose.shape), stop_pose, points[link]
        )
        geom_gap = max(geom_gap, float(np.max(shigh - slow)))
        iv = int(np.argmax(shigh))
        maxs = float(shigh[iv])
        s_upper.append(np.maximum(shigh[:nb], shigh[nb:]))
        s_lower.append(np.maximum(slow[:nb], slow[nb:]))
        if row["kind"] != "start":
            for vv, role in (
                (float(np.abs(pg["v"][i0]) @ lev), "synchronous_physics"),
                (float(np.abs(je[jt_stop, 8:15]) @ lev), "latest_joint_header"),
                (float(np.abs(trig_issued) @ lev), "issued_reference"),
                (float(np.abs(trig_signed) @ lev), "signed_reference"),
            ):
                max_by_bin(
                    entry,
                    "s",
                    np.array([maxs]),
                    np.array([stop_ns[iv % nb]]),
                    np.array([vv]),
                    role,
                )
                max_by_bin(
                    entry,
                    "tau",
                    np.array([death["tau_s"]]),
                    np.array([trig]),
                    np.array([vv]),
                    role,
                )
        actual_rest = actual_speed <= EDGES[0]
        ref_rest = (np.abs(track[:, 8:15]) @ lev) <= EDGES[0]
        stationary[link] = dict()
        for name, mask in (
            ("both_rest", actual_rest & ref_rest),
            ("physical_rest_reference_moving", actual_rest & ~ref_rest),
            ("physical_moving_reference_rest", ~actual_rest & ref_rest),
            ("both_moving", ~actual_rest & ~ref_rest),
        ):
            stationary[link][name] = dict(
                samples=int(mask.sum()),
                max_e_m=float(e[mask].max()) if mask.any() else None,
            )
        physical_stop_speed = float(np.abs(pg["v"][i0]) @ lev)
        reference_stop_speed = float(np.abs(trig_signed) @ lev)
        stationary[link]["trigger"] = dict(
            physical_rest=bool(physical_stop_speed <= EDGES[0]),
            signed_reference_rest=bool(reference_stop_speed <= EDGES[0]),
            physical_mps=physical_stop_speed,
            signed_reference_mps=reference_stop_speed,
            full_s_m=maxs,
        )
        phases = {
            "start": (ts < first_stop_tick) & ((ts - begin) * 1e-9 < ramp),
            "cruise": (ts < first_stop_tick) & ((ts - begin) * 1e-9 >= ramp),
            "brake": ts >= first_stop_tick,
        }
        phase_stats[link] = {
            p: dict(
                samples=int(mask.sum()),
                maximum_e_m=float(e[mask].max()) if mask.any() else None,
            )
            for p, mask in phases.items()
        }
        links[link] = entry
    dense_output = co / "cycles" / (path.stem + ".npz")
    dense_output.parent.mkdir(parents=True, exist_ok=True)
    lever = np.asarray([d["lever_m"][l] for l in d["links"]])
    np.savez_compressed(
        dense_output,
        t_ns=ts,
        reference_q=track[:, 1:8],
        physical_q=pg["q"][idx],
        links=np.asarray(d["links"]),
        physical_fk=np.stack([poses[l][cut : 2 * cut] for l in d["links"]], axis=1),
        reference_fk=np.stack([poses[l][:cut] for l in d["links"]], axis=1),
        e_upper_m=np.stack(e_upper, axis=1),
        e_lower_m=np.stack(e_lower, axis=1),
        speed_synchronous_physics=np.abs(pg["v"][idx]) @ lever.T,
        speed_latest_joint_header=np.abs(je[joint_ix, 8:15]) @ lever.T,
        speed_issued_reference=np.abs(track[:, 8:15]) @ lever.T,
        speed_signed_reference=np.abs(signed) @ lever.T,
        stop_t_ns=stop_ns,
        stop_displacement_upper_m=np.stack(s_upper, axis=1),
        stop_displacement_lower_m=np.stack(s_lower, axis=1),
    )
    result = dict(
        cycle_evidence_sha256=sha(dense_output),
        diagnostic_native_preemption=normalization,
        diagnostic_steady_coverage_qualified=(row['kind']=='early_stop' or plateau_frames>=20),
        schema="care_brake_start_trial_measurement_v1",
        index=row["index"],
        kind=row["kind"],
        split=row["split"],
        pose=row["pose"],
        requested_tier=row["requested_tier"],
        requested_peak_rad_s=row["requested_peak_rad_s"],
        feasible_peak_rad_s=target,
        measured_peak_rad_s=float(speed.max()),
        early_trigger_phase_s=rec["trigger_phase_s"],
        plateau_ode_frames=cruise_frames,
        qualified_plateau_ode_frames=plateau_frames,
        plateau_min_rad_s=plateau_min,
        plateau_max_rad_s=plateau_max,
        raw_contact_pairs=int(pg["contacts"].max()),
        q0_max_speed_rad_s=float(hard_rest),
        physical_states=len(pg),
        reference_samples=len(ts),
        tracker_samples=t_rows,
        maximum_control_gap_s=float(time_gap),
        real_joint_check_max_q_rad=q_consistency,
        real_joint_check_max_v_rad_s=dq_consistency,
        true_last_stop_over_threshold_then_settled_ns=sustained_stop,
        maximum_surface_displacement_bound_gap_m=geom_gap,
        timings=death,
        links=links,
        per_link_motion_phase=phase_stats,
        stationary=stationary,
        pending=pending,
        input_trial_sha256=sha(path),
        input_raw_npz_sha256=sha(zpath),
        physics_slice_sha256=hashlib.sha256(pg.tobytes()).hexdigest(),
        session=rec["session"],
        method_sha256=METHOD_SHA,
    )
    save_json(dest, result)
    return result


def totals(records, links):
    maxima = np.full((len(links), 3, N), np.nan)
    v_max = np.full_like(maxima, np.nan)
    counts = np.zeros_like(maxima, dtype=int)
    trials = np.zeros_like(counts)
    witnesses = {}
    for row in records:
        for li, link in enumerate(links):
            for mi, key in enumerate(("e", "s", "tau")):
                for b, c in enumerate(row["links"][link][key]):
                    if c["value"] is None:
                        continue
                    counts[li, mi, b] += c["samples"]
                    trials[li, mi, b] += 1
                    k = (li, mi, b)
                    v = c["value"]
                    if not np.isfinite(maxima[k]) or v > maxima[k]:
                        maxima[k] = v
                        witnesses[k] = dict(
                            trial=row["index"],
                            kind=row["kind"],
                            split=row["split"],
                            witness_ros_ns=c["witness_ros_ns"],
                            value=v,
                            speed=c["witness_speed_mps"],
                            role=c["role"],
                        )
                    v_max[k] = np.nanmax([v_max[k], c["max_speed_mps"]])
    return maxima, v_max, counts, trials, witnesses


def monotone(row):
    """Unsupported inner strata borrow the next faster observed maximum;
    a stratum above the last actual support remains undefined."""
    a = np.array(row, copy=True)
    prev = 0.0
    for b in range(len(a)):
        if np.isfinite(a[b]):
            prev = max(prev, a[b])
            a[b] = prev
    future = np.nan
    for b in reversed(range(len(a))):
        if np.isfinite(a[b]):
            future = a[b]
        else:
            a[b] = future
    return a


def serialize(array):
    return [None if not np.isfinite(x) else float(x) for x in array]


def save_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(out, d, records, version, base=None):
    train = [r for r in records if r["split"] == "train"]
    valid = [r for r in records if r["split"] == "validation"]
    lnames = d["links"]
    mx, vm, counts, trials, w = totals(train, lnames)
    vx, vv, vc, vt, world = totals(valid, lnames)
    raw = np.array([[monotone(a) for a in b] for b in mx])
    rawval = np.array([[monotone(a) for a in b] for b in vx])
    factors = np.full((len(lnames), 3), 1.2)
    # A split used to select a correction no longer provides independent
    # evidence for the revision. Preserve the original frozen trial by bin.
    if version == "v2":
        for li in range(len(lnames)):
            for mi in range(3):
                support = np.isfinite(raw[li, mi]) & np.isfinite(rawval[li, mi])
                positive = support & (raw[li, mi] > 1e-12)
                if np.any(positive):
                    ratio = np.max(rawval[li, mi, positive] / raw[li, mi, positive])
                    if ratio > 1.2:
                        factors[li, mi] = np.nextafter(1.2 * ratio, np.inf)
    tables = raw * factors[:, :, None]
    if version == "v2":
        # An initially unobserved faster speed (or exactly zero trained max)
        # cannot be recovered by multiplying a missing/zero row.
        empty_or_zero = (~np.isfinite(tables)) | (np.abs(tables) <= 1e-12)
        tables = np.where(
            empty_or_zero & np.isfinite(rawval), np.fmax(tables, 1.2 * rawval), tables
        )
        tables = np.array([[monotone(a) for a in am] for am in tables])
    session_ids = sorted({r["session"] for r in train})
    receipts = [
        read(out / "main" / "sessions" / sid / "provenance.json") for sid in session_ids
    ]
    deployed_keys = (
        "controller_so_sha256",
        "controller_config_sha256",
        "tracking_config_sha256",
        "tracker_sha256",
        "limiter_sha256",
        "physics_urdf_source_sha256",
        "world_sha256",
    )
    if any(len({r[k] for r in receipts}) != 1 for k in deployed_keys):
        raise ValueError("Different models or controllers in the same calibration")
    identity = {k: receipts[0][k] for k in deployed_keys}
    result = dict(
        schema="care_brake_start_v1",
        calibration_control_identity=identity,
        version=version,
        joint_names=d["joints"],
        speed_upper_mps=EDGES.tolist(),
        hard_floor_m=FLOOR,
        urdf_sha256=d["urdf_sha256"],
        collision_urdf_sha256=d["urdf_sha256"],
        control_rate_hz=100,
        actual_physics_rate_hz=1000,
        speed_rule="sum(abs(measured_dq_j)*lever_m[j]); right-closed",
        training_trials=len(train),
        validation_trials_planned=sum(r["split"] == "validation" for r in d["rows"]),
        validation_used_for_refit=(version == "v2"),
        reserve_policy="r(v) = 0.005 + e(v) + s(v); null or above max_calibrated_speed_mps is unsupported",
        finite_measurement="All URDF boxes and finite cylinders; 32-rim polygon plus exact rotational sagitta upper, per 1 ms real Gazebo integration; empirical maxima without physical extrapolation.",
        trigger_rule="Token-scoped /care_planner/execution/vbc_stop_request to native controller; s includes trigger through settled. tau conservatively ends at first confirmed applied decreasing command.",
        links={},
    )
    report = []
    violations = []
    for l, link in enumerate(lnames):
        e, s, tau = tables[l]
        lim_support = np.nanmax(vm[l], axis=1)
        if version == "v2":
            lim_support = np.fmax(lim_support, np.nanmax(vv[l], axis=1))
        fit_records = train if version == "v1" else train + valid
        supported_by_role = {}
        for metric in ("e", "s"):
            supported_by_role[metric] = {}
            for role in (
                "synchronous_physics",
                "latest_joint_header",
                "issued_reference",
                "signed_reference",
            ):
                speeds = [
                    c["roles"][role]["max_speed_mps"]
                    for rr in fit_records
                    for c in rr["links"][link][metric]
                    if role in c.get("roles", {})
                ]
                if not speeds:
                    raise ValueError(
                        "No actual speed-role calibration for "
                        + link
                        + " "
                        + metric
                        + " "
                        + role
                    )
                supported_by_role[metric][role] = max(speeds)
        r = e + s + FLOOR
        result["links"][link] = dict(
            lever_m=d["lever_m"][link],
            e_m=serialize(e),
            s_m=serialize(s),
            r_m=serialize(r),
            tau_s=serialize(tau),
            max_calibrated_speed_mps=min(
                min(v.values()) for v in supported_by_role.values()
            ),
            max_supported_mps_by_role=supported_by_role,
            tracking_max_supported_mps=float(lim_support[0]),
            stopping_max_supported_mps=float(lim_support[1]),
            multipliers=dict(zip(("e", "s", "tau"), factors[l].tolist())),
            training_maxima={
                k: [w.get((l, i, b)) for b in range(N)]
                for i, k in enumerate(("e", "s", "tau"))
            },
            trained_samples={
                k: counts[l, i].tolist() for i, k in enumerate(("e", "s", "tau"))
            },
            trained_trials={
                k: trials[l, i].tolist() for i, k in enumerate(("e", "s", "tau"))
            },
        )
        for i, k in enumerate(("e", "s", "tau")):
            for b in range(N):
                j = (l, i, b)
                value = vx[j]
                t = tables[j]
                wk = world.get(j, {})
                report.append(
                    dict(
                        link=link,
                        metric=k,
                        speed_upper=EDGES[b],
                        train_trials=trials[j],
                        train_samples=counts[j],
                        train_max=mx[j] if np.isfinite(mx[j]) else None,
                        validation_trials=vt[j],
                        validation_max=value if np.isfinite(value) else None,
                        calibrated=t if np.isfinite(t) else None,
                        multiplier=factors[l, i],
                        v1_training_witness=w.get(j, {}).get("trial"),
                        validation_witness=wk.get("trial"),
                        training_only_missing_borrowed=not np.isfinite(mx[j])
                        and np.isfinite(t),
                    )
                )
                if np.isfinite(value) and (not np.isfinite(t) or value > t + 1e-10):
                    violations.append(
                        dict(
                            link=link,
                            metric=k,
                            bin=b,
                            actual=float(value),
                            bound=float(t) if np.isfinite(t) else None,
                            witness=wk,
                        )
                    )
    save_csv(out / (version + "_bins.csv"), report)
    save_json(
        out / (version + "_validation.json"),
        dict(violating_strata=violations, fit_uses_validation=version == "v2"),
    )
    save_json(out / (version + "_brake_start.json"), result)
    return result, violations


def score(root, w, out, cohort, complete=True):
    co = out / cohort
    d = read(co / "design.json")
    paths = sorted((co / "trials").glob("*.json"))
    if complete and len(paths) != len(d["rows"]):
        raise ValueError("Incomplete physical cohort")
    limit = lambda items: [(root, w, out, cohort, p) for p in items]
    with ProcessPoolExecutor(max_workers=4) as ex:
        if cohort == "main" and complete:
            train_paths = [p for p in paths if read(p)["split"] == "train"]
            val_paths = [p for p in paths if read(p)["split"] == "validation"]
            trained = list(ex.map(measure, limit(train_paths), chunksize=3))
            sealed, _ = fit(out, d, trained, "v1")
            hash_before = sha(out / "v1_brake_start.json")
            receipt = out / "v1_training_freeze.json"
            if receipt.is_file() and read(receipt)["artifact_sha256"] != hash_before:
                raise ValueError("Frozen training-only artifact changed")
            if not receipt.exists():
                import time

                save_json(
                    receipt,
                    dict(
                        artifact_sha256=hash_before,
                        wall_ns=time.time_ns(),
                        training_trials=len(trained),
                        source_sha256=METHOD_SHA,
                        design_sha256=sha(co / "design.json"),
                        frozen_before_opening_validation_stratum_maxima=True,
                    ),
                )
            validated = list(ex.map(measure, limit(val_paths), chunksize=3))
            rec = trained + validated
        else:
            rec = list(ex.map(measure, limit(paths), chunksize=3))
    if not complete:
        return rec
    if cohort == "main":
        v1, over = fit(out, d, rec, "v1")
        if sha(out / "v1_brake_start.json") != hash_before:
            raise ValueError("Training-only result changed during validation")
        selected = "v1"
        outside = validate_domain(
            out / "v1_detailed_validation.json",
            v1,
            [r for r in rec if r["split"] == "validation"],
        )
        if over or outside["outside_speed_support_trials"]:
            v2, left = fit(out, d, rec, "v2")
            selected = "v2"
            if left:
                raise ValueError("Failed to cover measured refit calibration")
            validate_domain(
                out / "v2_calibration_recheck.json",
                v2,
                [r for r in rec if r["split"] == "validation"],
            )
        save_json(
            out / "brake_start_envelope.json",
            read(out / (selected + "_brake_start.json")),
        )
        save_json(
            out / "freeze.json",
            dict(
                selected=selected,
                file="brake_start_envelope.json",
                sha256=sha(out / "brake_start_envelope.json"),
                design_sha256=sha(co / "design.json"),
                main_trials=len(rec),
                source=METHOD_SHA,
            ),
        )
    if cohort != "main":
        frozen = read(out / "freeze.json")
        if sha(out / "brake_start_envelope.json") != frozen["sha256"]:
            raise ValueError("Changed prospective frozen envelope")
        validate_domain(
            out / (cohort + "_independent_validation.json"),
            read(out / "brake_start_envelope.json"),
            rec,
        )
    trial_summary(out, d, cohort, rec)
    return rec


def validate_domain(path, model, records):
    exceed = []
    uncovered = []
    strata = defaultdict(int)
    count = 0
    distinct = set()
    outside = set()
    outside_samples = defaultdict(int)
    for r in records:
        for link, data in r["links"].items():
            row = model["links"][link]
            for key in ["e", "s", "tau"]:
                table = row[key + ("_s" if key == "tau" else "_m")]
                for b, c in enumerate(data[key]):
                    if c["value"] is None:
                        continue
                    count += c["samples"]
                    if c["max_speed_mps"] > row["max_calibrated_speed_mps"] + 1e-10:
                        outside.add(r["index"])
                        outside_samples[(link, key)] += 1
                        uncovered.append(
                            dict(
                                index=r["index"],
                                kind=r["kind"],
                                link=link,
                                metric=key,
                                bin=b,
                                speed=c["max_speed_mps"],
                                calibrated=row["max_calibrated_speed_mps"],
                            )
                        )
                    if table[b] is None or c["value"] > table[b] + 1e-10:
                        distinct.add(r["index"])
                        strata[(link, key, b)] += 1
                        exceed.append(
                            dict(
                                index=r["index"],
                                kind=r["kind"],
                                link=link,
                                metric=key,
                                bin=b,
                                actual=c["value"],
                                witness=c["witness_ros_ns"],
                                bound=table[b],
                                role=c["role"],
                            )
                        )
    per_role = {}
    for r in records:
        for link, stats in r["links"].items():
            limits = model["links"][link]
            for metric, bins in stats.items():
                column = limits[metric + ("_s" if metric == "tau" else "_m")]
                for b, c in enumerate(bins):
                    for role, v in c.get("roles", {}).items():
                        k = (role, metric, link)
                        ev = per_role.setdefault(
                            k,
                            dict(
                                covered_observations=0,
                                exceeding_trial_strata=0,
                                unsupported_trial_strata=0,
                                outside_domain_strata=0,
                                worst_excess=None,
                            ),
                        )
                        n = v["samples"]
                        if column[b] is None:
                            ev["unsupported_trial_strata"] += 1
                        else:
                            excess = v["value"] - column[b]
                            ev["worst_excess"] = (
                                excess
                                if ev["worst_excess"] is None
                                else max(excess, ev["worst_excess"])
                            )
                            if excess > 1e-10:
                                ev["exceeding_trial_strata"] += 1
                            else:
                                ev["covered_observations"] += n
                        if (
                            v["max_speed_mps"]
                            > limits["max_calibrated_speed_mps"] + 1e-10
                        ):
                            ev["outside_domain_strata"] += 1
    detailed = [
        dict(role=k[0], metric=k[1], link=k[2], **v)
        for k, v in sorted(per_role.items())
    ]
    save_csv(path.with_suffix(".csv"), detailed)
    # Exact independent counts for each physical control cycle are computed
    # separately from maxima by trial. The same physical frame can be indexed
    # once for each of the four distinct online clock/query roles.
    cohort = "external" if records and records[0]["split"] == "external" else "main"
    if records and records[0]["split"] == "external":
        matches = [
            p
            for p in path.parent.iterdir()
            if p.is_dir() and (p / "sessions" / records[0]["session"]).is_dir()
        ]
        if len(matches) != 1:
            raise ValueError("Independent cohort identity ambiguous")
        cohort = matches[0].name
    exact = defaultdict(Counter)
    inside_trials = set()
    all_over = set()
    oor_trials = set()
    worst_examples = {}
    for trial in records:
        frames = path.parent / cohort / "cycles" / ("%04d.npz" % trial["index"])
        if sha(frames) != trial["cycle_evidence_sha256"]:
            raise ValueError("Changed cycle-level evidence")
        with np.load(frames) as whole:
            names = whole["links"].tolist()
            tracking = whole["e_upper_m"]
            for role in (
                "synchronous_physics",
                "latest_joint_header",
                "issued_reference",
                "signed_reference",
            ):
                speeds = whole["speed_" + role]
                for li, link in enumerate(names):
                    specs = model["links"][link]

                    def count_arrays(metric, values, query, times):
                        band = speed_bin(query)
                        bounds = np.asarray(
                            [
                                float(x) if x is not None else np.nan
                                for x in specs[
                                    metric + ("_s" if metric == "tau" else "_m")
                                ]
                            ]
                        )[band]
                        supported = (
                            query <= specs["max_calibrated_speed_mps"] + 1e-10
                        ) & np.isfinite(bounds)
                        exceeding = values > bounds + 1e-10
                        key = (role, metric, link)
                        ex = exact[key]
                        ex["observations"] += len(query)
                        ex["in_domain"] += int(supported.sum())
                        ex["outside_domain"] += int((~supported).sum())
                        ex["exceeding_in_domain"] += int(np.sum(exceeding & supported))
                        ex["exceeding_outside_domain"] += int(
                            np.sum(exceeding & ~supported)
                        )
                        if (~supported).any():
                            oor_trials.add(trial["index"])
                        if exceeding.any():
                            all_over.add(trial["index"])
                        if (exceeding & supported).any():
                            inside_trials.add(trial["index"])
                            ii = int(
                                np.argmax(np.where(supported, values - bounds, -np.inf))
                            )
                            previous = worst_examples.get(key)
                            if (
                                previous is None
                                or values[ii] - bounds[ii] > previous["excess"]
                            ):
                                worst_examples[key] = dict(
                                    trial=trial["index"],
                                    time_ns=int(times[ii]),
                                    value=float(values[ii]),
                                    bound=float(bounds[ii]),
                                    speed_mps=float(query[ii]),
                                    excess=float(values[ii] - bounds[ii]),
                                )

                    count_arrays("e", tracking[:, li], speeds[:, li], whole["t_ns"])
                    if trial["kind"] == "start":
                        continue
                    for metric in ("s", "tau"):
                        found = [
                            c["roles"][role]
                            for c in trial["links"][link][metric]
                            if role in c.get("roles", {})
                        ]
                        if len(found) != 1:
                            raise ValueError(
                                "Expected one measured brake speed per trial and role"
                            )
                        v = found[0]
                        count_arrays(
                            metric,
                            np.array([v["value"]]),
                            np.array([v["witness_speed_mps"]]),
                            np.array([v["witness_ros_ns"]]),
                        )
    exact_rows = [
        dict(
            role=k[0],
            metric=k[1],
            link=k[2],
            **{
                field: int(value.get(field, 0))
                for field in (
                    "observations",
                    "in_domain",
                    "outside_domain",
                    "exceeding_in_domain",
                    "exceeding_outside_domain",
                )
            },
        )
        for k, value in sorted(exact.items())
    ]
    save_csv(path.parent / (path.stem + "_cycles.csv"), exact_rows)
    data = dict(
        exact_cycle_and_trial_counts_by_velocity_role=exact_rows,
        in_domain_exceeding_trials=len(inside_trials),
        trials_with_any_index_outside_domain=len(oor_trials),
        worst_actual_in_domain_witnesses=[
            dict(role=k[0], metric=k[1], link=k[2], **v)
            for k, v in worst_examples.items()
        ],
        per_velocity_role=detailed,
        frozen_version=model["version"],
        trials=len(records),
        trial_link_role_metric_observations=count,
        outside_speed_support_trials=len(outside),
        outside_speed_support=uncovered,
        exceeding_trials=len(distinct),
        exceedances=exceed,
        tolerance_m_or_s=1e-10,
        exceedance_by_link_metric_bin=[
            dict(link=k[0], metric=k[1], bin=k[2], trials=v) for k, v in strata.items()
        ],
    )
    save_json(path, data)
    return data


def trial_summary(out, d, cohort, records):
    rows = []
    phases = []
    for r in sorted(records, key=lambda x: x["index"]):
        t = r["timings"]
        rows.append(
            {
                k: r[k]
                for k in (
                    "index",
                    "kind",
                    "split",
                    "pose",
                    "requested_tier",
                    "requested_peak_rad_s",
                    "feasible_peak_rad_s",
                    "measured_peak_rad_s",
                    "early_trigger_phase_s",
                    "raw_contact_pairs",
                    "plateau_ode_frames",
                    "qualified_plateau_ode_frames",
                    "physical_states",
                    "reference_samples",
                    "tracker_samples",
                    "maximum_control_gap_s",
                    "maximum_surface_displacement_bound_gap_m",
                    "q0_max_speed_rad_s",
                    "real_joint_check_max_q_rad",
                    "real_joint_check_max_v_rad_s",
                    "true_last_stop_over_threshold_then_settled_ns",
                    "input_trial_sha256",
                    "input_raw_npz_sha256",
                    "cycle_evidence_sha256",
                    "physics_slice_sha256",
                    "session",
                )
            }
        )
        rows[-1].update(t)
        for key, vec in r["pending"].items():
            if isinstance(vec, dict):
                rows[-1].update({key + "_" + stream: v for stream, v in vec.items()})
            else:
                rows[-1][key] = vec
        for link, stats in r["per_link_motion_phase"].items():
            for phase, v in stats.items():
                if v["samples"]:
                    phases.append(
                        dict(
                            index=r["index"],
                            kind=r["kind"],
                            split=r["split"],
                            link=link,
                            phase=phase,
                            **v,
                        )
                    )
    stationary = []
    comparison = defaultdict(list)
    for r in records:
        for link, stats in r["stationary"].items():
            for name in (
                "both_rest",
                "physical_rest_reference_moving",
                "physical_moving_reference_rest",
                "both_moving",
            ):
                v = stats[name]
                if v["samples"]:
                    comparison[(r["kind"], r["split"], link, name)].append(v)
            if r["kind"] != "start":
                trig = stats["trigger"]
                k = (
                    r["kind"],
                    r["split"],
                    link,
                    "stop_physical_"
                    + str(int(trig["physical_rest"]))
                    + "_signed_"
                    + str(int(trig["signed_reference_rest"])),
                )
                comparison[k].append(dict(samples=1, max_e_m=trig["full_s_m"]))
    for (kind, split, link, role), records_for_mode in sorted(comparison.items()):
        values = [v["max_e_m"] for v in records_for_mode]
        stationary.append(
            dict(
                kind=kind,
                split=split,
                link=link,
                speed_class=role,
                trials=len(records_for_mode),
                control_samples_or_stop_trials=sum(
                    v["samples"] for v in records_for_mode
                ),
                metric="s" if role.startswith("stop_") else "e",
                trial_max_p50_m=float(np.median(values)),
                trial_max_p99_m=float(np.percentile(values, 99)),
                maximum_m=max(values),
            )
        )
    save_csv(out / cohort / "stationary_and_moving_roles.csv", stationary)
    save_csv(out / cohort / "trial_evidence.csv", rows)
    save_csv(out / cohort / "tracking_motion_phases.csv", phases)
    summary = dict(
        classes={},
        trials_with_any_preexisting_nonzero_command_at_q0=sum(
            any(v > 1e-6 for v in r["pending"]["initial_commands_rad_s"].values())
            for r in records
        ),
        fully_physically_stationary_early_stops=sum(
            r["kind"] == "early_stop"
            and r["pending"]["trigger_true_max_dq_rad_s"] <= 1e-6
            for r in records
        ),
        fully_stationary_early_stops_with_nonzero_signed_reference=sum(
            r["kind"] == "early_stop"
            and r["pending"]["trigger_true_max_dq_rad_s"] <= 1e-6
            and r["pending"]["trigger_signed_reference_max_rad_s"] > 1e-6
            for r in records
        ),
        pose_count=len({r["pose"] for r in rows}),
        total=len(rows),
        kinematic_surface_resolution="continuous box, bounded cylinder rim with 32 vertices",
        max_observed_control_gap_s=max(r["maximum_control_gap_s"] for r in rows),
        max_geom_displacement_gap_m=max(
            r["maximum_surface_displacement_bound_gap_m"] for r in rows
        ),
        independent_physics_1ms=sum(r["physical_states"] for r in rows),
        actual_control_references=sum(r["reference_samples"] for r in rows),
        jointstate_against_ode_max_position_rad=max(
            r["real_joint_check_max_q_rad"] for r in rows
        ),
        jointstate_against_ode_max_velocity_rad_s=max(
            r["real_joint_check_max_v_rad_s"] for r in rows
        ),
    )
    for k in KINDS:
        subset = [r for r in rows if r["kind"] == k]
        summary["classes"][k] = dict(
            trials=len(subset),
            distinct_poses=len({r["pose"] for r in subset}),
            split=dict(Counter(r["split"] for r in subset)),
            tau_s_range=[
                min(r["tau_s"] for r in subset),
                max(r["tau_s"] for r in subset),
            ],
            actual_trigger_phase_range_s=[
                min(r["early_trigger_phase_s"] for r in subset),
                max(r["early_trigger_phase_s"] for r in subset),
            ],
            by_requested_tier=[
                dict(
                    requested=grp[0]["requested_peak_rad_s"],
                    count=len(grp),
                    planned_feasible_range=[
                        min(r["feasible_peak_rad_s"] for r in grp),
                        max(r["feasible_peak_rad_s"] for r in grp),
                    ],
                    physical_peak_range=[
                        min(r["measured_peak_rad_s"] for r in grp),
                        max(r["measured_peak_rad_s"] for r in grp),
                    ],
                )
                for grp in [
                    [r for r in subset if r["requested_tier"] == i] for i in range(5)
                ]
            ],
        )
    save_json(out / cohort / "measurement_summary.json", summary)
