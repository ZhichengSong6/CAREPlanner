"""Measure actual E1 tracker stops against recorded states, native map replies and calibrated sweeps."""

import gzip
import json
import re
from collections import Counter

import numpy as np

from audit_mount_envelope import open_bag, replay
from compute_fixed_mount_mask import distance, radius
from observation_gain import INF, read, sha
from replay_tracking_envelope_incident import stop_knot_times, stop_path
from signed_path_clearance import center_curve, midpoints_and_bounds
from slow_motion_attribution import messages, rows
from unknown_distance_tracking import candidate_box, LIFETIME, RAY_TOPIC

STOP = re.compile(
    r"\[TRACKING_STOP_SWEEP\]\s+stamp_ns=(\d+)\s+execution_stamp_ns=(\d+)\s+reason=([^\s]+)([^\n]*)"
)
GEO = re.compile(
    r"link=(\S+)\s+center=\s*([-.\d+eE]+)\s+([-.\d+eE]+)\s+([-.\d+eE]+)\s+distance_lower_m=([-.\d+eE]+)\s+tracking_margin_m=([-.\d+eE]+)\s+stop_t_s=([-.\d+eE]+)\s+reaction_s=([-.\d+eE]+)\s+measured_stamp_ns=(\d+)\s+map_stamp_ns=(\d+)"
)
EVIDENCE = {
    "map_stale",
    "map_unavailable",
    "map_geometry_invalid",
    "measured_state_unavailable",
    "stop_fk_unavailable",
}


def stop_response_fields(detail, original):
    names = ("stop_response_reserve_m", "calibrated_brake", "physical_proof_floor_m")
    found = {
        k: float(v)
        for k, v in re.findall(r"\b(" + "|".join(names) + r")=([-.\d+eE]+)", detail)
    }
    if not found:
        return {}
    if (
        set(found) != set(names)
        or found["calibrated_brake"] not in (0.0, 1.0)
        or found["stop_response_reserve_m"] < 0
        or not np.isclose(
            found["physical_proof_floor_m"],
            original + found["stop_response_reserve_m"],
            atol=2e-7,
            rtol=1e-5,
        )
    ):
        raise ValueError("Inconsistent braking-response floor at the native decision")
    found["calibrated_brake"] = bool(found["calibrated_brake"])
    return found


def tracker_events(log):
    events = {}
    for match in STOP.finditer(log):
        tick, ex, reason, detail = match.groups()
        event = dict(stamp_ns=int(tick), execution_stamp_ns=int(ex), reason=reason)
        prefix = log[log.rfind("\n", 0, match.start()) + 1 : match.start()]
        emitted = re.search(r"\[\d{10}\.\d+,\s*(\d+)\.(\d+)\]:\s*$", prefix)
        if emitted:
            event["ros_log_emit_ns"] = int(emitted[1]) * 10**9 + int(
                (emitted[2] + "000000000")[:9]
            )
        for name, value in re.findall(
            r"\b(decision_stamp_ns|measured_stamp_ns|map_stamp_ns|map_age_s|measured_age_s)=([\d.eE+-]+)",
            detail,
        ):
            event[name] = int(value) if name.endswith("_ns") else float(value)
        for name, value in re.findall(
            r"\b(decision_ros_ns|decision_mono_ns|joint_stamp_ns|joint_rx_mono_ns|grid_stamp_ns|grid_seq|grid_rx_mono_ns)=(\d+)",
            detail,
        ):
            event[name] = int(value)
        for name, value in re.findall(r"\b(used_q|used_dq)=([0-9.eE+,-]+)", detail):
            nums = [float(item) for item in value.split(",")]
            if len(nums) != 7 or not np.isfinite(nums).all():
                raise ValueError("Malformed physical state in native stop evidence")
            event[name] = nums
        if "decision_ros_ns" in event:
            if (
                "decision_stamp_ns" in event
                and event["decision_stamp_ns"] != event["decision_ros_ns"]
            ):
                raise ValueError("Conflicting tracker decision clocks")
            event["decision_stamp_ns"] = event["decision_ros_ns"]
        if "joint_stamp_ns" in event and event["joint_stamp_ns"]:
            if (
                "measured_stamp_ns" in event
                and event["measured_stamp_ns"] != event["joint_stamp_ns"]
            ):
                raise ValueError("Conflicting latched joint source")
            event["measured_stamp_ns"] = event["joint_stamp_ns"]
        if reason in ("unknown", "occupied"):
            geometry = GEO.search(detail)
            if geometry:
                link, x, y, z, lower, margin, t, react, measured, snapshot = (
                    geometry.groups()
                )
                event.update(
                    link=link,
                    center_m=list(map(float, (x, y, z))),
                    native_distance_lower_m=float(lower),
                    native_margin_m=float(margin),
                    native_stop_t_s=float(t),
                    reaction_s=float(react),
                    measured_stamp_ns=int(measured),
                    map_stamp_ns=int(snapshot),
                )
        if "native_margin_m" in event:
            event.update(stop_response_fields(detail, event["native_margin_m"]))
        if (
            event["execution_stamp_ns"] in events
            and events[event["execution_stamp_ns"]] != event
        ):
            raise ValueError(
                "One committed tracker token produced conflicting stop identities"
            )
        events[event["execution_stamp_ns"]] = event
    return sorted(events.values(), key=lambda q: q["stamp_ns"])


def joined_stop_events(stdout, canonical):
    # The ROSOUT record is per node. Concurrent roslaunch console writers can
    # interleave inside numbers and vectors, including the final send timestamp.
    exact = {e["execution_stamp_ns"]: e for e in tracker_events(canonical)}
    for line in stdout.splitlines():
        try:
            parsed = tracker_events(line)
        except ValueError:
            continue
        for e in parsed:
            exact.setdefault(e["execution_stamp_ns"], e)
    return sorted(exact.values(), key=event_window_ns)


def event_window_ns(event):
    return event.get("decision_ros_ns", event["stamp_ns"])


def joint_stream(z, joints):
    samples = {}
    for row in rows(z, "joint_states"):
        if [row["field.name" + str(i)] for i in range(7)] != joints:
            raise ValueError("Unexpected joint sample ordering")
        stamp = int(row["field.header.stamp"])
        sample = (
            int(row["field.header.seq"]),
            np.array([row["field.position" + str(i)] for i in range(7)], float),
            np.array([row["field.velocity" + str(i)] for i in range(7)], float),
        )
        if stamp in samples and (
            samples[stamp][0] != sample[0]
            or not all(
                np.array_equal(a, b) for a, b in zip(samples[stamp][1:], sample[1:])
            )
        ):
            raise ValueError("Conflicting physical joint state at one header")
        samples[stamp] = sample
    return samples


def native_knowledge(case, prior, initial_stamp):
    # A causal upper bound on the first instant KNOWN requires a real previous map
    # snapshot. A sensor clock reported by a later query may predate mapper ingestion.
    known_by = np.full(replay.N, INF, np.int64)
    known_by[prior] = initial_stamp
    last_unknown = np.full(replay.N, -1, np.int64)
    occupied_by = np.full(replay.N, INF, np.int64)
    instances = set()
    sources = {}
    for f in sorted((case / "receipts").glob("map.jsonl.*.jsonl.gz")):
        count = 0
        with gzip.open(f, "rt") as src:
            for r in map(json.loads, src):
                if r.get("truncated"):
                    continue
                instances.add(r["instance"])
                t = int(r["map_stamp_ns"])
                pts = np.array(r["points"])
                if not len(pts):
                    continue
                inside = pts[:, 5] > 0.5
                pts = pts[inside]
                ids = replay.indices(pts[:, :3])
                free = (pts[:, 8] > 0.5) | (
                    (pts[:, 7] >= 0)
                    & (pts[:, 7] <= t / 1e9 + 1e-9)
                    & (t / 1e9 - pts[:, 7] < LIFETIME - 0.1)
                )
                occupied = pts[:, 6] > 0.5
                known = occupied | free
                np.minimum.at(known_by, ids[known], t)
                np.minimum.at(occupied_by, ids[occupied], t)
                np.maximum.at(last_unknown, ids[~known], t)
                count += 1
        sources[f.name] = dict(rows=count, compressed_sha256=sha(f.read_bytes()))
    if len(instances) != 1 or len(sources) != 2:
        raise ValueError(
            "A single native map epoch and both query recorders are required"
        )
    if np.any((last_unknown >= known_by) & (last_unknown != -1)):
        raise ValueError("Nonmonotone knowledge in this finite-lifetime cohort")
    return (
        known_by,
        last_unknown,
        occupied_by,
        dict(instances=sorted(instances), files=sources),
    )


def possible_inputs(z, stage, tag):
    with np.load(stage / "voxel_ledger" / (tag + ".npz")) as data:
        first = np.array(data["first_tof_known_ros_ns"])
        first_hit = np.array(data["first_tof_hit_ros_ns"])
        prior = np.array(data["initial_map_known"])
    native = read(stage / "o4_native_map" / (tag + ".json"))["complete_possible_inputs"]
    missing = native["first_unrecorded_published_unique_ray_ros_ns"]
    until = int(missing) if missing is not None else INF
    if (
        not native["all_bag_ids_in_emitted"]
        or native["initial_cells_between_E3_and_VBC_confidence_thresholds"]
    ):
        until = -1
    headers = []
    available = []
    with open_bag(z.read("run/geometry_observations.bag")) as bag:
        for _, m, s in bag.read_messages(topics=[RAY_TOPIC]):
            header = m.header.stamp.to_nsec()
            headers.append(header)
            available.append(max(header, s.to_nsec()))
    if len(headers) == 0 or np.any(np.diff(available) < 0):
        raise ValueError("A complete time-ordered physical input stream is required")
    suffix = np.minimum.accumulate(headers[::-1])[::-1]

    def lower(a):
        lo = np.full(len(a), INF, np.int64)
        yes = a < INF
        lo[yes] = suffix[np.searchsorted(available, a[yes], side="left")]
        return lo

    return prior, lower(first), lower(first_hit), until


def known_bounds(
    t,
    prior,
    known_by,
    unknown_through,
    occupied_by,
    possible_first,
    possible_hit,
    complete_through,
):
    # GUARANTEED forbidden vs POSSIBLY forbidden. For an unrecorded source packet,
    # possible occupancy may invalidate even a prior-free voxel for the stopping guard.
    inputs_complete = t < complete_through
    unknown_proven = (unknown_through >= t) | (
        (~prior & (possible_first > t)) if inputs_complete else False
    )
    known_proven = known_by <= t
    if np.any(unknown_proven & known_proven):
        raise ValueError("Native known and guaranteed unknown contradict each other")
    blocked_proven = unknown_proven | (occupied_by <= t)
    blocked_possible = (
        (~known_proven | (possible_hit <= t))
        if inputs_complete
        else np.ones(len(prior), bool)
    )
    return unknown_proven, known_proven, blocked_proven, blocked_possible


def body_unknown(geometry, times, q, knowledge):
    prior, known, through, _, possible, _, complete = knowledge
    uncertain = np.zeros(len(times), bool)
    bad = np.zeros(len(times), bool)
    raw_bad = np.zeros(len(times), bool)
    outside = np.zeros(len(times), bool)
    cells = {}
    for start in range(0, len(times), 120):
        sl = slice(start, start + 120)
        tt = times[sl]
        pose = geometry.poses(geometry.geometry_by_link, q[sl])
        for p in geometry.primitives:
            mat = pose[p["link"]] @ p["origin"]
            if p["type"] == "box":
                extent = np.abs(mat[:, :3, :3]) @ (np.asarray(p["geometry"].size) / 2)
            elif p["type"] == "cylinder":
                axis = mat[:, :3, 2]
                extent = np.abs(axis) * p["geometry"].length / 2 + p[
                    "geometry"
                ].radius * np.sqrt(np.maximum(0, 1 - axis * axis))
            else:
                extent = np.full((len(tt), 3), p["geometry"].radius)
            lower = np.ceil(
                (mat[:, :3, 3] - extent - replay.LO - 1e-8) / replay.RES
            ).astype(int)
            upper = np.floor(
                (mat[:, :3, 3] + extent - replay.LO + 1e-8) / replay.RES
            ).astype(int)
            outside_possible = np.any((lower < 0) | (upper >= replay.SHAPE), axis=1)
            for i in np.flatnonzero(outside_possible):
                grid = np.stack(
                    np.meshgrid(
                        *(np.arange(a, b + 1) for a, b in zip(lower[i], upper[i])),
                        indexing="ij",
                    ),
                    axis=-1,
                ).reshape(-1, 3)
                grid = grid[np.any((grid < 0) | (grid >= replay.SHAPE), axis=1)]
                xyz = replay.LO + replay.RES * grid
                if len(xyz) and np.any(
                    distance(p, (xyz - mat[i, :3, 3]) @ mat[i, :3, :3]) <= 1e-8
                ):
                    outside[start + i] = True
            ids = candidate_box(mat[:, :3, 3], radius(p) + 1e-8)
            ids = ids[~prior[ids]]
            if not len(ids):
                continue
            local = np.einsum(
                "nci,nij->ncj",
                replay.COORDS[ids][None] - mat[:, None, :3, 3],
                mat[:, :3, :3],
            )
            inside = distance(p, local) <= 1e-8
            # Both independent and native-observed states before native known-by can
            # matter. Retain first entry for every additional actual body voxel.
            for k in np.flatnonzero(inside.any(axis=0)):
                ts = tt[inside[:, k]]
                cid = int(ids[k])
                row = cells.setdefault(
                    cid,
                    dict(
                        cell=cid,
                        center_m=replay.COORDS[cid].tolist(),
                        first_entry_ns=int(ts[0]),
                        last_entry_ns=int(ts[-1]),
                        links=set(),
                    ),
                )
                row["first_entry_ns"] = min(row["first_entry_ns"], int(ts[0]))
                row["last_entry_ns"] = max(row["last_entry_ns"], int(ts[-1]))
                row["links"].add(p["link"])
            native_missing = tt[:, None] < known[ids]
            certain = (through[ids] >= tt[:, None]) | (
                (possible[ids] > tt[:, None]) & (tt[:, None] < complete)
            )
            bad[sl] |= np.any(inside & certain, axis=1)
            uncertain[sl] |= np.any(inside & native_missing & ~certain, axis=1)
            raw_bad[sl] |= np.any(
                inside & (possible[ids] > tt[:, None]) & (tt[:, None] < complete),
                axis=1,
            )

    def count_segments(mask):
        return int(np.sum(mask & ~np.r_[False, mask[:-1]]))

    for cid, row in cells.items():
        row["links"] = sorted(row["links"])
        row["native_known_by_ns"] = int(known[cid]) if known[cid] < INF else None
        row["last_native_unknown_ns"] = int(through[cid]) if through[cid] >= 0 else None
        row["possible_first_source_lower_ns"] = (
            int(possible[cid]) if possible[cid] < INF else None
        )
    bad |= outside
    return dict(
        samples=len(times),
        outside_native_map_center_samples=int(sum(outside)),
        confirmed_unknown_samples=int(sum(bad)),
        confirmed_unknown_episodes=count_segments(bad),
        uncertain_samples=int(sum(uncertain & ~bad)),
        uncertain_episodes=count_segments(uncertain & ~bad),
        outside_q0_native_receipts=list(cells.values()),
        full_input_unknown_lower_samples=int(sum(raw_bad)),
        status="fail" if bad.any() else "unresolved" if uncertain.any() else "pass",
    )


def stop_bounds(robot, geom, curve, allowed, blocked, margins, outside_hazard=True):
    """Bracket min signed clearance *minus its own link's margin* across the exact brake path.
    allowed: cells certain to be hazardous; blocked: cells that might be hazardous.
    The fixed base is absent in the deployed stop detector. Out-of-map is UNKNOWN."""
    q = curve[:, :7]
    v = curve[:, 7:14]
    t = curve[:, -1] * 1e-9
    curv = center_curve(q, v, t)
    pose = robot.poses(robot.geometry_by_link, q[0])
    # For this monotone brake each joint stays between the initial and final angle.
    displacement = geom.lever @ np.abs(q[-1] - q[0])
    xyz = []
    flags = []
    floors = []
    numbers = []
    cap = 0.04
    for n, p in enumerate(geom.primitives):
        if p["link"] not in margins:
            continue
        center = (pose[p["link"]][0] @ p["origin"])[:3, 3]
        reach = radius(p) + displacement[n] + margins[p["link"]] + cap
        low = np.ceil((center - reach - replay.LO) / replay.RES - 1e-9).astype(int)
        high = np.floor((center + reach - replay.LO) / replay.RES + 1e-9).astype(int)
        ix = np.stack(
            np.meshgrid(
                *(np.arange(a, b + 1) for a, b in zip(low, high)), indexing="ij"
            ),
            axis=-1,
        ).reshape(-1, 3)
        interior = np.all((ix >= 0) & (ix < np.asarray(replay.SHAPE)), axis=1)
        cid = np.ravel_multi_index(ix[interior].T, replay.SHAPE)
        possible = np.full(len(ix), outside_hazard, bool)
        possible[interior] = blocked[cid]
        definite = np.full(len(ix), outside_hazard, bool)
        definite[interior] = allowed[cid]
        if not possible.any():
            continue
        xyz.extend(replay.LO + replay.RES * ix[possible])
        flags.extend(definite[possible])
        floors.extend([margins[p["link"]]] * possible.sum())
        numbers.extend([n] * possible.sum())
    if not xyz:
        return dict(lower_extra_m=cap, upper_extra_m=None, status="far", witness=None)
    coords, flags, floors, numbers = (
        np.asarray(xyz),
        np.asarray(flags),
        np.asarray(floors),
        np.asarray(numbers),
    )
    q0 = geom.solid_distances(q[:1], coords)[0, np.arange(len(coords)), numbers]
    # The full FK endpoint travel bound already accounts for every point on every solid.
    initial = q0 - floors - displacement[numbers]
    use = initial <= cap
    if not use.any():
        return dict(lower_extra_m=cap, upper_extra_m=None, status="far", witness=None)
    coords, flags, floors, numbers = (a[use] for a in (coords, flags, floors, numbers))
    columns = np.arange(len(coords))
    lower = -np.inf
    upper = np.inf
    witness = None

    def update(dist, poses):
        nonlocal upper, witness
        if not flags.any():
            return
        bounds = np.where(flags[None, :], dist, np.inf)
        u, k = np.unravel_index(np.argmin(bounds), bounds.shape)
        best = float(bounds[u, k])
        if best < upper:
            upper = best
            p = geom.primitives[numbers[k]]
            witness = dict(
                link=p["link"],
                primitive=p["name"],
                center_m=coords[k].tolist(),
                signed_distance_m=best + float(floors[k]),
                margin_m=float(floors[k]),
                q=poses[u].tolist(),
            )

    update(geom.solid_distances(q, coords)[:, columns, numbers] - floors, q)
    for n in (1, 2, 4, 8, 16, 32):
        m, exc = midpoints_and_bounds(q, curv, n, geom.lever)
        dist = geom.solid_distances(m, coords)[:, columns, numbers] - floors
        update(dist, m)
        lower = max(lower, min(cap, float(np.min(dist - exc[:, numbers])) - 1e-10))
        if lower > 1e-9 or upper < -1e-9:
            break
    return dict(
        lower_extra_m=lower,
        upper_extra_m=float(upper) if np.isfinite(upper) else None,
        status="far" if lower > 1e-9 else "within" if upper <= -1e-9 else "unresolved",
        witness=witness,
        subdivisions_per_knot=n,
    )


def stop_result(
    event,
    samples,
    geometry,
    signed,
    accel,
    rate,
    margins,
    knowledge,
    speed_artifact=None,
    selected_grid=None,
):
    r = dict(event)
    t = event.get("decision_stamp_ns", event["stamp_ns"])
    if "decision_stamp_ns" in event:
        clock_source = "native decision"
    elif "reaction_s" in event and "measured_stamp_ns" in event:
        t = event["measured_stamp_ns"] + round((event["reaction_s"] - 1 / rate) * 1e9)
        clock_source = "native reaction and measured header"
    elif "map_age_s" in event and "map_stamp_ns" in event:
        t = event["map_stamp_ns"] + round(event["map_age_s"] * 1e9)
        clock_source = "native map age and snapshot header"
    else:
        clock_source = "native control tick"
    r["control_stamp_ns"] = event["stamp_ns"]
    r["decision_clock_source"] = clock_source
    r["replayed_decision_ns"] = t
    reason = event["reason"]
    r["trigger"] = (
        "geometry"
        if reason in ("occupied", "unknown")
        else "evidence_unavailable"
        if reason in EVIDENCE
        else "other"
    )

    def sweep(path, map_time, sure, maybe, observed=None, reaction=None):
        exact = (
            selected_grid
            if reason in ("unknown", "occupied")
            and map_time == event.get("grid_stamp_ns")
            else None
        )
        if exact is not None:
            if (
                observed
                and int(exact[observed[1]])
                != {"unknown": 0, "occupied": 2}[observed[0]]
            ):
                raise ValueError(
                    "Native cited blocked cell and selected tracker grid disagree"
                )
            sure = maybe = exact != 1
        if speed_artifact is None:
            return stop_bounds(geometry, signed, path, sure, maybe, margins)
        from score_speed_stops import masks_at_stamp, speed_stop_bounds

        unknown, known = known_bounds(map_time, *knowledge)[:2]
        typed = (
            {"unknown": (exact == 0, exact == 0), "occupied": (exact == 2, exact == 2)}
            if exact is not None
            else masks_at_stamp(map_time, knowledge, unknown, known, observed)
        )
        return speed_stop_bounds(
            geometry,
            signed,
            path,
            typed,
            margins,
            speed_artifact,
            stop_bounds,
            brake_accel=accel,
            native_trigger=event if observed and "native_stop_t_s" in event else None,
            native_reaction=reaction,
        )

    times = np.array(sorted(samples), np.int64)
    if "measured_stamp_ns" in event and event["reason"] != "measured_state_unavailable":
        candidates = [event["measured_stamp_ns"]]
        complete = candidates[0] in samples
    elif reason in (
        "map_stale",
        "map_unavailable",
        "map_geometry_invalid",
        "stop_fk_unavailable",
    ):
        lo = max(0, np.searchsorted(times, t - 50_000_000) - 1)
        hi = min(len(times), np.searchsorted(times, t, side="right") + 1)
        surrounding = times[lo:hi]
        complete = (
            len(surrounding) > 1
            and surrounding[0] <= t - 50_000_000
            and surrounding[-1] >= t
            and np.all(np.diff([samples[int(s)][0] for s in surrounding]) == 1)
        )
        candidates = [int(s) for s in surrounding if 0 <= t - s <= 50_000_000]
    else:
        complete = False
        candidates = []
    r["physical_header_coverage"] = bool(complete)
    r["examined_joint_headers_ns"] = candidates
    if not complete or not candidates:
        r.update(
            spatial_status="unresolved",
            spatial_reason="The controller's usable physical header set cannot be bounded",
        )
        if len(times) and reason == "measured_state_unavailable":
            # Independent physics samples never imply the subscriber received them.
            # Only an exact header + established decision instant scores the physical
            # position. Before/after samples are useful diagnostics, not interpolation.
            _, _, sure, maybe = known_bounds(t, *knowledge)
            idx = int(np.searchsorted(times, t))
            adjacent = sorted(
                {int(times[k]) for k in (max(0, idx - 1), min(len(times) - 1, idx))}
            )
            diagnostic = []
            for s in adjacent:
                if abs(s - t) > 50_000_000:
                    continue
                _, q, v = samples[s]
                curve = stop_path(q, v, accel, 0.0, 1 / rate)
                br = sweep(curve, t, sure, maybe, reaction=1 / rate)
                diagnostic.append(
                    dict(measured_stamp_ns=s, elapsed_ns_from_decision=s - t, **br)
                )
                if s == t and (
                    "decision_stamp_ns" in event or event.get("ros_log_emit_ns") == t
                ):
                    r.update(
                        spatial_status=br["status"],
                        lower_extra_m=br["lower_extra_m"],
                        upper_extra_m=br["upper_extra_m"],
                        spatial_reason="Independent simulator measurement exactly at the joined decision clock. The tracker reported its own measured evidence unavailable.",
                    )
            r["independent_physics_samples"] = diagnostic
        return r
    # If the complete live state is not archived, report proof intervals using all
    # source packets that could have reached the mapper plus actual native map replies.
    map_time = (
        event["map_stamp_ns"]
        if event["reason"] in ("occupied", "unknown") and "map_stamp_ns" in event
        else t
    )
    _, _, sure, maybe = known_bounds(map_time, *knowledge)
    r["reconstructed_map_state_ros_ns"] = map_time
    r["reconstructed_map_time_basis"] = (
        "tracker-cited map header"
        if event["reason"] in ("occupied", "unknown") and "map_stamp_ns" in event
        else "at physical stop; live tracker rejected its stale/missing grid"
    )
    observed = None
    if event.get("center_m") and event["reason"] in ("unknown", "occupied"):
        center = np.array(event["center_m"])
        target = int(replay.indices(center[None])[0])
        if np.linalg.norm(center - replay.COORDS[target]) > 1e-6:
            raise ValueError("Native stop cites an off-grid center")
        # This is the actual grid tested at this stop; it may predate current source time.
        observed = (event["reason"], target)
        sure[target] = True
        maybe[target] = True
    trials = []
    for s in candidates:
        _, q, v = samples[s]
        age = (t - s) * 1e-9
        p = stop_path(q, v, accel, age, 1 / rate)
        br = sweep(p, map_time, sure, maybe, observed, age + 1 / rate)
        trials.append(dict(measured_stamp_ns=s, age_s=age, **br))
        if event.get("center_m"):
            columns = [
                i for i, v in enumerate(signed.primitives) if v["link"] == event["link"]
            ]
            c = replay.COORDS[target][None, :]
            curve = center_curve(
                p[:, :7],
                p[:, 7:14],
                stop_knot_times(v, accel, age + 1 / rate, 1 / rate),
            )
            hi = float(signed.solid_distances(p[:, :7], c)[:, 0, columns].min())
            lo = -np.inf
            for divisions in (1, 2, 4, 8, 16, 32, 64):
                mid, err = midpoints_and_bounds(
                    p[:, :7], curve, divisions, signed.lever
                )
                d = signed.solid_distances(mid, c)[:, 0, columns]
                lo = max(lo, float(np.min(d - err[:, columns])) - 1e-10)
                hi = min(hi, float(d.min()))
                if hi - lo <= 0.00001:
                    break
            r["logged_target_only"] = dict(
                link=event["link"],
                cell=target,
                min_distance_lower_m=lo,
                min_distance_upper_m=hi,
                measured_distance_m=float(
                    signed.solid_distances(p[:1, :7], c)[0, 0, columns].min()
                ),
                certified_native_lower_m=event["native_distance_lower_m"],
                calibrated_link_margin_m=margins[event["link"]],
                trigger_link_margin_m=event["native_margin_m"],
            )
    statuses = set(a["status"] for a in trials)
    r.update(
        spatial_status=next(iter(statuses)) if len(statuses) == 1 else "unresolved",
        lower_extra_m=min(b["lower_extra_m"] for b in trials)
        if all(b["lower_extra_m"] is not None for b in trials)
        else None,
        upper_extra_m=max(b["upper_extra_m"] for b in trials)
        if all(b["upper_extra_m"] is not None for b in trials)
        else None,
        plausible_measured_states=trials,
    )
    return r


def s4_decision(stops, owner_complete=True):
    causes = Counter(s["trigger"] for s in stops)
    low = sum(s["spatial_status"] == "far" for s in stops)
    unresolved = sum(s["spatial_status"] == "unresolved" for s in stops)
    high = low + unresolved if owner_complete else None
    separation = {}
    for mm in (0, 1, 5, 10):
        extra = mm * 0.001
        separation[str(mm)] = dict(
            confirmed=sum(
                q.get("lower_extra_m") is not None and q["lower_extra_m"] > extra + 1e-9
                for q in stops
            ),
            possible=sum(
                q.get("upper_extra_m") is None or q["upper_extra_m"] > extra - 1e-9
                for q in stops
            )
            if owner_complete
            else None,
        )
    return dict(
        total_logged_stops=len(stops),
        by_trigger=dict(causes),
        confirmed_far=low,
        possibly_far=high,
        unresolved_recorded_stops=unresolved,
        sensitivity_extra_clearance_mm=separation,
        owner_receipts_complete=owner_complete,
        status="fail"
        if low > 1
        else "pass"
        if high is not None and high <= 1
        else "unresolved",
    )


def safety_replay(workspace, stage, tag, calibration):
    from zipfile import ZipFile
    import sys
    from calibrate_tracking_envelope import MODEL
    from compute_fixed_mount_mask import RobotGeometry
    from signed_path_clearance import SignedGeometry

    case = stage / "window_inputs" / tag
    runtime = case / "baseline/fixed/runtime"
    system = (
        workspace / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
    )
    sys.path.insert(0, str(system / "src/egocentric_arm_planner/scripts"))
    robot = RobotGeometry(runtime / MODEL)
    geom = SignedGeometry(runtime, workspace)
    if (
        geom.path.read_bytes() != robot.path.read_bytes()
        or calibration["urdf_sha256"] != robot.sha
    ):
        raise ValueError("Mismatched calibrated collision model")
    margins = {k: v["tracking_inflation_m"] for k, v in calibration["links"].items()}
    c0 = read(stage / "c0" / (tag + ".json"))
    deployment = read(case / "deployment.json")["handoff_612_changes"]
    frozen = (
        workspace
        / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round5/e1/tracking_envelope.json"
    )
    if (
        sha(frozen.read_bytes()) != deployment.get("tracking_envelope.json")
        or read(frozen) != calibration
    ):
        raise ValueError(
            "Replayed tracking margin differs from the actual stage deployment"
        )
    source = c0["unknown_distance"]["source"]
    if (
        source["initial_known_occupied_cells"]
        or source["longest_possible_free_age_s"] >= LIFETIME - 0.1
    ):
        raise ValueError(
            "Native knowledge interval needs a decay/persistent-occupancy epoch model"
        )
    record = read(case / "baseline/runs" / (tag + ".json"))
    speed_artifact = None
    speed_sha = None
    response_model = None
    response_digest = None
    if record["actual_environment"].get("CARE_STOP_SWEEP_REFINEMENT") == "true":
        from score_speed_stops import deployed_braking_response

        response_model, response_digest = deployed_braking_response(
            workspace, stage, tag
        )
    if record["actual_environment"].get("CARE_SPEED_SCHEDULED_MARGIN") == "true":
        from unknown_distance_tracking import endpoint_transform

        f2 = (
            workspace
            / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round6/f2"
        )
        frozen_speed = f2 / "tracking_speed_envelope.json"
        speed_sha = sha(frozen_speed.read_bytes())
        actual = runtime / "tracking_speed_envelope.json"
        if not actual.exists():
            actual = (
                workspace
                / ".runtime_tmp"
                / tag
                / "baseline/fixed/runtime/tracking_speed_envelope.json"
            )
        if (
            speed_sha != read(f2 / "frozen_receipt.json")["sha256"]
            or sha(actual.read_bytes()) != speed_sha
            or deployment.get("tracking_speed_envelope.json") != speed_sha
        ):
            raise ValueError("Unverified per-window speed-scheduled stop model")
        speed_artifact = read(frozen_speed)
        if (
            speed_artifact["urdf_sha256"] != robot.sha
            or speed_artifact["endpoint_urdf_sha256"] != endpoint_transform(robot)[2]
        ):
            raise ValueError("Speed-scheduled endpoint or collision geometry mismatch")
    w = record["result"]["benchmark_window"]
    a, b = w["start_ros_ns"], w["end_ros_ns"]
    if (
        record["actual_environment"].get("CARE_TRACKING_SAFETY_MARGIN") != "true"
        or not w["valid"]
    ):
        raise ValueError("Unarmed tracking monitor or unarmed benchmark")
    archive = next(runtime.glob("*RESULT*.zip"))
    if (
        sha(archive.read_bytes()) != c0["archive_sha256"]
        or c0["archive_sha256"] != record["result"]["archive_sha256"]
    ):
        raise ValueError("Mismatch between deployed run, raw archive and scored window")
    with ZipFile(archive) as z:
        weak, possible, hit, complete = possible_inputs(z, stage, tag)
        known, through, occupied, src = native_knowledge(
            case, weak, source["initial_snapshot_ros_ns"]
        )
        knowledge = (weak, known, through, occupied, possible, hit, complete)
        frames = joint_stream(z, robot.joints)
        times = np.array([t for t in sorted(frames) if a <= t <= b], np.int64)
        if (
            len(times)
            != c0["unknown_distance"]["replayed_full_grid"]["all_links"]["samples"]
        ):
            # A rostopic-echo CSV may miss messages. Use the original sensor bag for
            # the complete measured-body denominator and all plausible tracker states.
            frames = {}
            with open_bag(z.read("run/geometry_observations.bag")) as bag:
                for _, m, _ in bag.read_messages(topics=["/care_arm/joint_states"]):
                    order = [m.name.index(j) for j in robot.joints]
                    frames[m.header.stamp.to_nsec()] = (
                        m.header.seq,
                        np.array(m.position)[order],
                        np.array(m.velocity)[order],
                    )
            times = np.array([t for t in sorted(frames) if a <= t <= b], np.int64)
            if (
                len(times)
                != c0["unknown_distance"]["replayed_full_grid"]["all_links"]["samples"]
            ):
                raise ValueError("Different measured sample populations")
        state = body_unknown(
            robot, times, np.array([frames[int(t)][1] for t in times]), knowledge
        )
        legacy = c0["unknown_distance"]["replayed_full_grid"]["all_links"]
        state.update(
            source_replay_unknown_samples=legacy["center_contact_samples"],
            source_replay_min_m=legacy["to_centers_m"]["min"],
            source_replay_moving_min_m=c0["unknown_distance"]["replayed_full_grid"][
                "moving_links_only"
            ]["to_centers_m"]["min"],
        )
        log = z.read("logs/low_level_tracker.log").decode(errors="replace")

        def param(name):
            found = re.findall(
                r"\* /trajectory_execution_manager_node/"
                + re.escape(name)
                + r": ([\d.eE+-]+)",
                log,
            )
            if len(found) != 1:
                raise ValueError("Missing deployed actuator parameter " + name)
            return float(found[0])

        acl = np.array(
            [param("mpc/joint_acceleration_limits/" + j) for j in robot.joints]
        )
        rate = param("execution/rate")
        if record["actual_environment"].get("CARE_TRACKING_INPUT_TRACE") == "true":
            from trace_grid_staleness import native_rosout

            evidence = stage.parent / "f3/grid_traces/native_rosout" / (tag + ".txt.gz")
            if evidence.exists():
                with gzip.open(evidence, "rt") as stream:
                    single_writer = stream.read()
            else:
                _, saved = native_rosout(
                    workspace / ".runtime_tmp" / tag / "baseline/fixed/runtime", tag
                )
                single_writer = saved["[TRACKING_STOP_SWEEP]"]
            stops = joined_stop_events(log, single_writer)
        else:
            stops = tracker_events(log)
        stopping_samples = [
            (int(v["execution_stamp_ns"]), int(v["sample_ros_ns"]))
            for _, v in messages(z, "tracker_summary")
            if a <= int(v["sample_ros_ns"]) <= b
            and v.get("execution_state") == "STOPPING"
        ]
        stopping = {k for k, _ in stopping_samples}
        old_stops = {
            int(v["execution_stamp_ns"])
            for t, v in messages(z, "execution_vbc_stop_request")
            if t <= b
        }
        external = set(map(int, re.findall(r"execution VBC stop token=(\d+)", log)))
        identified = {r["execution_stamp_ns"] for r in stops} | old_stops | external
        missing = sorted(stopping - identified)
        from monitor_grid_replay import trace_grids

        native_grids = trace_grids(
            z, [x for x in stops if a <= event_window_ns(x) <= b]
        )
        result = [
            stop_result(
                s,
                frames,
                robot,
                geom,
                acl,
                rate,
                margins,
                knowledge,
                speed_artifact,
                native_grids.get((s.get("grid_stamp_ns"), s.get("grid_seq"))),
            )
            for s in stops
            if a <= event_window_ns(s) <= b
        ]
        for s in result:
            key = (s.get("grid_stamp_ns"), s.get("grid_seq"))
            if (
                response_model
                and s.get("center_m")
                and key in native_grids
                and s.get("measured_stamp_ns") in frames
            ):
                from score_speed_stops import speed_stop_bounds

                if "physical_proof_floor_m" not in s:
                    raise ValueError(
                        "Missing physical response floor on a strengthened tracker decision"
                    )
                _, sq, sv = frames[s["measured_stamp_ns"]]
                age = (s["replayed_decision_ns"] - s["measured_stamp_ns"]) * 1e-9
                pg = native_grids[key]
                typed = {
                    label: (pg == k, pg == k)
                    for k, label in ((0, "unknown"), (2, "occupied"))
                }
                s["effective_physical_stop_proof"] = speed_stop_bounds(
                    robot,
                    geom,
                    stop_path(sq, sv, acl, age, 1 / rate),
                    typed,
                    margins,
                    speed_artifact,
                    stop_bounds,
                    acl,
                    s,
                    response_model,
                    native_reaction=age + 1 / rate,
                )
            s["selected_native_grid_recorded"] = key in native_grids
            s["signed_geometry_uses_exact_native_grid"] = key in native_grids and s[
                "reason"
            ] in ("unknown", "occupied")
            if (
                s.get("measured_stamp_ns") in frames
                and "used_q" in s
                and "used_dq" in s
            ):
                _, cq, cv = frames[s["measured_stamp_ns"]]
                if not np.allclose(
                    cq, s["used_q"], rtol=1e-10, atol=1e-11
                ) or not np.allclose(cv, s["used_dq"], rtol=1e-10, atol=1e-11):
                    raise ValueError(
                        "Native decision state differs from identified physical joint frame"
                    )
                s["native_joint_vector_verified"] = True
            matches = [n for k, n in stopping_samples if k == s["execution_stamp_ns"]]
            s["first_recorded_stopping_ns"] = min(matches, default=None)
            s["last_recorded_stopping_ns"] = max(matches, default=None)
        counts = {}
        for name in (
            "candidate_vbc_summary",
            "execution_vbc_summary",
            "verification_outcome",
        ):
            counters = Counter({"records": 0})
            if name.endswith("vbc_summary"):
                counters.update({"reported_violation": 0, "completed": 0})
            distinct = set()
            rejected = set()
            for t, v in messages(z, name):
                if a <= t <= b:
                    counters["records"] += 1
                    if name == "verification_outcome":
                        key = (
                            v.get("raw_candidate_stamp_ns"),
                            v.get("audited_trajectory_stamp_ns"),
                            v.get("execution_stamp_ns"),
                        )
                        distinct.add(key)
                        counters["terminal_" + v["result"]] += 1
                        if v["committed"] == "1":
                            counters["committed_terminal"] += 1
                        if v["result"] != "safe":
                            rejected.add(key)
                            counters[
                                "failed_gate/" + v.get("safety_gate", "missing")
                            ] += 1
                    else:
                        key = (v.get("trajectory_source"), v.get("trajectory_stamp_ns"))
                        distinct.add(key)
                        counters[
                            "context/" + str(v.get("trajectory_source", "missing"))
                        ] += 1
                        if v.get("success") == "1":
                            counters["completed"] += 1
                        if v.get("has_violation") == "1":
                            counters["reported_violation"] += 1
                            rejected.add(key)
                        if (
                            name == "execution_vbc_summary"
                            and v.get("evaluation_trigger") == "timer"
                        ):
                            counters["timer"] += 1
            counts[name] = dict(
                counters,
                distinct_identities=len(distinct),
                distinct_identities_with_any_violation_or_nonsafe=len(rejected),
            )
        # This publisher is the live mapper's observation of an actual transition.
        # The parent study performs the additional row/payload/physical-head join for O1.
        native_first = []
        if record["actual_environment"].get("CARE_VIEWPOINT_GOAL") == "true":
            text = z.read("logs/controlled.log").decode(errors="replace")
            for line in text.splitlines():
                if "[VIEWPOINT_MAP] " not in line:
                    continue
                value = dict(
                    s.split("=", 1)
                    for s in line.split("[VIEWPOINT_MAP] ", 1)[1].split()
                    if "=" in s
                )
                if not all(
                    k in value
                    for k in (
                        "id",
                        "instance",
                        "revision",
                        "map_ns",
                        "fused_ns",
                        "source_ns",
                        "sensor",
                        "row",
                        "flat",
                        "state",
                        "filtered_sha",
                    )
                ):
                    continue
                if a <= int(value["map_ns"]) <= b:
                    native_first.append(value)
    return dict(
        S2=state,
        S4=s4_decision(result, not missing),
        stops=result,
        native_map_provenance=src,
        archive_sha256=c0["archive_sha256"],
        bag_sha256=c0["bag_sha256"],
        urdf_sha256=robot.sha,
        calibration_sha256=deployment["tracking_envelope.json"],
        speed_schedule_active=speed_artifact is not None,
        speed_artifact_sha256=speed_sha,
        braking_response_sha256=response_digest,
        native_gate_counts=counts,
        targeted_native_first_known=dict(
            watch_enabled=record["actual_environment"].get("CARE_VIEWPOINT_GOAL")
            == "true",
            source="archived mapper [VIEWPOINT_MAP] in controlled.log; seeing a candidate ray alone cannot produce this receipt; acceptance of a genuine O1 hit requires its original physical packet join",
            rows=native_first,
        ),
        out_of_window_monitor_events=[
            s for s in stops if not a <= event_window_ns(s) <= b
        ],
        missing_stopping_owners=missing,
        stop_replay_contract="All 7 moving links, per-link margin from the deployed fixed or swept speed model, measured q,dq, deployed per-joint acceleration and tracker rate, continuous conservative signed Euclidean bounds. For evidence-loss stops all physically plausible <=50ms controller header samples are included; a missing header leaves the result unresolved. Far requires positive clearance beyond every link's calibrated margin for all possible UNKNOWN/OCCUPIED centers. Native map receipt times upper-bound first acquisition; physical source/complete adapter and later still-UNKNOWN receipts bound unresolved cells. The tracker full grid is not assumed to have been recorded.",
    )
