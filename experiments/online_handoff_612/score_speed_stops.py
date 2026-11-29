"""Projected stop clearance under the deployed F2 swept speed bands and typed map states."""

import numpy as np
from f2_speed_margins import interval_margins, margin_at_state
from signed_path_clearance import center_curve


def masks_at_stamp(t, knowledge, certified_unknown, certified_known, observed_state):
    _, _, _, occupied_by, _, first_possible_hit, complete = knowledge
    occupied = occupied_by <= t
    possible_occupied = (
        first_possible_hit <= t if t < complete else np.ones(len(occupied), bool)
    )
    unknown = certified_unknown.copy()
    possible_unknown = ~certified_known
    if observed_state is not None:
        kind, flat = observed_state
        if kind == "occupied":
            occupied[flat] = True
            possible_occupied[flat] = True
            unknown[flat] = False
            possible_unknown[flat] = False
        elif kind == "unknown":
            unknown[flat] = True
            possible_unknown[flat] = True
            occupied[flat] = False
            possible_occupied[flat] = False
        else:
            raise ValueError("Unrecognized native cell state")
    return dict(
        unknown=(unknown, possible_unknown), occupied=(occupied, possible_occupied)
    )


def native_segments(q, v, t, lever, braking_accel=None):
    delta = np.diff(q, axis=0)
    if braking_accel is None:
        curvature = center_curve(q, v, t)
    else:
        mid = (0.5 * (t[:-1] + t[1:]))[:, None]
        reaction = t[1]
        brake = np.minimum(np.maximum(mid - reaction, 0), abs(v[0]) / braking_accel)
        midpoint = (
            q[0]
            + v[0] * np.minimum(mid, reaction)
            + v[0] * brake
            - 0.5 * np.sign(v[0]) * braking_accel * brake**2
        )
        curvature = midpoint - 0.5 * (q[:-1] + q[1:])
    counts = np.maximum(
        1, np.ceil(((abs(delta) + 4 * abs(curvature)) @ lever.T).max(axis=1) / 0.01)
    ).astype(int)
    if counts.sum() > 4096:
        raise ValueError(
            "Native geometric stop sweep exceeds the supported frame count"
        )
    knot = np.repeat(np.arange(len(counts)), counts)
    intervals = np.arange(len(knot)) - np.repeat(np.cumsum(counts) - counts, counts)
    begin, end = intervals / counts[knot], (intervals + 1) / counts[knot]
    return knot, curvature[knot], begin, end


def speed_stop_bounds(
    robot,
    signed,
    path,
    typed,
    fixed,
    artifact,
    bound,
    brake_accel=None,
    native_trigger=None,
):
    # The generic replay adds one stationary sample for reporting. The native detector ends
    # exactly when its last joint reaches zero speed. That final observed velocity may retain
    # roundoff, so follow the same terminal time contract rather than testing equality to zero.
    q = path[:-1, :7]
    v = path[:-1, 7:14]
    t = path[:-1, -1] * 1e-9
    moving = np.array([p["link"] in fixed for p in signed.primitives])
    knot, c, a, b = native_segments(q, v, t, signed.lever[moving], brake_accel)
    h = np.diff(t)[knot]
    lo, hi, margins = interval_margins(
        robot, artifact, q[knot], q[knot + 1], c, h, a, b
    )
    _, _, at_start = margin_at_state(robot, artifact, q[0], v[0])
    for link, series in margins.items():
        series[0] = max(series[0], at_start[link])
    d = q[knot + 1] - q[knot]

    def at(s):
        x = s[:, None]
        return q[knot] + x * d + 4 * x * (1 - x) * c, (d + (4 - 8 * x) * c) / h[:, None]

    qa, va = at(a)
    qb, vb = at(b)
    trigger_candidates = []
    checks = []
    for n in range(len(knot)):
        curve = np.zeros((2, 22))
        curve[:, :7] = [qa[n], qb[n]]
        curve[:, 7:14] = [va[n], vb[n]]
        curve[1, -1] = h[n] * (b[n] - a[n]) * 1e9
        scheduled = {ln: float(series[n]) for ln, series in margins.items()}
        for kind, (sure, maybe) in typed.items():
            if kind == "occupied" and not maybe.any():
                continue
            applied = (
                scheduled
                if kind == "unknown"
                else {ln: max(value, fixed[ln]) for ln, value in scheduled.items()}
            )
            first_t = t[knot[n]] + a[n] * h[n]
            if (
                native_trigger
                and kind == native_trigger["reason"]
                and np.isclose(
                    first_t, native_trigger["native_stop_t_s"], rtol=5e-6, atol=1e-10
                )
            ):
                trigger_candidates.append(applied[native_trigger["link"]])
            result = bound(
                robot,
                signed,
                curve,
                sure,
                maybe,
                applied,
                outside_hazard=(kind == "unknown"),
            )
            result.update(
                state=kind,
                knot=int(knot[n]),
                subrange=[float(a[n]), float(b[n])],
                speed_bounds_mps=[float(lo[n]), float(hi[n])],
            )
            checks.append(result)
    low = min(checks, key=lambda x: x["lower_extra_m"])
    witnessed = [x for x in checks if x["upper_extra_m"] is not None]
    top = min(witnessed, key=lambda x: x["upper_extra_m"]) if witnessed else None
    verified = (
        None
        if not native_trigger
        else any(
            np.isclose(v, native_trigger["native_margin_m"], rtol=5e-6, atol=1e-12)
            for v in trigger_candidates
        )
    )
    if verified is False:
        return dict(
            status="unresolved",
            lower_extra_m=None,
            upper_extra_m=None,
            native_trigger_margin_verified=False,
            native_observed_margin_m=native_trigger["native_margin_m"],
            native_observed_time_s=native_trigger["native_stop_t_s"],
            reconstructed_margin_candidates_m=trigger_candidates,
            cause="The archived signed native link/time/margin does not match this sweep schedule.",
        )
    return dict(
        native_trigger_margin_verified=verified,
        lower_extra_m=low["lower_extra_m"],
        upper_extra_m=top["upper_extra_m"] if top else None,
        status="far"
        if low["lower_extra_m"] > 1e-9
        else "within"
        if top and top["upper_extra_m"] < -1e-9
        else "unresolved",
        witness=top["witness"] if top else None,
        tightest_lower_segment=low,
        tightest_upper_segment=top,
        native_swept_frames=len(knot),
        speed_contract="EE_link origin; adaptive native interval bands; UNKNOWN uses current speed floor on first frame; OCCUPIED retains the larger of the fixed and scheduled margins",
    )
