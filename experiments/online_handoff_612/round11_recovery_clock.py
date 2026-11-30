"""Score owned Z5 outcomes against the one-second robot deadline."""

import numpy as np


def project(clock, arm_ns, host_origin, recovery):
    rows = []
    for original in recovery["rows"]:
        a, b = original["at_wall_s"]
        host = lambda t: host_origin + round(t * 1e9)
        try:
            start = [clock.sim_bounds_ns(host(a))[0], clock.sim_bounds_ns(host(b))[1]]
        except ValueError:
            rows.append(
                dict(
                    raw=original["raw"],
                    audit=original["audit"],
                    status="unbracketed_origin",
                )
            )
            continue
        if start[1] < arm_ns or start[0] > arm_ns + 60_000_000_000:
            continue

        def elapsed(lo, hi):
            return [max(0.0, (lo - start[1]) / 1e9), max(0.0, (hi - start[0]) / 1e9)]

        motion = original["applied"]
        applied = elapsed(motion["t_ns"], motion["t_ns"]) if motion else None
        held = original["held_name"]
        named = None
        name_outside_pairs = False
        if held:
            if held["delay_upper_s"] == 0:
                # A named disposition from this same verified callback.
                named = [0.0, 0.0]
            else:
                lo = (
                    host(b + held["delay_lower_s"])
                    if held["delay_lower_s"] > 0
                    else host(a)
                )
                hi = host(a + held["delay_upper_s"])
                try:
                    named = elapsed(
                        clock.sim_bounds_ns(lo)[0], clock.sim_bounds_ns(hi)[1]
                    )
                except ValueError:
                    name_outside_pairs = True
        matching = [pair for pair in (named, applied) if pair is not None]
        if any(upper <= 1 for _, upper in matching):
            status = "confirmed_within_one_sim_second"
        elif (
            any(lower <= 1 for lower, _ in matching)
            or name_outside_pairs
            or start[1] + 1e9 > arm_ns + 60e9
        ):
            status = "boundary_or_censored"
        else:
            status = "no_owned_response_within_one_sim_second"
        rows.append(
            dict(
                raw=original["raw"],
                audit=original["audit"],
                scope=original["scope"],
                block=original["block"],
                origin_ros_ns_bounds=start,
                applied_ros_ns=motion["t_ns"] if motion else None,
                applied_delay_sim_s=applied,
                disposition=held["state"] if held else None,
                disposition_delay_sim_s=named,
                status=status,
                original_status=original["status"],
            )
        )
    motion = [r["applied_delay_sim_s"] for r in rows if r.get("applied_delay_sim_s")]
    return dict(
        n=len(rows),
        confirmed=sum(r["status"] == "confirmed_within_one_sim_second" for r in rows),
        unknown=sum(
            r["status"] in ("unbracketed_origin", "boundary_or_censored") for r in rows
        ),
        owned_nonzero_distribution_sim_s={
            str(q): np.percentile(motion, q, axis=0).tolist() for q in (50, 90, 99)
        }
        if motion
        else {},
        rows=rows,
        evidence="Only the Z5 ownership chain qualifies. Native applied commands carry "
        "their own header. Wall-only markers use both surrounding /clock samples.",
    )
