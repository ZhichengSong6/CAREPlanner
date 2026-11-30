"""Repartition the approved active curve at original knots, preserving fallback certification."""

import math
from bisect import bisect_right
import numpy as np


def active_knots(parts):
    times, points, ends = [], [], {}
    offset = 0.0
    for part in parts:
        prefix, rows = part.get("advance_s", part["prefix_s"]), part["points"]
        active = [p for p in rows if p[0] <= prefix + 1.0e-9]
        if (
            len(active) < 2
            or abs(active[0][0]) > 1.0e-9
            or abs(active[-1][0] - prefix) > 1.0e-9
        ):
            raise ValueError("missing_certified_prefix_boundary")
        if points:
            if (
                np.max(np.abs(np.asarray(points[-1][1:3]) - np.asarray(active[0][1:3])))
                > 1.0e-9
            ):
                raise ValueError("discontinuous_registered_motion")
            active = active[1:]
        for row in active:
            times.append(offset + row[0])
            points.append(row)
        ends[len(points) - 1] = part
        offset += prefix
    return times, points, ends


def grouped_parts(
    parts,
    vertices,
    minimum_s,
    max_knots,
    acceleration=0.5,
    dt=0.02,
    hold=0.15,
    budget=lambda: None,
    overlap_s=0.0,
):
    """Keep every original active position, velocity and knot time; never cross a path corner."""
    if (
        not math.isfinite(minimum_s)
        or minimum_s <= 0
        or not math.isfinite(overlap_s)
        or overlap_s < 0
    ):
        raise ValueError("missing_certified_handoff_latency")
    result = []
    for edge in dict.fromkeys(p["edge"] for p in parts):
        original = [p for p in parts if p["edge"] == edge]
        times, knots, old_ends = active_knots(original)
        last = len(times) - 1
        speed = np.max(np.abs([p[2] for p in knots]), axis=1)
        braking = speed / acceleration
        # How much knot capacity each possible endpoint needs for the safe fallback.
        tails = [1 + int(math.ceil(t / dt)) if t > 1.0e-8 else 1 for t in braking]
        for i, part in old_ends.items():
            tails[i] = sum(p[0] > part["prefix_s"] + 1.0e-9 for p in part["points"])
        # Each edge is a DAG. Minimize segment count among legal cuts; reserve
        # the complete fallback and ensure the last segment also meets the horizon.
        counts, following = [math.inf] * (last + 1), [None] * (last + 1)
        counts[last] = 0
        for i in reversed(range(last)):
            if i % 32 == 0:
                budget()
            for j in range(min(last, i + max_knots - 2), i, -1):
                if times[j] - times[i] + 1.0e-9 < minimum_s:
                    break
                # Switch at a common reference knot before the fallback brake starts.
                # Both signed segments prescribe the original curve throughout that overlap.
                k = (
                    j
                    if not overlap_s or j == last
                    else bisect_right(times, times[j] - overlap_s + 1e-10, 0, j) - 1
                )
                if k <= i or (
                    overlap_s and times[k] - times[i] + 1.0e-9 < minimum_s / 1.5
                ):
                    continue
                if j - i + 1 + tails[j] <= max_knots and counts[k] + 1 < counts[i]:
                    following[i], counts[i] = (k, j), counts[k] + 1
        if following[0] is None:
            raise ValueError("handoff_horizon_exceeds_full_audit_capacity")
        begin = 0
        while begin < last:
            budget()
            switch, end = following[begin]
            prefix = times[end] - times[begin]
            rows = [
                [times[i] - times[begin], *knots[i][1:]] for i in range(begin, end + 1)
            ]
            if end in old_ends:
                old = old_ends[end]
                for t, q, v, a in old["points"]:
                    if t > old["prefix_s"] + 1.0e-9:
                        rows.append([prefix + (t - old["prefix_s"]), q, v, a])
                brake_end = prefix + (old["brake_end_s"] - old["prefix_s"])
            else:
                q, v = np.asarray(rows[-1][1]), np.asarray(rows[-1][2])
                brake = braking[end]
                stop = q + 0.5 * v * brake
                a, b = np.asarray(vertices[edge : edge + 2])
                axis = b - a
                progress = float((stop - a) @ axis / (axis @ axis))
                if progress < -1.0e-9 or progress > 1.0 + 1.0e-9:
                    raise ValueError("certified_brake_exceeds_edge")
                if brake > 1.0e-8:
                    decel = -v / brake
                    rows[-1][3] = decel.tolist()
                    for j in range(1, tails[end]):
                        t = brake * j / (tails[end] - 1)
                        rows.append(
                            [
                                prefix + t,
                                (q + t * v + 0.5 * t * t * decel).tolist(),
                                (v * max(0.0, 1.0 - t / brake)).tolist(),
                                decel.tolist() if j + 1 < tails[end] else [0.0] * 7,
                            ]
                        )
                brake_end = prefix + brake
                rows.append([brake_end + hold, stop.tolist(), [0.0] * 7, [0.0] * 7])
            result.append(
                dict(
                    index=len(result),
                    edge=edge,
                    prefix_s=prefix,
                    brake_end_s=brake_end,
                    points=rows,
                    final=False,
                )
            )
            if overlap_s:
                result[-1]["advance_s"] = times[switch] - times[begin]
            begin = switch
    if not result:
        raise ValueError("empty_certified_handoff")
    result[-1]["final"] = True
    return result


def matches_registered_motion(expected, candidate):
    if (
        expected["envelope_sha256"] != candidate["envelope_sha256"]
        or np.shape(expected["vertices"]) != np.shape(candidate["vertices"])
        or not np.allclose(
            expected["vertices"], candidate["vertices"], rtol=0, atol=1.0e-6
        )
    ):
        return False
    old, new = expected["segments"], candidate["segments"]
    edges = [p["edge"] for p in old]
    if list(dict.fromkeys(edges)) != list(dict.fromkeys(p["edge"] for p in new)):
        return False
    for edge in dict.fromkeys(edges):
        ot, op, _ = active_knots([p for p in old if p["edge"] == edge])
        nt, np_, _ = active_knots([p for p in new if p["edge"] == edge])
        # The actuator's quadratic interpolation is fixed by q, v and the two
        # knot stamps. Independent final reviews still include every fallback.
        if (
            len(ot) != len(nt)
            or not np.allclose(ot, nt, rtol=0, atol=1.01e-9)
            or not np.allclose(
                [p[1:3] for p in op], [p[1:3] for p in np_], rtol=0, atol=1.0e-6
            )
        ):
            return False
        # A late cutover can use any point before prefix_s; this part of each
        # fallback must match the same globally timed curve as the successor.
        offset = 0.0
        for part in (p for p in new if p["edge"] == edge):
            if "advance_s" in part:
                if not 0.0 < part["advance_s"] <= part["prefix_s"]:
                    return False
                overlap = [
                    p
                    for p in part["points"]
                    if part["advance_s"] < p[0] <= part["prefix_s"] + 1e-9
                ]
                if overlap:
                    stamps = np.array([p[0] + offset for p in overlap])
                    idx = np.searchsorted(ot, stamps - 1.01e-9)
                    if (
                        (idx >= len(ot)).any()
                        or not np.allclose(
                            np.asarray(ot)[idx], stamps, rtol=0, atol=1.01e-9
                        )
                        or not np.allclose(
                            [op[i][1:3] for i in idx],
                            [p[1:3] for p in overlap],
                            rtol=0,
                            atol=1e-6,
                        )
                    ):
                        return False
            offset += part.get("advance_s", part["prefix_s"])
    return True
