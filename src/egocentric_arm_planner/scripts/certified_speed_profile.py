"""Reachability time parameterization of a fixed polyline with local native G2 limits."""

import ctypes as ct
import io
import math
import os

import numpy as np
from certified_path_contract import canonical
from unified_margin import LINKS


class NativeReferenceAudit:
    def __init__(self, urdf, expected_sha):
        self.library = lib = ct.CDLL(
            os.getenv(
                "CARE_CERTIFIED_REFERENCE_LIBRARY", "libcare_certified_reference.so"
            )
        )
        data = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        integer = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        byte = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        self.handle = None
        lib.care_reference_error.restype = ct.c_char_p
        lib.care_reference_create.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_char_p]
        lib.care_reference_create.restype = ct.c_void_p
        lib.care_reference_destroy.argtypes = [ct.c_void_p]
        lib.care_reference_grid.argtypes = [
            ct.c_void_p,
            byte,
            integer,
            data,
            ct.c_double,
            ct.c_uint64,
        ]
        lib.care_reference_distances.argtypes = [ct.c_void_p, data, ct.c_size_t, data]
        lib.care_reference_verdict.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_size_t]
        self.handle = lib.care_reference_create(
            os.fsencode(os.getenv("CARE_CERTIFIED_KINEMATIC_URDF", urdf)),
            os.fsencode(urdf),
            expected_sha.encode(),
        )
        if not self.handle:
            raise ValueError(lib.care_reference_error().decode())

    def __del__(self):
        if getattr(self, "handle", None):
            self.library.care_reference_destroy(self.handle)

    def check(self, code):
        if code:
            raise ValueError(self.library.care_reference_error().decode())

    def set_grid(self, state, dims, origin, res, stamp):
        self.check(
            self.library.care_reference_grid(
                self.handle, state, dims, origin, res, stamp
            )
        )

    def distances(self, q):
        q = np.ascontiguousarray(q, dtype=float).reshape(-1, 7)
        distances = np.empty_like(q)
        self.check(
            self.library.care_reference_distances(self.handle, q, len(q), distances)
        )
        if not np.isfinite(distances).all():
            raise ValueError("missing_moving_link_clearance")
        return distances

    def check_trajectory(self, trajectory):
        buffer = io.BytesIO()
        trajectory.serialize(buffer)
        data = buffer.getvalue()
        self.check(self.library.care_reference_verdict(self.handle, data, len(data)))


def speed_limits(table, distances, tangent, joint_limit, spatial_step=0.0, knot_dt=0.0):
    """Invert the same closed-upper-edge speed bins as UnifiedMargin.at()."""
    limits = np.full(len(distances), float(joint_limit))
    for j, link in enumerate(LINKS):
        lever, maximum, bins = table.rows[link]
        gain = sum(k * abs(v) for k, v in zip(lever, tangent))
        gap = distances[:, j]
        static = table.at_speed(link, 0.0).r_m
        if (gap < static).any():
            i = int(np.argmin(gap - static))
            raise ValueError(
                canonical(
                    dict(
                        reason="static_clearance",
                        sample=i,
                        link=link,
                        distance_m=gap[i],
                        required_m=static,
                        deficit_m=static - gap[i],
                    )
                )
            )
        if gain:
            cap = np.zeros_like(gap)
            for edge, row in zip(table.edges, bins):
                if row is not None:
                    # Account for travel between the nearest geometry sample
                    # and the native continuous-frame centre and its enclosure.
                    speed = min(edge, maximum, gain * joint_limit)
                    tube = 0.5 * spatial_step * gain + speed * knot_dt
                    cap = np.where(gap >= row.r_m + tube, min(edge, maximum), cap)
            if knot_dt:
                first_bin = bins[0]
                remaining = (gap - first_bin.r_m - 0.5 * spatial_step * gain) / knot_dt
                within_first = np.clip(remaining, 0.0, min(table.edges[0], maximum))
                cap = np.maximum(cap, within_first)
            limits = np.minimum(limits, cap / gain)
    # ROS durations quantize knots to nanoseconds. Keep derivatives inside the
    # inclusive native speed bin even after interpolation of quantized times.
    return limits * (1.0 - 1.0e-5)


def edge_profile(a, b, table, distance_at, joint_limit, acceleration, dt, budget):
    delta = np.asarray(b) - a
    length = float(np.max(np.abs(delta)))
    tangent = delta / length
    n = max(2, int(math.ceil(np.linalg.norm(delta) / 0.01)))
    while True:
        budget()
        x = np.linspace(0.0, length, n + 1)
        q = np.asarray(a) + x[:, None] * tangent
        distances = distance_at(q)
        lim = speed_limits(table, distances, tangent, joint_limit, length / n, dt)
        if np.all(lim > 0.0):
            break
        # Distinguish missing clearance from a coarse spatial enclosure.
        # At native numerical resolution a nonmoving cell boundary stays closed.
        if length / n < 1.0e-9:
            raise ValueError("no_supported_motion_speed")
        n *= 2
    # Constant-limit intervals use the tighter of their sampled ends. Adjacent
    # squared speeds are reachable under |d²s/dt²| <= acceleration.
    local = np.minimum(lim[:-1], lim[1:])
    squared = np.minimum(np.r_[local[0], local], np.r_[local, local[-1]]) ** 2
    squared[0] = squared[-1] = 0.0
    increments = 2.0 * acceleration * np.diff(x)
    for i, step in enumerate(increments):
        squared[i + 1] = min(squared[i + 1], squared[i] + step)
    for i in reversed(range(n)):
        squared[i] = min(squared[i], squared[i + 1] + increments[i])
    v = np.sqrt(squared)
    if np.any(v[:-1] + v[1:] <= 0.0):
        raise ValueError("no_supported_motion_speed")
    t = np.r_[0.0, np.cumsum(2.0 * np.diff(x) / (v[:-1] + v[1:]))]
    return x, v, t, tangent


def parameterize(
    vertices,
    table,
    distance_at,
    *,
    joint_limit,
    acceleration=0.5,
    horizon=0.25,
    dt=0.02,
    hold=0.15,
    max_knots=50,
    budget=lambda: None,
):
    if not all(
        math.isfinite(x) and x > 0.0
        for x in (joint_limit, acceleration, horizon, dt, hold)
    ):
        raise ValueError("invalid_profile_inputs")
    if max_knots < 5:
        raise ValueError("insufficient_gcdf_knot_capacity")
    # Even the shortest prefix must retain its entire sampled fallback and hold.
    joint_limit = min(joint_limit, acceleration * dt * (max_knots - 4))
    parts = []
    for edge, (a, b) in enumerate(zip(vertices, vertices[1:])):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if np.array_equal(a, b):
            continue
        x, v, times, unit = edge_profile(
            a, b, table, distance_at, joint_limit, acceleration, dt, budget
        )
        total = times[-1]
        # Only changes in acceleration need explicit knots. Removing equal-acceleration
        # interior knots avoids nanosecond-degenerate segments at prefix boundaries.
        accel = np.diff(v) / np.diff(times)
        changes = times[1:-1][np.abs(np.diff(accel)) > 1e-8]

        def sample(t):
            j = min(
                len(v) - 2, max(0, int(np.searchsorted(times, t, side="right") - 1))
            )
            elapsed = t - times[j]
            if t >= total:
                return x[-1], 0.0, 0.0
            return (
                x[j] + v[j] * elapsed + 0.5 * accel[j] * elapsed**2,
                v[j] + accel[j] * elapsed,
                accel[j],
            )

        count = max(1, int(math.ceil(total / horizon)))
        intervals = [
            (total * i / count, total * (i + 1) / count) for i in reversed(range(count))
        ]
        while intervals:
            budget()
            start, end = intervals.pop()
            prefix = end - start
            end_x, end_v, _ = sample(end)
            brake = end_v / acceleration
            if end_x + 0.5 * end_v * brake > x[-1] + 1e-9:
                raise ValueError("certified_brake_exceeds_edge")
            points = []

            def append(t, pos, vel, acc):
                row = (
                    float(t),
                    (a + unit * pos).tolist(),
                    (unit * vel).tolist(),
                    (unit * acc).tolist(),
                )
                if points and t - points[-1][0] < 1e-8:
                    points[-1] = (points[-1][0], *row[1:])
                else:
                    points.append(row)

            knots = np.linspace(start, end, max(1, int(math.ceil(prefix / dt))) + 1)
            for t in sorted(
                np.r_[knots, changes[(changes > start + 1e-8) & (changes < end - 1e-8)]]
            ):
                pos, vel, acc = sample(t)
                append(
                    t - start,
                    pos,
                    vel,
                    (-acceleration if brake else 0.0) if t == end else acc,
                )
            for tau in np.linspace(0.0, brake, max(1, int(math.ceil(brake / dt))) + 1)[
                1:
            ]:
                if brake > 1e-8:
                    append(
                        prefix + tau,
                        end_x + end_v * tau - 0.5 * acceleration * tau * tau,
                        max(0.0, end_v - acceleration * tau),
                        -acceleration if tau < brake else 0.0,
                    )
            append(prefix + brake + hold, end_x + 0.5 * end_v * brake, 0.0, 0.0)
            if len(points) > max_knots:
                # Split the active prefix. Every signed piece retains its own
                # complete brake and hold, all acceleration changes and the
                # original maximum time spacing. The active profile is identical.
                mid = (start + end) / 2.0
                if min(mid - start, end - mid) < 1.0e-8:
                    raise ValueError("gcdf_curve_capacity")
                intervals.extend([(mid, end), (start, mid)])
                continue
            parts.append(
                dict(
                    edge=edge,
                    index=len(parts),
                    prefix_s=float(prefix),
                    brake_end_s=float(prefix + brake),
                    points=points,
                    final=False,
                )
            )
    if not parts:
        raise ValueError("empty_motion_path")
    parts[-1]["final"] = True
    return parts


def execution_points(parts):
    """Wire service path follows certified prefixes and includes the terminal hold."""
    points = []
    offset = 0.0
    for part in parts:
        for t, q, v, a in part["points"]:
            if t > part["prefix_s"] + 1e-9 and not part["final"]:
                break
            if points and t == 0.0:
                continue
            points.append((offset + t, q, v, a))
        offset += part["prefix_s"]
    return points
