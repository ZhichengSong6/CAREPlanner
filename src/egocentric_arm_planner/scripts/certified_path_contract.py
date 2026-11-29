"""Immutable joint polylines and synchronized, on-edge prefix/brake/hold curves."""

import hashlib
import json
import math
import numpy as np

from unified_margin import JOINTS


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def path_record(vertices, map_ns, map_hash, table_hash):
    q = np.asarray(vertices, dtype=float)
    if (
        q.ndim != 2
        or q.shape[1] != 7
        or len(q) < 2
        or not np.isfinite(q).all()
        or int(map_ns) <= 0
        or any(
            len(s) != 64 or any(c not in "0123456789abcdef" for c in s)
            for s in (map_hash, table_hash)
        )
    ):
        raise ValueError("invalid_path_identity")
    body = dict(
        vertices=q.tolist(),
        map_ns=int(map_ns),
        map_sha256=map_hash,
        envelope_sha256=table_hash,
    )
    body["path_id"] = hashlib.sha256(canonical(body).encode()).hexdigest()
    return body


def on_edge(q, a, b):
    d = np.asarray(b) - a
    denom = float(d @ d)
    q = np.asarray(q)
    u = float(np.clip((q - a) @ d / denom, 0.0, 1.0)) if denom else 0.0
    return float(np.max(np.abs(q - (a + u * d))))


def cap_along(table, unit, limit):
    for link, row in table.rows.items():
        if isinstance(row, dict):
            lever, cap = row["lever_m"], row["max_calibrated_speed_mps"]
        else:
            lever, cap, _ = row
        m = float(np.abs(unit) @ np.asarray(lever))
        if m:
            limit = min(limit, float(cap) / m)
    return limit


def segments(
    vertices, table, joint_speed=0.1, acceleration=0.5, horizon=0.25, dt=0.02, hold=0.15
):
    """Trapezoids stop at corners. Every fallback brake follows the same oriented edge."""
    if not all(
        math.isfinite(v) and v > 0
        for v in (joint_speed, acceleration, horizon, dt, hold)
    ):
        raise ValueError("invalid_time_parameters")
    output = []
    vertices = np.asarray(vertices, dtype=float)
    for edge, (a, b) in enumerate(zip(vertices, vertices[1:])):
        length = float(np.max(np.abs(b - a)))
        if not length:
            continue
        unit = (b - a) / length
        peak = min(
            cap_along(table, unit, joint_speed), math.sqrt(length * acceleration)
        )
        if peak <= 0:
            raise ValueError("no_supported_edge_speed")
        ramp = peak / acceleration
        total = length / peak + ramp

        def sample(t):
            if t < ramp:
                return 0.5 * acceleration * t * t, acceleration * t, acceleration
            if t > total - ramp:
                rest = max(0.0, total - t)
                return (
                    length - 0.5 * acceleration * rest * rest,
                    acceleration * rest,
                    -acceleration,
                )
            return peak * (t - 0.5 * ramp), peak, 0.0

        # Equal-length prefixes avoid a very short final handoff.
        count = max(1, int(math.ceil(total / horizon - 1e-12)))
        for index in range(count):
            start, end = total * index / count, total * (index + 1) / count
            prefix = end - start
            x, v, _ = sample(end)
            braking = v / acceleration

            def knots(t0, t1):
                return np.linspace(t0, t1, max(1, int(math.ceil((t1 - t0) / dt))) + 1)

            ts = list(knots(start, end)) + [
                t for t in (ramp, total - ramp) if start < t < end
            ]
            pts = []

            def add(t, distance, velocity, accel):
                pts.append(
                    (
                        float(t),
                        (a + unit * distance).tolist(),
                        (unit * velocity).tolist(),
                        (unit * accel).tolist(),
                    )
                )

            for t in sorted(set(ts)):
                pos, vel, acc = sample(t)
                if t == end:
                    acc = -acceleration if braking else 0.0
                add(t - start, pos, vel, acc)
            if braking > 1.0e-10:
                for t in knots(0.0, braking)[1:]:
                    add(
                        prefix + t,
                        min(length, x + v * t - 0.5 * acceleration * t * t),
                        max(0.0, v - acceleration * t),
                        -acceleration if t < braking else 0.0,
                    )
            add(prefix + braking + hold, min(length, x + 0.5 * v * braking), 0.0, 0.0)
            output.append(
                dict(
                    edge=edge,
                    index=len(output),
                    prefix_s=prefix,
                    brake_end_s=prefix + braking,
                    points=pts,
                    final=index + 1 == count and edge == len(vertices) - 2,
                )
            )
    if not output:
        raise ValueError("empty_motion_path")
    return output


def trajectory_digest(traj):
    # Audit stamps are rewritten by the unchanged final GCDF and exact VBC
    # transport. Every joint knot, derivative and relative time stays bound.
    digest = hashlib.sha256("\0".join(traj.joint_names).encode())
    for point in traj.points:
        digest.update(int(point.time_from_start.to_nsec()).to_bytes(8, "big"))
        for values in (point.positions, point.velocities, point.accelerations):
            digest.update(np.asarray(values, dtype="<f8").tobytes())
    return digest.hexdigest()


def verify_segment(record, descriptor, traj):
    """Test raw, audited and signed geometry, including the derivatives used for interpolation."""
    if tuple(traj.joint_names) != JOINTS or descriptor["path_id"] != record["path_id"]:
        raise ValueError("certified_path_identity")
    if "curve_sha256" in descriptor and descriptor["curve_sha256"] != trajectory_digest(
        traj
    ):
        raise ValueError("certified_path_curve_changed")
    edge = int(descriptor["edge"])
    if not 0 <= edge < len(record["vertices"]) - 1:
        raise ValueError("certified_path_edge")
    a, b = np.asarray(record["vertices"][edge : edge + 2], dtype=float)
    d = b - a
    norm = float(d @ d)
    if not norm or len(traj.points) < 2:
        raise ValueError("certified_path_empty_edge")
    peak = 0.0
    previous_time, previous_u = -1.0, -1.0
    for point in traj.points:
        q, v, acc = (
            np.asarray(val, dtype=float)
            for val in (point.positions, point.velocities, point.accelerations)
        )
        if any(x.shape != (7,) or not np.isfinite(x).all() for x in (q, v, acc)):
            raise ValueError("certified_path_nonfinite")
        t = point.time_from_start.to_sec()
        u = float((q - a) @ d / norm)
        peak = max(peak, on_edge(q, a, b))
        if (
            t <= previous_time
            or not math.isfinite(t)
            or u < previous_u - 1e-9
            or any(np.max(np.abs(x - d * (x @ d / norm))) > 1e-6 for x in (v, acc))
            or v @ d < -1e-9
        ):
            raise ValueError("certified_path_interpolation")
        previous_time, previous_u = t, u
    if (
        peak > 1e-6
        or traj.points[0].time_from_start.to_nsec() != 0
        or not 0 < descriptor["prefix_s"] <= descriptor["brake_end_s"] < previous_time
        or np.max(np.abs(traj.points[-1].velocities)) > 1e-10
        or np.max(np.abs(traj.points[-1].accelerations)) > 1e-10
    ):
        raise ValueError("certified_path_geometry_or_tail")
    return peak
