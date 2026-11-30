"""Replay exact I2 time limits and resolve each limiting interval to a map cell."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from compute_fixed_mount_mask import distance, radius
from h4_scene import Scene, replay
from i4_dynamic_gap import ProfileAudit
from oracle_exploration import STUDY, read
from certified_speed_profile import edge_profile, speed_limits
from unified_margin import LINKS


def closest_cell(audit, state, q, column, effective):
    """Recover the exact witness, including outside-grid UNKNOWN and occupied inflation."""
    link = LINKS[column]
    extra = audit.c.old[1 + column]
    robot = audit.scene.optics.robot
    best = None
    pose = robot.poses([link], q)[link][0]
    dims = np.asarray(replay.SHAPE)
    for p in robot.geometry_by_link[link]:
        frame = pose @ p["origin"]
        centre = frame[:3, 3]
        bound = radius(p) + max(effective + extra, 0.0) + 1e-8
        lo = np.ceil((centre - bound - replay.LO) / replay.RES).astype(int)
        hi = np.floor((centre + bound - replay.LO) / replay.RES).astype(int)
        if np.any(hi < lo):
            continue
        indices = np.indices(hi - lo + 1).reshape(3, -1).T + lo
        inside = np.all((indices >= 0) & (indices < dims), axis=1)
        cells = np.full(len(indices), -1, dtype=int)
        cells[inside] = np.ravel_multi_index(indices[inside].T, dims)
        types = np.zeros(len(indices), dtype=np.uint8)
        types[inside] = state[cells[inside]]
        keep = types != 1
        if not keep.any():
            continue
        pos = replay.LO + indices[keep] * replay.RES
        sdf = distance(p, (pos - centre) @ frame[:3, :3])
        gaps = sdf - np.where(types[keep] == 2, extra, 0.0)
        i = int(np.argmin(gaps))
        j = int(np.flatnonzero(keep)[i])
        if best is None or gaps[i] < best[0]:
            best = (
                gaps[i],
                dict(
                    link=link,
                    cell=int(cells[j]) if inside[j] else None,
                    index=indices[j].tolist(),
                    raw_m=float(sdf[i]),
                    cell_type=(
                        "outside_UNKNOWN"
                        if not inside[j]
                        else "OCCUPIED"
                        if types[j] == 2
                        else "UNKNOWN"
                    ),
                    occupied_extra_m=float(extra if types[j] == 2 else 0.0),
                    effective_m=float(gaps[i]),
                ),
            )
    if best is None or abs(best[0] - effective) > 2e-7:
        raise ValueError(
            f"Native distance and diagnostic geometry differ on {link}: {effective}, {best}"
        )
    return best[1]


def speed_attribution(audit, state, vertices, joint_cap=0.46, all_cells=True):
    audit.grid(state)
    rows, witnesses = [], {}
    for edge, (a, b) in enumerate(zip(vertices, vertices[1:])):
        a, b = np.asarray(a), np.asarray(b)
        if np.array_equal(a, b):
            continue
        x, v, t, unit = edge_profile(
            a, b, audit.table, audit.distances, joint_cap, 0.5, 0.02, lambda: None
        )
        widths = np.diff(x)
        span = np.maximum(np.r_[widths[0], widths], np.r_[widths, widths[-1]])
        qs = a + x[:, None] * unit
        gaps = audit.distances(qs)
        caps = {}
        lim = speed_limits(
            audit.table, gaps, unit, joint_cap, span, 0.02, per_link=caps
        )
        for j, dt in enumerate(np.diff(t)):
            k = j if lim[j] <= lim[j + 1] else j + 1
            link = min(caps, key=lambda name: caps[name][k])
            source = "joint_limit" if caps[link][k] >= joint_cap * (1 - 1e-5) else link
            row = dict(
                edge=edge,
                interval=j,
                path_start_rad=float(x[j]),
                width_rad=float(widths[j]),
                edge_start_s=float(t[j]),
                duration_s=float(dt),
                v_lim_rad_s=float(lim[k]),
                start_speed_rad_s=float(v[j]),
                end_speed_rad_s=float(v[j + 1]),
                source=source,
            )
            if source != "joint_limit":
                col = LINKS.index(link)
                lever, top, bins = audit.table.rows[link]
                gain = float(np.dot(lever, abs(unit)))
                speed = gain * lim[k]
                ix = int(np.searchsorted(audit.table.edges, speed))
                nxt = ix + 1
                r0 = audit.table.at_speed(link, 0.0).r_m
                gap = float(gaps[k, col])
                row.update(
                    sample=k,
                    link=link,
                    effective_m=gap,
                    static_margin_m=r0,
                    static_spare_m=gap - r0,
                    selected_material_speed_mps=float(speed),
                    selected_bin=ix,
                    selected_r_m=bins[ix].r_m,
                )
                if (
                    nxt < len(bins)
                    and bins[nxt] is not None
                    and audit.table.edges[ix] < top
                ):
                    moving = min(audit.table.edges[nxt], top, gain * joint_cap)
                    required = bins[nxt].r_m + 0.5 * span[k] * gain + moving * 0.02
                    row.update(
                        next_bin_r_m=bins[nxt].r_m,
                        next_bin_necessary_m=required,
                        next_bin_deficit_m=float(required - gap),
                    )
                if all_cells or lim[k] < 0.01:
                    key = (edge, k, col)
                    if key not in witnesses:
                        witnesses[key] = closest_cell(audit, state, qs[k], col, gap)
                    row.update(witnesses[key])
            rows.append(row)
    return rows


def distribution(rows):
    if not rows:
        return {}
    total = sum(r["duration_s"] for r in rows)
    slow = [r for r in rows if r["v_lim_rad_s"] < 0.01]
    by_cause = defaultdict(float)
    for r in rows:
        key = (
            r.get("source"),
            r.get("cell_type"),
            r.get("cell"),
            tuple(r.get("index", ())),
        )
        by_cause[key] += r["duration_s"]
    speed = np.array([r["v_lim_rad_s"] for r in rows])
    time = np.array([r["duration_s"] for r in rows])
    order = np.argsort(speed)
    pct = [0, 0.1, 0.5, 0.9, 1.0]
    occupied = [
        dict(link=k[0], cell_type=k[1], cell=k[2], index=k[3], seconds=v)
        for k, v in sorted(by_cause.items(), key=lambda x: -x[1])
    ]
    worst = max(rows, key=lambda r: r["duration_s"])
    return dict(
        duration_s=total,
        intervals=len(rows),
        v_lim_rad_s_by_count_min_p10_p50_p90_max=np.quantile(speed, pct).tolist(),
        v_lim_rad_s_by_time_min_p10_p50_p90_max=speed[order][
            np.minimum(
                len(time) - 1,
                np.searchsorted(np.cumsum(time[order]), np.asarray(pct) * total),
            )
        ].tolist(),
        below_0_01_s=sum(r["duration_s"] for r in slow),
        below_0_01_intervals=len(slow),
        below_0_01_fraction=sum(r["duration_s"] for r in slow) / total,
        total_length_rad=sum(r["width_rad"] for r in rows),
        below_0_01_length_rad=sum(r["width_rad"] for r in slow),
        slow_static_spare_range_m=(
            [
                min(r["static_spare_m"] for r in slow),
                max(r["static_spare_m"] for r in slow),
            ]
            if slow
            else []
        ),
        largest_interval=worst,
        cause_by_seconds=occupied,
    )


def main(root, out):
    src = root / STUDY / "612_round9"
    folder = src / "i4/post_observation_reroute/expanded"
    runs = read(folder / "new_route_reassessment.json")
    candidates = [
        (r["checks"]["all_unknown_assumed_free"]["estimated_motion_s"], r)
        for r in runs["uncapped_edge_timing"]
        if r["checks"]["all_unknown_assumed_free"]["geometrically_time_parameterised"]
    ]
    previous, winner = min(candidates, key=lambda r: r[0])
    scene = Scene(root, "height_clutter")
    audit = ProfileAudit(scene, src / "i1/g2_measured_brake_envelope.json", "g2")
    with np.load(folder / "state.npz") as f:
        state = f["state"].copy()
    state[state == 0] = 1
    rows = speed_attribution(audit, state, winner["route_vertices"])
    result = distribution(rows)
    if abs(previous - result["duration_s"]) > 1.0e-6:
        raise ValueError("Did not reproduce the archived time parameterisation")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "intervals.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    save_json(
        out / "diagnosis.json",
        dict(
            source_sha=sha(folder / "new_route_reassessment.json"),
            map_sha=sha(folder / "state.npz"),
            source_ik=winner["ik"],
            vertices=winner["route_vertices"],
            earlier_observation_s=113.533,
            unknown_filled_for_historical_profile=True,
            **result,
        ),
    )
    print(
        {
            k: v
            for k, v in result.items()
            if k not in ("cause_by_seconds", "largest_interval")
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    main(args.workspace.resolve(), args.output)
