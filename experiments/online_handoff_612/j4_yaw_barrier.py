"""Test a necessary configuration-space barrier for the observed negative-yaw writing families."""

import argparse
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from j2_time_diagnosis import closest_cell
from oracle_exploration import STUDY, read


def run(root, grid_file=None, positive=False):
    d = root / STUDY / "612_round10"
    p = d / "j4/baseline"
    s = Scene(root, "baseline")
    model = d.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    au = ProfileAudit(s, model, "g2")
    base = d / "j3/baseline/B3/map.npz"
    with np.load(base) as z:
        state = z["state"]
        start = z["q_start"]
    mark = "initial"
    if grid_file:
        with np.load(grid_file) as z:
            gr = z["indices"][:, 0] >= 0
        state = state.copy()
        state[gr & (state != 2)] = 1
        mark = grid_file.stem
    rows = au.table.rows["link2"]
    lever = float(rows[0][1])
    rad = au.table.at_speed("link2", 0.0).r_m
    if np.any(np.asarray(rows[0])[2:] != 0):
        raise ValueError("Link2 must depend only on axes 1 and 2")
    au.grid(state)
    lo = s.cert.lower[1]
    hi = s.cert.upper[1]
    edges = np.linspace(lo, hi, 130)
    mid = 0.5 * (edges[:-1] + edges[1:])
    half = 0.5 * np.diff(edges)
    rows = []
    for yaw in (-1 if positive else 1) * np.r_[
        -0.12,
        -0.18,
        -0.24,
        -0.30,
        -0.38,
        -0.48,
        -0.6,
        -0.75,
        -0.95,
        -1.2,
        -1.45,
        -1.7,
        -1.95,
        -2.2,
        -2.35,
    ]:
        q = np.broadcast_to(start, (len(mid), 7)).copy()
        q[:, 0] = yaw
        q[:, 1] = mid
        measured = au.distances(q)[:, 1]
        too_wide = measured + lever * half >= rad - 1e-10
        weak = np.flatnonzero(too_wide)
        unresolved = []
        leaves = []
        for j, m in enumerate(mid):
            if j not in weak:
                leaves.append(
                    (
                        edges[j],
                        edges[j + 1],
                        q[j],
                        measured[j] + lever * half[j],
                        measured[j],
                    )
                )
                continue
            for a, b in zip(
                np.linspace(edges[j], edges[j + 1], 17)[:-1],
                np.linspace(edges[j], edges[j + 1], 17)[1:],
            ):
                x = q[j].copy()
                x[1] = (a + b) / 2
                val = au.distances(x[None])[0, 1]
                upper = val + lever * (b - a) / 2
                if upper < rad - 1e-10:
                    leaves.append((a, b, x, upper, val))
                else:
                    unresolved.append((a, b, upper))
        out = dict(
            q1_barrier_rad=float(yaw),
            proved_full_joint2=not unresolved,
            proved_intervals=len(leaves),
            unresolved_width_rad=sum(b - a for a, b, u in unresolved),
            n_unresolved=len(unresolved),
            static_radius_m=rad,
            maximum_sdf_bound_over_proved_intervals_m=max(
                (v[3] for v in leaves), default=None
            ),
        )
        if not unresolved:
            obs = {}
            for a, b, x, upper, val in leaves:
                ww = closest_cell(au, state, x, 1, val)
                cell = ww["cell"]
                k = cell if cell is not None else str(ww["index"])
                obs.setdefault(k, []).append([a, b, float(upper)])
            out["blocking_cells_and_covered_joint2_intervals"] = obs
        else:
            out["widest_unresolved_intervals"] = sorted(
                unresolved, key=lambda v: -v[2]
            )[:4]
        rows.append(out)
    target_files = sorted(p.glob("radial_*.json"))
    writers = [r for f in target_files for r in read(f)["reported_diverse_witnesses"]]
    yaws = np.unique([v["q"][0] for v in writers])
    qualified = [
        a
        for a in rows
        if a["proved_full_joint2"]
        and float(yaws.max()) < a["q1_barrier_rad"] < start[0]
    ]
    source = grid_file if grid_file else base
    out = dict(
        map_source=str(source),
        map_sha256=sha(source),
        fixed_required_link="link2",
        lower_joint2_rad=float(lo),
        upper_joint2_rad=float(hi),
        link2_revolute_lever_bound_m_per_rad=lever,
        pose_yaws_rad=[float(yaws.min()), float(yaws.max())],
        tested_yaws=rows,
        barriers_between_all_retained_writers_and_start=len(qualified),
        scope="A continuous joint-limited path to each of the retained negative-yaw poses must cross every stated intermediate yaw. With later maps the result applies only if all witness cells retain their nonfree states. Unexamined optical construction families can have other yaw values.",
    )
    if positive:
        out["scope"] = (
            "Positive-yaw discontinuity tests for additional prerequisite cameras. Each proved section blocks link2 for all legal joint2 values and all distal joints on this named map."
        )
    save_json(
        p / (("yaw_positive_" if positive else "yaw_barrier_") + mark + ".json"), out
    )
    print(
        mark, [(x["q1_barrier_rad"], x.get("n_unresolved")) for x in rows], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--grid", type=Path)
    p.add_argument("--positive", action="store_true")
    a = p.parse_args()
    run(a.workspace, a.grid, a.positive)
