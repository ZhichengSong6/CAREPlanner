"""Look for continuous shoulder and elbow barriers inside the proven base-yaw aperture."""

import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from j2_time_diagnosis import closest_cell
from oracle_exploration import STUDY, read


def section(audit, state, fixed, free, bounds, links, angle, maximum=75000):
    lever = np.stack([audit.table.rows[audit.scene.links[l]][0] for l in links])
    radii = np.array(
        [audit.table.at_speed(audit.scene.links[l], 0.0).r_m for l in links]
    )
    omitted = sorted(set(range(7)) - {fixed} - set(free))
    if omitted and np.any(lever[:, omitted] > 0):
        raise ValueError("Residual depends on unsearched downstream joints")
    lo = np.array([bounds[j][0] for j in free])
    hi = np.array([bounds[j][1] for j in free])
    active = [((lo + hi) / 2, (hi - lo) / 2)]
    ledger = []
    evaluated = 0
    undecided = []
    counter = None
    minimum_clearance = -1e30
    witness = {}
    while active and evaluated < maximum:
        batch = active[:400]
        active = active[400:]
        centres = np.stack([m for m, h in batch])
        widths = np.stack([h for m, h in batch])
        q = np.zeros((len(batch), 7))
        q[:, fixed] = angle
        q[:, free] = centres
        ds = audit.distances(q)[:, links]
        upper = ds + widths @ lever[:, free].T
        minimum_clearance = max(
            minimum_clearance, float((ds - radii).min(axis=1).max())
        )
        for k, (mid, half) in enumerate(batch):
            safe = ds[k] - radii
            if np.all(safe > 1e-9):
                counter = dict(
                    q=q[k].tolist(),
                    per_link_m=ds[k].tolist(),
                    per_link_static_spare_m=safe.tolist(),
                )
                break
            lim = int(np.argmin(upper[k] - radii))
            if upper[k, lim] < radii[lim] - 1e-8:
                key = links[lim]
                nom = float(upper[k, lim] - radii[lim])
                ledger.append(
                    [
                        mid.tolist(),
                        half.tolist(),
                        int(key),
                        float(ds[k, lim]),
                        float(upper[k, lim]),
                    ]
                )
                if key not in witness or witness[key]["certified_margin_m"] < nom:
                    witness[key] = dict(
                        q=q[k].tolist(),
                        effective_m=float(ds[k, lim]),
                        certified_margin_m=nom,
                    )
                continue
            axis = int(np.argmax(np.max(lever[:, free], axis=0) * half))
            newhalf = half.copy()
            newhalf[axis] *= 0.5
            if newhalf[axis] < 1e-7:
                undecided.append([mid.tolist(), half.tolist()])
                continue
            offset = np.zeros_like(mid)
            offset[axis] = newhalf[axis]
            active.append((mid - offset, newhalf))
            active.append((mid + offset, newhalf))
        evaluated += len(batch)
        if counter:
            break
    if not counter:
        for l, v in witness.items():
            v["nearest"] = closest_cell(
                audit, state, np.array(v["q"]), l, v["effective_m"]
            )
    for m, h in active:
        undecided.append([m.tolist(), h.tolist()])
    return dict(
        axis=fixed,
        free_axes=free,
        fixed_rad=angle,
        intervals={i: list(interval) for i, interval in bounds.items()},
        links=[audit.scene.links[l] for l in links],
        link_indices=links,
        lever_by_axis_m=lever.tolist(),
        static_radius_m=radii.tolist(),
        evaluated_centres=evaluated,
        full_section_excluded=not counter and not undecided,
        unresolved_boxes=len(undecided),
        counterexample_to_proximal_bound=counter,
        blocked_leaf_count=len(ledger),
        max_sample_minimum_spare_m=minimum_clearance,
        upper_bound_witness_nearest=witness,
    ), ledger


def run(root, variant):
    d = root / STUDY / "612_round10"
    p = d / "j4/baseline"
    dest = p / "start_aperture" / "continuous" / variant
    dest.mkdir(parents=True, exist_ok=True)
    s = Scene(root, "baseline")
    au = ProfileAudit(
        s, d.parent / "612_round9/i1/g2_measured_brake_envelope.json", "g2"
    )
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        gr = z["state"].copy()
    closure = p / ("closure/derivations_" + variant + ".npz")
    with np.load(closure) as z:
        free = z["indices"][:, 0] >= 0
    gr[free & (gr != 2)] = 1
    au.grid(gr)
    base = read(p / "closure/yaw_reachable.json")["variants"][variant][
        "bounding_yaw_interval_rad"
    ]
    bounds = {i: [float(s.cert.lower[i]), float(s.cert.upper[i])] for i in range(7)}
    bounds[0] = base
    output = []
    for fixed, axs, links, angles in [
        (1, [0, 2], [0, 1, 2], [0.115, 0.135, 0.15, 0.18, 0.22, 0.3, 0.40, 0.475]),
        (
            3,
            [0, 1, 2],
            [0, 1, 2, 3],
            [0.38, 0.45, 0.52, 0.60, 0.75, 0.95, 1.2, 1.55, 2.0],
        ),
    ]:
        sides = []
        for sign in [-1, 1]:
            for value in angles:
                label = "q%d_%s_%d" % (
                    fixed + 1,
                    "pos" if sign > 0 else "neg",
                    round(value * 1000),
                )
                result, rows = section(au, gr, fixed, axs, bounds, links, sign * value)
                if result["full_section_excluded"]:
                    with gzip.open(dest / (label + ".boxes.json.gz"), "wt") as f:
                        json.dump(rows, f, separators=(",", ":"))
                    result["leaf_sha256"] = sha(dest / (label + ".boxes.json.gz"))
                output.append(result)
                print(
                    variant,
                    label,
                    result["full_section_excluded"],
                    result["evaluated_centres"],
                    result["unresolved_boxes"],
                    flush=True,
                )
                if result["full_section_excluded"]:
                    sides.append(sign * value)
                    break
        if len(sides) == 2:
            bounds[fixed] = sorted(sides)
        save_json(
            dest / "result.json",
            dict(
                source_map_sha256=sha(closure),
                original_native_map_sha256=sha(d / "j3/baseline/B3/map.npz"),
                upper_map_free_cells=int(free.sum()),
                q_bounds_for_reachable_motion=bounds,
                accepted_start_yaw_proof=sha(p / "closure/yaw_reachable.json"),
                tested=output,
                method="Signed native nearest unsafe cell distance for every tested proximal link at the centre, plus that link's per-ancestor lever times each interval half-width. One link whose upper distance is below its original hold radius excludes the whole box. A surviving mid-point or unfinished subdivision only invalidates the claimed proximal separator.",
            ),
        )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--variant", default="relaxed_union_of_verified_transits")
    a = p.parse_args()
    run(a.workspace, a.variant)
