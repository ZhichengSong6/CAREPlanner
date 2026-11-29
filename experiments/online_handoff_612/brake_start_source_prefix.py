"""Check the physical path from each admissible measured seed up to brake publication."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brake_start_envelope import geometry, physics_slice, save_csv, speed_bin
from brake_start_source_age import MAX_AGE
from brake_start_trials import MODEL, STUDY, read
from calibrate_tracking_envelope import displacements, save_json, sha


def prefix_bounds(poses, primitives, indices):
    """Sum physical one-step material distances; refine selected origins directly."""
    _, steps = displacements(poses[:-1], poses[1:], primitives)
    arc = np.r_[np.cumsum(steps[::-1])[::-1], 0.0][::2]

    def direct(i):
        end = poses[2 * i :]
        return displacements(np.broadcast_to(end[0], end.shape), end, primitives)

    exact = {i: direct(i) for i in indices}
    return arc, exact


def one(job):
    w, out, co, p = job
    previous = read(p)
    index = previous["index"]
    entry = read(out / co / "trials" / p.name)
    model = read(out / "v3_age50_brake_start.json")
    t = previous["trigger_ns"]
    data = physics_slice(
        out / co / "sessions" / entry["session"] / "physics.bin", t - MAX_AGE, t
    )
    # The trigger's post-step pose is included so both intervals overlap.
    q = np.stack((data["q"], data["post_q"]), axis=1).reshape(-1, 7)
    latest = int(np.searchsorted(data["ns"], previous["latest_source_header_ns"]))
    if int(data["ns"][latest]) != previous["latest_source_header_ns"]:
        raise ValueError("Missing true latest source")
    g, points = geometry(w / MODEL)
    poses = g.poses(list(model["links"]), q)
    rows = []
    for link, frozen in model["links"].items():
        post = previous["links"][link]
        phys, signed = (
            np.asarray(post[k])
            for k in ("measured_seed_speed_mps", "signed_seed_speed_mps")
        )
        if len(phys) != len(data):
            raise ValueError("Mismatched motion source arrays")
        table = np.array([np.nan if v is None else v for v in frozen["s_m"]])
        roles = [("measured", phys), ("signed", signed)]
        arc, direct = prefix_bounds(poses[link], points[link], [latest])
        # Only refit a geometric upper to the same observed poses, never the frozen envelope.
        refine = np.any([arc > table[speed_bin(v)] + 1e-10 for _, v in roles], axis=0)
        for i in np.flatnonzero(refine):
            if i not in direct:
                end = poses[link][2 * i :]
                direct[i] = displacements(
                    np.broadcast_to(end[0], end.shape), end, points[link]
                )
        lower = np.zeros(len(data))
        for i, (lo, hi) in direct.items():
            arc[i] = min(arc[i], np.max(hi))
            lower[i] = np.max(lo)
        if np.any(lower > arc + 1e-8):
            raise ValueError("Material upper below witness")
        for role, v in roles:
            b = speed_bin(v)
            bound = table[b]
            valid = (v <= frozen["max_calibrated_speed_mps"] + 1e-10) & np.isfinite(
                bound
            )
            difference = np.where(valid, arc - bound, -np.inf)
            worst = int(np.argmax(difference)) if np.any(valid) else None
            rows.append(
                dict(
                    cohort=co,
                    index=index,
                    link=link,
                    role=role,
                    all_ode_phases=len(v),
                    outside_domain=int((~valid).sum()),
                    prefix_upper_exceeding=int(np.sum(valid & (arc > bound + 1e-10))),
                    prefix_witness_exceeding=int(
                        np.sum(valid & (lower > bound + 1e-10))
                    ),
                    worst_spare_m=None if worst is None else float(-difference[worst]),
                    worst_source_ros_ns=None
                    if worst is None
                    else int(data["ns"][worst]),
                    actual_source_ns=previous["latest_source_header_ns"],
                    actual_source_age_ms=previous["actual_latest_source_age_ms"],
                    actual_source_origin_to_trigger_prefix_upper_m=float(arc[latest]),
                    trigger_to_settled_m=post["s_trigger_m"],
                    actual_source_to_settled_upper_m=max(
                        float(arc[latest]), post["s_latest_source_m"]
                    ),
                    all_ages_max_prefix_upper_m=float(max(arc)),
                )
            )
    return rows


def run(w, out, cohorts):
    files = [
        (w, out, co, p)
        for co in cohorts
        for p in sorted((out / co / "source_age").glob("*.json"))
    ]
    if not files:
        raise ValueError("No 50-ms seed records")
    with ProcessPoolExecutor(max_workers=5) as ex:
        rows = [r for batch in ex.map(one, files, chunksize=2) for r in batch]
    tag = "calibration" if len(cohorts) > 1 else cohorts[0]
    path = out / ("source_pretrigger_" + tag + ".csv")
    save_csv(path, rows)

    def ids(key):
        return sorted({(r["cohort"], r["index"]) for r in rows if r[key]})

    summary = dict(
        covered_physical_brakes=len(files),
        link_role_seed_cases=sum(r["all_ode_phases"] for r in rows),
        outside_trials=ids("outside_domain"),
        prefix_upper_exceeding_trials=ids("prefix_upper_exceeding"),
        prefix_witness_exceeding_trials=ids("prefix_witness_exceeding"),
        smallest_supported_spare_m=min(
            r["worst_spare_m"] for r in rows if r["worst_spare_m"] is not None
        ),
        max_realized_latest_source_age_ms=max(r["actual_source_age_ms"] for r in rows),
        largest_origin_choice_increase_m=max(
            r["actual_source_to_settled_upper_m"] - r["trigger_to_settled_m"]
            for r in rows
        ),
        frozen_sha256=sha(out / "v3_age50_brake_start.json"),
        csv_sha256=sha(path),
        source_sha256=sha(Path(__file__)),
    )
    save_json(path.with_suffix(".json"), summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--cohorts", nargs="+", required=True)
    a = p.parse_args()
    w = Path(__file__).resolve().parents[2]
    run(w, a.workspace.resolve() / STUDY / "612_round7/g1", a.cohorts)
