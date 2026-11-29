"""Score prospective S5 and speed-inflated measured-body S2 using causal native map bounds."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import replay
from calibrate_tracking_envelope import (
    MODEL,
    aligned_frames,
    displacements,
    primitive_samples,
    reference_stream,
    save_json,
    sha,
)
from compute_fixed_mount_mask import RobotGeometry, distance, radius
from directional_guards import STUDY, read
from f2_speed_calibration import ee_speed, group_speed, velocity_states
from f2_speed_margins import evaluate
from observation_gain import INF
from score_tracking_stops import native_knowledge, possible_inputs
from unknown_distance_tracking import LIFETIME, endpoint_transform


def aligned_tracking(geometry, z, lo, hi):
    stamps, received, state, bag_hash = velocity_states(z, geometry.joints)
    refs = reference_stream(z, geometry.joints)
    t, qv, actual, speed, coverage = aligned_frames(
        [(s, q + v, v) for s, q, v in refs], stamps, state[:, :7], lo, hi
    )
    order = np.argsort(received, kind="stable")
    delivered = np.searchsorted(received[order], t, side="right") - 1
    if (delivered < 0).any():
        raise ValueError("No causal measured velocity")
    idx = np.maximum.accumulate(order)[delivered]
    if (stamps[idx] > t).any():
        raise ValueError("Future measured velocity")
    links = sorted(set(geometry.geometry_by_link) - set(geometry.fixed_links))
    endpoint = endpoint_transform(geometry)
    measured = state[idx]
    qref = qv[:, :7]
    refpose = geometry.poses(links, qref)
    actpose = geometry.poses(links, actual)
    lower = np.zeros((len(t), len(links)))
    upper = np.zeros_like(lower)
    for idx, link in enumerate(links):
        shape = [primitive_samples(p) for p in geometry.geometry_by_link[link]]
        for j in range(0, len(t), 384):
            sl = slice(j, j + 384)
            lower[sl, idx], upper[sl, idx] = displacements(
                refpose[link][sl], actpose[link][sl], shape
            )
    use = (stamps >= lo) & (stamps <= hi)
    physical = state[use]
    pmps = ee_speed(geometry, physical[:, :7], physical[:, 7:], endpoint)
    sample = dict(
        links=links,
        t_ns=t,
        lower_m=lower,
        upper_m=upper,
        reference_mps=ee_speed(geometry, qref, qv[:, 7:], endpoint),
        measured_mps=ee_speed(geometry, measured[:, :7], measured[:, 7:], endpoint),
        reference_max_joint_rad_s=speed,
        measured_max_joint_rad_s=np.abs(measured[:, 7:]).max(axis=1),
    )
    return sample, stamps[use], physical[:, :7], pmps, coverage, bag_hash


def causal_states(
    times, cell_ids, inside, prior, known_by, through, possible_input, complete
):
    """Last known-UNKNOWN observation and complete source bound constrain time of map insertion."""
    ids = cell_ids[inside]
    t = times[:, None]
    sure = np.ones((len(t), len(inside)), bool)
    maybe = sure.copy()
    sure[:, inside] = (through[ids] >= t) | (
        ~prior[ids] & (possible_input[ids] > t) & (t < complete)
    )
    maybe[:, inside] = known_by[ids] > t
    if np.any(sure & ~maybe):
        raise ValueError("Conflicting native and input chronology")
    return sure, maybe


def grid_near(center, reach):
    # Extend the same raster past map bounds. Its outside centers are forbidden.
    lo = np.ceil((center.min(0) - reach - replay.LO) / replay.RES - 1e-9).astype(int)
    hi = np.floor((center.max(0) + reach - replay.LO) / replay.RES + 1e-9).astype(int)
    if np.any(hi < lo):
        return np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, bool)
    ijk = np.stack(
        np.meshgrid(*(np.arange(a, b + 1) for a, b in zip(lo, hi)), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    inside = np.all((ijk >= 0) & (ijk < replay.SHAPE), axis=1)
    cid = np.zeros(len(ijk), int)
    cid[inside] = np.ravel_multi_index(ijk[inside].T, replay.SHAPE)
    return replay.LO + replay.RES * ijk, cid, inside


def score_clearance(
    geometry, times, q, speeds, artifact, knowledge, deployed_fixed=None
):
    """Exact nearest in each evidence set; a bounding sphere proves all omitted centers farther."""
    prior, known_by, through, possible, complete = knowledge
    prior = np.array(prior, bool)
    links = list(artifact["links"])
    if set(links) != set(geometry.geometry_by_link) - set(geometry.fixed_links):
        raise ValueError("The metric requires every moving link including link1")
    plist = [p for p in geometry.primitives if p["link"] in links]
    poses = geometry.poses(links, q)
    bands = group_speed(speeds)
    # Axes: raw/F2/deployed, definite/possible, physical frame.
    n = len(times)
    per_link = {}
    for link in links:
        dynamic = np.asarray(artifact["links"][link]["margin_m"])[bands]
        deployed = (
            dynamic if deployed_fixed is None else np.full(n, deployed_fixed[link])
        )
        per_link[link] = np.stack([np.zeros(n), dynamic, deployed])
    gap = np.full((3, 2, n), np.inf)
    nearest_link = np.zeros((3, 2, n), np.int16)
    nearest_xyz = np.zeros((3, 2, n, 3))
    within_eps = 1e-8
    pending = np.arange(n)
    for cap in (0.035, 0.065, 0.12, 0.24, 0.5, 1.0, 2.5):
        if not len(pending):
            break
        for start in range(0, len(pending), 96):
            sel = pending[start : start + 96]
            t = times[sel]
            for p in plist:
                link = p["link"]
                li = links.index(link)
                m = per_link[link][:, sel]
                mat = poses[link][sel] @ p["origin"]
                cut = radius(p) + cap + m.max() + within_eps
                xyz, cid, inside = grid_near(mat[:, :3, 3], cut)
                viable = (~inside) | (known_by[cid] > t.min())
                xyz, cid, inside = xyz[viable], cid[viable], inside[viable]
                if not len(cid):
                    continue
                local = np.einsum(
                    "nci,nij->ncj", xyz[None] - mat[:, None, :3, 3], mat[:, :3, :3]
                )
                ds = distance(p, local)
                certain, possible_mask = causal_states(
                    t, cid, inside, prior, known_by, through, possible, complete
                )
                for k, mask in enumerate((certain, possible_mask)):
                    reduced = np.where(mask, ds, np.inf)
                    best = reduced.argmin(axis=1)
                    mins = reduced[np.arange(len(sel)), best]
                    for level, value in enumerate(mins - m):
                        improve = value < gap[level, k, sel]
                        use = sel[improve]
                        gap[level, k, use] = value[improve]
                        nearest_link[level, k, use] = li
                        nearest_xyz[level, k, use] = xyz[best[improve]]
        pending = pending[np.max(gap[:, :, pending], axis=(0, 1)) > cap]
    if len(pending) or not np.isfinite(gap).all():
        raise ValueError("Nearest unknown center is outside the search certificate")
    if np.any(gap[:, 1] - gap[:, 0] > 1e-10) or np.any(gap[1:] - gap[0] > 1e-10):
        raise ValueError("Clearance bounds are inconsistent")

    def summarize(level):
        exact = abs(gap[level, 0] - gap[level, 1]) < 1e-10
        lower = gap[level, 1]
        upper = gap[level, 0]
        yes = upper <= within_eps
        can = lower <= within_eps

        def episodes(mask):
            return int(np.sum(mask & ~np.r_[False, mask[:-1]]))

        def witness(k, j=None):
            if j is None:
                j = int(np.argmin(gap[level, k]))
            link = links[nearest_link[level, k, j]]
            center = nearest_xyz[level, k, j]
            return dict(
                ros_ns=int(times[j]),
                center_m=center.tolist(),
                link=link,
                end_effector_speed_mps=float(speeds[j]),
                bin=int(bands[j]),
                margin_m=float(per_link[link][level, j]),
                net_signed_clearance_m=float(gap[level, k, j]),
            )

        def first(k, mask):
            matched = np.flatnonzero(mask)
            return None if not len(matched) else witness(k, matched[0])

        return dict(
            samples=n,
            violating_frames=int(yes.sum()),
            confirmed_violating_frames=int(yes.sum()),
            possible_violating_frames=int(can.sum()),
            ambiguous_only_frames=int((can & ~yes).sum()),
            confirmed_episodes=episodes(yes),
            possible_episodes=episodes(can),
            min_clearance_m=float(upper.min())
            if np.isclose(upper.min(), lower.min(), rtol=0, atol=1e-10)
            else None,
            minimum_clearance_interval_m=[float(lower.min()), float(upper.min())],
            first_definite_unknown_violation=first(0, yes),
            first_possible_unknown_violation=first(1, can),
            confirmed_violating_frames_by_actual_speed_bin=np.bincount(
                bands[yes], minlength=6
            ).tolist(),
            possible_violating_frames_by_actual_speed_bin=np.bincount(
                bands[can], minlength=6
            ).tolist(),
            worst_definite_unknown=witness(0),
            worst_possible_unknown=witness(1),
            identical_clearance_bounds_frames=int(exact.sum()),
            source="full moving body; outward positive signed Euclidean solid-to-center distance less selected link margin; lower clearance uses all not-proven-known cells, upper uses guaranteed UNKNOWN, including outside the native grid",
        )

    return summarize(0), summarize(1), summarize(2), gap


def run(root, stage, tag, dst, s5_only=False):
    d = root / STUDY / "612_round6"
    stage = d / stage
    artifact_file = d / "f2/tracking_speed_envelope.json"
    artifact = read(artifact_file)
    if sha(artifact_file) != read(d / "f2/frozen_receipt.json")["sha256"]:
        raise ValueError("Changed frozen speed envelope")
    case = stage / "window_inputs" / tag
    tmp = root / ".runtime_tmp" / tag
    src = case if (case / "baseline/fixed/runtime").is_dir() else tmp
    runtime = src / "baseline/fixed/runtime"
    (archive,) = runtime.glob("*_live_" + tag + ".zip")
    rec = read(src / "baseline/runs" / (tag + ".json"))
    win = rec["result"]["benchmark_window"]
    lo, hi = win["start_ros_ns"], win["end_ros_ns"]
    model = runtime / MODEL
    if not model.exists():
        model = root / STUDY / "612_round3/replay_runtime" / MODEL
    g = RobotGeometry(model)
    if (
        not win["valid"]
        or sha(archive) != rec["result"]["archive_sha256"]
        or g.sha != artifact["urdf_sha256"]
    ):
        raise ValueError("Frozen geometry or recording identity mismatch")
    endpoint = endpoint_transform(g)
    if endpoint[2] != artifact["endpoint_urdf_sha256"]:
        raise ValueError("EE extrinsic model mismatch")
    active = rec["actual_environment"].get("CARE_SPEED_SCHEDULED_MARGIN") == "true"
    old = root / STUDY / "612_round5/e1/tracking_envelope.json"
    deployed_name = (
        "tracking_speed_envelope.json" if active else "tracking_envelope.json"
    )
    deployed = next(
        (
            p / deployed_name
            for p in (runtime, tmp / "baseline/fixed/runtime")
            if (p / deployed_name).is_file()
        ),
        None,
    )
    expected = artifact_file if active else old
    deployment_info = case / "deployment.json"
    retained_signature = (
        read(deployment_info)["handoff_612_changes"].get(deployed_name)
        if deployment_info.is_file()
        else None
    )
    if (
        deployed is None or sha(deployed) != sha(expected)
    ) and retained_signature != sha(expected):
        raise ValueError("Unverified deployed tracking margin")
    if rec["actual_environment"].get("CARE_TRACKING_SAFETY_MARGIN") != "true":
        raise ValueError("Tracking safety margin inactive")
    fixed = (
        None
        if active
        else {link: r["tracking_inflation_m"] for link, r in read(old)["links"].items()}
    )
    with ZipFile(archive) as z:
        data, times, q, speeds, align, bhash = aligned_tracking(g, z, lo, hi)
        s5, byrole, trans = evaluate({tag: data}, artifact)
        out = dict(
            schema="care_f2_new_window_v1",
            stage=stage.name,
            tag=tag,
            artifact_sha256=sha(artifact_file),
            actual_speed_schedule_enabled=active,
            deployed_tracking_artifact_sha256=sha(expected),
            archive_sha256=sha(archive),
            bag_sha256=bhash,
            urdf_sha256=g.sha,
            s5=dict(
                s5, by_velocity_role=byrole, stationary_maxima=trans, alignment=align
            ),
            speed_bins_measured_counts=np.bincount(
                group_speed(speeds), minlength=6
            ).tolist(),
            physical_frames=len(times),
        )
        if not s5_only:
            c0 = read(stage / "c0" / (tag + ".json"))
            if (
                len(times)
                != c0["unknown_distance"]["replayed_full_grid"]["all_links"]["samples"]
                or out["archive_sha256"] != c0["archive_sha256"]
            ):
                raise ValueError(
                    "Whole measured-state stream and baseline provenance do not match"
                )
            initial = int(c0["unknown_distance"]["source"]["initial_snapshot_ros_ns"])
            if (
                hi - initial >= LIFETIME * 1e9
                or c0["unknown_distance"]["source"]["longest_possible_free_age_s"]
                >= LIFETIME
            ):
                raise ValueError(
                    "Monotone historical bound would exceed confidence lifetime"
                )
            prior, possible, _hit, complete = possible_inputs(z, stage, tag)
            known, through, _occupied, files = native_knowledge(case, prior, initial)
            out["s2_raw"], out["s2_inflated"], out["s2_deployed"], gaps = (
                score_clearance(
                    g,
                    times,
                    q,
                    speeds,
                    artifact,
                    (prior, known, through, possible, complete),
                    fixed,
                )
            )
            out["coverage"] = dict(
                map_epoch=files,
                initial_ros_ns=initial,
                window_start_ros_ns=lo,
                window_end_ros_ns=hi,
                known_lifetime_s=LIFETIME,
                first_unrecorded_possible_input_ns=int(complete)
                if complete < INF
                else None,
                physical_frames_before_source_coverage_end=int(
                    (times < complete).sum()
                ),
                complete_query_source_files=True,
                complete_global_native_snapshots=False,
                interpretation="A natively observed positive labels a cell known only at the retained map revision time. Monotonicity is checked before the confidence expiry. Earlier independent source evidence bounds a possible transition only. Negative source evidence needs complete input. Both nearest bounds scan the entire center lattice, all moving collision solids and the selected speed bin.",
            )
            target = dst.parent / "clearance_frames" / (tag + ".npz")
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                target,
                t_ns=times,
                measured_ee_mps=speeds,
                raw_definite=gaps[0, 0],
                raw_possible=gaps[0, 1],
                inflated_definite=gaps[1, 0],
                inflated_possible=gaps[1, 1],
                deployed_definite=gaps[2, 0],
                deployed_possible=gaps[2, 1],
            )
            out["clearance_frames_sha256"] = sha(target)
    save_json(dst, out)
    print(
        tag,
        "S5",
        s5["confirmed_overruns"],
        s5["possible_overruns"],
        "S2",
        out.get("s2_inflated", {}).get("minimum_clearance_interval_m"),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument(
        "--stage", choices=["base", "f1", "f1r", "f2", "f3", "f5"], required=True
    )
    p.add_argument("--tag", required=True)
    p.add_argument("--s5-only", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    root = a.workspace.resolve()
    study = root / STUDY / "612_round6"
    default_dir = study / "f2" / ("prospective_s5" if a.s5_only else "new_windows")
    if a.stage == "f1r":
        default_dir = study / "f1r" / ("prospective_s5" if a.s5_only else "speed_guard")
    run(
        root,
        a.stage,
        a.tag,
        a.output or default_dir / (a.tag + ".json"),
        a.s5_only,
    )
