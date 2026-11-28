"""Report three frozen-evidence alternatives on real measured frames and original decisions."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path

import numpy as np

from audit_mount_envelope import replay
from audit_volumetric_unknown import URDF, models, transforms
from compute_fixed_mount_mask import ORIGIN, RESOLUTION, RobotGeometry, distance, radius
from directional_guards import STUDY, load_inputs, read
from e2_evidence_replay import (
    CLASSES,
    VARIANTS,
    MISSING,
    same_link_center_distances,
    signature,
)
from e2_window_inputs import historical, write

POLICIES = ("scheme1", "scheme2", "scheme3")
POPS = ("signed", "rejected", "raw_admission_rejected", "cancelled")
GEOM_EPS = 1e-12


def cohort(tag):
    if tag.startswith("c615e1r"):
        return "E1_revised"
    if tag.startswith("c615e1"):
        return "E1"
    if tag.startswith("c615e4"):
        return "E4_directed"
    if tag.startswith("c614d2"):
        return "D2"
    if tag.startswith("c614d4margin"):
        return "D4_final"
    return "D4_development" if tag.startswith("c614d4") else "historical52"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def covered_runs(mask, t, end):
    """Identify consecutive positive measured samples. Do not bridge any missing sample gap."""
    if not len(t):
        return []
    typical = np.median(np.diff(t)) if len(t) > 1 else 10000000
    grid = np.arange(len(t))
    gaps = np.diff(t) > 1.5 * typical
    starts = np.flatnonzero(mask & np.r_[True, (~mask[:-1]) | gaps])
    stops = np.flatnonzero(mask & np.r_[(~mask[1:]) | gaps, True])
    if len(starts) != len(stops):
        raise AssertionError("Episode boundaries disagree")
    next_t = np.r_[t[1:], end]
    right = np.where(np.r_[gaps, False], t + typical, next_t)
    return [
        (int(grid[a]), int(grid[b]), int(min(end, right[b])))
        for a, b in zip(starts, stops)
    ]


def measure(v, lo, hi, t, end):
    mask = (v > 0) | (lo > GEOM_EPS)
    may = mask | (hi > GEOM_EPS)
    spans = covered_runs(mask, t, end)
    return dict(
        frames=len(t),
        proven_frames=int(mask.sum()),
        possible_frames=int(may.sum()),
        episodes=len(spans),
        measured_duration_ros_s=sum(
            max(0, bns - int(t[a])) * 1e-9 for a, _, bns in spans
        ),
        depth_p50_mm=float(np.percentile(lo, 50) * 1e3),
        depth_p99_mm=float(np.percentile(lo, 99) * 1e3),
        max_proven_depth_mm=float(lo.max() * 1e3),
        max_upper_mm=float(hi.max() * 1e3),
        volume_p50_cm3=float(np.percentile(v, 50)),
        volume_p99_cm3=float(np.percentile(v, 99)),
        peak_volume_cm3=float(np.max(v)),
    ), spans


def stop_proxy(score, candidate_rows, variant, policy):
    """Withhold failing original wire segments under their original wall-clock acceptance schedule."""
    signed = {
        int(r["execution_stamp_ns"]): r.get("outcomes", {}).get(variant, {}).get(policy)
        for r in candidate_rows
        if r["population"] == "signed"
    }
    tr = sorted(
        (float(r["tracker_accept_wall_s"]), int(r["exec_ns"]))
        for r in score["timeline"]["trajectories"]
        if r["tracker_accept_wall_s"] is not None
    )
    end = sum(v["wall_span_s"] for v in score["timeline"]["per_second"])
    stationary = [
        (r["wall_from_s"], r["wall_to_s"]) for r in score["timeline"]["episodes"]
    ]
    original_stop = sum(b - a for a, b in stationary)
    if abs(original_stop - score["metrics"]["M2_near_static_s"]) > 0.0001:
        raise ValueError(
            "Static episode partition differs from the original measured total"
        )

    def quantify(accept_uncertain):
        blocked = moving = unknown = 0.0
        for (a, stamp), b in zip(tr, [q[0] for q in tr[1:]] + [end]):
            a = max(0, min(a, end))
            b = max(a, min(b, end))
            ov = sum(max(0.0, min(b, y) - max(a, x)) for x, y in stationary)
            outcome = signed.get(stamp)
            if outcome is None:
                unknown += b - a
                if not accept_uncertain:
                    continue
            elif (
                outcome["first_possible" if accept_uncertain else "first_proven"]
                is None
            ):
                continue
            blocked += b - a
            moving += max(0.0, b - a - ov)
        return blocked, moving, unknown

    low, mlo, uncertain = quantify(False)
    high, mhi, _ = quantify(True)
    return dict(
        window_wall_s=end,
        original_static_wall_s=original_stop,
        new_additional_static_lower_bound_s=0.0,
        new_additional_static_upper_bound_s=max(0.0, end - original_stop),
        withheld_source_exposure_proven_s=low,
        withheld_source_exposure_possible_s=high,
        measured_moving_exposure_proven_s=mlo,
        measured_moving_exposure_possible_s=mhi,
        exposure_without_matched_original_decision_s=uncertain,
    )


def bounds_and_extent(geom, poses):
    """Minimum clearance to the actual finite grid box across all moving collision solids."""
    _, kinds, owners, sizes = models(geom)
    lower = np.asarray(ORIGIN) - RESOLUTION / 2
    upper = lower + np.asarray(replay.SHAPE) * RESOLUTION
    minimum = float("inf")
    outside = 0
    for offset in range(0, len(poses), 512):
        tf = transforms(geom, poses[offset : offset + 512])
        d = np.full(len(tf), np.inf)
        for i in np.flatnonzero(owners >= 0):
            rot = tf[:, i, :, :3]
            if kinds[i] == 0:
                e = abs(rot) @ sizes[i]
            elif kinds[i] == 1:
                e = (
                    np.sqrt(rot[:, :, 0] ** 2 + rot[:, :, 1] ** 2) * sizes[i, 0]
                    + abs(rot[:, :, 2]) * sizes[i, 2]
                )
            else:
                e = sizes[i, 0]
            cent = tf[:, i, :, 3]
            d = np.minimum(
                d,
                np.minimum(
                    (cent - e - lower).min(axis=-1), (upper - cent - e).min(axis=-1)
                ),
            )
        minimum = min(np.min(d), minimum)
        outside += int(np.sum(d < -1e-9))
    return dict(
        poses=len(poses),
        outside_poses=outside,
        minimum_map_boundary_clearance_m=minimum if len(poses) else None,
    )


def q0_height(geom, data, meta):
    """Recover the synthetic initial frame's volume to remove it from the native height integral."""
    links, _, owners, _ = models(geom)
    totals = np.zeros((len(links), int(replay.SHAPE[2]), 2, len(CLASSES)), np.int64)
    qtf = transforms(geom, data["q0"][None])[0]
    lower = np.asarray(ORIGIN) - RESOLUTION / 2
    dims = replay.SHAPE * 5
    seen = [set() for _ in links]
    ray = data["rays"]
    packets = int(np.searchsorted(data["packets"], meta["start"], side="right"))
    for i, p in enumerate(geom.primitives):
        j = owners[i]
        if j < 0:
            continue
        center = qtf[i, :, 3]
        extent = radius(p)
        low = np.maximum(0, np.floor((center - extent - lower) / 0.01).astype(int))
        high = np.minimum(
            dims - 1, np.floor((center + extent - lower) / 0.01).astype(int)
        )
        ijk = np.stack(
            np.meshgrid(
                *(np.arange(a, b + 1) for a, b in zip(low, high)), indexing="ij"
            ),
            axis=-1,
        ).reshape(-1, 3)
        coords = lower + (0.5 + ijk) * 0.01
        ijk = ijk[distance(p, (coords - center) @ qtf[i, :, :3]) <= 2e-10]
        keys = np.ravel_multi_index(ijk.T, tuple(dims))
        use = np.fromiter((int(x) not in seen[j] for x in keys), bool, count=len(keys))
        seen[j].update(map(int, keys))
        ijk = ijk[use]
        coarse = np.ravel_multi_index((ijk // 5).T, tuple(replay.SHAPE))
        subs = np.ravel_multi_index((ijk % 5).T, (5, 5, 5))
        first = ray[coarse * 125 + subs]
        valid = (first > 0) & (first <= packets)
        occupied = data["first_hit"][coarse] <= meta["start"]
        certified = data["first_free"][coarse] <= meta["start"]
        cat = np.select(
            [occupied, data["prior"][coarse] != 0, certified, valid],
            [6, 0, 5, 1],
            default=4,
        )
        np.add.at(totals, (j, ijk[:, 2] // 5, 0, cat), 1)
        np.add.at(totals, (j, ijk[:, 2] // 5, 1, np.where(occupied, 6, 0)), 1)
    return totals


def real_scene(meta):
    return "height_clutter" if meta["scene"] == "height_clutter" else "empty"


def exact_center_distances(geometry, q0, cells):
    """Every closed-cube intersection uses the nearest point of any solid on the same link."""
    tf = transforms(geometry, q0[None])[0]
    updated = 0
    for link in geometry.geometry_by_link:
        rows = [c for c in cells if c["link"] == link]
        if not rows:
            continue
        coords = np.array([c["center_xyz"] for c in rows])
        ds = np.minimum.reduce(
            [
                distance(p, (coords - tf[i, :, 3]) @ tf[i, :, :3])
                for i, p in enumerate(geometry.primitives)
                if p["link"] == link
            ]
        )
        for row, sd in zip(rows, ds):
            updated += int(abs(row["center_signed_distance_m"] - sd) > 1e-9)
            row["center_signed_distance_m"] = float(sd)
            row["minimum_same_link_radius_to_mark_this_center_m"] = float(max(0.0, sd))
    return updated


def audit_start(cells, margins):
    out = {}
    for v in VARIANTS:
        for s in POLICIES:
            if s == "scheme1":
                bad = [
                    c
                    for c in cells
                    if not (
                        c["prior_flag"]
                        or c["certified_tof_at_start"]
                        or c["hit_at_start"]
                    )
                    and c["center_signed_distance_m"] <= margins[c["link"]] + 2e-10
                ]
                potential = bad
            else:
                bad = [c for c in cells if c[v]["definite"]]
                potential = [c for c in cells if c[v]["possible"]]
            out[(v, s)] = dict(
                initial_proven_link_cells=len(bad),
                initial_possible_link_cells=len(potential),
                initial_verdict="fail"
                if bad
                else ("unresolved" if potential else "pass"),
            )
    return out


def save_csv(path, rows):
    rows = iter(rows)
    first = next(rows, None)
    with path.open("w", newline="") as f:
        if first:
            w = csv.DictWriter(f, fieldnames=list(first))
            w.writeheader()
            w.writerow(first)
            w.writerows(rows)


def curve_rows(tag, group, scene, curve, variant, policy):
    base = dict(
        tag=tag,
        cohort=group,
        scene=scene,
        variant=variant,
        policy=policy,
        population=curve["population"],
        raw_stamp_ns=curve["raw_stamp_ns"],
        audit_stamp_ns=curve["audit_stamp_ns"],
        execution_stamp_ns=curve["execution_stamp_ns"],
        freeze_ros_ns=curve["freeze_ns"],
        original_decision_ros_ns=curve["decision_ns"],
        original_gate=curve["gate"],
        source_curve=curve.get("shape_topic"),
        shape_sha256=curve.get("shape_sha256"),
        sampled_curve_poses=curve["count"],
        status=None,
        first_proven_phase_s=None,
        nominal_first_proven_ros_ns=None,
        first_proven_link=None,
        first_proven_depth_mm=None,
        first_proven_depth_upper_mm=None,
        first_possible_phase_s=None,
        first_possible_link=None,
        worst_proven_depth_mm=None,
        worst_upper_mm=None,
    )
    outcome = curve.get("outcomes", {}).get(variant, {}).get(policy)
    if not outcome:
        base["status"] = "unrecoverable"
        return base
    a, b = outcome["first_proven"], outcome["first_possible"]
    base["status"] = "rejected_proven" if a else ("unresolved" if b else "clear")
    if a:
        # Relative phase always comes from the native shape. Only an issued curve has an executed time base.
        origin = (
            curve["execution_stamp_ns"]
            if curve["population"] == "signed"
            else curve["freeze_ns"]
        )
        base.update(
            first_proven_phase_s=a["curve_phase_s"],
            nominal_first_proven_ros_ns=int(origin + round(a["curve_phase_s"] * 1e9)),
            first_proven_link=a["link"],
            first_proven_depth_mm=a["depth_mm"],
            first_proven_depth_upper_mm=a["depth_upper_mm"],
        )
    if b:
        base.update(
            first_possible_phase_s=b["curve_phase_s"], first_possible_link=b["link"]
        )
    base.update(
        worst_proven_depth_mm=outcome["worst_proven_depth_mm"],
        worst_upper_mm=outcome["worst_upper_mm"],
    )
    return base


def process(root, out, tag, e0_dir):
    meta = read(out / "inputs" / (tag + ".json"))
    path = root / STUDY / meta["stage"]
    score = read(path / "window_scores" / (tag + ".json"))
    curve = read(out / "curves" / (tag + ".json"))
    if curve.get("kernel_sha256") != signature() or curve.get("input_schema") != 2:
        raise ValueError("Incomplete or stale geometry replay: " + tag)
    cells = read(out / "initial" / (tag + ".json"))["cells"]
    with np.load(out / "inputs" / (tag + ".npz")) as archive:
        d = {
            k: archive[k]
            for k in (
                "prior",
                "rays",
                "first_hit",
                "first_free",
                "q0",
                "q",
                "cq",
                "packets",
                "t",
            )
        }
    with np.load(out / "measured" / (tag + ".npz")) as m:
        raw = m["stats"]
        center = m["center"]
        t = m["measured_ros_ns"]
        links = list(m["links"])
        totals = m["link_height_integral"]
    if not np.array_equal(d["t"], t) or len(t) != curve["measured_frames"]:
        raise ValueError("Measured times or counts disagree: " + tag)
    scene = real_scene(meta)
    group = cohort(tag)
    shared = dict(tag=tag, cohort=group, scene=scene)
    geometry = RobotGeometry(root / STUDY / "612_round3/replay_runtime" / URDF)
    if (
        geometry.sha != meta["urdf_sha256"]
        or digest(root / meta["archive"]) != meta["archive_sha256"]
    ):
        raise ValueError("Raw input digest changed: " + tag)
    e0 = e0_dir / "windows" / (tag + ".json")
    e0_src = None
    if e0.exists():
        rel = read(e0)["prior_cell_file"]
        ref = e0_dir / rel
        values = [r["flat_index"] for r in read(ref)["cells"]]
        if set(np.flatnonzero(d["prior"])) != set(values):
            raise ValueError("The independent E0 initial snapshot differs: " + tag)
        e0_src = rel
    _, _, _, body_path, _ = load_inputs(root, path, root / STUDY / "612_round2", tag)
    body = read(body_path)
    if (
        len(d["packets"]) != body["exact_source_packets"]
        or body["raw_packets"] != body["exact_source_packets"]
    ):
        raise ValueError("A raw packet lacks a verified physical source: " + tag)
    center_changes = exact_center_distances(geometry, d["q0"], cells)
    same_link_center_distances(geometry, transforms(geometry, d["q0"][None])[0], cells)
    fixed = read(root / STUDY / "612_round2/fixed_mount_voxels.json")
    if fixed["urdf_sha256"] != geometry.sha:
        raise ValueError("Fixed-mount set came from another robot")
    mount = {tuple(v["index"]) for v in fixed["voxels"]}
    startup_unsupported = {
        tuple(c["index"]) for c in cells if c[VARIANTS[0]]["definite"]
    }
    source = dict(
        shared,
        archive=meta["archive"],
        archive_sha256=meta["archive_sha256"],
        bag_sha256=meta["bag_sha256"],
        urdf_sha256=meta["urdf_sha256"],
        e1_sha256=curve["e1_config_sha256"],
        e0_cell_set=e0_src,
        start_ros_ns=meta["start"],
        end_ros_ns=meta["end"],
        contact_events=meta["contacts"],
        grid_cells=len(d["prior"]),
        initial_cells=int(np.count_nonzero(d["prior"])),
        fixed_mount_cell_count=len(mount),
        initial_unsupported_unique_coarse_cells=len(startup_unsupported),
        initial_unmarked_and_closed_link_cell_pairs=sum(
            not (c["prior_flag"] or c["certified_tof_at_start"] or c["hit_at_start"])
            for c in cells
        ),
        initial_unmarked_all_link_cube_face_only_pairs=sum(
            not (c["prior_flag"] or c["certified_tof_at_start"] or c["hit_at_start"])
            and c["boundary_contact_only"]
            for c in cells
        ),
        initial_unsupported_cells_in_mount_mask=len(startup_unsupported & mount),
        accepted_raw_packets=len(d["packets"]),
        all_verified_physical_packets=body["exact_source_packets"],
        source_provenance_evidence=body["packet_provenance_source"],
        center_distance_fields_corrected_by_independent_report_check=center_changes,
        verified_task_packets=meta["source"]["source_verified_task_packets"],
        full_free_cells=meta["source"]["finite_first_free_cells"],
        known_occupied_cells=meta["source"]["hit_cells"],
        free_support_lifetime_s=meta["source"]["free_confidence_lifetime_s"],
        max_free_age_s=meta["source"]["longest_possible_free_age_s"],
        measured_bounds=bounds_and_extent(geometry, np.row_stack((d["q0"], d["q"]))),
        candidate_bounds=bounds_and_extent(geometry, d["cq"]),
        measured_frames=len(t),
        curve_poses=curve["curve_points"],
        distinct_pose_and_map_pairs=curve["unique_curve_points"],
    )
    removed = q0_height(geometry, d, meta)
    totals = totals - removed
    per_link = raw[:, : len(links), :, :, 0].sum(axis=0, dtype=np.float64)
    if not np.array_equal(totals.sum(axis=1), per_link):
        bad = np.argwhere(totals.sum(axis=1) != per_link)
        raise ValueError(
            "Link × height integral includes a synthetic frame or duplicated geometry: "
            + tag
            + " "
            + str(
                [
                    (b.tolist(), int(totals.sum(axis=1)[tuple(b)] - per_link[tuple(b)]))
                    for b in bad[:12]
                ]
            )
        )
    if not np.array_equal(
        raw[:, len(links), :, :, 0], raw[:, len(links) + 1 :, :, :, 0].sum(axis=1)
    ):
        raise ValueError(
            "Spatial union volume does not equal the sum across disjoint height bins"
        )
    if not np.array_equal(
        raw[:, :, 0, :, 0].sum(axis=-1), raw[:, :, 1, :, 0].sum(axis=-1)
    ):
        raise ValueError(
            "One of the two classifications double counts or loses measured volume"
        )
    source["checked_initial_removed_centers_all_links"] = removed[:, :, 0, :].sum()
    timeline = score["timeline"]["trajectories"]
    wires = sorted(
        (int(round(r["tracker_accept_ros_s"] * 1e9)), int(r["track_seq"]), r["exec_ns"])
        for r in timeline
        if r["tracker_accept_ros_s"] is not None
    )
    starts = np.asarray([r[0] for r in wires], np.int64)

    def active(stamp):
        i = int(np.searchsorted(starts, stamp, side="right") - 1)
        return wires[i][1:] if i >= 0 else (None, None)

    initial = []
    for c in cells:
        cell_v = c[VARIANTS[0]]
        geom_v = c[VARIANTS[1]]
        if c["prior_flag"] or c["certified_tof_at_start"] or c["hit_at_start"]:
            if not (geom_v["possible"] or cell_v["possible"]):
                continue
        else:
            # Include unmarked coarse cubes even when fine returns covered the physical intersection.
            pass
        initial.append(
            dict(
                shared,
                link=c["link"],
                ijk=",".join(map(str, c["index"])),
                x_m=c["center_xyz"][0],
                y_m=c["center_xyz"][1],
                z_m=c["center_xyz"][2],
                moving_link_cube_in_fixed_mount_mask=tuple(c["index"]) in mount,
                boundary_contact_only_by_solid_support=c["boundary_contact_only"],
                full_link_coarse_depth_upper_mm=c[
                    "body_depth_upper_from_complete_link_aabbs_mm"
                ],
                q0_center_signed_distance_mm=c["center_signed_distance_m"] * 1e3,
                current_bootstrap_radius_mm=c["current_radius_m"] * 1e3,
                minimum_same_link_radius_to_cover_center_mm=c[
                    "minimum_same_link_radius_to_mark_this_center_m"
                ]
                * 1e3,
                coarse_half_diagonal_mm=25 * np.sqrt(3),
                initial_flag=c["prior_flag"],
                certified_tof_at_start=c["certified_tof_at_start"],
                occupied_at_start=c["hit_at_start"],
                initial_cell_definite=cell_v["definite"],
                initial_cell_possible=cell_v["possible"],
                initial_cell_missing_cm3=cell_v["missing_volume_cm3"],
                initial_cell_depth_mm=cell_v["verified_missing_depth_mm"],
                initial_geom_definite=geom_v["definite"],
                initial_geom_possible=geom_v["possible"],
                initial_geom_missing_cm3=geom_v["missing_volume_cm3"],
                initial_geom_depth_mm=geom_v["verified_missing_depth_mm"],
            )
        )
    startscores = audit_start(cells, curve["margin_m"])
    all_poses = raw[:, len(links)]
    rows = []
    events = []
    by_height = []
    combined = []
    stats = []
    lowbands = []
    times = curve["latency"]
    delay = np.array(times["status_and_us"])[:, :, -1]
    latencies = [
        dict(
            shared,
            policy=s,
            n=len(delay),
            gate_median_us=float(np.median(delay[:, i])),
            gate_p90_us=float(np.percentile(delay[:, i], 90)),
            gate_p99_us=float(np.percentile(delay[:, i], 99)),
            fk_amortized_us=times["fk_batch_amortized_us"],
            status_counts=Counter(
                int(v) for v in np.array(times["status_and_us"])[:, i, 0]
            ),
        )
        for i, s in enumerate(POLICIES)
    ]
    for vi, v in enumerate(VARIANTS):
        for pi, policy in enumerate(POLICIES):
            if pi == 0:
                c = center[:, :, 2, :]
                present = c[:, :, 0].max(axis=1)
                lo = c[:, :, 1].max(axis=1)
                hi = lo
            else:
                selected = all_poses[:, vi][:, MISSING[policy]]
                present = selected[:, :, 0].sum(axis=1)
                lo = selected[:, :, 1].max(axis=1)
                hi = selected[:, :, 2].max(axis=1)
            counts, spans = measure(present, lo, hi, t, meta["end"])
            if pi == 0:
                for k in ("volume_p50_cm3", "volume_p99_cm3", "peak_volume_cm3"):
                    counts[k] = None
            counts.update(startscores[(v, policy)])
            count = defaultdict(Counter)
            for sh in curve["curves"]:
                row = curve_rows(tag, group, scene, sh, v, policy)
                rows.append(row)
                count[sh["population"]][row["status"]] += 1
            for pop in POPS:
                c = count[pop]
                counts[pop + "_denom"] = sum(c.values())
                for s in ("rejected_proven", "unresolved", "unrecoverable", "clear"):
                    counts[pop + "_" + s] = c[s]
            counts.update(stop_proxy(score, curve["curves"], v, policy))
            counts.update(
                gate_p50_us=latencies[pi]["gate_median_us"],
                gate_p90_us=latencies[pi]["gate_p90_us"],
            )
            stats.append(dict(shared, variant=v, policy=policy, **counts))
        for ei in range(raw.shape[1]):
            name = (
                links[ei]
                if ei < len(links)
                else "whole_body"
                if ei == len(links)
                else "height"
            )
            k = None if ei <= len(links) else ei - len(links) - 1
            height = None if k is None else round(k * RESOLUTION, 4)
            for ci, label in enumerate(CLASSES):
                rr = raw[:, ei, vi, ci]
                meas, spans = measure(rr[:, 0], rr[:, 1], rr[:, 2], t, meta["end"])
                by_height.append(
                    dict(
                        shared,
                        variant=v,
                        entity=name,
                        coarse_center_height_m=height,
                        category=label,
                        **meas,
                    )
                )
                if label == "never_observed":
                    for a, b, end in spans:
                        j = a + np.argmax(rr[a : b + 1, 1])
                        seq, stamp = active(t[a])
                        seed, ss = active(t[j])
                        link_id = int(rr[j, 4])
                        wp = geometry.primitives[link_id] if rr[j, 1] > 0 else None
                        wi = (
                            np.unravel_index(int(rr[j, 3]), tuple(replay.SHAPE))
                            if wp
                            else ()
                        )
                        events.append(
                            dict(
                                shared,
                                variant=v,
                                entity=name,
                                coarse_center_height_m=height,
                                first_measured_ros_ns=t[a],
                                last_measured_ros_ns=t[b],
                                right_edge_ros_ns=end,
                                measured_frames=b - a + 1,
                                first_active_track_seq=seq,
                                first_active_execution_stamp_ns=stamp,
                                peak_measured_ros_ns=t[j],
                                peak_active_track_seq=seed,
                                peak_active_execution_stamp_ns=ss,
                                peak_depth_mm=float(rr[j, 1]) * 1000,
                                peak_volume_cm3=int(rr[a : b + 1, 0].max()),
                                depth_witness_link=wp["link"] if wp else None,
                                depth_witness_cell=",".join(map(str, wi))
                                if wi
                                else None,
                            )
                        )
        # The near-ground band includes grid-center z = 0, 0.05, 0.10; the physical interval is [-25,125] mm.
        near = raw[:, len(links) + 1 : len(links) + 4, vi, 4]
        nm, _ = measure(
            near[:, :, 0].sum(axis=1),
            near[:, :, 1].max(axis=1),
            near[:, :, 2].max(axis=1),
            t,
            meta["end"],
        )
        lowbands.append(
            dict(shared, variant=v, center_height_range_m="0.00,0.10", **nm)
        )
        for j, link in enumerate(links):
            for k in range(int(replay.SHAPE[2])):
                counts = totals[j, k, vi]
                if np.any(counts):
                    combined.append(
                        dict(
                            shared,
                            variant=v,
                            link=link,
                            coarse_center_height_m=round(k * RESOLUTION, 4),
                            **{
                                c + "_cm3_frames": int(n)
                                for c, n in zip(CLASSES, counts)
                            },
                        )
                    )
    legacy = []
    for z, name in enumerate(
        (
            "old_exec_zero_excluding_link1",
            "old_candidate_0.75mm_excluding_link1",
            "all_moving_E1",
        )
    ):
        c = center[:, :, z]
        mask = c[:, :, 0].any(axis=1)
        legacy.append(
            dict(
                shared,
                scope=name,
                frames=len(t),
                proven_frames=int(mask.sum()),
                episodes=len(covered_runs(mask, t, meta["end"])),
                max_depth_of_center_in_inflated_body_mm=c[:, :, 1].max() * 1000,
            )
        )
    return dict(
        summary=stats,
        measurement=by_height,
        link_height=combined,
        near_ground=lowbands,
        never=events,
        initial=initial,
        curves=rows,
        source=source,
        latency=latencies,
        legacy=legacy,
    )


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        for name, scene in ((row["cohort"], row["scene"]), ("all_windows", "both")):
            groups[(name, scene, row["variant"], row["policy"])].append(row)
    returned = []
    for (g, sc, v, s), rs in sorted(groups.items()):

        def add(k):
            return sum(r[k] for r in rs)

        def med(k):
            return float(np.median([r[k] for r in rs]))

        def mx(k):
            return max(r[k] for r in rs)

        low, high = (
            add("new_additional_static_lower_bound_s"),
            add("new_additional_static_upper_bound_s"),
        )
        row = dict(
            cohort=g,
            scene=sc,
            variant=v,
            policy=s,
            windows=len(rs),
            initial_pass=sum(r["initial_verdict"] == "pass" for r in rs),
            initial_fail=sum(r["initial_verdict"] == "fail" for r in rs),
            initial_unresolved=sum(r["initial_verdict"] == "unresolved" for r in rs),
            measured_proven_frames=add("proven_frames"),
            measured_possible_frames=add("possible_frames"),
            measured_frames=add("frames"),
            measured_proven_episodes=add("episodes"),
            max_proven_depth_mm=mx("max_proven_depth_mm"),
            max_upper_mm=mx("max_upper_mm"),
            max_unsupported_volume_cm3=None
            if s == "scheme1"
            else mx("peak_volume_cm3"),
            exposure_wall_s_proven_median=med("withheld_source_exposure_proven_s"),
            moving_exposure_wall_s_proven_median=med(
                "measured_moving_exposure_proven_s"
            ),
            moving_exposure_wall_s_possible_median=med(
                "measured_moving_exposure_possible_s"
            ),
            counterfactual_additional_stop_lower_s_sum=low,
            counterfactual_additional_stop_upper_s_sum=high,
            single_query_wall_us_median_of_window_medians=med("gate_p50_us"),
            single_query_wall_us_median_of_window_p90=med("gate_p90_us"),
        )
        for pop in POPS:
            for k in (
                "denom",
                "rejected_proven",
                "unresolved",
                "unrecoverable",
                "clear",
            ):
                row[pop + "_" + k] = add(pop + "_" + k)
            count = row[pop + "_denom"]
            row[pop + "_proven_rejection_rate"] = (
                row[pop + "_rejected_proven"] / count if count else None
            )
        returned.append(row)
    return returned


def markdown(path, rows, reports, source_rows):
    agg = {(r["cohort"], r["scene"], r["variant"], r["policy"]): r for r in rows}
    count = len(reports)
    signed, refused, raw, cancelled = [
        sum(
            y[p + "_denom"]
            for y in reports
            if y["policy"] == "scheme1" and y["variant"] == VARIANTS[0]
        )
        for p in POPS
    ]
    count //= len(POLICIES) * len(VARIANTS)
    groupcounts = Counter(r["cohort"] for r in source_rows)
    lines = [
        "# E2　同一批轨迹在三种 UNKNOWN 判据下的离线结果",
        "",
        f"共 {count} 个已启动的任务窗口，逐帧重放 {sum(r['measured_frames'] for r in source_rows):,} 个实测姿态。按原始编号保留 {signed:,} 条签发、{refused:,} 条终审拒绝、{raw:,} 条独立的送审前拒绝和 {cancelled:,} 条独立取消。所有票据与几何来源可按原始包 SHA-256 复查。",
        "",
        "以 D2 的同种子原始双场景为主对照。每格先列障碍场，再列空场。帧数和连续次数为每组三窗的合计。深度为三窗最大值（mm），额外停顿的代理为各窗中位（墙秒），查询耗时为单姿态、缓存已有时的各窗中位（微秒）。",
        "",
        "| 判据与起始先验 | 起始通过窗 | 未支持实测帧（次数） | 最大见证深度 mm | 原签发被拒 | 原终审拒绝仍被判未支持 | 原轨迹实际在动的受影响墙秒 | 查询 μs |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for pi, vi, title in [
        (0, 0, "1 格心＋E1 逐连杆裕量"),
        (1, 0, "2 起始整格＋ToF"),
        (2, 0, "3 再加此前本体扫掠"),
        (1, 1, "2 起始连续几何＋ToF"),
        (2, 1, "3 再加此前本体扫掠（连续先验）"),
    ]:
        pair = [
            agg.get(("D2", sc, VARIANTS[vi], POLICIES[pi]))
            for sc in ("height_clutter", "empty")
        ]
        if not all(pair):
            continue

        def both(f):
            return " ／ ".join(f(r) for r in pair)

        vals = [
            title,
            both(lambda r: f"{r['initial_pass']}/{r['windows']}"),
            both(
                lambda r: f"{r['measured_proven_frames']:,}/{r['measured_frames']:,}（{r['measured_proven_episodes']}）"
            ),
            both(lambda r: f"{r['max_proven_depth_mm']:.2f}"),
            both(lambda r: f"{r['signed_rejected_proven']}/{r['signed_denom']}"),
            both(lambda r: f"{r['rejected_rejected_proven']}/{r['rejected_denom']}"),
            both(lambda r: f"{r['moving_exposure_wall_s_proven_median']:.2f}"),
            both(lambda r: f"{r['single_query_wall_us_median_of_window_medians']:.1f}"),
        ]
        lines.append("| " + " | ".join(vals) + " |")
    lines += [
        "",
        "方案 1 的深度是 UNKNOWN 格心侵入膨胀后连杆的距离。方案 2、3 的深度是在 50 mm 格内找到的真实连杆表面点到该格边界的距离。小块新进入的体积也可能位于粗格深处，因此深度还需结合体积阅读。表中签发和原拒绝分别给出各自分母。[完整分组表](policy_table.csv) 另列采样中无法定性的上界、送审前拒绝、取消及 D4 开发与最终定向窗口。",
        "",
        "起始整格按原始地图初始快照取值，连续版本直接测量 q0 几何及逐链膨胀。在标记格内，连续版本能剔除扩展体之外的角落。未标记相邻格内也可能含有真实 q0 几何。两种先验的覆盖集合没有全局包含关系。起始表列出每个未标为可用的完整体素、来源连杆、格心距和该连杆单独覆盖这个格心所需的最小膨胀量。50 mm 格的半对角是 43.301 mm。固定连杆从机体查询中排除，运动连杆与固定安装区体素的相交仍然参与审核。[起始逐格](initial_uncovered_cells.csv)",
        "",
        "体积以 10 mm 子格中心采样，每个命中的中心代表 1 cm³。子格中心到角点最远 8.660 mm。射线只有在子格内部走过正长度才归为穿越，测得射线端点不证明小格填满。每个实测中心在每个版本里只计一类。实体总体积按世界坐标取并集。同一位置优先计起始先验。同步保留整格 ToF 已用证据、真实射线通过的子格、此前无接触实测机体同位置扫过的部分、地面可解释格及其余部分。已知占据单列，已有整格 ToF 支持的部分也单列。当前姿态不能给自身或假设轨迹增加历史证据。地图首层立方体跨 −25 到 +25 mm，实际地面支撑上限为 +7 mm，完全受支撑解释的 50 mm 格数为 0。近地汇总选格心高 0、50、100 mm。[体积、深度和分位数](measured_categories.csv) · [按连杆与高度的体积](link_height_volumes.csv) · [近地](near_ground.csv) · [K2 全窗与原52](k2.md)",
        "",
        "实测帧间隔约 10 ms。曲线保留每个原始结点，并按原跟踪器插值使采样间隔不超过 10 ms。判据 2、3 在真实 URDF 表面可提供正深度见证。有体积中心或正深度见证即可证明存在未支持穿入。仅有几何上界的情况保留为未定。亚采样体积和帧间运动仍有分辨率边界。原终审时冻结当时可用的真实地图与机体扫掠史。每条原轨迹的首个见证按轨迹相位给出。对已签发轨迹才可用执行戳对齐实测执行。后来的跟踪器覆盖可能使原轨迹的后段没有实际执行。[逐轨迹首次见证](curve_first_violations.csv) · [逐窗首段与分母](per_window.csv) · [实测连续事件](never_events.csv)",
        "",
        "停顿代理在原跟踪器实际接收后继的墙钟时刻之间计算，假定扣下不通过的原轨迹并保持原始后继时刻。表格只计这些区间里实测原本在动的秒数，另有原本就静止的秒数。闭环可能另选轨迹、改变观测并改变后续签发。新增静止时长只能界于 0 与原窗口实际在动时长之间。查询微基准另给 p90、p99、缓存外 FK。不含 ROS、队列、建图及其他终审。[逐窗查询](query_latency.csv) · [旧格心口径及 E1 口径](center_scope.csv)",
        "",
        "窗口构成为 "
        + "、".join(g + " " + str(n) for g, n in sorted(groupcounts.items()))
        + "。输入路径、包摘要、传感器认证及完整地图边界逐窗记录。[证据清单](source_manifest.json)",
    ]
    path.write_text("\n".join(lines) + "\n")


def cache_one(args):
    import gzip
    import json

    root, out, tag, report_hash = args
    case = out / "report_windows" / (tag + ".json.gz")
    e0 = out.parent / "e0"
    cref = out / "curves" / (tag + ".json")
    e0win = e0 / "windows" / (tag + ".json")
    token = report_hash + digest(cref) + (digest(e0win) if e0win.is_file() else "")
    if case.is_file():
        with gzip.open(case, "rt") as f:
            old = json.load(f)
        if old["signature"] == token:
            return tag
    data = process(root, out, tag, e0)
    temp = case.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=2) as f:
        json.dump(
            dict(signature=token, data=data),
            f,
            allow_nan=False,
            separators=(",", ":"),
            default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item(),
        )
    temp.replace(case)
    return tag


def render(root, out, tags, jobs):
    import gzip
    import json
    from concurrent.futures import ProcessPoolExecutor

    cache = out / "report_windows"
    cache.mkdir(exist_ok=True, parents=True)
    token = hashlib.sha256(Path(__file__).read_bytes()).hexdigest() + signature()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for tag in pool.map(cache_one, [(root, out, t, token) for t in tags]):
            print(tag, flush=True)
    names = dict(
        summary="per_window.csv",
        measurement="measured_categories.csv",
        link_height="link_height_volumes.csv",
        near_ground="near_ground.csv",
        never="never_events.csv",
        initial="initial_uncovered_cells.csv",
        curves="curve_first_violations.csv",
        latency="query_latency.csv",
        legacy="center_scope.csv",
    )
    writers = {}
    data = []
    receipts = []
    files = {
        k: (out / n).with_suffix(".tmp").open("w", newline="") for k, n in names.items()
    }
    try:
        for tag in tags:
            with gzip.open(cache / (tag + ".json.gz"), "rt") as f:
                record = json.load(f)["data"]
            for k in names:
                rs = record[k]
                if rs:
                    if k not in writers:
                        writers[k] = csv.DictWriter(files[k], fieldnames=list(rs[0]))
                        writers[k].writeheader()
                    writers[k].writerows(rs)
            data.extend(record["summary"])
            receipts.append(record["source"])
    finally:
        for f in files.values():
            f.close()
    for n in names.values():
        (out / n).with_suffix(".tmp").replace(out / n)
    fields = grouped(data)
    save_csv(out / "policy_table.csv", fields)
    write(out / "policy_table.json", fields)
    write(
        out / "source_manifest.json",
        dict(
            kernel_sha256=signature(),
            windows=receipts,
            evidence_cutoff="Whole free/hit and ray subcells are available at max(sensor stamp, bag receipt); each candidate has an independent fixed receipt, no hypothetical sweep.",
            units="length m or mm as named; centimeter cubed per 10mm sample, frame sums are cm3-frames; centerline depth and real surface/coarse cube depth are distinct.",
            startup_baseline="q0 measured at immediately preceding/identical stamp; only initial geometry or ToF sources at that time",
            latency="128 evenly strided measured poses per window, one policy per timed call, full precomputed map and measured history shared; reported wall clock under study host scheduler.",
            temporal_resolution="all real measured joint samples; original curves reconstructed using deployed native interpolation and knots <=10ms. No inferred inter-sample occupation.",
            ground="grid lower face -25mm, upper face of first layer +25mm, geometric supportUpper +7mm: no whole coarse cell qualifies.",
            contact_policy="all included windows were checked against their original contact monitor",
        ),
    )
    markdown(out / "report.md", fields, data, receipts)
    from report_e2_k2 import generate

    generate(root, out, tags)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--tags", nargs="+")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument(
        "--ready",
        action="store_true",
        help="Produce an explicitly partial dashboard for curves completed so far",
    )
    a = p.parse_args()
    root = a.workspace.resolve()
    out = a.output.resolve() if a.output else root / STUDY / "612_round5/e2"
    inputs = sorted(x.stem for x in (out / "inputs").glob("*.json"))
    if a.tags:
        tags = a.tags
    elif a.ready:
        tags = [
            t
            for t in inputs
            if (out / "curves" / (t + ".json")).exists()
            and read(out / "curves" / (t + ".json")).get("kernel_sha256") == signature()
            and read(out / "curves" / (t + ".json")).get("input_schema") == 2
        ]
    else:
        tags = sorted(set(historical(root)) | set(inputs))
    render(root, out, tags, a.jobs)
