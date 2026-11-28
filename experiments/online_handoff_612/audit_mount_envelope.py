"""Reclassify sampled 10 mm envelope entries using measured states, registered ToF evidence and URDF ownership."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from compute_fixed_mount_mask import (
    EPS,
    FLANGE_CENTERS,
    MARGIN,
    ORIGIN,
    RESOLUTION,
    RobotGeometry,
    distance,
    mask_record,
    write_json,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import path_seed_geometry as replay


def open_bag(payload):
    import rosbag

    stream = io.BytesIO(payload)
    stream.mode = (
        "rb"  # ROS Noetic reads the mode attribute even for a binary memory stream.
    )
    return rosbag.Bag(stream)


def measured_states(archive, body, geometry):
    expected = body["raw_bag_source"]
    with zipfile.ZipFile(archive) as z:
        data = z.read(expected["archive_member"])
    if hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError("The measured-state bag differs from the whole-body audit.")
    ts = []
    qs = []
    prior_q = None
    lo, hi = np.rint(np.array(body["window_ros_s"]) * 1e9).astype(np.int64)
    with open_bag(data) as bag:
        for _, m, _ in bag.read_messages(topics=["/care_arm/joint_states"]):
            t = m.header.stamp.to_nsec()
            q = np.asarray([m.position[m.name.index(j)] for j in geometry.joints])
            if t <= lo:
                prior_q = q
            if lo <= t <= hi:
                ts.append(t)
                qs.append(q)
    if prior_q is None or not ts or np.any(np.diff(ts) < 0):
        raise ValueError("Incomplete or unordered measured joint window.")
    q = np.stack(qs)
    moving = np.maximum.accumulate(np.max(np.abs(q - prior_q), axis=1) > 1e-4)
    return np.asarray(ts, dtype=np.int64), q, moving


def flange_gaps(geometry, q):
    """Exact gap to the four *boxes* is attained at the bottom of the axisymmetric flange.

    Check that the URDF and all measured transforms satisfy this construction, and that the
    vertical lower bounds of the other primitives exceed the measured minimum. Center distance
    uses all of link1's primitive signed distances directly.
    """
    transforms = geometry.poses(["link1"], q)["link1"]
    half = RESOLUTION / 2
    center_gaps = []
    box_lower_bounds = []
    flange_box = None
    for p in geometry.geometry_by_link["link1"]:
        tf = transforms @ p["origin"]
        g = p["geometry"]
        R = tf[:, :3, :3]
        local = np.einsum("bci,bij->bcj", FLANGE_CENTERS[None] - tf[:, None, :3, 3], R)
        center_gaps.append(distance(p, local) - MARGIN)
        if p["type"] == "box":
            half_z = np.abs(R[:, 2, :]) @ (np.asarray(g.size) / 2)
        elif p["type"] == "sphere":
            half_z = np.full(len(tf), g.radius)
        else:
            half_z = (
                np.abs(R[:, 2, 2]) * g.length / 2
                + np.linalg.norm(R[:, 2, :2], axis=1) * g.radius
            )
        bottom = tf[:, 2, 3] - half_z
        lower = bottom[:, None] - FLANGE_CENTERS[None, :, 2] - half
        if p["name"] == "link1_lower_flange" and p["type"] == "cylinder":
            if not np.allclose(np.abs(R[:, 2, 2]), 1) or np.any(lower < 0):
                raise ValueError("Expected upright flange above the four cells.")
            # Exact radial distance of the cylinder axis from the xy projection of each AABB.
            dx = np.maximum(
                np.abs(tf[:, None, :2, 3] - FLANGE_CENTERS[None, :, :2]) - half, 0.0
            )
            radial = np.maximum(np.linalg.norm(dx, axis=2) - g.radius, 0.0)
            flange_box = np.hypot(lower, radial) - MARGIN
        else:
            box_lower_bounds.append(lower - MARGIN)
    if flange_box is None or any(
        np.any(lower < flange_box - EPS) for lower in box_lower_bounds
    ):
        raise ValueError(
            "The lower flange is not a certified nearest primitive for all four voxel boxes."
        )
    return np.min(center_gaps, axis=0).min(axis=0), flange_box.min(axis=0)


def runs(t, mask):
    indices = np.flatnonzero(mask)
    parts = (
        np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        if len(indices)
        else []
    )
    return [
        dict(
            first_ros_ns=int(t[row[0]]),
            last_ros_ns=int(t[row[-1]]),
            samples=len(row),
            first_motion_sample=int(row[0]),
            last_motion_sample=int(row[-1]),
        )
        for row in parts
    ]


def categorize(link_membership, fixed, mask, supported):
    """A moving owner wins over the exemption, including points with pre-existing evidence."""
    shape = supported.shape
    moving = np.zeros(shape, dtype=bool)
    stationary = np.zeros(shape, dtype=bool)
    for link, member in link_membership.items():
        if link in fixed:
            stationary |= member
        else:
            moving |= member
    if np.any(stationary != mask[None]):
        raise ValueError("Stationary FK disagrees with the independent fixed mask.")
    return dict(
        fixed_support=stationary,
        moving_link_in_mount_mask=moving & mask,
        moving_envelope=moving & ~mask & ~supported,
    )


def summary(rows, known):
    unsupported = rows & ~known
    return dict(
        samples=int(rows.any(axis=1).sum()),
        unique_voxels=int(rows.any(axis=0).sum()),
        unsupported_samples=int(unsupported.any(axis=1).sum()),
        unsupported_unique_voxels=int(unsupported.any(axis=0).sum()),
    )


def prior_and_measured_support(first, t, body, ids, archive):
    end = body["window_ros_s"][1]
    available = first["first_free"][ids]
    initial = first["initial_allowed"][ids]
    finite = available[np.isfinite(available)]
    lifetime = 100.0 * np.log(2.0)
    if not len(finite) or end - finite.min() < lifetime:
        # The upstream ledger retains the last free timestamp. On these 60 s experiments
        # even its first measurement cannot expire before the end; the first timestamp
        # therefore exactly reproduces the old ledger at *every* measured arm state.
        return initial[None] | (
            available[None] <= t[:, None] / 1e9
        ), "first_free_no_possible_expiry"
    # For longer windows replay each registered packet and apply the same decay and persistent hit rules.
    avail = []
    states = []
    occupied = np.zeros(replay.N, bool)
    last = np.full(len(ids), -np.inf)
    with zipfile.ZipFile(archive) as z, open_bag(
        z.read(body["raw_bag_source"]["archive_member"])
    ) as bag:
        for _, msg, receipt in bag.read_messages(
            topics=["/care_planner/perception/valid_interval_tof_rays"]
        ):
            free, hit = replay.integrate(replay.array(msg))
            occupied[hit] = True
            stamp = max(receipt.to_sec(), msg.header.stamp.to_sec())
            last[(free & ~occupied)[ids]] = stamp
            avail.append(stamp)
            states.append(last.copy())
    states = np.stack([np.full(len(ids), -np.inf), *states])
    seconds = t / 1e9
    return initial[None] | (
        seconds[:, None] - states[np.searchsorted(avail, seconds, side="right")]
        <= lifetime
    ), "per_packet_decay"


def classify_window(geometry, mask, mask_sha, tag, archive, reference, first_file):
    deployment = archive.parents[3] / "deployment.json"
    deployed = json.loads(deployment.read_text())
    digests = {
        p["sha256"]
        for p in deployed["files"]
        if Path(p["path"]).name == geometry.path.name
    }
    if digests != {geometry.sha}:
        raise ValueError(
            f"{tag}: the URDF does not match the deployed source manifest."
        )
    if reference["tag"] != tag:
        raise ValueError("Upstream body report has a different run identity.")
    stamp, q, moving = measured_states(archive, reference, geometry)
    if (
        len(stamp) != reference["margins"]["0.0"]["samples"]
        or int(moving.sum()) != reference["margins"]["0.01"]["samples"]
    ):
        raise ValueError(
            f"{tag}: measured state counts differ from the original body audit."
        )
    centers, cubes = flange_gaps(geometry, q)
    check = dict(
        measured_samples=len(stamp),
        motion_samples=int(moving.sum()),
        targets_m=FLANGE_CENTERS.tolist(),
        min_gap_to_center_m=centers.tolist(),
        min_gap_to_whole_cell_m=cubes.tolist(),
        q1_range_rad=[
            float(q[:, geometry.joints.index("joint1")].min()),
            float(q[:, geometry.joints.index("joint1")].max()),
        ],
    )
    if np.any(cubes <= 0) or np.any(centers <= 0):
        raise ValueError(f"{tag}: link1 intersects a target cell: {check}")
    shape = tuple(reference["map_grid_shape"])
    grid_origin = np.asarray(mask["origin_first_voxel_center_m"])
    indices = [r["index"] for r in mask["voxels"]]
    unknown = reference["envelope_counterexample_cells"]
    old_cells = {
        tuple(
            np.rint(
                (np.asarray(r["center_m"]) - grid_origin) / mask["resolution_m"]
            ).astype(int)
        ): r["samples"]
        for r in unknown
    }
    selected = sorted(set(map(tuple, indices)) | set(old_cells))
    ijk = np.array(selected, dtype=int)
    flat = np.ravel_multi_index(ijk.T, shape)
    fixed = set(map(tuple, indices))
    in_mask = np.array([i in fixed for i in selected])
    coords = grid_origin + mask["resolution_m"] * ijk
    stamp = stamp[moving]
    q = q[moving]
    with np.load(first_file) as first:
        if not np.allclose(
            [first["lo"], first["hi"]], reference["window_ros_s"], rtol=0, atol=1e-9
        ) or not np.allclose(first["coordinates"][flat], coords, rtol=0, atol=1e-9):
            raise ValueError(
                "Grid coordinates or scoring window differ from the upstream evidence ledger."
            )
        supported, method = prior_and_measured_support(
            first, stamp, reference, flat, archive
        )
    link_members = {}
    transforms = geometry.poses(geometry.geometry_by_link, q) if len(q) else {}
    for link, link_frames in transforms.items():
        primitives = geometry.geometry_by_link[link]
        member = np.zeros(supported.shape, bool)
        for prim in primitives:
            tf = link_frames @ prim["origin"]
            local = np.einsum(
                "bci,bij->bcj", coords[None] - tf[:, None, :3, 3], tf[:, :3, :3]
            )
            member |= distance(prim, local) <= mask["envelope_m"] + EPS
        if member.any():
            link_members[link] = member
    classes = categorize(link_members, geometry.fixed_links, in_mask, supported)
    old = np.zeros_like(supported)
    for member in link_members.values():
        old |= member
    old &= ~supported
    expected = np.array([old_cells.get(i, 0) for i in selected])
    if (
        not np.array_equal(old.sum(axis=0), expected)
        or int(old.any(axis=1).sum())
        != reference["margins"]["0.01"]["unobserved_samples"]
    ):
        raise ValueError(
            f"{tag}: original counts do not reconcile by cell and motion sample."
        )
    mixed = classes["moving_link_in_mount_mask"]
    outside = classes["moving_envelope"]
    strict = mixed | outside
    unknown_moving = (mixed & ~supported) | outside
    records = []
    for link, member in link_members.items():
        owner_classes = (
            ("fixed_support",)
            if link in geometry.fixed_links
            else ("moving_link_in_mount_mask", "moving_envelope")
        )
        for name in owner_classes:
            rows = member & classes[name]
            for j in np.flatnonzero(rows.any(axis=0)):
                r = rows[:, j]
                bad = r & ~supported[:, j]
                records.append(
                    dict(
                        index=ijk[j].tolist(),
                        flat_index=int(flat[j]),
                        center_m=np.round(coords[j], 12).tolist(),
                        category=name,
                        link=link,
                        samples=int(r.sum()),
                        unsupported_samples=int(bad.sum()),
                        intervals=runs(stamp, r),
                        unsupported_intervals=runs(stamp, bad),
                    )
                )
    return dict(
        tag=tag,
        urdf_sha256=geometry.sha,
        mask_sha256=mask_sha,
        window_ros_s=reference["window_ros_s"],
        deployment_sha256=hashlib.sha256(deployment.read_bytes()).hexdigest(),
        archive_sha256=reference["archive_sha256"],
        bag_sha256=reference["raw_bag_source"]["sha256"],
        support_method=method,
        link1_geometric_check=check,
        absolute_body=reference["margins"]["0.0"],
        classified={k: summary(v, supported) for k, v in classes.items()},
        old=dict(
            samples=len(stamp),
            unsupported_samples=int(old.any(axis=1).sum()),
            unsupported_unique_voxels=int(old.any(axis=0).sum()),
        ),
        new=dict(
            samples=len(stamp),
            violation_samples=int(strict.any(axis=1).sum()),
            violation_unique_voxels=int(strict.any(axis=0).sum()),
            unsupported_moving_samples=int(unknown_moving.any(axis=1).sum()),
            unsupported_moving_unique_voxels=int(unknown_moving.any(axis=0).sum()),
        ),
        cells=records,
    )


def write_comparison(path, records):
    fields = [
        "tag",
        "motion_samples",
        "old_unsupported_samples",
        "old_unsupported_voxels",
        "new_unsupported_moving_samples",
        "new_unsupported_moving_voxels",
        "new_violation_samples",
        "new_violation_voxels",
    ]
    classes = ("fixed_support", "moving_link_in_mount_mask", "moving_envelope")
    for name in classes:
        fields.extend(
            name + "_" + prop
            for prop in (
                "samples",
                "unique_voxels",
                "unsupported_samples",
                "unsupported_unique_voxels",
            )
        )
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for r in records:
            old = r["old"]
            new = r["new"]
            writer.writerow(
                [
                    r["tag"],
                    old["samples"],
                    old["unsupported_samples"],
                    old["unsupported_unique_voxels"],
                    new["unsupported_moving_samples"],
                    new["unsupported_moving_unique_voxels"],
                    new["violation_samples"],
                    new["violation_unique_voxels"],
                    *[
                        r["classified"][name][prop]
                        for name in classes
                        for prop in (
                            "samples",
                            "unique_voxels",
                            "unsupported_samples",
                            "unsupported_unique_voxels",
                        )
                    ],
                ]
            )


def rescore(urdf, inputs, reports, out, tags):
    geometry = RobotGeometry(urdf)
    grid = None
    all_records = []
    out.mkdir(parents=True, exist_ok=True)
    for tag in tags:
        folder = next(p for p in reports if (p / (tag + "_whole_body.json")).is_file())
        body = json.loads((folder / (tag + "_whole_body.json")).read_text())
        shape = body["map_grid_shape"]
        if grid is None:
            grid = mask_record(geometry, ORIGIN, RESOLUTION, MARGIN, shape)
            sha = write_json(out / "fixed_mount_voxels.json", grid)
        if grid["shape"] != shape:
            raise ValueError("Map dimensions changed across the comparison.")
        rt = inputs / tag / "baseline/fixed/runtime"
        archive = next(rt.glob("*live_" + tag + ".zip"))
        record = classify_window(
            geometry, grid, sha, tag, archive, body, folder / (tag + "_first_free.npz")
        )
        write_json(out / "a2" / (tag + ".json"), record)
        print(tag, record["new"], flush=True)
        all_records.append(record)
    return all_records


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--urdf", type=Path, required=True)
    ap.add_argument("--window-inputs", type=Path, required=True)
    ap.add_argument("--body-reports", nargs="+", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--comparison",
        type=Path,
        help="Write this group of windows as an old/new guardrail CSV",
    )
    ap.add_argument(
        "--geometry-report",
        type=Path,
        help="Record exact distances and measured sample counts per window",
    )
    ap.add_argument("--tags", nargs="+", required=True)
    args = ap.parse_args()
    records = rescore(
        args.urdf, args.window_inputs, args.body_reports, args.output, args.tags
    )
    if args.comparison:
        write_comparison(args.comparison, records)
    if args.geometry_report:
        write_json(
            args.geometry_report,
            dict(
                urdf_sha256=records[0]["urdf_sha256"],
                method="Full measured link1 signed distances to each center, exact AABB to lower flange cylinder, all other primitives excluded by their height bounds.",
                windows={r["tag"]: r["link1_geometric_check"] for r in records},
            ),
        )
