"""Certify portions of the connected shoulder/elbow domain outside the calibrated ToF frusta."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene, replay
from j4_start_aperture import CELLS
from oracle_exploration import STUDY, read
from oracle_ray_model import FRAMES


def frustum_planes(pixels, near, far):
    u0, v0 = np.min(pixels, axis=0)
    u1, v1 = np.max(pixels, axis=0)
    planes = np.array(
        [
            [-1, 0, u0, 0],
            [1, 0, -u1, 0],
            [0, -1, v0, 0],
            [0, 1, -v1, 0],
            [0, 0, -1, near],
            [0, 0, 1, -far],
        ],
        dtype=float,
    )
    return planes / np.linalg.norm(planes[:, :3], axis=1)[:, None]


def separation(transforms, center, planes, half_m=0.025):
    # Lower bound, for each plane, on the signed distance of any point of this
    # axis-aligned world cube. A positive value for one plane separates the cube.
    world_normals = transforms[:, :3, :3] @ planes[:, :3].T
    offsets = center - transforms[:, :3, 3]
    lower = (
        np.einsum("bi,bij->bj", offsets, world_normals)
        + planes[:, 3]
        - half_m * np.abs(world_normals).sum(axis=1)
    )
    return lower.max(axis=1)


def lever_to_frame(robot, frame, additional=0.0):
    # Sum link translations from each physical revolute axis to the point.
    result = np.zeros(7)
    lever = additional
    child = frame
    chain = {}
    while child in robot.parents:
        j = robot.parents[child]
        if j.type != "fixed":
            if j.type not in ("revolute", "continuous"):
                raise ValueError("Angular Lipschitz bound requires a rotational joint")
            k = robot.joints.index(j.name)
            chain[k] = child
            result[k] = lever
        if j.origin is not None and j.origin.xyz is not None:
            lever += np.linalg.norm(j.origin.xyz)
        child = j.parent
    return result, chain


def classify(optics, joint_bounds, head, center, max_nodes):
    frame = FRAMES[head]
    planes = frustum_planes(optics.pixels, optics.near, optics.far)
    far = optics.far * np.max(
        np.linalg.norm(np.c_[optics.pixels, np.ones(len(optics.pixels))], axis=1)
    )
    arm, chain = lever_to_frame(optics.robot, frame, far)
    axes = list(sorted(chain))
    axis_levers = np.stack([lever_to_frame(optics.robot, chain[i])[0] for i in axes])
    lows, highs = joint_bounds[:, 0], joint_bounds[:, 1]
    mid = np.zeros(7)
    half = np.zeros(7)
    mid[axes] = (lows[axes] + highs[axes]) / 2
    half[axes] = (highs[axes] - lows[axes]) / 2
    active = [(mid, half)]
    proved = []
    other = []
    seen = 0
    # Covers float32 raw -> native adapter -> world point wire conversions.
    wire_guard_m = 0.00001
    cube_radius_m = np.sqrt(3.0) * 0.025
    while active and seen < max_nodes:
        pieces, active = active[:256], active[256:]
        middle = np.array([c for c, _ in pieces])
        widths = np.array([h for _, h in pieces])
        fks = optics.robot.poses([frame] + list(chain.values()), middle)
        plane_spare = separation(fks[frame], center, planes)
        origins = np.stack([fks[chain[i]][:, :3, 3] for i in axes], axis=1)
        # A fixed point of the target cube has camera-frame angular speed
        # bounded by its distance from that axis. Allow every upstream axis to
        # move this origin anywhere in its joint box and the full cell radius.
        cube_lever = (
            np.linalg.norm(origins - center, axis=2)
            + (widths @ axis_levers.T)
            + cube_radius_m
        )
        role_lever = np.zeros_like(widths)
        role_lever[:, axes] = np.minimum(arm[axes], cube_lever)
        variation = widths * role_lever
        displacement = variation.sum(axis=1)
        seen += len(pieces)
        for k, (m, h) in enumerate(pieces):
            if plane_spare[k] > displacement[k] + wire_guard_m:
                proved.append(
                    (
                        m[axes].tolist(),
                        h[axes].tolist(),
                        float(plane_spare[k]),
                        float(displacement[k]),
                    )
                )
            elif plane_spare[k] <= 0:
                # A surviving relaxed frustum is not a physical free ray.
                # Stop subdividing a cell that already has an inconclusive midpoint.
                other.append(
                    (m[axes].tolist(), h[axes].tolist(), float(plane_spare[k]))
                )
            else:
                ix = int(np.argmax(variation[k]))
                hh = h.copy()
                hh[ix] *= 0.5
                if hh[ix] < 1e-8:
                    other.append(
                        (m[axes].tolist(), h[axes].tolist(), float(plane_spare[k]))
                    )
                    continue
                offset = np.zeros(7)
                offset[ix] = hh[ix]
                active.extend([(m - offset, hh), (m + offset, hh)])

    def total(rows):
        return float(sum(np.prod(2.0 * np.asarray(row[1])) for row in rows))

    full_volume = np.prod(highs[axes] - lows[axes])
    active_rows = [(m[axes].tolist(), h[axes].tolist(), None) for m, h in active]
    fractions = np.array(
        [total(rows) / full_volume for rows in [proved, other, active_rows]]
    )
    if abs(fractions.sum() - 1.0) > 2e-8:
        raise ValueError("Partition lost angular volume")
    return dict(
        axes=axes,
        loose_max_ray_arm_m=arm.tolist(),
        evaluated=seen,
        fully_excluded=not other and not active,
        excluded_fraction=float(fractions[0]),
        midpoint_unresolved_fraction=float(fractions[1]),
        budget_unresolved_fraction=float(fractions[2]),
        excluded_boxes=len(proved),
        surviving_midpoint_boxes=len(other),
        unfixed_pending_boxes=len(active),
        wire_guard_m=wire_guard_m,
    ), [proved, other, active_rows]


def run(root):
    d = root / STUDY / "612_round10"
    target = d / "j4/baseline/start_aperture"
    cut_path = target / "continuous/relaxed_union_of_verified_transits/result.json"
    cuts = read(cut_path)
    bounds = np.array([cuts["q_bounds_for_reachable_motion"][str(k)] for k in range(7)])
    s = Scene(root, "baseline")
    rows = []
    for cell in CELLS:
        for head in range(8):
            # Zero-ray test uses the whole convex hull of all 1,260 sampled physical
            # pixels and every range, without requiring a reflecting surface.
            rec, boxes = classify(
                s.optics, bounds, head, replay.COORDS[cell], max_nodes=10000
            )
            rec.update(cell=cell, head=head)
            dest = target / "continuous" / ("frustum_%d_%d.json.gz" % (cell, head))
            with gzip.open(dest, "wt") as f:
                json.dump(boxes, f, separators=(",", ":"))
            rec["box_lists_sha256"] = sha(dest)
            rows.append(rec)
            print(
                cell,
                head,
                rec["fully_excluded"],
                rec["excluded_fraction"],
                rec["evaluated"],
                flush=True,
            )
    out = dict(
        rows=rows,
        source_cut_sha256=sha(cut_path),
        urdf=s.meta["robot_sha256"],
        motion_bounds_rad=bounds.tolist(),
        actual_pixel_hull=s.optics.optics,
        source_world_sha256=s.meta["world_sha256"],
        method="Separation from the entire 50mm cell by a calibrated near, far or side plane, minus angular motion of every point and 10 micrometres wire tolerance. Native range points and both reflection mechanisms are contained. Unresolved boxes do not prove visibility.",
    )
    save_json(target / "continuous/frusta.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    run(p.parse_args().workspace)
