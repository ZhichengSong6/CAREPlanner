"""Search ground-return poses for a high voxel using native depth, pixels and wrist solids."""

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import differential_evolution

from calibrate_tracking_envelope import save_json
from h4_scene import FRAMES, Scene, replay
from i4_joint_gap import static_contract
from i4_replay_profile import writing_rows
from oracle_exploration import STUDY


def ground_writers(rows):
    return [
        row
        for row in rows
        if row["free"] and row["physical_hit"] == 1 and row["surface"] == "ground_plane"
    ]


def radial_angle(radius, lo, hi):
    """Middle yaw of the circle/rectangle intersection in the positive quadrant."""
    if np.any(lo[:2] <= 0):
        raise ValueError("This directed search requires a positive-quadrant target")
    radius = max(radius, 1e-14)
    lower = max(
        np.arccos(np.clip(hi[0] / radius, 0, 1)),
        np.arcsin(np.clip(lo[1] / radius, 0, 1)),
    )
    upper = min(
        np.arccos(np.clip(lo[0] / radius, 0, 1)),
        np.arcsin(np.clip(hi[1] / radius, 0, 1)),
    )
    return (lower + upper) / 2.0


def wrist_depth_interpolator(scene, contract):
    # Wrist1 versus wrist3 relative transforms depend only on joints six and seven.
    axes = [np.linspace(scene.cert.lower[j], scene.cert.upper[j], 129) for j in (5, 6)]
    qs = np.zeros((len(axes[0]) * len(axes[1]), 7))
    qs[:, 5:] = np.array(np.meshgrid(*axes, indexing="ij")).reshape(2, -1).T
    selected = np.isin(scene.cert.owners, (5, 7))
    kinds, sizes, owners = [
        x[selected] for x in (scene.cert.kinds, scene.cert.sizes, scene.cert.owners)
    ]
    pair = np.full(2, -1, np.int32)
    depth = []
    for i in range(0, len(qs), 96):
        poses = scene.optics.frames(qs[i : i + 96])[0][:, selected]
        for solids in poses:
            depth.append(
                contract.sdf.self_overlap(
                    np.ascontiguousarray(solids),
                    kinds,
                    sizes,
                    owners,
                    len(solids),
                    pair,
                )
            )
    return RegularGridInterpolator(
        axes, np.array(depth).reshape(len(axes[0]), len(axes[1]))
    )


def optimize(scene, contract, margins, penalties, cell, head, seed, weight):
    optics = scene.optics
    lo, hi = (
        replay.COORDS[cell] - replay.RES / 2.0,
        replay.COORDS[cell] + replay.RES / 2.0,
    )
    min_r, max_r = np.linalg.norm(lo[:2]), np.linalg.norm(hi[:2])
    q_bounds = list(zip(scene.cert.lower, scene.cert.upper))
    # The yaw of joint one leaves z and radius invariant. Solve it against the real box below.
    q_bounds[0] = (0.0, 0.0)
    pix_min, pix_max = optics.pixels.min(axis=0), optics.pixels.max(axis=0)
    bounds = q_bounds + list(zip(pix_min, pix_max))

    def samples(theta):
        q, pixels = theta[:, :7], theta[:, 7:9]
        transform = optics.robot.poses([FRAMES[head]], q)[FRAMES[head]]
        delta = np.einsum(
            "nij,nj->ni",
            transform[:, :3, :3],
            np.column_stack((pixels, np.ones(len(pixels)))),
        )
        camera = transform[:, :3, 3]
        start = camera + optics.near * delta
        end = camera + optics.far * delta
        unit = delta / np.linalg.norm(delta, axis=1)[:, None]
        # These first three deployed samples cover the high region sought here.
        # The final verifier renders every pixel and traverses the entire native ray.
        pt = start[:, None] + unit[:, None] * (0.025 * np.arange(3)[None, :, None])
        radial = np.linalg.norm(pt[:, :, :2], axis=2)
        slack = np.minimum.reduce(
            (
                pt[:, :, 2] - lo[2],
                hi[2] - pt[:, :, 2],
                radial - min_r,
                max_r - radial,
                np.broadcast_to(-end[:, 2, None], radial.shape),
            )
        )
        return pt, slack

    def cost(x):
        x = np.atleast_2d(x.T)
        slack = samples(x)[1].max(axis=1)
        return -np.minimum(slack, 0.002) + weight * penalties(x[:, 5:7])

    result = differential_evolution(
        cost,
        bounds,
        seed=seed,
        maxiter=260,
        popsize=14,
        vectorized=True,
        updating="deferred",
        polish=False,
        tol=1e-8,
    )
    best = result.x.copy()
    pixel = int(np.argmin(np.linalg.norm(optics.pixels - best[7:9], axis=1)))
    best[7:9] = optics.pixels[pixel]
    pt, slack = samples(best[None])
    index = int(np.argmax(slack))
    xy = pt[0, index, :2]
    q = best[:7].copy()
    q[0] = (
        radial_angle(np.linalg.norm(xy), lo, hi) - np.arctan2(xy[1], xy[0]) + np.pi
    ) % (2 * np.pi) - np.pi
    body, heads = optics.frames(q[None])
    writers = writing_rows(scene, body[0], heads[0, head], cell)
    req = contract.rest(q, margins)
    u, o = req.blocked(scene.grid)
    pair = np.full(2, -1, np.int32)
    overlap = contract.sdf.self_overlap(
        np.ascontiguousarray(body[0]),
        scene.cert.kinds,
        scene.cert.sizes,
        scene.cert.owners,
        len(body[0]),
        pair,
    )
    return dict(
        head=head,
        seed=seed,
        weight=weight,
        q=q.tolist(),
        optimized_pixel=optics.uv[pixel].tolist(),
        optimized_sample_index=index,
        geometric_slack_m=float(slack[0, index]),
        native_write_evidence=writers,
        external_ground_free_writers=ground_writers(writers),
        world_and_link_issues=list(req.issues),
        maximum_self_overlap_m=overlap,
        material_pair=[optics.names[j] for j in pair] if overlap > 0 else [],
        unknown_at_hold=u.tolist(),
        occupied_at_hold=o.tolist(),
    )


def run(root):
    stage = root / STUDY / "612_round9"
    scene = Scene(root, "baseline")
    contract, margins = static_contract(
        scene, stage / "i1/g2_measured_brake_envelope.json", "g2"
    )
    penalties = wrist_depth_interpolator(scene, contract)
    rows = []
    out = stage / "i4/empty_wrist_rays"
    out.mkdir(parents=True, exist_ok=True)
    for head in (6, 7):
        for seed in (619, 6193, 61929):
            for weight in (0.0, 1.0, 8.0):
                rows.append(
                    optimize(
                        scene, contract, margins, penalties, 20623, head, seed, weight
                    )
                )
                positive = [row for row in rows if row["external_ground_free_writers"]]
                save_json(
                    out / "native_wrist_search.json",
                    dict(
                        target=20623,
                        rows=rows,
                        ground_writing_poses=len(positive),
                        ground_writing_without_joint_or_body_issue=sum(
                            not row["world_and_link_issues"] for row in positive
                        ),
                        model_sha256=contract.table.sha256,
                        world_sha256=scene.meta["world_sha256"],
                        scope="Finite collision-guided free-ray search. All coordinates, FCL pairs and eight-head material geometry come from the archived empty scene.",
                    ),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    run(parser.parse_args().workspace.resolve())
