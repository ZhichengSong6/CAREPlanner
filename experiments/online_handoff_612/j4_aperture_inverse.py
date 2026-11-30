"""Invert real ToF pixels from native-map-clear inner-component seeds."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene, replay
from i4_dynamic_gap import ProfileAudit
from i4_replay_profile import writing_rows
from j4_start_aperture import CELLS
from oracle_exploration import STUDY, read
from oracle_ray_model import FRAMES


def seeds(folder, limits):
    result = {}
    for name in read(folder / "result.json")["sources"]:
        with np.load(folder / (name + ".npz")) as z:
            qs = z["q"]
            selected = (np.diff(z["prereq_index"]) == 0) & np.all(
                (qs > limits[:, 0]) & (qs < limits[:, 1]), axis=1
            )
            for q in qs[selected]:
                result.setdefault(tuple(q.round(8)), q)
    return np.asarray(list(result.values()))


def nearest_pixel(field, camera_xyz):
    # A physical axial ray in the discrete calibrated pixel array, projected to
    # the nearest allowed coordinates. Invalid and behind-camera seeds are retained
    # with their actual Cartesian residual below.
    xs, ys = np.unique(field[:, 0]), np.unique(field[:, 1])
    z = camera_xyz[:, 2].clip(0.15, 0.75)
    ix = np.clip(
        np.rint((camera_xyz[:, 0] / z - xs[0]) / (xs[1] - xs[0])), 0, len(xs) - 1
    ).astype(int)
    iy = np.clip(
        np.rint((camera_xyz[:, 1] / z - ys[0]) / (ys[1] - ys[0])), 0, len(ys) - 1
    ).astype(int)
    return iy * len(xs) + ix


def initial_guesses(scene, qs, cell, head, keep):
    op = scene.optics
    rows = []
    for beg in range(0, len(qs), 320):
        q = qs[beg : beg + 320]
        frame = FRAMES[head]
        tf = op.robot.poses([frame], q)[frame]
        src = tf[:, :3, 3]
        loc = np.einsum("bij,bi->bj", tf[:, :3, :3], replay.COORDS[cell] - src)
        pixels = nearest_pixel(op.pixels, loc)
        raw = np.c_[op.pixels[pixels], np.ones(len(q))]
        norm = np.linalg.norm(raw, axis=1)
        # Near-normal projection to a real lattice point, retaining the terminal guard.
        k = np.clip(
            np.rint(((loc * raw).sum(axis=1) / norm - 0.15 * norm) / 0.025),
            0,
            np.floor(0.60 * norm / 0.025) - 1,
        ).astype(int)
        depth = 0.15 + 0.025 * k / norm
        source_direction = np.einsum("bij,bj->bi", tf[:, :3, :3], raw)
        xyz = src + source_direction * depth[:, None]
        residual = np.abs(xyz - replay.COORDS[cell]).max(axis=1) - 0.025
        if cell != 20623:
            # Empty-world external ray must hit real ground behind the selected sample.
            # Keep a secondary unconstrained objective to look for clipped self returns.
            slope = source_direction[:, 2]
            hit = src[:, 2] + 0.75 * slope
            guard = -(src[:, 2] + (depth + 0.025 / norm) * slope)
            g = np.maximum.reduce((hit, guard, np.zeros(len(q))))
        else:
            g = np.zeros(len(q))
        for i in range(len(q)):
            rows.append(
                (float(residual[i]), float(g[i]), int(pixels[i]), int(k[i]), q[i])
            )
    choices = []
    modes = [False] if cell == 20623 else [True, False]
    for ground in modes:
        ranked = sorted(rows, key=lambda z: max(z[0], z[1]) if ground else z[0])
        cluster = []
        for item in ranked:
            if all(
                item[2:4] != r[2:4] or np.linalg.norm(item[4] - r[4]) > 0.35
                for r in cluster
            ):
                cluster.append(item)
                choices.append((ground, item))
            if len(cluster) >= keep:
                break
    return choices


def run(root, keep=4):
    d = root / STUDY / "612_round10"
    dest = d / "j4/baseline/start_aperture"
    spec = dest / "continuous/relaxed_union_of_verified_transits/result.json"
    cuts = read(spec)["q_bounds_for_reachable_motion"]
    limits = np.array([cuts[str(i)] for i in range(7)])
    limits[:, 0] += 1e-7
    limits[:, 1] -= 1e-7
    scene = Scene(root, "baseline")
    source = scene.optics
    model = d.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    audit = ProfileAudit(scene, model, "g2")
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        grid = z["state"]
    audit.grid(grid)
    radii = np.array([audit.table.at_speed(link, 0).r_m for link in scene.links])
    qp = seeds(d / "j4/baseline/closure", limits)
    proofs = read(dest / "continuous/frusta.json")
    log = []
    for cell in CELLS:
        target = replay.COORDS[cell]
        for head in range(8):
            proof = next(
                r for r in proofs["rows"] if (r["cell"], r["head"]) == (cell, head)
            )
            if proof["fully_excluded"]:
                continue
            f = FRAMES[head]
            for ground, (bound, g, pix, k, seed) in initial_guesses(
                scene, qp, cell, head, keep
            ):
                direction = np.r_[source.pixels[pix], 1.0]
                norm = np.linalg.norm(direction)
                depth = 0.15 + 0.025 * k / norm
                local = depth * direction

                # A margin-gap variable makes the constrained problem solvable when
                # the initial true q has no native pixel inside this particular cube.
                def constraints(x):
                    x = np.atleast_2d(x)
                    q = x[:, :7]
                    t = source.robot.poses([f], q)[f]
                    xyz = t[:, :3, 3] + t[:, :3, :3] @ local
                    err = xyz - target
                    res = np.c_[
                        0.025 - err + x[:, 7, None],
                        0.025 + err + x[:, 7, None],
                        audit.distances(q) - radii - 1e-6,
                    ]
                    if ground:
                        dz = t[:, 2, :3] @ direction
                        z = t[:, 2, 3]
                        res = np.c_[
                            res,
                            -(z + 0.75 * dz) + x[:, 7],
                            z + (depth + 0.025 / norm) * dz + x[:, 7],
                        ]
                    return res

                def jac(x):
                    h = 2.5e-5
                    inc = np.eye(8) * h
                    r = constraints(np.vstack([x + inc, x - inc]))
                    return ((r[:8] - r[8:]) / (2 * h)).T

                def cost(x):
                    return x[7] + 1.0e-6 * np.dot(x[:7] - seed, x[:7] - seed)

                x = minimize(
                    cost,
                    np.r_[seed, max(bound, g if ground else 0.0, 0.0002)],
                    method="SLSQP",
                    bounds=[tuple(v) for v in limits] + [(-0.02, 1.7)],
                    constraints=[
                        dict(type="ineq", fun=lambda x: constraints(x)[0], jac=jac)
                    ],
                    options=dict(maxiter=45, ftol=3e-8),
                )
                q = x.x[:7]
                req = audit.c.rest(q, audit.hold)
                unk, occ = req.blocked(grid)
                body, heads = source.frames(q[None, :])
                samples = []
                # Check every pixel/head independently, including occluders, legal
                # absolute bounds, both wire conversions and native endpoint clipping.
                if not req.issues and not len(unk) and not len(occ):
                    for h, head_tf in enumerate(heads[0]):
                        samples.extend(
                            dict(head=h, raw=v)
                            for v in writing_rows(scene, body[0], head_tf, cell)
                            if v["free"]
                        )
                row = dict(
                    cell=cell,
                    head=head,
                    pix=pix,
                    lattice_step=k,
                    model_requires_ground=ground,
                    seed_q=seed.tolist(),
                    q=q.tolist(),
                    first_virtual_cube_miss_m=bound,
                    final_virtual_miss_variable_m=float(x.x[7]),
                    success=bool(x.success),
                    minimum_final_constraint_m=float(constraints(x.x).min()),
                    unknown=unk.tolist(),
                    occupied=occ.tolist(),
                    geometric_issues=req.issues,
                    native_original_map_writes=samples,
                )
                log.append(row)
            save_json(
                dest / "inverse_inside.json",
                dict(
                    cells=CELLS,
                    eligible_seeds=len(qp),
                    results=log,
                    native_map_sha256=sha(d / "j3/baseline/B3/map.npz"),
                    cut_sha256=sha(spec),
                    upper_bound_frusta_sha256=sha(dest / "continuous/frusta.json"),
                    source_world_sha256=scene.meta["world_sha256"],
                    envelope_sha256=sha(model),
                ),
            )
            print(
                cell,
                head,
                len(log),
                sum(bool(v["native_original_map_writes"]) for v in log),
                flush=True,
            )
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--seeds-per-kind", type=int, default=4)
    a = p.parse_args()
    run(a.workspace, a.seeds_per_kind)
