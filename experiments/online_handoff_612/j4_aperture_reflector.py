"""Seek a real robot reflector beyond the target at admissible head-4/5 pixel poses."""

import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene, replay
from i4_dynamic_gap import ProfileAudit
from i4_replay_profile import writing_rows
from oracle_exploration import STUDY, read
from oracle_ray_model import FRAMES


def solid_distance(local, kind, half):
    local = np.asarray(local)
    if kind == 1:
        components = np.abs(local) - half
    elif kind == 2:
        components = np.stack(
            (
                np.linalg.norm(local[..., :2], axis=-1) - half[0],
                np.abs(local[..., 2]) - half[2],
            ),
            axis=-1,
        )
    else:
        raise ValueError("Expected finite box or cylinder")
    return np.linalg.norm(np.maximum(components, 0), axis=-1) + np.minimum(
        components.max(axis=-1), 0
    )


def project_to_solid(transforms, positions):
    return np.einsum(
        "bij,bi->bj", transforms[:, :3, :3], positions - transforms[:, :3, 3]
    )


def run(root):
    d = root / STUDY / "612_round10"
    dest = d / "j4/baseline/start_aperture"
    previous = dest / "inverse_inside.json"
    selected = [
        x
        for x in read(previous)["results"]
        if x["cell"] == 20623
        and x["final_virtual_miss_variable_m"] < 0
        and not x["geometric_issues"]
        and not x["occupied"]
        and not x["unknown"]
        and x["head"] in (4, 5)
    ]
    s = Scene(root, "baseline")
    op = s.optics
    audit = ProfileAudit(
        s, d.parent / "612_round9/i1/g2_measured_brake_envelope.json", "g2"
    )
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        grid = z["state"]
    audit.grid(grid)
    radii = np.array([audit.table.at_speed(k, 0).r_m for k in s.links])
    limits = read(dest / "continuous/relaxed_union_of_verified_transits/result.json")[
        "q_bounds_for_reachable_motion"
    ]
    bounds = [tuple(limits[str(k)]) for k in range(7)]
    rows = []
    for src in selected:
        head = src["head"]
        seed = np.array(src["q"])
        k = src["lattice_step"]
        pixel = src["pix"]
        raw = np.r_[op.pixels[pixel], 1]
        length = np.linalg.norm(raw)
        cell_depth = 0.15 + 0.025 * k / length
        nearest = cell_depth + 0.0255 / length
        if nearest >= 0.749:
            continue
        body, heads = op.frames(seed[None])
        tf = heads[0, head]
        depths = np.linspace(nearest, 0.749, 56)
        xyz = tf[:3, 3] + (tf[:3, :3] @ raw)[None, :] * depths[:, None]
        best = {}
        for b, link in enumerate(op.links):
            lt = (xyz - body[0, b, :3, 3]) @ body[0, b, :3, :3]
            distances = solid_distance(lt, op.kinds[b], op.sizes[b])
            ix = int(np.argmin(distances))
            if link not in best or best[link][0] > distances[ix]:
                best[link] = (float(distances[ix]), b, depths[ix])
        for miss, b, z0 in sorted(best.values())[:5]:
            link = op.links[b]
            f = FRAMES[head]

            def values(x):
                x = np.atleast_2d(x)
                q = x[:, :7]
                trans = op.robot.poses([link, f], q)
                h = trans[f]
                obj = trans[link] @ op.offset[b]
                direction = h[:, :3, :3] @ raw
                seen = h[:, :3, 3] + direction * cell_depth
                mat = h[:, :3, 3] + direction * x[:, 7, None]
                distance = solid_distance(
                    project_to_solid(obj, mat), op.kinds[b], op.sizes[b]
                )
                delta = seen - replay.COORDS[20623]
                return np.c_[
                    0.0249 - delta,
                    0.0249 + delta,
                    audit.distances(q) - radii - 0.000001,
                    x[:, 8] - distance - 0.0001,
                ]

            def jac(x):
                step = 2.5e-5
                perturb = np.eye(9) * step
                y = values(np.vstack((x + perturb, x - perturb)))
                return ((y[:9] - y[9:]) / (2 * step)).T

            res = minimize(
                lambda x: x[8] + 2e-6 * np.square(x[:7] - seed).sum(),
                np.r_[seed, z0, miss + 0.0005],
                method="SLSQP",
                bounds=bounds + [(nearest, 0.749), (-0.025, 2.0)],
                constraints=[dict(type="ineq", fun=lambda x: values(x)[0], jac=jac)],
                options=dict(maxiter=55, ftol=3e-8),
            )
            q = res.x[:7]
            need = audit.c.rest(q, audit.hold)
            missing, occ = need.blocked(grid)
            reports = []
            if not need.issues and not len(missing) and not len(occ):
                bs, hs = op.frames(q[None])
                for h, ht in enumerate(hs[0]):
                    reports.extend(
                        dict(head=h, raw=r)
                        for r in writing_rows(s, bs[0], ht, 20623)
                        if r["free"]
                    )
            rows.append(
                dict(
                    source_seed=seed.tolist(),
                    head=head,
                    pixel=pixel,
                    step=k,
                    reflector_link=link,
                    reflector=op.names[b],
                    initial_surface_gap_m=miss,
                    final_surface_slack_m=float(res.x[8]),
                    q=q.tolist(),
                    depth_m=float(res.x[7]),
                    minimum_constraint_m=float(values(res.x).min()),
                    issues=need.issues,
                    missing=missing.tolist(),
                    occupied=occ.tolist(),
                    native_original_map_writes=reports,
                )
            )
        print(
            head,
            pixel,
            len(rows),
            sum(bool(r["native_original_map_writes"]) for r in rows),
            flush=True,
        )
        save_json(
            dest / "inverse_reflector.json",
            dict(
                source_sha256=sha(previous),
                poses_with_virtual_beam=len(selected),
                target=20623,
                all_native_original_writes=sum(
                    bool(v["native_original_map_writes"]) for v in rows
                ),
                trials=rows,
            ),
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    run(p.parse_args().workspace)
