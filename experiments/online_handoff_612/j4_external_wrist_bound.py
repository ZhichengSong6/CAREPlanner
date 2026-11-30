"""Conservative branch bounds on a ground-return writer for either empty-world wrist head."""

import argparse
from collections import Counter
import gzip, json
from itertools import combinations
from pathlib import Path
import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene, replay
from oracle_exploration import STUDY

WIRE = 1.0e-5  # Both optical-to-wire roundings, coordinate tests and the near clipping arithmetic.


def native_samples(pixels, lo_z, near, far):
    rays = np.column_stack((pixels, np.ones(len(pixels))))
    length = np.linalg.norm(rays, axis=1)
    all_rows = []
    for k in range(1 + int(np.ceil((far - near) * length.max() / 0.025))):
        # A ground-labelled return can only mark the free sample before its endpoint.
        t = near * length + k * 0.025
        beyond = far * length - t
        ids = np.flatnonzero(beyond > lo_z - WIRE)
        for j in ids:
            all_rows.append((j, k, t[j], (lo_z - WIRE) / beyond[j]))
    return rays / length[:, None], np.asarray(all_rows)


def support(unit, samples, h_offsets, lo, shoulder_z, reach, error):
    # Every R is permitted in this relaxation. For v along the optical ray,
    # n.Rv is bounded by the permitted downwards tilt. The perpendicular
    # component can be freely aligned with the remaining part of n.
    pix = samples[:, 0].astype(int)
    r = unit[pix]
    v = h_offsets[:, None, :] + r[None] * samples[None, :, 2, None]
    parallel = np.einsum("nbi,bi->nb", v, r)
    norm = np.linalg.norm(v, axis=2)
    perp = np.sqrt(np.maximum(0, norm**2 - parallel**2))
    opt = parallel / np.maximum(norm, 1e-12)
    m = samples[:, 3]
    c = np.sqrt(np.maximum(0.0, 1 - m * m))
    radial = float(np.hypot(*lo[:2]))
    spare = np.full_like(parallel, np.inf)
    for theta in np.linspace(0.0, 0.95, 20):
        z = np.cos(theta)
        h = np.sin(theta)
        low = np.where(z >= m, -1.0, -z * m - h * c)
        high = -z * m + h * c
        a = np.clip(opt, low, high)
        upper = parallel * a + perp * np.sqrt(np.maximum(0.0, 1 - a**2)) + reach
        need = h * radial + z * (lo[2] - shoulder_z)
        spare = np.minimum(spare, upper - need + error + WIRE)
    return spare


def half_boxes(kinds, sizes):
    boxes = sizes.copy()
    cylinder = kinds == 2
    boxes[cylinder, 0] = boxes[cylinder, 1] = sizes[cylinder, 0] / np.sqrt(2.0)
    if np.any(~np.isin(kinds, (1, 2))):
        raise ValueError("Unexpected wrist collision solid")
    return boxes


def intersection_depth(body0, body, owners, kinds, sizes, pivot, angular):
    # A pair of OBB interiors suffices. Shrink the moving box enough that its
    # interior survives every relative wrist rotation in the current joint box.
    left = np.flatnonzero(owners == 5)
    right = np.flatnonzero(owners == 7)
    half = half_boxes(kinds, sizes)
    hit = np.full((len(body), 2), -1, dtype=int)
    for b in right:
        axes = body[:, b, :3, :3]
        center = body[:, b, :3, 3]
        bound = (
            np.linalg.norm(center - pivot, axis=1) + np.linalg.norm(half[b]) + WIRE
        ) * angular + WIRE
        B = half[b] - bound[:, None]
        valid = np.all(B > 0, axis=1)
        if not valid.any():
            continue
        for a in left:
            A = half[a] - WIRE
            aa = body0[a, :3, :3]
            dd = (center - body0[a, :3, 3]) @ aa
            rotation = np.einsum("ji,njk->nik", aa, axes)
            absolute = abs(rotation)
            # Strict overlap on all 15 separating axes (excluding true parallel cross axes).
            yes = valid.copy()
            yes &= np.all(
                abs(dd) < A + np.einsum("nij,nj->ni", absolute, B) - 1e-12, axis=1
            )
            yes &= np.all(
                abs(np.einsum("ni,nij->nj", dd, rotation)) < (A @ absolute) + B - 1e-12,
                axis=1,
            )
            for i in range(3):
                i1, i2 = (i + 1) % 3, (i + 2) % 3
                for j in range(3):
                    j1, j2 = (j + 1) % 3, (j + 2) % 3
                    proj = abs(
                        dd[:, i2] * rotation[:, i1, j] - dd[:, i1] * rotation[:, i2, j]
                    )
                    diam = (
                        A[i1] * absolute[:, i2, j]
                        + A[i2] * absolute[:, i1, j]
                        + B[:, j1] * absolute[:, i, j2]
                        + B[:, j2] * absolute[:, i, j1]
                    )
                    cross = np.sum(rotation[:, [i1, i2], j] ** 2, axis=1)
                    # Parallel axes are already covered by the face tests. For
                    # nonparallel axes even a numerically tiny gap stays unresolved.
                    yes &= (proj < diam - 1e-14) | (cross == 0)
            fresh = yes & (hit[:, 0] < 0)
            hit[fresh, 0] = a
            hit[fresh, 1] = b
    return hit


def common_material_point(body, pivot, half, a, b, angular):
    """Give one actual point in both primitives for every wrist rotation in the box."""
    C = body[[a, b], :3, 3]
    R = body[[a, b], :3, :3].transpose((0, 2, 1))
    err = (
        np.linalg.norm(C[1] - pivot) + np.linalg.norm(half[b]) + WIRE
    ) * angular + WIRE
    h = np.stack([half[a] - WIRE, half[b] - err])
    N = np.vstack([R[0], -R[0], R[1], -R[1]])
    rhs = np.r_[
        h[0] + R[0] @ C[0], h[0] - R[0] @ C[0], h[1] + R[1] @ C[1], h[1] - R[1] @ C[1]
    ]
    vertices = np.array(list(combinations(range(12), 3)))
    P = N[vertices]
    use = abs(np.linalg.det(P)) > 1e-10
    points = np.linalg.solve(P[use], rhs[vertices[use]])
    good = np.all(points @ N.T - rhs < 1.0e-11, axis=1)
    if not good.any():
        return None
    point = points[good].mean(axis=0)
    clearance = float(np.min(rhs - N @ point))
    if clearance <= 1e-11:
        return None
    return dict(
        fixed_primitive_index=int(a),
        moving_primitive_index=int(b),
        world_point_at_zero_proximal_angles_m=point.tolist(),
        fixed_local_point_m=(R[0] @ (point - C[0])).tolist(),
        moving_box_erosion_m=err,
        guaranteed_inside_both_m=clearance,
    )


def geometry(scene):
    op = scene.optics
    if len(op.env) != 1 or op.names[-1] != "ground_plane" or op.env[0, 2, 3] != 0:
        raise ValueError("Proof assumes the archived horizontal empty-world ground")
    links = ["link2", "link3", "link4", "wrist_link1", "wrist_link2", "wrist_link3"]
    f = op.robot.poses(links, np.zeros((1, 7)))
    off = lambda l, x: f[l][0, :3, 3] + x * f[l][0, :3, 2]
    shoulder = off("link2", -0.0377)
    elbow = off("link4", -0.045)
    j3 = off("link3", 0)
    pivot = off("wrist_link2", -0.0355)
    same = [off("wrist_link1", 0.135), off("wrist_link3", -0.025625)]
    if (
        max(np.linalg.norm(s - pivot) for s in same) > 1e-7
        or np.linalg.norm(shoulder[:2]) > 1e-7
    ):
        raise ValueError("The geometric pivots changed")
    if np.linalg.norm(np.cross((pivot - elbow), f["wrist_link1"][0, :3, 2])) > 1e-7:
        raise ValueError(
            "The fifth twist no longer preserves the elbow-to-wrist vector"
        )
    reach = np.linalg.norm(j3 - shoulder) + np.linalg.norm(elbow - j3)
    assert reach < 0.353251
    body0, _ = op.frames(np.zeros((1, 7)))
    return dict(
        shoulder=shoulder,
        elbow=elbow,
        pivot=pivot,
        upper_arm=reach + WIRE,
        forearm=np.linalg.norm(pivot - elbow) + WIRE,
        body0=body0[0],
    )


def proof(root, depth):
    scene = Scene(root, "baseline")
    op = scene.optics
    g = geometry(scene)
    bounds = np.array([scene.cert.lower[-2:], scene.cert.upper[-2:]])
    lo = replay.COORDS[20623] - replay.RES / 2
    rays, possible = native_samples(op.pixels, lo[2], op.near, op.far)
    if not len(possible):
        raise ValueError("No optical samples satisfy even the necessary height bound")
    out = root / STUDY / "612_round10/j4/baseline/external_wrist_proof"
    out.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for head in (6, 7):
        boxes = [np.r_[bounds[0], bounds[1]]]
        leaves = []
        counts = Counter()
        areas = Counter()
        area = float(np.prod(bounds[1] - bounds[0]))
        for level in range(depth + 1):
            pending = []
            for start in range(0, len(boxes), 128):
                batch = np.asarray(boxes[start : start + 128])
                loq = batch[:, :2]
                hiq = batch[:, 2:]
                center = (loq + hiq) * 0.5
                delta = (hiq - loq) * 0.5
                angular = delta[0].sum()
                q = np.zeros((len(center), 7))
                q[:, -2:] = center
                bodies, heads = op.frames(q)
                tf = heads[:, head]
                h_offsets = np.einsum(
                    "nji,nj->ni", tf[:, :3, :3], tf[:, :3, 3] - g["elbow"]
                )
                slack = support(
                    rays,
                    possible,
                    h_offsets,
                    lo,
                    g["shoulder"][2],
                    g["upper_arm"],
                    g["forearm"] * angular + 4 * WIRE,
                )
                opt = np.max(slack, axis=1)
                collide = intersection_depth(
                    g["body0"],
                    bodies,
                    scene.cert.owners,
                    scene.cert.kinds,
                    scene.cert.sizes,
                    g["pivot"],
                    angular,
                )
                for box, spare, pair, dq, body in zip(
                    batch, opt, collide, delta, bodies
                ):
                    a, b = pair
                    witness = None
                    if spare >= 0 and a >= 0:
                        witness = common_material_point(
                            body,
                            g["pivot"],
                            half_boxes(scene.cert.kinds, scene.cert.sizes),
                            a,
                            b,
                            angular,
                        )
                    classif = (
                        "orientation_and_reach"
                        if spare < 0
                        else "certified_material_intersection"
                        if witness is not None
                        else "undecided"
                    )
                    if classif == "undecided" and level < depth:
                        axis = int(np.argmax(dq))
                        mid = (box[axis] + box[2 + axis]) / 2
                        l = box.copy()
                        r = box.copy()
                        l[2 + axis] = r[axis] = mid
                        pending.extend((l, r))
                        continue
                    leaves.append(
                        [level, *box.tolist(), classif, float(spare), witness]
                    )
                    counts[classif] += 1
                    areas[classif] += float(4 * np.prod(dq))
            boxes = pending
            if not boxes:
                break
        if not np.isclose(sum(areas.values()), area):
            raise ValueError("Joint-box partition incomplete")
        dest = out / f"head{head}_boxes.json.gz"
        with gzip.open(dest, "wt") as f:
            json.dump(
                dict(
                    columns=[
                        "depth",
                        "lo_q6",
                        "lo_q7",
                        "hi_q6",
                        "hi_q7",
                        "outcome",
                        "largest_allowed_support_spare_m",
                        "common_material_witness",
                    ],
                    rows=leaves,
                ),
                f,
                separators=(",", ":"),
            )
        all_results[head] = dict(
            counts=dict(counts),
            angle_area_fraction={k: v / area for k, v in areas.items()},
            unresolved_boxes=sum(l[5] == "undecided" for l in leaves),
            exclusion_proven=areas["undecided"] == 0,
            cell=[23, 22, 15],
            target_lower_m=lo.tolist(),
            all_pixels=len(rays),
            eligible_pixels=len(set(possible[:, 0])),
            indices_by_lattice_index={
                str(int(k)): int(sum(possible[:, 1] == k))
                for k in np.unique(possible[:, 1])
            },
            source_sha256=sha(dest),
            leaves=dest.name,
        )
        print(head, all_results[head]["angle_area_fraction"], flush=True)
    save_json(
        out / "bound.json",
        dict(
            scene="baseline",
            target=20623,
            depth=depth,
            heads=all_results,
            wrist_centres={
                k: v.tolist() if isinstance(v, np.ndarray) else v
                for k, v in g.items()
                if k != "body0"
            },
            world_sha256=scene.meta["world_sha256"],
            geometry_sha256=sha(scene.collision),
            optics=op.optics,
            model_source="actual empty-world ground equation and the recorded eight-head native optical lattice",
            wire_roundoff_allowance_m=WIRE,
            method_sha256=sha(Path(__file__)),
            scope="External ground-labelled returns only. Undecided rectangles permit all proximal joint angles, native pixel rows and collision geometry not already excluded; they do not prove a valid endpoint or a path.",
        ),
    )
    return all_results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--depth", type=int, default=16)
    a = p.parse_args()
    proof(a.workspace.resolve(), a.depth)
