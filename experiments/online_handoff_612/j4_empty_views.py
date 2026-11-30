"""Search all native empty-scene free-return types by eliminating base yaw, then recheck the full posed sensor and robot."""

import argparse
from pathlib import Path
import ctypes as ct
import os, tempfile, subprocess, hashlib
from collections import Counter
import numpy as np
from h4_scene import Scene, replay
from i4_ground_view_search import radial_angle
from i4_joint_gap import static_contract
from i4_replay_profile import writing_rows
from oracle_exploration import STUDY, read
from calibrate_tracking_envelope import save_json, sha


def library():
    src = Path(__file__).with_name("j4_radial_rays.cpp")
    fingerprint = hashlib.sha256(
        b"".join(
            p.read_bytes()
            for p in (
                src,
                src.with_name("h4_optical.cpp"),
                src.with_name("oracle_raster.cpp"),
            )
        )
    ).hexdigest()
    path = Path(tempfile.gettempdir()) / (
        "care_j4_radial_" + str(os.getuid()) + "_" + fingerprint[:20] + ".so"
    )
    if not path.is_file():
        fd, f = tempfile.mkstemp(suffix=".so", dir=path.parent)
        os.close(fd)
        try:
            subprocess.run(
                ["c++", "-O3", "-std=c++14", "-fPIC", "-shared", str(src), "-o", f],
                check=True,
            )
            os.replace(f, path)
        finally:
            if os.path.exists(f):
                os.unlink(f)
    func = ct.CDLL(str(path)).j4_radial_candidates
    dbl = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    ii = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    func.argtypes = (
        [dbl, dbl, ii, dbl, ct.c_int, dbl, dbl, ct.c_int, ct.c_int]
        + [ct.c_double] * 4
        + [dbl, ii]
    )
    func.restype = None
    return func, fingerprint


def cell_yaws(lo, hi, r, preferred_angle=None):
    """Admissible base yaw for a point of radial distance r, in any horizontal quadrant."""
    if r <= 1e-12:
        return 0.0
    boundary = [-np.pi, np.pi]
    for x in (lo[0], hi[0]):
        if abs(x) <= r:
            a = np.arccos(np.clip(x / r, -1, 1))
            boundary.extend([a, -a])
    for y in (lo[1], hi[1]):
        if abs(y) <= r:
            a = np.arcsin(np.clip(y / r, -1, 1))
            boundary.extend([a, (np.pi - a + np.pi) % (2 * np.pi) - np.pi])
    angles = np.unique(np.array(boundary))
    centres = (angles[1:] + angles[:-1]) * 0.5
    probe = np.r_[angles, centres]
    if preferred_angle is not None:
        # Project the zero-base-rotation solution into every admissible angular interval.
        # Slight inward offsets preserve an actual native sample after float camera transforms.
        u = np.clip(preferred_angle, angles[:-1], angles[1:])
        inward = np.minimum((angles[1:] - angles[:-1]) * 0.4, 0.001 / max(r, 1e-9))
        probe = np.r_[probe, u, angles[:-1] + inward, angles[1:] - inward]
    xy = np.c_[r * np.cos(probe), r * np.sin(probe)]
    diff = np.minimum(xy - lo[:2], hi[:2] - xy).min(axis=1)
    if preferred_angle is not None and np.any(diff > 3.0e-5):
        costs = abs((probe - preferred_angle + np.pi) % (2 * np.pi) - np.pi)
        costs[diff <= 3.0e-5] = np.inf
        return float(probe[np.argmin(costs)])
    return float(probe[np.argmax(diff)])


def run(
    root,
    seed=62020623,
    random_count=16384,
    generations=3,
    include_archive=True,
    starting_witness=None,
    target=20623,
    prefer_start_yaw=False,
):
    scene = Scene(root, "baseline")
    op = scene.optics
    if op.env.shape[0] != 1 or op.kinds[-1] != 3:
        raise ValueError(
            "Base-yaw invariance requires ground as the only world collision geometry"
        )
    d = root / STUDY / "612_round10"
    folder = d / "j4/baseline"
    if target != 20623:
        folder = folder / "dependency_optics" / str(target)
    folder.mkdir(exist_ok=True, parents=True)
    c, m = static_contract(
        scene, d.parent / "612_round9/i1/g2_measured_brake_envelope.json", "g2"
    )
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        state = z["state"]
        q0 = z["q_start"]
    lo = replay.COORDS[target] - replay.RES * 0.5
    hi = replay.COORDS[target] + replay.RES * 0.5
    rmin = np.linalg.norm(np.maximum(lo[:2], 0) + np.minimum(hi[:2], 0))
    rmax = np.linalg.norm(np.maximum(abs(lo[:2]), abs(hi[:2])))
    yaw = (
        radial_angle
        if target == 20623
        else (lambda radius, lb, ub: cell_yaws(lb, ub, radius))
    )
    rng = np.random.default_rng(seed)
    low = scene.cert.lower
    high = scene.cert.upper
    uniform = rng.uniform(low, high, (random_count // 2, 7))
    local = np.clip(
        q0
        + rng.normal(size=(random_count - len(uniform), 7))
        * rng.choice(
            [0.12, 0.30, 0.55, 0.90, 1.35, 1.75], size=(random_count - len(uniform), 1)
        ),
        low,
        high,
    )
    archive = []
    if include_archive:
        for name in ("target_views", "refined_views", "collision_refined_views"):
            with np.load(scene.out / "baseline" / (name + ".npz")) as z:
                archive.append(z["q"])
    # All generated scenes rotate with the physical base yaw; exact map and FK are checked afterward.
    bank = np.vstack([uniform, local] + archive)
    bank[:, 0] = 0.0
    qs = np.unique(np.round(bank, 11), axis=0)
    if starting_witness:
        init = np.asarray(
            [
                x["q"]
                for x in read(starting_witness)["reported_diverse_witnesses"]
                if not x["occupied"]
            ]
        )
        if not len(init):
            raise ValueError("No known-occupied clear source views available")
        pert = init[rng.integers(len(init), size=random_count)] + rng.normal(
            size=(random_count, 7)
        ) * rng.choice([0.015, 0.035, 0.08, 0.16, 0.35, 0.6], size=(random_count, 1))
        qs = np.vstack([init, np.clip(pert, low, high)])
        qs[:, 0] = 0.0
    func, fingerprint = library()
    stats = Counter()
    accepted = []
    neighbours = []
    generational = []
    for gen in range(generations):
        if gen:
            if not neighbours:
                break
            score = np.array([p[0] for p in neighbours])
            best = np.array([p[1] for p in neighbours])
            sel = np.argsort(-score)[: min(96, len(best))]
            qs = best[rng.choice(sel, random_count)] + rng.normal(
                size=(random_count, 7)
            ) * rng.choice([0.025, 0.07, 0.14, 0.3], size=(random_count, 1))
            qs = np.clip(qs, low, high)
            qs[:, 0] = 0.0
        near = []
        before = len(accepted)
        for offset in range(0, len(qs), 64):
            poses = qs[offset : offset + 64]
            b, h = op.frames(poses)
            out = np.zeros((len(poses), 8, 2, 4))
            ids = np.full((len(poses), 8, 2, 3), -1, np.int32)
            func(
                np.ascontiguousarray(b),
                np.ascontiguousarray(h),
                op.kinds,
                op.sizes,
                op.nbody,
                op.env,
                op.pixels,
                len(op.uv),
                len(poses),
                rmin,
                rmax,
                lo[2],
                hi[2],
                out,
                ids,
            )
            stats["internal_poses_checked"] += len(poses)
            for idx, head, cls in zip(*np.nonzero(out[:, :, :, 0] > -0.022)):
                spare, x, y, z = out[idx, head, cls]
                base = poses[idx]
                pix, body, step = ids[idx, head, cls]
                rho = np.hypot(x, y)
                if spare <= 1e-8:
                    near.append((spare - 0.0001 * np.linalg.norm(base), base.copy()))
                    continue
                q = base.copy()
                point_angle = np.arctan2(y, x)
                desired = (
                    cell_yaws(lo, hi, rho, point_angle + q0[0])
                    if prefer_start_yaw
                    else yaw(rho, lo, hi)
                )
                q[0] = (desired - point_angle + np.pi) % (2 * np.pi) - np.pi
                if np.any(q < low) or np.any(q > high):
                    continue
                stats[
                    "generated_external" if cls == 0 else "generated_clipped_self"
                ] += 1
                req = c.rest(q, m)
                u, o = req.blocked(state)
                if req.issues:
                    stats["rejected_" + req.issues[0]] += 1
                    near.append(
                        (-0.003 - 0.001 * len(req.issues) + min(spare, 0.004), q.copy())
                    )
                    continue
                B, H = op.frames(q[None])
                B = B[0]
                H = H[0]
                rays = op.rays(B, H[head])
                grid, _, _ = op.map_rays(H[head], rays)
                rows = writing_rows(scene, B, H[head], target)
                valid = [
                    v
                    for v in rows
                    if v["free"]
                    and v["physical_hit"] == cls + 1
                    and v["pixel_index"] == pix
                ]
                if grid[target] != 1 or not valid:
                    stats["unconfirmed_native_after_yaw"] += 1
                    continue
                stats["physical_world_writer_" + str(cls + 1)] += 1
                label = (
                    "known_occupied" if len(o) else ("unknown" if len(u) else "clear")
                )
                stats["held_" + label] += 1
                row = dict(
                    q=q.tolist(),
                    head=int(head),
                    target=target,
                    raw_witness=valid[0],
                    native_class=int(cls + 1),
                    native_lattice_index=int(step),
                    seed=seed,
                    generation=gen,
                    base_yaw_rad=float(q[0]),
                    geometric_spare_m=spare,
                    required_unknown=u.tolist(),
                    occupied=o.tolist(),
                    hold=req.describe(state),
                    max_joint_from_start=float(np.max(abs(q - q0))),
                )
                accepted.append(row)
                near.append(
                    (
                        (0.3 if not len(o) else 0.06)
                        - 0.002 * len(u)
                        - 0.001 * np.linalg.norm(q),
                        q.copy(),
                    )
                )
        near.sort(key=lambda x: -x[0])
        neighbours = []
        for x in near:
            if all(np.linalg.norm(x[1][1:] - a[1][1:]) > 0.08 for a in neighbours):
                neighbours.append(x)
            if len(neighbours) == 96:
                break
        generational.append(
            dict(
                generation=gen,
                poses=len(qs),
                additional_true_native_writers=len(accepted) - before,
            )
        )
        accepted.sort(
            key=lambda v: (
                bool(v["occupied"]),
                len(v["required_unknown"]),
                v["max_joint_from_start"],
            )
        )
        # Retain diverse candidates when overlapping rays confirm nearly the same arm posture.
        witnesses = []
        for x in accepted:
            if all(np.linalg.norm(np.array(x["q"]) - y["q"]) > 0.03 for y in witnesses):
                witnesses.append(x)
            if len(witnesses) >= 128:
                break
        save_json(
            folder / f"radial_{seed}.json",
            dict(
                seed=seed,
                initial_witness_sha256=sha(starting_witness)
                if starting_witness
                else None,
                source_world_sha256=scene.meta["world_sha256"],
                oracle_geometry_sha256=fingerprint,
                prefer_start_yaw=prefer_start_yaw,
                frozen_map_sha256=sha(d / "j3/baseline/B3/map.npz"),
                actual_source_clock_sha256=sha(scene.clock_path),
                generations=generational,
                counts=dict(stats),
                reported_diverse_witnesses=witnesses,
                rule="Every seed is re-rendered at the solved base yaw on the real native camera lattice; physical self returns only contribute prior 25 mm-clipped free space. No kinematic source masks are written into a map.",
            ),
        )
        print(seed, gen, len(qs), len(witnesses), dict(stats), flush=True)
    return witnesses


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--seed", type=int, default=62020623)
    p.add_argument("--random-count", type=int, default=16384)
    p.add_argument("--generations", type=int, default=3)
    p.add_argument("--no-archive", action="store_true")
    p.add_argument("--starting-witness", type=Path)
    p.add_argument("--target", type=int, default=20623)
    p.add_argument("--prefer-start-yaw", action="store_true")
    a = p.parse_args()
    run(
        a.workspace,
        a.seed,
        a.random_count,
        a.generations,
        not a.no_archive,
        a.starting_witness,
        a.target,
        a.prefer_start_yaw,
    )
