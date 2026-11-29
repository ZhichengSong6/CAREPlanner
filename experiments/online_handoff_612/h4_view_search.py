"""Per-head inverse sightline and camera-pose search at the required case014 voxel."""

import argparse
from collections import Counter
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene, TARGET, FRAMES, replay
from oracle_exploration import csv_file
from oracle_ray_model import digest

REASONS = (
    "free_world_return",
    "before_min_range",
    "beyond_range_or_no_finite_return",
    "outside_stride8_fov",
    "world_before_cell",
    "endpoint_guard",
    "lattice_miss",
    "self_occlusion",
)
MODES = ("native25", "exact_dda", "step10")
DIMS = np.asarray(replay.SHAPE, np.int32)
EMPTY_UNUSED = np.zeros(1, np.uint8)


@lru_cache(1)
def probe():
    src = Path(__file__).with_name("h4_optical.cpp")
    key = digest(src.read_bytes() + src.with_name("oracle_raster.cpp").read_bytes())[
        :16
    ]
    fpath = Path(tempfile.gettempdir()) / (
        "care_h4_probe_" + str(os.getuid()) + "_" + key + ".so"
    )
    if not fpath.exists():
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=fpath.parent)
        os.close(fd)
        try:
            subprocess.run(
                ["c++", "-O3", "-std=c++14", "-fPIC", "-shared", str(src), "-o", tmp],
                check=True,
            )
            os.replace(tmp, fpath)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    f = ct.CDLL(str(fpath)).target_views
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    u = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    f.argtypes = [
        d,
        i,
        d,
        ct.c_int,
        ct.c_int,
        d,
        d,
        ct.c_int,
        d,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        i,
        i,
        i,
        i,
        d,
        i,
        u,
        d,
        i,
        ct.c_int,
    ]
    f.restype = None
    return f


def inspect(optics, body, heads, target, source_map=None):
    poses = np.ascontiguousarray(np.concatenate([body, optics.env]))
    why = np.empty((8, 3), np.int32)
    rays = np.zeros((8, 3, 8), np.int32)
    pix = np.full((8, 3), -1, np.int32)
    obj = pix.copy()
    hits = np.zeros((8, 3, 2))
    self_free = np.zeros((8, 3), np.int32)
    probe()(
        poses,
        optics.kinds,
        optics.sizes,
        optics.nbody,
        len(poses),
        np.ascontiguousarray(heads),
        optics.pixels,
        len(optics.pixels),
        replay.COORDS[target],
        replay.RES,
        optics.near,
        optics.far,
        why,
        rays,
        pix,
        obj,
        hits,
        self_free,
        EMPTY_UNUSED if source_map is None else source_map,
        replay.LO,
        DIMS,
        int(source_map is not None),
    )
    return why, rays, pix, obj, hits, self_free


def inverse(
    scene,
    sid,
    n,
    rng,
    world_guided,
    ground_corner=False,
    target_flat=TARGET,
    start_q=None,
):
    optics = scene.optics
    robot = optics.robot
    head = FRAMES[sid]
    joints = [
        next(j for j in robot.parents.values() if j.name == k) for k in robot.joints
    ]
    path = set()
    cursor = head
    while cursor in robot.parents:
        joint = robot.parents[cursor]
        path.add(joint.name)
        cursor = joint.parent
    active = np.array([i for i, j in enumerate(joints) if j.name in path])
    q = np.clip(
        (0.0 if start_q is None else start_q)
        + rng.normal(size=(n, 7))
        * rng.choice([0.08, 0.20, 0.40, 0.8, 1.6], size=(n, 1)),
        scene.cert.lower,
        scene.cert.upper,
    )
    q[n * 3 // 4 :] = rng.uniform(
        scene.cert.lower, scene.cert.upper, (n - n * 3 // 4, 7)
    )
    target = replay.COORDS[target_flat] + rng.uniform(-0.023, 0.023, (n, 3))
    px = rng.integers(len(optics.pixels), size=n)
    if ground_corner:
        if target_flat != TARGET:
            raise ValueError(
                "This extreme ground tangent sampler is specific to the 20623 cube height"
            )
        # For a ground return below this high target, only the outer pixel
        # angles can span 0.725 m between near and far optical-z limits.
        target[:, 2] = rng.uniform(0.725001, 0.742, n)
        lens = np.sqrt(1.0 + np.sum(optics.pixels**2, axis=1))
        px = rng.choice(np.flatnonzero(lens > 0.725 / (optics.far - optics.near)), n)
    local = np.column_stack([optics.pixels[px], np.ones(n)])
    norm = np.linalg.norm(local, axis=1)[:, None]
    unit = local / norm
    depth = rng.uniform(0.157, 0.55, (n, 1))
    if world_guided:
        # Sample explicit physical camera positions and a roll-free optical direction
        # through the voxel to a surface proposal. Actual returns are always retraced.
        obj = rng.integers(0, len(optics.env), size=n)
        surf = np.empty((n, 3))
        for j in range(len(optics.env)):
            take = obj == j
            size = optics.sizes[optics.nbody + j]
            point = rng.uniform(-1, 1, (take.sum(), 3)) * size
            if j == 0:
                span = 0.045 if ground_corner else 0.15
                point[:, :2] = target[take, :2] + rng.uniform(
                    -span, span, (take.sum(), 2)
                )
                point[:, 2] = 0
            elif optics.kinds[optics.nbody + j] == 2:
                angle = rng.uniform(0, 2 * np.pi, take.sum())
                point[:, :2] = size[0] * np.column_stack((np.cos(angle), np.sin(angle)))
            else:
                axis = rng.integers(3, size=take.sum())
                point[np.arange(len(point)), axis] = size[axis] * rng.choice(
                    [-1.0, 1.0], len(point)
                )
            surf[take] = point @ optics.env[j, :3, :3].T + optics.env[j, :3, 3]
        direction = surf - target
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        max_z = 0.745 - np.linalg.norm(surf - target, axis=1)[:, None] / norm
        near = 0.1501 if ground_corner else 0.158
        depth = near + rng.uniform(0, 0.98, (n, 1)) * np.maximum(0.0, max_z - near)
        position = target - direction * depth * norm
    axes = np.array([joints[i].axis for i in active])
    children = [joints[i].child for i in active]
    for _ in range(44):
        f = robot.poses(children + [head], q)
        H = f[head]
        axis = np.stack([f[j][:, :3, :3] @ a for j, a in zip(children, axes)], axis=1)
        origins = np.stack([f[j][:, :3, 3] for j in children], axis=1)
        camera = H[:, :3, 3]
        orientation = np.einsum("nij,nj->ni", H[:, :3, :3], unit)
        if world_guided:
            err = np.concatenate(
                [position - camera, 0.22 * (direction - orientation)], axis=1
            )
            jac = np.concatenate(
                [
                    np.cross(axis, camera[:, None] - origins),
                    0.22 * np.cross(axis, orientation[:, None]),
                ],
                axis=2,
            )
        else:
            projected = camera + orientation * depth * norm
            err = target - projected
            jac = np.cross(axis, projected[:, None] - origins)
        JT = jac
        J = jac.transpose(0, 2, 1)
        step = np.linalg.solve(
            JT @ J + 0.0009 * np.eye(len(active)), (JT @ err[:, :, None])
        )[:, :, 0]
        step /= np.maximum(1.0, np.max(abs(step), axis=1)[:, None] / 0.15)
        q[:, active] = np.clip(
            q[:, active] + step, scene.cert.lower[active], scene.cert.upper[active]
        )
    H = robot.poses([head], q)[head]
    orientation = np.einsum("nij,nj->ni", H[:, :3, :3], unit)
    error = (
        np.linalg.norm(H[:, :3, 3] - position, axis=1)
        if world_guided
        else np.linalg.norm(H[:, :3, 3] + orientation * depth * norm - target, axis=1)
    )
    angle = (
        np.arccos(np.clip(np.sum(orientation * direction, axis=1), -1.0, 1.0))
        if world_guided
        else np.zeros(n)
    )
    return q, error, angle


def run(scene, n, seed):
    out = scene.out / scene.scene
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    q = []
    kind = []
    sources = []
    for sid in range(8):
        for guided in (False, True):
            solutions, err, ang = inverse(scene, sid, n, rng, guided)
            # The remaining approximate IK iterates are also actual attainable FK
            # viewpoints: their physical 8-head rays are evaluated on their own poses.
            label = ("camera_pose" if guided else "sightline") + "_" + str(sid)
            q.extend(solutions)
            kind.extend([label] * n)
            sources.append(
                dict(
                    head=sid,
                    method=label,
                    proposed=n,
                    solved_position_5mm_and_axis_2deg=int(
                        ((err <= 0.005) & (ang <= np.radians(2))).sum()
                    ),
                    min_positional_residual_m=float(min(err)),
                    min_optical_axis_error_rad=float(min(ang)),
                )
            )
    archival = []
    for folder in sorted((scene.old / "exploration").glob(scene.scene + "_617*")):
        bank = np.load(folder / "diagnostic_poses.npy")
        archival.append(bank)
    archive = np.unique(np.concatenate(archival), axis=0)
    q.extend(archive)
    kind.extend(["archived_q"] * len(archive))
    # Add near-rest sweeps to privilege small certifiable arm motion and to include zero.
    for scale in (0.055, 0.12, 0.22, 0.38, 0.65):
        a = np.clip(
            rng.normal(size=(256, 7)) * scale, scene.cert.lower, scene.cert.upper
        )
        q.extend(a)
        kind.extend(["local_q"] * len(a))
    q.append(scene.q0)
    kind.append("start")
    q = np.asarray(q)
    kind = np.asarray(kind)
    allwhy = []
    pixels = []
    objects = []
    witnesses = []
    selfclip = []
    geometry = []
    hist = np.zeros((8, 3, 8), np.int64)
    free = np.ones(replay.N, np.uint8)
    zero = np.zeros((8, 2))
    for start in range(0, len(q), 96):
        B, H = scene.optics.frames(q[start : start + 96])
        for j, (body, heads) in enumerate(zip(B, H)):
            y, count, px, obj, hit, sc = inspect(scene.optics, body, heads, TARGET)
            hist += count
            allwhy.append(y)
            pixels.append(px)
            objects.append(obj)
            witnesses.append(hit)
            selfclip.append(sc)
            issue = scene.cert.check(q[start + j], body, free, zero)
            geometry.append("clear" if issue is None else issue["reason"])
    qs = np.asarray(allwhy)
    np.savez_compressed(
        out / "target_views.npz",
        q=q,
        source=kind,
        reason=qs,
        pixel=np.asarray(pixels),
        surface=np.asarray(objects),
        witness=np.asarray(witnesses),
        self_clip_writes=np.asarray(selfclip),
        kinematic_geometry=np.array(geometry),
        per_ray_counts=hist,
    )
    rows = []
    for h in range(8):
        for k, mode in enumerate(MODES):
            for j, reason in enumerate(REASONS):
                rows.append(
                    dict(
                        head=h,
                        frame=FRAMES[h],
                        mode=mode,
                        first_reason=reason,
                        head_pose_count=int((qs[:, h, k] == j).sum()),
                        evaluated_fk_poses=len(q),
                        target_intersecting_pixel_ray_count=int(hist[h, k, j]),
                    )
                )
    csv_file(out / "optical_first_failures.csv", rows)
    save_json(
        out / "optical_search.json",
        dict(
            seed=seed,
            scene=scene.scene,
            finite_configurations=len(q),
            original_archived_unique_configurations=len(archive),
            ik_sources=sources,
            physical_geometry=dict(Counter(geometry)),
            viable_configurations={
                mode: int(
                    np.sum(
                        (qs[:, :, i] == 0).any(axis=1) & (np.array(geometry) == "clear")
                    )
                )
                for i, mode in enumerate(MODES)
            },
            scope="All eight calibrated cameras and their 1260 stride-8 pixel directions. Free requires the actual external surface and an adapted free write. "
            "A self-clipped ray before the body may update ordinary map cells and is tabulated separately. Range includes no finite surface behind the target before 0.75m. "
            "Self- and environment-geometry are loaded from the original robot and world. Alternate IK solutions/rolls and unsampled regions remain possible.",
            history_sha256=sha(out / "target_views.npz"),
            map=scene.map_info,
        ),
    )
    print(
        scene.scene,
        len(q),
        [
            (
                MODES[i],
                int(
                    np.sum(
                        (qs[:, :, i] == 0).any(axis=1)
                        & (np.asarray(geometry) == "clear")
                    )
                ),
            )
            for i in range(3)
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", choices=("height_clutter", "baseline"), required=True)
    p.add_argument("--per-head-ik", type=int, default=512)
    p.add_argument("--seed", type=int, default=61820623)
    a = p.parse_args()
    run(Scene(a.workspace, a.scene), a.per_head_ik, a.seed)
