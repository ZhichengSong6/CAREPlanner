"""Seven-way source-map-qualified optical failures and nonadjacent-body feasibility by camera."""

import argparse
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_certification import Contract
from h4_scene import Scene, FRAMES, TARGET, replay
from h4_view_search import inspect, MODES, REASONS
from oracle_exploration import csv_file

BANKS = ("target_views.npz", "refined_views.npz", "collision_refined_views.npz")


def members(scene):
    folder = scene.out / scene.scene
    return [f for f in BANKS if (folder / f).is_file()]


def read_view_bank(scene, name):
    folder = scene.out / scene.scene
    original = np.load(folder / name)
    strict = folder / ("map_checked_" + name)
    if strict.is_file():
        checks = np.load(strict)
        return original["q"], checks["reason"], checks["physical"]
    return original["q"], original["reason"], None


def run(scene):
    folder = scene.out / scene.scene
    c = Contract(scene)
    rows = []
    overview = {}
    for name in members(scene):
        src = np.load(folder / name)
        q = src["q"]
        prior = src["reason"]
        ys = []
        phys = []
        ds = []
        self_hits = []
        joint_filter = np.all((q >= scene.cert.lower) & (q <= scene.cert.upper), axis=1)
        hist = np.zeros((8, 3, 8), np.int64)
        act = np.zeros_like(hist)
        for start in range(0, len(q), 96):
            B, H = scene.optics.frames(q[start : start + 96])
            for k, (b, h) in enumerate(zip(B, H)):
                y, rc, _, _, _, sc = inspect(scene.optics, b, h, TARGET, scene.grid)
                if np.any(prior[start + k] == 0) or np.any(y == 0):
                    # Physical collision and map/reserve failures are independent.
                    overlap = c.collect(
                        q[start + k : start + k + 1], [np.zeros((8, 2))], [np.zeros(8)]
                    ).issues
                    physical = bool(
                        joint_filter[start + k]
                        and not set(overlap).intersection(
                            [
                                "physical_ground",
                                "nonadjacent_self_contact",
                                "independent_world_contact",
                            ]
                        )
                    )
                else:
                    hit = scene.cert.check(
                        q[start + k],
                        b,
                        np.ones(scene.grid.shape, np.uint8),
                        np.zeros((8, 2)),
                    )
                    physical = not hit and scene.cert.actual_contact(b) is None
                relative = np.einsum(
                    "hi,hi->h", replay.COORDS[TARGET] - h[:, :3, 3], h[:, :3, 2]
                )
                dz = 0.025 * np.sum(abs(h[:, :3, 2]), axis=1)
                ds.append(relative - dz > scene.optics.far)
                ys.append(y)
                phys.append(physical)
                hist += rc
                self_hits.append(sc)
                if physical:
                    act += rc
        reason = np.asarray(ys)
        physical = np.asarray(phys)
        far = np.asarray(ds)
        np.savez_compressed(
            folder / ("map_checked_" + name),
            reason=reason,
            physical=physical,
            far_cube=far,
            possible_self_mapper_writes=np.asarray(self_hits),
            ray_counts=hist,
            physically_clear_ray_counts=act,
        )
        summary = {}
        for m, mode in enumerate(MODES):
            before = np.any(prior[:, :, m] == 0, axis=1)
            after = np.any(reason[:, :, m] == 0, axis=1)
            summary[mode] = dict(
                original_external_poses=int(before.sum()),
                map_clear_external_poses=int(after.sum()),
                world_self_joint_clear_and_map_clear=int((after & physical).sum()),
                optical_positive_removed_for_known_occupied=int(
                    (before & ~after).sum()
                ),
            )
            for h in range(8):
                for r, which in enumerate(REASONS):
                    match = reason[:, h, m] == r
                    rows.append(
                        dict(
                            bank=name,
                            head=h,
                            frame=FRAMES[h],
                            mode=mode,
                            first_failure=which,
                            total_poses=len(q),
                            head_poses=int(match.sum()),
                            physically_clear_head_poses=int((match & physical).sum()),
                            target_crossing_rays=int(hist[h, m, r]),
                            physically_clear_target_crossing_rays=int(act[h, m, r]),
                            far_distance_only=int((match & far[:, h]).sum())
                            if r == 2
                            else "",
                            no_finite_external_or_self_return_in_usable_range=int(
                                (match & ~far[:, h]).sum()
                            )
                            if r == 2
                            else "",
                        )
                    )
        overview[name] = dict(
            poses=len(q),
            physically_clear_poses=int(physical.sum()),
            by_mapper=summary,
            source_sha256=sha(folder / name),
            checked_sha256=sha(folder / ("map_checked_" + name)),
        )
    csv_file(folder / "map_checked_optical_histogram.csv", rows)
    save_json(
        folder / "map_checked_optical_summary.json",
        dict(
            scene=scene.scene,
            source_map=scene.map_info,
            banks=overview,
            zero_to_seven=REASONS,
            validity="Source-adapted finite external world return, calibrated physical FoV, positive-length path to target, no nearer physical or source-known occupied obstruction. The same 25mm endpoint protection is enforced in all three variants. Pose counts select the furthest successful pipeline stage over the eligible rays. Per-ray and per-head failures are included.",
            procedural_units="Each proposal in its source bank is a pose sample, including explicitly retained ancestry repeats in adaptive search. The pose count does not estimate a probability over all joint space.",
        ),
    )
    print(scene.scene, overview, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    a = p.parse_args()
    run(Scene(a.workspace, a.scene))
