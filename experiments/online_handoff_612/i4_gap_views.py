"""Physically retrace all eight ToF heads for each original-goal gap and retain view prerequisites."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene, FRAMES, replay
from h4_view_search import inverse, inspect, REASONS
from i4_joint_gap import static_contract
from oracle_exploration import read


def tasks(directory):
    constraints = read(directory / "static_union.json")
    dynamic = directory / "dynamic_union.json"
    if dynamic.is_file():
        d = read(dynamic)
        return d["hypothetically_free"], (
            "conditional_motion_and_terminal"
            if d["conditional_speed_profile_supported"]
            else "geometric_approach_with_unresolved_motion_clearance"
        )
    rrt = directory / "rrt_union.json"
    best = read(rrt)["winner"] if rrt.is_file() else constraints["winner"]
    if best:
        return best["union"], "terminal_and_approach"
    with gzip.open(directory / "terminal.jsonl.gz", "rt") as f:
        ends = [r for r in json.load(f) if r["geometry_ok"]]
    if not ends:
        return [], "no_physically_admissible_goal_in_this_sample"
    # Evaluate all remaining terminal geometries when no conditional approach was found.
    return sorted(
        {x[0] for r in ends for x in r["terminal"]["unknown_cells_and_link_bits"]}
    ), "union_of_physically_admissible_sampled_terminals"


def height_certificates(scene, flat):
    if scene.scene != "baseline":
        return []
    bottom = float(replay.COORDS[flat, 2] - 0.5 * replay.RES)
    rows = []
    for i, frame in enumerate(FRAMES):
        link = frame
        upper = 0.0
        while link in scene.optics.robot.parents:
            j = scene.optics.robot.parents[link]
            if j.origin:
                upper += np.linalg.norm(j.origin.xyz)
            link = j.parent
        required = (
            bottom / (1.0 - scene.optics.near / scene.optics.far) if bottom > 0 else 0.0
        )
        rows.append(
            dict(
                head=i,
                camera_height_upper_m=float(upper),
                camera_height_needed_m=required,
                external_ground_return_impossible=bool(upper < required),
            )
        )
    return rows


def run(scene, directory, table, kind, n, extra=()):
    base = read(directory / "static_union.json")
    part = directory / "views"
    part.mkdir(parents=True, exist_ok=True)
    targets, mode = tasks(directory)
    targets = sorted(set(targets) | set(extra))
    with np.load(directory / "state.npz") as f:
        state, anchor = f["state"], f["anchor"]
    todo = [k for k in targets if not (part / (str(k) + ".json")).exists()]
    op = scene.optics
    c, margin = static_contract(scene, table, kind)
    archive = np.load(scene.out / scene.scene / "target_views.npz")["q"]
    shared_rng = np.random.default_rng(6192042)
    shared = np.vstack(
        [
            anchor,
            scene.q0,
            archive[shared_rng.choice(len(archive), 24, replace=False)],
            np.clip(
                anchor
                + shared_rng.normal(size=(50, 7))
                * shared_rng.uniform(0.03, 0.5, (50, 1)),
                scene.cert.lower,
                scene.cert.upper,
            ),
        ]
    )
    for start in range(0, len(todo), 8):
        batch = todo[start : start + 8]
        # Group inverse kinematics by physical head and invocation to share vectorized FK.
        poses = {k: [shared] for k in batch}
        design = np.repeat(np.array(batch, int), n)
        rng = np.random.default_rng(61949000 + sum(batch))
        for sid in range(8):
            for guided in (False, True):
                qs, _, _ = inverse(
                    scene,
                    sid,
                    len(design),
                    rng,
                    guided,
                    target_flat=design,
                    start_q=anchor,
                )
                for k in batch:
                    poses[k].append(qs[design == k])
        for k in batch:
            qs = np.unique(np.round(np.vstack(poses[k]), 12), axis=0)
            body, heads = op.frames(qs)
            histogram = np.zeros((8, 8), int)
            ray_histogram = histogram.copy()
            rejects = Counter()
            positive = []
            physical = 0
            all_on_native = 0
            self_free = 0
            for i, q in enumerate(qs):
                req = c.rest(q, margin)
                u, o = req.blocked(state)
                if req.issues or len(o):
                    rejects.update(req.issues or ("known_occupied_at_hold",))
                    continue
                physical += 1
                why, rays, pix, objects, hits, own = inspect(
                    op, body[i], heads[i], k, state
                )
                histogram[np.arange(8), why[:, 0]] += 1
                ray_histogram += rays[:, 0]
                self_free += int(np.sum(own[:, 0]))
                valid = np.flatnonzero(why[:, 0] == 0)
                if not len(valid):
                    continue
                all_on_native += 1
                observations = []
                for j in valid:
                    idx = int(pix[j, 0])
                    dep, along = hits[j, 0]
                    head = heads[i, j]
                    uv = op.uv[idx]
                    local = np.r_[op.pixels[idx], 1.0] * dep
                    endpoint = head[:3, 3] + head[:3, :3] @ local
                    observations.append(
                        dict(
                            head=int(j),
                            head_frame=FRAMES[j],
                            pixel=idx,
                            pixel_uv=uv.tolist(),
                            map_free_sample_after_adapted_start_m=float(along),
                            finite_return_optical_depth_m=float(dep),
                            camera_m=head[:3, 3].tolist(),
                            world_return_m=endpoint.tolist(),
                            surface=op.names[int(objects[j, 0])],
                            native_free_pixel_count=int(rays[j, 0, 0]),
                        )
                    )
                dis = float(np.linalg.norm(q - anchor))
                positive.append(
                    (
                        len(u),
                        dis,
                        dict(
                            q=q.tolist(),
                            unknown_at_hold=u.tolist(),
                            unknown_at_hold_by_link=req.describe(state)[
                                "unknown_cells_and_link_bits"
                            ],
                            measurement=observations,
                            joint_distance_from_anchor=dis,
                        ),
                    )
                )
            positive.sort(key=lambda e: e[:2])
            top = [r[2] for r in positive[:8]]
            heights = height_certificates(scene, k)
            if len(heights) == 8 and all(
                x["external_ground_return_impossible"] for x in heights
            ):
                status = "impossible_external_ground_return_by_height_on_all_heads"
            elif positive:
                status = "external_native_free_ray_witness"
            else:
                status = "no_external_writer_in_finite_tested_camera_poses"
            summary = dict(
                flat=k,
                index=np.array(np.unravel_index(k, replay.SHAPE)).tolist(),
                centre_m=replay.COORDS[k].tolist(),
                scene=scene.scene,
                kind=kind,
                source_table_sha256=sha(table),
                source_map=base["source_map"],
                status=status,
                poses=len(qs),
                admissible_holds_ignoring_unknown=physical,
                hard_conflicts=dict(rejects),
                poses_with_real_world_native25_ray=all_on_native,
                unblocked_held_view_poses=sum(r[0] == 0 for r in positive),
                reason_order=REASONS,
                first_reason_by_head=histogram.tolist(),
                per_intersecting_ray_reasons_by_head=ray_histogram.tolist(),
                best_views=top,
                self_clipped_rays_with_native_free_sample=self_free,
                empty_ground_height_by_head=heights,
                limits="Per-head histogram is one first outcome per physically admissible pose. Endpoint and route prerequisites are different. A failed finite sample is not a global optical impossibility proof.",
            )
            save_json(part / (str(k) + ".json"), summary)
        print(
            scene.scene,
            kind,
            "complete optical cells",
            start + len(batch),
            "/",
            len(todo),
            flush=True,
        )
    save_json(
        part / "index.json",
        dict(
            gap_cells=targets,
            selection=mode,
            samples_per_head_per_ik_method=n,
            available={str(k): sha(part / (str(k) + ".json")) for k in targets},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--kind", default="g2")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--extra", type=int, nargs="*", default=[])
    a = p.parse_args()
    run(Scene(a.workspace, a.scene), a.directory, a.table, a.kind, a.n, a.extra)
