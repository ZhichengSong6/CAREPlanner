"""Re-evaluate enclosed wrist material and native positive ray controls independently."""

import argparse, csv, gzip, json
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from i4_replay_profile import writing_rows
from oracle_exploration import STUDY, read


def signed(point, part, half, kind):
    local = (point - part[:, :3, 3])[:, None, :] @ part[:, :3, :3]
    local = local[:, 0, :]
    if kind == 1:
        delta = abs(local) - half
        return np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(
            np.max(delta, axis=1), 0
        )
    if kind == 2:
        delta = np.column_stack(
            (np.linalg.norm(local[:, :2], axis=1) - half[0], abs(local[:, 2]) - half[2])
        )
        return np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(
            np.max(delta, axis=1), 0
        )
    raise ValueError("Unknown wrist primitive")


def check(root):
    d = root / STUDY
    out = d / "612_round10/j4/baseline/external_wrist_proof"
    scene = Scene(root, "baseline")
    op = scene.optics
    proof = read(out / "bound.json")
    checks = []
    rays = []
    old = d / "612_round9/i4/empty_wrist_rays/native_wrist_search.json"
    archive = read(old)["rows"]
    for head in (6, 7):
        info = proof["heads"][str(head)]
        bound = out / info["leaves"]
        if info["source_sha256"] != sha(bound):
            raise ValueError("Changed joint partition")
        with gzip.open(bound, "rt") as f:
            leaves = json.load(f)["rows"]
        for group in range(0, len(leaves), 48):
            use = [
                r
                for r in leaves[group : group + 48]
                if r[5] == "certified_material_intersection"
            ]
            if not use:
                continue
            qs = []
            points = []
            ids = []
            meta = []
            for depth, x, y, u, v, kind, spare, ret in use:
                if ret is None or ret["guaranteed_inside_both_m"] <= 0:
                    raise ValueError("Missing interior witness")
                for q6, q7 in (
                    (x, y),
                    (x, v),
                    (u, y),
                    (u, v),
                    ((x + u) / 2, (y + v) / 2),
                ):
                    qs.append([0.0] * 5 + [q6, q7])
                    points.append(ret["world_point_at_zero_proximal_angles_m"])
                    ids.append(
                        [ret["fixed_primitive_index"], ret["moving_primitive_index"]]
                    )
                    meta.append((x, y, u, v))
            B, _ = op.frames(np.asarray(qs))
            points = np.asarray(points)
            ids = np.asarray(ids)
            vals = np.zeros((len(qs), 2))
            for side in (0, 1):
                for k in np.unique(ids[:, side]):
                    mask = ids[:, side] == k
                    vals[mask, side] = signed(
                        points[mask],
                        B[mask, k],
                        scene.cert.sizes[k],
                        scene.cert.kinds[k],
                    )
            if np.any(vals >= 0):
                raise ValueError(
                    "An enclosed material point is outside the native shape"
                )
            for box, m in zip(meta, -vals.max(axis=1)):
                checks.append(dict(head=head, box=box, actual_common_interior_m=m))
        low = np.array([r[1:3] for r in leaves])
        high = np.array([r[3:5] for r in leaves])
        for r in [x for x in archive if x["head"] == head]:
            q = np.asarray(r["q"])
            B, H = op.frames(q[None])
            writing = writing_rows(scene, B[0], H[0, head], 20623)
            external = [
                w
                for w in writing
                if w["free"]
                and w["physical_hit"] == 1
                and w["surface"] == "ground_plane"
            ]
            if len(external) != len(r["external_ground_free_writers"]):
                raise ValueError("Historical physical ray controls changed")
            ids = np.flatnonzero(
                np.all(q[-2:] >= low, axis=1) & np.all(q[-2:] <= high, axis=1)
            )
            kinds = {leaves[i][5] for i in ids}
            if not kinds or (external and kinds != {"certified_material_intersection"}):
                raise ValueError("A true physical ray contradicts its exclusion cell")
            if (
                not r["world_and_link_issues"]
                and "certified_material_intersection" in kinds
            ):
                raise ValueError(
                    "An archived collision-free pose contradicts the material witness"
                )
            rays.append(
                dict(
                    head=head,
                    seed=r["seed"],
                    weight=r["weight"],
                    external_pixel_rows=len(external),
                    archived_wrist_overlap_m=r["maximum_self_overlap_m"],
                    archive_pose_had_no_body_issues=not r["world_and_link_issues"],
                    branch_categories="|".join(sorted(kinds)),
                    q_rad=q.tolist(),
                )
            )
    with (out / "historical_controls.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rays[0]))
        w.writeheader()
        w.writerows(rays)
    report = dict(
        material_corners_and_centres=len(checks),
        smallest_confirmed_boundary_interior_m=min(
            c["actual_common_interior_m"] for c in checks
        ),
        historical_full_poses=len(rays),
        external_ground_writing_poses=sum(r["external_pixel_rows"] > 0 for r in rays),
        archived_positive_pixels=sum(r["external_pixel_rows"] for r in rays),
        collision_free_controls=sum(r["archive_pose_had_no_body_issues"] for r in rays),
        contradictions=0,
        archived_source_sha256=sha(old),
        bounds_sha256=sha(out / "bound.json"),
        check_sha256=sha(Path(__file__)),
    )
    save_json(out / "independent_controls.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    a = p.parse_args()
    check(a.workspace.resolve())
