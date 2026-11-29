"""Recompute S6 on the round-nine goal/observation poses with the original fixed installation mask."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np

from audit_mount_envelope import FLANGE_CENTERS, flange_gaps
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene, replay
from oracle_exploration import STUDY, read


def measure(root):
    d = root / STUDY / "612_round9"
    mask_file = root / STUDY / "612_round2/fixed_mount_voxels.json"
    mask = read(mask_file)
    ids = np.asarray([r["index"] for r in mask["voxels"]])
    indices = np.rint((FLANGE_CENTERS - replay.LO) / replay.RES).astype(int)
    if len(ids) != 22 or {tuple(i) for i in indices} != {
        tuple(i) for i in mask["case014_four_indices"]
    }:
        raise ValueError("The original fixed-mount or flange cells have changed")
    report = {}
    for name in ("height_clutter", "baseline"):
        scene = Scene(root, name)
        f = d / "i4" / name
        if (
            sha(scene.collision) != mask["urdf_sha256"]
            or not np.array_equal(
                scene.mask, np.sort(np.ravel_multi_index(ids.T, replay.SHAPE))
            )
            or mask["resolution_m"] != replay.RES
        ):
            raise ValueError("Mask does not have the current native URDF/grid identity")
        groups = defaultdict(list)
        groups["native_measured_starts"] = [
            r["q"] for r in scene.map_info["source_windows"]
        ]
        groups["original_tolerance_goal_IK"] = np.vstack(
            [scene.branches, np.load(scene.out / name / "additional_goal_ik.npy")]
        )
        for fp in (
            sorted((d / "i4/directed_predictions").glob("*.packets.jsonl.gz"))
            if name == "height_clutter"
            else []
        ):
            with gzip.open(fp, "rt") as st:
                for line in st:
                    r = json.loads(line)
                    groups["directed_writing_head_poses"].extend(
                        x["q"] for x in r["target_rows"]
                    )
        for fp in f.glob("*/*/rrt_union.json"):
            w = read(fp)["winner"]
            if w:
                for a, b in zip(w["vertices"], w["vertices"][1:]):
                    a, b = np.array(a), np.array(b)
                    n = max(1, int(np.ceil(np.max(abs(b - a)) / 0.005)))
                    groups["geometric_approach_grid"].extend(
                        a + (b - a) * np.linspace(0.0, 1.0, n + 1)[:, None]
                    )
        for fp in f.glob("*/*/views/[0-9]*.json"):
            groups["gap_observation_views"].extend(
                x["q"] for x in read(fp)["best_views"]
            )
        for fp in f.glob("*/*/cross_checked_search.json"):
            for variant in read(fp)["trials"]:
                groups["retimed_observation_endpoints"].extend(
                    x["q"] for x in variant["checked_steps"]
                )
        if name == "baseline":
            groups["explicit_empty_ground_ray_poses"] = [
                read(fp)["input"]["q"]
                for fp in (d / "i4/empty_directed_geometry").glob("*.json")
            ]
        else:
            alt = d / "i4/post_observation_reroute/target_reselection.json"
            if alt.is_file():
                groups["post_observation_requalified_goal_poses"] = [
                    x["q"] for x in read(alt)["best_new_candidates"]
                ]
        per = {}
        dmins = np.full(4, np.inf)
        for k, qs in groups.items():
            if len(qs) == 0:
                continue
            qs = np.unique(np.round(np.asarray(qs), 12), axis=0)
            dist = np.full(4, np.inf)
            for j in range(0, len(qs), 512):
                dist = np.minimum(
                    dist, flange_gaps(scene.optics.robot, qs[j : j + 512])[1]
                )
            per[k] = dict(unique_poses=len(qs), minimum_full_box_gap_m=dist.tolist())
            dmins = np.minimum(dmins, dist)
        report[name] = dict(
            source_world_sha256=scene.meta["world_sha256"],
            sources=per,
            passed=bool(np.min(dmins) > 0),
            four_full_box_gaps_m=dmins.tolist(),
            map_initial_prior_cells=int(np.count_nonzero(scene.prior)),
        )
    out = dict(
        mask_sha256=sha(mask_file),
        collision_urdf_sha256=mask["urdf_sha256"],
        mask_cells=len(ids),
        fixed_indices=ids.tolist(),
        voxel_side_m=replay.RES,
        link="link1",
        shell_m=mask["envelope_m"],
        four_indices=indices.tolist(),
        four_centres_m=FLANGE_CENTERS.tolist(),
        analytic_witness="The upright lower-flange cylinder rotates about its axis; its radial distance and its bottom height are invariant in q1. Every other link1 collision solid has greater vertical clearance. The reported distances are to closed voxel boxes.",
        mask_added_to_free=0,
        scenes=report,
    )
    save_json(d / "i4/s6.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    print(measure(p.parse_args().workspace)["scenes"])
