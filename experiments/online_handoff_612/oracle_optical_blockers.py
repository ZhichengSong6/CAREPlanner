#!/usr/bin/env python3
"""Classify remaining task-region cells across the finite case014 pose sample."""

import argparse
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from oracle_exploration import STUDY, csv_file, read, write
from oracle_path import Certificates
from oracle_ray_model import DepthOracle, digest
from audit_mount_envelope import replay

FLAGS = (
    "angular_near",
    "sampled_in_range",
    "no_finite_return",
    "self_occluded",
    "occluded_by_known_occupied",
    "occluded_by_unmapped_surface",
    "before_or_in_finite_hit",
)
SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC / "src/egocentric_arm_planner/scripts"))


def native():
    src = Path(__file__).with_name("oracle_optical_coverage.cpp")
    cache = Path(tempfile.gettempdir()) / ("care_geometry_oracle_" + str(os.getuid()))
    cache.mkdir(exist_ok=True)
    libpath = cache / (digest(src.read_bytes())[:20] + ".so")
    if not libpath.exists():
        fd, temp = tempfile.mkstemp(suffix=".so", dir=cache)
        os.close(fd)
        try:
            subprocess.run(
                ["c++", "-std=c++14", "-O2", "-shared", "-fPIC", str(src), "-o", temp],
                check=True,
            )
            os.replace(temp, libpath)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
    f = ct.CDLL(str(libpath)).optical_coverage
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    b = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    f.argtypes = [
        d,
        d,
        ct.c_int,
        d,
        b,
        ct.c_double,
        ct.c_double,
        d,
        i,
        ct.c_double,
        b,
        i,
        ct.c_int,
        b,
        i,
    ]
    f.restype = None
    return f


def category(flags, from_unknown, from_other, from_safe):
    if from_safe:
        return "visible_from_certified_sample_path_or_selection_unresolved"
    if from_unknown and not from_other:
        return "visible_only_from_sampled_poses_rejected_by_UNKNOWN"
    if from_unknown or from_other:
        return "visible_from_rejected_samples_mixed_or_other_reason"
    if not flags[1]:
        return (
            "only_inside_minimum_depth"
            if flags[0]
            else "no_sampled_in_range_field_of_view"
        )
    if flags[4] and not any(flags[j] for j in (2, 3, 5, 6)):
        return "occluded_by_known_occupied_in_all_sampled_in_range_rays"
    if flags[2] and not any(flags[j] for j in (3, 4, 5, 6)):
        return "in_view_without_finite_return"
    if flags[3] and not any(flags[j] for j in (2, 4, 5, 6)):
        return "self_occluded"
    return "mixed_optical_evidence_or_no_valid_mapper_segment"


def audit(root, out, scene, seed, table):
    from unified_margin import UnifiedMargin

    target = out / "exploration" / (scene + "_" + str(seed))
    result = read(target / "result.json")
    tag = "c616f2clutter1" if scene == "height_clutter" else "c616f2empty1"
    meta = read(out / tag / "validation.json")
    rt = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
    urdf = rt / "src/arm_description/urdf"
    optics = DepthOracle(
        urdf / "Arm.urdf",
        urdf / "Arm_with_self_filter_collision.urdf",
        meta["world"],
        8,
    )
    g2 = UnifiedMargin.load(
        table,
        urdf / "Arm_with_self_filter_collision.urdf",
        optics.robot.joints,
        hard_floor_m=0.005,
    )
    if digest(Path(table).read_bytes()) != result["g1_sha256"]:
        raise ValueError("Different G1 calibration after search")
    floor = read(rt / "tracking_envelope.json")["links"]
    cert = Certificates(
        optics, g2, {k: v["tracking_inflation_m"] for k, v in floor.items()}
    )
    with np.load(target / "trajectory.npz") as f:
        state = f["map"]
        goal = read(target / "goal_branches.json")["q"]
        poses = np.unique(
            np.concatenate((np.asarray(goal), f["candidate_q"], f["q"])), axis=0
        )
    with np.load(out / tag / "cells.npz") as f:
        remaining = np.flatnonzero((state == 0) & f["roi"])
    np.save(target / "diagnostic_poses.npy", poses)
    lookup = np.full(len(state), -1, np.int32)
    lookup[remaining] = np.arange(len(remaining))
    counts = np.zeros((len(remaining), 7), int)
    witness = np.full((len(remaining), 7, 2), -1, int)
    visibility = np.zeros((len(remaining), 3), int)
    first_visible = {}
    kernel = native()
    zero = cert.margins((0.0,) * 7)
    for start in range(0, len(poses), 128):
        qs = poses[start : start + 128]
        bs, hs = optics.frames(qs)
        for j, (q, body, heads) in enumerate(zip(qs, bs, hs)):
            issue = cert.check(q, body, state, zero)
            group = 2 if issue is None else 0 if issue["reason"] == "unknown" else 1
            flags = np.zeros(len(remaining), np.uint8)
            ex = np.full((len(remaining), 7), -1, np.int32)
            im = np.zeros(len(remaining), bool)
            for sid, head in enumerate(heads):
                rays = optics.rays(body, head)
                dep, obj, hit = rays
                kernel(
                    head[:3].copy(),
                    optics.pixels,
                    len(dep),
                    dep,
                    hit,
                    optics.near,
                    optics.far,
                    replay.LO,
                    optics.dims,
                    replay.RES,
                    state,
                    lookup,
                    sid,
                    flags,
                    ex,
                )
                sample, px, ob = optics.map_rays(head, rays)
                fresh = (sample[remaining] > 0) & ~im
                for n in np.flatnonzero(fresh & (visibility[:, group] == 0)):
                    first_visible.setdefault(
                        (n, group),
                        dict(
                            pose=start + j,
                            head=sid,
                            pixel=optics.uv[px[remaining[n]]].tolist(),
                            surface=optics.names[ob[remaining[n]]],
                            certificate=issue,
                        ),
                    )
                im |= sample[remaining] > 0
            bits = (flags[:, None] & (1 << np.arange(7))) != 0
            take = (counts == 0) & bits
            witness[:, :, 0][take] = start + j
            witness[:, :, 1][take] = ex[take]
            counts += bits
            visibility[:, group] += im
    rows = []
    for i, flat in enumerate(remaining):
        flags = counts[i] > 0
        reasons = category(flags, *visibility[i])
        row = dict(
            flat=int(flat),
            index=",".join(str(int(k)) for k in np.unravel_index(flat, replay.SHAPE)),
            center_m=",".join("%.3f" % v for v in replay.COORDS[flat]),
            category=reasons,
            seen_from_unknown_rejected=int(visibility[i, 0]),
            seen_from_other_rejected=int(visibility[i, 1]),
            seen_from_certified=int(visibility[i, 2]),
        )
        row.update({k: int(v) for k, v in zip(FLAGS, counts[i])})
        rows.append(row)
    csv_file(target / "remaining_corridor_cells.csv", rows)
    np.savez_compressed(
        target / "remaining_optical_witnesses.npz",
        flat=remaining,
        per_flag_pose_count=counts,
        witness_pose_and_head_pixel=witness,
    )
    write(
        target / "observable_rejected_witnesses.json",
        [
            dict(
                flat=int(remaining[n]), group=("unknown", "other", "certified")[g], **v
            )
            for (n, g), v in first_visible.items()
        ],
    )
    from collections import Counter

    summary = dict(
        unknown_roi_cells=len(rows),
        finite_joint_poses=len(poses),
        categories=dict(Counter(r["category"] for r in rows)),
        all_generated_candidate_poses_and_path_samples_included=True,
        field_of_view="Intersection with a physical stride-8 ray inside the near/far optical-depth range. No finite background never creates FREE evidence.",
        proven_scope="Only the finite tested poses and static map. Multiple causes and unlocated paths remain explicit.",
    )
    write(target / "remaining_summary.json", summary)
    print(scene, seed, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    root = args.workspace.resolve()
    audit(root, root / STUDY / "612_round7/g4", args.scene, args.seed, args.calibration)
