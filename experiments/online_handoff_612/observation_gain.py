"""Case014 task-region observations on a fixed voxel grid and real wall-clock bins."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from audit_mount_envelope import open_bag, replay
from compute_fixed_mount_mask import RobotGeometry, distance, radius
from unknown_distance_tracking import (
    PRIOR_TOPIC,
    RAY_TOPIC,
    LIFETIME,
    endpoint_transform,
)


SWITCH = "CARE_TASK_REGION_OBSERVATION_AUDIT"
STUDY = Path("outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
INF = np.iinfo(np.int64).max
WALL_ROS = re.compile(rb"\[(\d{10}\.\d+),\s*(\d+\.\d+)\]:")


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_arrays(path, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".writing")
    with temp.open("wb") as f:
        np.savez_compressed(f, **fields)
    temp.replace(path)


def capsule(points, a, b, r):
    axis = b - a
    fraction = np.clip(((points - a) @ axis) / np.dot(axis, axis), 0.0, 1.0)
    return np.linalg.norm(points - (a + fraction[:, None] * axis), axis=1) <= r + 1e-12


def fixed_roi(workspace, out):
    pool = (
        workspace
        / "outputs/phase_e_goal_sampling/phase_e_obstacle_goal_pool_30.json.gz"
    )
    cases = json.loads(gzip.decompress(pool.read_bytes()))
    case = next(v for v in cases["cases"] if v["case_id"] == "phase_e_goal_014")
    prefix = (
        workspace
        / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime/src/arm_description/urdf"
    )
    model = RobotGeometry(prefix / "Arm_with_self_filter_collision.urdf")
    q0, q1 = np.array(case["initial_q"]), np.array(case["terminal_best_q"])
    wrist, offset, ee_sha = endpoint_transform(model)
    a = (model.poses([wrist], q0)[wrist][0] @ offset)[:3, 3]
    b = np.array(case["goal_position"])
    halfdiag = math.sqrt(3) * replay.RES / 2
    corridor_radius = 2 * replay.RES
    corridor = capsule(replay.COORDS, a, b, corridor_radius + halfdiag)
    moving = [p for p in model.primitives if p["link"] not in model.fixed_links]
    # A point speed with respect to a revolute joint is bounded by the
    # total downstream chain length to the farthest point of this primitive.
    reach = 0.0
    for p in moving:
        link = p["link"]
        bound = radius(p) + np.linalg.norm(p["origin"][:3, 3])
        while link != model.root:
            j = model.parents[link]
            bound += np.linalg.norm(j.origin.xyz) if j.origin else 0.0
            if j.type not in ("fixed", "revolute", "continuous"):
                raise ValueError(
                    "Prismatic motion requires a different workspace bound"
                )
            link = j.parent
        reach = max(reach, bound)
    travel_bound = reach * np.abs(q1 - q0).sum()
    intervals = max(1, math.ceil(travel_bound / replay.RES))
    sampling_pad = travel_bound / (2 * intervals)
    pad = halfdiag + sampling_pad
    poses = model.poses({p["link"] for p in moving}, np.linspace(q0, q1, intervals + 1))
    body = np.zeros(replay.N, dtype=bool)
    for p in moving:
        transforms = poses[p["link"]] @ p["origin"]
        neighbors = replay.TREE.query_ball_point(
            transforms[:, :3, 3], radius(p) + pad + 1e-9
        )
        for tf, ids in zip(transforms, neighbors):
            ids = np.asarray(ids, dtype=int)
            local = (replay.COORDS[ids] - tf[:3, 3]) @ tf[:3, :3]
            body[ids[distance(p, local) <= pad + 1e-9]] = True
    roi = corridor | body
    save_arrays(
        out / "task_roi.npz",
        coordinates=replay.COORDS,
        roi=roi,
        body=body,
        corridor=corridor,
        shape=replay.SHAPE,
        origin=replay.LO,
        resolution=replay.RES,
    )
    meta = dict(
        case=case["case_id"],
        case_file=str(pool),
        case_sha256=sha(pool.read_bytes()),
        collision_urdf_sha256=model.sha,
        ee_urdf_sha256=ee_sha,
        frame="base_link",
        initial_q=q0.tolist(),
        terminal_design_ik_q=q1.tolist(),
        ee_start=a.tolist(),
        goal_xyz=b.tolist(),
        corridor_radius_m=corridor_radius,
        half_cell_diagonal_m=halfdiag,
        reference_joint_intervals=intervals,
        maximum_nominal_point_shift_to_nearest_sample_m=sampling_pad,
        grid_cells=replay.N,
        corridor_cells=int(corridor.sum()),
        nominal_body_workspace_cells=int(body.sum()),
        union_cells=int(roi.sum()),
        flat_index="(ix*ny+iy)*nz+iz; center=origin+resolution*index",
        roi_sha256=sha(roi.tobytes()),
        definition="Union of a two-cell-radius straight EE-start-to-goal tube and the collision solids of moving links along fixed, linear case-design joint interpolation. Cell centers are expanded by the voxel half diagonal; body solids also receive a bounded between-sample displacement. This reference is fixed before scoring the runs and is not an executable trajectory.",
    )
    write(out / "task_roi.json", meta)
    return meta


def bin_clock(archive, trace, win):
    lo, hi = win["start_monotonic_s"], win["end_monotonic_s"]
    r0, r1 = win["start_ros_s"], win["end_ros_s"]
    wall = [(0.0, r0), (hi - lo, r1)]
    wall += [
        (r["monotonic_s"] - lo, r["ros_s"])
        for r in trace
        if lo <= r["monotonic_s"] <= hi and r0 <= r["ros_s"] <= r1
    ]
    primary = np.array(sorted(wall))
    scale = (hi - lo) / (win["end_wall_unix_s"] - win["start_wall_unix_s"])
    for a, b in WALL_ROS.findall(archive.read("logs/controlled.log")):
        t = (float(a) - win["start_wall_unix_s"]) * scale
        ros = float(b)
        if (
            0 < t < hi - lo
            and r0 <= ros <= r1
            and abs(np.interp(t, primary[:, 0], primary[:, 1]) - ros) < 0.15
        ):
            wall.append((t, ros))
    pairs = np.array(sorted(wall))
    x, idx = np.unique(pairs[:, 0], return_index=True)
    y = np.maximum.accumulate(pairs[idx, 1])
    wall_edges = np.r_[np.arange(0.0, hi - lo - 1e-5, 10.0), hi - lo]
    ros_edges = np.rint(np.interp(wall_edges, x, y) * 1e9).astype(np.int64)
    ros_edges[0], ros_edges[-1] = win["start_ros_ns"], win["end_ros_ns"]
    i = np.clip(np.searchsorted(x, wall_edges[1:-1]), 1, len(x) - 1)
    if np.any(np.diff(ros_edges) <= 0):
        raise ValueError("Wall bins do not map monotonically onto ROS time")
    return (
        wall_edges,
        ros_edges,
        dict(
            anchor_count=len(x),
            edge_wall_bracket_s=(x[i] - x[i - 1]).tolist(),
            edge_ros_bracket_s=(y[i] - y[i - 1]).tolist(),
            edge_ros_before_ns=np.rint(y[i - 1] * 1e9).astype(np.int64).tolist(),
            edge_ros_after_ns=np.rint(y[i] * 1e9).astype(np.int64).tolist(),
        ),
    )


def map_hits(rays):
    hit = rays[rays["hit"] != 0]
    end = np.stack([hit[k] for k in "xyz"], axis=1).astype(float)
    origin = np.stack([hit["origin_" + k] for k in "xyz"], axis=1).astype(float)
    length = np.linalg.norm(end - origin, axis=1)
    good = (
        np.isfinite(length)
        & (length >= 0.05)
        & (length <= 1.5)
        & (hit["sensor_id"] >= 0)
        & (hit["sensor_id"] < 8)
    )
    return replay.indices(end[good])


def gain_bins(first_free, first_hit, initial, roi, edges):
    known = np.minimum(first_free, first_hit)
    fresh = roi & ~initial & (known > edges[0])
    result = []
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        changed = fresh & (known > a) & (known <= b)
        first_hit_mask = changed & (first_hit <= first_free)
        result.append(
            dict(
                bin=i + 1,
                known_new=int(changed.sum()),
                first_occupied=int(first_hit_mask.sum()),
                first_free=int((changed & ~first_hit_mask).sum()),
            )
        )
    return result


def bound_bin_clock_gains(first_free, first_hit, initial, roi, edges, clock):
    early = np.r_[edges[0], clock["edge_ros_before_ns"], edges[-1]]
    late = np.r_[edges[0], clock["edge_ros_after_ns"], edges[-1]]
    if np.any(early > edges) or np.any(late < edges):
        raise ValueError("Interpolated clock boundary outside bracketing map times")
    known = np.minimum(first_free, first_hit)
    fresh = roi & ~initial & (known > edges[0])
    return [
        (
            int(np.sum(fresh & (known > b) & (known <= c))),
            int(np.sum(fresh & (known > a) & (known <= d))),
        )
        for a, b, c, d in zip(early, late, early[1:], late[1:])
    ]


def scene_paths(workspace, tag, evaluation=None):
    study = workspace / STUDY
    if evaluation is not None:
        case = evaluation / "window_inputs" / tag
        return (case, case / "baseline/fixed/runtime",
                evaluation / "repeated_body" / (tag + "_first_free.npz"),
                read(evaluation / "c0" / (tag + ".json")))
    archives = [study / "612_round3", study / "612_round2"]
    round_dir = next(p for p in archives if (p / "window_inputs" / tag).is_dir())
    case = round_dir / "window_inputs" / tag
    run = case / "baseline/fixed/runtime"
    c0 = read(study / "612_round3/c0" / (tag + ".json"))
    first = next(
        p / (tag + "_first_free.npz")
        for p in [
            round_dir / "repeated_body",
            study / "612/repeated_body",
            study / "612/baseline_audit",
        ]
        if (p / (tag + "_first_free.npz")).is_file()
    )
    return case, run, first, c0


def score_window(workspace, out, tag, evaluation=None):
    case, runtime, ft_path, c0 = scene_paths(workspace, tag, evaluation)
    rec = read(case / "baseline/runs" / (tag + ".json"))
    win = rec["result"]["benchmark_window"]
    archive = next(runtime.glob("*RESULT*.zip"))
    with (runtime / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")).open() as f:
        trace = list(map(json.loads, f))
    if (
        rec["status"] != "COMPLETE"
        or not win["valid"]
        or c0["archive_sha256"] != rec["result"]["archive_sha256"]
    ):
        raise ValueError(f"{tag}: no matching armed archive")
    reference = c0["unknown_distance"]["source"]
    if reference["longest_possible_free_age_s"] >= LIFETIME:
        raise ValueError(
            "This window needs explicit expiration and reobservation accounting"
        )
    if sha(ft_path.read_bytes()) != reference["first_free_ledger_sha256"]:
        raise ValueError("Source-authenticated free ledger hash changed")
    meta = read(out / "task_roi.json")
    with np.load(out / "task_roi.npz") as arrays:
        roi = arrays["roi"]
    with np.load(ft_path) as arrays:
        if not np.array_equal(replay.COORDS, arrays["coordinates"]):
            raise ValueError("Free ledger and ROI use different grids")
        seconds = arrays["first_free"]
        first_free = np.full(replay.N, INF, np.int64)
        finite = np.isfinite(seconds)
        first_free[finite] = np.rint(seconds[finite] * 1e9).astype(np.int64)
    first_hit = np.full(replay.N, INF, np.int64)
    initial = None
    packets = 0
    inside = 0
    with ZipFile(archive) as archive_file:
        wall_edges, ros_edges, clock = bin_clock(archive_file, trace, win)
        with archive_file.open("run/ee_target_pose.csv") as source:
            target = next(
                csv.DictReader(
                    line.decode()
                    for line in source
                    if line[:1].isdigit() or line.startswith(b"%time")
                )
            )
        actual_goal = np.array(
            [float(target["field.pose.position." + k]) for k in "xyz"]
        )
        if not np.allclose(actual_goal, meta["goal_xyz"], rtol=0, atol=1e-10):
            raise ValueError(f"{tag}: case pose differs from fixed ROI")
        bagdata = archive_file.read("run/geometry_observations.bag")
    if sha(bagdata) != c0["bag_sha256"]:
        raise ValueError("Bag differs from C0 source authentication")
    with open_bag(bagdata) as bag:
        for topic, msg, receipt in bag.read_messages(topics=[PRIOR_TOPIC, RAY_TOPIC]):
            data = replay.array(msg)
            stamp = max(msg.header.stamp.to_nsec(), receipt.to_nsec())
            if topic == PRIOR_TOPIC:
                if initial is not None or stamp > ros_edges[0]:
                    raise ValueError("Need an initial full-grid map before the task")
                ids = replay.indices(np.stack([data[k] for k in "xyz"], axis=1))
                if len(np.unique(ids)) != replay.N or len(ids) != replay.N:
                    raise ValueError("Incomplete initial snapshot")
                initial = np.zeros(replay.N, bool)
                initial[ids] = (
                    (data["confidence"] > 0.5)
                    | (data["current_visibility"] > 0.5)
                    | (data["occupancy"] > 0.5)
                )
                continue
            packets += 1
            inside += bool(ros_edges[0] <= receipt.to_nsec() <= ros_edges[-1])
            ids = map_hits(data)
            first_hit[ids] = np.minimum(first_hit[ids], stamp)
    if (
        initial is None
        or packets != reference["input_packets"]
        or inside != reference["source_verified_task_packets"]
    ):
        raise ValueError("Unmatched task ToF input or initial snapshot")
    if int((first_hit < INF).sum()) != reference["hit_cells"]:
        raise ValueError(
            "Whole-grid hit reconstruction disagrees with the independently verified C0 replay"
        )
    first_known = np.minimum(first_free, first_hit)
    start_mask = initial | (first_known <= ros_edges[0])
    bins = gain_bins(first_free, first_hit, initial, roi, ros_edges)
    bounds = bound_bin_clock_gains(
        first_free, first_hit, initial, roi, ros_edges, clock
    )
    for i, row in enumerate(bins):
        row.update(
            clock_bracket_min=bounds[i][0],
            clock_bracket_max=bounds[i][1],
            wall_start_s=wall_edges[i],
            wall_end_s=wall_edges[i + 1],
            ros_start_ns=int(ros_edges[i]),
            ros_end_ns=int(ros_edges[i + 1]),
        )
    save_arrays(
        out / "voxel_ledger" / (tag + ".npz"),
        first_tof_free_ros_ns=first_free,
        first_tof_hit_ros_ns=first_hit,
        first_tof_known_ros_ns=first_known,
        initial_map_known=initial,
        known_at_window_start=start_mask,
        boundary_ros_ns=ros_edges,
        boundary_wall_s=wall_edges,
    )
    metrics = dict(
        tag=tag,
        scene=c0["scene"],
        bins=bins,
        roi_sha256=meta["roi_sha256"],
        archive_sha256=rec["result"]["archive_sha256"],
        bag_sha256=c0["bag_sha256"],
        first_free_sha256=reference["first_free_ledger_sha256"],
        map_source="source-authenticated valid ToF rays and initial full-grid map",
        online_full_grid_during_motion=False,
        source_verified_task_packets=inside,
        packets=packets,
        availability="max(fused header, bag receipt)",
        free_lifetime_ros_s=LIFETIME,
        longest_possible_free_age_ros_s=reference["longest_possible_free_age_s"],
        clock=clock,
        prior_roi_cells=int((roi & initial).sum()),
        at_window_start_known_roi_cells=int((roi & start_mask).sum()),
        new_roi_cells=sum(b["known_new"] for b in bins),
        full_grid_new_cells=int((~start_mask & (first_known <= ros_edges[-1])).sum()),
    )
    write(out / "o4_windows" / (tag + ".json"), metrics)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--freeze-roi", action="store_true")
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    if os.environ.get(SWITCH) != "true":
        parser.error("Enable " + SWITCH + "=true for offline observation accounting")
    if args.freeze_roi:
        print(fixed_roi(args.workspace, args.output), flush=True)
    for tag in args.tags:
        print(
            tag,
            score_window(args.workspace, args.output, tag)["new_roi_cells"],
            flush=True,
        )
