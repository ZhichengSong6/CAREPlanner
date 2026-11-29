#!/usr/bin/env python3
"""Validate case014 geometry-only observation prediction against native map snapshots."""

import argparse
from bisect import bisect_right
from collections import Counter
import csv
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from audit_initial_prior import cell_mask, geometric_memberships
from audit_mount_envelope import open_bag, replay
from compute_fixed_mount_mask import RobotGeometry
from monitor_grid_replay import GRID, states_from_grid
from oracle_ray_model import DepthOracle, FRAMES, digest

STUDY = Path("outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
JOINTS = "/care_arm/joint_states"
PRIOR = "/care_planner/confidence_map/initial_snapshot"
VALID = "/care_planner/perception/valid_interval_tof_rays"
PROVENANCE = "/care_planner/perception/tof_ray_observations/source_provenance"
INF = np.iinfo(np.int64).max
# Frozen before reading any validation error. Two independent clutter executions
# and one empty execution with native dense map and all eight source heads.
WINDOWS = ("c616f2clutter1", "c616f2empty1", "c616f2clutter2")


def read(path):
    return json.loads(path.read_bytes())


def write(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def csv_file(path, rows):
    if rows:
        with path.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def metrics(pred, native, domain):
    p = pred[domain] != 0
    a = native[domain] != 0
    n = len(a)
    fp = int(np.sum(p & ~a))
    fn = int(np.sum(a & ~p))
    return dict(
        n=n,
        true_known=int(np.sum(p & a)),
        true_unknown=int(np.sum(~p & ~a)),
        false_known=fp,
        missed_known=fn,
        agreement=(n - fp - fn) / n if n else None,
    )


def native_parameters(lines):
    expected = {
        "confidence_map/ray_free_start_range": 0.0,
        "confidence_map/ray_endpoint_guard_distance": 0.025,
        "confidence_map/ray_step": 0.025,
        "confidence_map/ray_min_valid_range": 0.05,
        "confidence_map/ray_max_valid_range": 1.5,
        "confidence_map/resolution": 0.05,
        "ray_pixel_stride": 8,
        "ray_horizontal_fov_deg": 55.0,
        "ray_vertical_fov_deg": 72.0,
        "ray_max_forward_depth": 0.75,
    }
    out = {}
    for key, goal in expected.items():
        prefix = (
            "/confidence_map_node/"
            if key.startswith("confidence_map")
            else "/tof_fusion_self_filter/"
        )
        matches = re.findall(
            r"^ \* " + re.escape(prefix + key) + r": ([\d.]+)\s*$", lines, re.M
        )
        if not matches or any(float(x) != goal for x in matches):
            raise ValueError("Missing or different deployed parameter: " + key)
        out[key] = float(matches[0])
    if (
        " * /confidence_map_node/confidence_map/ray_persistent_occupied: True"
        not in lines
    ):
        raise ValueError("This replay requires persistent occupied endpoints")
    return out


def case_source(workspace, tag):
    root = workspace / ".runtime_tmp" / tag
    runtime = root / "baseline/fixed/runtime"
    run = read(root / "baseline/runs" / (tag + ".json"))
    win = run["result"]["benchmark_window"]
    if run["case"] != "014" or not win["valid"]:
        raise ValueError("Expected a valid case014 window")
    scene = run["actual_environment"]["CARE_STATIC_SCENE_ID"]
    with (runtime / "outputs/cdf_model_ab" / (tag + "_scene.jsonl")).open() as f:
        rec = json.loads(next(f))
    if rec["configuration"] != scene or scene not in ("baseline", "height_clutter"):
        raise ValueError("World identity mismatch")
    world = Path(rec["world"])
    if digest(world.read_bytes()) != rec["world_sha256"]:
        raise ValueError("Actual world SHA mismatch")
    arc = next(runtime.glob("*RESULT*.zip"))
    if digest(arc.read_bytes()) != run["result"]["archive_sha256"]:
        raise ValueError("Archive identity mismatch")
    with ZipFile(arc) as z:
        bag = z.read("run/geometry_observations.bag")
        native_summaries = []
        for line in z.read("run/e3_summary.csv").decode().splitlines()[1:]:
            stamp, payload = line.split(",", 1)
            native_summaries.append(
                (int(stamp), int(re.search(r"\bray_packet_count=(\d+)", payload)[1]))
            )
        params = native_parameters(
            z.read("logs/controlled.log").decode(errors="replace")
        )
    trace = next(
        runtime.glob("logs/c5_5_vbc_gcdf_regime/*/run/valid_interval_rays.jsonl")
    )
    # Only packet identity and delivery status are used, never ray endpoints,
    # hit flags, ray counts or the consumed voxel evidence for prediction.
    accepted = {}
    emitted = []
    for row in map(json.loads, trace.read_text().splitlines()):
        if row["status"] == "published":
            emitted.append((int(row["input_stamp_ns"]), row["output_sha256"]))
            accepted[(int(row["input_stamp_ns"]), row["output_sha256"])] = row[
                "input_sha256"
            ]
    info = dict(
        tag=tag,
        scene=scene,
        world=str(world),
        world_sha256=rec["world_sha256"],
        archive=str(arc),
        archive_sha256=run["result"]["archive_sha256"],
        bag_sha256=digest(bag),
        adapter_trace_sha256=digest(trace.read_bytes()),
        parameters=params,
        snapshot_window_ros_ns=[win["start_ros_ns"], win["end_ros_ns"]],
    )
    info["known_ground_enabled"] = run["actual_environment"][
        "CARE_KNOWN_GROUND_ENABLED"
    ]
    if info["known_ground_enabled"] != "false":
        raise ValueError("Unexpected analytic-ground prior")
    model_dir = runtime / "src/arm_description/urdf"
    models = [
        model_dir / k for k in ("Arm.urdf", "Arm_with_self_filter_collision.urdf")
    ]
    info["robot_sha256"], info["collision_sha256"] = [
        digest(p.read_bytes()) for p in models
    ]
    return (
        info,
        bag,
        (accepted, emitted, native_summaries),
        models,
        read(root / "protocol.json")["windows"][0]["initial_link_clearance_m"],
    )


def source_inputs(bagdata, lo, hi, receipts, names):
    accepted, emitted, _ = receipts
    recorded = Counter()
    sources = {}
    packets = []
    measured = []
    prior = None
    with open_bag(bagdata) as bag:
        for topic, msg, arrival in bag.read_messages(
            topics=[JOINTS, PRIOR, VALID, PROVENANCE]
        ):
            if topic == JOINTS:
                measured.append(
                    (
                        msg.header.stamp.to_nsec(),
                        [msg.position[msg.name.index(n)] for n in names],
                    )
                )
            elif topic == PRIOR:
                if prior is not None:
                    raise ValueError("Duplicate original prior")
                prior = cell_mask(replay.array(msg))
            elif topic == PROVENANCE:
                payload = json.loads(msg.data)
                key = (
                    int(payload["fused_stamp_sec"]) * 10**9
                    + int(payload["fused_stamp_nsec"]),
                    payload["ray_data_sha256"],
                )
                old = sources.setdefault(key, payload["sources"])
                if old != payload["sources"]:
                    raise ValueError(
                        "Duplicate raw identity with different acquisition poses"
                    )
            else:
                stamp = msg.header.stamp.to_nsec()
                seen = max(stamp, arrival.to_nsec())
                if stamp <= hi:
                    key = (stamp, digest(msg.data))
                    recorded[key] += 1
                    packets.append((seen, stamp, accepted[key]))
    if recorded != Counter(k for k in emitted if k[0] <= hi):
        raise ValueError(
            "The original adapter and retained packet-identity multisets differ before the endpoint"
        )
    if prior is None or not packets:
        raise ValueError("Missing prior or sensor packet schedule")
    keys = {}
    fused = []
    for seen, stamp, identity in sorted(packets):
        heads = sources[(stamp, identity)]
        row = []
        for head in heads:
            sid = int(head["sensor_id"])
            src = int(head["source_stamp_sec"]) * 10**9 + int(head["source_stamp_nsec"])
            tf = int(head["tf_request_stamp_sec"]) * 10**9 + int(
                head["tf_request_stamp_nsec"]
            )
            if head["source_frame"] != FRAMES[sid] or tf != src or src > stamp:
                raise ValueError("Unregistered pose/source time")
            key = (sid, src)
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(
                np.asarray(head["tf_quaternion_base_xyzw"], float)
            ).as_matrix()
            T[:3, 3] = head["tf_translation_base"]
            if key in keys and not np.array_equal(keys[key], T):
                raise ValueError(
                    "Inconsistent sensor transform at identical source stamp"
                )
            keys[key] = T
            row.append(key)
        fused.append((seen, stamp, row))
    tm = np.asarray([r[0] for r in measured], np.int64)
    q = np.asarray([r[1] for r in measured])
    if np.any(np.diff(tm) < 0):
        raise ValueError("Out-of-order joint state")
    return tm, q, prior, keys, fused


def predict(model, tm, q, poses, packets, prior):
    ordered = sorted(poses)
    ts = np.asarray([x[1] for x in ordered], np.int64)
    if ts.min() < tm.min() or ts.max() > tm.max():
        raise ValueError(
            "A physical camera timestamp has no bracketing joint measurements"
        )
    qs = np.column_stack([np.interp(ts, tm, q[:, j]) for j in range(q.shape[1])])
    first = np.full(replay.N, INF, np.int64)
    first_occ = np.full_like(first, INF)
    first[prior] = 0
    witnesses = np.full((replay.N, 4), -1, np.int64)
    consumed = set()
    clouds = {}
    max_fk_distance = 0.0
    max_fk_angle = 0.0
    for i in range(0, len(ordered), 128):
        chunk = ordered[i : i + 128]
        bodies, heads = model.frames(qs[i : i + len(chunk)])
        for j, key in enumerate(chunk):
            T = poses[key]
            fk = heads[j, key[0]]
            max_fk_distance = max(
                max_fk_distance, float(np.linalg.norm(fk[:3, 3] - T[:3, 3]))
            )
            max_fk_angle = max(
                max_fk_angle,
                float(Rotation.from_matrix(fk[:3, :3].T @ T[:3, :3]).magnitude()),
            )
            state, pixel, obj = model.render(bodies[j], fk)
            cells = np.flatnonzero(state)
            clouds[key] = (cells, state[cells], pixel[cells], obj[cells])
    support = []
    for seen, stamp, keys in packets:
        support.append((stamp, np.unique(np.concatenate([clouds[k][0] for k in keys]))))
        for key in keys:
            if key in consumed:
                continue
            consumed.add(key)
            cells, st, px, ob = clouds[key]
            new = first[cells] == INF
            newly = cells[new]
            first[newly] = seen
            witnesses[newly, 0] = key[0]
            witnesses[newly, 1] = key[1]
            witnesses[newly, 2] = px[new]
            witnesses[newly, 3] = ob[new]
            occupied = cells[st == 2]
            first_occ[occupied] = np.minimum(seen, first_occ[occupied])
    return (
        first,
        first_occ,
        witnesses,
        support,
        dict(
            source_head_frames=len(ordered),
            fused_deliveries=len(packets),
            source_frames_repeated_in_fusion=sum(len(p[2]) for p in packets)
            - len(ordered),
            used_measured_joint_frames=len(q),
            max_optical_FK_vs_source_origin_m=max_fk_distance,
            max_optical_FK_vs_source_orientation_rad=max_fk_angle,
        ),
    )


def receipt_bounds(packets, native_summaries, prior, hi):
    """Support required by any history compatible with the mapper's packet counters.

    By the E3 subscriber receive time, the mapper processed c packets among
    at most k emitted input identities. A cell supported by more than k-c
    distinct packets must have appeared in at least one processed packet.
    """
    packets = sorted(packets, key=lambda row: row[0])
    counts = np.zeros(len(prior), np.int32)
    possible = np.where(prior, 0, INF).astype(np.int64)
    guaranteed = possible.copy()
    cursor = 0
    for stamp, cells in packets:
        possible[cells] = np.minimum(possible[cells], stamp)
    for stamp, number in native_summaries:
        if stamp > hi:
            break
        while cursor < len(packets) and packets[cursor][0] <= stamp:
            counts[packets[cursor][1]] += 1
            cursor += 1
        if number > cursor:
            raise ValueError(
                "Native receipt count exceeds all eligible source identities"
            )
        proved = (counts > cursor - number) & (guaranteed == INF)
        guaranteed[proved] = stamp
    return possible, guaranteed


def compare(bagdata, first, first_occ, prior, roi, lo, hi, possible, guaranteed):
    snapshots = []
    packed_native = []
    ever_fp = np.zeros(replay.N, bool)
    ever_fn = np.zeros_like(ever_fp)
    first_native = np.full(replay.N, INF, np.int64)
    fp_count = np.zeros(replay.N, int)
    fn_count = np.zeros(replay.N, int)
    fp_time = np.full(replay.N, INF, np.int64)
    fn_time = fp_time.copy()
    last_native = None
    first_states = None
    with open_bag(bagdata) as bag:
        for _, msg, _ in bag.read_messages(topics=[GRID]):
            t = msg.header.stamp.to_nsec()
            if not lo <= t <= hi:
                continue
            state = states_from_grid(msg)
            if first_states is None:
                first_states = state.copy()
            if last_native is not None and np.any((last_native > 0) & (state == 0)):
                raise ValueError(
                    "Native map lost known cells; timestamp-only ledger not applicable"
                )
            native = state > 0
            packed_native.append(np.packbits(native))
            first_native[native & (first_native == INF)] = t
            pred = first <= t
            false_pos = pred & ~native
            false_neg = native & ~pred
            fp_count += false_pos
            fn_count += false_neg
            fp_time[false_pos] = np.minimum(t, fp_time[false_pos])
            fn_time[false_neg] = np.minimum(t, fn_time[false_neg])
            ever_fp |= false_pos
            ever_fn |= false_neg
            snapshots.append(
                dict(
                    stamp_ns=t,
                    native_seq=msg.header.seq,
                    unsupported_native_known=int(np.sum(native & (possible > t))),
                    required_known_missing_from_native=int(
                        np.sum(~native & (guaranteed <= t))
                    ),
                    receipt_timing_ambiguous=int(
                        np.sum((possible <= t) & (guaranteed > t))
                    ),
                    native_known=int(np.sum(native)),
                    predicted_known=int(np.sum(pred)),
                    false_known=int(false_pos.sum()),
                    missed_known=int(false_neg.sum()),
                    roi_false_known=int(np.sum(false_pos & roi)),
                    roi_missed_known=int(np.sum(false_neg & roi)),
                    free_occupied_conflict=int(
                        np.sum(pred & native & ((state == 2) != (first_occ <= t)))
                    ),
                )
            )
            last_native = state
    if not snapshots:
        raise ValueError("No actual full map snapshots inside task")
    return (
        snapshots,
        last_native,
        first_states,
        first_native,
        fp_count,
        fn_count,
        fp_time,
        fn_time,
        packed_native,
    )


def validate(workspace, out, tag):
    info, data, accepted, robots, clearance = case_source(workspace, tag)
    lo, hi = info["snapshot_window_ros_ns"]
    model = DepthOracle(
        *robots, Path(info["world"]), int(info["parameters"]["ray_pixel_stride"])
    )
    tm, q, actual_prior, poses, packets = source_inputs(
        data, lo, hi, accepted, model.robot.joints
    )
    history = bisect_right(tm, lo) - 1
    collision = RobotGeometry(robots[1])
    _, prior, _ = geometric_memberships(collision, q[history], clearance)
    mask_file = workspace / STUDY / "612_round2/fixed_mount_voxels.json"
    frozen = read(mask_file)
    mount = collision.fixed_voxels(replay.LO, replay.RES, 0.01, replay.SHAPE)
    mask_ids = np.zeros(replay.N, bool)
    for v in mount:
        mask_ids[np.ravel_multi_index(v, replay.SHAPE)] = True
    if (
        set(mount) != {tuple(v["index"]) for v in frozen["voxels"]}
        or len(mount) != 22
        or prior.sum() != 291
        or np.any(prior != actual_prior[0])
        or actual_prior[1].any()
        or frozen["urdf_sha256"] != collision.sha
    ):
        raise ValueError("Initial prior or fixed mount differs cell by cell")
    roi_root = workspace / STUDY / "612_round4/d1"
    with np.load(roi_root / "task_roi.npz") as f:
        roi = f["roi"]
    roi_meta = read(roi_root / "task_roi.json")
    if (
        digest(roi.tobytes()) != roi_meta["roi_sha256"]
        or roi_meta["collision_urdf_sha256"] != collision.sha
    ):
        raise ValueError("Frozen task region mismatch")
    first, first_occ, witness, support, diagnostics = predict(
        model, tm, q, poses, packets, prior
    )
    possible, guaranteed = receipt_bounds(support, accepted[2], prior, hi)
    snaps, native, start_state, first_native, nfp, nfn, tfp, tfn, native_frames = (
        compare(data, first, first_occ, prior, roi, lo, hi, possible, guaranteed)
    )
    t = snaps[-1]["stamp_ns"]
    pred = (first <= t).astype(np.uint8)
    pred[first_occ <= t] = 2
    changed = ((pred > 0) | (native > 0)) & ~prior
    domains = dict(
        all_cells=np.ones(replay.N, bool),
        new_known_union=changed,
        task_roi=roi,
        task_roi_new_known_union=roi & changed,
        fixed_mount=mask_ids,
    )
    checkpoints = {k: metrics(pred, native, v) for k, v in domains.items()}
    errs = [s["false_known"] + s["missed_known"] for s in snaps]
    worst = snaps[int(np.argmax(errs))]
    directory = out / tag
    directory.mkdir(parents=True, exist_ok=True)
    csv_file(directory / "snapshots.csv", snaps)
    np.savez_compressed(
        directory / "causal_inputs.npz",
        source_header=np.asarray([x[0] for x in support], np.int64),
        offsets=np.cumsum([0] + [len(x[1]) for x in support]),
        predicted_cells=np.concatenate([x[1] for x in support]).astype(np.int32),
        native_counter=np.array(accepted[2], np.int64),
        native_snapshots=np.stack(native_frames),
    )
    rows = []
    for idx in np.flatnonzero(nfp + nfn):
        a, b, c = np.unravel_index(idx, replay.SHAPE)
        sid, src, pixel, obj = witness[idx]
        u, v = model.uv[pixel] if pixel >= 0 else (-1, -1)
        rows.append(
            dict(
                flat=int(idx),
                ix=int(a),
                iy=int(b),
                iz=int(c),
                center_m=",".join("%.2f" % x for x in replay.COORDS[idx]),
                roi=int(roi[idx]),
                fixed_mount=int(mask_ids[idx]),
                false_known_snapshots=int(nfp[idx]),
                missed_known_snapshots=int(nfn[idx]),
                first_false_known_ns=int(tfp[idx]) if tfp[idx] < INF else "",
                first_missed_known_ns=int(tfn[idx]) if tfn[idx] < INF else "",
                first_predicted_ns=int(first[idx]) if first[idx] < INF else "",
                first_native_known_ns=int(first_native[idx])
                if first_native[idx] < INF
                else "",
                predicted_final=int(pred[idx]),
                native_final=int(native[idx]),
                predicted_first_sensor=int(sid),
                predicted_first_physical_ns=int(src),
                pixel_u=int(u),
                pixel_v=int(v),
                visual=model.names[obj] if obj >= 0 else "",
            )
        )
    csv_file(directory / "disagreements.csv", rows)
    np.savez_compressed(
        directory / "cells.npz",
        predicted_final=pred,
        native_final=native,
        initial_prior=prior,
        fixed_mount=mask_ids,
        roi=roi,
        first_predicted_ns=first,
        first_predicted_occupied_ns=first_occ,
        first_native_known_ns=first_native,
        witness=witness,
        source_possible_known_ns=possible,
        native_counter_guaranteed_known_ns=guaranteed,
        false_known_snapshot_count=nfp,
        missed_known_snapshot_count=nfn,
    )
    threshold = 0.99
    result = {
        **info,
        **diagnostics,
        "geometry_poses": "Body solids and optical frames from original URDF FK of the seven source-time interpolated measured joint positions. Source TF is used only as an independent diagnostic.",
        "optics": model.optics,
        "source_joint_names": model.robot.joints,
        "solid_names": model.names,
        "derived_prior_cells": int(prior.sum()),
        "prior_and_raw_set_equal": True,
        "start_native_known_cells": int(np.sum(start_state > 0)),
        "native_snapshots": len(snaps),
        "fixed_mount_count": len(mount),
        "fixed_mask_sha256": digest(mask_file.read_bytes()),
        "fixed_mount_added_to_known": False,
        "task_roi_cells": int(roi.sum()),
        "task_roi_sha256": roi_meta["roi_sha256"],
        "end_comparison": checkpoints,
        "worst_snapshot": worst,
        "minimum_snapshot_all_cell_agreement": 1 - max(errs) / replay.N,
        "time_aggregated_all_cell_agreement": 1 - sum(errs) / (replay.N * len(snaps)),
        "end_free_occupied_conflicts_among_both_known": snaps[-1][
            "free_occupied_conflict"
        ],
        "ever_false_known_cells": int(np.sum(nfp > 0)),
        "ever_missed_known_cells": int(np.sum(nfn > 0)),
        "distinct_cells_ever_disagree": len(rows),
        "snapshot_time_semantics": "Point estimate uses the independent subscriber's recorded arrival. Source availability and mapper-completed E3 packet counts give separate admission bounds; asynchronous updates can affect individual publications.",
        "maximum_native_contradictions_after_packet_receipt_bounds": max(
            s["unsupported_native_known"] + s["required_known_missing_from_native"]
            for s in snaps
        ),
        "threshold_scope": "Final native snapshot after cumulative whole measured posture sequence, per cell. All individual publication errors and temporal aggregation are reported independently.",
        "min_all_cell_agreement_threshold": threshold,
        "passed": bool(
            checkpoints["all_cells"]["agreement"] >= threshold
            and 1 - sum(errs) / (replay.N * len(snaps)) >= threshold
        ),
    }
    write(directory / "validation.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--tag", choices=WINDOWS, action="append")
    args = p.parse_args()
    root = args.workspace.resolve()
    out = args.output or root / STUDY / "612_round7/g4"
    tags = args.tag or WINDOWS
    scores = []
    for t in tags:
        rec = validate(root, out, t)
        print(
            t,
            rec["passed"],
            rec["minimum_snapshot_all_cell_agreement"],
            rec["end_comparison"],
            flush=True,
        )
        scores.append(rec)
    if tuple(tags) == WINDOWS:
        write(
            out / "validation.json",
            dict(
                windows=list(WINDOWS),
                all_pass=all(s["passed"] for s in scores),
                minimum_agreement=0.99,
                window_checks=[
                    dict(
                        tag=r["tag"],
                        passed=r["passed"],
                        time_aggregated_all_cell_agreement=r[
                            "time_aggregated_all_cell_agreement"
                        ],
                        maximum_native_contradictions_after_packet_receipt_bounds=r[
                            "maximum_native_contradictions_after_packet_receipt_bounds"
                        ],
                        end_comparison=r["end_comparison"],
                        minimum_snapshot_all_cell_agreement=r[
                            "minimum_snapshot_all_cell_agreement"
                        ],
                    )
                    for r in scores
                ],
            ),
        )


if __name__ == "__main__":
    main()
