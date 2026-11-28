"""Replay true moving-link solids against closed 50 mm UNKNOWN cubes and causal 5 mm evidence."""

import argparse
import csv
import ctypes as ct
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import flange_gaps, open_bag, replay
from compute_fixed_mount_mask import (
    RobotGeometry,
    FLANGE_CENTERS,
    mask_record,
    MARGIN,
    ORIGIN,
    RESOLUTION,
    distance,
    radius,
    write_json,
)
from directional_guards import STUDY, load_inputs, read
from unknown_distance_tracking import measured_evidence, RAY_TOPIC

FINE = 0.005
CLASSES = ("self_swept", "tof_partial", "never_observed")
N_FINE = replay.N * 1000
D3_TAGS = {"c613sclutter1", "c613sempty3", "c613sclutter3"}
FIELDS = (
    "occupied_5mm_centers",
    "verified_depth_m",
    "depth_upper_m",
    "witness_x_m",
    "witness_y_m",
    "witness_z_m",
    "witness_coarse_id",
    "witness_primitive_index",
)
RECORD = np.dtype(
    [
        ("frame", "<u2"),
        ("link", "u1"),
        ("category", "u1"),
        ("cell", "<u4"),
        ("centers", "<u2"),
        ("primitive_plus_one", "<u2"),
        ("depth_m", "<f4"),
        ("upper_m", "<f4"),
        ("x_m", "<f4"),
        ("y_m", "<f4"),
        ("z_m", "<f4"),
    ]
)
HORIZONTAL = ("x", "y", "z")
URDF = Path("src/arm_description/urdf/Arm_with_self_filter_collision.urdf")
MAX = np.iinfo(np.int64).max


def kernel():
    src = Path(__file__).with_name("volumetric_unknown_kernel.cpp")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    so = Path(tempfile.gettempdir()) / ("care_d0_" + digest + ".so")
    if not so.is_file():
        with tempfile.NamedTemporaryFile(dir=so.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-march=x86-64",
                    "-std=c++14",
                    "-fPIC",
                    "-shared",
                    "-I/usr/include/eigen3",
                    str(src),
                    "-o",
                    str(tmp),
                    "-lccd",
                    "-lz",
                ],
                check=True,
            )
            os.replace(tmp, so)
        finally:
            if tmp.is_file():
                tmp.unlink()
    return ct.CDLL(str(so))


def pointer(a):
    if not a.flags.c_contiguous:
        raise ValueError("Native arrays must be C-contiguous")
    return ct.c_void_p(a.ctypes.data)


def models(geom):
    links = [link for link in geom.geometry_by_link if link not in geom.fixed_links]
    ident = []
    kinds = []
    sizes = []
    for p in geom.primitives:
        shape = p["geometry"]
        kind = {"box": 0, "cylinder": 1, "sphere": 2}[p["type"]]
        kinds.append(kind)
        sizes.append(
            np.asarray(shape.size) * 0.5
            if kind == 0
            else [
                shape.radius,
                shape.radius,
                shape.length * 0.5 if kind == 1 else shape.radius,
            ]
        )
        ident.append(links.index(p["link"]) if p["link"] in links else -1)
    return (
        links,
        np.array(kinds, np.int32),
        np.array(ident, np.int32),
        np.array(sizes, np.float64),
    )


def transforms(geometry, q):
    frames = geometry.poses(geometry.geometry_by_link, q)
    return np.ascontiguousarray(
        np.stack(
            [(frames[p["link"]] @ p["origin"])[:, :3] for p in geometry.primitives],
            axis=1,
        )
    )


def files(workspace, tag):
    ref = workspace / STUDY / "612_round2"
    cur = workspace / STUDY / "612_round3"
    case, path, ap, bp, ledger = load_inputs(workspace, cur, ref, tag)
    body, audit = read(bp), read(ap)
    record = read(case / "baseline/runs" / (tag + ".json"))
    run = record["result"]
    if (
        not run["valid_window"]
        or run["contact_events"]
        or body["archive_sha256"] != audit["archive_sha256"]
        or audit["archive_sha256"] != run["archive_sha256"]
    ):
        raise ValueError("Window, hash or no-contact history is invalid: " + tag)
    geometry = RobotGeometry(ref / "replay_runtime" / URDF)
    if geometry.sha != audit["urdf_sha256"]:
        raise ValueError("Geometry disagrees with execution")
    archive = next((case / "baseline/fixed/runtime").glob("*live_" + tag + ".zip"))
    return record, read(path), body, audit, ledger, geometry, archive


def raw_rays(z, body):
    rows = []
    packet = []
    stamps = []
    with open_bag(z.read(body["raw_bag_source"]["archive_member"])) as bag:
        for _, msg, rt in bag.read_messages(topics=[RAY_TOPIC]):
            t = max(msg.header.stamp.to_nsec(), rt.to_nsec())
            stamps.append(t)
            a = replay.array(msg)
            o = np.column_stack([a["origin_" + k] for k in HORIZONTAL]).astype(float)
            e = np.column_stack([a[k] for k in HORIZONTAL]).astype(float)
            length = np.linalg.norm(e - o, axis=1)
            valid = (
                (length >= 0.05)
                & (length <= 1.5)
                & (a["sensor_id"] >= 0)
                & (a["sensor_id"] < 8)
                & np.isfinite(o).all(1)
                & np.isfinite(e).all(1)
            )
            rows.append(np.column_stack((o[valid], e[valid])))
            packet.append(np.full(valid.sum(), len(stamps), np.uint16))
    if len(stamps) >= 65530 or np.any(np.diff(stamps) < 0):
        raise ValueError("Unexpected packet order")
    return np.concatenate(rows), np.concatenate(packet), np.array(stamps, np.int64)


def first_rays(native, rays, packet, relevant=None):
    if (
        tuple(replay.SHAPE) != (38, 38, 23)
        or not np.allclose(replay.LO, [-0.95, -0.95, 0], rtol=0, atol=1e-12)
        or replay.RES != 0.05
    ):
        raise ValueError("Native grid must match the deployed complete case014 lattice")
    earliest = np.zeros(N_FINE, np.uint16)
    active = (
        np.ones(replay.N, np.uint8)
        if relevant is None
        else np.ascontiguousarray(relevant, np.uint8)
    )
    native.d0_ray_first(
        pointer(rays),
        ct.c_int(len(rays)),
        pointer(packet),
        pointer(active),
        pointer(earliest),
    )
    return earliest


def evaluate(
    native,
    geometry,
    t,
    q,
    until,
    ray,
    packet_times,
    nh,
    previous,
    first,
    center_first,
    full_first,
    output=None,
    past_q=None,
):
    links, kinds, ids, sizes = models(geometry)
    tf = transforms(geometry, q)
    past_tf = tf if past_q is None else transforms(geometry, past_q)
    av = np.ascontiguousarray(
        np.searchsorted(packet_times, t, side="right"), dtype=np.uint16
    )
    stats = np.zeros((len(t), len(links) + 1, len(CLASSES), len(FIELDS)))
    stats[..., 6:] = -1
    retval = native.d0_replay(
        ct.c_int(len(t)),
        ct.c_int(nh),
        ct.c_int(len(kinds)),
        ct.c_int(len(links)),
        *[
            pointer(a)
            for a in (
                kinds,
                ids,
                sizes,
                tf,
                t,
                until,
                ray,
                av,
                first,
                center_first,
                full_first,
                previous,
            )
        ],
        ct.c_int(len(past_tf)),
        pointer(past_tf),
        pointer(stats),
        ct.c_char_p(os.fsencode(output) if output else b""),
    )
    if retval:
        raise RuntimeError("Volumetric replay failed with code " + str(retval))
    # Overall volumes are a spatial union. Depths are the extrema over the surfaces of each link.
    cols = np.indices((len(t), 3))
    owners = np.argmax(stats[:, :-1, :, 1], axis=1)
    stats[:, -1, :, 1:] = stats[cols[0], owners, cols[1], 1:]
    stats[:, -1, :, 2] = np.max(stats[:, :-1, :, 2], axis=1)
    return links, stats


def pack(timeline, times):
    entries = [e for e in timeline if e["tracker_accept_ros_s"] is not None]
    entries.sort(key=lambda e: (e["tracker_accept_ros_s"], e["track_seq"]))
    at = np.asarray([round(e["tracker_accept_ros_s"] * 1e9) for e in entries], np.int64)
    idx = np.searchsorted(at, times, side="right") - 1
    ids = np.array([0] + [e["track_seq"] for e in entries], np.int32)
    stamps = np.array([0] + [e["exec_ns"] for e in entries], np.int64)
    return ids[idx + 1], stamps[idx + 1]


def distribution(values):
    v = np.asarray(values)
    return dict(
        p50=float(np.percentile(v, 50)),
        p99=float(np.percentile(v, 99)),
        max=float(np.max(v)),
        positive_samples=int(np.count_nonzero(v)),
        samples=len(v),
    )


def write_timeline(path, t, seg, st, stats, links, primitives, tracker):
    sampled, seq, stamp, state, source = tracker
    active = (state == "EXECUTING") & (source == "active_trajectory")
    with gzip.open(path, "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "frame",
                "measured_ros_ns",
                "last_accepted_segment",
                "last_accepted_execution_stamp_ns",
                "tracker_sample_ros_ns",
                "tracker_reported_segment",
                "tracker_reported_execution_stamp_ns",
                "tracker_reported_state",
                "tracker_reported_source",
                "tracker_reported_active_segment",
                "link",
                "volume_cm3",
                "verified_surface_depth_mm",
                "depth_upper_mm",
                "coarse_id",
                "witness_primitive",
                "witness_x_m",
                "witness_y_m",
                "witness_z_m",
            ]
        )
        for i, j in zip(
            *np.where((stats[:, :-1, 2, 0] > 0) | (stats[:, :-1, 2, 1] > 0))
        ):
            r = stats[i, j, 2]
            pi = int(r[7])
            writer.writerow(
                [
                    i,
                    t[i],
                    seg[i],
                    st[i],
                    sampled[i],
                    seq[i],
                    stamp[i],
                    state[i],
                    source[i],
                    seq[i] if active[i] else 0,
                    links[j],
                    r[0] * 0.125,
                    r[1] * 1000,
                    r[2] * 1000,
                    int(r[6]),
                    primitives[pi]["name"] if pi >= 0 else "",
                    *(r[3:6] if pi >= 0 else ("", "", "")),
                ]
            )


def window(workspace, out, tag):
    native = kernel()
    record, score, body, audit, ledger, geometry, archive = files(workspace, tag)
    w = record["result"]["benchmark_window"]
    start, end = w["start_ros_ns"], w["end_ros_ns"]
    with ZipFile(archive) as z:
        evidence, stamps, poses, source = measured_evidence(
            z, body, audit, ledger, geometry, start, end
        )
        rays, packet, packet_t = raw_rays(z, body)
    if evidence.history is not None:
        raise ValueError("Expired evidence requires multiple UNKNOWN intervals: " + tag)
    keep = (stamps >= start) & (stamps <= end)
    q0 = poses[np.flatnonzero(stamps <= start)[-1]]
    t = np.r_[start, stamps[keep]]
    q = np.row_stack((q0, poses[keep]))
    if len(t) - 1 != body["margins"]["0.0"]["samples"]:
        raise ValueError("Measured frame count differs")
    until = np.ascontiguousarray(
        np.where(
            evidence.initial, 0, np.minimum(evidence.first_free, evidence.first_hit)
        ),
        np.int64,
    )
    rfirst = first_rays(native, rays, packet, until > 0)
    n_rays = len(rays)
    del rays, packet
    sf = np.zeros(N_FINE, np.uint16)
    center_first = np.zeros_like(sf)
    full_first = np.zeros_like(sf)
    prev = np.arange(len(t), dtype=np.uint16)
    cells = out / "cells" / (tag + ".bin.gz")
    cells.parent.mkdir(parents=True, exist_ok=True)
    links, all_stats = evaluate(
        native,
        geometry,
        t,
        q,
        until,
        rfirst,
        packet_t,
        len(t),
        prev,
        sf,
        center_first,
        full_first,
        cells,
    )
    if tag in D3_TAGS:
        path = out / "evidence" / (tag + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            np.savez_compressed(
                stream,
                body_first=sf,
                center_first=center_first,
                full_first=full_first,
                ray_first=rfirst,
                packet_t=packet_t,
                unknown_until=until,
                measured_stamps=t[1:],
                measured_poses=q,
                q0=q0,
                urdf_sha256=geometry.sha,
                archive_sha256=body["archive_sha256"],
                bag_sha256=audit["bag_sha256"],
            )
        os.replace(stream.name, path)
    stats = all_stats[1:]
    t = t[1:]
    q = q[1:]
    link1_centers, link1_boxes = flange_gaps(geometry, q)
    seg, st = pack(score["timeline"]["trajectories"], t)
    frame = out / "frames" / (tag + ".npz")
    frame.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        frame,
        measured_ros_ns=t,
        tracker_segment=seg,
        execution_stamp_ns=st,
        stats=stats,
        links=np.array(links + ["all_moving_links"]),
        categories=np.array(CLASSES),
        fields=np.array(FIELDS),
    )
    timeline = out / "never_timeline" / (tag + ".csv.gz")
    timeline.parent.mkdir(parents=True, exist_ok=True)
    write_timeline(
        timeline,
        t,
        seg,
        st,
        stats,
        links,
        geometry.primitives,
        actual_tracker(archive, t),
    )
    counts = {}
    for j, name in enumerate(links + ["all_moving_links"]):
        counts[name] = {
            cat: dict(
                volume_cm3=distribution(stats[:, j, k, 0] * 0.125),
                verified_depth_mm=distribution(stats[:, j, k, 1] * 1000),
                depth_upper_mm=distribution(stats[:, j, k, 2] * 1000),
                bracket_width_mm=distribution(
                    np.maximum(0, stats[:, j, k, 2] - stats[:, j, k, 1]) * 1000
                ),
            )
            for k, cat in enumerate(CLASSES)
        }
    mask = mask_record(
        geometry, ORIGIN, RESOLUTION, MARGIN, shape=list(map(int, replay.SHAPE))
    )
    if (
        len(mask["voxels"]) != 22
        or np.any(link1_boxes <= 0)
        or len(mask["case014_four_indices"]) != 4
    ):
        raise ValueError("Fixed support geometry changed")
    if np.any(stats[..., 1] > stats[..., 2] + 1e-8):
        raise ValueError("Depth witness falls outside its upper bound")
    result = dict(
        tag=tag,
        scene=score["scene"],
        archive_sha256=body["archive_sha256"],
        bag_sha256=audit["bag_sha256"],
        urdf_sha256=geometry.sha,
        measured_frames=len(t),
        valid_rays=n_rays,
        packets_recorded=len(packet_t),
        source=source,
        links=links,
        link_geometry=[
            dict(primitive=p["name"], link=p["link"], type=p["type"])
            for p in geometry.primitives
        ],
        registered_segments=int(np.count_nonzero(seg)),
        source_confirmed_contact_events=0,
        mask_voxels=len(mask["voxels"]),
        mask_sha256=audit["mask_sha256"],
        flange_centers_m=FLANGE_CENTERS.tolist(),
        link1_center_gap_m=link1_centers.tolist(),
        link1_full_cube_gap_m=link1_boxes.tolist(),
        files=dict(
            frames=str(frame.relative_to(out)),
            per_coarse_cell=str(cells.relative_to(out)),
            never_timeline=str(timeline.relative_to(out)),
        ),
        distributions=counts,
    )
    write_json(out / "windows" / (tag + ".json"), result)
    print(
        tag,
        "frames",
        len(t),
        "never",
        counts["all_moving_links"]["never_observed"],
        flush=True,
    )
    return tag


def audit_target_pose(workspace, tag, q, at_ros_ns, out=None):
    """Evaluate one or many alternative 7-joint poses without adding them to the historical evidence."""
    root = Path(workspace).resolve()
    out = Path(out) if out else root / STUDY / "612_round4/d0"
    if not (out / "evidence" / (tag + ".npz")).is_file():
        raise FileNotFoundError("Frozen 5 mm evidence cache is required: " + tag)
    record, _, body, _, _, geometry, _ = files(root, tag)
    with np.load(out / "evidence" / (tag + ".npz")) as e:
        if (
            str(e["archive_sha256"]) != body["archive_sha256"]
            or str(e["urdf_sha256"]) != geometry.sha
        ):
            raise ValueError("Target evidence geometry mismatch")
        x = np.asarray(q, dtype=float)
        x = np.atleast_2d(x)
        if x.shape[1] != len(geometry.joints) or not np.isfinite(x).all():
            raise ValueError("Expected finite ordered 7-joint poses")
        w = record["result"]["benchmark_window"]
        ns = int(at_ros_ns)
        if not w["start_ros_ns"] <= ns <= w["end_ros_ns"]:
            raise ValueError("Frozen map is outside the task window")
        count = np.searchsorted(e["measured_stamps"], ns, side="right")
        t = np.full(len(x) + 1, ns, np.int64)
        Q = np.row_stack([e["q0"], x])
        limits = np.full(len(t), count + 1, np.uint16)
        links, stats = evaluate(
            kernel(),
            geometry,
            t,
            Q,
            e["unknown_until"],
            e["ray_first"],
            e["packet_t"],
            0,
            limits,
            e["body_first"],
            e["center_first"],
            e["full_first"],
            past_q=e["measured_poses"],
        )
        outrows = []
        for s in stats[1:]:
            outrows.append(
                {
                    link: {
                        cat: dict(
                            volume_cm3=float(s[j, k, 0] * 0.125),
                            max_depth_mm=float(s[j, k, 1] * 1000),
                            depth_upper_mm=float(s[j, k, 2] * 1000),
                        )
                        for k, cat in enumerate(CLASSES)
                    }
                    for j, link in enumerate(links + ["all_moving_links"])
                }
            )
        return dict(
            tag=tag,
            frozen_ros_ns=ns,
            prior_measured_frames=int(count),
            link_order=links,
            poses=outrows,
        )


def separation_gaps(geometry, q, center, half):
    """Distance lower bound from an entire closed cube to each convex URDF primitive."""
    if len(q) > 2048:
        return np.row_stack(
            [
                separation_gaps(geometry, q[i : i + 2048], center, half)
                for i in range(0, len(q), 2048)
            ]
        )
    mats = transforms(geometry, q)
    gaps = np.empty((len(q), len(geometry.primitives)))
    for k, p in enumerate(geometry.primitives):
        m = mats[:, k]
        local = np.einsum("nij,ni->nj", m[:, :3, :3], center - m[:, :3, 3])
        sd = distance(p, local)
        g = p["geometry"]
        if not half:
            gaps[:, k] = sd
            continue
        if p["type"] == "box":
            outside = np.maximum(np.abs(local) - np.array(g.size) * 0.5, 0.0) * np.sign(
                local
            )
        elif p["type"] == "cylinder":
            r = np.linalg.norm(local[:, :2], axis=1)
            z = np.sign(local[:, 2]) * np.maximum(
                np.abs(local[:, 2]) - g.length * 0.5, 0
            )
            outside = np.c_[
                local[:, :2]
                * np.maximum(r - g.radius, 0)[:, None]
                / np.maximum(r[:, None], 1.0e-100),
                z,
            ]
        else:
            outside = local
        normal = outside / np.maximum(
            np.linalg.norm(outside, axis=1)[:, None], 1.0e-100
        )
        wnorm = np.einsum("nij,nj->ni", m[:, :3, :3], normal)
        gaps[:, k] = np.where(
            sd > 0, sd - half * np.sum(np.abs(wnorm), axis=1), sd - np.sqrt(3) * half
        )
    return gaps


def chain_speeds(geometry):
    bounds = np.zeros((len(geometry.primitives), len(geometry.joints)))
    limits = np.zeros(len(geometry.joints))
    for i, p in enumerate(geometry.primitives):
        link = p["link"]
        reach = np.linalg.norm(p["origin"][:3, 3]) + radius(p)
        while link != geometry.root:
            j = geometry.parents[link]
            if j.name in geometry.joints:
                k = geometry.joints.index(j.name)
                bounds[i, k] = reach if j.type != "prismatic" else 1.0
                limits[k] = j.limit.velocity
            if j.origin is not None and j.origin.xyz is not None:
                reach += np.linalg.norm(j.origin.xyz)
            link = j.parent
    return bounds, limits


def interval_bounds(t, gaps, travel):
    raw = np.maximum(
        np.maximum(gaps[:-1] - travel, gaps[1:] - travel),
        (gaps[:-1] + gaps[1:] - travel) * 0.5,
    )
    worst = raw.min(axis=1)
    failed = np.flatnonzero(worst <= 0)
    return dict(
        intervals=len(worst),
        proven_positive_intervals=int((worst > 0).sum()),
        minimum_bound_m=float(worst.min()),
        minimum_positive_bound_m=float(worst[worst > 0].min())
        if (worst > 0).any()
        else None,
        first_unresolved_ros_ns=int(t[failed[0]]) if len(failed) else None,
        last_unresolved_ros_ns=int(t[failed[-1] + 1]) if len(failed) else None,
        unresolved_intervals_ros_ns=[
            [int(t[x[0]]), int(t[x[-1] + 1])]
            for x in np.split(failed, np.where(np.diff(failed) > 1)[0] + 1)
            if len(x)
        ],
    )


def verify_witness(workspace, out, proof=None):
    report = read(proof or out / "first_never_verified.json")
    tag = report["tag"]
    t_target = report["ros_ns"]
    record, score, body, audit, ledger, g, archive = files(workspace, tag)
    w = record["result"]["benchmark_window"]
    start, end = w["start_ros_ns"], w["end_ros_ns"]
    with ZipFile(archive) as z:
        ev, t, q, meta = measured_evidence(z, body, audit, ledger, g, start, end)
        rays, pids, packt = raw_rays(z, body)
    keep = (t >= start) & (t <= t_target)
    q0 = q[np.flatnonzero(t <= start)[-1]]
    ts = np.r_[start, t[keep]]
    qs = np.row_stack((q0, q[keep]))
    different = np.r_[True, np.diff(ts) > 0]
    ts = ts[different]
    qs = qs[different]
    if ts[-1] != t_target or not np.allclose(qs[-1], report["q"], atol=1e-13, rtol=0):
        raise ValueError("Witness state mismatch")
    cc = np.array(report["coarse_center_m"])
    fc = np.array(report["fine_center_m"])
    p = np.array(report["surface_world_m"])
    at = [k for k, x in enumerate(g.primitives) if x["name"] == report["primitive"]][0]
    tm = transforms(g, qs[-1:])[0, at]
    if (
        np.linalg.norm(tm[:, :3] @ np.array(report["surface_local_m"]) + tm[:, 3] - p)
        > 1e-10
    ):
        raise ValueError("Witness FK mismatch")
    sd = separation_gaps(g, qs[-1:], p, 0.0)[0]
    if abs(sd[at]) > 1e-9 or np.any(sd < -1e-9):
        raise ValueError("Point is not on the exposed actual robot surface")
    n = int(np.searchsorted(packt, t_target, side="right"))
    rays = rays[pids <= n]
    dr = rays[:, 3:] - rays[:, :3]
    o = rays[:, :3]
    para = np.abs(dr) < 1.0e-15
    a = np.divide(fc - 0.0025 - o, dr, out=np.zeros_like(o), where=~para)
    b = np.divide(fc + 0.0025 - o, dr, out=np.zeros_like(o), where=~para)
    lo = np.maximum(0, np.where(para, -np.inf, np.minimum(a, b)).max(axis=1))
    hi = np.minimum(1, np.where(para, np.inf, np.maximum(a, b)).min(axis=1))
    hits = int(
        np.sum(
            ~np.any(para & ((o < fc - 0.0025) | (o > fc + 0.0025)), axis=1) & (lo <= hi)
        )
    )
    gaps = separation_gaps(g, qs, fc, 0.0025)
    point_gap = separation_gaps(g, qs, p, 0)
    coarse_id = np.ravel_multi_index(tuple(report["coarse_index"]), tuple(replay.SHAPE))
    if (
        not ev.unknown(np.array([t_target]), np.array([coarse_id]))[0, 0]
        or hits != 0
        or gaps[:-1].min() <= 0
    ):
        raise ValueError(
            "Causal evidence disagrees with the claimed newly entered 5 mm cube"
        )
    reach, speeds = chain_speeds(g)
    wall = np.diff(ts) * 1.0e-9
    raw = wall[:, None] * (reach @ speeds)[None]
    steps = 64
    frac = np.arange(steps) / steps
    subt = np.r_[
        (ts[:-1, None] + np.rint(np.diff(ts)[:, None] * frac).astype(np.int64)).ravel(),
        ts[-1],
    ]
    subq = np.row_stack(
        (
            (
                qs[:-1, None, :] + np.diff(qs, axis=0)[:, None, :] * frac[None, :, None]
            ).reshape(-1, len(g.joints)),
            qs[-1],
        )
    )
    interp_gap = separation_gaps(g, subq, fc, 0.0025)
    interp_point = separation_gaps(g, subq, p, 0)
    fracvel = np.abs(np.diff(subq, axis=0)) @ reach.T
    verification = dict(
        tag=tag,
        ros_ns=t_target,
        distinct_recorded_frames_including_current=len(ts),
        segment=report["latest_preceding_segment"],
        execution_stamp_ns=report["execution_stamp_ns"],
        raw_bag_sha256=audit["bag_sha256"],
        surface_body_signed_m=float(sd[at]),
        surface_point_world_m=p.tolist(),
        surface_depth_m=float(0.025 - np.max(np.abs(p - cc))),
        minimum_all_preceding_measured_whole_subcell_gap_lower_m=float(gaps[:-1].min()),
        minimum_all_preceding_measured_to_same_point_m=float(point_gap[:-1].min()),
        prior_ray_segments=len(rays),
        prior_segments_intersecting_full_fine_box=hits,
        last_actual_measured_bracket_ros_ns=list(map(int, ts[-2:])),
        model="Historical frame positions come from joint-state measurements. URDF-speed bounds allow arbitrary between-frame joint motion under the raw file's velocity limits. Linear interpolation uses the measured joint endpoints, subdivides each interval 64 times and bounds all intervening displacements from chain reaches. Early times with a nonpositive bound remain unresolved by that motion model.",
        joint_order=list(g.joints),
        urdf_joint_speed_limits_rad_s=speeds.tolist(),
        urdf_speed_envelope_to_fine_box=interval_bounds(ts, gaps, raw),
        urdf_speed_envelope_to_same_point=interval_bounds(ts, point_gap, raw),
        interpolated_joint_path_to_fine_box=interval_bounds(subt, interp_gap, fracvel),
        interpolated_joint_path_to_same_point=interval_bounds(
            subt, interp_point, fracvel
        ),
        grid_shape=replay.SHAPE.tolist(),
        complete_initial_and_tof=meta,
    )
    write_json(
        out
        / (
            (Path(proof).stem + "_continuous_bounds.json")
            if proof
            else "first_never_continuous_bounds.json"
        ),
        verification,
    )
    return verification


def actual_tracker(archive, t):
    from attribute_envelope_evidence import ros_fields

    with ZipFile(archive) as z:
        rows = [
            (
                int(v["sample_ros_ns"]),
                int(v["seq"]),
                int(v["execution_stamp_ns"]),
                v["execution_state"],
                v["source"],
            )
            for _, v in ros_fields(z, "tracker_summary")
        ]
    rows.sort(key=lambda r: r[0])
    lookup = np.array([r[0] for r in rows], np.int64)
    ix = np.searchsorted(lookup, t, side="right") - 1
    if np.any(ix < 0):
        raise ValueError("No tracker state precedes the measured pose")
    return [np.array([r[j] for r in rows])[ix] for j in range(5)]


def audit_output(workspace, out, tag):
    from audit_mount_envelope import measured_states

    rec, score, body, audit, _, geom, archive = files(workspace, tag)
    file = out / "frames" / (tag + ".npz")
    report = read(out / "windows" / (tag + ".json"))
    with np.load(file) as f:
        bundle = {name: f[name] for name in f.files}
    t, q, _ = measured_states(archive, body, geom)
    stats = bundle["stats"]
    seg = bundle["tracker_segment"]
    st = bundle["execution_stamp_ns"]
    if not np.array_equal(t, bundle["measured_ros_ns"]):
        raise ValueError(tag + ": all recorded pose timestamps must agree")
    links = list(bundle["links"])
    nt = len(t)
    nl = len(links) - 1
    with gzip.open(out / report["files"]["per_coarse_cell"], "rb") as stream:
        cells = np.frombuffer(stream.read(), RECORD)
    # Read the public sparse evidence independently and recover all per-frame/per-link metrics.
    sums = np.zeros((nt, nl, 3), int)
    los = np.zeros_like(sums, dtype=float)
    his = los.copy()
    sel = (cells["frame"].astype(int) - 1, cells["link"], cells["category"])
    np.add.at(sums, sel, cells["centers"])
    np.maximum.at(los, sel, cells["depth_m"])
    np.maximum.at(his, sel, cells["upper_m"])
    if (
        not np.array_equal(sums, stats[:, :nl, :, 0])
        or not np.allclose(los, stats[:, :nl, :, 1], rtol=0, atol=3.0e-9)
        or not np.allclose(his, stats[:, :nl, :, 2], rtol=0, atol=3.0e-9)
    ):
        raise ValueError(tag + ": sparse and full frame recording disagree")
    raw = transforms(geom, q)
    lf, ix, ci = np.where(stats[:, :nl, :, 1] > 1.0e-10)
    rows = stats[lf, ix, ci]
    p = rows[:, 3:6]
    own = rows[:, 7].astype(int)
    owner_error = 0.0
    inside_error = 0.0
    for k, prim in enumerate(geom.primitives):
        selected = own == k
        if np.any(selected):
            rr = raw[lf[selected], k]
            uu = np.einsum("nij,ni->nj", rr[:, :, :3], p[selected] - rr[:, :, 3])
            owner_error = max(owner_error, float(np.abs(distance(prim, uu)).max()))
        selected = np.array(links)[ix] == prim["link"]
        if np.any(selected):
            rr = raw[lf[selected], k]
            uu = np.einsum("nij,ni->nj", rr[:, :, :3], p[selected] - rr[:, :, 3])
            inside_error = max(inside_error, float(max(0, -distance(prim, uu).min())))
    centers = replay.COORDS[rows[:, 6].astype(int)]
    depth_error = (
        float(np.max(np.abs(0.025 - np.max(np.abs(p - centers), axis=1) - rows[:, 1])))
        if len(rows)
        else 0.0
    )
    if max(owner_error, inside_error, depth_error) > 4.0e-8:
        raise ValueError(
            tag + ": reported surface point is not on its URDF link boundary"
        )
    sampled, seq, stamp, state, source = actual_tracker(archive, t)
    active = (state == "EXECUTING") & (source == "active_trajectory")
    bundle.update(
        tracker_sample_ros_ns=sampled,
        tracker_last_reported_segment=seq,
        tracker_last_reported_execution_stamp_ns=stamp,
        tracker_last_reported_state=state,
        tracker_last_reported_source=source,
        tracker_last_reported_active_segment=np.where(active, seq, 0),
    )
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as tmp:
        np.savez_compressed(tmp, **bundle)
    os.replace(tmp.name, file)
    write_timeline(
        out / report["files"]["never_timeline"],
        t,
        seg,
        st,
        stats,
        links,
        geom.primitives,
        (sampled, seq, stamp, state, source),
    )
    counts = {}
    for j, name in enumerate(links):
        for c, category in enumerate(CLASSES):
            for metric, vals in (
                ("volume_cm3", stats[:, j, c, 0] * 0.125),
                ("verified_depth_mm", stats[:, j, c, 1] * 1000),
                ("depth_upper_mm", stats[:, j, c, 2] * 1000),
            ):
                counts[name, category, metric] = distribution(vals)
    v = stats[:, -1, 2]
    ticks = np.flatnonzero((v[:, 0] > 0) | (v[:, 1] > 0))
    sections = []
    for part in np.split(
        ticks,
        np.where(
            (np.diff(ticks) > 1)
            | (np.diff(seg[ticks]) != 0)
            | (np.diff(seq[ticks]) != 0)
            | (active[ticks][1:] != active[ticks][:-1])
        )[0]
        + 1,
    ):
        if len(part):
            i = part[0]
            last = part[-1]
            sections.append(
                dict(
                    tag=tag,
                    start_ros_ns=int(t[i]),
                    last_ros_ns=int(t[last]),
                    measured_frames=len(part),
                    last_accepted_segment=int(seg[i]),
                    last_accepted_execution_stamp_ns=int(st[i]),
                    tracker_reported_active_segment=int(seq[i]) if active[i] else 0,
                    tracker_reported_state=state[i],
                    max_never_center_volume_cm3=float(v[part, 0].max() * 0.125),
                    max_verified_surface_depth_mm=float(v[part, 1].max() * 1000),
                    max_depth_upper_mm=float(v[part, 2].max() * 1000),
                )
            )
    verification = dict(
        all_measured_frames=nt,
        contact_events=len(rec["result"]["contact_events"]),
        sparse_cell_category_records=len(cells),
        raw_urdf_positive_frame_link_category_witnesses=len(rows),
        max_absolute_owner_surface_error_m=owner_error,
        max_inside_other_solid_same_link_error_m=inside_error,
        max_recomputed_depth_error_m=depth_error,
        positive_never_any=int(len(ticks)),
        definite_never_surface_gt_5mm=int((v[:, 1] > 0.005).sum()),
        positive_never_5mm_centers=int((v[:, 0] > 0).sum()),
        sparse_rows_reproduce_frame_statistics=True,
    )
    report["independent_verification"] = verification
    write_json(out / "windows" / (tag + ".json"), report)
    return (
        tag,
        counts,
        sections,
        verification,
        report["link1_full_cube_gap_m"],
        stats[:, -1, :, :3].copy(),
    )


def write_table(path, rows):
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", dir=path.parent, delete=False
    ) as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(stream.name, path)


def summarize(workspace, out, tags, jobs):
    from concurrent.futures import as_completed

    alltags = sorted(
        p.stem for p in (workspace / STUDY / "612_round3/c0").glob("*.json")
    )
    if set(tags) != set(alltags):
        raise ValueError("Final D0 audit requires the same complete C0 window set")
    rows = []
    intervals = []
    checks = []
    geometry_checks = []
    summary = []
    population = []
    events = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(audit_output, workspace, out, tag) for tag in sorted(tags)
        ]
        for f in as_completed(futures):
            tag, counts, sections, verified, gaps, measured = f.result()
            population.append(measured)
            for idx, category in enumerate(CLASSES):
                positive = (measured[:, idx, 0] > 0) | (measured[:, idx, 1] > 0)
                events.append(
                    dict(
                        tag=tag,
                        category=category,
                        measured_frames=len(positive),
                        positive_frames=int(positive.sum()),
                        consecutive_positive_runs=int(
                            np.sum(positive & ~np.r_[False, positive[:-1]])
                        ),
                    )
                )
            checks.append(dict(tag=tag, **verified))
            intervals += sections
            geometry_checks.append(
                dict(
                    tag=tag,
                    fixed_mask_voxels=22,
                    **dict(
                        zip(
                            [f"link1_to_flange_full_cube_{i + 1}_m" for i in range(4)],
                            gaps,
                        )
                    ),
                )
            )
            main = dict(
                tag=tag,
                measured_frames=verified["all_measured_frames"],
                never_positive_volume_frames=verified["positive_never_5mm_centers"],
                never_depth_over_5mm_frames=verified["definite_never_surface_gt_5mm"],
            )
            for (link, cat, metric), values in counts.items():
                rows.append(
                    dict(tag=tag, link=link, category=cat, metric=metric, **values)
                )
                if link == "all_moving_links":
                    for k in ("p50", "p99", "max"):
                        main[cat + "_" + metric + "_" + k] = values[k]
            summary.append(main)
    for path, x in (
        ("window_distributions.csv", rows),
        ("windows_overview.csv", summary),
        ("never_observed_intervals.csv", intervals),
        ("verification.csv", checks),
        ("fixed_mount_52.csv", geometry_checks),
        ("class_event_denominators.csv", events),
    ):
        write_table(
            out / path,
            sorted(x, key=lambda row: (row["tag"], row.get("start_ros_ns", 0))),
        )
    geometry = RobotGeometry(workspace / STUDY / "612_round2/replay_runtime" / URDF)
    mask = mask_record(
        geometry, ORIGIN, RESOLUTION, MARGIN, shape=list(map(int, replay.SHAPE))
    )
    mask_digest = write_json(out / "fixed_mount_voxels.json", mask)
    if (
        mask_digest
        != hashlib.sha256(
            (workspace / STUDY / "612_round3/fixed_mount_voxels.json").read_bytes()
        ).hexdigest()
    ):
        raise ValueError(
            "New fixed-mount raster differs from the archived round-3 mask"
        )
    native = Path(__file__).with_name("volumetric_unknown_kernel.cpp")
    all_poses = np.concatenate(population)
    ray_checks = {}
    for tag in sorted(D3_TAGS):
        with np.load(out / "evidence" / (tag + ".npz")) as evidence:
            first = evidence["ray_first"]
            ids = np.flatnonzero(first)
            at = evidence["packet_t"][first[ids] - 1]
            lo, hi = evidence["measured_stamps"][[0, -1]]
            during = (at <= hi) & (
                np.maximum(lo, at) < evidence["unknown_until"][ids // 1000]
            )
            ray_checks[tag] = dict(
                partial_ray_5mm_cells_before_parent_cube_became_known=int(during.sum()),
                affected_unknown_50mm_cubes=int(len(np.unique(ids[during] // 1000))),
            )
    pooled = {}
    for i, name in enumerate(CLASSES):
        part = [x for x in events if x["category"] == name]
        pooled[name] = dict(
            frame_denominator=len(all_poses),
            positive_frames=sum(x["positive_frames"] for x in part),
            consecutive_positive_runs=sum(x["consecutive_positive_runs"] for x in part),
            window_denominator=len(part),
            volume_cm3=distribution(all_poses[:, i, 0] * 0.125),
            verified_depth_mm=distribution(all_poses[:, i, 1] * 1000),
            depth_upper_mm=distribution(all_poses[:, i, 2] * 1000),
        )
    write_json(
        out / "audit.json",
        dict(
            windows=len(summary),
            windows_without_contact=sum(x["contact_events"] == 0 for x in checks),
            independent_partial_ray_coverage_in_three_cached_windows=ray_checks,
            category_distributions_all_frames=pooled,
            never_consecutive_runs_split_at_registered_segment_or_execution_state=len(
                intervals
            ),
            event_definition="The denominator for each class is all distinct measured task-window frames, pooled across all 52 windows; each window is restarted. A frame is positive when the class has a nonzero sampled center volume OR a verified depth >0. A consecutive positive run starts after a nonpositive measured frame or at the window start. The separate never timeline also splits on changes of accepted segment, native reported segment or active/HOLD. These are runs of measured evidence, not interpolated physical durations. CSV volume is cm3 and surface depth is mm.",
            measured_frames=sum(r["measured_frames"] for r in summary),
            windows_with_never_gt_5mm=sum(
                r["never_depth_over_5mm_frames"] > 0 for r in summary
            ),
            positive_never_depth_gt_5mm_frames=sum(
                r["never_depth_over_5mm_frames"] for r in summary
            ),
            windows_with_positive_center_volume=sum(
                r["never_positive_volume_frames"] > 0 for r in summary
            ),
            positive_never_center_frames=sum(
                r["never_positive_volume_frames"] for r in summary
            ),
            worst_never_verified_surface_mm=max(
                r["never_observed_verified_depth_mm_max"] for r in summary
            ),
            worst_never_upper_mm=max(
                r["never_observed_depth_upper_mm_max"] for r in summary
            ),
            worst_never_center_volume_cm3=max(
                r["never_observed_volume_cm3_max"] for r in summary
            ),
            mask_cells=len(mask["voxels"]),
            minimum_all_four_full_cube_link1_envelope_gap_m=min(
                min(r[k] for k in r if k.endswith("_m")) for r in geometry_checks
            ),
            total_sparse_cell_category_rows=sum(
                r["sparse_cell_category_records"] for r in checks
            ),
            independently_verified_surface_witnesses=sum(
                r["raw_urdf_positive_frame_link_category_witnesses"] for r in checks
            ),
            maximum_surface_numerical_error_m=max(
                r["max_absolute_owner_surface_error_m"] for r in checks
            ),
            kernel_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
            geometry="Exact oriented URDF boxes/cylinders. Map has 33,212 closed 50 mm cubes. ALL includes the union of moving-link sampled volume (deduplicated across links) and the maximum of the per-link exterior surface depths. Fixed solids can supply past self evidence and never enter the moving volume.",
            evidence="Only original map UNKNOWN at the measured stamp enters D0. The full initial map and causal ToF replay match each run's raw bag and first-free ledger. Occupied and acknowledged known cells are excluded. No window spans confidence expiry. TTL/occupied behavior and other sources are in its C0 receipt. Start-pose solid occupancy and earlier measured joint poses support the exact same World point. All 52 runs have zero contact events. The current observation pose cannot certify itself. A previously occupied point has historical self support and does not make a voxel known free.",
            spatial="5 mm axis-aligned center quadrature for volume: one retained midpoint represents 0.125 cm3; each center has at most 4.3302 mm separation from a location in its subcube. No universal one-cell bound on an entire volume. Surface witnesses are points on actual analytic URDF boundaries. Each point is classified self_swept by measured historical body inclusion at that exact point. Otherwise measured rays available by max(message stamp, bag receipt) traversing the same 5 mm subcube yield tof_partial; remaining points are never_observed. Raw segments traverse in positive-length intervals with linked grid boundaries advanced together. Partial rays only support their traversed 5 mm bins, without full-cell free certification.",
            surface="Depth is distance from a verified link exterior point to the nearest wall of its containing 50 mm cube. Lower values are directly attained. Per-cube clipping and convex shape/subcube intersection bound the true maximum from above. Bisection targets 0.25 mm on spatially resolvable regions; mixed history or buried surfaces may leave wider bounds. Both per-frame and per-window p50/p99/max bounds, including zero samples, are retained. Outside-grid cells are not included.",
            time="Every distinct measured joint-state header in the original task window is retained. Input q0 is seeded before its first measured frame. No physical motion between measurement instants is imputed. Positive segment timelines include last accepted and last native tracker-reported state/source/stamp; active segment is zero outside EXECUTING/active_trajectory. Per-window distributions include holds. The first-witness follow-up separately bounds inter-frame history.",
            format=dict(
                frames="frames/<tag>.npz: zero-based measured frame, link, class and FIELDS. Distances m; first column integer count of 5 mm centers. Distinct center count is used in union rows.",
                cells="cells/<tag>.bin.gz: little-endian fixed width records, frame = one-based measured index (zero reserved for seed). Missing rows contribute zero. Read with np.frombuffer(gzip.open(path,'rb').read(), dtype=audit_volumetric_unknown.RECORD). Coarse flat IDs are C-order (38,38,23). Primitive index + 1 and float32 reported witness in world m, plus lower/upper m. Source frame .npz retains float64 witnesses.",
                windows="window_distributions.csv and windows_overview.csv report per-window quantiles. Observed runs of consecutive positive frames and per-link native state details are in never_observed_intervals.csv and never_timeline/<tag>.csv.gz.",
            ),
            computing=dict(
                compiler="g++ -O3 -march=x86-64 -std=c++14; Eigen3 / libccd / zlib",
                replay="One native CPU thread per window; process-level concurrency with explicit --jobs. No GPU, no simulation and no planner changes.",
                validation_jobs=jobs,
            ),
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--tags", nargs="+")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--verify-first", action="store_true")
    ap.add_argument(
        "--witness",
        type=Path,
        help="Independently verify the supplied surface witness and its preceding actual path",
    )
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    workspace = args.workspace.resolve()
    out = (args.output or workspace / STUDY / "612_round4/d0").resolve()
    if os.environ.get("CARE_VOLUMETRIC_UNKNOWN") != "true":
        ap.exit(0, "CARE_VOLUMETRIC_UNKNOWN is off.\n")
    out.mkdir(parents=True, exist_ok=True)
    tags = args.tags or sorted(
        p.stem for p in (workspace / STUDY / "612_round3/c0").glob("*.json")
    )
    if args.verify_first or args.witness:
        verify_witness(workspace, out, args.witness)
        return
    if args.summarize:
        summarize(workspace, out, tags, args.jobs)
        return
    kernel()
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        result = [workers.submit(window, workspace, out, tag) for tag in tags]
        for task in result:
            task.result()
    if args.tags is None:
        summarize(workspace, out, tags, args.jobs)


if __name__ == "__main__":
    main()
