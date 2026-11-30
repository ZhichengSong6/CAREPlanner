"""Measured optical segment intersections with the native 50-mm cube on actual G5 packets."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag, replay
from audit_oracle_target_rays import token_packets, RAW, FILTERED
from calibrate_tracking_envelope import save_json, sha
from oracle_exploration import STUDY, read, native_parameters
from slow_motion_attribution import archive_case


THRESHOLDS_MM = (0, 5, 10, 25)


def points(rows, prefix=""):
    return np.column_stack([rows[prefix + axis] for axis in "xyz"])


def intersect_segments(starts, ends, centre, valid_start=0.0, valid_end=None):
    """Positive-length intersection in metres along each finite segment; exact plane has one cell owner."""
    a = np.asarray(starts, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(ends, dtype=np.float64).reshape(-1, 3)
    c = np.asarray(centre, dtype=float)
    delta = b - a
    length = np.linalg.norm(delta, axis=1)
    d = np.divide(
        delta, length[:, None], out=np.zeros_like(delta), where=length[:, None] > 0
    )
    lo = np.broadcast_to(np.asarray(valid_start, dtype=float), len(a)).copy()
    hi = np.minimum(length, valid_end) if valid_end is not None else length.copy()
    valid = (
        (length > 0)
        & np.isfinite(length)
        & np.isfinite(a).all(axis=1)
        & np.isfinite(b).all(axis=1)
    )
    for j in range(3):
        moving = d[:, j] != 0.0
        at_low = c[j] - 0.5 * replay.RES
        at_high = c[j] + 0.5 * replay.RES
        # Same half-open convention as exact voxel traversal for a line parallel to a face.
        valid &= moving | ((a[:, j] >= at_low) & (a[:, j] < at_high))
        v = np.zeros(len(a))
        w = np.zeros(len(a))
        np.divide(at_low - a[:, j], d[:, j], out=v, where=moving)
        np.divide(at_high - a[:, j], d[:, j], out=w, where=moving)
        lo = np.where(moving, np.maximum(lo, np.minimum(v, w)), lo)
        hi = np.where(moving, np.minimum(hi, np.maximum(v, w)), hi)
    valid &= hi > lo + 1e-13
    return (
        np.where(valid, lo, np.nan),
        np.where(valid, hi, np.nan),
        np.where(valid, hi - lo, 0.0),
    )


def qualifies(length_m, minimum_mm):
    lengths = np.asarray(length_m)
    if minimum_mm == 0:
        return lengths > 1e-13
    return lengths >= minimum_mm * 0.001


def source_row_map(raw, filtered, tf_rows):
    """Identify the original row behind every deployed adapted row and check its geometry and identity."""
    axes = np.zeros((len(raw), 3), dtype=float)
    for row in tf_rows:
        mask = (
            (raw["sensor_id"] == row["sensor"])
            & (raw["source_stamp_sec"] == row["sec"])
            & (raw["source_stamp_nsec"] == row["nsec"])
        )
        axes[mask] = row["forward_axis"]
    a = points(raw, "origin_")
    b = points(raw)
    delta = b - a
    length = np.linalg.norm(delta, axis=1)
    depth = np.einsum("ij,ij->i", delta, axes)
    valid = (
        ((raw["hit"] == 1) | (raw["hit"] == 2))
        & (raw["sensor_id"] < 8)
        & np.isfinite(a).all(axis=1)
        & np.isfinite(b).all(axis=1)
        & (depth >= 0.15)
        & (depth <= 0.75)
        & (length > 0)
    )
    ids = np.flatnonzero(valid)
    rr = raw[ids].copy()
    shift = a[valid] + delta[valid] * (0.15 / depth[valid])[:, None]
    selfhit = rr["hit"] == 2
    clipped = b[valid] - delta[valid] / length[valid, None] * 0.025
    for j, axis in enumerate("xyz"):
        rr[axis][selfhit] = clipped[selfhit, j]
    rr["hit"][selfhit] = 0
    keep = (np.linalg.norm(points(rr) - shift, axis=1) >= 0.05) & (
        length[valid] - 0.025 > 0.15 * length[valid] / depth[valid]
    )
    rr = rr[keep]
    ids = ids[keep]
    for j, axis in enumerate("xyz"):
        rr["origin_" + axis] = shift[keep, j]
    if any(not np.array_equal(rr[key], filtered[key]) for key in filtered.dtype.names):
        raise ValueError(
            "Reconstructed raw-row identities do not match the retained filtered cloud"
        )
    return ids


def statistics(vals):
    if not len(vals):
        return None
    p = np.percentile(np.asarray(vals), [0, 25, 50, 75, 90, 99, 100])
    return dict(zip(("min", "p25", "p50", "p75", "p90", "p99", "max"), map(float, p)))


def write_rows(path, rows):
    with gzip.GzipFile(str(path), "wb", mtime=0) as f:
        for row in rows:
            f.write(
                (
                    json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
                ).encode()
            )


def evaluate(root, tag, targets=(16937,), *, packet_directory=None, output_directory=None):
    b = root / STUDY
    old = packet_directory or b / "612_round8/h4/g5_actual"
    out = output_directory or b / "612_round9/i5/chords"
    out.mkdir(exist_ok=True, parents=True)
    prior = read(old / (tag + ".json"))
    records = []
    summaries = []
    case, arc, _ = archive_case(root, tag)
    adapter = next(
        (case / "baseline/fixed/runtime/logs").glob("*/*/run/valid_interval_rays.jsonl")
    )
    if sha(arc) != prior["archive_sha256"] or sha(adapter) != prior["adapter_sha256"]:
        raise ValueError("Original G5 source mismatches retained identity")
    adapted = [json.loads(l) for l in adapter.read_bytes().splitlines() if l.strip()]
    cells = {f: replay.COORDS[f] for f in targets}
    with ZipFile(arc) as z, open_bag(z.read("run/geometry_observations.bag")) as bag:
        cfg = {
            k.split("/")[-1]: v
            for k, v in native_parameters(
                z.read("logs/controlled.log").decode(errors="replace")
            ).items()
        }
        guard = cfg["ray_endpoint_guard_distance"]
        offset = cfg["ray_free_start_range"]
        step = cfg["ray_step"]
        for ses in prior["sessions"]:
            begin, end = ses["begin_ns"], ses["end_ns"]
            pairs, sources = token_packets(bag, begin, end)
            baseline = old / ses["writers"]
            ref = set()
            actual = set()
            if sha(baseline) != ses["writers_sha256"]:
                raise ValueError("Historical per-ray identity changed")
            with gzip.open(baseline, "rt") as f:
                for r in json.load(f):
                    if r["mode"] == "exact_dda" and r["state_flags"] & 1:
                        ref.add(
                            (
                                r["packet_stamp_ns"],
                                r["source_stamp_ns"],
                                r["head"],
                                r["adapted_row"],
                            )
                        )
            seen = set()
            source_records = []
            for rec in adapted:
                t = rec["input_stamp_ns"]
                rk = (t, rec["input_sha256"])
                fk = (t, rec.get("output_sha256"))
                if (
                    not begin <= t <= end
                    or rec.get("status") != "published"
                    or rk not in sources
                    or rk not in pairs[RAW]
                    or fk not in pairs[FILTERED]
                ):
                    continue
                raw, flt = pairs[RAW][rk], pairs[FILTERED][fk]
                mapping = None
                for head, stamp in sources[rk].items():
                    if not begin <= stamp <= t or (head, stamp) in seen:
                        continue
                    seen.add((head, stamp))
                    ids = np.flatnonzero(
                        (flt["sensor_id"] == head)
                        & (
                            flt["source_stamp_sec"].astype(np.int64) * 10**9
                            + flt["source_stamp_nsec"]
                            == stamp
                        )
                    )
                    raw_ids = np.flatnonzero(
                        (raw["sensor_id"] == head)
                        & (
                            raw["source_stamp_sec"].astype(np.int64) * 10**9
                            + raw["source_stamp_nsec"]
                            == stamp
                        )
                        & (raw["hit"] > 0)
                    )
                    for flat, centre in cells.items():
                        aa = points(flt[ids], "origin_").astype(float)
                        bb = points(flt[ids]).astype(float)
                        length = np.linalg.norm(bb - aa, axis=1)
                        raw_a = points(raw[raw_ids], "origin_")
                        raw_b = points(raw[raw_ids])
                        pre, post, physical = intersect_segments(raw_a, raw_b, centre)
                        early, late, adapter_length = intersect_segments(aa, bb, centre)
                        lim = length - guard * (flt["hit"][ids] != 0)
                        lo, hi, eligible = intersect_segments(
                            aa, bb, centre, offset, lim
                        )
                        valid = (length >= cfg["ray_min_valid_range"]) & (
                            length <= cfg["ray_max_valid_range"]
                        )
                        eligible[~valid] = 0
                        if not np.any(physical) and not np.any(adapter_length):
                            continue
                        if mapping is None:
                            mapping = source_row_map(raw, flt, rec["source_transforms"])
                        back = {int(mapping[gid]): j for j, gid in enumerate(ids)}
                        rawpos = {int(gid): i for i, gid in enumerate(raw_ids)}
                        crossing = set(map(int, raw_ids[physical > 0])) | set(
                            map(int, mapping[ids[adapter_length > 0]])
                        )
                        for ri in sorted(crossing):
                            i = rawpos[ri]
                            j = back.get(ri)
                            gid = int(ids[j]) if j is not None else None
                            e = 0.0 if j is None else eligible[j]
                            opt = 0.0 if j is None else adapter_length[j]
                            has_free_span = bool(e > 0)
                            native = False
                            near_removed = None
                            self_removed = None
                            if j is not None:
                                direction = np.subtract(raw_b[i], raw_a[i], dtype=float)
                                direction /= np.linalg.norm(direction)
                                near_range = float((aa[j] - raw_a[i]) @ direction)
                                end_range = float((bb[j] - raw_a[i]) @ direction)
                                near_removed = (
                                    float(
                                        np.clip(near_range - pre[i], 0.0, physical[i])
                                        * 1000
                                    )
                                    if physical[i] > 0
                                    else 0.0
                                )
                                self_removed = (
                                    float(
                                        np.clip(post[i] - end_range, 0.0, physical[i])
                                        * 1000
                                    )
                                    if physical[i] > 0 and raw["hit"][ri] == 2
                                    else 0.0
                                )
                            if has_free_span:
                                at = offset
                                while at < lim[j]:
                                    pos = aa[j] + (bb[j] - aa[j]) * (at / length[j])
                                    idx = np.copysign(
                                        np.floor(
                                            np.abs((pos - replay.LO) / replay.RES) + 0.5
                                        ),
                                        (pos - replay.LO) / replay.RES,
                                    ).astype(int)
                                    if np.array_equal(
                                        idx, np.unravel_index(flat, replay.SHAPE)
                                    ):
                                        native = True
                                        break
                                    at += step
                                if flat == 16937:
                                    actual.add((t, stamp, head, gid))
                            source_records.append(
                                dict(
                                    tag=tag,
                                    token=ses["token"],
                                    flat=flat,
                                    centre_m=centre.tolist(),
                                    fused_ns=t,
                                    source_ns=stamp,
                                    head=int(head),
                                    raw_sha256=rk[1],
                                    adapted_sha256=fk[1],
                                    raw_row=ri,
                                    adapted_row=gid,
                                    physical_hit_type=int(raw["hit"][ri]),
                                    raw_origin_m=raw_a[i].tolist(),
                                    raw_endpoint_m=raw_b[i].tolist(),
                                    filtered_origin_m=aa[j].tolist()
                                    if j is not None
                                    else None,
                                    filtered_endpoint_m=bb[j].tolist()
                                    if j is not None
                                    else None,
                                    physical_chord_mm=float(physical[i] * 1000.0),
                                    physical_entry_range_m=float(pre[i])
                                    if physical[i] > 0
                                    else None,
                                    physical_exit_range_m=float(post[i])
                                    if physical[i] > 0
                                    else None,
                                    retained_after_optical_near_and_self_clip_mm=float(
                                        opt * 1000.0
                                    ),
                                    eligible_free_mm=float(e * 1000.0),
                                    additional_map_guard_m=float(
                                        guard * (flt["hit"][gid] != 0)
                                    )
                                    if j is not None
                                    else None,
                                    valid_entry_from_adapted_origin_m=float(lo[j])
                                    if has_free_span
                                    else None,
                                    valid_exit_from_adapted_origin_m=float(hi[j])
                                    if has_free_span
                                    else None,
                                    endpoint_guard_overlap_mm=float(
                                        max(0.0, opt - e) * 1000.0
                                    ),
                                    optical_near_plane_overlap_mm=near_removed,
                                    self_clip_overlap_mm=self_removed,
                                    raw_to_adapted_chord_difference_including_float32_mm=float(
                                        (physical[i] - opt) * 1000
                                    ),
                                    native25_lattice_writes=native,
                                    L_mm_accepted=[
                                        L for L in THRESHOLDS_MM if qualifies(e, L)
                                    ],
                                )
                            )
            if 16937 in targets and ref != actual:
                raise ValueError(
                    "Positive chord rows differ from exact A–W physical identities"
                )
            if len(seen) != ses["head_frames"]:
                raise ValueError("Token/session source coverage changed")
            for flat in cells:
                rr = [r for r in source_records if r["flat"] == flat]
                positive = [r for r in rr if r["eligible_free_mm"] > 0]
                summaries.append(
                    dict(
                        tag=tag,
                        token=ses["token"],
                        flat=flat,
                        original_bag_window_ns=[begin, end],
                        authenticated_head_frames=len(seen),
                        raw_packets=ses["raw_token_payloads"],
                        geometric_rows=len(rr),
                        positive_free_rows=len(positive),
                        map_rejected_missing_source_pairs=ses["missing_adapter_pairs"],
                        physical_chord_mm_among_L0=statistics(
                            [r["physical_chord_mm"] for r in positive]
                        ),
                        eligible_free_mm_among_L0=statistics(
                            [r["eligible_free_mm"] for r in positive]
                        ),
                        physical_chord_all_rows_mm=statistics(
                            [r["physical_chord_mm"] for r in rr]
                        ),
                        per_minimum_chord=[
                            dict(
                                L_mm=L,
                                rows=sum(L in r["L_mm_accepted"] for r in rr),
                                head_frames=len(
                                    {
                                        (r["head"], r["source_ns"])
                                        for r in rr
                                        if L in r["L_mm_accepted"]
                                    }
                                ),
                                fused_packets=len(
                                    {
                                        r["fused_ns"]
                                        for r in rr
                                        if L in r["L_mm_accepted"]
                                    }
                                ),
                            )
                            for L in THRESHOLDS_MM
                        ],
                        native25_lattice_rows=sum(
                            r["native25_lattice_writes"] for r in rr
                        ),
                        observed_hit_kind_counts=dict(
                            Counter(r["physical_hit_type"] for r in positive)
                        ),
                        raw_archive_sha256=prior["archive_sha256"],
                        adapter_sha256=sha(adapter),
                    )
                )
            records.extend(source_records)
    receipt = out / (tag + "_chords.jsonl.gz")
    write_rows(receipt, records)
    save_json(
        out / (tag + ".json"),
        dict(
            sessions=summaries,
            ray_receipt=receipt.name,
            ray_receipt_sha256=sha(receipt),
            deployed_lattice_m=step,
            endpoint_guard_m=guard,
            ray_free_start_m=offset,
            semantics="Physical camera-to-finite-return chord is intersected separately from the accepted adapted near-plane-to-free-stop chord. Positive length is necessary at L=0. L>0 is a minimum Euclidean length inside one 50mm cell, not a ray sample pitch.",
        ),
    )
    print(
        tag,
        [
            (r["flat"], r["positive_free_rows"], r["eligible_free_mm_among_L0"])
            for r in summaries
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument(
        "--tags", nargs="+", default=["c617g5finalclutter" + str(i) for i in (1, 2, 3)]
    )
    p.add_argument("--flat", type=int, nargs="+", default=[16937])
    a = p.parse_args()
    for tag in a.tags:
        evaluate(a.workspace, tag, a.flat)
