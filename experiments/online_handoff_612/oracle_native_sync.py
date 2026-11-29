#!/usr/bin/env python3
"""Bound map input identity per native revision without consulting observed voxel labels."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from oracle_exploration import INF, STUDY, WINDOWS, csv_file, read, write

TRACE = re.compile(
    rb"\[TRACKING_GRID_STAGE\] source_ns=(\d+) revision=(\d+) entered_mono_ns=\d+ acquired_mono_ns=\d+ send_mono_ns=\d+"
)


def revisions(path):
    mapping = defaultdict(set)
    for m in TRACE.finditer(path.read_bytes()):
        mapping[int(m[1])].add(int(m[2]))
    return mapping


def aggregate_by_revision(rev, lower, upper):
    """At most one input can be written per increment; timers also increment revisions."""
    ordered = sorted(set(r for r in rev if r >= 0))
    bins = {r: [] for r in ordered}
    for i, r in enumerate(rev):
        if r >= 0:
            bins[r].append(i)
    lo = [max(lower[i] for i in bins[r]) for r in ordered]
    hi = [min(upper[i] for i in bins[r]) for r in ordered]
    for j in range(1, len(ordered)):
        lo[j] = max(lo[j], lo[j - 1])
        hi[j] = min(hi[j], hi[j - 1] + ordered[j] - ordered[j - 1])
    for j in range(len(ordered) - 2, -1, -1):
        lo[j] = max(lo[j], lo[j + 1] - (ordered[j + 1] - ordered[j]))
        hi[j] = min(hi[j], hi[j + 1])
    if any(l > h for l, h in zip(lo, hi)):
        raise ValueError(
            "Native evidence would require more input callbacks than map writes"
        )
    return {r: (l, h) for r, l, h in zip(ordered, lo, hi)}


def audit(workspace, out, tag):
    d = out / tag
    validation = read(d / "validation.json")
    runtime = workspace / ".runtime_tmp" / tag / "baseline/fixed/runtime"
    with np.load(d / "causal_inputs.npz") as f:
        heads, offsets, ids, reference, raw_counts = [
            f[n]
            for n in (
                "source_header",
                "offsets",
                "predicted_cells",
                "native_snapshots",
                "native_counter",
            )
        ]
    if np.any(np.diff(heads) < 0):
        raise ValueError("Nonmonotone adapter source stamps")
    with np.load(d / "cells.npz") as f:
        prior = f["initial_prior"]
    info = list(csv.DictReader((d / "snapshots.csv").open()))
    times = np.asarray([int(row["stamp_ns"]) for row in info], np.int64)
    # Prefer the uncorrupted ROS native stdout stream, also union its packed fallback.
    rosouts = list(runtime.glob("outputs/cdf_model_ab/*_ros_logs/*/rosout.log"))
    by_time = defaultdict(set)
    for p in {x.resolve() for x in rosouts}:
        for t, rr in revisions(p).items():
            by_time[t] |= rr
    ages = []
    with ZipFile(validation["archive"]) as z:
        for m in TRACE.finditer(z.read("logs/controlled.log")):
            by_time[int(m[1])].add(int(m[2]))
        for l in z.read("run/e3_summary.csv").decode().splitlines()[1:]:
            t, raw = l.split(",", 1)
            c = int(re.search(r"\bray_packet_count=(\d+)", raw)[1])
            age = float(re.search(r"\bobservation_age_s=([^ ]+)", raw)[1])
            if c > 0 and c <= len(heads) and np.isfinite(age):
                # ROS clock is quantized to milliseconds; subtract a microsecond
                # for decimal age formatting. Every processed input has its own
                # distinct publication (equal stamp retransmissions count twice).
                ages.append((int(heads[c - 1] + np.floor(1e9 * age) - 1000), c))
    rev = np.array(
        [next(iter(by_time[t])) if len(by_time[t]) == 1 else -1 for t in times], int
    )
    lower = []
    upper = []
    ages.sort()
    age_t = np.array([v[0] for v in ages], np.int64)
    age_count = (
        np.minimum.accumulate([x[1] for x in reversed(ages)])[::-1] if ages else []
    )
    for t in times:
        k = np.searchsorted(heads, t, side="right")
        c = np.searchsorted(raw_counts[:, 0], t, side="right")
        lower.append(int(raw_counts[c - 1, 1]) if c else 0)
        j = int(np.searchsorted(age_t, t, side="left"))
        upper.append(min(int(k), int(age_count[j]) if j < len(age_count) else int(k)))
    grouped = aggregate_by_revision(rev, lower, upper)
    first_t = {r: int(times[rev == r][0]) for r in grouped}
    # Never use voxel labels to infer an input count. When native identities
    # remain unknown we report lower/upper possible errors, including cells
    # whose partial evidence can legitimately appear on either side of a write.
    counts = np.zeros(len(prior), np.int32)
    cursor = 0
    proven = prior.copy()
    result = []
    for i, (t, r) in enumerate(zip(times, rev)):
        earliest = first_t[r] if r in grouped else t
        eligible = int(np.searchsorted(heads, earliest, side="right"))
        lo, hi = grouped.get(r, (lower[i], upper[i]))
        hi = min(hi, eligible)
        if cursor > eligible:
            counts.fill(0)
            cursor = 0
        while cursor < eligible:
            counts[ids[offsets[cursor] : offsets[cursor + 1]]] += 1
            cursor += 1
        if lo > hi:
            raise ValueError("Inconsistent native callback/identity evidence")
        proven |= counts > eligible - lo
        possible = prior | ((counts > 0) if hi else False)
        if np.any(proven & ~possible):
            raise ValueError("Impossible ordered support")
        actual = np.unpackbits(reference[i])[: len(prior)] != 0
        disputed = int(np.sum((proven & ~actual) | (actual & ~possible)))
        undecidable = int(np.sum(possible & ~proven))
        result.append(
            dict(
                stamp_ns=int(t),
                native_seq=int(info[i]["native_seq"]),
                native_revision=int(r) if r >= 0 else None,
                processed_packet_low=int(lo),
                processed_packet_high=int(hi),
                possible_emitted=eligible,
                covered_by_guaranteed_or_excluded_cells=len(prior) - undecidable,
                known_uncertain_cells=undecidable,
                minimum_disagreements=disputed,
                maximum_disagreements=disputed + undecidable,
                minimum_agreement=1 - (disputed + undecidable) / len(prior),
                maximum_agreement=1 - disputed / len(prior),
            )
        )
    csv_file(d / "native_receipt_snapshots.csv", result)
    exact = [
        q for q in result if q["processed_packet_low"] == q["processed_packet_high"]
    ]
    uncertain = [q for q in result if q["minimum_agreement"] < 0.99]
    note = dict(
        tag=tag,
        snapshots=len(result),
        grid_revision_joined=int(sum(rev >= 0)),
        distinct_revisions=len(grouped),
        exact_native_packet_count_frames=len(exact),
        minimum_agreement_lower_bound_all=min(q["minimum_agreement"] for q in result),
        minimum_agreement_lower_bound_when_count_exact=min(
            (q["minimum_agreement"] for q in exact), default=None
        ),
        frames_with_independent_99_percent_lower_bound=len(result) - len(uncertain),
        largest_certain_disagreement=max(q["minimum_disagreements"] for q in result),
        frames_without_independent_99_percent_lower_bound=uncertain,
        semantics="Count bounds use source headers, native E3 cumulative completed-packet counter, observation age, and unchanged native grid revisions. Partial admission remains unresolved. Actual map cells enter only after the admissible sets are fixed.",
    )
    write(d / "native_receipt_bounds.json", note)
    return note


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    root = args.workspace.resolve()
    out = args.output or root / STUDY / "612_round7/g4"
    result = [audit(root, out, t) for t in WINDOWS]
    write(out / "native_receipt_bounds.json", result)
    for r in result:
        print(
            r["tag"],
            r["grid_revision_joined"],
            r["frames_with_independent_99_percent_lower_bound"],
            r["snapshots"],
            r["exact_native_packet_count_frames"],
            r["minimum_agreement_lower_bound_when_count_exact"],
            flush=True,
        )
