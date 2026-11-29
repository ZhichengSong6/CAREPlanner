#!/usr/bin/env python3
"""Replay accepted physical sensor-head exposure times, independent of all ray values."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag
from oracle_exploration import PROVENANCE, STUDY, read, write


class ExposureClock:
    def __init__(self, duration, heads):
        self.duration = float(duration)
        self.heads = [np.asarray(v, dtype=float) for v in heads]
        if len(heads) != 8 or any(
            not len(h) or min(h) < 0 or max(h) >= self.duration for h in self.heads
        ):
            raise ValueError("Incomplete physical head clock")
        self.max_gap = max(
            float(np.max(np.diff(np.r_[h, h[0] + self.duration]))) for h in self.heads
        )

    def events(self, start, end):
        result = {}
        for cycle in range(int(start // self.duration), int(end // self.duration) + 1):
            offset = cycle * self.duration
            for sid, head in enumerate(self.heads):
                low = np.searchsorted(head, start - offset + 1e-10, side="right")
                hi = np.searchsorted(head, end - offset + 1e-10, side="right")
                for epoch in head[low:hi]:
                    actual = min(end, float(epoch + offset))
                    result.setdefault(actual, []).append(sid)
        return result

    def settle_until(self, start, minimum_hold_s=0.0):
        # Acquisition and the original task hold overlap at the stopped pose.
        if minimum_hold_s < 0:
            raise ValueError("Negative endpoint hold")
        latest = start + minimum_hold_s
        for head in self.heads:
            cycle = int(start // self.duration)
            i = np.searchsorted(
                head, start - cycle * self.duration + 1e-10, side="right"
            )
            if i == len(head):
                i = 0
                cycle += 1
            latest = max(latest, cycle * self.duration + float(head[i]))
        return latest


def extract(root, out, tag):
    info = read(out / tag / "validation.json")
    lo, hi = info["snapshot_window_ros_ns"]
    rt = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
    adapter = next(rt.glob("logs/c5_5_vbc_gcdf_regime/*/run/valid_interval_rays.jsonl"))
    import json

    inputs = {
        (r["input_stamp_ns"], r["input_sha256"])
        for r in map(json.loads, adapter.read_text().splitlines())
        if r["status"] == "published" and r["input_stamp_ns"] <= hi
    }
    frames = [set() for _ in range(8)]
    seen = set()
    with ZipFile(info["archive"]) as z, open_bag(
        z.read("run/geometry_observations.bag")
    ) as bag:
        for _, m, _ in bag.read_messages(topics=[PROVENANCE]):
            packet = json.loads(m.data)
            stamp = int(packet["fused_stamp_sec"]) * 10**9 + int(
                packet["fused_stamp_nsec"]
            )
            key = stamp, packet["ray_data_sha256"]
            if key not in inputs:
                continue
            seen.add(key)
            for h in packet["sources"]:
                phys = int(h["source_stamp_sec"]) * 10**9 + int(h["source_stamp_nsec"])
                if lo < phys < hi:
                    frames[int(h["sensor_id"])].add(phys)
    if inputs != seen:
        raise ValueError("An actual source identity is missing")
    duration = (hi - lo) * 1e-9
    heads = [[(u - lo) * 1e-9 for u in sorted(s)] for s in frames]
    clock = ExposureClock(duration, heads)
    record = dict(
        tag=tag,
        scene=info["scene"],
        bag_sha256=info["bag_sha256"],
        source_window_ros_ns=[lo, hi],
        cycle_seconds=duration,
        head_exposure_seconds=heads,
        first_all_head_observation_seconds=clock.settle_until(0.0),
        maximum_per_head_gap_s=clock.max_gap,
        source_counts=[len(a) for a in heads],
        hypothesis="Repeat this original window's physical per-head accepted-source timing. Perspective rays assimilate at physical time in the offline oracle. Compute and ROS transport delay are excluded from trajectory duration.",
    )
    write(out / tag / "exposure_clock.json", record)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    a = p.parse_args()
    root = a.workspace.resolve()
    out = root / STUDY / "612_round7/g4"
    for t in ("c616f2empty1", "c616f2clutter1"):
        r = extract(root, out, t)
        print(t, r["source_counts"], r["maximum_per_head_gap_s"], flush=True)
