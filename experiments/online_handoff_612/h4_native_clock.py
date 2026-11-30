"""Recover packet-authenticated head exposure clocks relative to each native H4 starting map."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from audit_mount_envelope import open_bag
from audit_oracle_target_rays import RAW, FILTERED, PROVENANCE
from calibrate_tracking_envelope import save_json, sha
from oracle_exploration import STUDY, read
from oracle_source_clock import ExposureClock
from slow_motion_attribution import archive_case


def extract(root, item, out, *, recording_end_ros_ns=None):
    tag = item["tag"]
    case, arc, _ = archive_case(root, tag)
    report = read(case / "baseline/runs" / (tag + ".json"))
    anchor = int(item["grid_header_ns"])
    task_end = int(report["result"]["benchmark_window"]["end_ros_ns"])
    end = task_end if recording_end_ros_ns is None else int(recording_end_ros_ns)
    if end < task_end:
        raise ValueError("Extended recording ends before the task clock")
    acq = next(
        (case / "baseline/fixed/runtime/logs").glob("*/*/run/valid_interval_rays.jsonl")
    )
    filtered = {}
    for line in acq.read_bytes().splitlines():
        rec = json.loads(line)
        if rec.get("status") == "published" and anchor <= rec["input_stamp_ns"] <= end:
            filtered[(rec["input_stamp_ns"], rec["input_sha256"])] = rec[
                "output_sha256"
            ]
    src = {}
    raw = set()
    adapted = set()
    with ZipFile(arc) as z, open_bag(z.read("run/geometry_observations.bag")) as bag:
        for topic, msg, _ in bag.read_messages(topics=[PROVENANCE, RAW, FILTERED]):
            if topic == PROVENANCE:
                p = json.loads(msg.data)
                t = int(p["fused_stamp_sec"]) * 10**9 + int(p["fused_stamp_nsec"])
                if anchor <= t <= end:
                    src[(t, p["ray_data_sha256"])] = [
                        (
                            h["sensor_id"],
                            int(h["source_stamp_sec"]) * 10**9
                            + int(h["source_stamp_nsec"]),
                        )
                        for h in p["sources"]
                    ]
            else:
                t = msg.header.stamp.to_nsec()
                if anchor <= t <= end:
                    (raw if topic == RAW else adapted).add(
                        (t, hashlib.sha256(msg.data).hexdigest())
                    )
    rows = []
    seen = set()
    no_match = []
    for key, adapted_hash in sorted(filtered.items()):
        t, raw_hash = key
        if key not in src or key not in raw or (t, adapted_hash) not in adapted:
            no_match.append([t, raw_hash, adapted_hash])
            continue
        for sid, p in src[key]:
            if p <= anchor or p > t or p >= end or (sid, p) in seen:
                continue
            seen.add((sid, p))
            rows.append(
                dict(
                    head=int(sid),
                    physical_stamp_ns=p,
                    fused_stamp_ns=t,
                    input_sha256=raw_hash,
                    adapted_sha256=adapted_hash,
                    relative_ns=p - anchor,
                )
            )
    heads = [
        [
            r["relative_ns"] * 1e-9
            for r in sorted(rows, key=lambda x: x["relative_ns"])
            if r["head"] == i
        ]
        for i in range(8)
    ]
    duration = (end - anchor) * 1e-9
    clock = ExposureClock(duration, heads)
    doc = dict(
        tag=tag,
        archive_sha256=item["archive_sha256"],
        map_sha256=item["map_state_sha256"],
        map_origin_ros_ns=anchor,
        window_end_ros_ns=end,
        cycle_seconds=duration,
        head_exposure_seconds=heads,
        max_gap_s=clock.max_gap,
        head_counts=list(map(len, heads)),
        adapter_receipt_sha256=sha(acq),
        unique_raw_and_adapted_pairs=len(filtered) - len(no_match),
        unmatched_pairs=no_match,
        presented_native_pairs=len(filtered),
        head_source_identities=rows,
        source="Only matching native fusion, provenance, input cloud and filtered cloud identities qualify. Actual head times are relative to the exact source grid. Repetition is explicit beyond the captured interval.",
    )
    if recording_end_ros_ns is not None:
        doc["task_window_end_ros_ns"] = task_end
        doc["post_task_clock_s"] = (end - task_end) * 1.0e-9
    save_json(out / (tag + ".json"), doc)
    print(tag, doc["head_counts"], len(no_match), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    a = p.parse_args()
    d = a.workspace / STUDY / "612_round8/h4"
    for fn in ("source_height_clutter.json", "source_baseline.json"):
        for item in read(d / fn)["source_windows"]:
            extract(a.workspace, item, d / "source_clocks")
