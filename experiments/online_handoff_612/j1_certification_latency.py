"""Join a directed certification to its own native learned-GCDF worker requests."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag, replay
from calibrate_tracking_envelope import save_json, sha
from monitor_grid_replay import GRID, states_from_grid
from oracle_exploration import STUDY, read
from oracle_path import lattice
from slow_motion_attribution import archive_case


def batch_hashes(start, goal, state):
    occupied = replay.COORDS[np.flatnonzero(state == 2)]
    poses = lattice(start, goal)
    if not len(occupied):
        return []
    hashes = []
    count = len(occupied) * len(poses)
    for first in range(0, count, 8000):
        ids = np.arange(first, min(first + 8000, count))
        pairs = np.column_stack(
            (occupied[ids % len(occupied)], poses[ids // len(occupied)])
        )
        hashes.append(hashlib.sha256(pairs.astype("<f4").tobytes()).hexdigest())
    return hashes


def audit_window(root, evidence):
    document = read(evidence)
    tag = document["tag"]
    events = [
        e for e in document["observed_return_events"] if e["event"] == "certification"
    ]
    if not events:
        return []
    case, archive, _ = archive_case(root, tag)
    log = next(
        (case / "baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime").glob(
            "*/cdf_input_domain.jsonl"
        )
    )
    with log.open() as stream:
        worker = [json.loads(line) for line in stream if line.strip()]
    results = {r["sequence"]: r for r in worker if r["event"] == "result"}
    queries = [
        r for r in worker if r["event"] == "request" and r["sequence"] in results
    ]
    maps = {}
    required = {(e["map_ns"], e["map_sha256"]) for e in events if e.get("map_sha256")}
    with (
        ZipFile(archive) as z,
        open_bag(z.read("run/geometry_observations.bag")) as bag,
    ):
        stamps = {t for t, _ in required}
        for _, msg, _ in bag.read_messages(topics=[GRID]):
            stamp = msg.header.stamp.to_nsec()
            if stamp in stamps:
                state = states_from_grid(msg)
                identity = (stamp, hashlib.sha256(state.tobytes()).hexdigest())
                if identity in required:
                    maps[identity] = state
                    if len(maps) == len(required):
                        break
    records = []
    for i, event in enumerate(events):
        wall_end = event["wall_s"]
        wall_start = wall_end - event["elapsed_wall_s"]
        record = dict(
            tag=tag,
            attempt=i + 1,
            token=event["token"],
            result=event["reason"],
            elapsed_ms=event["elapsed_wall_s"] * 1000,
            map_stamp_ns=event["map_ns"],
            map_sha256=event.get("map_sha256"),
            handoff_file_sha256=sha(evidence),
            worker_log_sha256=sha(log),
            archive_sha256=document["archive_sha256"],
        )
        records.append(record)
        state = maps.get((event["map_ns"], event.get("map_sha256")))
        if state is None:
            record["coverage"] = "missing_native_snapshot_identity"
            continue
        expected = batch_hashes(event["q_start"], event["q_goal"], state)
        # The caller publishes after returning and reacquiring its own lock. Use a
        # small matching window and retain the signed wall differences in the output.
        window = [
            r
            for r in queries
            if wall_start - 0.05 <= r["wall_time_ns"] * 1e-9 <= wall_end + 0.1
        ]
        path = [r for r in window if r["payload_sha256"] in expected]
        record.update(expected_batches=len(expected), matched_batches=len(path))
        if not expected or [r["payload_sha256"] for r in path] != expected:
            record["coverage"] = "incomplete_or_ambiguous_direct_edge"
            continue
        last = results[path[-1]["sequence"]]
        before = (path[0]["wall_time_ns"] * 1e-9 - wall_start) * 1000
        middle = (last["wall_time_ns"] - path[0]["wall_time_ns"]) * 1e-6
        after = (wall_end - last["wall_time_ns"] * 1e-9) * 1000
        record.update(
            coverage="ordered_direct_edge_all_hashes",
            before_worker_ms=before,
            worker_window_ms=middle,
            after_worker_ms=after,
            worker_service_ms=sum(
                results[r["sequence"]]["worker_total_ms_before_result_log"]
                for r in path
            ),
            paired_queries=sum(r["pairs"] for r in path),
            worker_sequences=[r["sequence"] for r in path],
        )
    return records


def main(root):
    output = root / STUDY / "612_round10/j1"
    rows = [
        dict(cohort=cohort, **row)
        for cohort in ("i3b", "i3c", "i3b_recovery")
        for file in sorted((output / cohort).glob("*_handoffs.json"))
        for row in audit_window(root, file)
    ]
    save_json(
        output / "certification_latency.json",
        dict(
            scope="Direct edge on measured map. Worker payload and order matched exactly. Before/after are relative to elapsed duration anchored at caller event publication and include uninstrumented scheduling. Worker service sums exclude ROS transport.",
            attempts=rows,
        ),
    )
    if rows:
        with (output / "certification_latency.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f, list(dict.fromkeys(k for row in rows for k in row))
            )
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    main(parser.parse_args().workspace.resolve())
