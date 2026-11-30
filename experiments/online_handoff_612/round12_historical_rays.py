"""Recover evidence on the historical start map from the rays actually recorded."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag, replay
from oracle_exploration import native_parameters
from ray_evidence import array


RAW = "/care_planner/perception/tof_ray_observations"


def supported_cells(msg, config):
    rows = array(msg)
    origin = np.column_stack([rows["origin_" + axis] for axis in "xyz"]).astype(float)
    endpoint = np.column_stack([rows[axis] for axis in "xyz"]).astype(float)
    delta = endpoint - origin
    length = np.linalg.norm(delta, axis=1)
    valid = np.isfinite(length) & (length >= config["ray_min_valid_range"]) & (length <= config["ray_max_valid_range"])
    finite = rows["hit"][valid] != 0
    origin, endpoint, delta, length = (a[valid] for a in (origin, endpoint, delta, length))
    end = length - finite * config["ray_endpoint_guard_distance"]
    direction = delta / length[:, None]
    result = []
    for kind in (False, True):
        group = finite == kind
        step = config["ray_step"]
        distance = np.arange(config["ray_free_start_range"], config["ray_max_valid_range"], step)
        selected, sample = np.nonzero(group[:, None] & (distance < end[:, None]))
        points = origin[selected] + direction[selected] * distance[sample, None]
        if not kind:
            points = np.concatenate((points, endpoint[group]))
        result.append(set(replay.indices(points)))
    return result


def audit(archive, snapshot):
    seen = [set(), set()]
    stamps = []
    stamp_limit = snapshot["stamp_ns"]
    with ZipFile(archive) as z, open_bag(z.read("run/geometry_observations.bag")) as bag:
        cfg = native_parameters(z.read("logs/controlled.log").decode(errors="replace"))
        cfg = {name.rsplit("/", 1)[-1]: value for name, value in cfg.items()}
        for _, msg, recording in bag.read_messages(topics=[RAW]):
            if msg.header.stamp.to_nsec() > stamp_limit or recording.to_nsec() > stamp_limit:
                continue
            stamps.append(msg.header.stamp.to_nsec())
            for accumulated, cells in zip(seen, supported_cells(msg, cfg)):
                accumulated.update(cells)
    truth = set(snapshot["residual_free_ids"])
    no_return, finite = (s & truth for s in seen)
    found = finite | no_return
    return dict(
        archived_ray_packets=len(stamps), first_fused_ns=min(stamps, default=None),
        last_fused_ns=max(stamps, default=None), native_snapshot_ns=stamp_limit,
        actual_sensor_free=len(truth), recovered=len(found), unexplained=len(truth-found),
        no_return_only_within_recording=len(no_return-finite),
        finite_only_within_recording=len(finite-no_return), both_within_recording=len(finite&no_return),
        no_return_proven_lower_bound=len(no_return), finite_proven_lower_bound=len(finite),
        missing_cell_ids=sorted(truth-found),
        scope="Counts describe archived packets before the effective native snapshot. Earlier sensor updates may add another source to a currently single-source cell.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    source = json.loads(args.source.read_text())
    result = audit(source["source_archive"], source["maps"][0])
    result["archive_sha256"] = source["archive_sha256"]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
