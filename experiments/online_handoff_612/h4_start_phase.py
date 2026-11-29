"""Reconstruct the physical source and reference history before each frozen H4 map."""

import argparse
from collections import Counter
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from oracle_exploration import read
from slow_motion_attribution import archive_case


def covering_samples(stamps, start, end):
    """Use the last observed source before the lower boundary, never a future source."""
    stamps = np.asarray(stamps, dtype=np.int64)
    if np.any(np.diff(stamps) < 0):
        raise ValueError("Out-of-order source samples")
    first = max(0, np.searchsorted(stamps, start, side="right") - 1)
    last = np.searchsorted(stamps, end, side="right")
    return slice(first, last)


def dataset(archive, name, start, end):
    raw = archive.read("run/" + name + ".csv")
    stamps, rows = [], []
    for row in csv.DictReader(io.StringIO(raw.decode("utf8"))):
        if name == "tracker_summary":
            row = dict(v.split("=", 1) for v in row["field.data"].split() if "=" in v)
            stamp = int(row["sample_ros_ns"])
        else:
            stamp = int(row["field.header.stamp"])
        stamps.append(stamp)
        rows.append(row)
        if stamp > end:
            break
    subset = covering_samples(stamps, start, end)
    ts = np.asarray(stamps[subset], dtype=np.int64)
    if not len(ts):
        raise ValueError("Source does not cover the initial control interval")
    chosen = rows[subset]
    sequence = [int(r["field.header.seq"]) for r in chosen if "field.header.seq" in r]
    return chosen, dict(
        member="run/" + name + ".csv",
        sha256=hashlib.sha256(raw).hexdigest(),
        samples=len(ts),
        first_ns=int(ts[0]),
        last_ns=int(ts[-1]),
        spans_initial_boundary=bool(ts[0] <= start),
        end_age_ns=int(end - ts[-1]),
        max_gap_ns=int(np.diff(ts).max()) if len(ts) > 1 else None,
        skipped_header_sequences=int(np.maximum(np.diff(sequence) - 1, 0).sum())
        if sequence
        else None,
    )


def values(rows, name):
    return np.asarray(
        [[float(r["field." + name + str(i)]) for i in range(7)] for r in rows]
    )


def audit(scene, table):
    duration = read(table)["T_settle_s"]
    results = []
    for native in scene.map_info["source_windows"]:
        _, arc, _ = archive_case(scene.root, native["tag"])
        if sha(arc) != native["archive_sha256"]:
            raise ValueError("Original physical window changed")
        end = native["grid_header_ns"]
        start = end - round(duration * 1e9)
        meta = {}
        with ZipFile(arc) as f:
            tracker, meta["tracker"] = dataset(f, "tracker_summary", start, end)
            ref, meta["reference"] = dataset(f, "low_level_reference_state", start, end)
            sensed, meta["joint_state"] = dataset(f, "joint_states", start, end)
            actuator, meta["actuator"] = dataset(
                f, "actuator_watchdog_state", start, end
            )
        rv = values(ref, "velocity")
        pos = values(ref, "position")
        modes = Counter(r["execution_state"] for r in tracker)
        sources = Counter(r["source"] for r in tracker)
        owners = Counter(r["execution_stamp_ns"] for r in tracker)
        zero = bool(np.max(abs(rv)) <= 1e-6 and np.max(np.ptp(pos, axis=0)) < 1e-12)
        duration_covered = all(r["spans_initial_boundary"] for r in meta.values())
        results.append(
            dict(
                tag=native["tag"],
                scene=scene.scene,
                archive_sha256=native["archive_sha256"],
                native_grid_ros_ns=end,
                needed_from_ros_ns=start,
                T_settle_s=duration,
                source_members=meta,
                reference_zero_and_constant=zero,
                max_reference_speed_rad_s=float(np.max(abs(rv))),
                max_reference_position_range_rad=float(np.max(np.ptp(pos, axis=0))),
                max_measured_abs_velocity_rad_s=float(
                    np.max(abs(values(sensed, "velocity")))
                ),
                max_measured_displacement_from_source_q0_rad=float(
                    np.max(abs(values(sensed, "position") - native["q"]))
                ),
                tracking_source_counts=dict(sources),
                execution_state_counts=dict(modes),
                execution_stamp_counts=dict(owners),
                actuator_mode_counts=dict(Counter(r["field.mode"] for r in actuator)),
                actuator_clk_fault_counts=dict(
                    Counter(r["field.clock_fault"] for r in actuator)
                ),
                observed_initial_zero_hold=duration_covered
                and zero
                and set(sources) == {"initial_zero_hold"}
                and set(modes) == {"HOLD"},
                has_signed_owner=all(int(k) > 0 for k in owners),
                distinction="Measured native tracker history on the original window. An initial zero hold has no signed trajectory owner; this history does not supply missing cruise-at-zero training to the online all-phase measured-start guard.",
            )
        )
    save_json(
        scene.out / scene.scene / "h2_source_preceding_history.json",
        dict(physical_table_sha256=sha(table), cases=results),
    )
    for row in results:
        print(
            row["tag"],
            row["observed_initial_zero_hold"],
            row["has_signed_owner"],
            row["tracking_source_counts"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--phase-table", type=Path, required=True)
    p.add_argument("--scene", required=True)
    a = p.parse_args()
    audit(Scene(a.workspace, a.scene), a.phase_table)
