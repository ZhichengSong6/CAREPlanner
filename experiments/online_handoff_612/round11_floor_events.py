"""Check each sub-5 mm measured witness against the two bracketing native maps."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag, replay
from calibrate_tracking_envelope import sha
from monitor_grid_replay import GRID, states_from_grid
from score_hard_floor import HARD_FLOOR_M, POINT_GRID, states_from_point_grid
from slow_motion_attribution import archive_case


def extract_witnesses(data):
    floor = np.asarray(data["distances_m"])
    link = floor.argmin(axis=1)
    frame = np.flatnonzero(floor[np.arange(len(link)), link] < HARD_FLOOR_M)
    cells = data["nearest_cells"][frame, link[frame]]
    return frame, link[frame], cells


def bracket(source_stamps, source_sequences, measured, prev_stamps, prev_sequences):
    """At identical source times the native join uses the last sequence."""
    stamps = np.asarray(source_stamps, dtype=np.int64)
    seq = np.asarray(source_sequences, dtype=np.int64)
    measured = np.asarray(measured, dtype=np.int64)
    if len(stamps) == 0 or np.any(np.diff(stamps) < 0):
        raise ValueError("Missing or unsorted grid stamps")
    before = np.searchsorted(stamps, measured, side="right") - 1
    if (
        np.any(before < 0)
        or not np.array_equal(stamps[before], prev_stamps)
        or not np.array_equal(seq[before], prev_sequences)
    ):
        raise ValueError("Witness does not reference the previous native map")
    after = np.searchsorted(stamps, measured, side="right")
    # Apply the same last-sequence tie break to the first subsequent timestamp.
    iq = after < len(stamps)
    after[iq] = np.searchsorted(stamps, stamps[after[iq]], side="right") - 1
    return before, after


def corroborate(root, folder):
    tag = folder.name
    summary = json.loads((folder / (tag + "_summary.json")).read_bytes())
    _, archived, _ = archive_case(root, tag)
    physical = folder / (tag + "_physical.npz")
    if (
        sha(physical) != summary["measured_evidence_sha256"]
        or sha(archived) != summary["archive_sha256"]
    ):
        raise ValueError("Mismatched physical evidence or archive")
    result = dict(
        tag=tag,
        archive_sha256=summary["archive_sha256"],
        physical_sha256=summary["measured_evidence_sha256"],
        grid_topic=summary["physical_grid_topic"],
        floor_mm=HARD_FLOOR_M * 1000,
        hard_floor_frames=summary["below_h_frames"],
        hard_floor_bouts=summary["below_h_episodes"],
    )
    with np.load(physical, allow_pickle=False) as data:
        frames, links, cells = extract_witnesses(data)
        if len(frames) != summary["below_h_frames"]:
            raise ValueError("Measured frames do not match the reported physical audit")
        if not len(frames):
            return dict(result, both_unknown_frames=0, episodes=[])
        inside = np.all((cells >= 0) & (cells < np.asarray(replay.SHAPE)), axis=1)
        flat = np.full(len(cells), -1)
        flat[inside] = np.ravel_multi_index(cells[inside].T, replay.SHAPE)
        distinct = np.unique(flat[inside])
        topic = summary["physical_grid_topic"]
        decoder = {GRID: states_from_grid, POINT_GRID: states_from_point_grid}[topic]
        maps = {}
        with ZipFile(archived) as archive, open_bag(
            archive.read("run/geometry_observations.bag")
        ) as bag:
            for _, msg, _ in bag.read_messages(topics=[topic]):
                key = (msg.header.stamp.to_nsec(), int(msg.header.seq))
                values = decoder(msg)[distinct]
                if key in maps and not np.array_equal(maps[key], values):
                    raise ValueError("Conflicting witness cells at one map identity")
                maps[key] = values
        keys = sorted(maps)
        stamps, seqs = map(np.array, zip(*keys))
        states = np.stack([maps[key] for key in keys])
        measured = data["t_ns"][frames]
        before, after = bracket(
            stamps,
            seqs,
            measured,
            data["map_stamp_ns"][frames],
            data["map_seq"][frames],
        )
        if np.any(states[before[inside], np.searchsorted(distinct, flat[inside])] != 0):
            raise ValueError(
                "The scored UNKNOWN witness was known in its own native map"
            )
        subsequent = np.full(len(frames), -1)  # No next map in this archive.
        next_exists = after < len(stamps)
        eligible = next_exists & inside
        subsequent[eligible] = states[
            after[eligible], np.searchsorted(distinct, flat[eligible])
        ]
        subsequent[
            ~inside
        ] = -2  # Outside the raster is always UNKNOWN under the contract.
        names = data["links"][links]
        distances_mm = data["distances_m"][frames, links] * 1000

        def evidence(i):
            next_i = after[i]
            return dict(
                link=str(names[i]),
                cell=cells[i].tolist(),
                distance_mm=float(distances_mm[i]),
                measured_ns=int(measured[i]),
                previous_map_ns=int(stamps[before[i]]),
                next_map_ns=int(stamps[next_i]) if next_exists[i] else None,
                next_cell_state={
                    -2: "outside",
                    -1: "missing",
                    0: "unknown",
                    1: "known_free",
                    2: "occupied",
                }[subsequent[i]],
            )

        parts = np.split(
            np.arange(len(frames)), np.flatnonzero(np.diff(frames) != 1) + 1
        )
        result.update(
            both_unknown_frames=int((subsequent == 0).sum()),
            known_on_next_frames=int((subsequent > 0).sum()),
            without_next_map_frames=int((subsequent == -1).sum()),
            outside_grid_frames=int((subsequent == -2).sum()),
            unique_raster_witnesses=distinct.tolist(),
            worst=evidence(int(np.argmin(distances_mm))),
            episodes=[
                dict(
                    first_ns=int(measured[part[0]]),
                    last_ns=int(measured[part[-1]]),
                    frames=len(part),
                    same_unknown_on_both=int((subsequent[part] == 0).sum()),
                    links=np.unique(names[part]).tolist(),
                    worst=evidence(part[np.argmin(distances_mm[part])]),
                )
                for part in parts
            ],
        )
    result["meaning"] = (
        "Latest map at the measured pose determines S2. The next published map is "
        "independent retrospective corroboration of the same cell state. Snapshots "
        "do not resolve an unrecorded transition between their source stamps."
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("metrics", type=Path, nargs="+")
    args = p.parse_args()
    for folder in args.metrics:
        out = folder / "bracketing_map_evidence.json"
        out.write_text(json.dumps(corroborate(args.root, folder), indent=2) + "\n")
