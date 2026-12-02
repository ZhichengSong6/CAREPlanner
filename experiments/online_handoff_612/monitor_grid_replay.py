"""Rejoin the exact immutable native tracking grid used at a geometrical stop decision."""

import numpy as np
from audit_mount_envelope import open_bag, replay

GRID = "/care_planner/confidence_map/tracking_evidence"


def states_from_grid(cloud):
    versioned=(len(cloud.fields)==6 and cloud.fields[5].name=='care_snapshot_version' and cloud.fields[5].datatype==6 and cloud.fields[5].count==2 and cloud.fields[5].offset==32+cloud.fields[4].count)
    if len(cloud.fields)!=5 and not versioned:
        raise ValueError("Incomplete native tracking grid fields")
    dims = (int(cloud.height), int(cloud.width), int(cloud.fields[4].count))
    if (
        dims != tuple(replay.SHAPE)
        or cloud.header.frame_id != "base_link"
        or cloud.is_bigendian
        or (len(cloud.fields) != 5 and not versioned)
        or cloud.fields[4].name != "state"
        or cloud.fields[4].offset != 32
        or cloud.point_step != 32 + dims[2] + (8 if versioned else 0)
        or cloud.row_step != cloud.point_step * cloud.width
    ):
        raise ValueError(
            "Tracking grid metadata differs from the native row/voxel layout"
        )
    buf = np.frombuffer(cloud.data, dtype=np.uint8).reshape(
        dims[0], dims[1], cloud.point_step
    )
    hdr = np.frombuffer(buf[..., :32].copy().tobytes(), dtype="<f8").reshape(
        *dims[:2], 4
    )
    if (
        not np.allclose(
            hdr[..., 0],
            (replay.LO[0] + np.arange(dims[0]) * replay.RES)[:, None],
            rtol=0,
            atol=1e-8,
        )
        or not np.allclose(
            hdr[..., 1],
            (replay.LO[1] + np.arange(dims[1]) * replay.RES)[None, :],
            rtol=0,
            atol=1e-8,
        )
        or not np.allclose(hdr[..., 2], replay.LO[2], rtol=0, atol=1e-8)
        or not np.allclose(hdr[..., 3], replay.RES, rtol=0, atol=1e-9)
    ):
        raise ValueError("Native stop map center or raster alignment mismatch")
    state = buf[..., 32:32+dims[2]].reshape(-1).copy()
    if np.any(state > 2):
        raise ValueError("Unrecognized tracking grid cell code")
    return state


def trace_grids(z, events):
    keys = {
        (s["grid_stamp_ns"], s["grid_seq"])
        for s in events
        if s.get("grid_stamp_ns") and "grid_seq" in s
    }
    if not keys:
        return {}
    saved = {}
    with open_bag(z.read("run/geometry_observations.bag")) as bag:
        types = bag.get_type_and_topic_info().topics
        if GRID not in types:
            return {}
        for _, msg, _ in bag.read_messages(topics=[GRID]):
            key = (msg.header.stamp.to_nsec(), msg.header.seq)
            if key not in keys:
                continue
            state = states_from_grid(msg)
            if key in saved and not np.array_equal(saved[key], state):
                raise ValueError(
                    "One native tracker header identifies distinct grid states"
                )
            saved[key] = state
    return saved
