"""Attribute original, source-stamped ToF rays to one real observation cell."""

from collections import OrderedDict
import hashlib
import json
import threading

import numpy as np


ORIGIN = np.array([-0.95, -0.95, 0.0])
CELL = 0.05
HALF = CELL / 2
RAY_COUNTS = (
    "source_rays",
    "source_hits",
    "selected_rays",
    "selected_hits",
    "free_traversals",
    "selected_free_traversals",
)


def cell_key(point):
    return tuple(
        np.floor((np.asarray(point, float) - ORIGIN) / CELL + 0.5).astype(int).tolist()
    )


def cell_center(cell):
    return ORIGIN + CELL * np.asarray(cell)


def raw_cloud(msg):
    fields = {
        "x": 7,
        "y": 7,
        "z": 7,
        "origin_x": 7,
        "origin_y": 7,
        "origin_z": 7,
        "hit": 2,
        "sensor_id": 2,
        "source_stamp_sec": 6,
        "source_stamp_nsec": 6,
    }
    types = {2: "u1", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4"}
    columns = {c.name: c for c in msg.fields}
    if "evidence_kind" in columns:
        fields["evidence_kind"] = 2
    if (
        msg.is_bigendian
        or msg.row_step != msg.width * msg.point_step
        or not fields.keys() <= columns.keys()
    ):
        raise ValueError("unsupported_raw_ray_layout")
    for name, exact in fields.items():
        f = columns[name]
        allowed = (2, 4, 5, 6) if name in ("hit", "sensor_id") else (exact,)
        if f.count != 1 or f.datatype not in allowed:
            raise ValueError("unsupported_raw_ray_field_" + name)
    dtype = np.dtype(
        dict(
            names=list(fields),
            formats=[types[columns[k].datatype] for k in fields],
            offsets=[columns[k].offset for k in fields],
            itemsize=msg.point_step,
        )
    )
    return np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)


def ray_counts(rays, selected, cell):
    """Direction extends through the ray's forward line. Traversal stops at a measured hit."""
    start = np.stack([rays["origin_" + k] for k in "xyz"], axis=1).astype(float)
    end = np.stack([rays[k] for k in "xyz"], axis=1).astype(float)
    delta = end - start
    distance = np.linalg.norm(delta, axis=1)
    valid = np.isfinite(distance) & (distance > 0) & np.isin(rays["hit"], [0, 1])
    if not np.any(valid):
        return dict.fromkeys(RAY_COUNTS, 0)
    start, end, delta, distance, rays = (
        start[valid],
        end[valid],
        delta[valid],
        distance[valid],
        rays[valid],
    )
    centers = cell_center(cell)
    # The actual segment is parameterized by t in [0,1]. Aiming is reported
    # independently of occlusion or a shorter measured return.
    low, high = centers - HALF, centers + HALF
    moving = np.abs(delta) > 1e-12
    a = np.divide(low - start, delta, out=np.full(delta.shape, -np.inf), where=moving)
    b = np.divide(high - start, delta, out=np.full(delta.shape, np.inf), where=moving)
    enter = np.maximum(0.0, np.minimum(a, b).max(axis=1))
    leave = np.maximum(a, b).min(axis=1)
    parallel_ok = np.all(moving | ((start >= low) & (start <= high)), axis=1)
    aimed = parallel_ok & (leave >= enter) & (enter * distance <= 1.5)
    grid = np.floor((end - ORIGIN) / CELL + 0.5).astype(int)
    hit = (
        (rays["hit"] == 1)
        & (distance >= 0.05)
        & (distance <= 1.5)
        & np.all(grid == cell, axis=1)
    )
    # Positive measured segment length in the target cell; a tangent is not traversal.
    traversal = (
        aimed
        & (rays["hit"] == 1)
        & (distance >= 0.05)
        & (distance <= 1.5)
        & (~hit)
        & (np.minimum(leave, 1.0) > enter + 1e-10)
    )
    head = rays["sensor_id"] == selected
    return {
        k: int(np.sum(v))
        for k, v in zip(
            RAY_COUNTS,
            (aimed, hit, aimed & head, hit & head, traversal, traversal & head),
        )
    }


class RawRayJoin:
    """Join original payload with head-level physical source and TF stamps in either arrival order."""

    def __init__(self, owner):
        self.owner = owner
        self.lock = threading.Lock()
        self.clouds = OrderedDict()
        self.sources = OrderedDict()

    def pair(self, cache, other, key, value, is_cloud):
        with self.lock:
            match = other.pop(key, None)
            if match is None:
                cache[key] = value
                if len(cache) > 32:
                    cache.popitem(last=False)
                return
        self.consume(value, match, key) if is_cloud else self.consume(match, value, key)

    def cloud(self, msg):
        if (
            not self.owner.ray_interest()
            or msg.header.frame_id.lstrip("/") != "base_link"
        ):
            return
        key = (msg.header.stamp.to_nsec(), hashlib.sha256(msg.data).hexdigest())
        self.pair(self.clouds, self.sources, key, msg, True)

    def provenance(self, msg):
        if not self.owner.ray_interest():
            return
        try:
            data = json.loads(msg.data)
            key = (
                int(data["fused_stamp_sec"]) * 10**9 + int(data["fused_stamp_nsec"]),
                str(data["ray_data_sha256"]),
            )
            sources = {
                int(r["sensor_id"]): int(r["source_stamp_sec"]) * 10**9
                + int(r["source_stamp_nsec"])
                for r in data["sources"]
                if r["source_stamp_sec"] == r["tf_request_stamp_sec"]
                and r["source_stamp_nsec"] == r["tf_request_stamp_nsec"]
            }
            if len(sources) != len(set(int(r["sensor_id"]) for r in data["sources"])):
                return
        except (ValueError, KeyError, TypeError):
            return
        self.pair(self.sources, self.clouds, key, sources, False)

    def consume(self, msg, sources, key):
        context = self.owner.ray_interest()
        if not context:
            return
        try:
            rays = raw_cloud(msg)
        except ValueError as exc:
            self.owner.source_problem(str(exc))
            return
        valid_from, head, cell, identity = context
        # Only newly observed head frames, not repeated fusions of one observation.
        for sid, t in sources.items():
            if not 0 <= sid < 8 or not valid_from <= t <= key[0]:
                continue
            selected = (rays["sensor_id"] == sid) & (
                rays["source_stamp_sec"].astype(np.int64) * 10**9
                + rays["source_stamp_nsec"]
                == t
            )
            if not selected.any():
                continue
            source_rows = np.flatnonzero(selected)
            group = rays[source_rows]
            counts = ray_counts(group, sid if head is None else head, cell)
            witness = None
            if counts["source_hits"]:
                ends = np.column_stack([group[k] for k in "xyz"]).astype(float)
                origins = np.column_stack([group["origin_" + k] for k in "xyz"]).astype(
                    float
                )
                dist = np.linalg.norm(ends - origins, axis=1)
                finite = (
                    np.isfinite(ends).all(axis=1)
                    & np.isfinite(dist)
                    & (dist >= 0.05)
                    & (dist <= 1.5)
                    & (group["hit"] == 1)
                )
                valid = np.flatnonzero(finite)
                indexes = np.floor((ends[valid] - ORIGIN) / CELL + 0.5).astype(int)
                j = valid[np.flatnonzero(np.all(indexes == cell, axis=1))[0]]
                witness = dict(
                    raw_row=int(source_rows[j]),
                    origin=origins[j].tolist(),
                    endpoint=ends[j].tolist(),
                )
            self.owner.measured_rays(identity, sid, t, key, counts, witness)
