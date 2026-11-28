"""Compare four fixed flange-adjacent map voxels with measured beams and calibrated camera poses."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import rosbag
from scipy.spatial.transform import Rotation

CENTERS = np.array(
    [[-0.1, 0.0, 0.0], [0.0, -0.1, 0.0], [0.0, 0.1, 0.0], [0.1, 0.0, 0.0]]
)
HALF_CELL = 0.025
OFFSETS = np.array(list(product([-HALF_CELL, HALF_CELL], repeat=3)))
RAYS = "/care_planner/perception/valid_interval_tof_rays"
POSES = "/care_planner/perception/tof_ray_observations/source_provenance"


def ray_rows(msg):
    formats = {2: "u1", 5: "<i4", 6: "<u4", 7: "<f4"}
    dtype = np.dtype(
        dict(
            names=[f.name for f in msg.fields],
            formats=[formats[f.datatype] for f in msg.fields],
            offsets=[f.offset for f in msg.fields],
            itemsize=msg.point_step,
        )
    )
    assert not msg.is_bigendian and msg.row_step == msg.width * msg.point_step
    return np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)


def intersects(origins, directions, lengths, center):
    lower = center - HALF_CELL
    upper = center + HALF_CELL
    moving = abs(directions) > 1e-12
    denom = np.where(moving, directions, 1.0)
    a, b = (lower - origins) / denom, (upper - origins) / denom
    near = np.where(moving, np.minimum(a, b), -np.inf).max(axis=1)
    far = np.where(moving, np.maximum(a, b), np.inf).min(axis=1)
    parallel_outside = np.any(~moving & ((origins < lower) | (origins > upper)), axis=1)
    return ~parallel_outside & (np.maximum(0.0, near) <= np.minimum(far, lengths))


def calibrations(robot):
    result = {}
    for sensor in ET.parse(robot).getroot().findall(".//sensor"):
        if sensor.get("type") != "depth":
            continue
        camera = sensor.find("camera")
        plugin = sensor.find("plugin")
        if plugin is None or camera is None:
            continue
        name = plugin.findtext("frameName")
        if not name or "tof" not in name:
            continue
        tx = np.tan(float(camera.findtext("horizontal_fov")) / 2)
        ty = (
            tx
            * int(camera.findtext("image/height"))
            / int(camera.findtext("image/width"))
        )
        result[name] = (
            float(camera.findtext("clip/near")),
            float(camera.findtext("clip/far")),
            tx,
            ty,
        )
    if len(result) != 8:
        raise ValueError("Expected eight calibrated optical frames")
    return result


def frustum_not_excluded(source, camera):
    """Intersect a conservative outer test. A separating frustum plane rules out the entire voxel."""
    near, far, tx, ty = camera
    translation = np.asarray(source["tf_translation_base"], float)
    rotation = Rotation.from_quat(
        np.asarray(source["tf_quaternion_base_xyzw"], float)
    ).as_matrix()
    corners = (CENTERS[:, None, :] + OFFSETS[None, :, :] - translation) @ rotation
    x, y, z = np.moveaxis(corners, -1, 0)
    constraints = np.stack(
        [z - near, far - z, tx * z + x, tx * z - x, ty * z + y, ty * z - y], axis=-1
    )
    return np.min(np.max(constraints, axis=1), axis=1) >= -1e-8


def audit(bag, window, robot):
    cameras = calibrations(robot)
    posecounts = Counter()
    permitted = {part: np.zeros((8, 4), int) for part in ("prearm", "armed", "post")}
    beams = {
        part: dict(
            packet_count=0,
            ray_count=0,
            free_interval_voxel_intersections=np.zeros((8, 4), int),
            hit_endpoints_in_voxel=np.zeros((8, 4), int),
            min_free_segment_distance_m=np.full((8, 4), np.inf),
        )
        for part in permitted
    }
    lo, hi = window["start_ros_s"], window["end_ros_s"]
    samples = {}
    with rosbag.Bag(str(bag)) as source:
        for topic, msg, received in source.read_messages(topics=[RAYS, POSES]):
            t = received.to_sec()
            part = "prearm" if t < lo else "armed" if t <= hi else "post"
            if topic == POSES:
                provenance = json.loads(msg.data)
                for s in provenance["sources"]:
                    sid = int(s["sensor_id"])
                    possible = frustum_not_excluded(s, cameras[s["source_frame"]])
                    posecounts[part, sid] += 1
                    permitted[part][sid] += possible
                continue
            a = ray_rows(msg)
            origin = np.column_stack([a["origin_" + k] for k in "xyz"]).astype(float)
            end = np.column_stack([a[k] for k in "xyz"]).astype(float)
            delta = end - origin
            length = np.linalg.norm(delta, axis=1)
            sid = a["sensor_id"]
            valid = (
                np.all(np.isfinite(delta), axis=1)
                & (length >= 0.05)
                & (length <= 1.5)
                & (sid >= 0)
                & (sid < 8)
            )
            if not valid.any():
                continue
            origin = origin[valid]
            end = end[valid]
            delta = delta[valid]
            length = length[valid]
            sid = sid[valid]
            hit = a["hit"][valid] != 0
            direction = delta / length[:, None]
            free_len = np.maximum(0.0, length - 0.025 * hit)
            entry = beams[part]
            entry["packet_count"] += 1
            entry["ray_count"] += len(sid)
            for j, q in enumerate(CENTERS):
                cross = intersects(origin, direction, free_len, q)
                at_end = hit & np.all(np.abs(end - q) <= HALF_CELL, axis=1)
                entry["free_interval_voxel_intersections"][:, j] += np.bincount(
                    sid[cross], minlength=8
                )
                entry["hit_endpoints_in_voxel"][:, j] += np.bincount(
                    sid[at_end], minlength=8
                )
                along = np.clip(
                    np.einsum("ij,ij->i", q - origin, direction), 0.0, free_len
                )
                closest = np.linalg.norm(
                    origin + along[:, None] * direction - q, axis=1
                )
                np.minimum.at(entry["min_free_segment_distance_m"][:, j], sid, closest)
                if cross.any() and (part, j) not in samples:
                    k = int(np.flatnonzero(cross)[0])
                    samples[part, j] = dict(
                        sensor=int(sid[k]),
                        source_stamp_ns=int(msg.header.stamp.to_nsec()),
                        origin_m=origin[k].tolist(),
                        endpoint_m=end[k].tolist(),
                        hit=bool(hit[k]),
                    )
    parts = {}
    for name, v in beams.items():
        parts[name] = {
            k: (
                np.where(np.isfinite(a), a, None).tolist()
                if isinstance(a, np.ndarray)
                else a
            )
            for k, a in v.items()
        }
        parts[name].update(
            source_pose_counts=[posecounts[name, i] for i in range(8)],
            possible_voxel_camera_frames=permitted[name].tolist(),
        )
    return dict(
        target_m=CENTERS.tolist(),
        cell_edge_m=2 * HALF_CELL,
        arm_ros_s=[lo, hi],
        optical_calibration=cameras,
        parts=parts,
        measured_intersection_examples={
            part + "_" + str(k): v for (part, k), v in samples.items()
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bag", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--robot", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    w = json.loads(args.receipt.read_text())["result"]["benchmark_window"]
    args.output.write_text(
        json.dumps(audit(args.bag, w, args.robot), indent=2, allow_nan=False) + "\n"
    )
