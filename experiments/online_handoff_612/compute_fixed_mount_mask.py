"""Classify URDF collision primitives by their complete kinematic chain and rasterize fixed support."""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from urdf_parser_py.urdf import URDF

SOURCE = Path(__file__).resolve().parents[2] / "src/care_visibility_cdf/scripts"
sys.path.insert(0, str(SOURCE))
from check_visibility_self_occlusion import load_collision_primitives
from validate_visibility_oracle import joint_origin_transform

ORIGIN = (-0.95, -0.95, 0.0)
RESOLUTION = 0.05
MARGIN = 0.01
EPS = 1e-8
FLANGE_CENTERS = np.array(
    [[-0.1, 0.0, 0.0], [0.0, -0.1, 0.0], [0.0, 0.1, 0.0], [0.1, 0.0, 0.0]]
)


def distance(primitive, local):
    """Signed Euclidean distance to a sphere, box or finite closed cylinder."""
    shape = primitive["geometry"]
    if primitive["type"] == "sphere":
        return np.linalg.norm(local, axis=-1) - shape.radius
    if primitive["type"] == "box":
        d = np.abs(local) - np.asarray(shape.size) / 2
    else:
        d = np.stack(
            (
                np.linalg.norm(local[..., :2], axis=-1) - shape.radius,
                np.abs(local[..., 2]) - shape.length / 2,
            ),
            axis=-1,
        )
    return np.linalg.norm(np.maximum(d, 0.0), axis=-1) + np.minimum(
        np.max(d, axis=-1), 0.0
    )


def radius(primitive):
    shape = primitive["geometry"]
    if primitive["type"] == "sphere":
        return shape.radius
    if primitive["type"] == "cylinder":
        return np.hypot(shape.radius, shape.length / 2)
    return np.linalg.norm(shape.size) / 2


class RobotGeometry:
    def __init__(self, urdf, frame="base_link"):
        self.path = Path(urdf)
        payload = self.path.read_bytes()
        robot = URDF.from_xml_string(payload)
        self.root = robot.get_root()
        self.parents = {joint.child: joint for joint in robot.joints}
        self.fixed_links = {
            link.name for link in robot.links if self.chain_fixed(link.name)
        }
        if frame not in self.fixed_links:
            raise ValueError("The mask requires a stationary map frame.")
        self.frame = frame
        self.primitives = load_collision_primitives(robot)
        if sum(len(l.collisions) for l in robot.links) != len(self.primitives):
            raise ValueError(
                "The clearance contract contains unsupported collision geometry."
            )
        self.joints = [j.name for j in robot.joints if j.type != "fixed"]
        self.geometry_by_link = defaultdict(list)
        for p in self.primitives:
            self.geometry_by_link[p["link"]].append(p)
        self.sha = hashlib.sha256(payload).hexdigest()

    def chain_fixed(self, link):
        while link != self.root:
            j = self.parents[link]
            if j.type != "fixed":
                return False
            link = j.parent
        return True

    def poses(self, links, q):
        """Vectorized map-frame transforms for measured joint configurations."""
        q = np.atleast_2d(q)
        if q.shape[1] != len(self.joints):
            raise ValueError("Joint columns do not match the URDF.")

        @lru_cache(None)
        def world(link):
            if link == self.root:
                return np.broadcast_to(np.eye(4), (len(q), 4, 4))
            joint = self.parents[link]
            result = world(joint.parent) @ joint_origin_transform(joint)
            if joint.type == "fixed":
                return result
            axis = np.asarray(
                joint.axis if joint.axis is not None else [1.0, 0.0, 0.0], float
            )
            axis /= np.linalg.norm(axis)
            angle = q[:, self.joints.index(joint.name), None, None]
            if joint.type in ("revolute", "continuous"):
                x, y, z = axis
                skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
                rot = (
                    np.cos(angle) * np.eye(3)
                    + (1.0 - np.cos(angle)) * np.outer(axis, axis)
                    + np.sin(angle) * skew
                )
                result[:, :3, :3] = result[:, :3, :3] @ rot
            elif joint.type == "prismatic":
                result[:, :3, 3] += (result[:, :3, :3] @ axis) * angle[:, 0, :]
            else:
                raise ValueError("Unsupported joint type: " + joint.type)
            return result

        map_from_world = np.linalg.inv(world(self.frame)[0])
        return {link: map_from_world @ world(link) for link in links}

    def fixed_voxels(self, origin, res, margin, shape=None, q=None):
        origin = np.asarray(origin, dtype=float)
        if (
            origin.shape != (3,)
            or not np.isfinite(origin).all()
            or not np.isfinite(res)
            or res <= 0
            or not np.isfinite(margin)
            or margin < 0
        ):
            raise ValueError("Invalid grid or envelope.")
        if shape is not None and (len(shape) != 3 or any(i <= 0 for i in shape)):
            raise ValueError("Invalid grid dimensions")
        fixed = self.fixed_links.intersection(self.geometry_by_link)
        pose = self.poses(fixed, np.zeros((1, len(self.joints))) if q is None else q)
        voxels = defaultdict(list)
        for link in sorted(fixed):
            for p in self.geometry_by_link[link]:
                transform = pose[link][0] @ p["origin"]
                center = transform[:3, 3]
                extent = radius(p) + margin + EPS
                lo = np.maximum(
                    0, np.ceil((center - extent - origin) / res).astype(int)
                )
                hi = np.floor((center + extent - origin) / res).astype(int)
                if shape is not None:
                    hi = np.minimum(hi, np.asarray(shape) - 1)
                if np.any(hi < lo):
                    continue
                indices = np.stack(
                    np.meshgrid(
                        *[np.arange(l, h + 1) for l, h in zip(lo, hi)], indexing="ij"
                    ),
                    axis=-1,
                ).reshape(-1, 3)
                coords = origin + res * indices
                sdf = distance(p, (coords - center) @ transform[:3, :3])
                for ijk, d in zip(
                    indices[sdf <= margin + EPS], sdf[sdf <= margin + EPS]
                ):
                    voxels[tuple(int(i) for i in ijk)].append(
                        dict(link=link, primitive=p["name"], body_sdf_m=float(d))
                    )
        return voxels


def mask_record(geometry, origin, res, margin, shape=None):
    voxels = geometry.fixed_voxels(origin, res, margin, shape)
    records = [
        dict(
            index=list(key),
            center_m=np.round(np.asarray(origin) + res * np.asarray(key), 12).tolist(),
            source_links=sorted({s["link"] for s in sources}),
            sources=sources,
        )
        for key, sources in sorted(voxels.items())
    ]
    targets = [
        r
        for r in records
        if any(np.allclose(r["center_m"], p, rtol=0, atol=1e-9) for p in FLANGE_CENTERS)
    ]
    return dict(
        urdf_sha256=geometry.sha,
        urdf_basename=geometry.path.name,
        root_link=geometry.root,
        map_frame=geometry.frame,
        origin_first_voxel_center_m=list(origin),
        resolution_m=res,
        envelope_m=margin,
        shape=list(shape) if shape is not None else None,
        membership="voxel center signed distance to fixed-link collision solids <= envelope_m",
        fixed_links=sorted(geometry.fixed_links),
        voxels=records,
        case014_four_indices=[r["index"] for r in targets],
        additional_indices=[r["index"] for r in records if r not in targets],
    )


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
    # Concurrent case audits can generate the identical shared mask file.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix="." + path.name + ".", delete=False
    ) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--urdf", type=Path, required=True)
    ap.add_argument("--origin", nargs=3, type=float, required=True)
    ap.add_argument("--resolution", type=float, required=True)
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--shape", nargs=3, type=int)
    ap.add_argument("--frame", default="base_link")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    write_json(
        args.output,
        mask_record(
            RobotGeometry(args.urdf, args.frame),
            args.origin,
            args.resolution,
            args.margin,
            args.shape,
        ),
    )
