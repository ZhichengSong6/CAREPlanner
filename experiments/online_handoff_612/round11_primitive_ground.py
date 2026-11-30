"""Bind the frozen simulation plane to the actual collision solids in a modern B window."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from compute_fixed_mount_mask import RobotGeometry, write_json


URDF = Path("src/arm_description/urdf/Arm.urdf")
FACETS = 256


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outer_vertices(primitive):
    shape = primitive["geometry"]
    if primitive["type"] == "box":
        size = np.asarray(shape.size, dtype=float)
        if size.shape != (3,) or not np.all(np.isfinite(size) & (size > 0)):
            raise ValueError("Invalid collision box")
        return np.asarray(list(product((-0.5, 0.5), repeat=3))) * size, 0.0
    if primitive["type"] != "cylinder":
        raise ValueError("No registered outer hull for " + primitive["type"])
    if not all(np.isfinite(x) and x > 0 for x in (shape.radius, shape.length)):
        raise ValueError("Invalid collision cylinder")
    # Tangent faces enclose the circle. Vertices placed *on* the circle would
    # omit material between vertices for an oblique plane normal.
    angle = (np.arange(FACETS) + 0.5) * (2 * np.pi / FACETS)
    radius = np.nextafter(shape.radius / np.cos(np.pi / FACETS), np.inf)
    xy = np.column_stack((np.cos(angle), np.sin(angle))) * radius
    ends = [
        np.column_stack((xy, np.full(FACETS, sign * shape.length / 2)))
        for sign in (-1, 1)
    ]
    return np.vstack(ends), float(radius - shape.radius)


def build(urdf, frozen, output):
    contract = json.loads(frozen.read_bytes())
    if (
        contract["schema"] != 4
        or contract["research_profile"] != "nominal_plane_point_v1"
        or contract["physical_margin_m"] != 0.02
        or contract["ignored_mount_links"]
    ):
        raise ValueError("Expected the registered phase-E nominal plane")
    if Path(*urdf.parts[-4:]) != URDF:
        raise ValueError("Expected the actual runtime Arm.urdf")
    robot = RobotGeometry(urdf)
    historical_policy = {}
    for body in contract["bodies"]:
        policy = {
            key: body[key]
            for key in (
                "structurally_fixed",
                "support_id",
                "contact_policy",
                "physical_margin_m",
                "assumed_tracking_normal_reserve_m",
                "reference_margin_m",
            )
        }
        previous = historical_policy.setdefault(body["link"], policy)
        if policy != previous:
            raise ValueError("Ambiguous old per-link plane policy: " + body["link"])

    solids, audit = [], []
    for link, primitives in robot.geometry_by_link.items():
        if historical_policy[link]["structurally_fixed"] != (link in robot.fixed_links):
            raise ValueError("Structural support changed for " + link)
        for index, primitive in enumerate(primitives):
            vertices, excess = outer_vertices(primitive)
            pose = primitive["origin"]
            vertices = vertices @ pose[:3, :3].T + pose[:3, 3]
            solids.append(
                dict(
                    link=link,
                    collision_index=index,
                    vertices=vertices.tolist(),
                    **historical_policy[link],
                )
            )
            audit.append(
                dict(
                    link=link,
                    collision_index=index,
                    shape=primitive["type"],
                    vertices=len(vertices),
                    maximum_outer_excess_m=excess,
                )
            )
    contract.update(
        bodies=solids,
        sources={str(URDF): robot.sha},
        geometry="All collisions in the loaded primitive URDF. Exact boxes and closed, "
        "circumscribed 256-sided prisms for finite cylinders in collision coordinates.",
    )
    write_json(output, contract)
    return dict(
        frozen_plane_sha256=sha(frozen),
        urdf_sha256=robot.sha,
        sha256=sha(output),
        historical_bodies=len(json.loads(frozen.read_bytes())["bodies"]),
        bodies=audit,
        largest_outer_excess_m=max(row["maximum_outer_excess_m"] for row in audit),
        plane=contract["plane"],
        physical_margin_m=contract["physical_margin_m"],
        mount_policy="Both base_link primitives inherit mounted_nonpenetration. "
        "Every moving solid inherits its released 20 mm plane clearance.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.receipt, build(args.runtime / URDF, args.frozen, args.output))
