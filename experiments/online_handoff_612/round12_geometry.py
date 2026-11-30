"""Require coincident visual geometry for the physical Gazebo collision bodies."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from oracle_ray_model import FRAMES, digest, sdf_pose, urdf_parts


def robot_report(urdf):
    xml = ET.parse(urdf).getroot()
    bodies = urdf_parts(xml, "collision")
    visuals = urdf_parts(xml, "visual")
    missing = [name for link, kind, dims, transform, name in bodies
               if not any(link == v[0] and kind == v[1] and np.array_equal(dims, v[2])
                          and np.array_equal(transform, v[3]) for v in visuals)]
    sensors = {}
    for sensor in xml.findall(".//sensor[@type='depth']"):
        plugin = sensor.find("plugin")
        frame = plugin.findtext("frameName")
        if frame not in FRAMES:
            continue
        if frame in sensors:
            raise ValueError("Duplicate ToF definition " + frame)
        clip = [float(sensor.findtext("camera/clip/" + name)) for name in ("near", "far")]
        cutoffs = [float(plugin.findtext(name)) for name in ("pointCloudCutoff", "pointCloudCutoffMax")]
        sensors[frame] = dict(clip=clip, cutoffs=cutoffs, passed=clip == cutoffs == [.15, .75])
    return dict(sha256=digest(urdf.read_bytes()), collision_bodies=len(bodies),
                visual_bodies=len(visuals), missing=missing, sensors=sensors,
                passed=not missing and set(sensors)==set(FRAMES) and all(s["passed"] for s in sensors.values()))


def sdf_geometry(element):
    shape, = element.find("geometry")
    return shape.tag, {value.tag: tuple(float(x) for x in value.text.split()) for value in shape}


def sdf_report(model_roots):
    count, missing = 0, []
    for root in model_roots:
        for link in root.findall("link"):
            visuals = [(sdf_geometry(v), sdf_pose(v)) for v in link.findall("visual")]
            for collision in link.findall("collision"):
                count += 1
                geo, pose = sdf_geometry(collision), sdf_pose(collision)
                if not any(geo == candidate and np.array_equal(transform, pose) for candidate, transform in visuals):
                    missing.append("/".join(n.get("name", "?") for n in (root, link, collision)))
    return dict(collision_bodies=count, missing=missing, passed=not missing)


def study(robot, scenes, installed_models):
    results = {"robot": robot_report(robot), "worlds": {}}
    for name, path in scenes.items():
        root = ET.parse(path).getroot().find("world")
        includes = {i.findtext("uri") for i in root.findall("include")}
        if includes != {"model://sun", "model://ground_plane"}:
            raise ValueError("Unregistered model package " + str(includes))
        plane_file = installed_models / "ground_plane/model.sdf"
        ground = ET.parse(plane_file).getroot().find("model")
        # The collision plane is infinite in ODE; the rendered 100 m square
        # covers the whole planning bounds and all in-range ToF projections.
        plane = ground.find("link/visual/geometry/plane")
        if min(map(float, plane.findtext("size").split())) < 10.:
            raise ValueError("Ground visual does not cover the task domain")
        results["worlds"][name] = dict(sdf_report([ground, *root.findall("model")]),
                                       world_sha256=digest(path.read_bytes()),
                                       ground_sha256=digest(plane_file.read_bytes()))
    results["passed"] = results["robot"]["passed"] and all(r["passed"] for r in results["worlds"].values())
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("robot", type=Path)
    cli.add_argument("worlds", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    scenes = {name: args.worlds / filename for name, filename in (
        ("014/baseline", "baseline.world"), ("014/height_clutter", "height_clutter.world"),
        ("010/baseline", "baseline.world"))}
    result = study(args.robot, scenes, Path("/usr/share/gazebo-11/models"))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(0 if result["passed"] else 1)
