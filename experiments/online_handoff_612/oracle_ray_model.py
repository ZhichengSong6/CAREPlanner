"""Geometry-only finite-depth predictor for the case014 offline exploration study."""

import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from audit_mount_envelope import replay
from compute_fixed_mount_mask import RobotGeometry

FRAMES = [
    f"{link}_sensor{head}_tof_link"
    for link in ("link2", "link3", "link4", "EE")
    for head in (1, 2)
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def raw_world_endpoint(head, pixel, depth):
    # Raw PointCloud2 publishes optical coordinates and a transformed world
    # point as binary32, matching oracle_map's two wire conversions.
    optical = np.asarray(np.r_[pixel, 1.0] * depth, dtype=np.float32).astype(float)
    world = (head[:3, 3] + head[:3, :3] @ optical).astype(np.float32).astype(float)
    ids = replay.indices(world[None, :])
    return world, int(ids[0]) if len(ids) else None


def pose(xyz, rpy):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    result[:3, 3] = xyz
    return result


def sdf_pose(el):
    values = [float(x) for x in el.findtext("pose", "0 0 0 0 0 0").split()]
    if len(values) != 6 or el.find("pose") is not None and el.find("pose").attrib:
        raise ValueError("Unsupported SDF pose")
    return pose(values[:3], values[3:])


def primitive(g, sdf=False):
    def attr(k):
        value = g.findtext(k) if sdf else g.get(k)
        return np.asarray([float(v) for v in value.split()])

    if g.tag == "box":
        return 1, attr("size") / 2
    if g.tag == "cylinder":
        return 2, np.array(
            [float(attr("radius")[0]), 0.0, float(attr("length")[0]) / 2]
        )
    raise ValueError("Unsupported visual geometry: " + g.tag)


def urdf_parts(tree, role):
    parts = []
    for link in tree.findall("link"):
        for element in link.findall(role):
            xyz, rpy = (
                [float(v) for v in element.find("origin").get(k, "0 0 0").split()]
                for k in ("xyz", "rpy")
            )
            kind, size = primitive(list(element.find("geometry"))[0])
            parts.append(
                (link.get("name"), kind, size, pose(xyz, rpy), element.get("name"))
            )
    return parts


def world_parts(source):
    world = ET.parse(source).getroot().find("world")
    if sorted(i.findtext("uri") for i in world.findall("include")) != [
        "model://ground_plane",
        "model://sun",
    ]:
        raise ValueError("Unsupported world includes")
    ground = next(
        i
        for i in world.findall("include")
        if i.findtext("uri") == "model://ground_plane"
    )
    parts = [(None, 3, (0.0, 0.0, 0.0), sdf_pose(ground), "ground_plane")]
    for model in world.findall("model"):
        if model.findtext("static") != "true":
            raise ValueError("The oracle requires stationary obstacle geometry")
        for link in model.findall("link"):
            for visual in link.findall("visual"):
                t = sdf_pose(model) @ sdf_pose(link) @ sdf_pose(visual)
                kind, size = primitive(list(visual.find("geometry"))[0], True)
                parts.append(
                    (None, kind, size, t, model.get("name") + "/" + visual.get("name"))
                )
    return parts


def load_native():
    source = Path(__file__).with_name("oracle_raster.cpp")
    key = digest(source.read_bytes())[:20]
    cache = Path(tempfile.gettempdir()) / ("care_geometry_oracle_" + str(os.getuid()))
    cache.mkdir(mode=0o700, exist_ok=True)
    compiled = cache / (key + ".so")
    if not compiled.exists():
        fd, name = tempfile.mkstemp(suffix=".so", dir=cache)
        os.close(fd)
        try:
            subprocess.run(
                [
                    "c++",
                    "-O3",
                    "-std=c++14",
                    "-shared",
                    "-fPIC",
                    str(source),
                    "-o",
                    name,
                ],
                check=True,
            )
            os.replace(name, compiled)
        finally:
            if os.path.exists(name):
                os.unlink(name)
    lib = ct.CDLL(str(compiled))
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    b = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    lib.oracle_rays.argtypes = [
        d,
        i,
        d,
        ct.c_int,
        ct.c_int,
        d,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        d,
        i,
        b,
    ]
    lib.oracle_map.argtypes = [
        d,
        d,
        ct.c_int,
        d,
        i,
        b,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        d,
        i,
        ct.c_double,
        b,
        i,
        i,
    ]
    lib.oracle_map_round12.argtypes = lib.oracle_map.argtypes + [b]
    lib.oracle_rays.restype = lib.oracle_map.restype = lib.oracle_map_round12.restype = None
    return lib


class DepthOracle:
    def __init__(self, robot_file, collision_file, world_file, stride):
        self.robot = RobotGeometry(robot_file)
        root = ET.parse(robot_file).getroot()
        visual = urdf_parts(root, "visual")
        self_filter = urdf_parts(ET.parse(collision_file).getroot(), "collision")
        if len(visual) != len(self_filter) or any(
            a[0] != b[0]
            or a[1] != b[1]
            or not np.array_equal(a[2], b[2])
            or not np.array_equal(a[3], b[3])
            for a, b in zip(visual, self_filter)
        ):
            raise ValueError("Rendered body and deployed self-filter geometry differ")
        self.nbody = len(visual)
        external = world_parts(world_file)
        parts = visual + external
        self.names = [p[4] for p in parts]
        self.links = [p[0] for p in visual]
        self.offset = np.asarray([p[3] for p in visual])
        self.env = np.asarray([p[3] for p in external])
        self.kinds = np.asarray([p[1] for p in parts], np.int32)
        self.sizes = np.array([p[2] for p in parts], np.float64)
        optics = {}
        for sensor in root.findall(".//sensor[@type='depth']"):
            cam, plugin = sensor.find("camera"), sensor.find("plugin")
            frame = plugin.findtext("frameName")
            if frame not in FRAMES:
                continue
            if plugin.get("filename") != "libgazebo_ros_openni_kinect.so":
                raise ValueError("Unknown finite-depth projection")
            width, height = (
                int(cam.findtext("image/" + axis)) for axis in ("width", "height")
            )
            horizontal = float(cam.findtext("horizontal_fov"))
            near, far = (float(cam.findtext("clip/" + x)) for x in ("near", "far"))
            if [near, far] != [
                float(plugin.findtext("pointCloudCutoff")),
                float(plugin.findtext("pointCloudCutoffMax")),
            ]:
                raise ValueError("Render clip and depth plugin finite range differ")
            optics[frame] = (width, height, horizontal, near, far)
        if set(optics) != set(FRAMES) or len(set(optics.values())) != 1:
            raise ValueError("Eight identical calibrated depth cameras required")
        width, height, hfov, self.near, self.far = optics[FRAMES[0]]
        f = width / (2 * np.tan(hfov / 2))
        u, v = np.meshgrid(np.arange(0, width, stride), np.arange(0, height, stride))
        self.uv = np.column_stack((u.ravel(), v.ravel()))
        self.pixels = (self.uv - [(width - 1) / 2, (height - 1) / 2]) / f
        self.optics = dict(
            width=width,
            height=height,
            stride=stride,
            hfov_rad=hfov,
            vfov_rad=float(2 * np.arctan((height / width) * np.tan(hfov / 2))),
            near_m=self.near,
            far_m=self.far,
            rays_per_head=len(self.uv),
        )
        self.lib = load_native()
        self.dims = np.array(replay.SHAPE, np.int32)

    def frames(self, q):
        transforms = self.robot.poses(list(set(self.links) | set(FRAMES)), q)
        body = np.stack([transforms[p] for p in self.links], axis=1) @ self.offset
        heads = np.stack([transforms[p] for p in FRAMES], axis=1)
        return body, heads

    def rays(self, body, head):
        parts = np.concatenate((body, self.env))
        # Local-from-optical matrix, with translation in metres and directions in
        # optical-z parameterization. Rigid inverse avoids per-ray matrix solves.
        rotation = np.swapaxes(parts[:, :3, :3], 1, 2)
        T = np.empty((len(parts), 3, 4))
        T[:, :, :3] = rotation @ head[:3, :3]
        T[:, :, 3] = (rotation @ (head[:3, 3] - parts[:, :3, 3])[:, :, None])[:, :, 0]
        n = len(self.pixels)
        depth = np.empty(n)
        obj = np.empty(n, np.int32)
        hit = np.empty(n, np.uint8)
        self.lib.oracle_rays(
            T,
            self.kinds,
            self.sizes,
            self.nbody,
            len(parts),
            self.pixels,
            n,
            self.near,
            self.far,
            depth,
            obj,
            hit,
        )
        return depth, obj, hit

    def map_rays(self, head, rays, *, no_return=None):
        depths, obj, cl = rays
        state = np.zeros(replay.N, np.uint8)
        pixel = np.full(replay.N, -1, np.int32)
        surface = np.full(replay.N, -1, np.int32)
        args = (
            np.ascontiguousarray(head[:3], dtype=np.float64),
            self.pixels,
            len(cl),
            depths,
            obj,
            cl,
            self.near,
            self.far,
            0.025,
            0.025,
            0.05,
            1.5,
            replay.LO,
            self.dims,
            replay.RES,
            state,
            pixel,
            surface,
        )
        if no_return is None:
            self.lib.oracle_map(*args)
        else:
            self.lib.oracle_map_round12(*args, no_return)
        return state, pixel, surface

    def render(self, body, head):
        return self.map_rays(head, self.rays(body, head))
