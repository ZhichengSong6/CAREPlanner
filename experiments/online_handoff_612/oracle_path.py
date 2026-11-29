"""G4 case014 configuration-space certificates and bidirectional RRT-Connect."""

import ctypes as ct
from functools import lru_cache
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np

from audit_mount_envelope import replay
from oracle_ray_model import digest

LINKS = (
    "base_link",
    "link1",
    "link2",
    "link3",
    "link4",
    "wrist_link1",
    "wrist_link2",
    "wrist_link3",
)
REASONS = (
    "certified",
    "unknown",
    "occupied",
    "outside_grid",
    "ground",
    "nonadjacent_self_collision",
)
SPEED = 0.1
ACCEL = 0.5
STEP = 0.01


def profile(a, b):
    delta = np.asarray(b) - a
    stretch = float(np.max(np.abs(delta)))
    if stretch == 0.0:
        return np.zeros(len(delta)), 0.0
    peak = min(SPEED, math.sqrt(ACCEL * stretch))
    # Symmetric trapezoid or triangle, with all joints arriving together.
    return delta * (peak / stretch), stretch / peak + peak / ACCEL


def lattice(a, b):
    delta = np.asarray(b) - np.asarray(a)
    n = max(1, int(math.ceil(np.linalg.norm(delta) / STEP)))
    return np.asarray(a)[None, :] + np.linspace(0.0, 1.0, n + 1)[:, None] * delta


def motion_samples(a, b, start_time, exposure_times):
    """Merge the spatial safety grid and independent, rate-limited optical epochs."""
    spatial = lattice(a, b)
    delta = np.asarray(b) - a
    length = float(np.max(np.abs(delta)))
    peak, total = profile(a, b)
    vmax = float(np.max(np.abs(peak)))
    if not length:
        return spatial[:1], np.zeros(1), np.full(1, False)
    ramp = vmax / ACCEL
    dacc = 0.5 * ACCEL * ramp**2
    fraction = np.linspace(0.0, 1.0, len(spatial))
    distance = fraction * length
    spatial_t = np.where(
        distance < dacc,
        np.sqrt(2.0 * distance / ACCEL),
        np.where(
            distance > length - dacc,
            total - np.sqrt(2.0 * (length - distance) / ACCEL),
            ramp + (distance - dacc) / vmax,
        ),
    )
    epochs = np.clip(np.asarray(exposure_times, dtype=float) - start_time, 0.0, total)
    times = np.unique(np.r_[spatial_t, epochs, 0.0, total])
    times[0] = 0.0
    times[-1] = total
    traveled = np.where(
        times < ramp,
        0.5 * ACCEL * times**2,
        np.where(
            times > total - ramp,
            length - 0.5 * ACCEL * (total - times) ** 2,
            dacc + vmax * (times - ramp),
        ),
    )
    sensors = np.isin(times, epochs)
    poses = np.asarray(a)[None, :] + (traveled / length)[:, None] * delta
    poses[0], poses[-1] = a, b
    return poses, times, sensors


def load_distance(prebuilt=None):
    path = Path(__file__).with_name("oracle_clearance.cpp")
    soname = digest(path.read_bytes())[:20] + ".so"
    place = Path(tempfile.gettempdir()) / ("care_geometry_oracle_" + str(os.getuid()))
    place.mkdir(mode=0o700, exist_ok=True)
    compiled = Path(prebuilt) if prebuilt else place / soname
    if prebuilt and (compiled.name != soname or not compiled.is_file()):
        raise ValueError("Certified geometry binary does not match the kernel source")
    if not compiled.exists():
        fd, filename = tempfile.mkstemp(suffix=".so", dir=place)
        os.close(fd)
        try:
            options = shlex.split(
                subprocess.check_output(
                    ["pkg-config", "--cflags", "--libs", "fcl"], text=True
                )
            )
            subprocess.run(
                [
                    "c++",
                    "-std=c++14",
                    "-O2",
                    "-fPIC",
                    "-shared",
                    str(path),
                    "-o",
                    filename,
                ]
                + options,
                check=True,
            )
            os.replace(filename, compiled)
        finally:
            if os.path.exists(filename):
                os.unlink(filename)
    lib = ct.CDLL(str(compiled))
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    b = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    lib.oracle_clearance.argtypes = [
        d,
        i,
        d,
        i,
        ct.c_int,
        b,
        i,
        d,
        ct.c_double,
        d,
        i,
        d,
    ]
    lib.oracle_clearance.restype = ct.c_int
    lib.oracle_actual_contact.argtypes = [d, i, d, ct.c_int, ct.c_int, i]
    lib.oracle_actual_contact.restype = ct.c_int
    return lib


class Certificates:
    def __init__(self, optics, g2, original_occupied, prebuilt=None):
        self.optics = optics
        self.g2 = g2
        self.old = original_occupied
        self.kinds = np.ascontiguousarray(optics.kinds[: optics.nbody], np.int32)
        self.sizes = np.ascontiguousarray(optics.sizes[: optics.nbody], float)
        self.owners = np.asarray([LINKS.index(name) for name in optics.links], np.int32)
        self.dims = np.asarray(replay.SHAPE, np.int32)
        self.lib = load_distance(prebuilt)
        js = {j.name: j for j in optics.robot.parents.values()}
        self.lower = np.array([js[name].limit.lower for name in optics.robot.joints])
        self.upper = np.array([js[name].limit.upper for name in optics.robot.joints])
        self.node_evaluations = 0
        self.edge_evaluations = 0
        self.rejected_domain_edges = 0

    @lru_cache(maxsize=16384)
    def margins(self, speed):
        floors = np.zeros((len(LINKS), 2))
        for i, link in enumerate(LINKS[1:], 1):
            entry = self.g2.at(link, np.asarray(speed))
            margin = float(entry["r_m"] if isinstance(entry, dict) else entry.r_m)
            if not np.isfinite(margin) or margin < 0.005:
                raise ValueError("Invalid unified clearance for " + link)
            floors[i] = [margin, margin + max(0.0, self.old[link] - 0.005)]
        return floors

    def body_pose(self, q):
        return self.optics.frames(np.asarray(q))[0]

    def check(self, q, body, state, margins):
        self.node_evaluations += 1
        if np.any(q < self.lower) or np.any(q > self.upper):
            return dict(reason="joint_limit")
        who = np.full(3, -1, np.int32)
        value = np.zeros(1)
        kind = self.lib.oracle_clearance(
            np.ascontiguousarray(body, dtype=float),
            self.kinds,
            self.sizes,
            self.owners,
            len(body),
            state,
            self.dims,
            replay.LO,
            replay.RES,
            margins,
            who,
            value,
        )
        if not kind:
            return None
        pid, idx, other = map(int, who)
        link = self.optics.links[pid]
        return dict(
            reason=REASONS[kind],
            link=link,
            primitive=self.optics.names[pid],
            cell=idx if idx >= 0 else None,
            signed_reserve_m=float(value[0]),
            compared_margin_m=float(margins[LINKS.index(link), kind - 1])
            if kind in (1, 2)
            else None,
            other=self.optics.names[other] if other >= 0 else None,
        )

    def actual_contact(self, body):
        geometry = self.optics
        if len(geometry.env) == 1:
            return None
        pair = np.zeros(2, np.int32)
        poses = np.ascontiguousarray(np.concatenate([body, geometry.env]), dtype=float)
        result = self.lib.oracle_actual_contact(
            poses, geometry.kinds, geometry.sizes, geometry.nbody, len(poses), pair
        )
        return [geometry.names[j] for j in pair] if result else None

    def edge(self, a, b, state):
        self.edge_evaluations += 1
        if (
            np.any(a < self.lower)
            or np.any(a > self.upper)
            or np.any(b < self.lower)
            or np.any(b > self.upper)
        ):
            return dict(reason="joint_limit")
        peak, _ = profile(a, b)
        try:
            margin = self.margins(tuple(peak))
        except (ValueError, KeyError) as err:
            self.rejected_domain_edges += 1
            return dict(reason="calibration_domain", detail=str(err))
        samples = lattice(a, b)
        for q, parts in zip(samples, self.body_pose(samples)):
            failure = self.check(q, parts, state, margin)
            if failure:
                return dict(**failure, q=q.tolist(), peak_dq=peak.tolist())
        return None


def path_to_root(nodes, parents, end):
    ids = []
    while end != -1:
        ids.append(end)
        end = parents[end]
    return [nodes[i] for i in reversed(ids)]


def connect(start, goal, edge, sample, limit=32, extension=0.12):
    """Each tree edge is fully certified, including both ends. Random search is bounded."""
    direct = edge(start, goal)
    if direct is None:
        return [np.asarray(start), np.asarray(goal)], dict(
            result="direct", iterations=0
        )
    # A rest pose that cannot safely start a large segment can still take a
    # shorter triangular first step. Do not reject the entire query on that basis.
    trees = [([np.asarray(start)], [-1]), ([np.asarray(goal)], [-1])]

    def extend(tree, target):
        nodes, parents = tree
        k = int(np.argmin(np.linalg.norm(np.asarray(nodes) - target, axis=1)))
        delta = target - nodes[k]
        distance = np.linalg.norm(delta)
        if distance < 1e-12:
            return "reached", k
        reached = distance <= extension
        q = target if reached else nodes[k] + delta * (extension / distance)
        if edge(nodes[k], q) is not None:
            return "trapped", k
        parents.append(k)
        nodes.append(q)
        return "reached" if reached else "advanced", len(nodes) - 1

    for i in range(limit):
        source = i % 2
        a, b = trees[source], trees[1 - source]
        status, ia = extend(a, sample(i, trees))
        if status == "trapped":
            continue
        while True:
            status, ib = extend(b, a[0][ia])
            if status != "advanced":
                break
        if status == "reached":
            left = path_to_root(a[0], a[1], ia)
            right = path_to_root(b[0], b[1], ib)
            path = left + right[-2::-1] if len(right) > 1 else left
            if source:
                path = path[::-1]
            # The reverse tree was grown backwards. Re-evaluate every edge
            # in execution order; signed velocity is part of the shared API.
            for x, y in zip(path, path[1:]):
                if edge(x, y) is not None:
                    break
            else:
                return path, dict(result="rrt_connect", iterations=i + 1)
    return None, dict(
        result="search_budget_exhausted", iterations=limit, direct_rejection=direct
    )
