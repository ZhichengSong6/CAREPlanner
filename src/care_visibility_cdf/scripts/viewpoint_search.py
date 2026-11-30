"""Find observation *goals* from a real centre-lattice map; native motion gates own execution."""

import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import torch
from validate_visibility_oracle import (
    DEFAULT_JOINT_NAMES,
    DEFAULT_SENSOR_FRAMES,
    joint_origin_transform,
    fk_transform,
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _scheduled_candidate_floor(launch_value, registered_value):
    # The perception node can be ready before roslaunch registers the selector's parameters.
    values = [float(v) for v in (launch_value, registered_value) if v is not None]
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Invalid candidate VBC clearance floor")
    return max(values) if values else 0.025


def _pixels(urdf, stride):
    result = []
    for frame in DEFAULT_SENSOR_FRAMES:
        cameras = [
            e
            for e in ET.parse(urdf).getroot().findall(".//sensor")
            if e.get("type") == "depth" and e.findtext(".//plugin/frameName") == frame
        ]
        if len(cameras) != 1:
            raise ValueError(
                "Missing calibrated finite-depth optical model for " + frame
            )
        e = cameras[0].find("camera")
        w = int(e.findtext("image/width"))
        h = int(e.findtext("image/height"))
        f = w / (2 * math.tan(float(e.findtext("horizontal_fov")) / 2))
        near = float(e.findtext("clip/near"))
        far = float(e.findtext("clip/far"))
        u, v = np.meshgrid(np.arange(0, w, stride), np.arange(0, h, stride))
        uv = np.column_stack((u.ravel(), v.ravel()))
        rays = np.column_stack(
            (
                (uv[:, 0] - (w - 1) / 2) / f,
                (uv[:, 1] - (h - 1) / 2) / f,
                np.ones(len(uv)),
            )
        )
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        result.append((uv, rays, near, far))
    return result


def _slabs(origin, directions, centres, half):
    """Closed-box intersections for each direction and centre, including parallel boundary rays."""
    lower = centres - half - origin
    upper = centres + half - origin
    comp = directions[:, None, :]
    nonzero = np.abs(comp) > 1e-13
    d = np.where(nonzero, comp, 1.0)
    a = lower / d
    b = upper / d
    enter = np.where(
        nonzero, np.minimum(a, b), np.where(lower <= 0.0, -np.inf, np.inf)
    ).max(axis=-1)
    leave = np.where(
        nonzero, np.maximum(a, b), np.where(upper >= 0.0, np.inf, -np.inf)
    ).min(axis=-1)
    return enter, leave


def _ray_body(origin, directions, solids, frames, mount_link=None):
    best = np.full(len(directions), np.inf)
    for p, T in zip(solids, frames):
        o = (origin - T[:3, 3]) @ T[:3, :3]
        d = directions @ T[:3, :3]
        g = p["geometry"]
        if p["type"] == "box":
            half = np.asarray(g.size) / 2
            if np.all(abs(o) <= half + 1e-10):
                if p.get("link") != mount_link:
                    return np.zeros(len(directions))
                continue
            low, hi = _slabs(o, d, np.zeros((1, 3)), half)
            low = low[:, 0]
            hi = hi[:, 0]
            hit = np.where((hi >= low) & (low > 1e-8), low, np.inf)
        elif p["type"] == "cylinder":
            radius, h = g.radius, g.length / 2
            if np.linalg.norm(o[:2]) <= radius + 1e-10 and abs(o[2]) <= h + 1e-10:
                if p.get("link") != mount_link:
                    return np.zeros(len(directions))
                continue
            a = np.sum(d[:, :2] ** 2, axis=1)
            b = d[:, :2] @ o[:2]
            c = o[:2] @ o[:2] - radius**2
            disc = b * b - a * c
            root = np.sqrt(np.maximum(disc, 0.0))
            ad = np.where(a > 1e-14, a, 1.0)
            hit = np.full(len(d), np.inf)
            for depth in ((-b - root) / ad, (-b + root) / ad):
                ok = (
                    (a > 1e-14)
                    & (disc >= 0.0)
                    & (depth > 1e-8)
                    & (abs(o[2] + depth * d[:, 2]) <= h + 1e-10)
                )
                hit = np.minimum(hit, np.where(ok, depth, np.inf))
            dz = d[:, 2]
            den = np.where(abs(dz) > 1e-14, dz, 1.0)
            for cap in (-h, h):
                depth = (cap - o[2]) / den
                xy = o[None, :2] + depth[:, None] * d[:, :2]
                ok = (
                    (abs(dz) > 1e-14)
                    & (depth > 1e-8)
                    & (np.sum(xy * xy, axis=1) <= radius**2 + 1e-12)
                )
                hit = np.minimum(hit, np.where(ok, depth, np.inf))
        elif p["type"] == "sphere":
            if np.linalg.norm(o) <= g.radius:
                if p.get("link") != mount_link:
                    return np.zeros(len(directions))
                continue
            b = d @ o
            disc = b * b - (o @ o - g.radius**2)
            depth = -b - np.sqrt(np.maximum(0.0, disc))
            hit = np.where((disc >= 0.0) & (depth > 1e-8), depth, np.inf)
        else:
            raise ValueError("Unsupported self collision primitive")
        best = np.minimum(best, hit)
    return best


def _sdf(p, x):
    g = p["geometry"]
    if p["type"] == "box":
        delta = abs(x) - np.asarray(g.size) / 2
    elif p["type"] == "cylinder":
        delta = np.column_stack(
            (np.linalg.norm(x[:, :2], axis=1) - g.radius, abs(x[:, 2]) - g.length / 2)
        )
    elif p["type"] == "sphere":
        return np.linalg.norm(x, axis=1) - g.radius
    else:
        raise ValueError("Unsupported collision primitive")
    return np.linalg.norm(np.maximum(delta, 0.0), axis=1) + np.minimum(
        delta.max(axis=1), 0.0
    )


def _axis_extent(primitive, rotation):
    g = primitive["geometry"]
    if primitive["type"] == "box":
        return abs(rotation) @ (np.asarray(g.size) / 2)
    if primitive["type"] == "cylinder":
        return (
            abs(rotation[:, 2]) * (g.length / 2)
            + np.linalg.norm(rotation[:, :2], axis=1) * g.radius
        )
    return np.full(3, g.radius)


class _BatchRobot:
    def __init__(self, runtime):
        self.device = torch.device(runtime.device)
        self.tensor = lambda a: torch.as_tensor(
            a, dtype=torch.float32, device=self.device
        )
        origins = {}
        self.paths = []
        ids = {"base_link": 0}
        for chain in list(runtime.sensor_chains) + list(runtime.collision_chains):
            leaf = 0
            for j in chain:
                parent = ids[j.parent]
                origin = joint_origin_transform(j)
                if j.child not in ids:
                    ids[j.child] = len(ids)
                    origins[j.child] = origin
                    index = (
                        DEFAULT_JOINT_NAMES.index(j.name) if j.type != "fixed" else -1
                    )
                    if j.type not in ("fixed", "revolute", "continuous"):
                        raise ValueError("Unsupported motion joint " + j.name)
                    axis = np.array(j.axis if index >= 0 else [1.0, 0.0, 0.0], float)
                    if np.linalg.norm(axis) < 1e-10:
                        raise ValueError("Invalid revolute axis " + j.name)
                    axis /= np.linalg.norm(axis)
                    x, y, z = axis
                    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0.0]])
                    self.paths.append(
                        (
                            parent,
                            self.tensor(origin),
                            index,
                            self.tensor(np.outer(axis, axis)),
                            self.tensor(skew),
                        )
                    )
                elif not np.allclose(origins[j.child], origin, atol=1e-9):
                    raise ValueError(
                        "Optical and collision URDF disagree on " + j.child
                    )
                leaf = ids[j.child]
        self.heads = [ids[name] for name in DEFAULT_SENSOR_FRAMES]
        self.solids = list(runtime.primitives)
        self.parts = [ids[p["link"]] for p in self.solids]
        self.extrinsic = self.tensor(np.stack([p["origin"] for p in self.solids]))
        self.eye = torch.eye(3, device=self.device)
        self.identity = torch.eye(4, device=self.device)
        self.lo = self.tensor(runtime.q_min_np)
        self.hi = self.tensor(runtime.q_max_np)

    def poses(self, q):
        n = len(q)
        frames = [self.identity.expand(n, 4, 4)]
        for parent, origin, j, axis, skew in self.paths:
            absolute = frames[parent] @ origin
            if j >= 0:
                v = q[:, j, None, None]
                c = torch.cos(v)
                s = torch.sin(v)
                rot = c * self.eye + (1 - c) * axis + s * skew
                absolute = absolute.clone()
                absolute[:, :3, :3] = absolute[:, :3, :3] @ rot
            frames.append(absolute)
        data = torch.stack(frames, dim=1)
        return data[:, self.heads], data[:, self.parts] @ self.extrinsic


class _Snapshot:
    def __init__(self, packet):
        self.grid = np.asarray(packet["state"])
        self.origin = np.array(packet["origin"], dtype=float)
        self.res = float(packet["resolution"])
        self.stamp = int(packet["stamp_ns"])
        if (
            packet["frame"] != "base_link"
            or self.grid.ndim != 3
            or self.grid.dtype != np.uint8
            or self.origin.shape != (3,)
            or not np.isfinite(self.origin).all()
            or not self.res > 0.0
            or not math.isfinite(self.res)
            or self.stamp <= 0
            or self.grid.max() > 2
        ):
            raise ValueError("invalid_map")
        self.grid = self.grid.copy()
        ii = np.argwhere(self.grid != 1)
        self.points = self.origin + self.res * ii
        self.states = self.grid[tuple(ii.T)]
        self.point_rows = np.full(self.grid.shape, -1, dtype=np.int32)
        self.point_rows[tuple(ii.T)] = np.arange(len(ii),dtype=np.int32)
        occupied = ii[self.states == 2]
        self.occupied = self.origin + self.res * occupied
        self.shape = np.array(self.grid.shape)

    def nearby(self, point, radius):
        """Indices of non-free lattice centers inside the closed query sphere."""
        lower=np.maximum(0,np.floor((point-radius-self.origin)/self.res).astype(int))
        upper=np.minimum(self.shape,np.ceil((point+radius-self.origin)/self.res).astype(int)+1)
        if np.any(lower>=upper):return np.empty(0,dtype=np.int32)
        block=self.point_rows[tuple(slice(a,b) for a,b in zip(lower,upper))]
        ids=block[block>=0]
        delta=self.points[ids]-point
        return ids[np.einsum("ij,ij->i",delta,delta)<=radius*radius+1e-15]

    def indices(self, point):
        return np.floor((point - self.origin) / self.res + 0.5).astype(int)

    def foreground_unknown_count(self, o, d, near):
        # Diagnostic only, include exact centre-lattice crossings on the segment.
        finish = o + d * near
        u = (o - self.origin) / self.res + 0.5
        v = (finish - self.origin) / self.res + 0.5
        cuts = [0.0, 1.0]
        for a, b in zip(u, v):
            if abs(a - b) > 1e-12:
                edges = np.arange(math.floor(min(a, b)) + 1, math.ceil(max(a, b)))
                cuts.extend(((edges - a) / (b - a)).tolist())
        edges = np.unique(cuts)
        pos = o + ((edges[:-1] + edges[1:]) * near / 2)[:, None] * d
        idx = np.unique(self.indices(pos), axis=0)
        inside = np.all((idx >= 0) & (idx < self.shape), axis=1)
        return int((~inside).sum() + np.sum(self.grid[tuple(idx[inside].T)] == 0))


class ViewpointSearch:
    """One bounded proposal per call; only the caller accepts or executes it."""

    def __init__(
        self,
        runtime,
        envelope,
        *,
        pixel_stride=8,
        original_unknown_m=0.0,
        occupied_margin_m=0.0,
        speed_envelope=None,
        known_ground_z=0.0,
        pose_count=8192,
    ):
        self.robot = _BatchRobot(runtime)
        self.limits = (np.asarray(runtime.q_min_np), np.asarray(runtime.q_max_np))
        self.sensor_chains = runtime.sensor_chains
        self.mount_links = [
            next(j.child for j in reversed(chain) if j.type != "fixed")
            for chain in self.sensor_chains
        ]
        self.collision_chains = runtime.collision_chains
        self.model_sha = _sha(runtime.self_filter_urdf_path)
        self.optics_sha = _sha(runtime.reference_urdf_path)
        if isinstance(envelope, (str, Path)):
            envelope = json.loads(Path(envelope).read_text())
        if (
            envelope.get("schema") != "care_tracking_envelope_v1"
            or envelope["urdf_sha256"] != self.model_sha
        ):
            raise ValueError("Tracking calibration does not match collision model")
        self.margins = {
            k: max(
                float(original_unknown_m),
                v["tracking_inflation_m"],
                v["p999_m"] + 0.001,
            )
            for k, v in envelope["links"].items()
        }
        if (
            any(not np.isfinite(v) or v <= 0 for v in self.margins.values())
            or occupied_margin_m < 0
        ):
            raise ValueError("Invalid clearance contract")
        self.occupied_margin = float(occupied_margin_m)
        self.occupied_floors = {}
        self.stationary_contract = None
        if speed_envelope is not None:
            speed = (json.loads(Path(speed_envelope).read_text())
                     if isinstance(speed_envelope,(str,Path)) else speed_envelope)
            if (speed.get("schema")!="care_tracking_speed_envelope_v1" or
                    speed.get("urdf_sha256")!=self.model_sha or
                    speed.get("endpoint_urdf_sha256")!=self.optics_sha or
                    speed.get("speed_edges_mps")!=[.000001,.02,.05,.1,.2] or
                    speed.get("speed_bins",[])[0:1]!=["stationary"]):
                raise ValueError("Viewpoint speed calibration identity mismatch")
            for link,old in list(self.margins.items()):
                values=np.asarray(speed["links"][link]["margin_m"],dtype=float)
                if values.shape!=(6,) or not np.isfinite(values).all() or np.any(values<.001):
                    raise ValueError("Invalid viewpoint speed calibration for "+link)
                self.margins[link]=max(float(original_unknown_m),float(values[0]))
                self.occupied_floors[link]=max(old,self.margins[link],self.occupied_margin)
            self.stationary_contract = dict(
                native_base_floor_m=float(original_unknown_m),
                unknown_m=self.margins.copy(),
                occupied_m=self.occupied_floors.copy(),
            )
        self.ground = known_ground_z
        self.pixels = _pixels(runtime.reference_urdf_path, pixel_stride)
        self.radii = []
        self.active = []
        marks = []
        for i, p in enumerate(self.robot.solids):
            g = p["geometry"]
            if p["type"] == "box":
                side = np.asarray(g.size) / 2
            elif p["type"] == "cylinder":
                side = np.array([g.radius, g.radius, g.length / 2])
            else:
                side = np.full(3, g.radius)
            radius = (
                np.hypot(g.radius, g.length / 2)
                if p["type"] == "cylinder"
                else g.radius
                if p["type"] == "sphere"
                else np.linalg.norm(side)
            )
            self.radii.append(radius)
            marks.append(np.vstack((np.zeros(3), np.eye(3) * side, -np.eye(3) * side)))
            if p["link"] != "base_link":
                if p["link"] not in self.margins:
                    raise ValueError("No E1 calibration for " + p["link"])
                self.active.append(i)
        self.radii = np.array(self.radii)
        self.marks = self.robot.tensor(np.stack(marks))
        hx, hy = np.tan(np.deg2rad([runtime.cons_hfov, runtime.cons_vfov]) / 2)
        normals = np.array(
            [[1, 0, hx], [-1, 0, hx], [0, 1, hy], [0, -1, hy], [0, 0, 1], [0, 0, -1.0]]
        )
        self.normals = self.robot.tensor(
            normals / np.linalg.norm(normals, axis=1)[:, None]
        )
        self.offsets = self.robot.tensor(
            np.array([0.0, 0.0, 0.0, 0.0, -runtime.cons_z_min, runtime.cons_z_max])
            - runtime.cons_delta
        )
        self.cpu_normals = normals / np.linalg.norm(normals, axis=1)[:, None]
        self.cpu_offsets = (
            np.array([0.0, 0.0, 0.0, 0.0, -runtime.cons_z_min, runtime.cons_z_max])
            - runtime.cons_delta
        )
        self.count = int(pose_count)
        unit = torch.quasirandom.SobolEngine(7, scramble=True, seed=614014).draw(
            self.count
        )
        rng = torch.Generator().manual_seed(614015)
        unit = unit[torch.randperm(self.count, generator=rng)]
        self.unit = unit.to(self.robot.device)
        self.noise = torch.erfinv(
            torch.clamp(2 * self.unit - 1, -0.99999, 0.99999)
        ) * math.sqrt(2.0)
        if self.robot.device.type == "cuda":
            with torch.no_grad():
                # Initialize the actual FK/CUDA kernels before the first bounded request.
                self.robot.poses(
                    self.robot.lo + self.unit[:512] * (self.robot.hi - self.robot.lo)
                )
            torch.cuda.synchronize(self.robot.device)
        self.lock = threading.Lock()
        self.work = threading.Condition()
        self.task = None
        self.thread = threading.Thread(
            target=self._worker, name="care-viewpoint-search", daemon=True
        )
        self.ready = threading.Event()
        self.prime_error = None
        self.thread.start()
        self.ready.wait()
        if self.prime_error:
            raise RuntimeError(
                "Unable to initialize viewpoint kernels: " + self.prime_error
            )

    @classmethod
    def from_node(cls, node, envelope):
        import rospy

        runtime = getattr(node, "_per_sensor_runtime", node)
        if runtime is None:raise ValueError("The per-sensor geometry is required for viewpoint search")
        stride = rospy.get_param("/tof_fusion_self_filter/ray_pixel_stride", 8)
        scheduled = os.getenv("CARE_SPEED_SCHEDULED_MARGIN") == "true"
        floor_key = "/trajectory_vbc_selector_node/trajectory_vbc/swept_volume_margin_m"
        if scheduled:
            floor = _scheduled_candidate_floor(
                os.getenv("VBC_SWEPT_VOLUME_MARGIN_M"), rospy.get_param(floor_key, None)
            )
        else:
            floor = rospy.get_param(floor_key, 0.025)
        occ = rospy.get_param(
            "/optimized_trajectory_continuity/final_occupied_hard_margin_m", 0.0
        )
        options=dict(pixel_stride=int(stride),original_unknown_m=float(floor),occupied_margin_m=float(occ))
        if scheduled:
            options["speed_envelope"]=os.environ["CARE_SPEED_ENVELOPE_FILE"]
        if torch.device(runtime.device).type=="cuda":
            return cls(runtime,envelope,**options)
        from viewpoint_gpu_process import GPUViewpointProcess
        return GPUViewpointProcess(runtime,envelope,options)

    def search(self, snapshot, measured_q, target_cell, deadline_monotonic=None):
        begin = time.monotonic()
        deadline = min(
            begin + 0.300,
            float("inf") if deadline_monotonic is None else float(deadline_monotonic),
        )
        item = SimpleNamespace(
            done=threading.Event(), cancel=threading.Event(), reply=None
        )
        base = dict(
            target_cell=list(target_cell), snapshot_stamp_ns=snapshot.get("stamp_ns")
        )
        if not self.lock.acquire(blocking=False):
            return dict(
                status="busy", **base, elapsed_ms=(time.monotonic() - begin) * 1000
            )
        dispatched = False
        try:
            if deadline <= begin:
                return dict(status="timeout", **base, elapsed_ms=0.0)
            item.packet = dict(snapshot)
            item.packet["state"] = np.array(snapshot["state"], copy=True)
            item.q = np.array(measured_q, dtype=float)
            item.cell = tuple(target_cell)
            # Reserve host scheduling and serialization time. The worker may
            # finish a kernel after cancellation, but its reply cannot escape.
            guard = min(0.025, (deadline - begin) * 0.15)
            item.deadline = deadline - guard
            with self.work:
                self.task = item
                dispatched = True
                self.work.notify()
            if not item.done.wait(max(0.0, deadline - time.monotonic() - guard)):
                item.cancel.set()
                return dict(
                    status="timeout",
                    **base,
                    counts=dict(getattr(item, "counts", {})),
                    elapsed_ms=(time.monotonic() - begin) * 1000,
                )
            reply = item.reply
            if time.monotonic() >= deadline:
                return dict(
                    status="timeout",
                    counts=dict(getattr(item, "counts", {})),
                    **base,
                    elapsed_ms=(time.monotonic() - begin) * 1000,
                )
            return dict(reply, **base, elapsed_ms=(time.monotonic() - begin) * 1000)
        except (TypeError, KeyError, ValueError) as exc:
            return dict(
                status="invalid_input_or_device",
                detail=str(exc),
                **base,
                elapsed_ms=(time.monotonic() - begin) * 1000,
            )
        finally:
            # The GPU worker owns the slot until all outstanding kernels end.
            if not dispatched:
                self.lock.release()

    def _worker(self):
        if self.robot.device.type == "cuda":
            # Warm on a tiny all-unknown numerical grid; the response is
            # discarded. No caller, token, observation or proposal exists.
            fake = SimpleNamespace(
                packet=dict(
                    state=np.zeros((6, 6, 6), np.uint8),
                    resolution=0.05,
                    origin=[0.0, 0.0, 0.0],
                    stamp_ns=1,
                    frame="base_link",
                ),
                cell=(3, 3, 3),
                q=(self.limits[0] + self.limits[1]) / 2,
                cancel=threading.Event(),
                deadline=float("inf"),
                max_poses=512,
            )
            try:
                with torch.no_grad():
                    self._solve(fake)
                torch.cuda.synchronize(self.robot.device)
            except Exception as exc:
                self.prime_error = str(exc)
                return
            finally:
                self.ready.set()
        else:
            self.ready.set()
        while True:
            with self.work:
                self.work.wait_for(lambda: self.task is not None)
                item = self.task
                self.task = None
            try:
                with torch.no_grad():
                    item.reply = self._solve(item)
            except (ValueError, KeyError, RuntimeError, ArithmeticError) as exc:
                item.reply = dict(status="invalid_input_or_device", detail=str(exc))
            finally:
                self.lock.release()
                item.done.set()

    def _clearance(self, scene, poses, cuts=None):
        limits = {}
        bound = 0.04
        for i in self.active:
            p = self.robot.solids[i]
            link = p["link"]
            T = poses[i]
            o = T[:3, 3]
            margin = self.margins[link]
            occupied_margin = getattr(self,"occupied_floors",{}).get(link,self.occupied_margin)
            # The exact oriented bounding box gives a conservative distance
            # to the exterior. A sphere around link1 would intersect the floor.
            radius = self.radii[i]
            extent = _axis_extent(p, T[:3, :3])
            outside = np.min(
                np.r_[
                    o - extent - (scene.origin - 0.5 * scene.res),
                    scene.origin + (scene.shape - 0.5) * scene.res - o - extent,
                ]
            )
            if outside < margin:
                return None
            ids=scene.nearby(o,radius+max(bound,margin,occupied_margin))
            distances = (
                _sdf(p, (scene.points[ids] - o) @ T[:3, :3])
                if len(ids)
                else np.empty(0)
            )
            occupied = scene.states[ids] == 2
            u = min(
                outside,
                float(distances[~occupied].min())
                if (~occupied).any()
                else max(bound, margin + 0.001),
            )
            o_dist = (
                float(distances[occupied].min())
                if occupied.any()
                else max(bound, occupied_margin + 0.001)
            )
            if u <= margin + 1e-6 or o_dist <= occupied_margin + 1e-6:
                if cuts is not None and len(ids):
                    reserves = distances - np.where(
                        occupied, occupied_margin, margin
                    )
                    j = int(np.argmin(reserves))
                    if reserves[j] <= 1e-6:
                        cuts[(i, int(ids[j]))] = (
                            tuple(scene.points[ids[j]]),
                            float(occupied_margin if occupied[j] else margin),
                        )
                return None
            old = limits.setdefault(link, [bound, bound])
            old[0] = min(old[0], u)
            old[1] = min(old[1], o_dist)
        return {
            k: dict(
                unknown_clearance_lower_m=v[0],
                occupied_clearance_lower_m=v[1],
                required_unknown_m=self.margins[k],
                required_occupied_m=getattr(self,"occupied_floors",{}).get(k,self.occupied_margin),
            )
            for k, v in limits.items()
        }

    def _final_geometry(self, q, sid, target, scene):
        joint_map = dict(zip(DEFAULT_JOINT_NAMES, q))
        head = fk_transform(self.sensor_chains[sid], joint_map)
        normals = self.cpu_normals @ head[:3, :3].T
        margin = float(
            np.min(
                normals @ (target - head[:3, 3])
                + self.cpu_offsets
                - scene.res / 2 * np.abs(normals).sum(1)
            )
        )
        if margin < 0.0:
            return None
        links = {}
        parts = []
        for chain, part in zip(self.collision_chains, self.robot.solids):
            if part["link"] not in links:
                links[part["link"]] = fk_transform(chain, joint_map)
            parts.append(links[part["link"]] @ part["origin"])
        clearance = self._clearance(scene, parts)
        if clearance is None:
            return None
        ray = self._witness(scene, target, head, parts, sid)
        return (margin, clearance, ray) if ray else None

    def _witness(self, scene, target, pose, solids, sid):
        uv, camera, near, far = self.pixels[sid]
        o = pose[:3, 3]
        directions = camera @ pose[:3, :3].T
        a, b = _slabs(o, directions, target[None, :], scene.res / 2)
        a = a[:, 0]
        b = b[:, 0]
        passed = (
            (a > 0.0)
            & (b >= a)
            & (a * camera[:, 2] >= near)
            & (b * camera[:, 2] <= far)
        )
        ids = np.flatnonzero(passed)
        if not len(ids):
            return None
        rays = directions[ids]
        hi = b[ids]
        lo = a[ids]
        mount = getattr(self, "mount_links", [None] * 8)[sid]
        body = _ray_body(o, rays, self.robot.solids, solids, mount)
        if len(scene.occupied):
            oa, ob = _slabs(o, rays, scene.occupied, scene.res / 2)
            depth = np.where(
                (ob >= np.maximum(oa, 0.0)) & (ob > 1e-8), np.maximum(oa, 0.0), np.inf
            )
            nearest = depth.argmin(axis=1)
            env = depth[np.arange(len(ids)), nearest]
        else:
            nearest = np.full(len(ids), -1)
            env = np.full(len(ids), np.inf)
        floor = np.full(len(ids), np.inf)
        if self.ground is not None:
            down = rays[:, 2] < -1e-12
            floor[down] = (float(self.ground) - o[2]) / rays[down, 2]
            floor[floor < 0.0] = np.inf
        backing = np.minimum(env, floor)
        corrected = os.getenv("CARE_NO_RETURN_FREE") == "true"
        if corrected:
            known_depth = np.minimum(backing, body)
            no_return = known_depth * camera[ids, 2] > far
            no_return_depth = min(far, float(os.getenv("CARE_NO_RETURN_FREE_MAX_DEPTH", ".75")))
            end = np.where(no_return, no_return_depth / camera[ids, 2], known_depth)
            usable_chord = np.minimum(hi, end - .025) - np.maximum(lo, near / camera[ids, 2])
            valid = (usable_chord >= .025) & (end - .025 - near / camera[ids, 2] >= .05)
        else:
            end = backing
            no_return = np.zeros(len(ids), dtype=bool)
            usable_chord = hi - lo
            valid = (
                np.isfinite(backing)
                & (backing > hi + 1e-8)
                & (backing * camera[ids, 2] >= near)
                & (backing * camera[ids, 2] <= far)
                & (body > backing + 1e-8)
            )
        candidates = np.flatnonzero(valid)
        if not len(candidates):
            return None
        # Choose the ray with greatest traversal through the closed target.
        j = int(candidates[np.argmax(usable_chord[candidates])])
        pixel = int(ids[j])
        known = env[j] <= floor[j] and (not corrected or env[j] <= body[j])
        if no_return[j]:
            background_kind = "no_return_expected"
        elif corrected and body[j] < backing[j]:
            background_kind = "known_body"
        else:
            background_kind = "known_occupied" if known else "ground"
        return dict(
            sensor_id=int(sid),
            pixel_uv=uv[pixel].tolist(),
            origin_m=o.tolist(),
            direction=rays[j].tolist(),
            target_entry_m=float(lo[j]),
            target_exit_m=float(hi[j]),
            background_range_m=float(end[j]),
            background_optical_z_m=float(end[j] * camera[pixel, 2]),
            background_kind=background_kind,
            background_cell=scene.indices(scene.occupied[nearest[j]]).tolist()
            if known and not no_return[j]
            else None,
            known_occluder_before_target=False,
            primitive_occluder_before_return=False,
            sampled_pixels_through_target=int(len(ids)),
            pixels_with_supported_return=int(len(candidates)),
            foreground_unknown_cells=scene.foreground_unknown_count(o, rays[j], lo[j]),
        )

    def _solve(self, item):
        scene = _Snapshot(item.packet)
        key = np.asarray(item.cell)
        if (
            key.shape != (3,)
            or not np.issubdtype(key.dtype, np.integer)
            or np.any(key < 0)
            or np.any(key >= scene.shape)
            or scene.grid[tuple(key)] != 0
        ):
            return dict(status="invalid_target")
        q0 = item.q
        if (
            q0.shape != (7,)
            or not np.isfinite(q0).all()
            or np.any(q0 < self.limits[0] - 1e-5)
            or np.any(q0 > self.limits[1] + 1e-5)
        ):
            return dict(status="invalid_measured_state")
        center = scene.origin + key * scene.res
        T = self.robot.tensor
        torch_grid = torch.as_tensor(scene.grid, device=self.robot.device)
        target = T(center)
        origin = T(scene.origin)
        shape = torch.tensor(scene.shape, device=self.robot.device)
        measured = T(q0)
        floor_arr = T([self.margins.get(p["link"], 0.0) for p in self.robot.solids])
        occupied_floor = T([self.occupied_floors.get(p["link"],self.occupied_margin) for p in self.robot.solids])
        sizes = T(
            np.asarray(
                [
                    (
                        np.asarray(p["geometry"].size) / 2
                        if p["type"] == "box"
                        else [
                            p["geometry"].radius,
                            p["geometry"].radius,
                            p["geometry"].length / 2,
                        ]
                        if p["type"] == "cylinder"
                        else [p["geometry"].radius] * 3
                    )
                    for p in self.robot.solids
                ]
            )
        )
        kinds = torch.tensor(
            [p["type"] == "box" for p in self.robot.solids], device=self.robot.device
        )
        spheres = torch.tensor(
            [p["type"] == "sphere" for p in self.robot.solids], device=self.robot.device
        )
        active = torch.tensor(self.active, device=self.robot.device)
        limits = self.robot.hi - self.robot.lo
        # The fixed Sobol ensemble contains measured-local, near-upright
        # distal, and full physical joint-range proposals on every microbatch.
        counts = dict(
            poses=0,
            whole_fov_pairs=0,
            proxy_clear_pairs=0,
            proxy_clear_poses=0,
            full_clearance_rejects=0,
            tested_clear_poses=0,
            optical_background_rejects=0,
        )
        item.counts = counts
        elites = None
        cuts = {}
        for begin in range(
            0, min(getattr(item, "max_poses", self.count), self.count), 512
        ):
            if item.cancel.is_set() or time.monotonic() > item.deadline - 0.005:
                return dict(status="timeout", counts=counts)
            unit = self.unit[begin : begin + 512]
            noise = self.noise[begin : begin + 512]
            n = len(unit)
            row = torch.arange(n, device=self.robot.device)
            which = row % 32
            scale = T([0.035, 0.12, 0.35, 0.7, 1.45, 0.10, 0.23, 1.0]).index_select(
                0, which % 8
            )
            q = measured + noise * scale[:, None]
            global_q = self.robot.lo + unit * limits
            q = torch.where((which == 7)[:, None], global_q, q)
            # Vary rotation at one joint or on a wrist/roll subchain with
            # proximal bends fixed. A near-upright arm can reorient several
            # heads without sweeping the entire elbow outside known space.
            joints = torch.arange(7, device=self.robot.device)[None, :]
            single = joints == ((which - 8) % 7)[:, None]
            wrist = joints >= (which % 3 + 4)[:, None]
            rolls = joints % 2 == 0
            sparse = torch.where(
                (which < 15)[:, None],
                single,
                torch.where((which < 23)[:, None], wrist, rolls),
            )
            anchored = measured + noise * torch.where(
                (which % 2 == 0)[:, None], 0.0, 0.035
            )
            q = torch.where(
                (which >= 8)[:, None], torch.where(sparse, global_q, anchored), q
            )
            if elites is not None:
                # Refine camera-specific elites with three different costs of
                # violating the observed-space boundary. This lets the search
                # improve orientation from a safe seed or retreat from a
                # visible seed just outside the measured volume.
                n_elite = n // 2
                parent = elites[row[:n_elite] % len(elites)]
                radii = T([0.035, 0.09, 0.20, 0.44])
                width = radii[
                    (row[:n_elite] // len(elites) + begin // 512) % len(radii)
                ]
                q[:n_elite] = parent + noise[:n_elite] * width[:, None]
            q = torch.maximum(self.robot.lo, torch.minimum(self.robot.hi, q))
            q[0] = measured
            optics, parts = self.robot.poses(q)
            ray3 = optics[:, :, :3, 3]
            rx = optics[:, :, :3, :3] @ self.normals.T
            delta = target - ray3
            margin = (
                (delta[:, :, :, None] * rx).sum(2)
                + self.offsets
                - scene.res / 2 * rx.abs().sum(2)
            ).amin(-1)
            # Each proxy rejection is witnessed by an actual forbidden centre
            # inside an actual solid's inflation. A winner gets an independent
            # full nearby-centre scan, including solids missed by these probes.
            R = parts[:, :, :3, :3]
            o = parts[:, :, :3, 3]
            markers = self.marks[None, ...] @ R.transpose(-1, -2) + o[:, :, None, :]
            grid_id = torch.floor((markers - origin) / scene.res + 0.5).long()
            ijk = torch.maximum(
                torch.zeros_like(grid_id), torch.minimum(grid_id, shape - 1)
            )
            state = torch_grid[ijk[..., 0], ijk[..., 1], ijk[..., 2]]
            delta_c = origin + ijk * scene.res - o[:, :, None, :]
            local = delta_c @ R
            box = local.abs() - sizes[None, :, None, :]
            cyl = torch.stack(
                (
                    torch.linalg.norm(local[..., :2], dim=-1) - sizes[None, :, None, 0],
                    local[..., 2].abs() - sizes[None, :, None, 2],
                ),
                dim=-1,
            )
            db = torch.linalg.norm(torch.clamp(box, min=0.0), dim=-1) + torch.clamp(
                box.amax(-1), max=0.0
            )
            dc = torch.linalg.norm(torch.clamp(cyl, min=0.0), dim=-1) + torch.clamp(
                cyl.amax(-1), max=0.0
            )
            true_sdf = torch.where(kinds[None, :, None], db, dc)
            true_sdf = torch.where(
                spheres[None, :, None],
                torch.linalg.norm(local, dim=-1) - sizes[None, :, None, 0],
                true_sdf,
            )
            invalid = ((state == 0) & (true_sdf <= floor_arr[None, :, None])) | (
                (state == 2) & (true_sdf <= occupied_floor[None,:,None])
            )
            body_ok = ~invalid.index_select(1, active).any(dim=2).any(dim=1)
            slack = torch.where(
                state == 0,
                true_sdf - floor_arr[None, :, None],
                torch.where(
                    state == 2,
                    true_sdf - occupied_floor[None,:,None],
                    torch.full_like(true_sdf, 0.06),
                ),
            )
            worst = slack.index_select(1, active).amin(dim=(1, 2))
            if cuts:
                # A full CPU scan can expose a forbidden centre between GPU
                # probes. Reuse that exact centre in the subsequent search.
                ii = torch.tensor([k[0] for k in cuts], device=self.robot.device)
                xx = T([v[0] for v in cuts.values()]) - o.index_select(1, ii)
                local_w = (xx[:, :, None, :] @ R.index_select(1, ii)).squeeze(2)
                size_w = sizes.index_select(0, ii)
                delta_b = local_w.abs() - size_w
                delta_c = torch.stack(
                    (
                        torch.linalg.norm(local_w[:, :, :2], dim=-1) - size_w[:, 0],
                        local_w[:, :, 2].abs() - size_w[:, 2],
                    ),
                    dim=2,
                )
                dbox = torch.linalg.norm(delta_b.clamp(min=0.0), dim=2) + delta_b.amax(
                    2
                ).clamp(max=0.0)
                dcyl = torch.linalg.norm(delta_c.clamp(min=0.0), dim=2) + delta_c.amax(
                    2
                ).clamp(max=0.0)
                dw = torch.where(
                    kinds[ii],
                    dbox,
                    torch.where(
                        spheres[ii],
                        torch.linalg.norm(local_w, dim=2) - size_w[:, 0],
                        dcyl,
                    ),
                ) - T([v[1] for v in cuts.values()])
                witness_slack = dw.amin(1)
                worst = torch.minimum(worst, witness_slack)
                body_ok &= witness_slack > 0.0
            ranks = (
                margin[:, None, :]
                + torch.clamp(worst, max=0.0)[:, None, None]
                * T([1.0, 4.0, 12.0])[None, :, None]
            )
            chosen = torch.topk(ranks, k=3, dim=0).indices.flatten().unique()
            elites = q.index_select(0, chosen)
            qualified = (margin >= 2e-6) & body_ok[:, None]
            cost = ((q - measured).abs() / (limits + 0.0001)).amax(1)
            # Prefer a reachable floor backing when present. Known occupied
            # boxes and all sensor rays are still checked exactly below.
            axial = torch.sum(delta * optics[:, :, 0:3, 2], dim=2)
            ground_score = torch.zeros_like(margin)
            if self.ground is not None:
                fraction = (float(self.ground) - ray3[:, :, 2]) / torch.where(
                    delta[:, :, 2].abs() > 1e-8, delta[:, :, 2], torch.ones_like(margin)
                )
                available = (
                    (fraction > 1.0)
                    & (fraction * axial < 0.79)
                    & (delta[:, :, 2] < 0.0)
                )
                ground_score = available.float() * 0.09
            score = margin.clamp(max=0.06) + ground_score - 0.21 * cost[:, None]
            score = torch.where(qualified, score, torch.full_like(score, -1e6))
            top, indices = torch.topk(score.flatten(), min(80, n * 8))
            top, indices = top.cpu().numpy(), indices.cpu().numpy()
            counts["poses"] += n
            counts["proxy_clear_poses"] += int(body_ok.sum().item())
            if body_ok.any():
                best = float(margin[body_ok].max().item())
                counts["best_whole_fov_on_proxy_clear_m"] = max(
                    counts.get("best_whole_fov_on_proxy_clear_m", -float("inf")), best
                )
            has_view = (margin >= 2e-6).any(dim=1)
            if has_view.any():
                best = float(worst[has_view].max().item())
                counts["best_proxy_clearance_reserve_on_whole_fov_m"] = max(
                    counts.get(
                        "best_proxy_clearance_reserve_on_whole_fov_m", -float("inf")
                    ),
                    best,
                )
            counts["whole_fov_pairs"] += int((margin >= 2e-6).sum().item())
            counts["proxy_clear_pairs"] += int(qualified.sum().item())
            good = indices[top > -1e5]
            if not len(good):
                continue
            sel = np.unique(good // 8)
            sel_gpu = torch.as_tensor(sel, device=self.robot.device)
            qq = q.index_select(0, sel_gpu).cpu().numpy().astype(float)
            oo = optics.index_select(0, sel_gpu).cpu().numpy().astype(float)
            ss = parts.index_select(0, sel_gpu).cpu().numpy().astype(float)
            cached = {}
            for flat in good:
                if item.cancel.is_set() or time.monotonic() > item.deadline - 0.003:
                    return dict(status="timeout", counts=counts)
                pose_id, sid = divmod(int(flat), 8)
                i = int(np.searchsorted(sel, pose_id))
                if i not in cached:
                    cached[i] = self._clearance(scene, ss[i], cuts)
                    if cached[i] is None:
                        counts["full_clearance_rejects"] += 1
                        counts["full_scan_witness_centers"] = len(cuts)
                    else:
                        counts["tested_clear_poses"] += 1
                if cached[i] is None:
                    continue
                witness = self._witness(scene, center, oo[i, sid], ss[i], sid)
                if witness is None:
                    counts["optical_background_rejects"] += 1
                    continue
                exact_q = np.clip(qq[i], *self.limits)
                exact = self._final_geometry(exact_q, sid, center, scene)
                if exact is None:
                    continue
                certified_margin, clearance, witness = exact
                return dict(
                    status="found",
                    q_view=exact_q.tolist(),
                    sensor_id=sid,
                    conservative_margin_m=certified_margin,
                    target_center_m=center.tolist(),
                    evidence=witness,
                    clearance_by_link=clearance,
                    counts=counts,
                    device=str(self.robot.device),
                    collision_urdf_sha256=self.model_sha,
                    optical_urdf_sha256=self.optics_sha,
                )
        return dict(status="no_candidate", counts=counts)
