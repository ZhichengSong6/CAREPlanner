"""H3 path search on an immutable online grid. The only environment input is that grid."""

import ctypes
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from certified_path_contract import path_record, canonical
from unified_margin import LINKS, UnifiedMargin


def geometry_modules():
    # The publisher and replay import the same exact collision checker and RRT.
    import rospkg

    try:
        install = (
            Path(rospkg.RosPack().get_path("egocentric_arm_planner"))
            / "certified_geometry/experiments/online_handoff_612"
        )
    except rospkg.ResourceNotFound:
        install = None
    for directory in (
        os.getenv("CARE_CERTIFIED_GEOMETRY_ROOT"),
        install,
        Path(__file__).resolve().parents[3] / "experiments/online_handoff_612",
    ):
        if directory and (Path(directory) / "oracle_path.py").is_file():
            sys.path.insert(0, str(directory))
            import oracle_path, oracle_ray_model, monitor_grid_replay

            return oracle_path, oracle_ray_model, monitor_grid_replay
    raise RuntimeError("certified_geometry_not_installed")


class Body:
    def __init__(self, urdf, model):
        self.robot = model.RobotGeometry(urdf)
        parts = model.urdf_parts(ET.parse(urdf).getroot(), "collision")
        self.nbody = len(parts)
        self.links, self.kinds, self.sizes, self.offset, self.names = map(
            list, zip(*parts)
        )
        self.offset = np.asarray(self.offset)

    def frames(self, q):
        transforms = self.robot.poses(set(self.links), np.atleast_2d(q))
        return np.stack([transforms[p] for p in self.links], axis=1) @ self.offset, None


class GpuSamples:
    """Generate a batch of seven-dimensional uniform samples on the host's CUDA device."""

    def __init__(self):
        self.cuda = self.curand = None

    def _library(self, name):
        found = ctypes.util.find_library(name)
        return ctypes.CDLL(found or ("/usr/local/cuda/lib64/lib" + name + ".so"))

    def batch(self, seed, n):
        if self.cuda is None:
            self.cuda, self.curand = self._library("cudart"), self._library("curand")

        def check(code):
            if code != 0:
                raise RuntimeError("certified_gpu_status_" + str(code))

        p, generator = ctypes.c_void_p(), ctypes.c_void_p()
        out = np.empty((n, 7), dtype=np.float64)
        check(self.cuda.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(out.nbytes)))
        try:
            check(self.curand.curandCreateGenerator(ctypes.byref(generator), 100))
            try:
                check(
                    self.curand.curandSetPseudoRandomGeneratorSeed(
                        generator, ctypes.c_ulonglong(seed)
                    )
                )
                check(
                    self.curand.curandGenerateUniformDouble(
                        generator, p, ctypes.c_size_t(out.size)
                    )
                )
                check(
                    self.cuda.cudaMemcpy(
                        ctypes.c_void_p(out.ctypes.data),
                        p,
                        ctypes.c_size_t(out.nbytes),
                        2,
                    )
                )
            finally:
                self.curand.curandDestroyGenerator(generator)
        finally:
            self.cuda.cudaFree(p)
        return out


class PathSearch:
    def __init__(self, urdf, envelope, occupied_table, phase_path=None):
        self.geom, optics, self.grid = geometry_modules()
        body = Body(urdf, optics)
        if phase_path:
            from phase_envelope import PhaseEnvelope

            self.table = PhaseEnvelope.load(phase_path, urdf, body.robot.joints)
        else:
            self.table = UnifiedMargin.load(envelope, urdf, body.robot.joints)
        previous = json.loads(Path(occupied_table).read_bytes())["links"]
        prior = {link: previous[link]["tracking_inflation_m"] for link in LINKS}
        geom_dir = Path(self.geom.__file__).resolve().parent
        manifest = geom_dir / "certified_kernel.json"
        prebuilt = None
        if manifest.is_file():
            record = json.loads(manifest.read_bytes())
            prebuilt = geom_dir / (record["source_sha256"][:20] + ".so")
            source = geom_dir / "oracle_clearance.cpp"
            if (
                hashlib.sha256(source.read_bytes()).hexdigest()
                != record["source_sha256"]
                or hashlib.sha256(prebuilt.read_bytes()).hexdigest()
                != record["binary_sha256"]
            ):
                raise ValueError("certified_geometry_deployment_mismatch")
        self.cert = self.geom.Certificates(body, self.table, prior, prebuilt=prebuilt)
        self.margins = np.zeros((8, 2))
        self.missing_phase_bins = []
        for i, link in enumerate(LINKS, 1):
            if phase_path:
                row = self.table.rows[link]
                highest = []
                for phase, bins in row["phases"].items():
                    for k, b in enumerate(bins):
                        if (
                            k
                            and self.table.edges[k - 1]
                            >= row["max_calibrated_speed_mps"]
                        ) or (phase == "hold" and k):
                            continue
                        if b is None:
                            self.missing_phase_bins.append(
                                dict(link=link, phase=phase, speed_bin=k)
                            )
                        else:
                            highest.append(b["r_m"])
                margin = max(highest, default=float("inf"))
            else:
                margin = self.table.at_speed(link, self.table.rows[link][1]).r_m
            self.margins[i] = [margin, margin + max(0.0, prior[link] - 0.005)]
        self.profile = None
        if os.getenv("CARE_CERTIFIED_SPEED_PROFILE") == "true":
            if phase_path:
                raise ValueError("certified_speed_profile_requires_g2")
            from certified_speed_profile import NativeReferenceAudit

            self.profile = NativeReferenceAudit(urdf, self.table.sha256)
            self.margins = self.cert.margins((0.0,) * 7)
        self.gpu = GpuSamples()

    def run(
        self,
        start,
        goals,
        stamp,
        state,
        occupied_check,
        deadline,
        gpu=None,
        horizon=0.25,
        joint_limit=2.0,
        max_knots=50,
    ):
        q = np.asarray(start, dtype=float)
        goals = np.asarray(goals, dtype=float)
        if (
            q.shape != (7,)
            or goals.ndim != 2
            or goals.shape[1] != 7
            or not len(goals)
            or not np.isfinite(q).all()
            or not np.isfinite(goals).all()
        ):
            raise ValueError("certified_invalid_request")
        state = np.ascontiguousarray(state, dtype=np.uint8).reshape(-1)
        if len(state) != np.prod(self.cert.dims) or np.any(state > 2):
            raise ValueError("certified_invalid_map")

        def budget():
            if time.monotonic() >= deadline:
                raise TimeoutError("certification_deadline")

        def verify(batch):
            budget()
            for pose, body in zip(batch, self.cert.body_pose(batch)):
                budget()
                fail = self.cert.check(pose, body, state, self.margins)
                if fail:
                    if self.profile:
                        fail["configuration"] = pose.tolist()
                        if fail.get("signed_reserve_m") is not None:
                            fail["deficit_m"] = max(0., -fail["signed_reserve_m"])
                    return fail
            return None

        map_hash = hashlib.sha256(state.tobytes()).hexdigest()
        if self.missing_phase_bins:
            # The caller still receives its named, map-bound refusal so NORMAL
            # can resume. No route can use a partially calibrated global domain.
            return None, dict(
                reason="certified_phase_without_evidence",
                missing_phase_bins=self.missing_phase_bins,
                envelope_sha256=self.table.sha256,
                grid_sha256=map_hash,
            )
        if self.profile:
            self.profile.set_grid(
                state, self.cert.dims, self.geom.replay.LO, self.geom.replay.RES, stamp
            )
        start_failure = verify(q[None, :])
        if start_failure:
            return None, dict(
                reason="start_infeasible", witness=start_failure, grid_sha256=map_hash
            )
        feasible = []
        goal_witnesses = []
        for goal in goals:
            budget()
            witness = verify(goal[None, :])
            if witness is None:
                feasible.append(goal)
            else:
                goal_witnesses.append(dict(q=goal.tolist(), **witness))
        if not feasible:
            return None, dict(
                reason="goals_infeasible",
                grid_sha256=map_hash,
                witnesses=goal_witnesses,
            )
        occupied = self.geom.replay.COORDS[np.flatnonzero(state == 2)]

        def edge(a, b):
            batch = self.geom.lattice(a, b)
            if self.profile:
                fail = verify(batch)
                if not fail and len(occupied):
                    fail = occupied_check(batch, occupied, deadline)
                budget()
                return fail
            for i in range(0, len(batch), 20):
                part = batch[i : i + 20]
                fail = verify(part)
                if fail:
                    return fail
                if len(occupied):
                    fail = occupied_check(part, occupied, deadline)
                    budget()
                    if fail:
                        return fail
            return None

        def finish(path, info):
            record = path_record(path, stamp, map_hash, self.table.sha256)
            if self.profile:
                from certified_speed_profile import parameterize
                from certified_path_runtime import message

                try:
                    parts = parameterize(
                        record["vertices"],
                        self.table,
                        self.profile.distances,
                        joint_limit=joint_limit,
                        horizon=horizon,
                        budget=budget,
                        max_knots=max_knots,
                    )
                    if os.getenv("CARE_CERTIFIED_HANDOFF_PIPELINE") == "true":
                        from certified_handoff_groups import grouped_parts, matches_registered_motion
                        measured = float(os.environ["CARE_CERTIFIED_HANDOFF_P99_SIM_S"])
                        overlap = float(os.environ["CARE_CERTIFIED_HANDOFF_OVERLAP_SIM_S"])
                        pieces = grouped_parts(parts, record["vertices"], 1.5 * measured, max_knots,
                                               budget=budget,overlap_s=overlap)
                        if not matches_registered_motion(dict(record, segments=parts), dict(record, segments=pieces)):
                            raise ValueError("certified_motion_profile_changed")
                        parts = pieces
                    for part in parts:
                        budget()
                        self.profile.check_trajectory(message(part["points"], stamp))
                except ValueError as exc:
                    return None, dict(
                        reason="profile_infeasible", subcondition=str(exc)
                    )
                record["segments"] = parts
                record["path_id"] = hashlib.sha256(
                    canonical(
                        {k: v for k, v in record.items() if k != "path_id"}
                    ).encode()
                ).hexdigest()
                info.update(
                    prefix_duration_s=sum(p.get("advance_s",p["prefix_s"]) for p in parts),
                    segments=len(parts),
                )
            budget()
            return record, info

        last_failure = None
        for goal in feasible:
            last_failure = edge(q, goal)
            if last_failure is None:
                record, detail = finish([q, goal], dict(reason="direct"))
                if record is not None:
                    return record, detail
                last_failure = detail
        seed = int(map_hash[:16], 16) ^ int(stamp)
        samples = (gpu or self.gpu).batch(seed, 128)
        budget()
        lower, upper = self.cert.lower, self.cert.upper
        for i, goal in enumerate(feasible):

            def sample(k, _trees):
                return lower + (upper - lower) * samples[(k + 31 * i) % len(samples)]

            path, info = self.geom.connect(
                q, goal, edge, sample, limit=max(1, 128 // len(feasible))
            )
            budget()
            if path is not None:
                record, detail = finish(path, info)
                if record is not None:
                    return record, detail
                last_failure = detail
        return None, dict(
            reason="search_exhausted", grid_sha256=map_hash, witness=last_failure
        )
