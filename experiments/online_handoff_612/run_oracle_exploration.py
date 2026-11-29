#!/usr/bin/env python3
"""Finite seven-joint case014 exploration with real-world-depth simulation and G2 clearance."""

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from audit_mount_envelope import replay
from oracle_exploration import STUDY, read, write
from oracle_goal import Goal
from oracle_source_clock import ExposureClock
from oracle_path import (
    ACCEL,
    SPEED,
    STEP,
    Certificates,
    connect,
    motion_samples,
    profile,
)
from oracle_ray_model import DepthOracle, digest, raw_world_endpoint

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/egocentric_arm_planner/scripts"))
SEEDS = (6171401, 6171402, 6171403)
TAGS = {"baseline": "c616f2empty1", "height_clutter": "c616f2clutter1"}


def ranking(new_cells, roi):
    n = len(new_cells)
    k = int(roi[new_cells].sum())
    return n + 3 * k, n, k


def gpu_candidates(q, goal, cert, rng, n=160):
    device = "cuda"
    make = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)
    qg, gg, low, high = map(make, (q, goal, cert.lower, cert.upper))
    pose = torch.randn((n, 7), generator=rng, device=device, dtype=torch.float64)
    groups = torch.arange(n, device=device) % 8
    scales = make([0.025, 0.06, 0.13, 0.26, 0.52, 1.0, 0.25, 0.65])
    proposal = qg + pose * scales[groups, None]
    # Include local, task-biased and full-limit candidates in every round.
    uniform = torch.rand((n, 7), generator=rng, device=device, dtype=torch.float64)
    proposal[groups == 7] = low + (high - low) * uniform[groups == 7]
    task = groups == 6
    proposal[task] = qg + uniform[task, :1] * (gg - qg) + 0.15 * pose[task]
    # Single-/two-joint samples explore motions whose actual per-link speed
    # bounds differ substantially from a synchronized seven-joint sweep.
    sizes = make([0.005, -0.005, 0.035, -0.035, 0.12, -0.12, 0.40, -0.40])
    m = min(n // 2, 7 * len(sizes))
    j = torch.arange(m, device=device)
    proposal[:m] = qg
    proposal[j, j % 7] += sizes[j // 7]
    count = min(n - m, n // 8)
    if count:
        pair = torch.argsort(uniform[m : m + count], dim=1)[:, :2]
        shift = torch.zeros((count, 7), device=device, dtype=torch.float64)
        magnitude = make([0.01, 0.06, 0.24, 0.5])[
            torch.arange(count, device=device) % 4
        ]
        shift.scatter_(1, pair, pose[m : m + count, :2] * magnitude[:, None])
        proposal[m : m + count] = qg + shift
    proposal = torch.minimum(high, torch.maximum(low, proposal))
    return proposal.cpu().numpy()


def gpu_static_witnesses(configs, parts, cert, state):
    """Reject poses with an exact interior witness; survivors still get the full native check."""
    dev = "cuda"

    def tensor(a, dtype=None):
        return torch.as_tensor(a, device=dev, dtype=dtype)

    matrices = tensor(parts, torch.float64)
    centers = matrices[:, :, :3, 3]
    origin = tensor(replay.LO)
    dims = tensor(replay.SHAPE)
    offsets = torch.cartesian_prod(*[torch.arange(-1, 2, device=dev) for _ in range(3)])
    cell = (
        torch.floor((centers - origin) / replay.RES + 0.5).long()[:, :, None, :]
        + offsets
    )
    valid = ((cell >= 0) & (cell < dims)).all(-1)
    flat = (cell[..., 0] * int(dims[1]) + cell[..., 1]) * int(dims[2]) + cell[..., 2]
    values = tensor(state)[flat.clamp(0, len(state) - 1)]
    d = (
        origin + cell.to(torch.float64) * replay.RES - centers[:, :, None, :]
    ) @ matrices[:, :, :3, :3]
    half = tensor(cert.sizes)
    box = d.abs() - half[None, :, None, :]
    cyl = torch.stack(
        (
            torch.linalg.vector_norm(d[..., :2], dim=-1) - half[None, :, None, 0],
            torch.full_like(d[..., 0], -float("inf")),
            box[..., 2],
        ),
        dim=-1,
    )
    delta = torch.where((tensor(cert.kinds) == 2)[None, :, None, None], cyl, box)
    signed = torch.linalg.vector_norm(delta.clamp_min(0.0), dim=-1) + delta.amax(
        -1
    ).clamp_max(0.0)
    owners = tensor(cert.owners, dtype=torch.long)
    margin = tensor(cert.margins((0.0,) * 7))[owners]
    gaps = signed - torch.where(
        values == 2, margin[None, :, None, 1], margin[None, :, None, 0]
    )
    failing = valid & (owners > 0)[None, :, None] & (values != 1) & (gaps < -1e-7)
    rows = torch.nonzero(failing.flatten(1).any(1)).flatten()
    if not len(rows):
        return {}
    choice = failing[rows].flatten(1).long().argmax(1)
    pid, k = choice // len(offsets), choice % len(offsets)
    data = (
        torch.stack([rows, pid, flat[rows, pid, k], values[rows, pid, k].long()], dim=1)
        .cpu()
        .tolist()
    )
    return {
        i: dict(
            reason="occupied" if v == 2 else "unknown",
            link=cert.optics.links[j],
            cell=idx,
        )
        for i, j, idx, v in data
    }


class Window:
    def __init__(self, workspace, out, scene, seed, table):
        from unified_margin import UnifiedMargin

        self.output = out / "exploration" / (scene + "_" + str(seed))
        self.output.mkdir(parents=True, exist_ok=True)
        self.workspace = workspace
        self.seed = seed
        self.scene = scene
        self.np_rng = np.random.default_rng(seed)
        self.rng = torch.Generator(device="cuda")
        self.rng.manual_seed(seed)
        tag = TAGS[scene]
        source = read(out / tag / "validation.json")
        if not read(out / "validation.json")["all_pass"]:
            raise ValueError(
                "The independent geometric map validation gate has not passed"
            )
        rt = workspace / ".runtime_tmp" / tag / "baseline/fixed/runtime"
        folder = rt / "src/arm_description/urdf"
        models = [
            folder / n for n in ("Arm.urdf", "Arm_with_self_filter_collision.urdf")
        ]
        if [digest(p.read_bytes()) for p in models] != [
            source["robot_sha256"],
            source["collision_sha256"],
        ]:
            raise ValueError("Kinematic or body model changed after validation")
        if digest(Path(source["world"]).read_bytes()) != source["world_sha256"]:
            raise ValueError("World changed")
        self.optics = DepthOracle(
            *models, source["world"], int(source["optics"]["stride"])
        )
        meta = read(workspace / STUDY / "612_round4/d1/task_roi.json")
        seed_uniform = (
            torch.rand(
                (128, 15), generator=self.rng, device="cuda", dtype=torch.float64
            )
            .cpu()
            .numpy()
        )
        self.task = Goal(
            self.optics.robot, workspace, meta, source["archive"], seed_uniform
        )
        self.goal = self.task.reference
        self.axis = np.array([meta["ee_start"], meta["goal_xyz"]])
        with np.load(out / tag / "cells.npz") as data:
            # Only the verified q0 prior, fixed-support descriptor and frozen task
            # region enter the prospective run. No post-start historical map is loaded.
            self.state = data["initial_prior"].astype(np.uint8)
            self.prior = self.state.copy()
            self.roi = data["roi"].copy()
            self.mount = data["fixed_mount"].copy()
        if self.state.sum() != 291 or self.mount.sum() != 22:
            raise ValueError("Initial evidence mismatch")
        old = read(rt / "tracking_envelope.json")
        previous = {k: v["tracking_inflation_m"] for k, v in old["links"].items()}
        self.g2 = UnifiedMargin.load(
            table, models[1], self.optics.robot.joints, hard_floor_m=0.005
        )
        self.cert = Certificates(self.optics, self.g2, previous)
        self.static_floor = self.cert.margins((0.0,) * 7)
        self.metadata = dict(
            scene=scene,
            seed=seed,
            world_sha256=source["world_sha256"],
            robot_sha256=source["robot_sha256"],
            collision_sha256=source["collision_sha256"],
            g1_file=str(table),
            g1_sha256=digest(Path(table).read_bytes()),
            link_speed_task_and_measured_domain_mps={
                link: dict(task_upper_mps=SPEED * sum(row[0]), measured_upper_mps=row[1])
                for link, row in self.g2.rows.items()
            },
            domain_policy="Every moving-link G2 lookup at zero and at the actual per-edge peak rejects unsupported speeds. All e, s, tau values share each link's measured domain. This case014 study does not qualify the full G1 envelope.",
            E1_occupied_floor=previous,
            unknown_margin="0.005 + G2 e(link,v)+s(link,v)",
            occupied_margin="max(0.005,E1 original tracking_inflation(link)) + G2 e(link,v)+s(link,v)",
            fixed_mask_sha256=source["fixed_mask_sha256"],
            roi_sha256=source["task_roi_sha256"],
            proposal_distribution="160 per round: single-/two-joint, coupled local, goal-biased and full-range GPU samples; score descending, shorter endpoint distance then proposal index break ties.",
            per_candidate_rrt_iterations=32,
            speed_rad_s=SPEED,
            accel_rad_s2=ACCEL,
            maximum_euclidean_joint_step_rad=STEP,
            gpu=torch.cuda.get_device_name(0),
            initial_known=291,
            initial_mount=22,
            q_goal=self.goal.tolist(),
            scope="Offline G4 centre-lattice certificate on URDF moving links; real-world finite-depth rendering. Not an execution signature.",
        )
        self.cur = np.zeros(7)
        self.goal_bodies = self.cert.body_pose(self.task.solutions)
        self.metadata.update(
            goal_xyz=self.task.xyz.tolist(),
            goal_quat_xyzw=self.task.quat.tolist(),
            task_position_tolerance_m=self.task.distance,
            task_orientation_tolerance_rad=self.task.angle,
            task_required_hold_s=self.task.hold,
            ik_seed_count=len(seed_uniform),
            qualifying_distinct_ik=len(self.task.solutions),
        )
        write(
            self.output / "goal_branches.json",
            {
                "q": self.task.solutions.tolist(),
                "position_error_m": self.task.errors(self.task.solutions)[0].tolist(),
                "orientation_error_rad": self.task.errors(self.task.solutions)[
                    1
                ].tolist(),
            },
        )
        self.path_length = 0.0
        self.motion_time = 0.0
        clock_file = out / tag / "exposure_clock.json"
        t = read(clock_file)
        if t["bag_sha256"] != source["bag_sha256"]:
            raise ValueError("Physical exposures refer to another validated window")
        self.clock = ExposureClock(t["cycle_seconds"], t["head_exposure_seconds"])
        self.sensor_wait_time = self.clock.settle_until(0.0)
        self.sensor_epochs = np.zeros(8, dtype=int)
        for ids in self.clock.events(0.0, self.sensor_wait_time).values():
            self.sensor_epochs[ids] += 1
        self.metadata.update(
            exposure_clock_file=str(clock_file),
            exposure_clock_sha256=digest(clock_file.read_bytes()),
            source_cycle_s=t["cycle_seconds"],
            initial_stationary_observation_s=self.sensor_wait_time,
            exposure_semantics=t["hypothesis"],
        )
        self.qtrace = [self.cur.copy()]
        self.curve = []
        self.selections = []
        self.first = None
        self.endpoint_candidates = []
        self.stop_reason = None
        self.last_receipt = None
        self.cert_reason = Counter()
        self.rrt_counts = Counter()
        self.gpu_rejected = 0

    def observation(self, body, heads, ids=range(8)):
        out = np.zeros_like(self.state)
        for sid in ids:
            incoming = self.optics.render(body, heads[sid])[0]
            np.maximum(out, incoming, out=out)
        return out

    def rrt(self, goal):
        start = self.cur

        def sample(i, _trees):
            if i % 5 == 0:
                return self.np_rng.uniform(self.cert.lower, self.cert.upper)
            if i % 5 == 1:
                q = start.copy()
                a = self.np_rng.integers(7)
                q[a] += self.np_rng.normal(0.0, 0.035)
                return np.clip(q, self.cert.lower, self.cert.upper)
            q = (
                start
                + self.np_rng.uniform() * (goal - start)
                + self.np_rng.normal(0, (0.03, 0.08, 0.25)[i % 3], size=7)
            )
            return np.clip(q, self.cert.lower, self.cert.upper)

        path, note = connect(
            start, goal, lambda a, b: self.cert.edge(a, b, self.state), sample
        )
        self.rrt_counts[note["result"]] += 1
        return path, note

    def execute(self, path, minimum_endpoint_hold_s=0.0):
        # Physical exposure frequency is independent of geometric path sampling.
        # Each head uses its own physical exposure clock from the validated scene.
        before = self.state.copy()
        events = []
        for a, b in zip(path, path[1:]):
            peak, seconds = profile(a, b)
            start_t = self.motion_time + self.sensor_wait_time
            timeline = self.clock.events(start_t, start_t + seconds)
            times_of_heads = sorted(timeline)
            draws = iter([timeline[when] for when in times_of_heads])
            samples, times, acquire = motion_samples(a, b, start_t, times_of_heads)
            bodies, heads = self.optics.frames(samples)
            margin = self.cert.margins(tuple(peak))
            for i, (q, body, optical) in enumerate(zip(samples, bodies, heads)):
                issue = self.cert.check(q, body, self.state, margin)
                if issue:
                    events.append(
                        dict(
                            index=i,
                            reason="fresh_evidence_invalidates_motion",
                            certificate=issue,
                        )
                    )
                    return (
                        False,
                        events,
                        np.flatnonzero((before == 0) & (self.state != 0)),
                    )
                physical_contact = self.cert.actual_contact(body)
                if physical_contact:
                    events.append(
                        dict(
                            index=i,
                            reason="geometric_contact_in_selected_route",
                            pair=physical_contact,
                        )
                    )
                    return (
                        False,
                        events,
                        np.flatnonzero((before == 0) & (self.state != 0)),
                    )
                self.cur = q.copy()
                if i:
                    self.path_length += float(np.linalg.norm(q - samples[i - 1]))
                    self.qtrace.append(q.copy())
                    self.motion_time += float(times[i] - times[i - 1])
                if acquire[i]:
                    ids = next(draws)
                    np.maximum(
                        self.state, self.observation(body, optical, ids), out=self.state
                    )
                    self.sensor_epochs[ids] += 1
                post = self.cert.check(q, body, self.state, margin)
                if post:
                    events.append(
                        dict(
                            index=i,
                            reason="newly_seen_occupied_at_current_pose",
                            certificate=post,
                        )
                    )
                    return (
                        False,
                        events,
                        np.flatnonzero((before == 0) & (self.state != 0)),
                    )
            events.append(
                dict(
                    start_q=a.tolist(),
                    end_q=b.tolist(),
                    peak_dq=peak.tolist(),
                    time_s=seconds,
                    samples=len(samples),
                    path_rad=float(np.linalg.norm(b - a)),
                )
            )
        # Wait at the reached rest pose for its next optical exposure if the
        # endpoint time is between exposures. This is part of the duration.
        clock = self.motion_time + self.sensor_wait_time
        next_sample = self.clock.settle_until(clock, minimum_endpoint_hold_s)
        if next_sample - clock > 1e-10:
            self.sensor_wait_time += float(next_sample - clock)
            # The arm stays still; repeats of the same head at q have the same geometry.
            for ids in self.clock.events(clock, next_sample).values():
                self.sensor_epochs[ids] += 1
            np.maximum(
                self.state, self.observation(bodies[-1], heads[-1]), out=self.state
            )
            post = self.cert.check(self.cur, bodies[-1], self.state, self.static_floor)
            if post:
                events.append(
                    dict(reason="newly_seen_occupied_at_current_pose", certificate=post)
                )
                return False, events, np.flatnonzero((before == 0) & (self.state != 0))
            events.append(
                dict(
                    action="certified_endpoint_hold",
                    start_s=clock,
                    end_s=next_sample,
                    required_task_hold_s=minimum_endpoint_hold_s,
                    q=self.cur.tolist(),
                )
            )
        return True, events, np.flatnonzero((before == 0) & (self.state != 0))

    def closest_cell(self, ids):
        if not len(ids):
            return None
        pts = replay.COORDS[ids]
        axis = self.axis[1] - self.axis[0]
        alpha = np.clip(((pts - self.axis[0]) @ axis) / (axis @ axis), 0.0, 1.0)
        d = np.linalg.norm(pts - self.axis[0] - alpha[:, None] * axis, axis=1)
        # Region is the frozen swept-body/corridor union. The straight axis breaks
        # ties for newly seen cells in it; flat index provides deterministic ties.
        roi_dist = cKDTree(replay.COORDS[self.roi]).query(pts)[0]
        j = int(np.lexsort((ids, d, roi_dist))[0])
        cid = int(ids[j])
        return dict(
            flat=cid,
            index=[int(v) for v in np.unravel_index(cid, replay.SHAPE)],
            center_m=replay.COORDS[cid].tolist(),
            within_roi=bool(self.roi[cid]),
            distance_to_roi_center_set_m=float(roi_dist[j]),
            distance_to_axis_m=float(d[j]),
        )

    def latch_target(self, q, expected):
        if self.first is None:
            self.first = dict(
                q1_star=q.tolist(),
                gain_end_view_vs_previous_known=len(expected),
                newly_known_end_view_cells=expected.tolist(),
                suggested_cell=self.closest_cell(expected),
            )
            cell = self.first["suggested_cell"]
            cell["accumulated_state_after_arrival"] = int(self.state[cell["flat"]])
            bodies, heads = self.optics.frames(q)
            cell["predicted_source_rays"] = []
            for sid, head in enumerate(heads[0]):
                ray_data = self.optics.rays(bodies[0], head)
                snapshot, pixel, obj = self.optics.map_rays(head, ray_data)
                flat = cell["flat"]
                if not snapshot[flat]:
                    continue
                pix = int(pixel[flat])
                depth = float(ray_data[0][pix])
                end, endpoint_id = raw_world_endpoint(head, self.optics.pixels[pix], depth)
                cell["predicted_source_rays"].append(
                    dict(
                        head=sid,
                        pixel_uv=self.optics.uv[pix].tolist(),
                        source_surface=self.optics.names[obj[flat]],
                        raw_endpoint_m=end.tolist(),
                        raw_endpoint_flat=endpoint_id,
                        raw_endpoint_in_selected_cell=endpoint_id == flat,
                        return_kind="environment_hit" if ray_data[2][pix] == 1 else "self_clipped_hit",
                        finite_depth_m=depth,
                        evidence="occupied_endpoint"
                        if snapshot[flat] == 2
                        else "observed_free_segment",
                    )
                )
            cell["end_view_predicted_state"] = max(
                2 if r["evidence"] == "occupied_endpoint" else 1
                for r in cell["predicted_source_rays"]
            )
            self.first["offline_endpoint_reached"] = True
            write(self.output / "q1_star.json", self.first)

    def step(self, it):
        q0 = self.cur.copy()
        old = self.state.copy()
        tested = []
        goal_choices = sorted(
            range(len(self.task.solutions)),
            key=lambda j: np.linalg.norm(self.task.solutions[j] - q0),
        )
        for j in goal_choices:
            q = self.task.solutions[j]
            issue = self.cert.check(
                q, self.goal_bodies[j], self.state, self.static_floor
            )
            row = {"branch": j, "static": issue}
            tested.append(row)
            if issue:
                continue
            path, res = self.rrt(q)
            row["search"] = res
            if path is None:
                continue
            body, heads = self.optics.frames(q)
            proposed = np.flatnonzero(
                (self.state == 0) & (self.observation(body[0], heads[0]) > 0)
            )
            okay, events, new = self.execute(path, self.task.hold)
            if okay and len(proposed):
                self.latch_target(q, proposed)
            self.selections.append(
                dict(
                    round=it,
                    action="reach_goal",
                    goal_branches=tested,
                    path_search=res,
                    execution=events,
                    new_cells=new.tolist(),
                )
            )
            if okay:
                self.stop_reason = "goal_certified_and_reached"
            elif events[-1]["reason"] != "fresh_evidence_invalidates_motion":
                self.stop_reason = events[-1]["reason"]
            self.last_receipt = tested
            return len(new)
        self.last_receipt = tested
        configs = gpu_candidates(self.cur, self.goal, self.cert, self.rng)
        bodies, heads = self.optics.frames(configs)
        early = gpu_static_witnesses(configs, bodies, self.cert, self.state)
        self.gpu_rejected += len(early)
        choices = []
        round_ledger = []
        for i, (q, body, views) in enumerate(zip(configs, bodies, heads)):
            issue = early.get(i)
            if issue is None:
                issue = self.cert.check(q, body, self.state, self.static_floor)
            row = dict(
                q=q.copy(),
                reason=issue["reason"] if issue else "static_certified",
                cell=issue.get("cell") if issue else None,
            )
            self.endpoint_candidates.append(row)
            self.cert_reason[row["reason"]] += 1
            if issue:
                continue
            image = self.observation(body, views)
            new = np.flatnonzero((image != 0) & (self.state == 0))
            score, total, roi = ranking(new, self.roi)
            choices.append((score, np.linalg.norm(q - self.cur), i, new, total, roi))
        choices.sort(key=lambda x: (-x[0], x[1], x[2]))
        for score, _, i, new, total, nroi in choices:
            if score == 0:
                break
            path, search = self.rrt(configs[i])
            round_ledger.append(dict(candidate=i, score=int(score), path_search=search))
            if path is None:
                continue
            okay, events, gained = self.execute(path)
            if okay:
                self.latch_target(configs[i], new)
            self.selections.append(
                dict(
                    round=it,
                    start_q=q0.tolist(),
                    q=configs[i].tolist(),
                    static_certified=len(choices),
                    all_candidates=len(configs),
                    score=int(score),
                    end_view_new=total,
                    end_view_new_roi=nroi,
                    end_view_new_ids=new.tolist(),
                    path_search=round_ledger,
                    execution=events,
                    acquired_cells=gained.tolist(),
                )
            )
            if not okay and events[-1]["reason"] != "fresh_evidence_invalidates_motion":
                self.stop_reason = events[-1]["reason"]
            return len(gained)
        self.selections.append(
            dict(
                round=it,
                start_q=q0.tolist(),
                action="hold_after_finite_search",
                static_certified=len(choices),
                all_candidates=len(configs),
                path_search=round_ledger,
            )
        )
        return int(np.sum((self.state != 0) & (old == 0)))

    def curve_point(self, it, new):
        return dict(
            round=it,
            new_known=int(new),
            known=int(np.sum(self.state != 0)),
            roi_known=int(np.sum(self.state[self.roi] != 0)),
            unknown_corridor=int(np.sum(self.state[self.roi] == 0)),
            joint_path_length_rad=self.path_length,
            estimated_motion_s=self.motion_time,
            endpoint_exposure_wait_s=self.sensor_wait_time,
            estimated_motion_and_exposure_s=self.motion_time + self.sensor_wait_time,
            simulated_exposures_per_head=self.sensor_epochs.tolist(),
            q=self.cur.tolist(),
        )

    def run(self):
        started = time.monotonic()
        body, heads = self.optics.frames(self.cur)
        start = self.cert.check(self.cur, body[0], self.state, self.static_floor)
        self.metadata["q0_before_optical_update"] = start or {"reason": "certified"}
        # The stationary first acquisition is a legal observation and precedes
        # every motion in the original task protocol, even when motion is blocked.
        incoming = self.observation(body[0], heads[0])
        np.maximum(self.state, incoming, out=self.state)
        self.curve.append(self.curve_point(0, int(np.sum(self.state != 0)) - 291))
        after = self.cert.check(self.cur, body[0], self.state, self.static_floor)
        self.metadata["q0_after_optical_update"] = after or {"reason": "certified"}
        if after:
            self.stop_reason = "initial_rest_not_certifiable"
        streak = 0
        for it in range(1, 41):
            if self.stop_reason:
                break
            gain = self.step(it)
            self.curve.append(self.curve_point(it, gain))
            write(self.output / "growth.json", self.curve)
            streak = streak + 1 if gain < 5 else 0
            if not self.stop_reason and streak >= 3:
                self.stop_reason = "three_rounds_below_five_new_cells"
        if not self.stop_reason:
            self.stop_reason = "forty_round_budget"
        np.savez_compressed(
            self.output / "trajectory.npz",
            q=np.array(self.qtrace),
            map=self.state,
            candidate_q=np.array([r["q"] for r in self.endpoint_candidates]).reshape(
                -1, 7
            ),
            static_reason=np.array([r["reason"] for r in self.endpoint_candidates]),
            witness_cell=np.array(
                [
                    r["cell"] if r["cell"] is not None else -1
                    for r in self.endpoint_candidates
                ],
                int,
            ),
        )
        write(self.output / "selections.json", self.selections)
        write(self.output / "growth.json", self.curve)
        final_position, final_angle = self.task.errors(self.cur)
        xyz = self.optics.robot.poses(["EE_link"], np.asarray(self.qtrace))["EE_link"][:, :3, 3]
        ee_path_m = float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())
        if self.stop_reason == "goal_certified_and_reached" and not self.task.contains(
            self.cur
        ):
            raise ValueError(
                "Endpoint trajectory did not reach original goal tolerances"
            )
        result = dict(
            final_position_error_m=float(final_position[0]),
            final_orientation_error_rad=float(final_angle[0]),
            end_effector_path_m=ee_path_m,
            certified_static_hold_s=self.task.hold
            if self.stop_reason == "goal_certified_and_reached"
            else 0.0,
            **self.metadata,
            success=self.stop_reason == "goal_certified_and_reached",
            reason=self.stop_reason,
            rounds=len(self.curve) - 1,
            q1_star=self.first,
            final=self.curve[-1],
            goal_rest_witness=self.last_receipt,
            static_candidate_outcomes=dict(self.cert_reason),
            rrt_outcomes=dict(self.rrt_counts),
            path_certification_nodes=self.cert.node_evaluations,
            edges=self.cert.edge_evaluations,
            domain_rejected_edges=self.cert.rejected_domain_edges,
            gpu_sampled=len(self.endpoint_candidates),
            gpu_static_collision_witnesses=self.gpu_rejected,
            compute_wall_s=time.monotonic() - started,
        )
        write(self.output / "result.json", result)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--scene", choices=list(TAGS), required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = p.parse_args()
    root = args.workspace.resolve()
    out = root / STUDY / "612_round7/g4"
    if not torch.cuda.is_available():
        raise RuntimeError("G4 requires the real batch-sampling GPU")
    result = Window(root, out, args.scene, args.seed, args.calibration).run()
    print(
        args.scene,
        args.seed,
        result["reason"],
        result["rounds"],
        result["final"],
        flush=True,
    )


if __name__ == "__main__":
    main()
