"""Duration-ordered observation-action search on the native case014 map and physical eight-camera scene."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import heapq
import hashlib
import itertools
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from calibrate_tracking_envelope import save_json, sha
from h4_certification import Contract, Motion
from h4_route_replay import measure, verify, write_gz, initial_last_seen
from h4_scene import Scene, TARGET, replay
from h4_view_search import MODES
from h4_optical_ledger import members, read_view_bank
from oracle_exploration import read
from oracle_path import LINKS

SPEEDS = (0.5, 0.35, 0.25, 0.16, 0.1, 0.05, 0.025)


def goal_errors(scene, qs):
    ee = scene.optics.robot.poses(["EE_link"], np.atleast_2d(qs))["EE_link"]
    goal = scene.goal
    return (
        np.linalg.norm(ee[:, :3, 3] - goal["goal_xyz"], axis=1),
        (
            Rotation.from_matrix(ee[:, :3, :3])
            * Rotation.from_quat(goal["goal_quat_xyzw"]).inv()
        ).magnitude(),
    )


def unknown_goal_bound(scene, contract, state):
    """Rigid EE/wrist geometry makes this sufficient obstruction independent of IK."""
    from compute_fixed_mount_mask import distance
    from oracle_terminal_clearance import sdf_upper

    link = "wrist_link3"
    target = scene.goal
    unknown = np.flatnonzero(state == 0)
    tf = scene.optics.robot.poses(["EE_link", link], scene.q0)
    rel = np.linalg.inv(tf["EE_link"][0]) @ tf[link][0]
    offset = replay.COORDS[unknown] - target["goal_xyz"]
    points = offset @ Rotation.from_quat(target["goal_quat_xyzw"]).as_matrix()
    d = []
    for solid in scene.optics.robot.geometry_by_link[link]:
        t = rel @ solid["origin"]
        d.append(distance(solid, (points - t[:3, 3]) @ t[:3, :3]))
    gap = sdf_upper(
        np.min(d, axis=0),
        np.linalg.norm(offset, axis=1),
        target["task_position_tolerance_m"],
        target["task_orientation_tolerance_rad"],
    )
    r = float(contract.probed_margins(np.zeros(7), ("hold",))[7, 0])
    return dict(
        hold_radius_m=r,
        unknown_centres_tested=len(unknown),
        all_ik_blockers=[
            dict(
                flat=int(unknown[k]),
                sdf_upper_m=float(gap[k]),
                margin_shortfall_m=float(r - gap[k]),
            )
            for k in np.flatnonzero(gap < r - 1e-9)
        ],
        theorem="Signed distance to the wrist solid is 1-Lipschitz. All permitted terminal poses are within 20mm translation plus 2sin(0.2/2) times the centre-to-goal distance in the local frame.",
    )


def node_bank(scene, contract, mode):
    ix = MODES.index(mode)
    sdir = scene.out / scene.scene
    q = [scene.q0]
    source = ["measured_start"]
    for d in sorted((scene.old / "exploration").glob(scene.scene + "_617*")):
        for item in read(d / "selections.json"):
            if "q" not in item:
                continue
            q.append(item["q"])
            source.append("prior_legal_observation")
    doc = read(scene.g7 / "g5/c617g5finalclutter1_directed.json")
    q.append(doc["q1"])
    source.append("actual_g5_q1")
    dep = sdir / (contract.name + "_" + mode + "_dependency_views.npz")
    if dep.is_file():
        with np.load(dep) as fo:
            for v, label in zip(fo["q"], fo["source"]):
                q.append(v)
                source.append("remaining_goal_blocker/" + str(label))
    opt_rows = []
    all_positives = []
    all_poses = []
    all_reasons = []
    for f in members(scene):
        qs, labels, phys = read_view_bank(scene, f)
        indices = np.flatnonzero(np.any(labels[:, :, ix] == 0, axis=1))
        for i in indices:
            if f == "collision_refined_views.npz" and phys is not None and not phys[i]:
                continue
            p = qs[i]
            r = contract.rest(p)
            u, o = r.blocked(scene.grid)
            all_positives.append(
                dict(source=f, index=int(i), hold=r.describe(scene.grid))
            )
            if not r.issues and not len(o):
                opt_rows.append(
                    (len(u), float(np.max(abs(p - scene.q0))), p, f + ":" + str(i))
                )
        all_poses.append(qs)
        all_reasons.append(labels)
    # Preserve every positive hold result. The joint search keeps diverse IK
    # representatives with fewest blockers or shortest rest-to-rest displacement.
    flat = sorted(opt_rows, key=lambda v: (v[0], v[1]))
    picked = []
    for threshold, top in ((0.24, 24), (0.12, 36)):
        for u, d, p, label in flat:
            if len(picked) >= top:
                break
            if all(np.linalg.norm(p - a[0]) > threshold for a in picked):
                picked.append((p, label))
    ref = sdir / "first_certified_direct.json"
    if ref.exists():
        q.append(read(ref)["q"])
        source.append("confirmed_direct")
    fast = sdir / (contract.name + "_" + mode) / "fastest_first_write_moves.json"
    if contract.name == "h2" and fast.is_file():
        moves = read(fast)
        if len(moves) == 1:
            q.append(moves[0]["q"])
            source.append("confirmed_frozen_profile")
    for p, label in picked:
        q.append(p)
        source.append("positive_view/" + label)
    # Independent simple joint and differential view motions at several distances.
    rng = np.random.default_rng(61820625)
    for j in range(7):
        for displacement in (-1.35, -0.70, -0.24, 0.24, 0.70, 1.35):
            p = scene.q0.copy()
            p[j] += displacement
            if np.all((p >= scene.cert.lower) & (p <= scene.cert.upper)):
                q.append(p)
                source.append("single_joint")
    qs = np.concatenate(all_poses)
    for i in rng.choice(len(qs), min(len(qs), 165), replace=False):
        q.append(qs[i])
        source.append("exploratory_joint_pose")
    for p, _ in picked[:12]:
        for cut in (2, 4, 5):
            retained = scene.q0.copy()
            retained[cut:] = p[cut:]
            q.append(retained)
            source.append("distal_first")
        q.append(scene.q0 + 0.6 * (p - scene.q0))
        source.append("partial_approach")
    q_goals = list(scene.branches)
    extra = sdir / "additional_goal_ik.npy"
    if extra.exists():
        q_goals.extend(np.load(extra))
    ep, ea = goal_errors(scene, q_goals)
    if np.any(ep > scene.goal["task_position_tolerance_m"]) or np.any(
        ea > scene.goal["task_orientation_tolerance_rad"]
    ):
        raise ValueError("Stored goal branch violates task tolerance")
    unique = set()
    vertices = []
    goals = []
    for p, label in list(zip(q, source)) + [(p, "original_task_goal") for p in q_goals]:
        k = tuple(np.round(p, 9))
        if k in unique:
            continue
        unique.add(k)
        v = np.asarray(p, dtype=float)
        r = contract.rest(v)
        u, o = r.blocked(scene.grid)
        if label == "original_task_goal":
            goals.append(dict(q=v.tolist(), initial_hold=r.describe(scene.grid)))
        if r.issues or len(o):
            continue
        vertices.append((v, label, r))
    return vertices, all_positives, goals


@dataclass
class State:
    pose: int
    grid: np.ndarray
    t: float
    steps: list
    seen_target: bool
    last_seen: np.ndarray


class Search:
    def __init__(self, scene, contract, mode, variant=None):
        self.scene = scene
        self.env = contract
        self.mode = mode
        self.out = scene.out / scene.scene / (contract.name + "_" + mode)
        if variant:
            self.out = self.out / variant
        self.out.mkdir(parents=True, exist_ok=True)
        self.nodes, self.pose_receipts, self.goals = node_bank(scene, contract, mode)
        if not self.nodes or self.nodes[0][1] != "measured_start":
            raise ValueError("Measured start is outside hold domain")
        self.goal_idx = [
            j for j, n in enumerate(self.nodes) if n[1] == "original_task_goal"
        ]
        self.views = [
            j
            for j, n in enumerate(self.nodes)
            if "positive_view" in n[1] or n[1].startswith("confirmed_")
        ]
        self.counter = Counter()
        self.fail = Counter()
        self.depth = Counter()
        self.rejections = []
        self.shortest = {"target": None, "task": None}
        self.nondominated = []
        self.transitions = []
        self.goal_min = None

    @lru_cache(maxsize=8500)
    def edge(self, a, b, speed):
        return self.env.edge(self.nodes[a][0], self.nodes[b][0], speed)

    @lru_cache(maxsize=512)
    def endpoint_image(self, b):
        return self.scene.full_image(self.nodes[b][0], self.mode)[0]

    @lru_cache(maxsize=10000)
    def necessary(self, a, b):
        p, q = self.nodes[a][0], self.nodes[b][0]
        fractions = np.array([0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875])[:, None]
        if self.env.name == "g2":
            margin = self.env.probed_margins(np.zeros(7), ("hold",))
        else:
            margin = np.column_stack(
                [
                    np.r_[0.0, np.full(7, 0.005)],
                    np.r_[0.0, np.full(7, 0.005)] + self.env.old,
                ]
            )
        return self.env.collect(
            p + fractions * (q - p),
            [margin] * len(fractions),
            np.zeros((len(fractions), 8)),
        )

    def reject(self, source, target, reason):
        self.fail[reason] += 1
        if len(self.rejections) < 100:
            self.rejections.append(dict(start=source, end=target, reason=reason))

    def outstanding(self, state):
        disabled = []
        for j in self.goal_idx:
            r = self.nodes[j][2]
            u, o = r.blocked(state.grid)
            if not len(o):
                disabled.append((len(u), j, u))
        disabled.sort(key=lambda x: x[:2])
        if disabled and (
            self.goal_min is None or disabled[0][0] < self.goal_min["unknown_centres"]
        ):
            n, j, u = disabled[0]
            self.goal_min = dict(
                unknown_centres=n,
                goal_id=j,
                flat=u.tolist(),
                after_actions=[x[0] for x in state.steps],
                after_action_speeds_rad_s=[x[1] for x in state.steps],
                q=self.nodes[j][0].tolist(),
            )
        return disabled

    def proposals(self, state, degree):
        wants = self.outstanding(state)
        desired = set()
        for n, j, u in wants[:4]:
            desired.update(u.tolist())
        desired = np.asarray(sorted(desired), dtype=int)
        useful = []
        for j, (q, kind, r) in enumerate(self.nodes):
            if (
                j == state.pose
                or kind == "original_task_goal"
                or not r.allowed(state.grid)
            ):
                continue
            if not self.necessary(state.pose, j).allowed(state.grid):
                continue
            image = self.endpoint_image(j)
            gain = np.count_nonzero(image[desired] == 1) if len(desired) else 0
            seen = not state.seen_target and j in self.views
            t = Motion(self.nodes[state.pose][0], q, SPEEDS[0]).duration
            novel = np.count_nonzero((state.grid == 0) & (image != 0))
            useful.append((int(seen), int(gain), t, j, int(novel)))
        # Expose the finite branching rule explicitly. Dijkstra orders the accepted
        # labelled states by elapsed time; the proposal restriction prevents any
        # claim of global infeasibility outside this graph.
        candidates = {j for n, j, u in wants if n == 0}
        if not state.seen_target:
            by_fast = sorted((x for x in useful if x[0]), key=lambda x: x[2])
            candidates.update(x[3] for x in by_fast[:degree])
        for key in (
            lambda x: (-x[1], x[2]),
            lambda x: (-(x[1] / max(x[2], 0.1)), x[2]),
            lambda x: (-x[4], x[2]),
            lambda x: (-(x[4] / max(x[2], 0.1)), x[2]),
            lambda x: x[2],
        ):
            candidates.update(
                x[3]
                for x in sorted((v for v in useful if v[4] or v[1] or v[0]), key=key)[
                    : max(2, degree // 3)
                ]
            )
        for j, n in enumerate(self.nodes):
            if n[1].startswith("confirmed_") and not state.seen_target:
                candidates.add(j)
            if n[1] == "actual_g5_q1" and state.pose == 0:
                candidates.add(j)
        return sorted(candidates)

    def try_edge(self, state, j):
        a = self.nodes[state.pose][0]
        b = self.nodes[j][0]
        hold = self.scene.goal["task_required_hold_s"] if j in self.goal_idx else 0.0
        for speed in self.profile_speeds(j):
            self.counter["profile_tests"] += 1
            cert = self.edge(state.pose, j, speed)
            if not cert.allowed(state.grid):
                u, o = cert.blocked(state.grid)
                self.reject(
                    state.pose,
                    j,
                    cert.issues[0]
                    if cert.issues
                    else "known_occupied"
                    if len(o)
                    else "requires_unknown_centres",
                )
                continue
            latest = state.last_seen.copy()
            after, receipt = measure(
                self.scene,
                self.env,
                self.mode,
                state.grid,
                a,
                b,
                speed,
                state.t,
                hold,
                last_seen=latest,
                needed=cert.u,
            )
            self.counter["fully_replayed_actions"] += 1
            if receipt["source_expiry_unconfirmed_required_centres"]:
                self.reject(state.pose, j, "source_freshness_expired_in_swept_region")
                continue
            if not cert.allowed(after):
                self.reject(state.pose, j, "new_occupied_along_path")
                continue
            external = receipt["first_target_external_free_write"]
            new = State(
                j,
                after,
                receipt["all_exposures_fused_s"],
                state.steps + [(j, speed)],
                state.seen_target or bool(external),
                latest,
            )
            self.outstanding(new)
            self.transitions.append(
                dict(
                    start=state.pose,
                    end=j,
                    depth=len(new.steps),
                    action_start_s=state.t,
                    action_end_s=new.t,
                    target_first_external_s=external["t_s"] if external else None,
                    novel_cells=int(np.count_nonzero((state.grid == 0) & (after != 0))),
                )
            )
            if external:
                self.candidate("target", new, external["earliest_fused_s"])
            if j in self.goal_idx:
                self.candidate("task", new, new.t)
            return new
        return None

    def profile_speeds(self, j):
        if self.nodes[j][1] != "confirmed_frozen_profile":
            return SPEEDS
        fast = (
            self.scene.out
            / self.scene.scene
            / (self.env.name + "_" + self.mode)
            / "fastest_first_write_moves.json"
        )
        return tuple(sorted(set((*SPEEDS, read(fast)[0]["speed"])), reverse=True))

    def candidate(self, kind, state, elapsed):
        old = self.shortest[kind]
        if old is not None and elapsed >= old["event_time_s"]:
            return
        items = [
            dict(
                q=self.nodes[i][0].tolist(),
                speed=s,
                minimum_hold=self.scene.goal["task_required_hold_s"]
                if i in self.goal_idx
                else 0.0,
            )
            for i, s in state.steps
        ]
        result = verify(
            self.scene, self.env, self.mode, items, self.out / (kind + "_witness.json")
        )
        self.shortest[kind] = dict(
            event_time_s=elapsed,
            total_s=result["final_s"],
            observation_actions=len(items),
            steps=state.steps,
        )
        save_json(self.out / (kind + "_moves.json"), items)

    def run(self, limit, degree):
        start = State(
            0, self.scene.grid.copy(), 0.0, [], False, initial_last_seen(self.scene)
        )
        # Include the already source-replayed one-step in the graph before any
        # limits on expansions. It still uses this envelope/mapping variant.
        for j, n in enumerate(self.nodes):
            if n[1].startswith("confirmed_"):
                self.try_edge(start, j)
        count = itertools.count()
        queue = [(0.0, next(count), start)]
        seen = set()
        depth_cap = max(1, limit // 6)
        while queue and sum(self.depth.values()) < limit:
            _, _, s = heapq.heappop(queue)
            d = len(s.steps)
            if d >= 6 or self.depth[d] >= depth_cap:
                continue
            key = (
                s.pose,
                hashlib.sha256(s.grid.tobytes() + s.last_seen.tobytes()).digest(),
            )
            if key in seen:
                continue
            seen.add(key)
            self.depth[d] += 1
            if sum(self.depth.values()) % 5 == 0:
                print(
                    self.scene.scene,
                    self.env.name,
                    self.mode,
                    "expanded",
                    dict(self.depth),
                    "replayed",
                    self.counter["fully_replayed_actions"],
                    "queue",
                    len(queue),
                    flush=True,
                )
            for j in self.proposals(s, degree):
                child = self.try_edge(s, j)
                if child is not None and j not in self.goal_idx:
                    heapq.heappush(queue, (child.t, next(count), child))
        self.outstanding(start)
        write_gz(self.out / "positive_pose_hold_blockers.json.gz", self.pose_receipts)
        write_gz(self.out / "goal_ik_hold_blockers.json.gz", self.goals)
        write_gz(self.out / "accepted_transitions.json.gz", self.transitions)
        save_json(
            self.out / "search.json",
            dict(
                scene=self.scene.scene,
                mode=self.mode,
                envelope=self.env.name,
                calibration_sha256=self.env.table.sha256,
                source_map=self.scene.map_info,
                measured_start_unknown_goal_theorem=unknown_goal_bound(
                    self.scene, self.env, self.scene.grid
                ),
                checks=self.counter,
                rejected_profiles=dict(self.fail),
                sample_rejections=self.rejections,
                shortest_found=self.shortest,
                certifiable_goal_Pose_lower_blockers=self.goal_min,
                depth_expansions=dict(self.depth),
                queued_remaining=len(queue),
                depth_limit=6,
                expanded_budget=limit,
                per_depth_expansion_limit=depth_cap,
                per_ranking_suggestion_budget=degree,
                step_velocity_profiles_rad_s=SPEEDS,
                positive_pose_receipts=len(self.pose_receipts),
                verified_tolerance_ik_branches=len(self.goals),
                finite_graph_nodes=len(self.nodes),
                nodes=[
                    dict(id=i, q=n[0].tolist(), label=n[1])
                    for i, n in enumerate(self.nodes)
                ],
                scope="Elapsed-time priority with a fixed per-depth budget and a finite coverage-directed proposal graph. A negative result leaves untried paths, IK, and geometries outside this graph. Each accepted action first certifies all swept centres against the preceding real/predicted map, replays all accepted-head exposure clocks while moving and at the held endpoint, and rechecks any occupied writes.",
            ),
        )
        print(
            self.scene.scene,
            self.env.name,
            self.mode,
            self.depth,
            self.shortest,
            self.goal_min,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--phase-table", type=Path)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--expanded-limit", type=int, default=24)
    p.add_argument("--degree", type=int, default=7)
    p.add_argument("--variant")
    a = p.parse_args()
    s = Scene(a.workspace, a.scene)
    Search(s, Contract(s, a.phase_table), a.mode, a.variant).run(
        a.expanded_limit, a.degree
    )
