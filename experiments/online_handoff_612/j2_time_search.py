"""Offline time-weighted roadmap for the unchanged I2 certificate and signed fallback."""

from collections import Counter
import heapq
import math
import os

import numpy as np
from scipy.spatial import cKDTree

from certified_speed_profile import edge_profile
from oracle_path import lattice


def lower_time(a, b, cap, acceleration=0.5):
    """Admissible for a polyline edge with the I2 zero velocities at both vertices."""
    length = float(np.max(np.abs(np.asarray(b) - a)))
    peak = min(cap, math.sqrt(acceleration * length))
    return length / peak + peak / acceleration if peak else 0.0


def cheapest_route(graph, goals):
    best, parent = {0: 0.0}, {}
    queue = [(0.0, 0)]
    while queue:
        cost, node = heapq.heappop(queue)
        if cost != best[node]:
            continue
        if node in goals:
            path = [node]
            while node:
                node = parent[node]
                path.append(node)
            return cost, list(reversed(path))
        for other, weight in graph[node].items():
            estimate = cost + weight
            if estimate < best.get(other, math.inf):
                best[other], parent[other] = estimate, node
                heapq.heappush(queue, (estimate, other))
    return math.inf, []


class TimeSearch:
    def __init__(
        self, audit, state, *, seed=620014, joint_limit=0.46, gcdf_gradient=None
    ):
        if os.getenv("CARE_TIME_OPTIMAL_CERT", "").lower() != "true":
            raise ValueError("Offline time search requires CARE_TIME_OPTIMAL_CERT=true")
        self.audit = audit
        self.state = np.ascontiguousarray(state, dtype=np.uint8)
        if (
            self.state.ndim != 1
            or len(self.state) != np.prod(audit.scene.cert.dims)
            or np.any(self.state > 2)
        ):
            raise ValueError("invalid_map")
        audit.grid(self.state)
        self.cap = min(joint_limit, 0.5 * 0.02 * (50 - 4))
        if not 0 < self.cap <= 0.46:
            raise ValueError("invalid_reference_speed")
        self.rng = np.random.default_rng(seed)
        self.stats = Counter()
        self.weights = {}
        self.collision = audit.scene.cert
        self.gcdf_gradient = gcdf_gradient
        self.learned = {}

    def learned_edge(self, a, b):
        if not hasattr(self.gcdf_gradient, "minimum"):
            return None
        key = tuple(sorted((np.asarray(a).tobytes(), np.asarray(b).tobytes())))
        if key not in self.learned:
            qs = lattice(np.asarray(a), np.asarray(b))
            sample = self.gcdf_gradient.minimum(qs)
            if sample["learned_score"] < 0.010:
                flat = np.flatnonzero(self.state == 2)[sample["occupied_index"]]
                self.learned[key] = dict(
                    reason="occupied_gcdf",
                    cell=int(flat),
                    q=qs[sample["pose"]].tolist(),
                    learned_threshold=0.010,
                    learned_score=sample["learned_score"],
                )
                self.stats["learned_occupied_refusals"] += 1
            else:
                self.learned[key] = None
            self.stats["learned_edge_certificates"] += 1
        return self.learned[key]

    def _geometry(self, qs):
        for q, body in zip(qs, self.collision.body_pose(qs)):
            issue = self.collision.check(q, body, self.state, self.audit.hold)
            if issue:
                return issue["reason"]
        return None

    def _weight(self, a, b):
        a, b = np.asarray(a), np.asarray(b)
        if np.array_equal(a, b):
            return 0.0
        key = tuple(sorted((a.tobytes(), b.tobytes())))
        if key not in self.weights:
            self.stats["edges_evaluated"] += 1
            t = math.inf
            try:
                # Screen expensive swept samples after checking the same endpoint/midpoint geometry.
                probes = np.stack((a, b, 0.5 * (a + b)))
                failure = self._geometry(probes)
                if failure:
                    raise ValueError(failure)
                _, _, times, _ = edge_profile(
                    a,
                    b,
                    self.audit.table,
                    self.audit.distances,
                    self.cap,
                    0.5,
                    0.02,
                    lambda: None,
                )
                failure = self._geometry(lattice(a, b))
                if failure:
                    raise ValueError(failure)
                t = float(times[-1])
            except ValueError as exc:
                reason = str(exc)
                if reason.startswith("{"):
                    import json

                    reason = json.loads(reason).get("reason", "unclassified")
                self.stats["rejected_" + reason] += 1
            self.weights[key] = t
        return self.weights[key]

    def time_path(self, vertices):
        return sum(self._weight(a, b) for a, b in zip(vertices, vertices[1:]))

    def certify(self, vertices, max_evaluated_s=420.0):
        """Verify the actual I2 temporal knots and every prefix's brake/hold tail."""
        for a, b in zip(vertices, vertices[1:]):
            issue = self._geometry(lattice(np.asarray(a), np.asarray(b)))
            if issue:
                raise ValueError(issue)
            learned = self.learned_edge(a, b)
            if learned:
                raise ValueError(str(learned))
        parts, reason = self.audit.certificate(
            vertices, self.state, self.cap, max_evaluated_s
        )
        if parts is None:
            raise ValueError(reason)
        return parts

    def _gradient(self, a, b, centre):
        direction = np.abs(b - a)
        direction /= max(float(np.max(direction)), 1e-12)
        speed = min(self.cap, 0.025)
        from unified_margin import LINKS

        radii = np.array(
            [self.audit.table.at(link, direction * speed).r_m for link in LINKS]
        )
        active = [
            i
            for i, k in enumerate(LINKS)
            if np.dot(self.audit.table.rows[k][0], direction) > 1e-12
        ]
        dx = 0.001
        perturb = np.eye(7) * dx
        qs = np.vstack([centre + perturb, centre - perturb])
        clearance = self.audit.distances(qs) - radii
        slack = clearance[:, active].min(axis=1)
        gradient = (slack[:7] - slack[7:]) / (2 * dx)
        if self.gcdf_gradient is not None:
            learned_gap, learned_grad = self.gcdf_gradient(centre)
            self.stats["learned_clearance_gradients"] += 1
            # Compare fractional reserves. The learned field lives in configuration space,
            # while the exact primitive-to-centre distances and radii are in metres.
            metric_reserve = max(
                float(slack.min()) / float(np.median(radii[active])), 1.0e-6
            )
            score_reserve = max(float(learned_gap) / 0.010, 1.0e-6)
            weight = metric_reserve / (metric_reserve + score_reserve)
            learned_grad = np.asarray(learned_grad)
            gradient /= max(np.max(abs(gradient)), 1.0e-12)
            gradient = (1.0 - weight) * gradient + weight * learned_grad / max(
                np.max(abs(learned_grad)), 1.0e-12
            )
        return gradient / max(np.max(np.abs(gradient)), 1e-12)

    def _smooth(self, path, rounds):
        """Insert or push a waypoint away from low clearance; accept only an I2 time decrease."""
        best = self.time_path(path)
        for run in range(rounds):
            initial = best
            candidates = []
            for i, (a, b) in enumerate(zip(path, path[1:])):
                ix = np.linspace(0.04, 0.96, 15)
                probes = a + ix[:, None] * (b - a)
                d = self.audit.distances(probes)
                direction = np.abs(b - a) / np.max(np.abs(b - a))
                from unified_margin import LINKS

                gain = np.array(
                    [np.dot(self.audit.table.rows[k][0], direction) for k in LINKS]
                )
                radii = np.array(
                    [self.audit.table.at(k, 0.025 * direction).r_m for k in LINKS]
                )
                score = (d[:, gain > 1e-12] - radii[gain > 1e-12]).min(axis=1)
                for pos in sorted(set((int(np.argmin(score)), len(probes) // 2))):
                    centre = probes[pos]
                    grad = self._gradient(a, b, centre)
                    for size in (0.05, 0.16, 0.36, 0.68):
                        candidates.append(
                            path[: i + 1] + [centre + size * grad] + path[i + 1 :]
                        )
            for i in range(1, len(path) - 1):
                a, mid, b = path[i - 1 : i + 2]
                grad = self._gradient(a, b, mid)
                for size in (0.06, 0.20, 0.44):
                    candidates.append(path[:i] + [mid + size * grad] + path[i + 1 :])
            for i in range(len(path) - 2):
                for j in range(i + 2, len(path)):
                    candidates.append(path[: i + 1] + path[j:])
            for candidate in candidates:
                if (
                    sum(
                        lower_time(a, b, self.cap)
                        for a, b in zip(candidate, candidate[1:])
                    )
                    >= best
                ):
                    continue
                duration = self.time_path(candidate)
                if duration < best - 1e-8 and not any(
                    self.learned_edge(a, b) for a, b in zip(candidate, candidate[1:])
                ):
                    best, path = duration, candidate
            if best >= initial - 1e-8:
                break
            self.stats["smoothing_improvements"] += 1
        return path, best

    def solve(
        self, start, goals, *, seeds=(), samples=96, neighbors=6, smooth_rounds=2
    ):
        start = np.asarray(start, dtype=float)
        goals = np.asarray(goals, dtype=float).reshape(-1, 7)
        if (
            start.shape != (7,)
            or not np.isfinite(start).all()
            or not np.isfinite(goals).all()
        ):
            raise ValueError("invalid_endpoints")
        issue = self._geometry(start[None])
        if issue:
            return dict(
                vertices=None,
                duration_s=None,
                stats={"start_" + issue: 1},
                limiting=None,
            )
        start_learned = self.learned_edge(start, start)
        if start_learned:
            return dict(
                vertices=None,
                duration_s=None,
                stats=dict(self.stats),
                limiting=dict(scope="all_paths_share_start", **start_learned),
            )
        ends = []
        self.stats["goal_offers"] += len(goals)
        for g in goals:
            issue = self._geometry(g[None])
            if issue:
                self.stats["goal_" + issue] += 1
            elif np.max(np.abs(g - start)) < 1e-12:
                return dict(
                    vertices=[start.tolist()],
                    duration_s=0.0,
                    stats=dict(self.stats),
                    limiting=None,
                )
            else:
                ends.append(g)
        if not ends:
            return dict(
                vertices=None, duration_s=None, stats=dict(self.stats), limiting=None
            )
        vertices, ids, graph = [], {}, []

        def node(q):
            q = np.ascontiguousarray(q, dtype=float)
            key = tuple(q.round(12))
            if key not in ids:
                ids[key] = len(vertices)
                vertices.append(q)
                graph.append({})
            return ids[key]

        def connect(i, j):
            if i != j and j not in graph[i]:
                graph[i][j] = graph[j][i] = lower_time(
                    vertices[i], vertices[j], self.cap
                )

        node(start)
        target = {node(q) for q in ends}
        for i in target:
            connect(0, i)
        for path in seeds:
            if len(path) < 2 or not np.allclose(path[0], start, rtol=0, atol=1e-9):
                continue
            nodes = [node(q) for q in path]
            if nodes[-1] in target:
                for i, j in zip(nodes, nodes[1:]):
                    connect(i, j)
        # Broad samples can connect distinct homotopies. The informed component also tests
        # directions tangential to initial/terminal bottlenecks and partial joint motions.
        for n in range(samples):
            end = ends[int(self.rng.integers(len(ends)))]
            alpha = self.rng.uniform()
            if n % 5 == 0:
                q = self.rng.uniform(self.collision.lower, self.collision.upper)
            elif n % 5 == 1:
                q = start + (end - start) * self.rng.integers(0, 2, 7)
                q += self.rng.normal(0, 0.035, 7)
            else:
                base = (1 - alpha) * start + alpha * end
                sigma = self.rng.choice([0.05, 0.18, 0.45, 0.85])
                q = base + self.rng.normal(0, sigma, 7)
            if not self._geometry(q[None]):
                node(q)
        tree = cKDTree(vertices)
        for i, q in enumerate(vertices):
            _, nearest = tree.query(q, k=min(neighbors + 1, len(vertices)), p=np.inf)
            for j in np.atleast_1d(nearest):
                connect(i, int(j))
        # Lazy shortest path: lower-bound weights are replaced with the actual I2
        # reachability time; stop once the cheapest complete graph route is evaluated.
        known = set()
        while True:
            _, indices = cheapest_route(graph, target)
            if not indices:
                return dict(
                    vertices=None,
                    duration_s=None,
                    stats=dict(self.stats),
                    limiting=None,
                )
            missing = [
                (a, b)
                for a, b in zip(indices, indices[1:])
                if tuple(sorted((a, b))) not in known
            ]
            if not missing:
                failed = [
                    (a, b)
                    for a, b in zip(indices, indices[1:])
                    if self.learned_edge(vertices[a], vertices[b])
                ]
                if not failed:
                    break
                for a, b in failed:
                    graph[a][b] = graph[b][a] = math.inf
                continue
            for a, b in missing:
                graph[a][b] = graph[b][a] = self._weight(vertices[a], vertices[b])
                known.add(tuple(sorted((a, b))))
        self.stats["roadmap_nodes"] = len(vertices)
        self.stats["roadmap_edges"] = sum(map(len, graph)) // 2
        path, duration = self._smooth([vertices[i] for i in indices], smooth_rounds)
        # Report canonical directed timing after undirected graph search.
        directed = sum(
            float(
                edge_profile(
                    a,
                    b,
                    self.audit.table,
                    self.audit.distances,
                    self.cap,
                    0.5,
                    0.02,
                    lambda: None,
                )[2][-1]
            )
            for a, b in zip(path, path[1:])
        )
        return dict(
            vertices=[q.tolist() for q in path],
            duration_s=directed,
            roadmap_and_smoothing_s=duration,
            stats=dict(self.stats),
            limiting=None,
        )
