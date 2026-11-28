"""Independent interval bound from signed trajectory knots and URDF collision solids."""

import sys
from types import SimpleNamespace

import numpy as np


def center_curve(q, v, t):
    """Exactly the selector's trajectoryCurvatures convention, including the legacy linear fallback."""
    dt = np.diff(t)[:, None]
    if not np.all(dt > 0.0) or not np.isfinite(q).all() or not np.isfinite(v).all():
        raise ValueError("Invalid signed trajectory knots")
    integrated = np.all(
        abs(np.diff(q, axis=0) - 0.5 * dt * (v[:-1] + v[1:])) <= 1e-9, axis=1
    )
    return np.where(integrated[:, None], dt * (v[:-1] - v[1:]) / 8.0, 0.0)


def midpoints_and_bounds(q, c, divisions, lever):
    # q(s)=q0+s*dq+4*s*(1-s)*c. Bound its joint deviation from each midpoint over the
    # entire subinterval. Sum lever_j times angular displacement for every upstream joint.
    x = (np.arange(divisions) + 0.5) / divisions
    dq = np.diff(q, axis=0)[:, None, :]
    curve = c[:, None, :]
    x = x[None, :, None]
    mid = q[:-1, None, :] + x * dq + 4 * x * (1 - x) * curve
    span = (
        abs(dq + 4 * (1 - 2 * x) * curve) / (2.0 * divisions)
        + abs(curve) / divisions**2
    )
    return mid.reshape(-1, q.shape[1]), span.reshape(-1, q.shape[1]) @ lever.T


class SignedGeometry:
    def __init__(self, runtime, root):
        sys.path[:0] = [
            str(runtime / "src/care_visibility_cdf/scripts"),
            str(runtime / "src/egocentric_arm_planner/scripts"),
            str(
                root
                / "experiments/unknown_task_lookahead_20261117/revisions/full48_restored"
            ),
        ]
        from check_visibility_self_occlusion import load_collision_primitives
        from known_ground import load_robot_frames
        from review_panel_route_support import link_poses

        self.path = (
            runtime / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        )
        robot, _, frames, rotations = load_robot_frames(str(self.path))
        self.fk = link_poses
        self.kin = SimpleNamespace(frames=frames, rotations=rotations)
        self.primitives = load_collision_primitives(robot)
        self.links = sorted({p["link"] for p in self.primitives})
        self.lever = np.zeros((len(self.primitives), 7))
        for i, p in enumerate(self.primitives):
            geom = p["geometry"]
            if p["type"] == "box":
                radius = np.linalg.norm(geom.size) * 0.5
            elif p["type"] == "cylinder":
                radius = np.hypot(geom.radius, geom.length * 0.5)
            elif p["type"] == "sphere":
                radius = geom.radius
            else:
                raise ValueError("Unknown URDF solid " + p["type"])
            radius += np.linalg.norm(p["origin"][:3, 3])
            link = p["link"]
            while link != "base_link":
                parent, origin, kind, _, idx = frames[link]
                if kind != "fixed":
                    if kind not in ("continuous", "revolute") or idx < 0:
                        raise ValueError("Unbounded kinematic joint")
                    self.lever[i, idx] = radius
                radius += np.linalg.norm(origin[:3, 3])
                link = parent
        self.primitive_links = np.array(
            [self.links.index(p["link"]) for p in self.primitives]
        )

    def solid_distances(self, q, coordinates):
        fk = self.fk(q, self.links, self.kin)
        result = np.empty((len(q), len(coordinates), len(self.primitives)))
        for i, p in enumerate(self.primitives):
            pose = fk[:, self.primitive_links[i]] @ p["origin"]
            local = np.einsum(
                "nki,nij->nkj",
                coordinates[None, :, :] - pose[:, None, :3, 3],
                pose[:, :3, :3],
            )
            geom = p["geometry"]
            if p["type"] == "box":
                d = abs(local) - np.asarray(geom.size) * 0.5
            elif p["type"] == "cylinder":
                d = np.stack(
                    [
                        np.linalg.norm(local[:, :, :2], axis=2) - geom.radius,
                        abs(local[:, :, 2]) - geom.length * 0.5,
                    ],
                    axis=2,
                )
            else:
                result[:, :, i] = np.linalg.norm(local, axis=2) - geom.radius
                continue
            result[:, :, i] = np.linalg.norm(np.maximum(d, 0), axis=2) + np.minimum(
                d.max(axis=2), 0
            )
        return result

    def link_distances(self, q, coordinates):
        solids = self.solid_distances(q, coordinates)
        return np.stack(
            [
                solids[:, :, self.primitive_links == j].min(axis=2)
                for j in range(len(self.links))
            ],
            axis=2,
        )

    def certify(self, path, coordinates, margin):
        q = path[:, :7]
        v = path[:, 7:14]
        time = path[:, -1] * 1e-9
        c = center_curve(q, v, time)
        # Exclusions for base and link1 in the deployed VBC config do not affect high cells.
        included = np.array(
            [p["link"] not in ("base_link", "link1") for p in self.primitives]
        )
        knot = self.solid_distances(q, coordinates)[:, :, included].min(axis=(0, 2))
        upper = knot.copy()
        lower = np.full(len(coordinates), -np.inf)
        checks = np.zeros(len(coordinates), int)
        for n in (1, 2, 4, 8, 16, 32, 64, 128):
            pending = np.flatnonzero((lower < margin + 1e-9) & (upper > margin - 1e-9))
            if not len(pending):
                break
            mid, excursion = midpoints_and_bounds(q, c, n, self.lever)
            sdf = self.solid_distances(mid, coordinates[pending])[:, :, included]
            upper[pending] = np.minimum(upper[pending], sdf.min(axis=(0, 2)))
            step = (sdf - excursion[:, None, included]).min(axis=(0, 2)) - 1e-10
            lower[pending] = np.maximum(lower[pending], step)
            checks[pending] = n
        return [
            dict(
                continuous_lower_m=(float(bound) if np.isfinite(bound) else None),
                sampled_upper_m=float(sample),
                subdivisions_per_knot=int(divisions),
                status="proved_outside"
                if bound > margin + 1e-9
                else "recorded_reference_inside"
                if sample <= margin - 1e-9
                else "inconclusive",
            )
            for bound, sample, divisions in zip(lower, upper, checks)
        ]
