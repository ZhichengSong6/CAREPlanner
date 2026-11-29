"""Measure explicit path gaps and verify fixed native motion prefixes and emergency tails on isolated maps."""

import argparse
import hashlib
from collections import OrderedDict
from bisect import bisect_left
import gzip
import json
import os
from pathlib import Path
import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene, replay
from i4_joint_gap import static_contract, edge
from compute_fixed_mount_mask import distance
from oracle_exploration import STUDY, read
from certified_speed_profile import (
    NativeReferenceAudit,
    parameterize,
    speed_limits,
    edge_profile,
)
from unified_margin import UnsupportedSpeed, LINKS, JOINTS


class ProjectedMargin:
    """Conditional paired-table projection. Actual future joint velocity is not observed."""

    def __init__(self, paired, mode="diagonal"):
        self.edges = paired.edges
        self.rows = {}
        self.mode = mode
        self.sha256 = paired.sha256
        for link, (lever, cap, cells) in paired.rows.items():
            bins = []
            for r in range(len(self.edges)):
                if mode == "diagonal":
                    bins.append(cells.get((r, r)))
                    continue
                covered = [
                    cells.get((m, r)) for m in range(bisect_left(self.edges, cap) + 1)
                ]
                bins.append(
                    None
                    if any(x is None for x in covered)
                    else max(covered, key=lambda x: x.r_m)
                )
            self.rows[link] = lever, cap, bins

    def at_speed(self, link, value):
        lever, cap, bins = self.rows[link]
        i = bisect_left(self.edges, value)
        if value < 0 or value > cap or i >= len(bins) or bins[i] is None:
            raise UnsupportedSpeed(f"no_{self.mode}_support:{link}:{value}")
        return bins[i]

    def at(self, link, dq):
        return self.at_speed(link, np.dot(self.rows[link][0], np.abs(dq)))


def wire(points, stamp):
    from genpy import Time, Duration
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    t = JointTrajectory()
    t.header.stamp = Time(stamp // 10**9, stamp % 10**9)
    t.joint_names = list(JOINTS)
    for s, q, v, a in points:
        t.points.append(
            JointTrajectoryPoint(
                positions=q,
                velocities=v,
                accelerations=a,
                time_from_start=Duration.from_sec(s),
            )
        )
    return t


class ProfileAudit:
    def __init__(self, scene, model, kind):
        self.scene = scene
        self.kind = kind
        d = scene.root / STUDY / "612_round9"
        self.model = model
        correct = d / "i1/g2_measured_brake_envelope.json"
        gate = read(d / "i2/gate.json")
        library = (
            scene.root / ".runtime_tmp/c619_i2_final/libcare_certified_reference.so"
        )
        self.library_sha = sha(library)
        if (
            self.library_sha != gate["reference_library_sha256"]
            or sha(correct) != gate["envelope_sha256"]
        ):
            raise ValueError(
                "The production I2 reference library or G2 table differs from its retained gate"
            )
        env = dict(
            CARE_UNIFIED_MARGIN="true",
            CARE_SPEED_CAP_FROM_ENVELOPE="true",
            CARE_PHASE_ENVELOPE="false",
            CARE_UNKNOWN_HARD_FLOOR_M="0.005",
            CARE_TRACKING_ENVELOPE_FILE=str(
                d.parent / "612_round5/e1/tracking_envelope.json"
            ),
            CARE_BRAKE_START_ENVELOPE_FILE=str(correct),
            CARE_CERTIFIED_REFERENCE_LIBRARY=str(library),
        )
        os.environ.update(env)
        self.native = NativeReferenceAudit(scene.collision, sha(correct))
        self.c, self.hold = static_contract(scene, model, kind)
        self.table = self.c.table if kind == "g2" else ProjectedMargin(self.c.table)
        self.stamp = int(scene.tick["map_origin_ros_ns"])
        self.grid_digest = None
        self.clearance_cache = OrderedDict()

    def grid(self, state):
        identity = hashlib.sha256(state.tobytes()).digest()
        if self.grid_digest == identity:
            return
        self.native.set_grid(
            np.ascontiguousarray(state, dtype=np.uint8),
            np.array(replay.SHAPE, np.int32),
            replay.LO,
            replay.RES,
            self.stamp,
        )
        self.grid_digest = identity

    def distances(self, qs):
        q = np.ascontiguousarray(qs, dtype=float)
        if len(q) > 8192:
            raise ValueError(
                "unexpanded_native_adaptive_grid_" + str(len(q)) + "_samples"
            )
        key = (self.grid_digest, hashlib.sha256(q.tobytes()).digest())
        if key not in self.clearance_cache:
            # Each native FK call stores every material primitive for all input
            # frames. Split the same exact requested batch to bound its memory.
            self.clearance_cache[key] = np.vstack(
                [self.native.distances(q[i : i + 192]) for i in range(0, len(q), 192)]
            )
            if len(self.clearance_cache) > 256:
                self.clearance_cache.popitem(last=False)
        return self.clearance_cache[key]

    def profile_times(self, verts, state, cap):
        self.grid(state)
        total = 0.0
        try:
            for a, b in zip(verts, verts[1:]):
                if np.max(abs(np.asarray(b) - a)) < 1.0e-10:
                    continue
                _, _, timing, _ = edge_profile(
                    np.asarray(a),
                    np.asarray(b),
                    self.table,
                    self.distances,
                    cap,
                    0.5,
                    0.02,
                    lambda: None,
                )
                if timing[-1] > 3600.0:
                    return None, "no_executable_speed_profile"
                total += timing[-1]
        except ValueError as exc:
            return None, str(exc)
        return float(total), None

    def certificate(self, verts, state, cap=2.0, max_evaluated_s=420.0):
        self.grid(state)
        try:
            if max_evaluated_s is not None:
                estimated, reason = self.profile_times(
                    verts, state, min(cap, 0.5 * 0.02 * (50 - 4))
                )
                if reason:
                    return None, reason
                if estimated > max_evaluated_s:
                    return None, "unexpanded_action_duration_s=" + str(estimated)
            parts = parameterize(verts, self.table, self.distances, joint_limit=cap)
            self.verify_parts(parts, state)
            return parts, None
        except (ValueError, RuntimeError) as exc:
            return None, str(exc)

    def verify_parts(self, parts, state):
        self.grid(state)
        if self.kind == "g2":
            for p in parts:
                self.native.check_trajectory(wire(p["points"], self.stamp))
        else:
            # Distances use the same native map and geometry. Per-key empirical radii
            # depend on the simultaneous *assumed* measured and planned reference speed.
            # Hardware admission is unavailable for this candidate and is kept separate.
            for p in parts:
                pts = p["points"]
                ts = np.array([v[0] for v in pts])
                q = np.array([v[1] for v in pts])
                dq = np.array([v[2] for v in pts])
                dt = np.diff(ts)
                mid = 0.5 * (q[:-1] + q[1:]) - 0.125 * dt[:, None] * (dq[1:] - dq[:-1])
                dist = self.native.distances(mid)
                for j, l in enumerate(LINKS):
                    lever = self.table.rows[l][0]
                    hi = np.maximum(abs(dq[:-1]), abs(dq[1:])) @ lever
                    radii = np.array([self.table.at_speed(l, float(v)).r_m for v in hi])
                    bound = 0.5 * dt * hi
                    if np.any(dist[:, j] < radii + bound - 1e-10):
                        raise ValueError("paired_continuous_enclosure:" + l)

    def proposal(self, verts, state, cap):
        allu = set()
        hard = set()
        per_edge = []
        for a, b in zip(verts, verts[1:]):
            a, b = np.array(a), np.array(b)
            delta = b - a
            length = np.max(abs(delta))
            unit = delta / length
            step = length / max(2, int(np.ceil(np.linalg.norm(delta) / 0.01)))
            speed = np.r_[0.0, [abs(unit) @ self.table.rows[k][0] for k in LINKS]] * cap
            radius = np.r_[
                0.0, [self.table.at_speed(k, v).r_m for k, v in zip(LINKS, speed[1:])]
            ]
            gain = np.r_[0.0, [abs(unit) @ self.table.rows[k][0] for k in LINKS]]
            # This covers the speed inversion margin along the entire straight edge.
            tube = 0.5 * step * gain + 0.02 * speed
            m = np.column_stack([radius + tube, radius + tube + self.c.old])
            req = edge(self.c, m, a, b, 0.002)
            u, o = req.blocked(state)
            hard.update(o.tolist())
            allu.update(u.tolist())
            per_edge.append(
                dict(
                    cap=cap,
                    cells=u.tolist(),
                    occupied=o.tolist(),
                    issues=list(req.issues),
                )
            )
        return allu, hard, per_edge


def gap_witnesses(au, state, verts, parts, flats):
    if not flats:
        return []
    links = au.scene.optics.links
    op = au.scene.optics
    ids = np.asarray(flats, dtype=int)
    if parts:
        from i4_replay_profile import Curve

        curve = Curve(dict(segments=parts))
        ts = sorted(
            {
                sum(x["prefix_s"] for x in parts[:n]) + r[0]
                for n, p in enumerate(parts)
                for r in p["points"]
                if r[0] <= p["prefix_s"] + 1e-9
            }
        )
        times = np.unique(np.r_[ts, [(a + b) / 2 for a, b in zip(ts, ts[1:])]])
        q, v = curve.sample(times)
        r = np.array([[au.table.at(l, dq).r_m for l in LINKS] for dq in v])
    else:
        samples = []
        for a, b in zip(verts, verts[1:]):
            a, b = np.array(a), np.array(b)
            n = max(2, int(np.ceil(np.max(abs(b - a)) / 0.002)))
            samples.extend(a + np.linspace(0, 1, n + 1)[:, None] * (b - a))
        q = np.array(samples)
        r = np.tile(au.hold[1:, 0], (len(q), 1))
        times = None
    # Save source measures independently at the terminal and on the entire approach.
    out = [
        dict(
            flat=int(f),
            index=np.array(np.unravel_index(f, replay.SHAPE)).tolist(),
            centre_m=replay.COORDS[f].tolist(),
            state_on_actual_map=int(state[f]),
            terminal=None,
            approach=None,
        )
        for f in ids
    ]
    best = np.full((2, len(ids)), np.inf)
    for st in range(0, len(q), 128):
        stop = min(st + 128, len(q))
        bodies = op.frames(q[st:stop])[0]
        for i, link in enumerate(links):
            if link not in LINKS:
                continue
            l = LINKS.index(link)
            primitive = op.robot.geometry_by_link[link][i - links.index(link)]
            tf = bodies[:, i]
            local = np.einsum(
                "bcj,bjk->bck",
                replay.COORDS[ids][None] - tf[:, None, :3, 3],
                tf[:, :3, :3],
            )
            ds = distance(primitive, local.reshape(-1, 3)).reshape(len(tf), len(ids))
            for group in (0, 1):
                if group == 1 and stop < len(q):
                    continue
                if group == 0:
                    reserves = ds - r[st:stop, l, None]
                    idx = np.argmin(reserves, axis=0)
                else:
                    reserves = ds - au.hold[l + 1, 0]
                    idx = np.full(len(ids), len(tf) - 1)
                vals = reserves[idx, np.arange(len(ids))]
                for j in np.flatnonzero(vals < best[group]):
                    k = int(idx[j])
                    required = float(r[st + k, l] if group == 0 else au.hold[l + 1, 0])
                    best[group, j] = vals[j]
                    out[j]["approach" if group == 0 else "terminal"] = dict(
                        link=link,
                        primitive=op.names[i],
                        required_m=required,
                        signed_distance_m=float(ds[k, j]),
                        reserve_m=float(vals[j]),
                        sample=int(st + k),
                        profile_time_s=float(times[st + k])
                        if times is not None
                        else None,
                        q=q[st + k].tolist(),
                    )
    return out


def run(scene, directory, model, kind):
    au = ProfileAudit(scene, model, kind)
    with_rrt = read(directory / "rrt_union.json")
    with np.load(directory / "state.npz") as f:
        state = f["state"]
    row = with_rrt["winner"]
    candidates = []
    if row is None:
        return None
    datasets = [with_rrt]
    if (directory / "rrt_motion_union.json").is_file():
        datasets.append(read(directory / "rrt_motion_union.json"))
    candidates = [
        h["valid_path"]
        for dataset in datasets
        for h in dataset["attempts"]
        if "valid_path" in h
    ]
    if kind == "two_dimensional":
        # Re-evaluate the independently discovered G2 obstacle detour under the
        # paired candidate's own geometry and actual causal source map.
        peer = directory.parents[1] / "g2/native25/dynamic_union.json"
        if peer.is_file():
            prev = read(peer)
            verts = [np.asarray(q) for q in prev["vertices"]]
            with np.load(directory / "state.npz") as s0:
                anchor = s0["anchor"]
            if np.max(abs(verts[0] - anchor)) < 1.0e-7:
                terminal = au.c.rest(verts[-1], au.hold)
                u, o = terminal.blocked(state)
                ids = set(u.tolist())
                ok = not terminal.issues and not len(o)
                for a, b in zip(verts, verts[1:]):
                    req = edge(au.c, au.hold, a, b, 0.002)
                    g, hard = req.blocked(state)
                    if req.issues or len(hard):
                        req = edge(au.c, au.hold, a, b, 0.0008)
                        g, hard = req.blocked(state)
                    ids.update(g.tolist())
                    ok = ok and not req.issues and not len(hard)
                if ok:
                    candidates.append(
                        dict(
                            ik=prev["ik"],
                            route="rechecked_other_table_geometry",
                            vertices=[q.tolist() for q in verts],
                            terminal=u.tolist(),
                            approach=sorted(ids),
                            approach_excluding_terminal=sorted(ids - set(u.tolist())),
                            union=sorted(ids),
                            joint_length=sum(
                                np.linalg.norm(b - a) for a, b in zip(verts, verts[1:])
                            ),
                        )
                    )
    with gzip.open(directory / "path_candidates.jsonl.gz", "rt") as ff:
        candidates.extend(x for x in json.load(ff) if "vertices" in x)
    candidates = sorted([row] + candidates, key=lambda x: len(x["union"]))
    permissive = state.copy()
    permissive[permissive == 0] = 1
    immutable = []
    reachable = None
    seen = set()
    for option in candidates:
        key = tuple(tuple(np.round(q, 9)) for q in option["vertices"])
        if key in seen:
            continue
        seen.add(key)
        possible, why = au.profile_times(option["vertices"], permissive, 2.0)
        immutable.append(
            dict(
                ik=option["ik"],
                route=option["route"],
                candidate_unknowns=len(option["union"]),
                time_parameterizable_if_all_UNKNOWN_free=possible is not None,
                permissive_profile_time_s=possible,
                reason=why,
            )
        )
        if possible and reachable is None:
            reachable = option
        if reachable is not None:
            # Costs are ordered by cardinality. This is a greedy search with
            # a witnessed feasible upper bound, not an exhaustive optimizer.
            break
    print(
        scene.scene,
        kind,
        "permissive paths",
        len(immutable),
        reachable is not None,
        flush=True,
    )
    if reachable is not None:
        row = reachable
    vertices = row["vertices"]
    base = set(row["union"])
    actual, refusal = au.certificate(vertices, state)
    attempts = []
    success = []
    for cap in (0.01, 0.025, 0.055, 0.12, 0.25):
        try:
            cells, hard, details = au.proposal(vertices, state, cap)
        except ValueError as exc:
            attempts.append(dict(cap=cap, reason=str(exc)))
            continue
        candidates = [("static_cells_only", base), ("first_moving_bins", base | cells)]
        for provenance, needed in candidates:
            hypothesis = state.copy()
            hypothesis[list(needed)] = 1
            parts, fail = au.certificate(vertices, hypothesis)
            used = 2.0
            if not parts:
                parts, fail = au.certificate(vertices, hypothesis, cap)
                used = cap
            attempts.append(
                dict(
                    cap=cap,
                    assumption=provenance,
                    missing=len(needed),
                    occupied_at_proposed_constant_cap=sorted(hard),
                    reason=fail,
                    segments=len(parts) if parts else None,
                )
            )
            if parts:
                success.append(
                    (
                        len(needed),
                        sum(p["prefix_s"] for p in parts),
                        needed,
                        used,
                        parts,
                    )
                )
                break
        print(scene.scene, kind, "tested proposed gap", cap, len(success), flush=True)
        if success:
            break
    if success:
        _, t, chosen, cap, parts = min(success, key=lambda x: x[:2])
    else:
        t = cap = None
        chosen = base
        parts = None
    witnesses = gap_witnesses(au, state, vertices, parts, sorted(chosen))
    if any(x["state_on_actual_map"] != 0 for x in witnesses):
        raise ValueError("A reported missing cell is already known")
    result = dict(
        scene=scene.scene,
        kind=kind,
        table_sha256=sha(model),
        native_preview_sha256=au.library_sha,
        extrapolation="G2 uses actual I2 native wire verifier"
        if kind == "g2"
        else "Offline prediction v_measured=v_reference for each link; future measured speed is unknown",
        route=row["route"],
        ik=row["ik"],
        vertices=vertices,
        source_map_verified_without_inference=actual is not None,
        source_map_refusal=refusal,
        conditional_speed_profile_supported=parts is not None,
        chosen_joint_vcap_rad_s=cap,
        candidate_duration_s=t,
        prefixes=len(parts) if parts else None,
        static_cells=sorted(base),
        terminal=row["terminal"],
        approach=sorted(chosen),
        approach_only=sorted(chosen - set(row["terminal"])),
        hypothetically_free=sorted(chosen),
        potential_speed_or_discretization_cells=sorted(chosen - base),
        per_cell=witnesses,
        attempts=attempts,
        immutable_route_trials=immutable,
        no_hypothesis_written_to_map=True,
        no_dynamic_GCDF_approvals_claimed=True,
    )
    hypoth = state.copy()
    hypoth[list(chosen)] = 1
    speed_samples = []
    for grid, identity in [
        (state, "actual_native_state"),
        (hypoth, "only_listed_UNKNOWN_hypothetically_free"),
        (permissive, "all_UNKNOWN_hypothetically_free"),
    ]:
        au.grid(grid)
        for i, (a, b) in enumerate(zip(vertices, vertices[1:])):
            a, b = np.array(a), np.array(b)
            delta = b - a
            length = np.max(abs(delta))
            unit = delta / length
            n = max(2, int(np.ceil(np.linalg.norm(delta) / 0.01)))
            x = np.linspace(0, length, n + 1)
            step = length / n
            qs = a + x[:, None] * unit
            dist = au.native.distances(qs)
            lim_joint = cap or 2.0
            per = np.zeros((n + 1, len(LINKS)))
            for j, l in enumerate(LINKS):
                lever, maximum, bins = au.table.rows[l]
                gain = np.dot(lever, abs(unit))
                for high, binvalue in zip(au.table.edges, bins):
                    if binvalue is None:
                        continue
                    speed = min(high, maximum, gain * lim_joint)
                    allowed = (
                        dist[:, j] >= binvalue.r_m + 0.5 * step * gain + 0.02 * speed
                    )
                    per[allowed, j] = min(high, maximum)
            for j, q in enumerate(qs):
                entry = dict(
                    map=identity,
                    edge=i,
                    spatial_index=j,
                    path_distance_max_joint_rad=float(x[j]),
                    q=q.tolist(),
                    effective_clearance_m_by_link=dist[j].tolist(),
                    max_supported_material_speed_mps_by_link=per[j].tolist(),
                )
                try:
                    entry["v_lim_path_rad_s"] = float(
                        speed_limits(
                            au.table, dist[j : j + 1], unit, lim_joint, step, 0.02
                        )[0]
                    )
                except ValueError as err:
                    entry.update(v_lim_path_rad_s=None, reason=str(err))
                speed_samples.append(entry)
    from i5_ray_chords import write_rows

    fn = directory / "sample_speed_limits.jsonl.gz"
    write_rows(fn, speed_samples)
    result["local_speed_inversion"] = dict(
        file=fn.name,
        sha256=sha(fn),
        records=len(speed_samples),
        link_order=LINKS,
        geometry="Native effective distance is min(UNKNOWN signed centre distance, OCCUPIED distance minus existing obstacle inflation), including outside centres. Per-cell primitive distances appear in per_cell. No hypothetical state is used in the online map.",
    )
    save_json(directory / "dynamic_union.json", result)
    if parts:
        with gzip.open(directory / "conditional_profile.json.gz", "wt") as f:
            json.dump(dict(segments=parts), f, separators=(",", ":"))
    print(scene.scene, kind, len(base), len(chosen), cap, t, refusal, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--kind", default="g2")
    a = p.parse_args()
    run(Scene(a.workspace, a.scene), a.directory, a.table, a.kind)
