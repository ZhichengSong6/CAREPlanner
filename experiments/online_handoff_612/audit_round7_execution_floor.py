"""Resolve the 5 mm execution audit independently of thicker legacy tracking shells."""

from collections import Counter
import json
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag
from brake_start_trials import MODEL, kinematics
from calibrate_tracking_envelope import save_json, sha
from compute_fixed_mount_mask import RobotGeometry, distance
from monitor_grid_replay import GRID, states_from_grid
from replay_f3_braking_decision import brake_parameters
from score_hard_floor import HARD_FLOOR_M, nearest_unknown
from slow_motion_attribution import messages
from slow_motion_solves import trajectories


def grid_union(bag, lo, hi):
    earlier = None
    union = None
    count = 0
    first = None
    last = None
    with open_bag(bag) as b:
        for _, m, _ in b.read_messages(topics=[GRID]):
            t = m.header.stamp.to_nsec()
            if t > hi:
                continue
            if t <= lo:
                if earlier is None or earlier[0] <= t:
                    earlier = (t, states_from_grid(m))
                continue
            state = states_from_grid(m)
            unknown = state == 0
            union = unknown if union is None else np.logical_or(union, unknown)
            count += 1
            last = max(last or t, t)
    if earlier is None:
        raise ValueError("No native map before start")
    first = earlier[0]
    union = earlier[1] == 0 if union is None else (union | (earlier[1] == 0))
    return (~union).astype(np.uint8), dict(
        grid_first_ns=first, grid_last_ns=last or first, grid_samples=count + 1
    )


def joint_hull(signed, physical_q, physical_v, accel, rate):
    # Every signed suffix lies within its master's knots plus its exact
    # quadratic bow, when trapezoid-consistent, or its straight interpolation.
    # Include the full modeled stopping endpoint from either signed or measured
    # velocity with 150 ms of reaction plus one controller tick.
    observed = list(np.asarray(physical_q))
    velocity = [np.abs(physical_v).max(axis=0)]
    for p in signed.values():
        q, v = p[:, :7], p[:, 7:14]
        velocity.append(abs(v).max(axis=0))
        observed.extend(q)
        if len(q) > 1:
            bow = np.abs(np.diff(p[:, -1]))[:, None] * 1e-9 * abs(v[1:] - v[:-1]) / 8.0
            observed.extend(np.minimum(q[1:], q[:-1]) - bow)
            observed.extend(np.maximum(q[1:], q[:-1]) + bow)
    hi_v = np.max(velocity, axis=0)
    pad = hi_v * (0.15 + 1.0 / rate) + 0.5 * hi_v**2 / np.asarray(accel)
    return np.min(observed, axis=0) - pad, np.max(observed, axis=0) + pad


def certify_joint_box(g, link, levers, lo, hi, union):
    active = np.flatnonzero(levers > 0)
    if len(active) > 2:
        return dict(
            proven=False,
            reason="Joint-box certificate limited to the two proximal joints",
        )
    step = 0.04
    last = None
    for _ in range(3):
        ns = np.maximum(1, np.ceil((hi[active] - lo[active]) / step).astype(int))
        spacing = (hi[active] - lo[active]) / ns
        if np.prod(ns) > 50_000:
            return last or dict(proven=False, reason="Directed cover exceeds budget")
        points = [
            lo[j] + (0.5 + np.arange(n)) * s for j, n, s in zip(active, ns, spacing)
        ]
        q = np.zeros((int(np.prod(ns)), len(g.joints)))
        q[:, active] = list(product(*points))
        d, _ = nearest_unknown(g, [link], q, union[None, :], np.zeros(len(q), int))
        variation = float(np.dot(levers[active], spacing / 2))
        lower = float(d.min()) - variation
        last = dict(
            proven=lower >= HARD_FLOOR_M,
            covered_boxes=len(q),
            material_variation_m=variation,
            centre_min_m=float(d.min()),
            certificate_lower_m=lower,
        )
        if last["proven"] or d.min() < HARD_FLOOR_M:
            return last
        step *= 0.5
    return last


def physical_certificate(z, physical, case, bounds, weak):
    if not weak:
        return dict(proven=True, by_link={})
    union, clocks = grid_union(
        z.read("run/geometry_observations.bag"),
        bounds["start_ros_ns"],
        bounds["end_ros_ns"],
    )
    g = RobotGeometry(case / "baseline/fixed/runtime" / MODEL)
    _, lever = kinematics(g)
    log = z.read("logs/low_level_tracker.log").decode(errors="replace")
    accel, rate = brake_parameters(log, g.joints)
    masters = {
        k: v
        for k, v in trajectories(z, "committed_trajectory").items()
        if k <= bounds["end_ros_ns"]
    }
    with np.load(physical) as f:
        lo, hi = joint_hull(masters, f["q"], f["dq"], accel, rate)
    by = {l: certify_joint_box(g, l, np.asarray(lever[l]), lo, hi, union) for l in weak}
    return dict(
        proven=all(s["proven"] for s in by.values()),
        by_link=by,
        **clocks,
        joint_min=lo.tolist(),
        joint_max=hi.tolist(),
        source="Union of all published native UNKNOWN centres over task time plus preceding snapshot and outside-map cells. Every pose in a joint box enclosing all original signed curves, all physical joint samples, and both nominal stopping endpoints is bounded using per-link material levers.",
    )


def classify_unsafe(record, h=HARD_FLOOR_M):
    if record.get("has_violation") != "1":
        return "safe_native"
    ev = json.loads(record.get("vbc_evidence") or "{}")
    violations = ev.get("violations", [])
    # A continuous-sweep distance may have a motion radius subtracted. It is
    # then only a lower bound: do not turn a negative bound into actual contact.
    if not violations:
        return "unresolved_native"
    reported = int(record.get("violation_count", -1))
    d = [v.get("primitive_signed_distance_m") for v in violations]
    if len(violations) == reported and all(
        isinstance(x, (int, float)) and np.isfinite(x) and x >= h for x in d
    ):
        return "all_reported_witnesses_above_h"
    return "unresolved_native"


def master_enclosure(path, lever):
    q, v, t = path[:, :7], path[:, 7:14], path[:, -1] * 1e-9
    states = [q[0]]
    error = [np.zeros(len(lever))]
    for j, dt in enumerate(np.diff(t)):
        if dt < 0:
            raise ValueError("Nonmonotone signed owner")
        travel = np.maximum(
            abs(q[j + 1] - q[j]), dt * np.maximum(abs(v[j]), abs(v[j + 1]))
        )
        bound = lever @ travel
        n = max(1, int(np.ceil(bound.max() / 0.001)))
        a = np.arange(n + 1)[:, None] / n
        linear = q[j] + a * (q[j + 1] - q[j])
        curves = [linear]
        if np.allclose(
            q[j + 1] - q[j], 0.5 * dt * (v[j] + v[j + 1]), atol=2e-8, rtol=0
        ):
            curves.append(linear + 0.5 * dt * a * (1.0 - a) * (v[j] - v[j + 1]))
        for c in curves:
            states.extend(c)
            error.extend(np.repeat((bound / (2 * n))[None, :], len(c), axis=0))
    return np.asarray(states), np.asarray(error)


def candidate_cell_bound(geom, levers, master, cells, qobs):
    links = list(levers)
    points = np.asarray(cells)
    angles, err = master_enclosure(master, np.asarray([levers[l] for l in links]))
    q = np.vstack((angles, qobs))
    err = np.vstack((err, np.zeros((len(qobs), len(links)))))
    transforms = geom.poses(links, q)
    low = np.inf
    for j, l in enumerate(links):
        for prim in geom.geometry_by_link[l]:
            mat = transforms[l] @ prim["origin"]
            local = np.einsum(
                "nci,nij->ncj", points[None] - mat[:, None, :3, 3], mat[:, :3, :3]
            )
            low = min(low, float(np.min(distance(prim, local) - err[:, j, None])))
    return float(low)


def unified_receipt_matches(record, table_sha256):
    try:
        h = float(record["unified_h_m"])
    except (KeyError, ValueError, TypeError):
        return False
    return (
        record.get("success") == "1"
        and record.get("unified_check") == "pass"
        and record.get("unified_envelope_sha256") == table_sha256
        and h == HARD_FLOOR_M
    )


def audit(stage, case, tag, archive, bounds, signature, speed_model, dest, table_sha256):
    target = dest / "execution_floor" / (tag + ".json")
    physical = stage / (tag + "_physical.npz")
    method = sha(Path(__file__))
    src = sha(physical)
    if target.is_file():
        prev = json.loads(target.read_text())
        if (
            prev.get("method_sha256") == method
            and prev.get("archive_sha256") == signature
            and prev.get("physical_sha256") == src
            and prev.get("expected_g2_table_sha256") == table_sha256
        ):
            return prev
    legacy = stage.name == "baseline"
    weak = (
        [
            l
            for l, v in speed_model["links"].items()
            if min(v["margin_m"]) < HARD_FLOOR_M
        ]
        if legacy
        else []
    )
    counts = Counter()
    examples = []
    native_available = 0
    native_missing = 0
    with ZipFile(archive) as z:
        identities = {}
        for _, r in messages(z, "execution_audit_identity"):
            key = int(r["audit_trajectory_stamp_ns"])
            identities.setdefault(key, set()).add(int(r["execution_stamp_ns"]))
        masters = trajectories(z, "committed_trajectory")
        geom = RobotGeometry(case / "baseline/fixed/runtime" / MODEL)
        _, levers = kinematics(geom)
        with np.load(physical) as f:
            sample_ns = f["t_ns"]
            samples_q = f["q"]
        certs = {}
        for t, r in messages(z, "execution_vbc_summary"):
            if not bounds["start_ros_ns"] <= t <= bounds["end_ros_ns"]:
                continue
            outcome = (
                classify_unsafe(r) if r.get("success") == "1" else "unresolved_native"
            )
            extra = None
            if (
                legacy
                and r.get("success") == "1"
                and r.get("has_violation") == "1"
                and r.get("brake_response_checked") == "0"
            ):
                a = int(r["trajectory_stamp_ns"])
                owners = identities.get(a, set())
                ev = json.loads(r.get("vbc_evidence") or "{}")
                vr = ev.get("violations", [])
                cells = tuple(sorted({tuple(v["point"]) for v in vr if v.get("point")}))
                if (
                    len(owners) == 1
                    and cells
                    and len(vr) == int(r.get("violation_count", -1))
                ):
                    oid = next(iter(owners))
                    participant = (oid, cells)
                    # Include every physical sample in the full scored interval. Its
                    # intersection with a native auditor's <=150ms measured pose is
                    # guaranteed after initial 150ms. Repeated check summaries for
                    # one suffix use the same complete signed master enclosure.
                    if oid in masters and t >= int(sample_ns[0]) + 150000000:
                        if participant not in certs:
                            certs[participant] = candidate_cell_bound(
                                geom, levers, masters[oid], cells, samples_q
                            )
                        lower_bound = certs[participant]
                        extra = dict(
                            owner=oid,
                            all_reported_cells=cells,
                            all_link_full_master_and_measured_lower_m=lower_bound,
                        )
                        if lower_bound >= HARD_FLOOR_M:
                            outcome = "reported_cells_geometrically_above_h"
            counts[outcome] += 1
            if not legacy:
                if unified_receipt_matches(r, table_sha256):
                    native_available += 1
                else:
                    native_missing += 1
            if outcome != "safe_native":
                examples.append(
                    dict(
                        received_ros_ns=t,
                        audit_stamp_ns=int(r.get("trajectory_stamp_ns") or 0),
                        classification=outcome,
                        reason=r.get("reason"),
                        unified_check=r.get("unified_check"),
                        independent_cells=extra,
                    )
                )
        try:
            cert = physical_certificate(z, physical, case, bounds, weak)
        except (KeyError, ValueError, RuntimeError) as ex:
            cert = dict(proven=False, reason=str(ex), by_link={})
    total = sum(counts.values())
    lower = 0
    # Above-h legacy violations describe representative cells. Other native
    # motion intervals or later contacts with that same cell may not be present
    # in this bundle, so this row cannot independently exclude a 5 mm violation.
    upper = (
        total
        if legacy and not cert["proven"]
        else counts["unresolved_native"] + counts["all_reported_witnesses_above_h"]
        if legacy
        else native_missing
    )
    res = dict(
        archive_sha256=signature,
        method_sha256=method,
        expected_g2_table_sha256=table_sha256,
        physical_sha256=src,
        tag=tag,
        native_reports=total,
        native_class_counts=dict(counts),
        floor_violation_lower=lower,
        floor_violation_upper=upper,
        hard_floor_m=HARD_FLOOR_M,
        weak_legacy_links=weak,
        weak_link_geometry=cert,
        unified_native_passes=native_available if not legacy else None,
        unified_missing_or_nonpass=native_missing if not legacy else None,
        unsafe_reports=examples,
        status="no_opportunity"
        if not total
        else "pass"
        if upper == 0
        else "unresolved",
        definition="Same-clock native follow-up reports at the 5 mm contract. Stronger shell flags stay separate. A conservative motion lower bound below h alone is not a measured penetration.",
    )
    save_json(target, res)
    return res
