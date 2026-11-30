"""Keep a real native sample inside a prerequisite while seeking an accessible physical camera pose."""

import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from calibrate_tracking_envelope import save_json, sha
from h4_route_replay import initial_last_seen
from h4_scene import Scene, replay
from i4_dynamic_gap import ProfileAudit
from i4_goal_observations import audit_evidence_timing
from i4_replay_profile import writing_rows
from j2_time_search import TimeSearch
from j3_route_search import compressed
from j4_causal_exploration import advance_native
from oracle_exploration import STUDY, read
from oracle_ray_model import FRAMES


def local_lattice_sample(pixel, near_depth_m, adapted_start, sample):
    """Recover the native 25-mm free-space sample in the camera frame."""
    ray = np.r_[pixel, 1.0]
    distance = np.linalg.norm(np.asarray(sample) - adapted_start)
    lattice = round(distance / 0.025) * 0.025
    if abs(lattice - distance) > 2.0e-5:
        raise ValueError("Native free-space sample is not on the 25 mm lattice")
    return ray * (near_depth_m + lattice / np.linalg.norm(ray))


def solve(root, cells, limit, ground=False, yaw_cap=None, start_aperture=False):
    d = root / STUDY / "612_round10"
    parent = d / "j4/baseline"
    out = parent / (
        ("pixel_gap_yaw%03d" % round(yaw_cap * 1000))
        if yaw_cap is not None
        else ("pixel_gap_ground" if ground else "pixel_gap_search")
    )
    if start_aperture:
        if yaw_cap is None:
            raise ValueError(
                "Inverse search in the starting component requires a proved angular limit"
            )
        out = parent / "start_aperture/hinge_inverse"
    out.mkdir(exist_ok=True, parents=True)
    scene = Scene(root, "baseline")
    scene.load_source_clock("c617g2empty1retry1")
    model = d.parent / "612_round9/i1/g2_measured_brake_envelope.json"
    audit = ProfileAudit(scene, model, "g2")
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        original = z["state"]
        q0 = z["q_start"]
    known = original.copy()
    with np.load(parent / "closure/derivations_physical_q0_map.npz") as z:
        ready = z["indices"][:, 0] >= 0
    known[ready & (known != 2)] = 1
    archive = read(parent / "closure/result.json")["variants"]["physical_q0_map"]
    table = np.array([audit.table.at_speed(l, 0.0).r_m for l in scene.links])
    source = scene.optics
    path_search = TimeSearch(audit, original)
    for cell in cells:
        dest = out / str(cell)
        dest.mkdir(exist_ok=True)
        pri = archive["per_cell"].get(str(cell), {})
        qs = [v["q"] for v in pri.get("best_blocked_or_relaxed_producers", [])]
        near = sorted((parent / "dependency_optics" / str(cell)).glob("radial_*.json"))
        for f in near:
            valid = [
                v for v in read(f)["reported_diverse_witnesses"] if not v["occupied"]
            ]
            valid.sort(key=lambda v: len(v["required_unknown"]))
            for v in valid:
                if all(np.linalg.norm(np.array(v["q"]) - p) > 0.24 for p in qs):
                    qs.append(np.array(v["q"]))
                if len(qs) >= 12:
                    break
        middles = [q0]
        if cell in (14408, 14409):
            donors = []
            for f in sorted(parent.glob("shared_refined_%d_*/result.json" % cell)):
                v = read(f)["best"]
                donors.append((v["first_native_free_s"], v))
            if donors:
                best = min(donors, key=lambda v: v[0])[1]
                qs = [np.array(best["vertices"][-1])] + qs
                middles = [np.array(v) for v in best["vertices"][:-1]]
        if start_aperture:
            qs = []
            for f in near:
                rows = sorted(
                    read(f)["reported_diverse_witnesses"],
                    key=lambda v: (len(v["required_unknown"]), -v["geometric_spare_m"]),
                )
                for v in rows:
                    q = np.asarray(v["q"])
                    if (
                        abs(q[0]) < yaw_cap
                        and not v["occupied"]
                        and all(np.linalg.norm(q - k) > 0.08 for k in qs)
                    ):
                        qs.append(q)
        qs = [np.array(q) for q in qs[:limit]]
        candidates = []
        tried = []
        best_real = None
        for sid, q_seed in enumerate(qs):
            b, heads = source.frames(q_seed[None])
            for head, h in enumerate(heads[0]):
                pixels = [v for v in writing_rows(scene, b[0], h, cell) if v["free"]]
                if not pixels:
                    continue
                pix = [
                    pixels[k]
                    for k in np.linspace(
                        0, len(pixels) - 1, min(2, len(pixels))
                    ).astype(int)
                ]
                if ground and len(pixels) > 2:
                    pix = [
                        pixels[k]
                        for k in np.linspace(
                            0, len(pixels) - 1, min(4, len(pixels))
                        ).astype(int)
                    ]
                for v in pix:
                    raw = np.r_[source.pixels[v["pixel_index"]], 1.0]
                    local = local_lattice_sample(
                        source.pixels[v["pixel_index"]],
                        source.near,
                        v["adapted_start_m"],
                        v["first_target_sample_m"],
                    )
                    baseline = h[:3, :3] @ local + h[:3, 3]
                    if np.linalg.norm(baseline - v["first_target_sample_m"]) > 2.0e-5:
                        continue
                    lo = replay.COORDS[cell] - 0.025
                    hi = lo + 0.05
                    bound = list(zip(scene.cert.lower, scene.cert.upper))
                    if yaw_cap is not None:
                        bound[0] = (-yaw_cap, yaw_cap)
                    for label, grid in (
                        ("physical_map", original),
                        ("optimistic_map", known),
                    ):
                        audit.grid(grid)

                        # Use one finite-difference Jacobian call for all seven links and the same physical pixel.
                        def values(q):
                            q = np.atleast_2d(q)
                            head_frames = source.robot.poses([FRAMES[head]], q)[
                                FRAMES[head]
                            ]
                            pts = (head_frames[:, :3, :3] @ local) + head_frames[
                                :, :3, 3
                            ]
                            result = np.c_[
                                pts - lo - 0.00005,
                                hi - pts - 0.00005,
                                audit.distances(q) - table - 0.00005,
                            ]
                            if ground and v["physical_hit"] == 1:
                                slope = head_frames[:, 2, :3] @ raw
                                z = head_frames[:, 2, 3]
                                result = np.c_[
                                    result,
                                    z + source.near * slope - 0.00005,
                                    -(z + source.far * slope) - 0.00005,
                                ]
                            return result

                        def jac(q):
                            d = 0.000025
                            inc = np.eye(7) * d
                            g = values(np.vstack((q + inc, q - inc)))
                            return ((g[:7] - g[7:]) / (2 * d)).T

                        def obj(q):
                            if cell in (14408, 14409):
                                return (
                                    abs(q[2])
                                    + 0.8 * abs(q[1])
                                    + 0.45 * abs(q[3])
                                    + 0.18 * np.abs(q[4:]).sum()
                                    + 0.04 * np.linalg.norm(q - q_seed)
                                )
                            return 0.9 * np.dot(q - q_seed, q - q_seed) + 0.10 * np.dot(
                                q - q0, q - q0
                            )

                        x = minimize(
                            obj,
                            q_seed,
                            method="SLSQP",
                            bounds=bound,
                            constraints=[
                                dict(type="ineq", fun=lambda q: values(q)[0], jac=jac)
                            ],
                            options=dict(maxiter=40, ftol=1e-7),
                        )
                        q = x.x
                        audit.grid(original)
                        req = audit.c.rest(q, audit.hold)
                        if req.issues:
                            continue
                        mu, oc = req.blocked(original)
                        if len(oc):
                            continue
                        b2, H2 = source.frames(q[None])
                        ray = source.rays(b2[0], H2[0, head])
                        gr = source.map_rays(H2[0, head], ray)[0]
                        if gr[cell] != 1:
                            continue
                        sample = [
                            p
                            for p in writing_rows(scene, b2[0], H2[0, head], cell)
                            if p["free"]
                        ]
                        if not sample:
                            continue
                        uq, oo = req.blocked(known)
                        row = dict(
                            q=q.tolist(),
                            source_pose=sid,
                            initial_q=q_seed.tolist(),
                            solved_on=label,
                            source_head=head,
                            unknown=mu.tolist(),
                            remaining_after_previous_closure=uq.tolist(),
                            physical_pixel=sample[0]["pixel_index"],
                            raw_witness=sample[0],
                            minimum_constraint_on_original_map_m=float(values(q).min()),
                            solver_success=bool(x.success),
                        )
                        candidates.append(row)
                        if len(mu) or (
                            not start_aperture and cell not in (14408, 14409)
                        ):
                            continue
                        routes = [[q0, q], middles + [q]]
                        if len(middles) > 1:
                            mid = middles[-1].copy()
                            mid[4:] = q[4:]
                            routes.append([q0, mid, q])
                        costs = [path_search.time_path(r) for r in routes]
                        k = int(np.argmin(costs))
                        t = costs[k]
                        if not np.isfinite(t) or t > max(
                            54.0, best_real["duration_s"] + 0.6 if best_real else 0
                        ):
                            continue
                        path = routes[k]
                        try:
                            parts = path_search.certify(path, 60.0)
                            tracking = np.zeros(len(original), bool)
                            tracking[cell] = True
                            after, _, end, changes, obs = advance_native(
                                scene,
                                parts,
                                0.0,
                                original,
                                initial_last_seen(scene),
                                tracking,
                            )
                            audit_evidence_timing(audit, parts, original, 0.0, changes)
                        except ValueError:
                            continue
                        event = next(
                            (
                                e
                                for e in obs["fused_packets_with_state_changes"]
                                if cell in e["free"]
                            ),
                            None,
                        )
                        if event is None:
                            continue
                        tried.append([float(t), event["fused_s"]])
                        if (
                            best_real is None
                            or event["fused_s"] < best_real["first_native_free_s"]
                        ):
                            best_real = dict(
                                first_native_free_s=event["fused_s"],
                                eight_head_complete_s=end,
                                curve_duration_s=float(t),
                                duration_s=float(t),
                                first_event=event,
                                evidence=obs,
                                vertices=[np.asarray(r).tolist() for r in path],
                                prefixes=len(parts),
                            )
                            compressed(
                                dest / "curve.json.gz",
                                dict(vertices=best_real["vertices"], segments=parts),
                            )
                            np.savez_compressed(
                                dest / "after.npz", state=after, q=q, t=end
                            )
            save_json(
                dest / "result.json",
                dict(
                    cell=cell,
                    seeds=len(qs),
                    processed_seed=sid + 1,
                    source_clock_sha256=sha(scene.clock_path),
                    proposals=candidates,
                    route_attempts=tried,
                    best=best_real,
                ),
            )
        print(
            cell,
            len(candidates),
            min((len(x["unknown"]) for x in candidates), default=None),
            min(
                (len(x["remaining_after_previous_closure"]) for x in candidates),
                default=None,
            ),
            best_real and best_real["first_native_free_s"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--cells", type=int, nargs="+", required=True)
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--include-ground-depth", action="store_true")
    p.add_argument("--yaw-cap", type=float)
    p.add_argument("--start-aperture", action="store_true")
    a = p.parse_args()
    solve(
        a.workspace,
        a.cells,
        a.limit,
        a.include_ground_depth,
        a.yaw_cap,
        a.start_aperture,
    )
