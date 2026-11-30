"""Compare time-weighted paths with the frozen I2 observations and the 4.90 h approach."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np

from calibrate_tracking_envelope import save_json, sha
from certified_path_contract import canonical, path_record
from h4_plan import goal_errors
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from j2_gcdf_gradient import FrozenGradient
from j2_time_diagnosis import speed_attribution, distribution
from j2_time_search import TimeSearch
from j2_wrist_preview import WristPreview
from oracle_exploration import STUDY, read
from unified_margin import LINKS


def explore_terminals(audit, grid, start, seeds, bank, rng):
    """Locally vary position, orientation and redundant joints within the original tolerances."""
    audit.grid(grid)
    scene = audit.scene
    pos_limit = scene.goal["task_position_tolerance_m"]
    angle_limit = scene.goal["task_orientation_tolerance_rad"]
    clouds = [np.asarray(seeds), np.asarray(bank)]
    elite = np.asarray(seeds)
    count = 0
    for level in (0.095, 0.060, 0.040, 0.026, 0.017, 0.011):
        draw = np.repeat(elite, 128, axis=0)
        draw += rng.normal(0, level, draw.shape)
        clouds.append(draw)
        points = np.vstack(clouds)
        ep, ea = goal_errors(scene, points)
        keep = (
            (ep <= pos_limit)
            & (ea <= angle_limit)
            & np.all(
                (points >= scene.cert.lower) & (points <= scene.cert.upper), axis=1
            )
        )
        points = points[keep]
        count += len(points)
        gap = np.vstack(
            [audit.distances(points[i : i + 512]) for i in range(0, len(points), 512)]
        )
        delta = abs(points - start)
        direction = delta / np.max(delta, axis=1)[:, None]
        reserve = gap.copy()
        for j, link in enumerate(LINKS):
            lever, _, bins = audit.table.rows[link]
            speed = direction @ lever * 0.025
            radii = np.array([r.r_m if r is not None else np.inf for r in bins])
            reserve[:, j] -= radii[np.searchsorted(audit.table.edges, speed)]
        elite = []
        for i in np.argsort(-reserve.min(axis=1)):
            q = points[i]
            if any(np.max(abs(q - p)) < level for p in elite):
                continue
            if not audit.c.rest(q, audit.hold).allowed(grid):
                continue
            elite.append(q)
            if len(elite) >= 24:
                break
        if not elite:
            break
        elite = np.array(elite)
        clouds = [elite]
    return list(elite), count


def run(root, out, task, samples, seed, prior_route=None):
    base = root / STUDY
    previous = base / "612_round9"
    scene = Scene(root, "height_clutter")
    m = previous / "i1/g2_measured_brake_envelope.json"
    audit = ProfileAudit(scene, m, "g2")
    if task != "historical":
        tag = "c617g5finalclutter1"
        source = previous / f"i2/final/profiles/{tag}_{task}.json"
        frozen = read(source)
        old = sum(s["prefix_s"] for s in frozen["segments"])
        state = scene.grid.copy()
        outputs = out / "observations"
        start, end = frozen["vertices"][0], frozen["vertices"][-1]
        goals, seeds = [end], [frozen["vertices"]]
    else:
        source = (
            previous
            / "i4/post_observation_reroute/expanded/new_route_reassessment.json"
        )
        source_paths = read(source)["uncapped_edge_timing"]
        with np.load(source.parent / "state.npz") as f:
            state = f["state"].copy()
        state[state == 0] = 1
        old = min(
            r["checks"]["all_unknown_assumed_free"]["estimated_motion_s"]
            for r in source_paths
            if r["checks"]["all_unknown_assumed_free"][
                "geometrically_time_parameterised"
            ]
        )
        goals = [
            row["q"]
            for row in read(source.parent.parent / "target_reselection.json")[
                "best_new_candidates"
            ]
        ]
        seeds = [row["route_vertices"] for row in source_paths]
        start = seeds[0][0]
        outputs = out / "historical"
        with np.load(base / "612_round10/j3/goal_bank.npz") as archive:
            additional, count = explore_terminals(
                audit, state, start, goals, archive["q"], np.random.default_rng(seed)
            )
        goals.extend(additional)
        if prior_route is not None:
            previous_path = read(prior_route)
            if previous_path["map_sha256"] != hashlib.sha256(
                state.tobytes()
            ).hexdigest() or previous_path["envelope_sha256"] != sha(m):
                raise ValueError("Additional route used a different map or envelope")
            prior_vertices = previous_path["vertices"]
            ep, ea = goal_errors(scene, np.asarray(prior_vertices[-1:]))
            if (
                ep[0] > scene.goal["task_position_tolerance_m"]
                or ea[0] > scene.goal["task_orientation_tolerance_rad"]
            ):
                raise ValueError(
                    "Additional endpoint is outside the original task tolerance"
                )
            seeds.append(prior_vertices)
            goals.append(prior_vertices[-1])
    outputs.mkdir(parents=True, exist_ok=True)
    gradient = FrozenGradient(scene, state)
    search = TimeSearch(audit, state, seed=seed, gcdf_gradient=gradient)
    tic = time.monotonic()
    try:
        result = search.solve(
            start, goals, seeds=seeds, samples=samples, neighbors=7, smooth_rounds=3
        )
        parts = None
        if result["vertices"] is not None:
            try:
                parts = search.certify(result["vertices"])
            except ValueError as exc:
                result["certificate_refused"] = str(exc)
                if task != "historical":
                    raise
    finally:
        gradient.close()
    result.update(
        source_sha256=sha(source),
        previous_frozen_duration_s=old,
        seed=seed,
        search_wall_s=time.monotonic() - tic,
        envelope_sha256=sha(m),
        checkpoint_sha256=gradient.receipt["checkpoint_sha256"],
    )
    if task == "historical":
        result["original_tolerance_endpoint_samples"] = count
        result["locally_refined_goal_count"] = len(additional)
        result["additional_route_sha256"] = sha(prior_route) if prior_route else None
    key = str(task)
    save_json(outputs / (key + ".json"), result)
    if parts is None:
        return
    if abs(sum(p["prefix_s"] for p in parts) - result["duration_s"]) > 1e-6:
        raise ValueError("Reported route differs from the temporal certificate")
    result.update(
        native_continuous_accepted=len(parts),
        limiting=distribution(speed_attribution(audit, state, result["vertices"])),
    )
    final_preview = WristPreview(scene, state)
    checked = [final_preview.screen(part) for part in parts]
    result["occupied_final_preview"] = dict(
        scope="Exact occupied-volume and wrist tests; ideal fresh handoff state for each segment",
        segments=len(checked),
        passed=sum(r["passed"] for r in checked),
        first_refusal=next((r for r in checked if not r["passed"]), None),
        by_segment=checked,
    )
    admissible = all(r["passed"] for r in checked)
    result["eligible_for_signing"] = admissible
    result["eligible_duration_s"] = result["duration_s"] if admissible else None
    save_json(outputs / (key + ".json"), result)
    tags = (
        scene.map_info["source_windows"]
        if task != "historical"
        else [dict(tag="historical", grid_header_ns=audit.stamp)]
    )
    for anchor in tags:
        record = path_record(
            result["vertices"],
            anchor["grid_header_ns"],
            hashlib.sha256(state.tobytes()).hexdigest(),
            audit.table.sha256,
        )
        record["segments"] = parts
        record["path_id"] = hashlib.sha256(
            canonical({k: v for k, v in record.items() if k != "path_id"}).encode()
        ).hexdigest()
        folder = outputs / ("profiles" if admissible else "refused_candidates")
        folder.mkdir(exist_ok=True)
        save_json(folder / (anchor["tag"] + "_" + key + ".json"), record)
    print(task, old, result["duration_s"], result["stats"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", choices=["16937", "20623", "historical"], required=True)
    p.add_argument("--samples", type=int, default=120)
    p.add_argument("--seed", type=int, default=620014)
    p.add_argument(
        "--prior-route",
        type=Path,
        help="Optional previously timed geometric route for the same historical map",
    )
    args = p.parse_args()
    run(
        args.workspace.resolve(),
        args.output.resolve(),
        args.task,
        args.samples,
        args.seed,
        args.prior_route,
    )
