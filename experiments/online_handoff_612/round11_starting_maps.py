"""Compare the real Nov-10 and modern cold-start maps against measured case014 refusals."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml

from audit_mount_envelope import open_bag, replay
from compute_fixed_mount_mask import RobotGeometry, distance, write_json
from round11_flange_audit import digest
from score_hard_floor import (
    HARD_FLOOR_M, POINT_GRID, episodes, nearest_unknown, physical_streams,
    states_from_point_grid,
)


def startup_maps(archive, arm_ns):
    """Pick the latest native point cloud at/before arm and the first after arm."""
    previous = following = None
    with ZipFile(archive) as z, open_bag(
        z.read("run/geometry_observations.bag")
    ) as bag:
        for _, msg, _ in bag.read_messages(topics=[POINT_GRID]):
            key = (msg.header.stamp.to_nsec(), msg.header.seq)
            if key[0] <= arm_ns and (previous is None or key > previous[0]):
                previous = (key, msg)
            elif key[0] > arm_ns and (following is None or key < following[0]):
                following = (key, msg)
        if previous is None or following is None:
            raise ValueError("No bracketing native point grids at task start")
        # The publisher writes residualConfidence before taking its maximum
        # with bootstrap_confidence. Both layers use the same native occupancy.
        return [
            (
                key,
                states_from_point_grid(cloud),
                states_from_point_grid(cloud, confidence_field="residual_confidence"),
            )
            for key, cloud in (previous, following)
        ]


def overlay_prior(residual, prior):
    return np.where((residual == 0) & prior, 1, residual).astype(np.uint8)


def free_evidence(values, residual, prior):
    observed_free = residual == 1
    reconstructed = overlay_prior(residual, prior)
    if not np.array_equal(reconstructed, values):
        raise ValueError("Bootstrap and residual sources do not reconstruct this native grid")
    return dict(
        residual_free_ids=np.flatnonzero(observed_free).tolist(),
        bootstrap_only_free_ids=np.flatnonzero((reconstructed == 1) & ~observed_free).tolist(),
    )


def prior_slack(model, q, radii):
    poses = model.poses(model.geometry_by_link, np.asarray(q))
    lower = np.full(replay.N, np.inf)
    for p in model.primitives:
        pose = poses[p["link"]][0] @ p["origin"]
        d = distance(p, (replay.COORDS - pose[:3, 3]) @ pose[:3, :3])
        lower = np.minimum(lower, d - radii[p["link"]])
    return lower


def record_source(runtime, cfg, archive, origin, count):
    model = RobotGeometry(
        runtime / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    )
    radii = yaml.safe_load(cfg.read_bytes())["current_body_prior"][
        "link_inflation_radius"
    ]
    signed = prior_slack(model, origin["first_measured_q"], radii)
    # Match the actual primitive visitor in gcdf_primitive_anchors.hpp.
    mask = signed <= 1e-12
    if int(mask.sum()) != count:
        raise ValueError(
            "Reconstructed bootstrap count differs from actual native write receipt"
        )
    arm = origin["start_ros_ns"]
    grids = startup_maps(archive, arm)
    return dict(
        archive_sha256=digest(archive),
        source_archive=str(archive),
        arm_ros_ns=arm,
        measured_q=origin["first_measured_q"],
        urdf_sha256=model.sha,
        config_sha256=digest(cfg),
        prior_count=count,
        prior_ids=np.flatnonzero(mask).tolist(),
        near_prior_threshold_ids=np.flatnonzero(np.abs(signed) < 1e-6).tolist(),
        maps=[
            dict(
                stamp_ns=key[0],
                sequence=key[1],
                relative_to_arm_ms=(key[0] - arm) / 1e6,
                free_ids=np.flatnonzero(values == 1).tolist(),
                occupied_ids=np.flatnonzero(values == 2).tolist(),
                free_count=int((values == 1).sum()),
                occupied_count=int((values == 2).sum()),
                **free_evidence(values, residual, mask),
            )
            for key, values, residual in grids
        ],
    )


def historical_motion(workspace, study, data):
    """Evaluate the measured strict-success path with its actual per-frame ray evidence."""
    folder = study / "b/starting_map_comparison"
    source = data["phase_e_nov10"]
    previous = json.loads((study / "b/nov10_actual_map.json").read_bytes())
    with gzip.open(previous["run_receipt"]["path"]) as f:
        native = json.load(f)["result"]
    interval = native["benchmark_window"]
    if not native["strict_success"] or native["archive_sha256"] != source["archive_sha256"]:
        raise ValueError("Wrong historical strict-success trajectory")
    geometry = RobotGeometry(
        workspace / ".runtime_tmp/c621_sources/phase_e/src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    )
    mask = json.loads((study / "b/phase_e_fixed_mount_voxels.json").read_bytes())
    if mask["urdf_sha256"] != geometry.sha or len(mask["voxels"]) != 22:
        raise ValueError("Unexpected historical fixed-mount geometry")
    links = sorted(set(geometry.geometry_by_link) - geometry.fixed_links)
    lo, hi = interval["start_ros_ns"], interval["end_ros_ns"]
    with ZipFile(source["source_archive"]) as z:
        times, q, _, actual, actual_at, stamps, seqs = physical_streams(z, geometry.joints, lo, hi, POINT_GRID)
        rt, rq, _, residual, at, rs, rseq = physical_streams(
            z, geometry.joints, lo, hi, POINT_GRID, point_confidence_field="residual_confidence")
    if any(not np.array_equal(a, b) for a, b in ((times, rt), (q, rq), (stamps, rs), (seqs, rseq))):
        raise ValueError("Evidence layers disagree on pose or physical map identity")
    prior = {}
    for name, record in data.items():
        selected = np.zeros(residual.shape[1], dtype=bool)
        selected[record["prior_ids"]] = True
        prior[name] = selected
    restored = overlay_prior(residual, prior["phase_e_nov10"])
    for actual_i, residual_i in set(zip(actual_at, at)):
        if not np.array_equal(actual[actual_i], restored[residual_i]):
            raise ValueError("A measured historical grid is not fully explained by the two evidence layers")
    common = overlay_prior(residual, prior["modern_B2_first"])
    traces = {}
    result = dict(archive_sha256=source["archive_sha256"], urdf_sha256=geometry.sha,
                  mask_sha256=digest(study / "b/phase_e_fixed_mount_voxels.json"),
                  moving_links=links, hard_floor_mm=1000 * HARD_FLOOR_M,
                  historical_strict_success=True, arm_ros_ns=lo, end_ros_ns=hi,
                  measured_frames=len(times), max_joint_gap_ms=float(np.diff(times).max()/1e6),
                  max_preceding_map_age_ms=float((times-stamps).max()/1e6),
                  scope="Measured historical path and sensor history held fixed. The comparison evaluates the 5 mm centre floor only.")
    for name, grids, ix in (("released_1227", actual, actual_at), ("same_sensor_history_291", common, at)):
        distance_m, cells = nearest_unknown(geometry, links, q, grids, ix)
        owner = distance_m.argmin(axis=1)
        rows = np.arange(len(q))
        closest = cells[rows, owner]
        minimum = distance_m[rows, owner]
        below = minimum < HARD_FLOOR_M
        worst = int(minimum.argmin())
        result[name] = dict(d_min_mm=float(minimum[worst]*1000),
                            frames_below_h=int(below.sum()), episodes=episodes(below),
                            first_below_h_sim_s=(int(times[below][0])-lo)/1e9 if below.any() else None,
                            worst_link=links[owner[worst]], worst_cell=closest[worst].tolist(),
                            worst_time_sim_s=(int(times[worst])-lo)/1e9)
        traces[name] = (minimum, owner, closest)
    with (folder / "historical_motion_floor.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["state_ros_ns","elapsed_sim_s","map_ros_ns","map_seq","prior",
                         "minimum_distance_mm","link","cell_x","cell_y","cell_z"])
        for frame, stamp in enumerate(times):
            for name, (minimum, owner, closest) in traces.items():
                writer.writerow([stamp, (stamp-lo)/1e9, stamps[frame], seqs[frame], name,
                                 minimum[frame]*1000, links[owner[frame]], *closest[frame]])
    write_json(folder / "historical_motion_floor.json", result)
    return result


def summarize(workspace, study):
    b = study / "b"
    target = b / "starting_map_comparison"
    target.mkdir(parents=True, exist_ok=True)
    old = json.loads((b / "nov10_actual_map.json").read_bytes())
    modern_tag = "c621b2014e1retry1"
    modern = workspace / ".runtime_tmp" / modern_tag / "baseline"
    rt = modern / "fixed/runtime"
    actual = json.loads((modern / "runs" / (modern_tag + ".json")).read_bytes())[
        "result"
    ]
    task_clock = json.loads(
        (b / "timing" / modern_tag / "task_clock.json").read_bytes()
    )
    modern_window = dict(
        actual["benchmark_window"], start_ros_ns=task_clock["arm_clock_ns"]
    )
    old_runtime = workspace / ".runtime_tmp/c621_sources/phase_e"
    old_w = json.loads(gzip.open(old["run_receipt"]["path"]).read())["result"][
        "benchmark_window"
    ]
    specs = [
        (
            "phase_e_nov10",
            old_runtime,
            old_runtime
            / "src/care_confidence_map/config/confidence_map_static_box_ray.yaml",
            Path(old["archive"]),
            old_w,
            old["initial_known_refresh_cells"],
            old["archive_sha256"],
        ),
        (
            "modern_B2_first",
            rt,
            workspace
            / "outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml",
            next(rt.glob("*live_" + modern_tag + ".zip")),
            modern_window,
            291,
            actual["archive_sha256"],
        ),
    ]
    data = {}
    for name, runtime, cfg, archive, window, n, signature in specs:
        path = target / (name + ".json")
        cached = json.loads(path.read_bytes()) if path.exists() else {}
        if (cached.get("arm_ros_ns") != window["start_ros_ns"]
                or "residual_free_ids" not in cached["maps"][0]):
            record = record_source(runtime, cfg, archive, window, n)
            if signature != record["archive_sha256"]:
                raise ValueError("Wrong archived source")
            write_json(path, record)
        rec = json.loads(path.read_bytes())
        if rec["archive_sha256"] != signature or rec["config_sha256"] != digest(cfg):
            raise ValueError("Stale startup comparison cache")
        data[name] = rec
    with np.load(
        b / "metrics" / modern_tag / (modern_tag + "_physical.npz")
    ) as measured:
        stamp = int(measured["map_stamp_ns"][0])
        if (
            stamp < data["modern_B2_first"]["arm_ros_ns"]
            and stamp != data["modern_B2_first"]["maps"][0]["stamp_ns"]
        ):
            raise ValueError(
                "First measured joint sample contradicts the latest map at the armed boundary"
            )
    sources = {
        s: {
            k: set(v)
            for k, v in (
                ("prior", r["prior_ids"]),
                ("border", r["near_prior_threshold_ids"]),
                ("free_at_arm", r["maps"][0]["free_ids"]),
                ("occupied_at_arm", r["maps"][0]["occupied_ids"]),
                ("free_after_arm", r["maps"][1]["free_ids"]),
                ("residual_free_at_arm", r["maps"][0]["residual_free_ids"]),
                ("residual_free_after_arm", r["maps"][1]["residual_free_ids"]),
                ("bootstrap_only_at_arm", r["maps"][0]["bootstrap_only_free_ids"]),
                ("bootstrap_only_after_arm", r["maps"][1]["bootstrap_only_free_ids"]),
            )
        }
        for s, r in data.items()
    }
    rows = []
    for path in sorted((b / "metrics").glob("*/*_review_cells.csv")):
        tag = path.parent.name
        score = path.parent / "metrics.json"
        if not score.exists():
            continue
        reg = json.loads(score.read_bytes())["registered"]
        if (reg["case"], reg["kind"], reg["known_ground"]) != ("014", "main", False):
            continue
        with path.open() as f:
            for entry in csv.DictReader(f):
                if entry["map_state"] != "UNKNOWN":
                    continue
                xyz = tuple(int(entry["cell_" + axis]) for axis in "xyz")
                cid = int(np.ravel_multi_index(xyz, replay.SHAPE))
                row = dict(
                    group=reg["group"],
                    tag=tag,
                    raw=entry["raw_stamp_ns"],
                    audit=entry["audited_stamp_ns"],
                    cell=cid,
                    z_m=entry["z_m"],
                )
                for name, ss in sources.items():
                    row.update(
                        {name + "_" + key: cid in ids for key, ids in ss.items()}
                    )
                rows.append(row)
    if rows:
        with (target / "contemporary_veto_cells.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    result = dict(
        measurement="Two actual case014 initial maps at their respective task starts; reconstructed bootstrap uses measured q0 and is cross-checked against native updated_cells. Full native grids include returns acquired before arm. Historical eligibility alone cannot establish a trajectory would pass all later safety checks.",
        examples={
            k: dict(
                prior=v["prior_count"],
                snapshots=[
                    dict(stamp_ns=s["stamp_ns"], relative_to_arm_ms=s["relative_to_arm_ms"],
                         free_count=s["free_count"], occupied_count=s["occupied_count"],
                         residual_free_count=len(s["residual_free_ids"]),
                         bootstrap_only_free_count=len(s["bootstrap_only_free_ids"]))
                    for s in v["maps"]
                ],
            )
            for k, v in data.items()
        },
        modern_prior_outside_old_prior=len(
            sources["modern_B2_first"]["prior"] - sources["phase_e_nov10"]["prior"]
        ),
        old_prior_outside_modern_prior=len(
            sources["phase_e_nov10"]["prior"] - sources["modern_B2_first"]["prior"]
        ),
        groups={},
    )
    # A one-frame counterfactual with the actual historical ToF layer held fixed.
    # It neither predicts subsequent observations nor certifies a trajectory.
    prior = sources["modern_B2_first"]["prior"]
    result["historical_snapshots_with_modern_prior_only_substitution"] = [
        dict(stamp_ns=s["stamp_ns"], free_count=len(
            (set(s["residual_free_ids"]) | prior) - set(s["occupied_ids"])
        )) for s in data["phase_e_nov10"]["maps"]
    ]
    for group in sorted({r["group"] for r in rows}):
        group_rows = [r for r in rows if r["group"] == group]
        result["groups"][group] = dict(
            windows=len({r["tag"] for r in group_rows}),
            native_witnesses=len(group_rows),
            unique_cells=len({r["cell"] for r in group_rows}),
            membership={
                name + "_" + key: dict(
                    witnesses=sum(r[name + "_" + key] for r in group_rows),
                    unique_cells=len(
                        {r["cell"] for r in group_rows if r[name + "_" + key]}
                    ),
                )
                for name, ss in sources.items()
                for key in ss
            },
        )
    result["historical_measured_motion"] = historical_motion(workspace, study, data)
    write_json(target / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.workspace, args.study)["examples"]))
