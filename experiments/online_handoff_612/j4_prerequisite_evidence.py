"""Bind actual camera clocks, geometry, and packet-level witnesses to each prerequisite result."""

import csv
import gzip
import json
from pathlib import Path
import numpy as np
from h4_scene import replay
from calibrate_tracking_envelope import save_json, sha
from i4_replay_profile import Curve, writing_rows
from oracle_exploration import read


def sample_interior(cell, rows):
    centre = replay.COORDS[cell]
    margins = [
        float(
            np.min(
                0.5 * replay.RES
                - np.abs(np.asarray(r["first_target_sample_m"]) - centre)
            )
        )
        for r in rows
    ]
    return dict(
        native_writing_pixels=len(rows),
        surfaces=sorted({r["surface"] for r in rows}),
        lattice_steps=sorted(
            {
                int(
                    round(
                        float(
                            np.linalg.norm(
                                np.asarray(r["first_target_sample_m"])
                                - r["adapted_start_m"]
                            )
                            / 0.025
                        )
                    )
                )
                for r in rows
            }
        ),
        best_first_sample_distance_to_cell_face_m=max(margins, default=None),
    )


def shared_receipts(scene, folder):
    """Keep separate schedules separate even when a different path reaches another prerequisite sooner."""
    targets = (14408, 14409)
    records = []
    options = {}
    for fn in sorted(
        list(folder.glob("shared_*/result.json"))
        + list(folder.glob("shared_updates/*/result.json"))
        + list(folder.glob("pixel_gap_*/*/result.json"))
    ):
        raw = read(fn)
        b = raw.get("best") or {}
        if b and (b.get("effects") or b.get("evidence")):
            actions = [
                (fn.parent / "curve.json.gz", 0, b.get("effects") or b["evidence"])
            ]
        else:
            actions = [
                (fn.parent / item["curve"], item["start_s"], item["packet_receipts"])
                for item in raw.get("steps", [])
            ]
        if not actions:
            continue
        first = {}
        label = str(fn.parent.relative_to(folder))
        for f, start, packet in actions:
            for event in packet["fused_packets_with_state_changes"]:
                for cell in targets:
                    if cell in event["free"] and cell not in first:
                        first[cell] = (event, f, start)
        if not first:
            continue
        actual_end = actions[-1][2]["all_heads_fused_s"]
        row = dict(
            folder=label,
            actions=len(actions),
            result_sha256=sha(fn),
            duration_to_last_fusion_s=actual_end,
            all_exposure_clocks_in_original_epoch=all(
                z[2]["clock_cycles"] == [0] for z in actions
            ),
            exposure_clock_span_s=scene.clock.duration,
            first_fused_by_cell={k: e[0]["fused_s"] for k, e in first.items()},
        )
        records.append(row)
        for cell, (event, f, start) in first.items():
            if cell not in options or event["fused_s"] < options[cell][0]["fused_s"]:
                options[cell] = (event, row, f, start)
    best = {}
    for cell, (event, row, f, start) in options.items():
        with gzip.open(f, "rt") as src:
            curve = Curve(json.load(src))
        q = curve.sample([event["physical_s"] - start])[0][0]
        body, head = scene.optics.frames(q[None])
        hits = [
            k
            for k in writing_rows(scene, body[0], head[0, event["head"]], cell)
            if k["free"]
        ]
        if not hits:
            raise ValueError(
                "Merged map changed without a native free sample in the claimed source"
            )
        via = next(
            i
            for i in scene.tick["head_source_identities"]
            if i["head"] == event["head"]
            and i["physical_stamp_ns"] == event["physical_stamp_ns"]
            and i["input_sha256"] == event["source_sha256"]
        )
        expected = (
            event["fused_stamp_ns"] - scene.tick["map_origin_ros_ns"]
        ) * 1.0e-9 + event["source_clock_cycle"] * scene.clock.duration
        if (
            abs(expected - event["fused_s"]) > 1.0e-8
            or via["fused_stamp_ns"] != event["fused_stamp_ns"]
        ):
            raise ValueError(
                "Receipt mismatch between phase, archived physical shot and ROS fusion"
            )
        best[cell] = dict(
            trajectory=row["folder"],
            q=q.tolist(),
            first_fused_s=event["fused_s"],
            first_exposed_s=event["physical_s"],
            source_clock_cycle=event["source_clock_cycle"],
            within_original_clock=event["source_clock_cycle"] == 0,
            all_actions_within_original_clock=row[
                "all_exposure_clocks_in_original_epoch"
            ],
            motion_and_all_heads_end_s=row["duration_to_last_fusion_s"],
            curve_sha256=sha(f),
            source=via,
            native_writing_rows=hits,
            first_exposure_geometry=sample_interior(cell, hits),
        )
    pair = [
        r for r in records if all(cell in r["first_fused_by_cell"] for cell in targets)
    ]
    return dict(
        schedules=records,
        best_separate_schedules_by_cell=best,
        earliest_both_on_one_schedule=min(
            pair, key=lambda r: max(r["first_fused_by_cell"].values())
        )
        if pair
        else None,
        original_epoch_s=scene.clock.duration,
        source_archive_sha256=scene.tick["archive_sha256"],
        original_clock_sha256=sha(scene.clock_path),
    )


def materialize(study, scene):
    parent = study / "j4/baseline"
    digital = read(parent / "closure/result.json")
    cover = shared_receipts(scene, parent)
    dst = study / "j4"
    save_json(dst / "shared_observation_receipts.json", cover)
    groups = digital["variants"]
    original = groups["physical_q0_map"]
    relaxed = groups["relaxed_union_of_verified_transits"]
    observed = cover["best_separate_schedules_by_cell"]
    ids = original["originally_shared_unknown"]
    with (dst / "prerequisite_closure.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "flat",
                "shared_by_all_writers",
                "native_optical_observers_without_known_collision",
                "ready_in_optimistic_q0_views",
                "ready_with_source_trajectories_union",
                "missing_after_q0_closure_at_easiest_view",
                "missing_after_transit_closure_at_easiest_view",
                "earliest_causal_fusion_s",
                "original_clock_cycle",
                "source_head",
                "source_packet_sha256",
            ]
        )
        for key in sorted(original["per_cell"], key=int):
            o = original["per_cell"][key]
            u = relaxed["per_cell"][key]
            cell = int(key)
            a = observed.get(cell, {})
            w.writerow(
                [
                    cell,
                    cell in ids,
                    o["optically_and_physically_valid_held_providers"],
                    o["optimistically_applicable_providers"],
                    u["optimistically_applicable_providers"],
                    "|".join(
                        map(
                            str,
                            o["best_blocked_or_relaxed_producers"][0]["still_required"],
                        )
                    )
                    if o["best_blocked_or_relaxed_producers"]
                    else None,
                    "|".join(
                        map(
                            str,
                            u["best_blocked_or_relaxed_producers"][0]["still_required"],
                        )
                    )
                    if u["best_blocked_or_relaxed_producers"]
                    else None,
                    a.get("first_fused_s"),
                    a.get("source_clock_cycle"),
                    a.get("source", {}).get("head"),
                    a.get("source", {}).get("input_sha256"),
                ]
            )
    cuts = {}
    for fn in sorted(parent.glob("yaw_barrier_*.json")):
        row = read(fn)
        cuts[fn.stem[12:]] = dict(
            poses_rad=row["pose_yaws_rad"],
            full_sections=row["barriers_between_all_retained_writers_and_start"],
            separated_by_q1_rad=[
                r["q1_barrier_rad"]
                for r in row["tested_yaws"]
                if r["proved_full_joint2"]
            ],
            sha256=sha(fn),
        )
    extended_path = parent / "extended_recording/result.json"
    extended = None
    if extended_path.exists():
        er = read(extended_path)
        candidate = [
            (p["first_fused_s"], int(k), row, p)
            for row in er["schedules"]
            for k, p in row["first_writes"].items()
            if row["all_physical_frames_within_the_same_recorded_bag"]
        ]
        earliest = {}
        for t, k, row, p in sorted(candidate, key=lambda a: a[0]):
            earliest.setdefault(
                str(k),
                dict(
                    folder=row["folder"],
                    first_fused_s=t,
                    full_eight_head_end_s=row["eight_heads_fused_s"],
                    physical_source_head=p["head"],
                    source_packet_sha256=p["source_sha256"],
                    native_writing_pixel_count=len(p["native_pixels"]),
                    within_benchmark=p["during_original_benchmark_window"],
                ),
            )
        extended = dict(
            relative_result=str(extended_path.relative_to(study / "j4")),
            result_sha256=sha(extended_path),
            original_clock_range_s=er["benchmark_duration_s"],
            same_bag_end_s=er["recording_duration_s"],
            original_fused_packets=er["original_packets"],
            all_authenticated_fused_packets=er["extended_packets"],
            best_by_cell=earliest,
        )
    yaw_file = parent / "closure/yaw_reachable.json"
    yaw_reach = None
    if yaw_file.exists():
        dy = read(yaw_file)
        if dy["unrestricted_result_sha256"] != sha(parent / "closure/result.json"):
            raise ValueError(
                "Recompute the continuous-yaw reachability restriction on the new closure"
            )
        yaw_reach = dict(
            file=str(yaw_file.relative_to(study / "j4")),
            sha256=sha(yaw_file),
            variants={
                k: {
                    t: r[t]
                    for t in (
                        "bounding_yaw_interval_rad",
                        "physical_poses_within_yaw_interval",
                        "applicable_after_filter",
                        "possible_free_cells",
                        "unproducible_shared",
                        "potential_shared",
                    )
                }
                for k, r in dy["variants"].items()
            },
        )
    partial = []
    for f in sorted((parent / "partial_prechecks").glob("*.json")):
        rec = read(f)
        if rec["source_trajectory_sha256"] != sha(
            parent / rec["folder"] / "curve.json.gz"
        ):
            raise ValueError("Partial trajectory changed after occupied precheck")
        partial.append(
            dict(
                folder=rec["folder"],
                receipt=str(f.relative_to(study / "j4")),
                sha256=sha(f),
                segments=rec["segments"],
                passed_occupied_wrist_and_volume=rec["passed_swept_wrist_and_volume"],
                original_map_minimum_learned=rec["initial_all_occupied_learned"][
                    "learned_score"
                ],
                final_union_minimum_learned=rec[
                    "all_later_occupied_joint_upper_exposure"
                ]["learned_score"],
                threshold=rec["all_occupied_learned_threshold"],
            )
        )
    return dict(
        same_bag_recording=extended,
        partial_native_prechecks=partial,
        geometrically_restricted_observers=yaw_reach,
        total_distinct_held_poses=digital["total_unique_eligible_poses"],
        shared_prerequisites=ids,
        originally_optically_admissible_20623=digital["initial_physical_writers"],
        closures={
            k: {
                w: row[w]
                for w in (
                    "start_FREE",
                    "end_FREE",
                    "applicable",
                    "layers",
                    "shared_still_unproducible",
                    "fewest_remaining_at_any_retained_20623_writer",
                )
            }
            for k, row in groups.items()
        },
        original_closure_sha256=sha(parent / "closure/result.json"),
        continuous_link2_sections=cuts,
        independent_best_by_cell={
            c: {
                k: v
                for k, v in rec.items()
                if k not in ("native_writing_rows", "q", "source")
            }
            for c, rec in observed.items()
        },
        best_both_schedule=cover["earliest_both_on_one_schedule"],
        source_evidence_sha256=sha(dst / "shared_observation_receipts.json"),
        provenance="Every predicted free write has a matching source-clock identity, geometry and pixel. A positive cycle index reuses the original hardware phase beyond its last recorded time.",
    )


if __name__ == "__main__":
    import argparse
    from h4_scene import Scene
    from oracle_exploration import STUDY

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    a = p.parse_args()
    scene = Scene(a.workspace, "baseline")
    scene.load_source_clock("c617g2empty1retry1")
    print(materialize(a.workspace / STUDY / "612_round10", scene))
