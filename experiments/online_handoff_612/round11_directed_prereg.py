"""Register a D comparison using original model, task, clock and full ray evidence."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from certified_handoff_groups import grouped_parts, matches_registered_motion
from i5_ray_chords import intersect_segments
from audit_mount_envelope import replay


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def observed_latency(folder):
    complete, receipts, denied, start_delays = [], [], [], []
    for p in sorted(folder.glob("*_handoffs.json")):
        data = json.loads(p.read_bytes())
        reviews = data["candidate_review_and_profiles"]["reviews"]
        for s in data["sessions"]:
            if s.get("actual_first_command_ns") is None:
                continue
            # Translate the first physical owner's elapsed time to its exact signed identity.
            owner = s["actual_first_command_ns"] - round(
                s["first_signed_to_motion_ms"] * 1.0e6
            )
            row = next(x for x in reviews if int(x["execution_stamp_ns"]) == owner)
            complete.append((s["actual_first_command_ns"] - row["raw_ns"]) * 1.0e-9)
            start_delays.append(s["first_signed_to_motion_ms"] * 1.0e-3)
        for row in reviews:
            if row["segment"] > 0:
                elapsed = (row["received_ros_ns"] - row["raw_ns"]) * 1.0e-9
                receipts.append(elapsed)
                if int(row["execution_stamp_ns"]) == 0:
                    denied.append(elapsed)
    p99 = max(np.quantile(complete, 0.99), np.quantile(receipts, 0.99))
    return dict(
        source="J1 case014 q1, original ROS clocks",
        first_motion_s=complete,
        successor_request_to_verdict_s=receipts,
        rejected_successors_s=denied,
        completed_successor_motion_samples=len(receipts) - len(denied),
        p99_sim_s=float(p99),
        min_prefix_s=float(1.5 * p99),
        signed_to_first_applied_s=start_delays,
        # Round the longest physical start latency up to a 20-ms reference knot interval.
        overlap_sim_s=float(np.ceil(max(start_delays) / 0.02) * 0.02),
    )


def predicted_chords(ledger, flat):
    earliest, best = None, None
    count = 0
    all_lengths = []
    with gzip.open(ledger) as stream:
        for data in stream:
            event = json.loads(data)
            for head in event["target_rows"]:
                for ray in head["native_writing_pixels"]:
                    if not ray["free"]:
                        continue
                    start, end = (
                        np.array(ray["adapted_start_m"]),
                        np.array(ray["adapted_end_m"]),
                    )
                    # The adapter already clipped the blind zone and self-return.
                    # The map then reserves its additional endpoint guard on obstacle returns.
                    free_end = np.linalg.norm(end - start) - (
                        0.025 if ray["physical_hit"] == 1 else 0.0
                    )
                    length = float(
                        intersect_segments(
                            [start], [end], replay.COORDS[flat], valid_end=[free_end]
                        )[2][0]
                    )
                    all_lengths.append(length)
                    if length < 0.025:
                        continue
                    count += 1
                    evidence = dict(
                        fused_s=event["fused_s"],
                        head=head["head"],
                        source_ns=head["source_stamp_ns"],
                        input_sha256=event["source_clock_input_sha256"],
                        pixel=ray["pixel_uv"],
                        surface=ray["surface"],
                        chord_m=length,
                        native_sample_m=ray["first_target_sample_m"],
                    )
                    if earliest is None:
                        earliest = evidence
                    if best is None or best["chord_m"] < length:
                        best = evidence
    return dict(
        source_sha256=checksum(ledger),
        native_free_writing_rays=len(all_lengths),
        native_chord_mm=[
            float(x) for x in 1000 * np.percentile(all_lengths, [0, 50, 100])
        ]
        if all_lengths
        else [],
        eligible_predicted_writing_rays=count,
        first_eligible_ray=earliest,
        longest_eligible_ray=best,
    )


def run(study):
    old = study / "612_round9/i4/directed_predictions"
    timing = observed_latency(study / "612_round10/j1/i3c")
    results = []
    for p in sorted(old.glob("*16937.json")):
        entry = json.loads(p.read_bytes())
        recorded = entry["source_curve"]
        paths = sorted((study / "612_round9/i2").rglob(recorded["file"]))
        source = next((f for f in paths if checksum(f) == recorded["sha256"]), None)
        if source is None:
            raise ValueError("Missing original certified curve " + recorded["file"])
        profile = json.loads(source.read_bytes())
        parts = grouped_parts(
            profile["segments"],
            profile["vertices"],
            timing["min_prefix_s"],
            50,
            overlap_s=timing["overlap_sim_s"],
        )
        ledger = p.with_suffix(".packets.jsonl.gz")
        if checksum(ledger) != entry["packet_ledger_sha256"]:
            raise ValueError("Predicted source packets changed")
        chords = predicted_chords(ledger, 16937)
        if not matches_registered_motion(profile, dict(profile, segments=parts)):
            raise ValueError("Cannot reproduce original q1 reference")
        results.append(
            dict(
                source_window=entry["tag"],
                source_profile_sha256=checksum(source),
                source_profile=str(source),
                old_segments=len(profile["segments"]),
                new_segments=len(parts),
                prefixes_s=[x["prefix_s"] for x in parts],
                max_full_review_knots=max(len(x["points"]) for x in parts),
                total_motion_s=sum(x["advance_s"] for x in parts),
                retained_overlap_s=[x["prefix_s"] - x["advance_s"] for x in parts[:-1]],
                original_prediction_s=entry["first_target_writes"]["native25"][
                    "first_predicted_fused_s"
                ],
                active_knots_identical=True,
                **chords,
            )
        )
    return dict(timing=timing, target_flat=16937, results=results)


def native_replay(directory, runtime, spec):
    from certified_speed_profile import NativeReferenceAudit
    from certified_path_runtime import message
    from certified_path_contract import canonical, verify_segment, trajectory_digest
    import os

    model = runtime / "brake_start_envelope.json"
    collision = runtime / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    library = runtime / "libcare_certified_reference.so"
    os.environ.update(
        CARE_UNIFIED_MARGIN="true",
        CARE_PHASE_ENVELOPE="false",
        CARE_SPEED_CAP_FROM_ENVELOPE="true",
        CARE_UNKNOWN_HARD_FLOOR_M="0.005",
        CARE_UNIFIED_COLLISION_URDF=str(collision),
        CARE_TRACKING_ENVELOPE_FILE=str(runtime / "tracking_envelope.json"),
        CARE_CERTIFIED_REFERENCE_LIBRARY=str(library),
        CARE_BRAKE_START_ENVELOPE_FILE=str(model),
    )
    audit = NativeReferenceAudit(collision, checksum(model))
    with np.load(
        directory.parent.parent / "612_round8/h4/source_height_clutter.npz"
    ) as data:
        grid = np.ascontiguousarray(data["map"], np.uint8).ravel()
    target = directory / "registered"
    target.mkdir(exist_ok=True)
    results = []
    for r in spec["results"]:
        ref = json.loads(Path(r["source_profile"]).read_bytes())
        if ref["map_sha256"] != hashlib.sha256(grid.tobytes()).hexdigest():
            raise ValueError("Different initial grid")
        audit.set_grid(
            grid,
            np.array([38, 38, 23], np.int32),
            np.array([-0.95, -0.95, 0.0]),
            0.05,
            ref["map_ns"],
        )
        parts = grouped_parts(
            ref["segments"],
            ref["vertices"],
            spec["timing"]["min_prefix_s"],
            50,
            overlap_s=spec["timing"]["overlap_sim_s"],
        )
        record = dict(ref, segments=parts)
        record["path_id"] = hashlib.sha256(
            canonical({k: v for k, v in record.items() if k != "path_id"}).encode()
        ).hexdigest()
        file = target / (r["source_window"] + "_16937.json")
        file.write_text(json.dumps(record) + "\n")
        errors = []
        for part in parts:
            msg = message(part["points"], ref["map_ns"])
            descriptor = dict(
                path_id=record["path_id"],
                edge=part["edge"],
                prefix_s=part["prefix_s"],
                brake_end_s=part["brake_end_s"],
                curve_sha256=trajectory_digest(msg),
            )
            errors.append(verify_segment(record, descriptor, msg))
            audit.check_trajectory(msg)
        results.append(
            dict(
                source_window=r["source_window"],
                map_ns=ref["map_ns"],
                map_sha256=ref["map_sha256"],
                native_lib_sha256=checksum(library),
                envelope_sha256=checksum(model),
                collision_sha256=checksum(collision),
                source_profile=r["source_profile_sha256"],
                grouped_profile_sha256=checksum(file),
                active_motion_identity=matches_registered_motion(ref, record),
                issued_reference_max_edge_error_rad=max(errors),
                native_g2_and_speedcap_valid_segments=len(parts),
                full_segment_knots=sum(len(p["points"]) for p in parts),
            )
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native-runtime", type=Path)
    args = parser.parse_args()
    report = run(args.study)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.native_runtime:
        result = native_replay(args.output.parent, args.native_runtime, report)
        (args.output.parent / "native_replay.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
