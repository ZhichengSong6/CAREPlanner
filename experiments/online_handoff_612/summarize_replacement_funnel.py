"""Publish per-window and per-request replacement evidence from finished round-3 trials."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from score_replacement_evidence import write_json


GROUPS = {"f": 1, "m": 3, "c": 3, "v": 3, "s": 3}


def write_table(path, records):
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".writing")
    fields = list(dict.fromkeys(k for row in records for k in row))
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def summarize(root):
    by_window, by_request, by_group = [], [], []
    for group, repeats in GROUPS.items():
        for scene in ("clutter", "empty"):
            expected = [f"c613{group}{scene}{i + 1}" for i in range(repeats)]
            counts, outcomes = Counter(), Counter()
            classes, families, dispositions = Counter(), Counter(), Counter()
            done = []
            for tag in expected:
                path = root / "funnel" / (tag + ".json")
                if not path.exists():
                    by_window.append(
                        dict(group=group, scene=scene, tag=tag, status="pending")
                    )
                    continue
                data = json.loads(path.read_text())
                if data["tag"] != tag:
                    raise ValueError(f"Window identity mismatch in {path}")
                done.append(tag)
                counts.update(data["counts"])
                outcomes.update(data["final_counts"])
                classes.update(data["final_class_counts"])
                families.update(data["final_family_counts"])
                dispositions.update(data["native_dispositions"])
                by_window.append(
                    dict(
                        group=group,
                        scene=scene,
                        tag=tag,
                        status="complete",
                        contract_enabled=data["contract_enabled"],
                        archive_sha256=data["archive_sha256"],
                        **data["counts"],
                        final_counts=json.dumps(data["final_counts"], sort_keys=True),
                        final_class_counts=json.dumps(
                            data["final_class_counts"], sort_keys=True
                        ),
                        final_family_counts=json.dumps(
                            data["final_family_counts"], sort_keys=True
                        ),
                    )
                )
                for r in sorted(
                    data["requests"], key=lambda record: record["request_id"]
                ):
                    geo = r.get("application_geometry") or {}
                    echo = r.get("echo") or {}
                    traversal = r.get("free_traversal") or {}
                    by_request.append(
                        dict(
                            group=group,
                            scene=scene,
                            tag=tag,
                            request_id=r["request_id"],
                            trigger=r.get("trigger"),
                            native_granted=r["native_granted"],
                            native_disposition=r["native_disposition"],
                            native_denial_reason=r.get("native_denial_reason"),
                            mode_epoch=r["mode_epoch"],
                            query_stamp_ns=r["query_stamp_ns"],
                            obligation_id=r["obligation_id"],
                            source_token=r.get("old_token"),
                            created_token=r.get("new_token"),
                            model_return=r["model_return"],
                            return_kind=r.get("return_kind"),
                            contract_error_field=r.get("contract_error_field"),
                            selected_sensor_id=r.get("selected_sensor_id"),
                            joint_candidate_built=r["joint_candidate_built"],
                            legacy_replayed_direction=r.get("replay_joint_candidate"),
                            geometry_passed=r["geometry_passed"],
                            start_margin_m=geo.get("direction_start_margin_m"),
                            target_margin_m=geo.get("direction_target_margin_m"),
                            conservative_minimum_required_m=geo.get(
                                "minimum_conservative_g_required"
                            ),
                            terminal=r["final"],
                            final_class=r["final_class"],
                            deepest_observed_stage=r["deepest_observed_stage"],
                            right_censored=r["right_censored"],
                            live_geometry_checked=r["live_geometry_checked"],
                            generation_final=r["generation_final"],
                            generation_error=r.get("generation_error"),
                            valid_from_ros_ns=r.get("valid_from_ros_ns"),
                            valid_until_ros_ns=r.get("valid_until_ros_ns"),
                            signed_execution_stamps=json.dumps(
                                [c["execution_stamp_ns"] for c in r["commits"]]
                            ),
                            first_tracking_ns=r.get("first_execution_sample_ns"),
                            first_measured_motion_ns=r.get("first_measured_motion_ns"),
                            blocked_hit_capture_ns=echo.get("source_stamp_ns"),
                            blocked_hit_sensor=echo.get("sensor"),
                            free_traversal_capture_ns=traversal.get("source_stamp_ns"),
                            free_traversal_sensor=traversal.get("sensor"),
                            hit_packets=r.get("blocker_hit_packets", 0),
                            free_traversal_packets=r.get(
                                "blocker_free_traversal_packets", 0
                            ),
                        )
                    )
            conversions = {}
            for key, numerator, denominator in (
                ("geometry_from_joints", "geometry_passed", "joint_candidate_built"),
                ("commit_from_geometry", "committed", "geometry_passed"),
                ("endpoint_echo_from_commit", "blocked_region_echo", "committed"),
                (
                    "verified_measured_ray_from_commit",
                    "blocked_region_measured_ray",
                    "committed",
                ),
            ):
                n, d = (
                    (counts[numerator], counts[denominator]) if done else (None, None)
                )
                conversions[key] = dict(
                    numerator=n, denominator=d, fraction=n / d if d else None
                )
            by_group.append(
                dict(
                    group=group,
                    scene=scene,
                    complete=len(done) == len(expected),
                    present=done,
                    pending=[tag for tag in expected if tag not in done],
                    counts=dict(counts),
                    final_counts=dict(outcomes),
                    final_class_counts=dict(classes),
                    final_family_counts=dict(families),
                    native_dispositions=dict(dispositions),
                    conversion=conversions,
                )
            )
    output = root / "c2"
    write_table(output / "c2_new_windows.csv", by_window)
    write_table(output / "c2_new_requests.csv", by_request)
    write_json(output / "c2_new_groups.json", dict(groups=by_group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round_dir", type=Path)
    summarize(parser.parse_args().round_dir)
