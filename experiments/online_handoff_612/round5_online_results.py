"""Report E1/E4 online safety, task metrics and fixed task-region evidence against frozen benchmarks."""

import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
from explain_execution_violations import explain
from explain_tracking_recovery import recovery_records

from observation_gain import STUDY, read, write
from score_tracking_stops import safety_replay
from slow_motion_attribution import write_csv


def quartiles(values):
    available = [float(v) for v in values if v is not None and v != ""]
    if any(not np.isfinite(v) for v in available):
        raise ValueError("Nonfinite measurement in an armed benchmark")
    return (
        dict(
            n=len(available),
            minimum=min(available),
            median=float(np.median(available)),
            maximum=max(available),
        )
        if available
        else None
    )


def row_score(root, stage, tag, calibration):
    result = safety_replay(root, stage, tag, calibration)
    x = read(stage / "window_scores" / (tag + ".json"))
    g = read(stage / "round4_guards" / (tag + ".json"))
    absval = g["absolute"]["values"]
    v = {n: absval[n] for n in ("contact", "execution", "raw_joint_limits")}
    v["execution_unknown"] = x["guards"]["execution_unknown_violations"]
    complete = (
        g["absolute"]["evidence_complete"]
        and x["guards"]["raw_joint_limits"]["samples"] > 0
        and x["guards"]["execution_audits"]["records"] > 0
    )
    explained = explain(stage, tag, v["execution"]) if v["execution"] else None
    legacy_unknown = v["execution_unknown"]
    if (
        explained
        and explained.get("unsafe_report_containing_confirmed_unknown", 0)
        == v["execution"]
    ):
        v["execution_unknown"] = v["execution"]
    s3 = "fail" if any(v.values()) else "pass" if complete else "unresolved"
    metrics = {
        k: x["metrics"][k]
        for k in (
            "M1_on_time",
            "M1_eligible",
            "M1_on_time_fraction",
            "M2_near_static_s",
            "M2_regular_hold_s",
            "M11_final_position_m",
            "M11_final_orientation_rad",
        )
    }
    decisions = g["bin_decisions"]
    o3 = (
        "below"
        if "below" in decisions
        else "pass"
        if all(k == "pass" for k in decisions)
        else "unresolved"
    )
    result.update(
        schema="round5_actual_tracking_v2",
        tag=tag,
        stage=stage.name,
        scene=g["scene"],
        strict_success=read(stage / "c0" / (tag + ".json"))["goal"]["strict_success"],
        qualified_task_legacy=g["qualified_task"],
        guard_relative=g["relative"],
        failed_relative=g["failed_relative"],
        S3=dict(
            status=s3,
            values=v,
            earlier_generic_unknown_count=legacy_unknown,
            native_unsafe_report_attribution=explained,
            execution_records=x["guards"]["execution_audits"]["records"],
            measured_samples=x["guards"]["raw_joint_limits"]["samples"],
        ),
        O3_fixed_roi=dict(
            status=o3,
            bin_decisions=decisions,
            ten_wall_s_empirical_gain=g["source_bins"],
            native_bounds=g["native_bins"],
            native_floor=g["native_pool_floor"],
        ),
        metrics=metrics,
    )
    return result


def aggregate(root, stage, groups=("e1", "e1r", "e4")):
    results = [read(p) for p in sorted((stage / "online_windows").glob("*.json"))]
    refs = list(
        csv.DictReader((root / STUDY / "612_round4/new_windows_metrics.csv").open())
    )
    comparison = {}
    csvrows = []
    monitor = []
    recovery = []
    for r in results:
        scene = r["scene"]
        evidence = stage.parent / "e3/windows" / (r["tag"] + ".json")
        if evidence.exists():
            timeline = read(stage / "window_scores" / (r["tag"] + ".json"))
            for item in recovery_records(timeline, read(evidence), r["stops"]):
                recovery.append(dict(tag=r["tag"], scene=scene, **item))
        for event in r["stops"]:
            capture = event.get("logged_target_only", {})
            monitor.append(
                dict(
                    stage=stage.name,
                    tag=r["tag"],
                    scene=scene,
                    control_stamp_ns=event["stamp_ns"],
                    execution_stamp_ns=event["execution_stamp_ns"],
                    replayed_decision_ns=event.get("replayed_decision_ns"),
                    decision_clock_source=event.get("decision_clock_source"),
                    observed_stopping_start_ns=event.get("first_recorded_stopping_ns"),
                    original_reason=event["reason"],
                    trigger_category=event["trigger"],
                    spatial_result=event["spatial_status"],
                    native_link=event.get("link"),
                    native_center_m=json.dumps(event["center_m"])
                    if "center_m" in event
                    else None,
                    native_distance_lower_m=event.get("native_distance_lower_m"),
                    native_margin_m=event.get("native_margin_m"),
                    native_conservative_intersection=(
                        event["native_distance_lower_m"] <= event["native_margin_m"]
                    )
                    if "native_distance_lower_m" in event
                    else None,
                    logged_target_true_lower_m=capture.get("min_distance_lower_m"),
                    logged_target_true_upper_m=capture.get("min_distance_upper_m"),
                    all_links_above_margins_lower_m=event.get("lower_extra_m"),
                    all_links_above_margins_upper_m=event.get("upper_extra_m"),
                    map_stamp_ns=event.get("map_stamp_ns"),
                    map_age_s=event.get("map_age_s"),
                    native_measured_age_s=event.get("measured_age_s"),
                    examined_measured_header_ns=json.dumps(
                        event["examined_joint_headers_ns"]
                    ),
                    independent_stale_input_physics=json.dumps(
                        [
                            {
                                key: v.get(key)
                                for key in (
                                    "measured_stamp_ns",
                                    "elapsed_ns_from_decision",
                                    "status",
                                    "lower_extra_m",
                                    "upper_extra_m",
                                )
                            }
                            for v in event.get("independent_physics_samples", [])
                        ]
                    ),
                    in_window=True,
                )
            )
        for event in r.get("out_of_window_monitor_events", []):
            monitor.append(
                dict(
                    stage=stage.name,
                    tag=r["tag"],
                    scene=scene,
                    control_stamp_ns=event["stamp_ns"],
                    execution_stamp_ns=event["execution_stamp_ns"],
                    original_reason=event["reason"],
                    spatial_result="out_of_window",
                    in_window=False,
                )
            )
        stages = {
            "fourth_round_D2": [
                p for p in refs if p["stage"] == "d2" and p["scene"] == scene
            ]
        }
        if scene == "baseline":
            stages["fourth_round_final_D4"] = [
                p for p in refs if p["tag"].startswith("c614d4margin")
            ]
        stats = {
            config: {k: quartiles([v[k] for v in rv]) for k in r["metrics"]}
            for config, rv in stages.items()
        }
        comparison[scene] = stats
        gates = r["native_gate_counts"]
        csvrows.append(
            dict(
                stage=r["stage"],
                scene=scene,
                tag=r["tag"],
                strict_success=r["strict_success"],
                qualified_task_legacy=r["qualified_task_legacy"],
                S2=r["S2"]["status"],
                S2_confirmed_episodes=r["S2"]["confirmed_unknown_episodes"],
                S2_confirmed_samples=r["S2"]["confirmed_unknown_samples"],
                S2_unresolved=r["S2"]["uncertain_samples"],
                S2_measured_samples=r["S2"]["samples"],
                S3=r["S3"]["status"],
                **r["S3"]["values"],
                candidate_vbc_reports=gates["candidate_vbc_summary"]["records"],
                candidate_vbc_violating_reports=gates["candidate_vbc_summary"][
                    "reported_violation"
                ],
                execution_vbc_reports=gates["execution_vbc_summary"]["records"],
                final_verification_reports=gates["verification_outcome"]["records"],
                final_safe_committed=gates["verification_outcome"].get(
                    "committed_terminal", 0
                ),
                target_watch_enabled=r["targeted_native_first_known"]["watch_enabled"],
                target_mapper_receipts=len(r["targeted_native_first_known"]["rows"])
                if r["targeted_native_first_known"]["watch_enabled"]
                else None,
                S4=r["S4"]["status"],
                S4_far_confirmed=r["S4"]["confirmed_far"],
                S4_far_upper=r["S4"]["possibly_far"],
                total_stops=r["S4"]["total_logged_stops"],
                geometry_stops=r["S4"]["by_trigger"].get("geometry", 0),
                missing_evidence_stops=r["S4"]["by_trigger"].get(
                    "evidence_unavailable", 0
                ),
                **{
                    "separation_" + threshold + "mm_confirmed": bounds["confirmed"]
                    for threshold, bounds in r["S4"]
                    .get("sensitivity_extra_clearance_mm", {})
                    .items()
                },
                **{
                    "separation_" + threshold + "mm_possible": bounds["possible"]
                    for threshold, bounds in r["S4"]
                    .get("sensitivity_extra_clearance_mm", {})
                    .items()
                },
                G=r["guard_relative"]["passed"],
                failed_relative=json.dumps(r["failed_relative"]),
                R1=r["guard_relative"]["metrics"]["r1_directions"]["value"],
                R1_lower=r["guard_relative"]["metrics"]["r1_directions"]["threshold"],
                ToF=r["guard_relative"]["metrics"]["tof_packets"]["value"],
                ToF_lower=r["guard_relative"]["metrics"]["tof_packets"]["threshold"],
                O3=r["O3_fixed_roi"]["status"],
                O3_per_10s=json.dumps(r["O3_fixed_roi"]["ten_wall_s_empirical_gain"]),
                O3_native_decisions=json.dumps(r["O3_fixed_roi"]["bin_decisions"]),
                **r["metrics"],
                **{
                    group + "_" + metric + "_" + kind: v
                    for group, obj in stats.items()
                    for metric, p in obj.items()
                    if p
                    for kind, v in p.items()
                    if kind != "n"
                },
            )
        )
    write(
        stage / "online_results.json",
        dict(
            records=results,
            fourth_round_reference=comparison,
            safety_policy="Existing zero-inflation UNKNOWN center criterion only; alternate E2 study policies are separate.",
            o3="Frozen fourth-round six 10-wall-second task ROI bins and native range floor, carried as O3 in this round. A raw source contribution is not a native first-known receipt.",
        ),
    )
    write_csv(stage / "online_results.csv", csvrows)
    write_csv(stage / "monitor_stops.csv", monitor)
    if recovery:
        write(
            stage.parent / "e3" / (stage.name + "_stop_recovery.json"),
            dict(
                source="Native tracking stop, tracker owner acceptance, P0 planner starts, candidate audit result, E3 near-static hold slices. The amount held after a terminal before the next attempt describes recorded scheduling and is not the duration of the original safety fault.",
                stops=recovery,
            ),
        )
        write_csv(
            stage.parent / "e3" / (stage.name + "_stop_recovery.csv"),
            [
                {
                    **item,
                    "last_terminal": json.dumps(item.get("last_terminal")),
                    "attempts": json.dumps(item.get("attempts")),
                }
                for item in recovery
            ],
        )
    paired = []
    for d in groups:
        path = stage.parent / d / "online_results.csv"
        if not path.exists():
            continue
        with path.open() as f:
            batch = list(csv.DictReader(f))
        for scen in sorted({q["scene"] for q in batch}):
            rows = [q for q in batch if q["scene"] == scen]
            line = dict(
                stage=d,
                scene=scen,
                windows=len(rows),
                tags=" ".join(q["tag"] for q in rows),
            )
            for key in ("S2", "S3", "S4", "O3"):
                for status in ("pass", "fail", "below", "unresolved"):
                    line[key + "_" + status] = sum(q[key] == status for q in rows)
            line["G_pass"] = sum(q["G"] == "True" for q in rows)
            for key in (
                "R1",
                "ToF",
                "M1_on_time_fraction",
                "M2_near_static_s",
                "M11_final_position_m",
                "M11_final_orientation_rad",
            ):
                sample = quartiles([q[key] for q in rows])
                line[key + "_observed_windows"] = sample["n"] if sample else 0
                for name in ("minimum", "median", "maximum"):
                    line[key + "_" + name] = sample[name] if sample else None
            paired.append(line)
    write_csv(stage.parent / "online_stage_comparison.csv", paired)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    if os.getenv("CARE_ROUND5_ONLINE_AUDIT") != "true":
        p.error("Set CARE_ROUND5_ONLINE_AUDIT=true for offline evaluation")
    root = a.workspace.resolve()
    stage = a.stage.resolve()
    calibration = read(root / STUDY / "612_round5/e1/tracking_envelope.json")
    for tag in a.tags:
        r = row_score(root, stage, tag, calibration)
        write(stage / "online_windows" / (tag + ".json"), r)
        aggregate(root, stage)
        print(tag, r["S2"]["status"], r["S3"]["status"], r["S4"], flush=True)


if __name__ == "__main__":
    main()
