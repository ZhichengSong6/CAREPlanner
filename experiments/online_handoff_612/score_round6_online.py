"""Report every armed F-stage against one fixed set of safety and task definitions."""

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path

from attribute_hold_causes import audit
from observation_gain import STUDY, read, sha, write
from replacement_timing import measure, set_grant_metrics
from round5_online_results import aggregate, quartiles, row_score
from slow_motion_attribution import write_csv

STAGES = ("base", "f1", "f2", "f3")
PARTS = ("hold_s", "executing_slow_s", "executing_tracking_lag_s", "missing_evidence_s")


def metric_scalars(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from metric_scalars(item, prefix + ("." if prefix else "") + key)
    elif value is None or isinstance(value, (int, float)):
        yield prefix, value


def observed_metric(row, key):
    if key in row:
        return row[key]
    if key.startswith(("M10_block_seconds.", "M5_outcomes.", "M7_ends.")):
        return 0
    return None


def six_metrics(online, rating, parts, supplement=None):
    tag = online["tag"]
    if rating["tag"] != tag or parts["tag"] != tag:
        raise ValueError("Different armed windows among task inputs")
    m = rating["metrics"]
    if not all(any(key.startswith("M" + str(i) + "_") for key in m) for i in range(12)):
        raise ValueError("Incomplete M0–M11 measurements")
    if not math.isclose(sum(parts[key] for key in PARTS), parts["M2_s"], abs_tol=5e-7):
        raise ValueError(
            "M2 partition did not cover every measured near-static interval"
        )
    if not math.isclose(parts["M2_s"], m["M2_near_static_s"], abs_tol=5e-5):
        raise ValueError("Different M2 denominators")
    online.update(schema="round6_actual_tracking_v1", all_metrics=m, M2_partition=parts)
    online["F2_measurement"] = dict(
        status="pending", reason="No signed per-window speed-band audit"
    )
    if supplement is None:
        return online
    if any(
        supplement[k] != online[k]
        for k in ("tag", "stage", "archive_sha256", "bag_sha256", "urdf_sha256")
    ):
        raise ValueError("Different F2 data and native window identity")
    if not all(k in supplement for k in ("s5", "s2_inflated", "s2_raw", "coverage")):
        return online
    if int(supplement["physical_frames"]) != int(online["S2"]["samples"]):
        raise ValueError(
            "The speed-band and raw-body audits used different physical frame populations"
        )
    for k in ("s2_inflated", "s2_raw"):
        b = supplement[k]
        if (
            not 0
            <= b["confirmed_violating_frames"]
            <= b["possible_violating_frames"]
            <= supplement["physical_frames"]
        ):
            raise ValueError("Invalid body violation bounds")
    if (
        bool(online.get("speed_schedule_active", False))
        != supplement["actual_speed_schedule_enabled"]
    ):
        raise ValueError(
            "Computed monitor margins do not match the deployed physics window"
        )
    if (
        supplement["actual_speed_schedule_enabled"]
        and online.get("speed_artifact_sha256") != supplement["artifact_sha256"]
    ):
        raise ValueError("S2 and S4 used different deployed F2 margin files")
    online["F2_measurement"] = {
        key: supplement[key]
        for key in (
            "artifact_sha256",
            "actual_speed_schedule_enabled",
            "speed_bins_measured_counts",
            "physical_frames",
            "coverage",
            "s2_inflated",
            "s2_raw",
            "s5",
        )
    }
    online["F2_measurement"]["status"] = "scored"
    s2 = online["S2"]
    original = online.setdefault(
        "S2_raw", dict(s2, status=s2.get("raw_body_status", s2["status"]))
    )
    raw_status = s2["raw_body_status"] = original["status"]
    if supplement["actual_speed_schedule_enabled"]:
        b = supplement["s2_inflated"]
        s2.update(
            deployed_confirmed_frames=b["confirmed_violating_frames"],
            deployed_possible_frames=b["possible_violating_frames"],
            confirmed_unknown_samples=b["confirmed_violating_frames"],
            confirmed_unknown_episodes=b["confirmed_episodes"],
            uncertain_samples=b["possible_violating_frames"]
            - b["confirmed_violating_frames"],
            contract="Measured body with deployed F2 speed margins",
            status="fail"
            if b["confirmed_violating_frames"] or raw_status == "fail"
            else "unresolved"
            if b["possible_violating_frames"] or raw_status != "pass"
            else "pass",
        )
    return online


def flat_window(row):
    f = row["F2_measurement"]
    s4 = row["S4"]
    fields = dict(
        stage=row["stage"],
        scene=row["scene"],
        tag=row["tag"],
        strict_success=row["strict_success"],
        S2=row["S2"]["status"],
        S2_raw=row["S2"].get("raw_body_status", row["S2"]["status"]),
        S2_raw_confirmed=row.get("S2_raw", row["S2"])["confirmed_unknown_samples"],
        S2_confirmed=row["S2"]["confirmed_unknown_samples"],
        S2_unresolved=row["S2"]["uncertain_samples"],
        S2_samples=row["S2"]["samples"],
        S3=row["S3"]["status"],
        S4=s4["status"],
        S4_far_confirmed=s4["confirmed_far"],
        S4_far_upper=s4["possibly_far"],
        S4_stops=s4["total_logged_stops"],
        S4_ideal_projection=row.get("S4_ideal_projection", s4)["status"],
        S4_ideal_far_confirmed=row.get("S4_ideal_projection", s4)["confirmed_far"],
        S4_ideal_far_upper=row.get("S4_ideal_projection", s4)["possibly_far"],
        S4_measured_entry_owners=json.dumps(s4["measured_entry_owners"])
        if "measured_entry_owners" in s4
        else None,
        G=row["guard_relative"]["passed"],
        G_failures=json.dumps(row["failed_relative"]),
        O3=row["O3_fixed_roi"]["status"],
        O3_bins=json.dumps(row["O3_fixed_roi"]["bin_decisions"]),
        F2_audit=f["status"],
    )
    if f["status"] == "scored":
        fields.update(
            F2_deployed=f["actual_speed_schedule_enabled"],
            S2_F2_confirmed_frames=f["s2_inflated"]["confirmed_violating_frames"],
            S2_F2_possible_frames=f["s2_inflated"]["possible_violating_frames"],
            S2_F2_margin_clearance_lower_m=f["s2_inflated"][
                "minimum_clearance_interval_m"
            ][0],
            S2_F2_margin_clearance_upper_m=f["s2_inflated"][
                "minimum_clearance_interval_m"
            ][1],
            S5_confirmed=f["s5"]["confirmed_overruns"],
            S5_possible=f["s5"]["possible_overruns"],
            S5_sample_roles=f["s5"]["samples"],
        )
    fields.update({"S3_" + k: v for k, v in row["S3"]["values"].items()})
    fields.update({k: v["value"] for k, v in row["guard_relative"]["metrics"].items()})
    fields.update(dict(metric_scalars(row["all_metrics"])))
    fields.update({"M2_" + k: row["M2_partition"][k] for k in PARTS})
    return fields


def report(root, stage):
    results = aggregate(root, stage, groups=STAGES)
    flat = [flat_window(r) for r in results]
    write_csv(stage / "metrics_all.csv", flat)
    inclusive = stage / "online_results.csv"
    by_tag = {record["tag"]: record for record in flat}
    with inclusive.open() as src:
        expanded = [dict(row, **by_tag[row["tag"]]) for row in csv.DictReader(src)]
    write_csv(inclusive, expanded)
    task = stage / "online_results.json"
    combined = read(task)
    combined.update(
        schema="round6_online_v1",
        safety_policy="S2 uses actual native body occupancy plus the F2 speed margin when deployed. S2_raw keeps the physical solid-only result. From F2, primary S4 incorporates actual tube entries during each owner's braking; S4_ideal_projection retains the fifth-round model comparison.",
    )
    write(task, combined)
    allrows = []
    for name in STAGES:
        for p in sorted((stage.parent / name / "online_windows").glob("*.json")):
            d = read(p)
            if "all_metrics" in d:
                allrows.append(flat_window(d))
    cohorts = defaultdict(list)
    for row in allrows:
        cohorts[(row["stage"], row["scene"])].append(row)
    summary = []
    for (name, scene), rows in cohorts.items():
        base = cohorts.get(("base", scene), [])
        keys = sorted(
            {
                k
                for r in rows + base
                for k, v in r.items()
                if isinstance(v, (float, int)) and k not in ("F2_deployed",)
            }
        )
        for k in keys:
            summary.append(
                dict(
                    stage=name,
                    scene=scene,
                    metric=k,
                    scored_windows=len(rows),
                    baseline_armed_windows=len(base),
                    **{
                        "window_" + key: value
                        for key, value in (
                            quartiles([observed_metric(r, k) for r in rows]) or {}
                        ).items()
                    },
                    **{
                        "baseline_" + key: value
                        for key, value in (
                            quartiles([observed_metric(r, k) for r in base]) or {}
                        ).items()
                    },
                )
            )
    write_csv(stage.parent / "measurements_by_stage.csv", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    if os.environ.get("CARE_ROUND6_ONLINE_AUDIT") != "true":
        p.error("Set CARE_ROUND6_ONLINE_AUDIT=true for offline scoring")
    root = a.workspace.resolve()
    d = root / STUDY / "612_round6"
    stage = d / a.stage
    original = read(root / STUDY / "612_round5/e1/tracking_envelope.json")
    import sys

    sys.path.insert(
        0,
        str(
            root
            / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
        ),
    )
    for tag in a.tags:
        target = stage / "online_windows" / (tag + ".json")
        if not (d / "e3/windows" / (tag + ".json")).is_file():
            audit(root, stage, d / "e3", tag)
        rating = read(stage / "window_scores" / (tag + ".json"))
        if "M4_receiver_to_first_s" not in rating["metrics"]:
            set_grant_metrics(
                rating["metrics"], measure(root, root / ".runtime_tmp" / tag, tag, True)
            )
        parts = read(stage / (tag + "_categories.json"))
        source = d / "f2/new_windows" / (tag + ".json")
        supplement = read(source) if source.is_file() else None
        existing = read(target) if target.exists() else None
        rows = (
            existing
            if existing
            and existing.get("archive_sha256")
            == read(stage / "c0" / (tag + ".json"))["archive_sha256"]
            and (
                a.stage != "f3"
                or existing.get("braking_response_sha256")
                == sha((d / "f3/braking_response.json").read_bytes())
            )
            else row_score(root, stage, tag, original)
        )
        write(target, six_metrics(rows, rating, parts, supplement))
        if a.stage in ("f2", "f3") and rows["F2_measurement"]["status"] == "scored":
            physical = d / "f3/physical_sweeps" / (tag + ".json")
            if (
                not physical.exists()
                or read(physical)["bag_sha256"] != rows["bag_sha256"]
                or "S4_ideal_projection" not in read(physical)
                or read(physical).get("braking_response_sha256")
                != rows.get("braking_response_sha256")
            ):
                from actual_f2_stop_sweeps import audit as actual_stop_outcomes

                actual_stop_outcomes(root, a.stage, tag)
            review = read(physical)
            rows["S4_ideal_projection"] = review["S4_ideal_projection"]
            rows["S4"] = review["S4"]
            write(target, rows)
            if (
                a.stage == "f3"
                and not (d / "f3/refined_proofs" / (tag + ".json")).is_file()
            ):
                from score_refined_stop_proofs import verify

                verify(root, a.stage, tag)
        print(
            tag,
            rows["S2"]["status"],
            rows["S3"]["status"],
            rows["S4"]["status"],
            flush=True,
        )
    report(root, stage)


if __name__ == "__main__":
    main()
