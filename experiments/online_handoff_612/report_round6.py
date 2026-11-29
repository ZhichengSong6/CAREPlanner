"""Assemble run-level scientific measurements with their original gate denominators."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from report_center_contract import summarize as center_contract
from slow_motion_attribution import STUDY
from replacement_timing import measure, set_grant_metrics


def read(path):
    return json.loads(path.read_bytes())


def write_csv(path, records):
    if records:
        fields = list(dict.fromkeys(key for row in records for key in row))
        with path.open("w") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(records)


def aggregate(root, phases):
    output = root / STUDY / "612_round6"
    summary = []
    stage_rows = []
    blocked = []
    thresholds = {
        "height_clutter": (0.218, 31.90, 0.271),
        "baseline": (0.431, 28.89, 0.284),
    }
    for phase in phases:
        stage = output / phase
        with (stage / "online_results.csv").open() as f:
            table = list(csv.DictReader(f))
        (stage / "contract").mkdir(exist_ok=True)
        for r in table:
            tag = r["tag"]
            trial = root / ".runtime_tmp" / tag
            src = read(stage / "window_scores" / (tag + ".json"))["metrics"]
            if "M4_receiver_to_first_s" not in src:
                set_grant_metrics(src, measure(root, trial, tag, True))
            safety = read(output / "f2/new_windows" / (tag + ".json"))
            live = read(output / "f1/windows" / (tag + ".json"))
            hold = read(stage / (tag + "_categories.json"))
            mount = read(stage / "a2" / (tag + ".json"))
            contract = center_contract(trial, tag)
            if any(
                x["archive_sha256"] != contract["archive_sha256"]
                for x in (safety, mount)
            ):
                raise ValueError("Mismatched archived measurements for " + tag)
            (stage / "contract" / (tag + ".json")).write_text(
                json.dumps(contract, indent=2) + "\n"
            )
            row = dict(
                stage=phase,
                scene=r["scene"],
                tag=tag,
                qualified=bool(src["M0_60s_qualified"]),
                archive_sha256=contract["archive_sha256"],
            )
            for k, value in src.items():
                if not k.startswith("M"):
                    continue
                if isinstance(value, dict):
                    if k == "M10_block_seconds":
                        blocked.extend(
                            dict(
                                stage=phase,
                                scene=r["scene"],
                                tag=tag,
                                mode_and_reason=reason,
                                blocked_wall_s=sec,
                            )
                            for reason, sec in value.items()
                        )
                    elif "p50" in value:
                        for field in ("n", "p50", "p90"):
                            row[k + "_" + field] = value.get(field)
                    else:
                        row[k] = json.dumps(value, sort_keys=True)
                elif isinstance(value, (bool, float, int)) or value is None:
                    row[k] = value
                elif isinstance(value, list):
                    row[k] = json.dumps(value)
            for k in (
                "hold_s",
                "executing_slow_s",
                "executing_tracking_lag_s",
                "missing_evidence_s",
            ):
                row[k] = hold[k]
            row.update(
                S2_measured_frames=safety["s2_deployed"]["samples"],
                S2_raw_fail=safety["s2_raw"]["confirmed_violating_frames"],
                S2_deployed_fail=safety["s2_deployed"]["confirmed_violating_frames"],
                S2_deployed_unresolved=safety["s2_deployed"]["ambiguous_only_frames"],
                S2_under_F2=safety["s2_inflated"]["confirmed_violating_frames"],
                S3=r["S3"],
                contact=int(r["contact"]),
                execution=int(r["execution"]),
                raw_joint_limits=int(r["raw_joint_limits"]),
                S4=r["S4"],
                S4_far_lower=int(r["S4_far_confirmed"]),
                S4_far_upper=int(r["S4_far_upper"]),
                S4_ideal_projection=r["S4_ideal_projection"],
                S4_ideal_far_lower=int(r["S4_ideal_far_confirmed"]),
                S4_ideal_far_upper=int(r["S4_ideal_far_upper"]),
                S4_measured_entry_owners=r["S4_measured_entry_owners"],
                S4_total_stops=int(r["total_stops"]),
                S5_overruns=safety["s5"]["confirmed_overruns"],
                S5_uncertain_overruns=safety["s5"]["bound_only_overrun_frames"],
                S5_samples=safety["s5"]["samples"],
                L1_confirmed_wall_s=live["L1_confirmed_s"],
                L1_possible_wall_s=live["L1_possible_s"],
                L2_resolved_2s=live["L2_within_2s"],
                L2_failures=live["L2_total"],
                R1_commands=int(r["R1"]),
                R1_lower=int(r["R1_lower"]),
                ToF_packets=int(r["ToF"]),
                G_relative=r["G"],
                failed_relative=r["failed_relative"],
                O3=r["O3"],
                O3_per_10s=r["O3_per_10s"],
                fixed_mount_sha256=mount["mask_sha256"],
                link1_to_four_flange_voxels_mm=1000
                * min(mount["link1_geometric_check"]["min_gap_to_whole_cell_m"]),
                min_r_mm=1000 * contract["min_r_m"],
                conditional_cube_depth_bound_mm=1000
                * contract["max_depth_if_actual_clearance_at_least_r_m"],
                min_r_source=contract["source"],
            )
            summary.append(row)
        for scene, (m1, m2, m11) in thresholds.items():
            cohort = [r for r in summary if r["stage"] == phase and r["scene"] == scene]
            if not cohort:
                continue
            stage_row = dict(stage=phase, scene=scene, windows=len(cohort))
            for k in cohort[0]:
                v = [row[k] for row in cohort if row.get(k) is not None]
                if v and all(
                    isinstance(x, (int, float)) and not isinstance(x, bool) for x in v
                ):
                    stage_row[k] = f"{median(v):.5g} [{min(v):.5g}, {max(v):.5g}]"
            stage_row.update(
                qualified=sum(r["qualified"] for r in cohort),
                S2_pass=sum(
                    r["S2_deployed_fail"] == 0 and r["S2_deployed_unresolved"] == 0
                    for r in cohort
                ),
                S3_pass=sum(r["S3"] == "pass" for r in cohort),
                S4_pass=sum(r["S4"] == "pass" for r in cohort),
                S4_unresolved=sum(r["S4"] == "unresolved" for r in cohort),
                S5_pass=sum(
                    r["S5_overruns"] == r["S5_uncertain_overruns"] == 0 for r in cohort
                ),
                L1_zero=sum(r["L1_possible_wall_s"] == 0 for r in cohort),
                L2_within=sum(r["L2_resolved_2s"] for r in cohort),
                L2_total=sum(r["L2_failures"] for r in cohort),
                G_pass=sum(r["G_relative"] == "True" for r in cohort),
                O3_pass=sum(r["O3"] == "pass" for r in cohort),
                M1_goal=median(
                    r["M1_on_time_fraction"]
                    for r in cohort
                    if r["M1_on_time_fraction"] is not None
                )
                >= m1
                if any(r["M1_on_time_fraction"] is not None for r in cohort)
                else None,
                M2_goal=median(r["M2_near_static_s"] for r in cohort) <= m2,
                M11_goal=median(r["M11_final_position_m"] for r in cohort) <= m11,
            )
            stage_rows.append(stage_row)
    write_csv(output / "all_windows.csv", summary)
    write_csv(output / "stage_comparison.csv", stage_rows)
    write_csv(output / "M10_blocked_by_window.csv", blocked)
    return summary, stage_rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("stages", nargs="+", choices=("base", "f1", "f2", "f3", "f5"))
    args = p.parse_args()
    windows, groups = aggregate(args.workspace.resolve(), args.stages)
    print(f"{len(windows)} windows, {len(groups)} stage/scene groups")
