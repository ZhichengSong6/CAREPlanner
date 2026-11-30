"""Compare strict reaching outcomes only across the registered round-eleven windows."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def identity(row):
    return tuple(
        row[k] for k in ("stage", "group", "kind", "case", "scene", "repeat", "seed")
    )


def retained(folder):
    planned = read(folder / "preregistration.json")["rows"]
    selected = {}
    for receipt in (folder / "attempts").glob("*.json"):
        for item in read(receipt):
            if not item.get("valid"):
                continue
            key = identity(item["registered"])
            if key in selected:
                raise ValueError("Duplicate valid window " + str(key))
            selected[key] = item
    rows = []
    for pr in planned:
        row = dict(pr, status="pending")
        rows.append(row)
        item = selected.pop(identity(pr), None)
        if item is None:
            continue
        tag = item["tag"]
        base = folder / "metrics" / tag
        row.update(
            tag=tag,
            status="retained",
            rtf=item["rtf"],
            archive_sha256=item["archive_sha256"],
            source_mode=item.get("recorded_source_mode"),
            simulation_s=item["elapsed_sim_s"],
            elapsed_wall_s=item["elapsed_wall_s"],
        )
        clock = read(folder / "timing" / tag / "task_clock.json")
        first = item["first_qualified_pose_ros_ns"]
        arm = clock["arm_clock_ns"]
        row.update(
            strict=bool(item["strict_success"] and first is not None and arm <= first <= arm + 60_000_000_000),
            reach_sim_s=(first - arm) * 1e-9 if first is not None else None,
            final_position_m=item["final_position_error_m"],
            final_orientation_rad=item["final_orientation_error_rad"],
        )
        if (base / "flange.json").is_file():
            flange = read(base / "flange.json")
            if flange["archive_sha256"] != item["archive_sha256"]:
                raise ValueError("S6 source mismatch")
            row["S6_link1_flange_mm"] = flange["minimum_clearance_mm"]
        if not (base / "metrics.json").is_file():
            continue
        m = read(base / "metrics.json")
        if m["archive_sha256"] != item["archive_sha256"]:
            raise ValueError("Scores came from another attempt")
        if m["M0_native_strict_inside_60sim"] != row["strict"]:
            raise ValueError("Strict outcome and the registered task clock disagree for " + tag)
        mot = m["simulation_time_metrics"]
        orig = m["M0_M11_original_definitions"]
        physical = m["S3_native"]
        x2 = m["X2_unknown"]
        s7 = m["S7"]["global_coverage"]
        row.update(
            status="scored",
            strict=m["M0_native_strict_inside_60sim"],
            reach_sim_s=m["M0_first_qualified_sim_s"],
            final_position_m=m["M11_position_m"],
            final_orientation_rad=m["M11_orientation_rad"],
            M1_prebrake=orig["M1_on_time_fraction"],
            M2_near_static_sim_s=mot["M2_near_static_ros_s"],
            M2_measured_missing_s=mot["physical_missing_bins"] * 0.01,
            M2_hold_sim_s=mot["M2_hold_ros_s"],
            M2_slow_sim_s=mot["M2_slow_ros_s"],
            M2_tracking_lag_sim_s=mot["M2_lag_ros_s"],
            R1_published=m["R1_actual_published"],
            d_min_mm=m["S2_measured"]["d_min_m"] * 1000,
            penetration_bound_mm=m["S2_measured"]["max_cell_penetration_m"] * 1000,
            S2_below_h_frames=m["S2_measured"]["below_h_frames"],
            S3_moving_contact_frames=physical["moving_contact_frames"],
            S3_audit_violations=physical["execution_audit_report"]["unsafe"],
            physical_ticks=physical["actual_ticks"],
            expected_ticks=physical["expected_ticks"],
            raw_limit_violations=physical["raw_joint_limits"]["outside_raw"],
            S7_specific=s7["known"],
            S7_rejections=s7["total"],
            L2_resolved_in_2_sim_s=m["L2_simulation"]["within_2_sim_s"],
            L2_failures=m["L2_simulation"]["n"],
            L2_right_censored=m["L2_simulation"].get("right_censored_before_2_sim_s"),
            M3_long_stops=mot["M3_count_ros"],
            M3_longest_sim_s=mot["M3_max_ros_s"],
            M3_total_sim_s=mot["M3_total_ros_s"],
            M6_waiting_still_sim_s=mot["M6_replacement_near_static_ros_s"],
            M8_prefix_retries=orig["M8_task_prefix_retries"],
            M9_signed=orig["M9_commits"],
            M9_per_sim_s=mot["M9_commits_per_sim_s"],
            M9_prefix_sim_s=orig["M9_mean_committed_prefix_ros_s"],
            M10_blocked_sim_s=json.dumps(
                mot["M10_recorded_intervals_ros_s"], sort_keys=True
            ),
            M10_clock_unbracketed=json.dumps(
                mot["M10_unbracketed_intervals"], sort_keys=True
            ),
            X2_confirmed_cell_reviews=x2["confirmed_cell_reviews"],
            X2_cell_reviews_at_or_below_100mm=x2["confirmed_cell_reviews_z_le_100mm"],
            X2_unique_cells=x2["unique_confirmed_unknown"],
            X2_unique_at_or_below_100mm=x2["unique_confirmed_z_le_100mm"],
            X2_unresolved_VBC_reviews=x2[
                "unresolved_vbc_reviews_without_voxel_identity"
            ],
            score=str(base / "metrics.json"),
        )
        for metric, key in (
            ("M4", "M4_grant_to_first_ros_s"),
            ("M5", "M5_grant_to_seed_ros_s"),
            ("M7", "M7_retry_wait_ros_s"),
            ("M8", "M8_own_commit_ros_s"),
        ):
            quantiles = mot[key]
            for field in ("n", "p50", "p90"):
                row[metric + "_" + field + ("" if field == "n" else "_sim_s")] = (
                    quantiles[field]
                )
        if (base / "sim_liveness.json").is_file():
            sim = read(base / "sim_liveness.json")
            row.update(
                L1_confirmed_sim_s=sim["confirmed_sim_s"],
                L1_possible_sim_s=sim["possible_sim_s"],
            )
            if "Z3_robot_clock" in sim:
                z3 = sim["Z3_robot_clock"]
                row.update(
                    Z3_confirmed_sim=z3.get("confirmed_episodes"),
                    Z3_possible_sim=z3.get("possible_intervals"),
                    Z3_sim_verdict=z3["verdict"],
                )
        if (base / "moving_solid_to_plane.json").is_file():
            plane = read(base / "moving_solid_to_plane.json")
            row["minimum_moving_solid_to_ground_mm"] = plane["minimum_sample_m"] * 1000
        if m["S5_native_stop_replay"] is not None:
            stops = m["S5_native_stop_replay"]
            row.update(
                S5_false_stops=stops["operational_false_stops"],
                S5_unresolved=stops["unresolved"],
            )
        if m["Z3"] is not None:
            row.update(
                Z3_confirmed=m["Z3"]["confirmed_episodes"],
                Z3_verdict=m["Z3"]["verdict"],
            )
        if m["Z5"] is not None:
            row.update(
                Z5_resolved_in_1_host_s=m["Z5"]["within_one_s"],
                Z5_events=m["Z5"]["denominator"],
            )
        if (base / "sim_recovery.json").is_file():
            z5 = read(base / "sim_recovery.json")
            row.update(
                Z5_resolved_in_1_sim_s=z5["confirmed"],
                Z5_sim_unknown=z5["unknown"],
                Z5_sim_events=z5["n"],
            )
    if selected:
        raise ValueError("Unregistered windows " + str(list(selected)))
    return rows


def supplement(workspace, folder, stages=("b", "c5")):
    from audit_final_failure_recovery import save
    from audit_round7_contacts import ground_clearance
    from round11_flange_audit import audit_enrolled
    from round11_floor_events import corroborate
    from round11_primitive_ground import URDF
    from round11_sim_liveness import simulation_liveness
    from round11_dual_clock import ClockPairs
    from round11_recovery_clock import project

    for stage in stages:
        audit_enrolled(workspace, folder / stage)
        for row in retained(folder / stage):
            if row["status"] != "scored":
                continue
            base = Path(row["score"]).parent
            score = read(base / "metrics.json")
            tag = row["tag"]
            checks = {
                "sim_liveness.json": lambda: simulation_liveness(
                    workspace, base, score["L1_L2"], score["clock"]
                )
            }
            if score["Z5"] is not None:
                original = read(
                    workspace / ".runtime_tmp" / tag / "baseline/runs" / (tag + ".json")
                )
                epoch = round(
                    original["result"]["benchmark_window"]["start_monotonic_s"] * 1e9
                )
                pairs = ClockPairs.load(
                    folder / stage / "timing" / tag / "clock_pairs.csv"
                )
                checks["sim_recovery.json"] = lambda: project(
                    pairs, score["clock"]["arm_clock_ns"], epoch, score["Z5"]
                )
            if row["S2_below_h_frames"]:
                checks["bracketing_map_evidence.json"] = lambda: corroborate(
                    workspace, base
                )
            if row["pipeline"] != "phase_e":
                # The phase-E simulator used collision meshes. This exact primitive support calculation
                # applies only to a simulator whose own Arm.urdf actually contains the 26 primitives.
                robot = (
                    workspace / ".runtime_tmp" / tag / "baseline/fixed/runtime" / URDF
                )
                checks["moving_solid_to_plane.json"] = lambda: ground_clearance(
                    robot, base / (tag + "_physical.npz")
                )
            for name, compute in checks.items():
                path = base / name
                if path.is_file():
                    cached = read(path)
                    if cached.get("archive_sha256") == row["archive_sha256"] and (
                        name != "sim_liveness.json" or "Z3_robot_clock" in cached
                    ):
                        continue
                save(
                    path, dict(compute(), archive_sha256=row["archive_sha256"], tag=tag)
                )


def count(rows, group, kind="main", case="014", scene="baseline"):
    matches = [
        r
        for r in rows
        if r["group"] == group
        and r["kind"] == kind
        and r["case"] == case
        and r["scene"] == scene
    ]
    if sorted(r["repeat"] for r in matches) != [1, 2, 3]:
        raise ValueError("Missing enrollment for " + group)
    scored = sorted(
        [r for r in matches if r.get("strict") is not None], key=lambda r: r["repeat"]
    )
    return dict(
        n=len(scored),
        success=sum(r["strict"] for r in scored),
        complete=len(scored) == 3,
        outcomes=[
            dict(tag=r["tag"], repeat=r["repeat"], seed=r["seed"], strict=r["strict"])
            for r in scored
        ],
    )


def decision(counts):
    h = lambda g: counts[g]["success"]
    def effect(off, on):
        if counts[off]["complete"] and counts[on]["complete"]:
            return h(on) >= 2 and h(off) <= 1
        return None
    old = effect("B1", "B0")
    code611 = effect("B2", "B3")
    verdicts = {(True, True): "both_directions", (True, False): "phase_e_only",
                (False, True): "611_only", (False, False): "neither_direction"}
    value = verdicts.get((old, code611), "pending")
    legacy_lost = (
        h("B0") <= 1 and h("B0s") <= 1
        if counts["B0"]["complete"] and counts["B0s"]["complete"] else None
    )
    falls = []
    for a, b in (("B1", "B2"), ("B2", "B4"), ("B4", "B5")):
        if counts[a]["complete"] and counts[b]["complete"] and h(a) >= 2 and h(b) <= 1:
            falls.append([a, b])
    modern = None
    if counts["B5"]["complete"] and counts["B6"]["complete"]:
        modern = dict(ground_off=h("B5"), ground_on=h("B6"))
    return dict(
        paired_ground_evidence=value,
        primary_cause_by_registered_criterion=(
            False if False in (old, code611) else True if (old, code611) == (True, True) else None
        ),
        phase_e_direction=old,
        code611_direction=code611,
        phase_e_baseline_failed_both_seeds=legacy_lost,
        same_ground_off_rate_crossings=falls,
        matched_current_outcomes=modern,
    )


def ground_pairs(rows):
    main = [
        row
        for row in rows
        if row["kind"] == "main"
        and row["case"] == "014"
        and row["scene"] == "baseline"
        and row["status"] == "scored"
    ]
    results = {}
    for label, off, on in (
        ("released", "B1", "B0"),
        ("611", "B2", "B3"),
        ("current", "B5", "B6"),
    ):
        control = {(r["seed"], r["repeat"]): r for r in main if r["group"] == off}
        active = {(r["seed"], r["repeat"]): r for r in main if r["group"] == on}
        pairs = []
        for seed, repeat in sorted(control.keys() & active.keys()):
            a, b = control[seed, repeat], active[seed, repeat]
            pairs.append(
                dict(
                    seed=seed,
                    repeat=repeat,
                    off_tag=a["tag"],
                    on_tag=b["tag"],
                    off_strict=a["strict"],
                    on_strict=b["strict"],
                    final_position_m_on_minus_off=b["final_position_m"]
                    - a["final_position_m"],
                    near_static_sim_s_on_minus_off=b["M2_near_static_sim_s"]
                    - a["M2_near_static_sim_s"],
                    measured_hold_sim_s_on_minus_off=b["M2_hold_sim_s"]
                    - a["M2_hold_sim_s"],
                )
            )
        results[label] = dict(
            off=off,
            on=on,
            paired=len(pairs),
            complete=len(pairs) == 3,
            off_success=sum(p["off_strict"] for p in pairs),
            on_success=sum(p["on_strict"] for p in pairs),
            pairs=pairs,
        )
    return results


def configuration_summary(rows):
    grouped = {}
    for r in rows:
        key = (r["group"], r["kind"], r["case"], r["scene"], r["known_ground"])
        grouped.setdefault(key, []).append(r)
    result = []
    for key, registered in sorted(grouped.items()):
        accepted = [r for r in registered if r["status"] != "pending"]
        group, kind, case, scene, ground = key
        summary = dict(group=group, kind=kind, case=case, scene=scene, ground=ground,
                       registered=len(registered), valid=len(accepted),
                       strict_reaches=sum(r["strict"] for r in accepted))
        measures = {
            "rtf": ("rtf", 1.),
            "goal_error_cm": ("final_position_m", 100.),
            "M1_pct": ("M1_prebrake", 100.),
            "M2_sim_s": ("M2_near_static_sim_s", 1.),
            "hold_sim_s": ("M2_hold_sim_s", 1.),
            "slow_reference_sim_s": ("M2_slow_sim_s", 1.),
            "tracking_lag_sim_s": ("M2_tracking_lag_sim_s", 1.),
            "R1_commands": ("R1_published", 1.),
            "measured_unknown_clearance_mm": ("d_min_mm", 1.),
            "cell_penetration_bound_mm": ("penetration_bound_mm", 1.),
            "link1_flange_clearance_mm": ("S6_link1_flange_mm", 1.),
        }
        for metric, (field, scale) in measures.items():
            values = [r[field] * scale for r in accepted if r.get(field) is not None]
            summary[metric + "_n"] = len(values)
            summary[metric + "_median"] = median(values) if values else None
            summary[metric + "_min"] = min(values) if values else None
            summary[metric + "_max"] = max(values) if values else None
        result.append(summary)
    return result


def blocker_heights(rows, folder):
    groups = {}
    for r in rows:
        if r["status"] != "scored":
            continue
        path = Path(r["score"]).parent / (r["tag"] + "_review_cells.csv")
        seen = set()
        with path.open() as stream:
            for point in csv.DictReader(stream):
                if point["map_state"] != "UNKNOWN":
                    continue
                cell = tuple(int(point["cell_" + xyz]) for xyz in "xyz")
                decision = (point["seq"], point["raw_stamp_ns"], point["audited_stamp_ns"], cell)
                if decision in seen:
                    raise ValueError("Duplicate cell in the same final review: " + r["tag"])
                seen.add(decision)
                key = (r["group"], r["kind"], r["case"], r["scene"], r["known_ground"], round(float(point["z_m"]), 8))
                bucket = groups.setdefault(key, dict(count=0, cells=set(), windows=set()))
                bucket["count"] += 1
                bucket["cells"].add(cell)
                bucket["windows"].add(r["tag"])
    with (folder / "blocking_voxel_heights.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["group","kind","case","scene","ground","height_m","review_cell_pairs","unique_cells","windows_with_witness"])
        for key, bucket in sorted(groups.items()):
            w.writerow([*key, bucket["count"], len(bucket["cells"]), len(bucket["windows"])])


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def revised_comparison(folder):
    """Keep the six corrected-program runs outside the original registration."""
    original = retained(folder / "c5")
    revised = retained(folder / "c5r")
    def key(r):
        return (r["case"],r["scene"],r["kind"],r["seed"],r["repeat"])
    control = {key(r): r for r in original}
    if set(control) != {key(r) for r in revised} or len(control) != len(revised):
        raise ValueError("Revised and original registrations are not matched")
    pairs = []
    for current in revised:
        before = control[key(current)]
        pair = {f: current[f] for f in ("case","scene","kind","repeat","seed")}
        pair.update(original_tag=before.get("tag"), revised_tag=current.get("tag"))
        for metric in ("M2_near_static_sim_s","M2_hold_sim_s","M1_prebrake","final_position_m",
                       "d_min_mm","S3_audit_violations"):
            a, b = before.get(metric), current.get(metric)
            pair[metric + "_original"] = a
            pair[metric + "_revised"] = b
            pair[metric + "_difference"] = b - a if a is not None and b is not None else None
        pairs.append(pair)
    out = folder / "c5r"
    write_rows(out / "registered_windows.csv", revised)
    write_rows(out / "paired_with_original.csv", pairs)
    write_rows(out / "configuration_summary.csv", configuration_summary(revised))
    blocker_heights(revised, out)
    return sum(r["status"] == "scored" for r in revised)


def summarize(folder):
    rows = retained(folder / "b") + retained(folder / "c5")
    groups = {
        g: count(rows, g) for g in ("B0", "B0s", "B1", "B2", "B3", "B4", "B5", "B6")
    }
    dev = {}
    for case, scene in sorted(
        {(r["case"], r["scene"]) for r in rows if r["kind"] == "development"}
    ):
        dev[case + "/" + scene] = {
            g: count(rows, g, "development", case, scene) for g in ("B0", "B5")
        }
    matched = {}
    for key in (
        "M2_near_static_sim_s",
        "M2_hold_sim_s",
        "M1_prebrake",
        "final_position_m",
    ):
        stats = {}
        for g in ("B4", "B5", "C5"):
            rr = [
                r[key]
                for r in rows
                if r["group"] == g
                and r["kind"] == "main"
                and r["status"] == "scored"
                and r[key] is not None
            ]
            stats[g] = dict(
                n=len(rr),
                median=median(rr) if rr else None,
                range=[min(rr), max(rr)] if rr else None,
            )
        outcome = "pending"
        if stats["B4"]["n"] == stats["C5"]["n"] == 3:
            lo, hi = stats["B4"]["range"]
            val = stats["C5"]["median"]
            improved = val > hi if key == "M1_prebrake" else val < lo
            outcome = (
                "improved_beyond_baseline_range"
                if improved
                else "within_baseline_range"
                if lo <= val <= hi
                else "worse_beyond_baseline_range"
            )
        matched[key] = dict(values=stats, C5_vs_B4=outcome)
    write_rows(folder / "registered_windows.csv", rows)
    write_rows(folder / "configuration_summary.csv", configuration_summary(rows))
    blocker_heights(rows, folder)
    data = dict(
        enrolled=len(rows),
        retained=sum(r["status"] != "pending" for r in rows),
        scored=sum(r["status"] == "scored" for r in rows),
        main=groups,
        development=dev,
        ground=decision(groups),
        paired_ground_runs=ground_pairs(rows),
        empty_comparison=matched,
    )
    (folder / "ground_and_progress.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path)
    parser.add_argument("--evidence-workspace", type=Path)
    parser.add_argument("--revision", action="store_true", help="Score only the separately registered interval-speed repair")
    args = parser.parse_args()
    if args.evidence_workspace:
        supplement(args.evidence_workspace, args.round, ("c5r",) if args.revision else ("b", "c5"))
    if args.revision:
        print(revised_comparison(args.round), "/ 6 revised windows")
        raise SystemExit(0)
    result = summarize(args.round)
    print(
        result["scored"],
        "/",
        result["enrolled"],
        result["ground"]["paired_ground_evidence"],
    )
