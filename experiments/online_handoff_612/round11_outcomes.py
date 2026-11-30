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
        mot = m["simulation_time_metrics"]
        orig = m["M0_M11_original_definitions"]
        physical = m["S3_native"]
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
            score=str(base / "metrics.json"),
        )
    if selected:
        raise ValueError("Unregistered windows " + str(list(selected)))
    return rows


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
        [r for r in matches if r["status"] == "scored"], key=lambda r: r["repeat"]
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
    if not all(counts[g]["complete"] for g in ("B0", "B1", "B2", "B3")):
        return dict(paired_ground_evidence="pending")
    h = lambda g: counts[g]["success"]
    old = h("B0") >= 2 and h("B1") <= 1
    code611 = h("B3") >= 2 and h("B2") <= 1
    value = (
        "both_directions"
        if old and code611
        else "phase_e_only"
        if old
        else "611_only"
        if code611
        else "neither_direction"
    )
    legacy_lost = h("B0") <= 1 and counts["B0s"]["complete"] and h("B0s") <= 1
    falls = []
    for a, b in (("B1", "B2"), ("B2", "B4"), ("B4", "B5")):
        if counts[a]["complete"] and counts[b]["complete"] and h(a) >= 2 and h(b) <= 1:
            falls.append([a, b])
    modern = None
    if counts["B5"]["complete"] and counts["B6"]["complete"]:
        modern = dict(ground_off=h("B5"), ground_on=h("B6"))
    return dict(
        paired_ground_evidence=value,
        phase_e_baseline_failed_both_seeds=bool(legacy_lost),
        same_ground_off_rate_crossings=falls,
        matched_current_outcomes=modern,
    )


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
    dest = folder / "registered_windows.csv"
    with dest.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    data = dict(
        enrolled=len(rows),
        retained=sum(r["status"] != "pending" for r in rows),
        scored=sum(r["status"] == "scored" for r in rows),
        main=groups,
        development=dev,
        ground=decision(groups),
        empty_comparison=matched,
    )
    (folder / "ground_and_progress.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path)
    result = summarize(parser.parse_args().round)
    print(
        result["scored"],
        "/",
        result["enrolled"],
        result["ground"]["paired_ground_evidence"],
    )
