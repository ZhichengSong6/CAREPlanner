"""Score newly retained D2/D4 runs against the original directional and ten-second ROI floors."""

import argparse
import os
from pathlib import Path
from shutil import copyfile

from directional_guards import classify
from guardrails import apply
from observation_gain import STUDY, SWITCH, read, write, score_window
from observation_map_counts import native_audit
from unknown_distance_tracking import measure


def compare_bin(value, floor):
    if floor is None:
        return "unresolved"
    if floor[1] == 0:
        return "pass"  # A count of distinct newly acquired cells is nonnegative.
    if value is None:
        return "unresolved"
    if value["lower"] >= floor[1]:
        return "pass"
    if value["upper"] < floor[0]:
        return "below"
    return "unresolved"


def protocol_bins(source_bins, native_bins, floor):
    if (
        len(floor) != 6
        or len(source_bins) != len(native_bins)
        or len(source_bins) < len(floor)
    ):
        raise ValueError("Incomplete ten-second source, map or baseline bin series")
    audit_tail = []
    for index, (source, native) in enumerate(zip(source_bins, native_bins)):
        start = 10.0 * index
        if (
            source["bin"] != index + 1
            or source["wall_start_s"] != start
            or not start < source["wall_end_s"] <= start + 10
            or native is not None
            and native["bin"] != index + 1
        ):
            raise ValueError(
                "Source and native bin identities or wall-time bounds differ"
            )
        if start >= 60.0:
            audit_tail.append(dict(source=source, native=native))
    return [b["known_new"] for b in source_bins[:6]], native_bins[:6], audit_tail


def evaluate(workspace, stage, tag):
    study = workspace / STUDY
    frozen = study / "612_round4/d1"
    r2 = study / "612_round2"
    case = stage / "window_inputs" / tag
    record = read(case / "baseline/runs" / (tag + ".json"))
    scores = read(stage / "window_scores" / (tag + ".json"))
    audit = read(stage / "a2" / (tag + ".json"))
    body = read(stage / "repeated_body" / (tag + "_whole_body.json"))
    ledger = stage / "repeated_body" / (tag + "_first_free.npz")
    pool = read(r2 / "guardrail_pool.json")
    if "guardrail_absolute" not in scores:
        apply(scores, audit, pool, record["result"]["strict_success"], None)
    result = classify(scores, audit, pool)
    c0_file = stage / "c0" / (tag + ".json")
    if c0_file.exists():
        proof = read(c0_file)
        if proof["archive_sha256"] != record["result"]["archive_sha256"]:
            raise ValueError("Existing audit identifies a different window")
    else:
        proof = measure(workspace, r2, case, tag, audit, body, ledger)
    result.update(
        {
            k: proof[k]
            for k in (
                "archive_sha256",
                "unknown_distance",
                "bag_sha256",
                "goal",
                "tracking",
                "urdf_sha256",
            )
        }
    )
    write(c0_file, result)
    rt = Path("baseline/fixed/runtime")
    live = workspace / ".runtime_tmp" / tag / rt
    retained = case / rt
    if not list(
        retained.glob("logs/c5_5_vbc_gcdf_regime/*/run/valid_interval_rays.jsonl")
    ):
        (adapter,) = live.glob(
            "logs/c5_5_vbc_gcdf_regime/*/run/valid_interval_rays.jsonl"
        )
        keep = retained / adapter.relative_to(live)
        keep.parent.mkdir(parents=True, exist_ok=True)
        copyfile(adapter, keep)
    for name in ("task_roi.json", "task_roi.npz"):
        target = stage / name
        if not target.is_file():
            copyfile(frozen / name, target)
        elif target.read_bytes() != (frozen / name).read_bytes():
            raise ValueError("Reference ROI differs")
    source = score_window(workspace, stage, tag, stage)
    native = native_audit(workspace, stage, tag, stage)
    reference = read(frozen / "o4_guardrails.json")
    scene_key = {"height_clutter": "clutter", "baseline": "empty"}[source["scene"]]
    floor = reference["native_pool_minimum_ranges"][scene_key]
    counts, bounds, audit_tail = protocol_bins(
        source["bins"], native["native_grid_and_source_bin_bounds"], floor
    )
    interval_decisions = [
        compare_bin(value, lower) for value, lower in zip(bounds, floor)
    ]
    verdict = dict(
        tag=tag,
        scene=source["scene"],
        absolute=result["absolute"],
        relative=result["relative"],
        failed_relative=result["failed_relative"],
        native_bins=bounds,
        source_bins=counts,
        native_pool_floor=floor,
        watchdog_tail_after_60_wall_s=audit_tail,
        bin_decisions=interval_decisions,
        O4=all(x == "pass" for x in interval_decisions),
        S1=result["absolute"]["passed"],
        S2=result["relative"]["passed"]
        and all(x == "pass" for x in interval_decisions),
        M1=scores["metrics"]["M1_on_time_fraction"],
        M2=scores["metrics"]["M2_near_static_s"],
        M11=scores["metrics"]["M11_final_position_m"],
        qualified_task=bool(
            result["goal"]["strict_success"]
            and result["goal"]["success_elapsed_wall_s"] is not None
            and result["goal"]["success_elapsed_wall_s"] <= 60
            and result["guardrails_passed"]
            and all(x == "pass" for x in interval_decisions)
        ),
    )
    write(stage / "round4_guards" / (tag + ".json"), verdict)
    print(tag, verdict["S1"], verdict["S2"], counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    if os.environ.get(SWITCH) != "true":
        parser.error(SWITCH + " must be enabled for offline scoring")
    for tag in args.tags:
        evaluate(args.workspace.resolve(), args.stage.resolve(), tag)
