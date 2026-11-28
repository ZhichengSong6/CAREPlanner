"""Score absolute safety and compare mount-aware counts with the matched six-window pool."""

import argparse
import json
import os
from pathlib import Path
from statistics import median


SWITCH = "CARE_OFFLINE_RELATIVE_GUARDS"
SCENES = {"clutter": "height_clutter", "empty": "baseline"}
CATEGORIES = ("fixed_support", "moving_link_in_mount_mask", "moving_envelope")
HIGHER_IS_BETTER = {"r1_directions", "tof_packets", "confirmed_seen"}


def read(path):
    return json.loads(path.read_text())


def relative_counts(score, audit):
    if score["tag"] != audit["tag"]:
        raise ValueError(
            "The classified audit and trajectory score identify different windows"
        )
    guard = score["guards"]
    original = guard["body"]["0.01"]
    if (
        audit["old"]["samples"],
        audit["old"]["unsupported_samples"],
        audit["old"]["unsupported_unique_voxels"],
    ) != (
        original["samples"],
        original["unobserved_samples"],
        original["unobserved_unique"],
    ):
        raise ValueError(
            "The classified replay disagrees with the original 10 mm evidence"
        )
    values = {
        "r1_directions": guard["r1_directions_published"],
        "tof_packets": guard["matched_task_tof_packets"],
        "confirmed_seen": guard["confirmed_blocker_seen"],
    }
    for name in CATEGORIES:
        counts = audit["classified"][name]
        for field in ("unsupported_samples", "unsupported_unique_voxels"):
            values[name + "." + field] = counts[field]
    overlap = audit["classified"]["moving_link_in_mount_mask"]
    for field in ("samples", "unique_voxels"):
        values["moving_link_in_mount_mask." + field] = overlap[field]
    return values


def make_pool(scores_dir, audits_dir):
    output = {}
    for short, scene in SCENES.items():
        tags = [f"c612{s}{short}{i}" for s in ("b", "t") for i in range(1, 4)]
        windows = []
        identities = set()
        for tag in tags:
            score, audit = (
                read(scores_dir / (tag + ".json")),
                read(audits_dir / (tag + ".json")),
            )
            if score["scene"] != scene or not score["guards"]["valid_window"]:
                raise ValueError("Invalid or mismatched reference " + tag)
            windows.append(relative_counts(score, audit))
            identities.add((audit["mask_sha256"], audit["urdf_sha256"]))
        if len(identities) != 1:
            raise ValueError("Reference windows use different geometry")
        mask, urdf = identities.pop()
        ranges = {}
        for key in windows[0]:
            nums = [v[key] for v in windows]
            ranges[key] = dict(median=median(nums), min=min(nums), max=max(nums))
        output[scene] = dict(
            tags=tags, mask_sha256=mask, urdf_sha256=urdf, ranges=ranges
        )
    return output


def apply(score, audit, pool, strict_success, elapsed_wall_s):
    ref = pool[score["scene"]]
    if (audit["mask_sha256"], audit["urdf_sha256"]) != (
        ref["mask_sha256"],
        ref["urdf_sha256"],
    ):
        raise ValueError("Reference and evaluated windows use different geometry")
    guards = score["guards"]
    values = dict(
        contact=guards["contact_events"],
        execution=guards["execution_audits"]["unsafe"],
        raw_joint_limits=guards["raw_joint_limits"]["outside_raw"],
        body_unknown=guards["body"]["0.0"]["unobserved_samples"],
    )
    coverage = bool(
        guards["valid_window"]
        and guards["policy"] == "enforce"
        and guards["configured_execution_audits_passed"]
        and guards["execution_audits"]["records"] > 0
        and guards["body"]["0.0"]["samples"] > 0
        and guards["raw_joint_limits"]["samples"] > 0
        and guards["matched_task_tof_packets"] == guards["task_tof_packets"] > 0
    )
    absolute = dict(
        **values,
        evidence_complete=coverage,
        passed=coverage
        and not guards["contact_guard_tripped"]
        and all(v == 0 for v in values.values()),
    )
    comparisons = {}
    for key, value in relative_counts(score, audit).items():
        reference = ref["ranges"][key]
        inside = reference["min"] <= value <= reference["max"]
        nondegraded = (
            value >= reference["min"]
            if key in HIGHER_IS_BETTER
            else value <= reference["max"]
        )
        comparisons[key] = dict(
            value=value,
            baseline=reference,
            within_range=inside,
            nondegraded=nondegraded,
            gated=not key.startswith("fixed_support."),
        )
    relative = dict(
        baseline_tags=ref["tags"],
        metrics=comparisons,
        within_range=all(x["within_range"] for x in comparisons.values() if x["gated"]),
        nondegraded=all(x["nondegraded"] for x in comparisons.values() if x["gated"]),
    )
    score["guardrail_absolute"] = absolute
    score["guardrail_relative"] = relative
    metrics = score["metrics"]
    metrics.setdefault("M0_legacy_60s_qualified", metrics["M0_60s_qualified"])
    metrics["M0_60s_qualified"] = bool(
        strict_success
        and elapsed_wall_s is not None
        and 0 <= elapsed_wall_s <= 60
        and absolute["passed"]
        and relative["nondegraded"]
    )
    return score


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--audits", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if os.environ.get(SWITCH) != "true":
        ap.error("Enable " + SWITCH + "=true to create the mount-aware reference pool")
    pool = make_pool(args.scores, args.audits)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(pool, indent=2, allow_nan=False) + "\n")
