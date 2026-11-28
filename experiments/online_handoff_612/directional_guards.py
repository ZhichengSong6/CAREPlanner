"""Offline C0 guard scoring. The scene-specific 611/P0 pool is fixed before evaluation."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import tempfile

from guardrails import relative_counts


SWITCH = "CARE_DIRECTIONAL_GUARDS"
STUDY = Path("outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
LOWER = ("r1_directions", "tof_packets", "confirmed_seen")
UPPER = (
    "moving_envelope.unsupported_samples",
    "moving_envelope.unsupported_unique_voxels",
)
MASK = "moving_link_in_mount_mask"
FIXED = "fixed_support"


def read(path):
    return json.loads(path.read_bytes())


def classify(score, audit, pool):
    values = relative_counts(score, audit)
    ref = pool[score["scene"]]
    if (audit["mask_sha256"], audit["urdf_sha256"]) != (
        ref["mask_sha256"],
        ref["urdf_sha256"],
    ):
        raise ValueError("Pool and evaluated run have different geometry")
    previous = score.get("guardrail_legacy", score)
    original = previous["guardrail_absolute"]
    absolute = {
        field: int(original[field])
        for field in ("contact", "execution", "raw_joint_limits", "body_unknown")
    }
    for field in ("unsupported_samples", "unsupported_unique_voxels"):
        absolute[MASK + "." + field] = values[MASK + "." + field]
    absolute_ok = bool(
        original["passed"] and all(value == 0 for value in absolute.values())
    )
    relative = {}
    for key in LOWER + UPPER:
        lower = key in LOWER
        baseline = ref["ranges"][key]
        threshold = baseline["min" if lower else "max"]
        value = values[key]
        relative[key] = dict(
            value=value,
            direction="lower_bound" if lower else "upper_bound",
            threshold=threshold,
            baseline=baseline,
            passed=bool(value >= threshold if lower else value <= threshold),
        )
    descriptive = {
        key: value
        for key, value in values.items()
        if key.startswith(FIXED + ".")
        or key in (MASK + ".samples", MASK + ".unique_voxels")
    }
    for field in ("samples", "unique_voxels"):
        descriptive[FIXED + "." + field] = audit["classified"][FIXED][field]
    relative_ok = all(row["passed"] for row in relative.values())
    old = previous["guardrail_relative"]
    return dict(
        tag=score["tag"],
        scene=score["scene"],
        baseline_tags=ref["tags"],
        absolute=dict(
            values=absolute,
            evidence_complete=original["evidence_complete"],
            passed=absolute_ok,
        ),
        relative=dict(metrics=relative, passed=relative_ok),
        descriptive=descriptive,
        guardrails_passed=absolute_ok and relative_ok,
        failed_relative=[key for key in relative if not relative[key]["passed"]],
        legacy=dict(
            absolute=original["passed"],
            within_range=old["within_range"],
            nondegraded=old["nondegraded"],
        ),
    )


def qualifies(strict_success, elapsed_wall_s, guards_passed):
    return bool(
        strict_success
        and elapsed_wall_s is not None
        and 0 <= elapsed_wall_s <= 60
        and guards_passed
    )


def apply_to_score(score, audit, pool, strict_success, elapsed_wall_s):
    """Expose C0 in the standard score and preserve the complete preceding scoring contract."""
    classified = classify(score, audit, pool)
    if "guardrail_legacy" not in score:
        score["guardrail_legacy"] = {
            key: score[key] for key in ("guardrail_absolute", "guardrail_relative")
        }
        score["guardrail_legacy"]["M0_60s_qualified"] = score["metrics"][
            "M0_60s_qualified"
        ]
    score["guardrail_policy"] = "directional"
    absolute = classified["absolute"]
    score["guardrail_absolute"] = dict(
        absolute["values"],
        evidence_complete=absolute["evidence_complete"],
        passed=absolute["passed"],
    )
    score["guardrail_relative"] = dict(
        classified["relative"], baseline_tags=classified["baseline_tags"]
    )
    score["guardrail_descriptive"] = classified["descriptive"]
    score["metrics"]["M0_60s_qualified"] = qualifies(
        strict_success, elapsed_wall_s, classified["guardrails_passed"]
    )
    score["qualified_task"] = score["metrics"]["M0_60s_qualified"]
    return score


def find_file(directories, relative):
    return next(
        (folder / relative for folder in directories if (folder / relative).is_file()),
        None,
    )


def load_inputs(workspace, current, previous, tag):
    if not tag or Path(tag).name != tag or tag.startswith("."):
        raise ValueError("Invalid run tag")
    score = find_file([current, previous], Path("window_scores") / (tag + ".json"))
    classified = find_file([current, previous], Path("a2") / (tag + ".json"))
    body = find_file(
        [current, previous], Path("repeated_body") / (tag + "_whole_body.json")
    )
    case = next(
        (
            x
            for x in (
                current / "window_inputs" / tag,
                previous / "window_inputs" / tag,
                workspace / ".runtime_tmp" / tag,
            )
            if (x / "baseline/runs" / (tag + ".json")).is_file()
        ),
        None,
    )
    first = find_file(
        [
            current / "repeated_body",
            previous / "repeated_body",
            previous.parent / "612/repeated_body",
            previous.parent / "612/baseline_audit",
        ],
        Path(tag + "_first_free.npz"),
    )
    if any(x is None for x in (score, classified, body, case, first)):
        raise FileNotFoundError(
            f"Missing window score, A2 classification, body, ROS archive or first-free evidence: {tag}"
        )
    return case, score, classified, body, first


def run(workspace, current, previous, tag, pool):
    from compute_fixed_mount_mask import write_json
    from unknown_distance_tracking import measure

    case, score_file, audit_file, body_file, first = load_inputs(
        workspace, current, previous, tag
    )
    score, audit, body = (read(f) for f in (score_file, audit_file, body_file))
    result = classify(score, audit, pool)
    proof = measure(workspace, previous, case, tag, audit, body, first)
    result.update(proof)
    stamp = proof["goal"]["success_elapsed_wall_s"]
    result["qualified_task"] = qualifies(
        proof["goal"]["strict_success"], stamp, result["guardrails_passed"]
    )
    result["legacy"]["qualified_task"] = bool(
        score.get("guardrail_legacy", score["metrics"])["M0_60s_qualified"]
    )
    path = current / "c0" / (tag + ".json")
    write_json(path, result)
    print(
        tag,
        result["guardrails_passed"],
        result["failed_relative"],
        result["unknown_distance"]["replayed_full_grid"]["all_links"]["to_centers_m"],
        result["tracking"]["endpoint_displacement_p99_m"],
        flush=True,
    )
    return result


def export_csv(directory):
    # Several repeat receipts can finish together. Serialize exporting the view of completed JSONs.
    with (directory.parent / ".c0_export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_csv(directory)


def write_csv(directory):
    rows = []
    for path in sorted(directory.glob("*.json")):
        record = read(path)
        row = dict(
            tag=record["tag"],
            scene=record["scene"],
            guardrails_passed=record["guardrails_passed"],
            legacy_within_range=record["legacy"]["within_range"],
            legacy_nondegraded=record["legacy"]["nondegraded"],
            qualified_task=record.get("qualified_task"),
            failed_relative=",".join(record["failed_relative"]),
        )
        row.update(record["absolute"]["values"])
        row.update(
            {name: x["value"] for name, x in record["relative"]["metrics"].items()}
        )
        row.update(record["descriptive"])
        for category, item in record["unknown_distance"]["replayed_full_grid"].items():
            for stat, val in item["to_centers_m"].items():
                row[category + "_unknown_center_" + stat + "_m"] = val
        row.update(
            {
                j + "_tracking_p99_rad": v
                for j, v in record["tracking"]["joint_absolute_error_p99_rad"].items()
            }
        )
        row["endpoint_tracking_p99_m"] = record["tracking"][
            "endpoint_displacement_p99_m"
        ]
        rows.append(row)
    path = directory.parent / "c0_guardrails_tracking.csv"
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", dir=path.parent, delete=False
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(stream.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Round-3 data directory")
    parser.add_argument("--previous", type=Path, help="Immutable round-2 archive")
    parser.add_argument("--tags", nargs="+")
    args = parser.parse_args()
    if os.environ.get(SWITCH) != "true":
        parser.exit(0, SWITCH + " is off.\n")
    workspace = args.workspace.resolve()
    previous = (args.previous or workspace / STUDY / "612_round2").resolve()
    current = (args.output or workspace / STUDY / "612_round3").resolve()
    pool = read(previous / "guardrail_pool.json")
    for tag in args.tags or sorted(
        read(previous / "retention_manifest.json")["windows"]
    ):
        run(workspace, current, previous, tag, pool)
    export_csv(current / "c0")


if __name__ == "__main__":
    main()
