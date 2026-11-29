"""Report the centre-clearance contract actually used in an archived case014 window."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

from slow_motion_attribution import messages


def penetration_depth(resolution, clearance):
    if not (
        math.isfinite(resolution)
        and resolution > 0
        and math.isfinite(clearance)
        and clearance >= 0
    ):
        raise ValueError("Invalid cell size or physical centre clearance")
    return max(0, resolution / 2 - clearance / math.sqrt(3))


def summarize(trial, tag):
    run = json.loads((trial / "baseline/runs" / (tag + ".json")).read_text())
    runtime = trial / "baseline/fixed/runtime"
    (archive,) = runtime.glob("*live_" + tag + ".zip")
    env = run["actual_environment"]
    if run["status"] != "COMPLETE" or env.get("CARE_TRACKING_SAFETY_MARGIN") != "true":
        raise ValueError("No complete E1 window")
    scheduled = env.get("CARE_SPEED_SCHEDULED_MARGIN") == "true"
    envelope_path = runtime / (
        "tracking_speed_envelope.json" if scheduled else "tracking_envelope.json"
    )
    calibration = json.loads(envelope_path.read_text())
    with ZipFile(archive) as bag:
        window = json.loads(bag.read("run/goal_stop_status.json"))["benchmark_window"]
        lo, hi = window["start_ros_ns"], window["end_ros_ns"]
        counts, floors = {}, {}
        for name in (
            "tracker_summary",
            "candidate_vbc_summary",
            "execution_vbc_summary",
        ):
            samples = [r for t, r in messages(bag, name) if lo <= t <= hi]
            counts[name] = len(samples)
            if scheduled:
                native = [
                    float(r["speed_margin_min_m"])
                    for r in samples
                    if "speed_margin_min_m" in r
                ]
                if native:
                    floors[name] = min(native)
            elif name == "tracker_summary":
                if any(r.get("active") == "1" for r in samples):
                    floors[name] = min(
                        v["tracking_inflation_m"] for v in calibration["links"].values()
                    )
            elif any(r.get("success") == "1" for r in samples):
                floors[name] = min(
                    v["tracking_inflation_m"]
                    for link, v in calibration["links"].items()
                    if link != "link1"
                )
    if not floors:
        raise ValueError("No active geometry query or applied-floor receipt: " + tag)
    minimum = min(floors.values())
    return dict(
        tag=tag,
        resolution_m=0.05,
        policy="unknown_centres_with_tracking_margin",
        min_r_m=minimum,
        max_depth_if_actual_clearance_at_least_r_m=penetration_depth(0.05, minimum),
        source="native cumulative applied minima observed during task"
        if scheduled
        else "frozen constant margin by link and active tracker/selector receipts",
        per_node_min_r_m=floors,
        window_receipt_counts=counts,
        archive_sha256=run["result"]["archive_sha256"],
        calibration_sha256=hashlib.sha256(envelope_path.read_bytes()).hexdigest(),
        evidence="Per-cycle measured safety checks and signed trajectory checks; the geometric depth "
        "bound applies when the actual solid clears every UNKNOWN centre by r. A reference-only "
        "clearance r compensating for tracking error r leaves a physical guarantee of zero clearance.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("tags", nargs="+")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for tag in args.tags:
        result = summarize(args.case_root / tag, tag)
        (args.output / (tag + ".json")).write_text(json.dumps(result, indent=2) + "\n")
