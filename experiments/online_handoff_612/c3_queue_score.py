"""Measure GCDF admission on both clocks and compare hold time with a matched B4 run."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from audit_mount_envelope import open_bag
from c1_hold_timeline import armed_bounds, fields, read

TOPIC = "/care_planner/final_gcdf/priority_timing"


def percentiles(values):
    if not values:
        return dict(n=0, p50=None, p90=None, p99=None, max=None)
    p = np.percentile(values, [50, 90, 99])
    return dict(
        n=len(values),
        p50=float(p[0]),
        p90=float(p[1]),
        p99=float(p[2]),
        max=max(values),
    )


def totals(records, start, end):
    groups = defaultdict(list)
    seen = set()
    crossing = Counter()
    for r in records:
        t0, t1 = (int(r[k]) for k in ("enqueued_ros_ns", "end_ros_ns"))
        if t1 < start or t0 >= end:
            continue
        if t0 < start or t1 > end:
            crossing[r["channel"]] += 1
            continue
        k = (r["seq"], r["channel"])
        if k in seen:
            raise ValueError("duplicated native GCDF transaction " + str(k))
        seen.add(k)
        groups[r["channel"]].append(r)
    result = {}
    for kind in ("final", "execution", "local", "view_preview"):
        quantities = defaultdict(list)
        owner = []
        inconsistent = 0
        failure = 0
        for r in groups[kind]:
            ids = [
                int(r[k])
                for k in (
                    "enqueued_ros_ns",
                    "ready_ros_ns",
                    "start_ros_ns",
                    "end_ros_ns",
                )
            ]
            if not ids == sorted(ids):
                inconsistent += 1
                continue
            if r["success"] != "1":
                failure += 1
            for key in (
                "prepare_wall_ms",
                "wait_wall_ms",
                "gpu_wall_ms",
                "queued_before",
                "active_before",
                "queued_at_start",
            ):
                quantities[key].append(float(r[key]))
            for ix, key in enumerate(("prepare_sim_ms", "wait_sim_ms", "gpu_sim_ms")):
                quantities[key].append((ids[ix + 1] - ids[ix]) / 1e6)
            quantities["reserve_to_gpu_start_wall_ms"].append(
                float(r["prepare_wall_ms"]) + float(r["wait_wall_ms"])
            )
            quantities["reserve_to_gpu_start_sim_ms"].append((ids[2] - ids[0]) / 1e6)
            if "anchor_received_ros_ns" in r:
                quantities["anchor_callback_to_reservation_sim_ms"].append(
                    (ids[0] - int(r["anchor_received_ros_ns"])) / 1e6
                )
                quantities["anchor_callback_to_reservation_wall_ms"].append(
                    float(r["anchor_dispatch_wall_ms"])
                )
            if "transport_enqueued_ros_ns" in r:
                quantities["service_callback_queue_sim_ms"].append(
                    (ids[0] - int(r["transport_enqueued_ros_ns"])) / 1e6
                )
                quantities["service_callback_queue_wall_ms"].append(
                    float(r["transport_wait_wall_ms"])
                )
                quantities["service_callback_queue_before"].append(
                    int(r["transport_queued_before"])
                )
            owner.append(
                dict(
                    seq=int(r["seq"]),
                    anchor_stamp_ns=int(r["anchor_stamp_ns"]),
                    pairs=int(r["pairs"]),
                    sim_stamps_ns=ids,
                )
            )
        keys = (
            "prepare_wall_ms",
            "prepare_sim_ms",
            "wait_wall_ms",
            "wait_sim_ms",
            "gpu_wall_ms",
            "gpu_sim_ms",
            "reserve_to_gpu_start_wall_ms",
            "reserve_to_gpu_start_sim_ms",
            "queued_before",
            "active_before",
            "queued_at_start",
            "service_callback_queue_before",
            "service_callback_queue_wall_ms",
            "service_callback_queue_sim_ms",
            "anchor_callback_to_reservation_wall_ms",
            "anchor_callback_to_reservation_sim_ms",
        )
        result[kind] = dict(
            submitted_complete=len(groups[kind]),
            uncounted_cross_boundary=crossing[kind],
            clock_discontinuities=inconsistent,
            worker_failures=failure,
            distribution={k: percentiles(quantities[k]) for k in keys},
            owners=owner,
        )
    return result


def paired_hold(new, control):
    if not new or not control:
        return dict(pass_q3=None, delta_sim_s=None, reason="matching C1 pair required")
    a, b = (r["exclusive_sim_s"]["gcdf_review"] for r in (new, control))

    # Unknown hold may also have belonged to GCDF. Retain the Q1 coverage and
    # propagate those seconds to an explicit per-seed difference interval.
    def uncert(r):
        return (
            max(0, r["hold_sim_s"] - r["assigned_known_sim_s"])
            + r["missing_motion_or_tracker_possible_hold_s"]
        )

    lo = a - b - uncert(control)
    hi = a - b + uncert(new)
    return dict(
        new_gcdf_hold_sim_s=a,
        b4_gcdf_hold_sim_s=b,
        delta_sim_s=a - b,
        possible_delta_sim_s=[lo, hi],
        matched_final_review_exposure=[
            new.get("final_gcdf_bracketed_stages"),
            control.get("final_gcdf_bracketed_stages"),
        ],
        pass_q3=False
        if lo > 1.0
        else True
        if hi <= 1.0
        and new.get("final_gcdf_bracketed_stages")
        and control.get("final_gcdf_bracketed_stages")
        else None,
    )


def score(root, stage, tag, c1out, paired, output):
    case = stage / "window_inputs" / tag
    if not case.exists():
        case = root / ".runtime_tmp" / tag
    rt = case / "baseline/fixed/runtime"
    window = armed_bounds(stage, tag, read(case / "baseline/runs" / (tag + ".json")))
    bags = list(rt.glob("outputs/*/*live_" + tag + "/run/geometry_observations.bag"))
    if bags:
        import rosbag

        bag = rosbag.Bag(str(bags[0]))
    else:
        with ZipFile(next(rt.glob("*live_" + tag + ".zip"))) as z:
            bag = open_bag(z.read("run/geometry_observations.bag"))
    with bag:
        data = [fields(m.data) for _, m, _ in bag.read_messages(topics=[TOPIC])]
    source = c1out / tag / "summary.json"
    matched = c1out / paired / "summary.json" if paired else None
    result = dict(
        tag=tag,
        queue=totals(data, int(window["start_ros_ns"]), int(window["end_ros_ns"])),
        hold=paired_hold(
            read(source) if source.is_file() else None,
            read(matched) if matched and matched.is_file() else None,
        ),
        denominator="Completed native worker transactions contained in the armed simulation window. Empty safe batches use no GPU. Final/handoff and actual execution and local plans use the original single callback thread. Bulk preview middleware queue and native GPU reservations are measured separately; transport before the native anchor callback is outside the measured urgent queue.",
    )
    output.mkdir(exist_ok=True, parents=True)
    (output / (tag + ".json")).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("workspace", "stage", "c1", "output"):
        p.add_argument("--" + flag, required=True, type=Path)
    p.add_argument("--b4-tag")
    p.add_argument("tag")
    a = p.parse_args()
    out = score(a.workspace, a.stage, a.tag, a.c1, a.b4_tag, a.output)
    print(out["tag"], out["hold"])
