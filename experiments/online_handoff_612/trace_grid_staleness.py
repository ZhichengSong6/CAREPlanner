"""Attribute aged stop inputs to measured native mapper, transport, and tracker intervals."""

import argparse
import gzip
from collections import Counter
import os
from pathlib import Path
import re
import struct
from zipfile import ZipFile

import numpy as np
from audit_mount_envelope import open_bag
from monitor_grid_replay import GRID
from observation_gain import STUDY, read, sha, write
from score_tracking_stops import event_window_ns, joined_stop_events
from slow_motion_attribution import write_csv

STAGE = re.compile(
    r"\[TRACKING_GRID_STAGE\]\s+source_ns=(\d+)\s+revision=(\d+)\s+entered_mono_ns=(\d+)\s+acquired_mono_ns=(\d+)\s+send_mono_ns=(\d+)"
)
NS_MS = 1e6
MAX_AGE = 100_000_000


def grid_series(log):
    rows = sorted(
        set(tuple(map(int, r)) for r in STAGE.findall(log)), key=lambda r: r[2]
    )
    # Multi-process roslaunch stdout can interleave inside a numeric value.
    # Canonical ROSOUT and the independent bag sequence supply complete records.
    rows = [r for r in rows if r[2] <= r[3] <= r[4]]
    if any(a[-1] > b[2] for a, b in zip(rows, rows[1:])):
        raise ValueError(
            "Concurrent tracking grid materializations require another causal join"
        )
    return [
        dict(source_ns=s, revision=r, entered_ns=e, acquired_ns=a, send_ns=p)
        for s, r, e, a, p in rows
    ]


def intervals(rows):
    for i, item in enumerate(rows):
        enter, acquire, send = (
            item[k] for k in ("entered_ns", "acquired_ns", "send_ns")
        )
        yield enter, acquire, "waiting_for_map_query_mutex"
        yield acquire, send, "materializing_native_cell_states"
        if i + 1 < len(rows):
            yield send, rows[i + 1]["entered_ns"], "after_send_until_next_callback"


def analyze_one(st, rows):
    out = dict(execution_stamp_ns=st["execution_stamp_ns"], source_event=st)
    if not all(
        x in st
        for x in (
            "decision_ros_ns",
            "decision_mono_ns",
            "grid_stamp_ns",
            "grid_rx_mono_ns",
        )
    ):
        return dict(out, classification="incomplete_stop_trace")
    t = st["decision_mono_ns"]
    tr = st["decision_ros_ns"]
    source = st["grid_stamp_ns"]
    received = st["grid_rx_mono_ns"]
    selected = [
        r for r in rows if r["source_ns"] == source and r["send_ns"] <= received
    ]
    if not selected or len(selected) != 1:
        return dict(
            out,
            classification="ambiguous_or_missing_selected_grid_publisher",
            qualified_publisher_rows=selected,
        )
    sel = selected[0]
    if received > t:
        raise ValueError("Stop decision predates its latched receipt")
    age = (tr - source) / NS_MS
    if age <= 100.0 and st["reason"] == "map_stale":
        raise ValueError(
            "Source and decision ROS clocks contradict native stale result"
        )
    fresh_published = [
        r
        for r in rows
        if tr - MAX_AGE <= r["source_ns"] <= tr and sel["send_ns"] < r["send_ns"] <= t
    ]
    future = next((r for r in rows if r["send_ns"] > t), None)
    which = next((name for a, b, name in intervals(rows) if a <= t < b), None)
    pieces = Counter()
    for a, b, name in intervals(rows):
        overlap = min(t, b) - max(sel["acquired_ns"], a)
        if overlap > 0:
            pieces[name] += overlap / NS_MS
    # Missing full source rows (truncated stdout) can make after-send gaps look too long. Require
    # independent monotonic ordering and adjacent source-header corroboration before promotion.
    out.update(
        map_age_ros_ms=age,
        selected_grid=sel,
        old_source_to_send_wall_ms=(sel["send_ns"] - sel["acquired_ns"]) / NS_MS,
        old_send_to_tracker_rx_wall_ms=(received - sel["send_ns"]) / NS_MS,
        old_tracker_rx_to_decision_wall_ms=(t - received) / NS_MS,
        old_source_to_decision_wall_ms=(t - sel["acquired_ns"]) / NS_MS,
        time_after_first_fresh_publish_call_wall_ms=(t - fresh_published[0]["send_ns"])
        / NS_MS
        if fresh_published
        else None,
        fresh_publish_calls_before_stop=len(fresh_published),
        first_fresh_publish_before_stop=fresh_published[0] if fresh_published else None,
        next_publish=future,
        mapper_phase_at_decision=which,
        mapper_wall_occupation_ms=dict(pieces),
        nearby_source_rows=[
            r
            for r in rows
            if sel["entered_ns"] - 50_000_000 <= r["send_ns"] <= t + 150_000_000
        ],
    )
    if st["reason"] != "map_stale":
        return dict(out, classification="different_native_trigger")
    if fresh_published:
        return dict(
            out,
            classification="fresh_publish_invoked_but_not_latched",
            evidence="A genuinely fresh source was taken and handed to ROS before the decision, while the tracker latched an older pointer. Following the call through transport and callback scheduling requires an additional receipt.",
        )
    if not pieces or not future or not which:
        return dict(out, classification="unresolved_mapper_trace_boundary")
    dominant = max(pieces, key=pieces.get)
    # If the first subsequent native source was already taken and fresh, distinguish grid materialization.
    cause = (
        "fresh_snapshot_in_materialization"
        if which == "materializing_native_cell_states"
        and future["acquired_ns"] <= t
        and tr - MAX_AGE <= future["source_ns"] <= tr
        else "no_fresh_publication_dominant_" + dominant
    )
    return dict(
        out,
        classification=cause,
        dominant_recorded_mapper_phase=dominant,
        evidence="No fresh publication invocation is recorded before the stop. Occupation partitions the old source-to-decision time in one monotonic clock. The after-send interval includes ROS publish, its logging and timer callback scheduling.",
    )


def packet_headers(payload):
    headers = {}
    with open_bag(payload) as bag:
        if GRID not in bag.get_type_and_topic_info().topics:
            return headers
        for _, raw, _ in bag.read_messages(topics=[GRID], raw=True):
            seq, sec, nsec = struct.unpack_from("<III", raw[1])
            t = sec * 10**9 + nsec
            if seq in headers and headers[seq] != t:
                raise ValueError(
                    "Mapper grid publication sequence reused across native stamps"
                )
            headers[seq] = t
    return headers


def confirm_publisher_coverage(d, rows, headers):
    if d["source_event"]["reason"] != "map_stale" or "selected_grid" not in d:
        return
    event = d["source_event"]
    seq = event.get("grid_seq")
    future = d["next_publish"]
    candidates = (
        []
        if not future
        else [k for k, v in headers.items() if v == future["source_ns"] and k >= seq]
    )
    complete = False
    if len(candidates) == 1 and headers.get(seq) == event["grid_stamp_ns"]:
        through = candidates[0]
        native = [
            r["source_ns"]
            for r in rows
            if d["selected_grid"]["send_ns"] <= r["send_ns"] <= future["send_ns"]
        ]
        captured = [headers.get(i) for i in range(seq, through + 1)]
        complete = native == captured
        d["bag_seq_span"] = [seq, through]
        d["independent_grid_header_gaps"] = sum(x is None for x in captured)
        d["recorded_publisher_events_in_span"] = len(native)
    d["complete_independent_publication_coverage"] = complete
    if not complete and d.get("fresh_publish_calls_before_stop") == 0:
        d["observed_partial_trace_class"] = d["classification"]
        d["classification"] = "unresolved_incomplete_grid_publication_sequence"


def native_rosout(runtime, tag):
    files = sorted(
        (runtime / "outputs/cdf_model_ab" / (tag + "_ros_logs")).glob("*/rosout.log*")
    )
    markers = ("[TRACKING_GRID_STAGE]", "[TRACKING_STOP_SWEEP]")
    text = {m: [] for m in markers}
    for p in files:
        with p.open(errors="replace") as stream:
            for line in stream:
                for m in markers:
                    if m in line:
                        text[m].append(line.split(m, 1)[1].rstrip())
    return files, {
        m: "".join(m + line + "\n" for line in lines) for m, lines in text.items()
    }


def calc(root, phase, tag, live=False):
    out = root / STUDY / "612_round6/f3/grid_traces"
    d = root / ".runtime_tmp" / tag
    runtime = d / "baseline/fixed/runtime"
    record = d / "baseline/runs" / (tag + ".json")
    ar = list(runtime.glob("*RESULT*.zip"))
    headers = {}
    rec = read(record) if record.is_file() else {}
    if rec.get("status") == "ERROR_OR_CONTACT_ABORT" and not rec.get("result", {}).get(
        "benchmark_window", {}
    ).get("valid"):
        unavailable = dict(
            tag=tag,
            phase=phase,
            sources=dict(
                armed=False, record=str(record), sha256=sha(record.read_bytes())
            ),
            arm_status=rec["status"],
            stops=[],
            classified={},
            source_rows=0,
        )
        write(out / "unarmed" / (tag + ".json"), unavailable)
        return unavailable
    if len(ar) == 1 and rec.get("result", {}).get("archive_sha256"):
        if rec["actual_environment"].get("CARE_TRACKING_INPUT_TRACE") != "true":
            raise ValueError("Native trace switch inactive")
        if not rec["result"]["benchmark_window"]["valid"]:
            raise ValueError("Benchmark did not arm")
        if sha(ar[0].read_bytes()) != rec["result"]["archive_sha256"]:
            raise ValueError("Mismatched recording identity")
        with ZipFile(ar[0]) as z:
            headers = packet_headers(z.read("run/geometry_observations.bag"))
            mapper = z.read("logs/controlled.log").decode(errors="replace")
            tracker = z.read("logs/low_level_tracker.log").decode(errors="replace")
        w = rec["result"]["benchmark_window"]
        bounds = (w["start_ros_ns"], w["end_ros_ns"])
        proven = dict(
            archive_sha256=rec["result"]["archive_sha256"],
            armed=True,
            record=str(record),
            tracker_file="logs/low_level_tracker.log",
            mapper_file="logs/controlled.log",
        )
    elif live:
        folder = d / "scratch" / "packing" / ("phase_e_goal_014_live_" + tag) / "run"
        if not (folder / "controlled.log").is_file():
            return None
        mapper = (folder / "controlled.log").read_text(errors="replace")
        tracker = (
            (folder / "low_level_tracker.log").read_text(errors="replace")
            if (folder / "low_level_tracker.log").is_file()
            else ""
        )
        bounds = (0, 2**63 - 1)
        proven = dict(armed=None, source_dir=str(folder))
        finished = list(
            (d / "scratch").glob("careplanner_c5_bundle.*/run/goal_stop_status.json")
        )
        if finished:
            win = read(finished[0]).get("benchmark_window", {})
            if win.get("valid") and win.get("end_ros_ns"):
                bounds = (win["start_ros_ns"], win["end_ros_ns"])
                proven["goal_window_finished"] = True
    else:
        return None
    files, native = native_rosout(runtime, tag)
    mapper = native["[TRACKING_GRID_STAGE]"] or mapper
    # The ROSOUT topics, source and line metadata are per-node and cannot interleave.
    # Archive stdout only fills events that have no independent ROSOUT record.
    all_stops = joined_stop_events(tracker, native["[TRACKING_STOP_SWEEP]"])
    if proven["armed"]:
        evidence = out / "native_rosout" / (tag + ".txt.gz")
        evidence.parent.mkdir(parents=True, exist_ok=True)
        extracted = native["[TRACKING_GRID_STAGE]"] + native["[TRACKING_STOP_SWEEP]"]
        with gzip.open(evidence, "wt") as stream:
            stream.write(extracted)
        proven["native_rosout"] = [
            dict(file=str(p.relative_to(root)), sha256=sha(p.read_bytes()))
            for p in files
        ]
        proven["retained_stage_messages"] = dict(
            file=str(evidence.relative_to(root)),
            uncompressed_sha256=sha(extracted.encode()),
        )
    stages = grid_series(mapper)
    stops = [e for e in all_stops if bounds[0] <= event_window_ns(e) <= bounds[1]]
    win_rows = [r for r in stages if bounds[0] <= r["source_ns"] <= bounds[1]]
    quant = {}
    for name, x in {
        "lock_ms": [(r["acquired_ns"] - r["entered_ns"]) / NS_MS for r in win_rows],
        "materialize_ms": [(r["send_ns"] - r["acquired_ns"]) / NS_MS for r in win_rows],
        "between_callbacks_including_publish_ms": [
            (y["entered_ns"] - x["send_ns"]) / NS_MS
            for x, y in zip(win_rows, win_rows[1:])
        ],
        "source_ros_gap_ms": [
            (y["source_ns"] - x["source_ns"]) / NS_MS
            for x, y in zip(win_rows, win_rows[1:])
        ],
    }.items():
        quant[name] = (
            dict(
                n=len(x),
                p50=np.percentile(x, 50),
                p90=np.percentile(x, 90),
                p99=np.percentile(x, 99),
                max=max(x),
            )
            if x
            else dict(n=0)
        )
    cases = [analyze_one(st, stages) for st in stops]
    if proven["armed"]:
        for case in cases:
            confirm_publisher_coverage(case, stages, headers)

    results = dict(
        tag=tag,
        phase=phase,
        sources=proven,
        window_ros_ns=bounds,
        source_rows=len(win_rows),
        independent_grid_headers=len(headers),
        distinct_mapper_versions=len({r["revision"] for r in win_rows}),
        timing=quant,
        stops=cases,
        out_of_window=[
            e for e in all_stops if not bounds[0] <= event_window_ns(e) <= bounds[1]
        ],
        map_stale_count=sum(e["reason"] == "map_stale" for e in stops),
        classified=dict(Counter(r["classification"] for r in cases)),
    )
    if proven["armed"]:
        write(out / (tag + ".json"), results)
        overview = []
        for p in sorted(out.glob("c616*.json")):
            e = read(p)
            for s in e["stops"]:
                overview.append(
                    dict(
                        tag=e["tag"],
                        phase=e["phase"],
                        execution_stamp_ns=s["execution_stamp_ns"],
                        reason=s["source_event"]["reason"],
                        decision_ros_ns=s["source_event"].get("decision_ros_ns"),
                        classification=s["classification"],
                        age_ros_ms=s.get("map_age_ros_ms"),
                        selected_materialize_ms=s.get("old_source_to_send_wall_ms"),
                        selected_delivery_ms=s.get("old_send_to_tracker_rx_wall_ms"),
                        selected_rx_to_decision_ms=s.get(
                            "old_tracker_rx_to_decision_wall_ms"
                        ),
                        fresh_publish_calls=s.get("fresh_publish_calls_before_stop"),
                        **s.get("mapper_wall_occupation_ms", {}),
                    )
                )
        write_csv(out / "stop_inputs.csv", overview)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--stage", choices=("f2", "f3"), required=True)
    p.add_argument("--live", action="store_true")
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    if os.environ.get("CARE_STOP_CAUSE_AUDIT") != "true":
        p.error("Set CARE_STOP_CAUSE_AUDIT=true for offline scoring")
    for tag in a.tags:
        x = calc(a.workspace.resolve(), a.stage, tag, a.live)
        if x:
            print(tag, x["sources"], x["classified"], x.get("timing", {}), flush=True)
