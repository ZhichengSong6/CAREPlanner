"""Decompose measured near-static time and join it to the commanded signed trajectory."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np


STUDY = Path("outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff")
CATEGORIES = ("hold", "executing_slow", "executing_tracking_lag", "missing_evidence")


def read(path):
    return json.loads(path.read_bytes())


def messages(archive, name):
    with archive.open("run/" + name + ".csv") as stream:
        for line in stream:
            if line[:1].isdigit():
                stamp, data = line.decode().rstrip().split(",", 1)
                yield (
                    int(stamp),
                    dict(v.split("=", 1) for v in data.split() if "=" in v),
                )


def rows(archive, name):
    with archive.open("run/" + name + ".csv") as stream:
        yield from csv.DictReader(
            line.decode()
            for line in stream
            if line.startswith(b"%time,") or line[:1].isdigit()
        )


def archive_case(root, tag):
    for folder in (
        root / STUDY / "612_round4/d4/window_inputs" / tag,
        root / STUDY / "612_round4/d2/window_inputs" / tag,
        root / STUDY / "612_round3/window_inputs" / tag,
        root / STUDY / "612_round2/window_inputs" / tag,
        root / ".runtime_tmp" / tag,
        root / STUDY / "612_round7/baseline/window_inputs" / tag,
        root / STUDY / "612_round7/g2/window_inputs" / tag,
    ):
        run = folder / "baseline/fixed/runtime"
        files = list(run.glob("*live_" + tag + ".zip"))
        if len(files) == 1:
            return (
                folder,
                files[0],
                run / "outputs/cdf_model_ab" / (tag + "_observation.jsonl"),
            )
    raise FileNotFoundError("Missing original archive " + tag)


def run_scene(case, tag):
    record = read(case / "baseline/runs" / (tag + ".json"))
    return {"baseline": "empty", "height_clutter": "clutter"}[record["configuration"]]


def as_number(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def stream_lookup(stamps, t):
    idx = np.searchsorted(stamps, t, side="right") - 1
    return np.maximum(idx, 0), (idx >= 0) & (
        t - stamps[np.maximum(idx, 0)] <= 0.0500001
    )


def classify(velocity, tracker_sources, tracker_states, tracker_ok, ref_speed, ref_ok):
    quiet = velocity <= 0.01
    # The explicit external hold command overrides the internal position-following state.
    hold = (tracker_states == "HOLD") | np.char.endswith(
        tracker_sources.astype(str), "_hold"
    )
    active = (tracker_sources == "active_trajectory") & (tracker_states == "EXECUTING")
    result = np.full(len(quiet), "motion", dtype="U26")
    result[quiet] = "missing_evidence"
    result[quiet & tracker_ok & hold] = "hold"
    result[quiet & tracker_ok & active & ref_ok & (ref_speed <= 0.01)] = (
        "executing_slow"
    )
    result[quiet & tracker_ok & active & ref_ok & (ref_speed > 0.01)] = (
        "executing_tracking_lag"
    )
    return result


def sample(step, start, duration, anchors, joints, tracker, command, segments):
    edges = np.linspace(0, duration, 1 + int(np.ceil(duration / step)))
    sim_edges = start + np.interp(edges, anchors[:, 0], anchors[:, 1])
    t = (sim_edges[1:] + sim_edges[:-1]) / 2
    weight = np.diff(edges)
    v = np.max(
        [abs(np.interp(t, joints[:, 0], col)) for col in joints[:, 8:15].T], axis=0
    )
    ix, tok = stream_lookup(tracker["t"], t)
    ir, rok = stream_lookup(command[:, 0], t)
    idn = tracker["id"][ix]
    phase = tracker["phase"][ix] + t - tracker["t"][ix]
    source, state = tracker["source"][ix], tracker["state"][ix]
    labels = classify(v, source, state, tok, command[ir, 1], rok)
    slow = labels == "executing_slow"
    pre = np.asarray([segments.get(int(key), {}).get("prefix", np.nan) for key in idn])
    brake = np.asarray(
        [segments.get(int(key), {}).get("brake_s", np.nan) for key in idn]
    )
    periods = np.full(len(phase), "unknown", dtype="U24")
    known = np.isfinite(pre)
    periods[known & (phase < np.nan_to_num(pre))] = "task_prefix"
    tail = known & (phase >= np.nan_to_num(pre)) & np.isfinite(brake)
    stop = np.nan_to_num(pre) + np.nan_to_num(brake)
    periods[tail & (phase < stop)] = "certified_brake"
    periods[tail & (phase >= stop)] = "certified_hold_tail"
    exposure = float(
        weight[
            (labels != "motion")
            & tok
            & (state == "EXECUTING")
            & np.char.endswith(source.astype(str), "_hold")
        ].sum()
    )
    m2 = float(weight[labels != "motion"].sum())
    stats = {n + "_s": float(weight[labels == n].sum()) for n in CATEGORIES}
    stats.update(
        M2_s=m2,
        external_hold_while_tracker_executing_s=exposure,
        missing_tracker_s=float(weight[(labels == "missing_evidence") & ~tok].sum()),
        stale_reference_while_executing_s=float(
            weight[(labels == "missing_evidence") & tok & ~rok].sum()
        ),
        samples=len(labels),
        transitions=int(np.sum(labels[:-1] != labels[1:])),
        slow_task_prefix_s=float(weight[slow & (periods == "task_prefix")].sum()),
        slow_brake_or_hold_tail_s=float(
            weight[
                slow & np.isin(periods, ["certified_brake", "certified_hold_tail"])
            ].sum()
        ),
        slow_certified_brake_s=float(
            weight[slow & (periods == "certified_brake")].sum()
        ),
        slow_certified_hold_tail_s=float(
            weight[slow & (periods == "certified_hold_tail")].sum()
        ),
        slow_unknown_phase_s=float(weight[slow & (periods == "unknown")].sum()),
    )
    spell_rows = []
    if step == 0.01:
        changes = (
            (labels[1:] != labels[:-1])
            | (idn[1:] != idn[:-1])
            | (periods[1:] != periods[:-1])
        )
        boundaries = np.r_[0, np.flatnonzero(changes) + 1, len(t)]
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            if labels[a] == "motion":
                continue
            st = int(idn[a])
            meta = segments.get(st, {})
            spell_rows.append(
                dict(
                    category=str(labels[a]),
                    start_wall_s=edges[a],
                    end_wall_s=edges[b],
                    wall_s=edges[b] - edges[a],
                    first_ros_s=t[a],
                    last_ros_s=t[b - 1],
                    execution_stamp_ns=st,
                    raw_stamp_ns=meta.get("raw"),
                    phase=str(periods[a]),
                    peak_measured_rad_s=float(v[a:b].max()),
                    peak_command_rad_s=float(command[ir[a:b], 1].max())
                    if rok[a:b].all()
                    else None,
                )
            )
    return stats, spell_rows


def observed_references(tracker, command, segments):
    """Use the actual command topic. Resolve the owner on both sides of non-exact samples."""
    t = command[:, 0]
    old, recent = stream_lookup(tracker["t"], t)
    new = np.searchsorted(tracker["t"], t)
    exists = new < len(tracker["t"])
    new = np.minimum(new, len(tracker["t"]) - 1)
    a = (tracker["source"] == "active_trajectory") & (tracker["state"] == "EXECUTING")
    identified = (
        recent
        & a[old]
        & exists
        & a[new]
        & (tracker["t"][new] - t <= 0.0500001)
        & (tracker["id"][old] == tracker["id"][new])
    )
    records = []
    for key, meta in segments.items():
        matching = recent & a[old] & (tracker["id"][old] == key)
        exact = matching & identified
        age = tracker["phase"][old] + t - tracker["t"][old]
        inside = exact & (age < meta["prefix"])
        records.append(
            dict(
                execution_stamp_ns=key,
                raw_stamp_ns=meta["raw"],
                issued_samples_bracketed=int(exact.sum()),
                issued_samples_owner_boundary=int((matching & ~exact).sum()),
                issued_peak_rad_s=float(command[exact, 1].max())
                if exact.any()
                else None,
                issued_prefix_peak_rad_s=float(command[inside, 1].max())
                if inside.any()
                else None,
            )
        )
    return records


def native_messages(path):
    if path.is_file():
        source = gzip.open(path, "rt") if path.suffix == ".gz" else path.open()
        with source as f:
            for line in f:
                kind, vals = line.rstrip().split("] ", 1)
                yield (
                    kind.lstrip("["),
                    dict(v.split("=", 1) for v in vals.split() if "=" in v),
                )


def capture_native(case, tag, dest):
    run = case / "baseline/fixed/runtime/outputs/cdf_model_ab"
    lines = set()
    for p in (run / (tag + "_ros_logs")).glob("*/rosout.log*"):
        if p.parent.name == "latest" or not p.is_file():
            continue
        with p.open(errors="replace") as f:
            for line in f:
                message = line.partition("] [topics: ")[2].partition("] ")[2].strip()
                if message.startswith(
                    ("[SLOW_MOTION_SOLVE]", "[SLOW_MOTION_RAW]", "[SLOW_MOTION_QUERY]")
                ):
                    lines.add(message)
    if not lines:
        raise ValueError("Missing native D2 records for " + tag)
    with gzip.open(dest, "wt") as f:
        f.writelines(v + "\n" for v in sorted(lines))


def write_csv(path, records):
    with path.open("w", newline="") as f:
        names = list(dict.fromkeys(k for row in records for k in row))
        if not names:
            return
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(records)


def analyze(root, out, tag, prior=None):
    from audit_original_window_time import clock_anchors, joint_samples

    case, archive, trace = archive_case(root, tag)
    with ZipFile(archive) as z:
        bounds = json.loads(z.read("run/goal_stop_status.json"))["benchmark_window"]
        start, duration = (
            bounds["start_ros_s"],
            bounds["end_monotonic_s"] - bounds["start_monotonic_s"],
        )
        obs = [
            e
            for e in (json.loads(line) for line in trace.open())
            if bounds["start_monotonic_s"]
            <= e["monotonic_s"]
            <= bounds["end_monotonic_s"]
            and start <= e["ros_s"] <= bounds["end_ros_s"]
        ]
        anchors, base = clock_anchors(z, obs, bounds)
        joints = joint_samples(z)
        tr = sorted(
            (
                int(d["sample_ros_ns"]) * 1e-9,
                d["source"],
                d.get("execution_state", ""),
                int(d["execution_stamp_ns"]),
                float(d["phase_s"]),
            )
            for _, d in messages(z, "tracker_summary")
        )
        tracker = {
            k: np.asarray(v)
            for k, v in zip(("t", "source", "state", "id", "phase"), zip(*tr))
        }
        cmd = {}
        for row in rows(z, "low_level_reference_state"):
            cmd[int(row["field.header.stamp"])] = max(
                abs(float(row["field.velocity" + str(j)])) for j in range(7)
            )
        command = np.asarray([(t * 1e-9, v) for t, v in sorted(cmd.items())])
        segments = {}
        for _, d in messages(z, "verification_outcome"):
            if d.get("result") == "safe" and d.get("committed") == "1":
                key = int(d["execution_stamp_ns"])
                raw = int(d["raw_candidate_stamp_ns"])
                if key in segments and segments[key]["raw"] != raw:
                    raise ValueError("Conflicting execution identity")
                prefix_field = (
                    "cycle_recovery_prefix_s"
                    if d["verification_view"] == "repair_prefix_brake_hold"
                    else "task_execution_prefix_s"
                )
                segments[key] = {
                    "raw": raw,
                    "prefix": float(d[prefix_field]),
                    "brake_s": float(d["brake_duration_s"]),
                }
        write_csv(
            out / (tag + "_issued_reference_per_execution.csv"),
            observed_references(tracker, command, segments),
        )
        main, spells = sample(
            0.01, start, duration, anchors, joints, tracker, command, segments
        )
        fine, _ = sample(
            0.002, start, duration, anchors, joints, tracker, command, segments
        )
        primary, _ = sample(
            0.01, start, duration, base, joints, tracker, command, segments
        )
    for s in spells:
        s["tag"] = tag
    native = out / (tag + "_native.log.gz")
    if tag.startswith("c614d2") and not native.is_file():
        previous = root / STUDY / "612_round4/d2" / native.name
        if previous.is_file() and previous.resolve() != native.resolve():
            import shutil

            shutil.copy2(previous, native)
        else:
            capture_native(case, tag, native)
    main.update(
        tag=tag,
        scene=run_scene(case, tag),
        window_wall_s=duration,
        historical_M2_s=prior,
        delta_original_M2_s=main["M2_s"] - prior if prior is not None else None,
        M2_grid_2ms_minus_10ms_s=fine["M2_s"] - main["M2_s"],
        M2_alt_clock_minus_primary_s=primary["M2_s"] - main["M2_s"],
        max_class_grid_delta_s=max(
            abs(fine[k + "_s"] - main[k + "_s"]) for k in CATEGORIES
        ),
        max_class_alt_clock_delta_s=max(
            abs(primary[k + "_s"] - main[k + "_s"]) for k in CATEGORIES
        ),
        measured_max_gap_ros_s=float(np.max(np.diff(joints[:, 0]))),
        reference_max_gap_ros_s=float(np.max(np.diff(command[:, 0]))),
        tracker_max_gap_ros_s=float(np.max(np.diff(tracker["t"]))),
    )
    if abs(main["M2_s"] - sum(main[c + "_s"] for c in CATEGORIES)) > 1e-7:
        raise ValueError("Nonexclusive M2 classes")
    (out / (tag + "_categories.json")).write_text(json.dumps(main, indent=2) + "\n")
    write_csv(out / (tag + "_near_static_intervals.csv"), spells)
    return main


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("tags", nargs="*")
    a = p.parse_args()
    root = a.workspace.resolve()
    output = a.output.resolve()
    sys.path.insert(
        0,
        str(
            root
            / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
        ),
    )
    output.mkdir(exist_ok=True, parents=True)
    with (root / STUDY / "612_round3/round3_windows.csv").open() as f:
        originals = {r["tag"]: float(r["M2_static_s"]) for r in csv.DictReader(f)}
    for tag in a.tags or originals.keys():
        x = analyze(root, output, tag, originals.get(tag))
        print(tag, *(round(x[c + "_s"], 3) for c in CATEGORIES), flush=True)


if __name__ == "__main__":
    main()
