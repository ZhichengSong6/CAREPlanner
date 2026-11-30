"""Check whether post-window frames from the exact same archived bag cover a licensed partial route."""

import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from calibrate_tracking_envelope import sha, save_json
from h4_native_clock import extract
from h4_route_replay import initial_last_seen
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from i4_goal_observations import audit_evidence_timing
from i4_replay_profile import Curve, writing_rows
from j4_causal_exploration import advance_native
from j4_prerequisite_evidence import sample_interior
from oracle_exploration import STUDY, read
from oracle_source_clock import ExposureClock
from slow_motion_attribution import archive_case


def run(root, sources):
    d = root / STUDY / "612_round10"
    parent = d / "j4/baseline"
    out = parent / "extended_recording"
    out.mkdir(exist_ok=True)
    s = Scene(root, "baseline")
    tag = "c617g2empty1retry1"
    source_window = next(v for v in s.map_info["source_windows"] if v["tag"] == tag)
    s.load_source_clock(tag)
    old_path = s.clock_path
    old = read(old_path)
    case, _, _ = archive_case(root, tag)
    acq = next(
        (case / "baseline/fixed/runtime/logs").glob("*/*/run/valid_interval_rays.jsonl")
    )
    with acq.open() as f:
        latest = max(
            r["input_stamp_ns"]
            for l in f
            for r in [json.loads(l)]
            if r.get("status") == "published"
        )
    # The one-nanosecond open interval includes the final source with an equal fused stamp.
    path = out / (tag + ".json")
    if not path.exists():
        extract(root, source_window, out, recording_end_ros_ns=latest + 1)
    data = read(path)
    if (
        data["unmatched_pairs"]
        or data["archive_sha256"] != old["archive_sha256"]
        or data["map_origin_ros_ns"] != old["map_origin_ros_ns"]
    ):
        raise ValueError("Unmatched raw or transformed packet in extended clock")
    known = {
        (e["head"], e["physical_stamp_ns"], e["fused_stamp_ns"], e["input_sha256"])
        for e in data["head_source_identities"]
    }
    if any(
        (e["head"], e["physical_stamp_ns"], e["fused_stamp_ns"], e["input_sha256"])
        not in known
        for e in old["head_source_identities"]
    ):
        raise ValueError("Extended clock did not preserve all original identities")
    s.clock_path = path
    s.tick = data
    s.clock = ExposureClock(data["cycle_seconds"], data["head_exposure_seconds"])
    s.clock_identity = {
        (r["head"], r["relative_ns"]): r for r in data["head_source_identities"]
    }
    with np.load(d / "j3/baseline/B3/map.npz") as z:
        state = z["state"]
    au = ProfileAudit(
        s, d.parent / "612_round9/i1/g2_measured_brake_envelope.json", "g2"
    )
    aim = np.zeros(len(state), bool)
    aim[[14408, 14409]] = True
    work = []
    u = out / "result.json"
    if u.exists():
        work = read(u)["schedules"]
    for name in sources:
        file = parent / name / "curve.json.gz"
        with gzip.open(file, "rt") as f:
            motion = json.load(f)
        curve = Curve(motion)
        gr, _, end, changes, rec = advance_native(
            s, motion["segments"], 0.0, state, initial_last_seen(s), aim
        )
        audit_evidence_timing(au, motion["segments"], state, 0.0, changes)
        found = {}
        for cell in (14408, 14409):
            event = next(
                (
                    x
                    for x in rec["fused_packets_with_state_changes"]
                    if cell in x["free"]
                    and x["source_clock_cycle"] == 0
                    and (x["fused_stamp_ns"] - data["map_origin_ros_ns"]) * 1.0e-9
                    <= data["cycle_seconds"]
                ),
                None,
            )
            if event is None:
                continue
            q = curve.sample([event["physical_s"]])[0][0]
            b, h = s.optics.frames(q[None])
            pixels = [
                p for p in writing_rows(s, b[0], h[0, event["head"]], cell) if p["free"]
            ]
            if not pixels:
                raise ValueError("Target changed without a genuine native sample")
            still_q = curve.final
            body, headframes = s.optics.frames(still_q[None])
            still_hits = [
                v
                for v in writing_rows(s, body[0], headframes[0, event["head"]], cell)
                if v["free"]
            ]
            valid_hold_frames = [
                e
                for e in data["head_source_identities"]
                if e["head"] == event["head"]
                and e["relative_ns"] * 1e-9 >= curve.total
                and e["fused_stamp_ns"] <= data["window_end_ros_ns"]
            ]
            found[cell] = dict(
                first_fused_s=event["fused_s"],
                source_stamp_ns=event["physical_stamp_ns"],
                fused_stamp_ns=event["fused_stamp_ns"],
                source_sha256=event["source_sha256"],
                head=event["head"],
                q=q.tolist(),
                native_pixels=pixels,
                first_exposure_geometry=sample_interior(cell, pixels),
                hold_geometry=sample_interior(cell, still_hits),
                same_recording_hold_head_frames=len(valid_hold_frames),
                during_original_benchmark_window=event["fused_stamp_ns"]
                <= old["window_end_ros_ns"],
            )
        work = [w for w in work if w["folder"] != name] + [
            dict(
                folder=name,
                trajectory_sha256=sha(file),
                motion_duration_s=curve.total,
                eight_heads_fused_s=end,
                all_physical_frames_within_the_same_recorded_bag=rec["clock_cycles"]
                == [0],
                first_writes=found,
                prefix_certificates_verified=len(motion["segments"]),
            )
        ]
    save_json(
        u,
        dict(
            source_archive_sha256=data["archive_sha256"],
            original_benchmark_clock_sha256=sha(old_path),
            extended_clock_sha256=sha(path),
            benchmark_duration_s=old["cycle_seconds"],
            recording_duration_s=data["cycle_seconds"],
            post_benchmark_s=data["post_task_clock_s"],
            original_packets=old["unique_raw_and_adapted_pairs"],
            extended_packets=data["unique_raw_and_adapted_pairs"],
            original_head_frames=old["head_counts"],
            extended_head_frames=data["head_counts"],
            schedules=work,
        ),
    )
    print(
        [
            (
                r["folder"],
                {k: c["first_fused_s"] for k, c in r["first_writes"].items()},
                r["all_physical_frames_within_the_same_recorded_bag"],
            )
            for r in work
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--sources", nargs="+", required=True)
    a = p.parse_args()
    run(a.workspace, a.sources)
