"""Collect prospective F2 coverage and both physical UNKNOWN guards without mixing stage contracts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from calibrate_tracking_envelope import save_json, sha
from directional_guards import STUDY, read
from f2_speed_calibration import group_speed
from report_e2_policies import save_csv


def episodes(values):
    mask = np.asarray(values) <= 1e-8
    return np.flatnonzero(mask & ~np.r_[False, mask[:-1]]), np.flatnonzero(
        mask & ~np.r_[mask[1:], False]
    )


def recording_chronology(start_wall_s, end_wall_s, freeze_ns):
    if start_wall_s > end_wall_s:
        raise ValueError("Invalid wall clock order")
    freeze_s = freeze_ns * 1e-9
    if end_wall_s < freeze_s:
        return "recorded_before_freeze"
    if start_wall_s < freeze_s:
        return "recording_straddled_freeze"
    return "entire_recording_after_freeze"


def summarize(out):
    sig = sha(out / "tracking_speed_envelope.json")
    freeze_ns = read(out / "frozen_receipt.json")["fit_utc_wall_ns"]
    grouped = defaultdict(list)
    table = []
    spans = []
    for f in sorted((out / "new_windows").glob("*.json")):
        j = read(f)
        if "s2_deployed" not in j:
            continue
        tag = j["tag"]
        st = j["stage"]
        scene = "empty" if "empty" in tag else "clutter"
        if tag != f.stem or j["artifact_sha256"] != sig:
            raise ValueError("A retained window used a different frozen model")
        gapfile = out / "new_windows/clearance_frames" / (tag + ".npz")
        if sha(gapfile) != j["clearance_frames_sha256"]:
            raise ValueError("Changed measured frame evidence")
        window = read(
            out.parent / st / "window_inputs" / tag / "baseline/runs" / (tag + ".json")
        )["result"]["benchmark_window"]
        timing = recording_chronology(
            window["start_wall_unix_s"], window["end_wall_unix_s"], freeze_ns
        )
        with np.load(gapfile) as evidence:
            t = evidence["t_ns"]
            bands = group_speed(evidence["measured_ee_mps"])
            r = dict(
                tag=tag,
                stage=st,
                scene=scene,
                recording_vs_model_freeze=timing,
                enabled=j["actual_speed_schedule_enabled"],
                material_tracking_samples=j["s5"]["samples"],
                measured_body_samples=len(t),
                s5_confirmed=j["s5"]["confirmed_overruns"],
                s5_upper_only=j["s5"]["bound_only_overrun_frames"],
            )
            for label, key in (
                ("raw", "s2_raw"),
                ("inflated", "s2_inflated"),
                ("deployed", "s2_deployed"),
            ):
                a = j[key]
                r.update(
                    {
                        label + "_" + k: a[k]
                        for k in (
                            "confirmed_violating_frames",
                            "possible_violating_frames",
                            "confirmed_episodes",
                            "possible_episodes",
                        )
                    }
                )
                r[label + "_worst_lower_m"], r[label + "_worst_upper_m"] = a[
                    "minimum_clearance_interval_m"
                ]
                for state, num in (("definite", "confirmed"), ("possible", "possible")):
                    values = evidence[label + "_" + state]
                    first, last = episodes(values)
                    if (
                        len(first) != a[num + "_episodes"]
                        or sum(last - first + 1) != a[num + "_violating_frames"]
                    ):
                        raise ValueError("Inconsistent physical event denominator")
                    for start, end in zip(first, last):
                        worst = start + np.argmin(values[start : end + 1])
                        spans.append(
                            dict(
                                tag=tag,
                                stage=st,
                                scene=scene,
                                margin=label,
                                evidence=state,
                                first_ros_ns=int(t[start]),
                                last_ros_ns=int(t[end]),
                                frames=int(end - start + 1),
                                max_depth_below_center_margin_m=float(-values[worst]),
                                worst_ros_ns=int(t[worst]),
                                worst_ee_speed_mps=float(
                                    evidence["measured_ee_mps"][worst]
                                ),
                                worst_speed_bin=int(bands[worst]),
                                sampled_duration_s=float(t[end] - t[start]) * 1e-9,
                            )
                        )
            table.append(r)
            grouped[st, scene].append(r)
    save_csv(out / "prospective_windows.csv", table)
    if spans:
        save_csv(out / "prospective_episodes.csv", spans)
    stats = []
    for (stage, scene), rs in sorted(grouped.items()):
        c = dict(stage=stage, scene=scene, tags=[r["tag"] for r in rs], windows=len(rs))
        c["recording_chronology"] = dict(
            Counter(r["recording_vs_model_freeze"] for r in rs)
        )
        for key in (
            "material_tracking_samples",
            "measured_body_samples",
            "s5_confirmed",
            "s5_upper_only",
        ):
            c[key] = sum(r[key] for r in rs)
        for label in ("raw", "inflated", "deployed"):
            c[label] = {}
            for k in (
                "confirmed_violating_frames",
                "possible_violating_frames",
                "confirmed_episodes",
                "possible_episodes",
                "worst_lower_m",
                "worst_upper_m",
            ):
                v = [r[label + "_" + k] for r in rs]
                c[label][k] = dict(median=float(np.median(v)), range=[min(v), max(v)])
        stats.append(c)
    save_json(
        out / "prospective_summary.json",
        dict(
            schema="care_f2_prospective_summary_v1",
            artifact_sha256=sig,
            windows=len(table),
            stages=stats,
            evidence_semantics="Proven/possible UNKNOWN are rigorous map-insertion time bounds. The measured S2 scan uses every moving body including link1. Raw bodies, common retrospective speed margin, and actual deployed margin share every physical timestamp. S5 uses two clock-matched speed roles.",
        ),
    )
    print("prospective scored:", len(table), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    a = p.parse_args()
    root = a.workspace.resolve()
    summarize(root / STUDY / "612_round6/f2")
