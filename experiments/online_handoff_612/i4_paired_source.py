"""Compute the 20623 source action using simultaneous-speed hypotheses and authentic G5 head clocks."""

import argparse
from pathlib import Path
from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit, ProjectedMargin
from i4_replay_profile import Curve, predict
from oracle_exploration import STUDY, read
from unified_margin import LINKS


def run(root, model):
    d = root / STUDY / "612_round9"
    out = d / "i4/paired_source"
    out.mkdir(parents=True, exist_ok=True)
    scene = Scene(root, "height_clutter")
    au = ProfileAudit(scene, model, "two_dimensional")
    table = au.c.table
    worst = ProjectedMargin(table, "all_supported_measured")
    probes = {}
    for l in LINKS:
        _, cap, cells = table.rows[l]
        at0 = table.at_speed(l, 0.0, 0.0)
        supported = {}
        for (m, r), v in cells.items():
            if r == 0:
                supported[m] = v.r_m
        try:
            robust_zero = worst.at_speed(l, 0.0).r_m
        except ValueError:
            robust_zero = None
        probes[l] = dict(
            joint_stationary_r_m=at0.r_m,
            supported_measured_bins_when_reference_zero=supported,
            all_jointly_possible_measured_bins_known_at_reference_zero=(
                robust_zero is not None
            ),
            all_measured_speeds_radius_m=robust_zero,
        )
    runs = {}
    for i in (1, 2, 3):
        tag = "c617g5finalclutter" + str(i)
        scene.load_source_clock(tag)
        au.stamp = scene.tick["map_origin_ros_ns"]
        g2 = d / "i2/final/profiles" / (tag + "_20623.json")
        verts = read(g2)["vertices"]
        attempts = []
        best = None
        for cap in (2.0, 0.5, 0.25, 0.1, 0.04, 0.02):
            parts, why = au.certificate(verts, scene.grid, cap)
            attempts.append(
                dict(
                    joint_vcap_rad_s=cap,
                    refusal=why,
                    prefixes=len(parts) if parts else None,
                )
            )
            if parts:
                best = parts
                break
        src = dict(
            kind="conditional_measured_reference_prediction",
            envelope_sha256=sha(model),
            g2_polyline_sha256=sha(g2),
            speed_assumption="measured material speed equals the planned reference at each evaluation",
            q_end=verts[-1],
        )
        summary = None
        if best:
            curve = Curve(dict(segments=best))
            if curve.total < scene.clock.duration - 0.5:
                limit = max(20.0, curve.total + 0.5)
                summary = predict(
                    scene, curve, 20623, src, out / (tag + "_20623"), limit=limit
                )
        runs[tag] = dict(
            attempts=attempts,
            duration_s=(sum(x["prefix_s"] for x in best) if best else None),
            achieved_predicted_native_endpoint_map=(
                summary is not None
                and summary["complete_endpoint_view"]
                and bool(summary["final_target_by_rule"][0])
            ),
        )
    result = dict(
        table_sha256=sha(model),
        native_clearance_library_sha256=au.library_sha,
        paired_source=runs,
        both_zero=probes,
        wrist_side_clearance_m=0.015399655,
        wrist_jointly_stationary_r_m=probes["wrist_link3"]["joint_stationary_r_m"],
        offline_only=True,
        propagating_unbounded_future_measured_speed_requires_all_bins=True,
    )
    save_json(out / "summary.json", result)
    print(runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    a = p.parse_args()
    run(a.workspace, a.table)
