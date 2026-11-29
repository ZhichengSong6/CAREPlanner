"""Replay retained offline trajectories and source-clock predictions against the exact library in the final I2 gate."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

from calibrate_tracking_envelope import save_json, sha
from h4_scene import Scene
from i4_dynamic_gap import ProfileAudit
from i4_paired_source import run as paired_source
from oracle_exploration import read, STUDY


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def route(root, scene_name, kind, alternate=False):
    d = root / STUDY / "612_round9"
    home = (
        d / "i4" / scene_name / kind / "native25"
        if not alternate
        else d / "i4/post_observation_reroute/expanded"
    )
    table = d / (
        "i1/g2_measured_brake_envelope.json"
        if kind == "g2"
        else "i5/measured_reference_envelope.json"
    )
    dy = read(home / "dynamic_union.json")
    au = ProfileAudit(Scene(root, scene_name), table, kind)
    with np.load(home / "state.npz") as f:
        state = f["state"]
    hypothetical = state.copy()
    cells = dy["hypothetically_free"]
    if np.any(hypothetical[cells] != 0):
        raise ValueError("Conditional recheck attempted to change a known cell")
    hypothetical[cells] = 1
    pts = read_gzip(home / "conditional_profile.json.gz")["segments"]
    au.verify_parts(pts, hypothetical)
    actual, refusal = au.certificate(dy["vertices"], state)
    regen, why = au.certificate(
        dy["vertices"], hypothetical, dy["chosen_joint_vcap_rad_s"]
    )
    total = None if regen is None else sum(p["prefix_s"] for p in regen)
    receipt = dict(
        scene=scene_name,
        kind=kind,
        table_sha256=sha(table),
        stated_earlier_library=dy["native_preview_sha256"],
        production_library_sha256=au.library_sha,
        i2_gate_sha256=sha(d / "i2/gate.json"),
        original_saved_profile_sha256=sha(home / "conditional_profile.json.gz"),
        original_gap_sha256=sha(home / "dynamic_union.json"),
        original_chosen_q_curve_on_conditional_map_pass=True,
        actual_source_allows=actual is not None,
        actual_source_refusal=refusal,
        original_source_refusal=dy["source_map_refusal"],
        original_duration_s=dy["candidate_duration_s"],
        refit_duration_s=total,
        exact_saved_motion_and_backup_points_reproduced=regen is not None
        and digest(regen) == digest(pts),
        saved_prefix_and_backup_count=len(pts),
        saved_knot_count=sum(len(p["points"]) for p in pts),
        refit_prefix_and_backup_count=None if regen is None else len(regen),
        reason=why,
        hypothetical_unknown_count=len(cells),
    )
    save_json(home / "final_library_conditional_recheck.json", receipt)
    print(
        scene_name,
        kind,
        len(pts),
        total,
        receipt["exact_saved_motion_and_backup_points_reproduced"],
        refusal,
        flush=True,
    )
    return receipt


def read_gzip(file):
    with gzip.open(file, "rt") as fp:
        return json.load(fp)


def compare_cross(path, expected):
    src = path / "cross_checked_search.json"
    prior = path / "pre_final_library/cross_checked_search.json"
    old, now = read(prior), read(src)
    if now["native_clearance_library_sha256"] != expected:
        raise ValueError("Cross replay is not the final library")
    # Includes first exposure/fusion time, per-rule full list of remaining cell ids,
    # every action and backup count, every tested alternative and refusal.
    keys = ("initial", "first_20623", "trials", "best_validated")
    same = {k: digest(old[k]) == digest(now[k]) for k in keys}
    if not all(same.values()):
        raise ValueError(
            f"Final kernel changed the temporal/ray/path decisions: {same}"
        )
    best = now["best_validated"]
    n = sum(s["prefixes"] for s in best["steps"])
    if now["first_20623"]:
        n += now["first_20623"]["prefixes_with_time_causal_native_or_paired_audit"]
    return dict(
        previous_sha256=sha(prior),
        final_sha256=sha(src),
        production_sha256=expected,
        bit_identical_decision_and_optical_fields=same,
        best_end_fused_s=best["t"],
        best_additional_steps=len(best["steps"]),
        best_total_motion_prefixes_and_fallbacks=n,
        endpoint_map_sha256=sha(path / "retimed_endpoint.maps.npz"),
    )


def predict(root):
    d = root / STUDY / "612_round9"
    folder = d / "i4/paired_source"
    pre = folder / "pre_final_library"
    pre.mkdir(exist_ok=True)
    for path in folder.glob("*"):
        if (
            path.is_file()
            and path.name != "final_library_recheck.json"
            and not (pre / path.name).exists()
        ):
            shutil.copyfile(path, pre / path.name)
    paired_source(root, d / "i5/measured_reference_envelope.json")
    summary = read(folder / "summary.json")
    if (
        summary["native_clearance_library_sha256"]
        != read(d / "i2/gate.json")["reference_library_sha256"]
    ):
        raise ValueError("Paired source is not using the production-gate binary")
    rows = []
    for i in (1, 2, 3):
        tag = f"c617g5finalclutter{i}_20623"
        f = folder / (tag + ".json")
        prev = pre / f.name
        a, b = read(prev), read(f)
        outputs = {
            k: a[k] == b[k]
            for k in (
                "motion_prefix_duration_s",
                "first_target_writes",
                "complete_endpoint_view_fused_s",
                "exposures_at_or_after_arrival",
                "maps_sha256",
            )
            if k in a
        }
        with np.load(pre / (tag + ".maps.npz")) as left, np.load(
            folder / (tag + ".maps.npz")
        ) as right:
            same_bytes = set(left.files) == set(right.files) and all(
                left[k].shape == right[k].shape
                and left[k].dtype == right[k].dtype
                and left[k].tobytes() == right[k].tobytes()
                for k in left.files
            )
        if not same_bytes or not all(outputs.values()):
            raise ValueError(f"Paired source changed: {outputs}")
        rows.append(
            dict(
                tag=tag,
                each_map_array_identical=same_bytes,
                checks=outputs,
                first_fused_s=b["first_target_writes"]["native25"][
                    "first_predicted_fused_s"
                ],
                received_geometry_library=summary["native_clearance_library_sha256"],
                source_metadata_sha256=sha(f),
            )
        )
    save_json(
        folder / "final_library_recheck.json",
        dict(runs=rows, summary_sha256=sha(folder / "summary.json")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--scene")
    p.add_argument("--kind")
    p.add_argument("--paired-sources", action="store_true")
    p.add_argument("--alternate", action="store_true")
    a = p.parse_args()
    if a.paired_sources:
        predict(a.workspace)
    else:
        route(a.workspace, a.scene, a.kind, a.alternate)
