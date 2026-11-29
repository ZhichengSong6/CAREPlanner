"""Counterfactual original F2 geometry on every actual F3 geometric stop's decision-time inputs."""

import argparse
from collections import Counter
import os
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
from calibrate_tracking_envelope import MODEL
from compute_fixed_mount_mask import RobotGeometry
from observation_gain import STUDY, read, sha, write
from replay_f3_braking_decision import (
    brake_parameters,
    build,
    decisions_on_grid,
    inputs,
)
from slow_motion_attribution import write_csv


def stationary_owners(events, accepted):
    """A reported zero-phase buffer stop must identify an actually accepted owner and its native seven speeds."""
    order = {v: i for i, v in enumerate(accepted)}
    hits = []
    for d in events:
        e = d["signed_stop"]
        if (
            d["buffer_only_at_failed_cell"]
            and e["native_stop_t_s"] == 0.0
            and len(e["used_dq"]) == 7
            and max(map(abs, e["used_dq"])) <= 1e-8
        ):
            hits.append(
                dict(
                    owner=e["execution_stamp_ns"],
                    decision_ns=e["decision_ros_ns"],
                    calibrated=e["calibrated_brake"],
                    link=e["link"],
                    center_m=e["center_m"],
                    max_joint_rad_s=max(map(abs, e["used_dq"])),
                    lower_m=e["native_distance_lower_m"],
                    original_margin_m=e["native_margin_m"],
                    reserve_m=e["stop_response_reserve_m"],
                    accepted_order=order.get(e["execution_stamp_ns"]),
                )
            )
    if len(set(h["owner"] for h in hits)) != len(hits):
        raise ValueError("Duplicate physical owner among stationary stop receipts")
    runs = []
    for h in hits:
        if (
            not runs
            or h["accepted_order"] is None
            or runs[-1][-1]["accepted_order"] is None
            or h["accepted_order"] != runs[-1][-1]["accepted_order"] + 1
        ):
            runs.append([])
        runs[-1].append(h)

    def span(run):
        return dict(
            owners=len(run),
            first_ns=run[0]["decision_ns"],
            last_ns=run[-1]["decision_ns"],
            span_ros_s=(run[-1]["decision_ns"] - run[0]["decision_ns"]) * 1e-9,
            first_owner=run[0]["owner"],
            last_owner=run[-1]["owner"],
        )

    return dict(
        count=len(hits),
        first_ns=hits[0]["decision_ns"] if hits else None,
        last_ns=hits[-1]["decision_ns"] if hits else None,
        span_ros_s=(hits[-1]["decision_ns"] - hits[0]["decision_ns"]) * 1e-9
        if hits
        else None,
        calibrated=sum(h["calibrated"] for h in hits),
        outside_calibrated=sum(not h["calibrated"] for h in hits),
        with_tracker_acceptance=sum(h["accepted_order"] is not None for h in hits),
        consecutive_accepted_owners=[span(run) for run in runs],
        owners=hits,
    )


def compare(root, tag, binary, compile_receipt):
    d = root / STUDY / "612_round6"
    stage = d / "f3"
    case = stage / "window_inputs" / tag
    if not case.is_dir():
        case = root / ".runtime_tmp" / tag
    runtime = case / "baseline/fixed/runtime"
    baseline = read(case / "baseline/runs" / (tag + ".json"))
    win = baseline["result"]["benchmark_window"]
    if (
        not win["valid"]
        or baseline["actual_environment"].get("CARE_STOP_SWEEP_REFINEMENT") != "true"
    ):
        raise ValueError("Unarmed or different counterfactual input")
    source = read(d / "f3/grid_traces" / (tag + ".json"))
    ar = next(runtime.glob("*RESULT*.zip"))
    if sha(ar.read_bytes()) != source["sources"]["archive_sha256"]:
        raise ValueError("Stop receipts refer to a different archive")
    with ZipFile(ar) as arc:
        tracker = arc.read("logs/low_level_tracker.log").decode(errors="replace")
        bag = arc.read("run/geometry_observations.bag")
    robot = RobotGeometry(runtime / MODEL)
    acceleration, rate = brake_parameters(tracker, robot.joints)
    events = [
        s["source_event"]
        for s in source["stops"]
        if s["source_event"]["reason"] in ("unknown", "occupied")
    ]
    grids, joints = inputs(bag, robot.joints, events)
    out = []
    resp_hash = sha((stage / "braking_response.json").read_bytes())
    speed_hash = sha((d / "f2/tracking_speed_envelope.json").read_bytes())
    deployed = read(case / "deployment.json")["handoff_612_changes"]
    if (
        deployed.get("braking_response.json") != resp_hash
        or deployed.get("tracking_speed_envelope.json") != speed_hash
    ):
        raise ValueError(
            "Braking or motion model differs between online receipt and counterfactual"
        )
    for e in events:
        g = grids.get((e["grid_stamp_ns"], e["grid_seq"]))
        q = joints.get(e["joint_stamp_ns"])
        x = dict(
            signed_stop=e,
            actual_failed_cell_below_F2=e["native_distance_lower_m"]
            <= e["native_margin_m"],
            buffer_only_at_failed_cell=e["native_distance_lower_m"]
            > e["native_margin_m"],
        )
        out.append(x)
        if abs(e["native_distance_lower_m"] - e["native_margin_m"]) < 2e-7:
            x["rounded_failed_cell_at_F2_threshold"] = True
        if g is None or q is None:
            x.update(
                full_F2="unresolved", missing_grid=g is None, missing_physics=q is None
            )
            continue
        x.update(
            state_grid_sha256=sha(g[0].tobytes()),
            replay=decisions_on_grid(
                binary, d, runtime / MODEL, e, acceleration, rate, g, q
            ),
        )
        rows = x["replay"]["ideal"]["events"]
        x["full_F2"] = "would_stop" if rows else "would_pass"
        x["full_F2_first_trigger"] = rows[0] if rows else None
        rz = x["replay"]["response"]
        sqr = x["signed_stop"]
        matches = [
            u
            for u in rz["events"]
            if u["link"] == sqr["link"]
            and np.linalg.norm(
                np.array(g[2][:3]) + np.array(u["index"]) * g[2][-1] - sqr["center_m"]
            )
            < 1e-6
            and abs(u["coarse_lower_m"] - sqr["native_distance_lower_m"]) < 2e-7
            and abs(u["tested_margin_m"] - sqr["physical_proof_floor_m"]) < 2e-7
            and abs(u["begin_s"] - sqr["native_stop_t_s"]) < 1e-6
        ]
        x["same_F3_failed_geometry_reached"] = bool(matches)
        x["same_F3_failed_geometry_was_numerically_provable"] = (
            matches[0]["proved"] if matches else None
        )
        if (
            x["actual_failed_cell_below_F2"]
            and not rows
            and not x.get("rounded_failed_cell_at_F2_threshold")
        ):
            raise ValueError(
                "Logged original-trigger cell contradicts the complete F2 sweep"
            )
    counts = Counter(x["full_F2"] for x in out)
    destination = d / "f3/old_gate_counterfactual"
    timeline = read(stage / "window_scores" / (tag + ".json"))["timeline"][
        "trajectories"
    ]
    accepted = [
        q["exec_ns"]
        for q in sorted(
            (v for v in timeline if v.get("tracker_accept_ros_s") is not None),
            key=lambda v: v["tracker_accept_ros_s"],
        )
    ]
    still = stationary_owners(out, accepted)
    z = dict(
        tag=tag,
        geometry_stops=len(out),
        first_reported_failing_cell_below_F2=sum(
            x["actual_failed_cell_below_F2"] for x in out
        ),
        first_reported_failing_cell_buffer_only=sum(
            x["buffer_only_at_failed_cell"] for x in out
        ),
        full_grid_F2_would_stop=counts["would_stop"],
        full_grid_F2_would_pass=counts["would_pass"],
        full_grid_F2_unresolved=counts["unresolved"],
        stationary_t0_buffer_only_owners=still["count"],
        stationary_t0_ros_span_s=still["span_ros_s"],
        stationary_t0_in_calibration=still["calibrated"],
        stationary_t0_outside_calibration=still["outside_calibrated"],
        stationary_t0_longest_consecutive_owners=max(
            (r["owners"] for r in still["consecutive_accepted_owners"]), default=0
        ),
        stationary_t0_detail=still,
        actual_archive_sha256=source["sources"]["archive_sha256"],
        braking_response_sha256=resp_hash,
        speed_sha256=speed_hash,
        physical_bag_sha256=sha(bag),
        native_build_sha256=compile_receipt,
        events=out,
        scope="The first reported failing cell is the actual native termination; earlier refined cells can exist. The whole F2 verdict independently scans all cells and intervals at that same signed state and immutable grid. Scheduling and the physical trajectories that would follow another decision cannot be reconstructed.",
    )
    write(destination / (tag + ".json"), z)
    write_csv(
        destination / "by_window.csv",
        [
            {
                k: v
                for k, v in read(p).items()
                if k
                not in (
                    "events",
                    "stationary_t0_detail",
                    "scope",
                    "native_build_sha256",
                    "physical_bag_sha256",
                    "actual_archive_sha256",
                    "braking_response_sha256",
                    "speed_sha256",
                )
            }
            for p in sorted(destination.glob("c616*.json"))
        ],
    )
    return z


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    if os.environ.get("CARE_STOP_CAUSE_AUDIT") != "true":
        p.error("Set CARE_STOP_CAUSE_AUDIT=true for offline reconstruction")
    root = a.workspace.resolve()
    sys.path.insert(
        0,
        str(
            root
            / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime/src/egocentric_arm_planner/scripts"
        ),
    )
    with tempfile.TemporaryDirectory() as tmp:
        binary, compiled = build(root, Path(tmp))
        for tag in a.tags:
            s = compare(root, tag, binary, compiled)
            print(
                tag,
                s["geometry_stops"],
                s["full_grid_F2_would_stop"],
                s["full_grid_F2_would_pass"],
                s["full_grid_F2_unresolved"],
                flush=True,
            )
