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
