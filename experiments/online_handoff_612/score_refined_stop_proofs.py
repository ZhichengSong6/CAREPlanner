"""Count native F3 decisions that actually completed the entire stopping proof."""

import argparse
from collections import defaultdict
import gzip
import os
from pathlib import Path
import re
import sys
from zipfile import ZipFile
import numpy as np
from audit_mount_envelope import open_bag, replay
from calibrate_tracking_envelope import MODEL
from compute_fixed_mount_mask import RobotGeometry
from monitor_grid_replay import GRID, states_from_grid
from observation_gain import STUDY, read, sha, write
from replay_tracking_envelope_incident import stop_path
from score_speed_stops import deployed_braking_response, speed_stop_bounds
from score_tracking_stops import GEO, stop_bounds, stop_response_fields
from signed_path_clearance import SignedGeometry
from slow_motion_attribution import write_csv

KEY = "[STOP_SWEEP_REFINED]"


def decisions(text, canonical_single_writer=False):
    by_key = {}
    geometry_by_inputs = {}
    native_rows = []
    for line in text.splitlines():
        if KEY not in line:
            continue
        detail = line.split(KEY, 1)[1]
        fields = dict(
            re.findall(
                r"\b(execution_stamp_ns|decision_ns|grid_seq|tests|fk|min_proved_gap_m|elapsed_wall_s|first_enclosure)=([^\s]+)",
                detail,
            )
        )
        geometry = GEO.search(detail)
        if not geometry or len(fields) != 8:
            raise ValueError("Incomplete signed F3 proof row")
        if fields["first_enclosure"] != "unknown":
            raise ValueError("Unexpected native stop-refinement contract")
        link, x, y, z, lb, floor, ft, react, js, ms = geometry.groups()
        row = {
            k: int(fields[k])
            for k in ("execution_stamp_ns", "decision_ns", "grid_seq", "tests", "fk")
        }
        row.update(
            min_proved_gap_m=float(fields["min_proved_gap_m"]),
            elapsed_wall_s=float(fields["elapsed_wall_s"]),
            link=link,
            center_m=list(map(float, [x, y, z])),
            native_distance_lower_m=float(lb),
            native_margin_m=float(floor),
            native_stop_t_s=float(ft),
            reaction_s=float(react),
            joint_stamp_ns=int(js),
            grid_stamp_ns=int(ms),
            reason="unknown",
        )
        row.update(stop_response_fields(detail, row["native_margin_m"]))
        old = re.findall(r"\boriginal_coarse_tests=(\d+)", detail)
        if len(old) > 1 or bool(old) != ("physical_proof_floor_m" in row):
            raise ValueError(
                "Missing identity of original-F2 versus physical-reserve tests"
            )
        row["original_coarse_tests"] = int(old[0]) if old else row["tests"]
        threshold = row.get("physical_proof_floor_m", row["native_margin_m"])
        if (
            row["min_proved_gap_m"] <= 0
            or row["tests"] < 1
            or row["fk"] < 1
            or row["fk"] > 24
            or row["native_distance_lower_m"] > threshold + 1e-6
            or row["original_coarse_tests"] > row["tests"]
            or not row.get("calibrated_brake", True)
        ):
            raise ValueError("Unverified native F3 certificate")
        key = (
            row["execution_stamp_ns"],
            row["decision_ns"],
            row["grid_seq"],
            row["joint_stamp_ns"],
        )
        exact_geometry = {k: v for k, v in row.items() if k != "elapsed_wall_s"}
        if key in geometry_by_inputs and geometry_by_inputs[key] != exact_geometry:
            raise ValueError("Non-unique or contradictory physical F3 certificate")
        geometry_by_inputs[key] = exact_geometry
        # A stalled simulation clock can produce multiple real callbacks on identical
        # inputs. Canonical ROSOUT line occurrences preserve each. Text-only mirror
        # merges retain separately timed native receipts but collapse exact copies.
        native_rows.append(row)
        by_key[key + (row["elapsed_wall_s"],)] = row
    return sorted(
        native_rows if canonical_single_writer else by_key.values(),
        key=lambda q: q["decision_ns"],
    )


def group_by_owner(proved, actual_stops):
    owners = defaultdict(list)
    for r in proved:
        owners[r["execution_stamp_ns"]].append(r)
    out = []
    for owner, ticks in owners.items():
        later = [
            s
            for s in actual_stops
            if s["execution_stamp_ns"] == owner
            and s["replayed_decision_ns"] >= ticks[0]["decision_ns"]
        ]
        out.append(
            dict(
                owner=owner,
                proved_ticks=len(ticks),
                proved_enclosures=sum(r["tests"] for r in ticks),
                first=ticks[0],
                last_decision_ns=ticks[-1]["decision_ns"],
                later_native_stops=[
                    dict(reason=x["reason"], decision_ns=x["replayed_decision_ns"])
                    for x in later
                ],
            )
        )
    return out


def receipt_timing(receipts):
    late = [
        dict(
            owner=r["execution_stamp_ns"],
            decision_ns=r["decision_ns"],
            elapsed_wall_s=r["elapsed_wall_s"],
        )
        for r in receipts
        if r["elapsed_wall_s"] > 0.002
    ]
    return dict(
        longest_proof_wall_s=max((r["elapsed_wall_s"] for r in receipts), default=None),
        native_signed_rows_over_2ms=len(late),
        long_rows=late,
        timing_scope="Elapsed wall time is sampled after the last two-clock budget and map/state recheck. Proof computation, logging and scheduling after that recheck cannot be separated from this record.",
    )


def verify(root, phase, tag):
    stage = root / STUDY / "612_round6" / phase
    d = stage.parent
    src = stage / "window_inputs" / tag
    runtime = src / "baseline/fixed/runtime"
    live = root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
    record = read(src / "baseline/runs" / (tag + ".json"))
    w = record["result"]["benchmark_window"]
    actual = read(stage / "online_windows" / (tag + ".json"))
    if (
        not w["valid"]
        or record["actual_environment"].get("CARE_STOP_SWEEP_REFINEMENT") != "true"
    ):
        raise ValueError("Refinement or benchmark inactive")
    ar = next(runtime.glob("*RESULT*.zip"))
    if sha(ar.read_bytes()) != actual["archive_sha256"]:
        raise ValueError("Signed stop and issued proof windows differ")
    raw = []
    canonical = sorted(
        {
            p.resolve()
            for p in (live / "outputs/cdf_model_ab" / (tag + "_ros_logs")).glob(
                "*/rosout.log*"
            )
        }
    )
    for p in canonical:
        with p.open(errors="replace") as stream:
            raw.extend(
                line[line.index(KEY) :].rstrip() for line in stream if KEY in line
            )
    recorded_by_rosout = bool(raw)
    with ZipFile(ar) as arc:
        tracker = arc.read("logs/low_level_tracker.log").decode(errors="replace")
        if not raw:
            raw = [
                line[line.index(KEY) :] for line in tracker.splitlines() if KEY in line
            ]
        payload = arc.read("run/geometry_observations.bag")
    if sha(payload) != actual["bag_sha256"]:
        raise ValueError("Different physical states or native map packets")
    signed_text = "\n".join(raw) + "\n"
    receipt = decisions(signed_text, canonical_single_writer=recorded_by_rosout)
    in_window = [
        x for x in receipt if w["start_ros_ns"] <= x["decision_ns"] <= w["end_ros_ns"]
    ]
    trigger_ticks = [q for q in in_window if q["original_coarse_tests"]]
    original_owners = group_by_owner(trigger_ticks, actual["stops"])
    all_owners = group_by_owner(in_window, actual["stops"])
    unique = {
        (o["owner"], o["first"]["decision_ns"]): o for o in all_owners + original_owners
    }
    owners = list(unique.values())
    sys.path.insert(
        0,
        str(
            root
            / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime/src/egocentric_arm_planner/scripts"
        ),
    )
    model = RobotGeometry(runtime / MODEL)
    geom = SignedGeometry(runtime, root)
    fixed = {
        k: v["tracking_inflation_m"]
        for k, v in read(root / STUDY / "612_round5/e1/tracking_envelope.json")[
            "links"
        ].items()
    }
    art = read(d / "f2/tracking_speed_envelope.json")
    response, response_digest = deployed_braking_response(root, stage, tag)
    if (
        sha((d / "f2/tracking_speed_envelope.json").read_bytes())
        != actual["speed_artifact_sha256"]
    ):
        raise ValueError("Different covered speed bands")

    def param(k):
        vals = re.findall(
            r"\* /trajectory_execution_manager_node/"
            + re.escape(k)
            + r": ([\d.eE+-]+)",
            tracker,
        )
        if len(vals) != 1:
            raise ValueError("Unknown deployed stop parameter " + k)
        return float(vals[0])

    a = np.array([param("mpc/joint_acceleration_limits/" + j) for j in model.joints])
    hz = param("execution/rate")
    grids = {}
    states = {}
    needg = {(x["first"]["grid_stamp_ns"], x["first"]["grid_seq"]) for x in owners}
    needs = {x["first"]["joint_stamp_ns"] for x in owners}
    with open_bag(payload) as bag:
        for topic, msg, _ in bag.read_messages(topics=[GRID, "/care_arm/joint_states"]):
            stamp = msg.header.stamp.to_nsec()
            if topic == GRID:
                key = (stamp, msg.header.seq)
                if key in needg:
                    grids[key] = states_from_grid(msg)
            elif stamp in needs:
                order = [msg.name.index(j) for j in model.joints]
                states[stamp] = (
                    np.array(msg.position)[order],
                    np.array(msg.velocity)[order],
                )
    allocated = {
        x["exec_ns"]: x
        for x in read(stage / "window_scores" / (tag + ".json"))["timeline"][
            "trajectories"
        ]
    }
    for o in owners:
        f = o["first"]
        grid = grids.get((f["grid_stamp_ns"], f["grid_seq"]))
        v = states.get(f["joint_stamp_ns"])
        legal = allocated.get(o["owner"], {}).get("tracker_accept_ros_s")
        o["same_tracker_owner"] = (
            legal is not None and legal * 1e9 <= f["decision_ns"] + 0.5
        )
        if grid is None or v is None:
            o["independent_replay"] = dict(
                status="unresolved",
                body_header=v is not None,
                grid_header=grid is not None,
            )
            continue
        target = int(replay.indices(np.array(f["center_m"])[None])[0])
        if (
            not np.allclose(replay.COORDS[target], f["center_m"], atol=1e-6)
            or grid[target] != 0
        ):
            raise ValueError(
                "First refined coarse trigger does not identify the actual UNKNOWN grid cell"
            )
        dt = (f["decision_ns"] - f["joint_stamp_ns"]) * 1e-9
        if abs(dt + 1 / hz - f["reaction_s"]) > 5e-6 or dt < 0 or dt > 0.05:
            raise ValueError(
                "Different measured-state reaction time from signed refinement"
            )
        curve = stop_path(v[0], v[1], a, dt, 1 / hz)
        types = {
            name: (grid == code, grid == code)
            for code, name in ((0, "unknown"), (2, "occupied"))
        }
        o["independent_replay"] = speed_stop_bounds(
            model,
            geom,
            curve,
            types,
            fixed,
            art,
            stop_bounds,
            a,
            f,
            native_reaction=dt + 1 / hz,
        )
        o["independent_response_proof"] = speed_stop_bounds(
            model,
            geom,
            curve,
            types,
            fixed,
            art,
            stop_bounds,
            a,
            f,
            response,
            native_reaction=dt + 1 / hz,
        )
    out = d / "f3/refined_proofs"
    out.mkdir(parents=True, exist_ok=True)
    evidence = out / (tag + ".txt.gz")
    with gzip.open(evidence, "wt") as f:
        f.write(signed_text)

    def joined(group):
        for o in group:
            witness = unique[o["owner"], o["first"]["decision_ns"]]
            for key in (
                "same_tracker_owner",
                "independent_replay",
                "independent_response_proof",
            ):
                if key in witness:
                    o[key] = witness[key]
        return group

    original_owners, all_owners = joined(original_owners), joined(all_owners)
    status = [o["independent_replay"]["status"] for o in original_owners]
    physics = [
        o.get("independent_response_proof", {}).get("status", "unresolved")
        for o in all_owners
    ]
    result = dict(
        tag=tag,
        scene=actual["scene"],
        window_ros_ns=[w["start_ros_ns"], w["end_ros_ns"]],
        sources=dict(
            archive_sha256=actual["archive_sha256"],
            physical_bag_sha256=actual["bag_sha256"],
            native_receipts_sha256=sha(signed_text.encode()),
            braking_response_sha256=response_digest,
        ),
        proved_control_ticks=len(in_window),
        cleared_coarse_enclosures=sum(r["tests"] for r in in_window),
        original_F2_enclosures_cleared=sum(
            r["original_coarse_tests"] for r in in_window
        ),
        original_F2_would_stop_ticks=len(trigger_ticks),
        only_added_buffer_test_ticks=len(in_window) - len(trigger_ticks),
        distinct_execution_owners=len(original_owners),
        distinct_owners_with_any_proof=len(all_owners),
        unique_later_stopped=sum(
            bool(o["later_native_stops"]) for o in original_owners
        ),
        distinct_joined_to_actual_tracker=sum(
            o["same_tracker_owner"] for o in original_owners
        ),
        independent_all_sweep_far=status.count("far"),
        independent_all_sweep_within=status.count("within"),
        independent_unresolved=status.count("unresolved"),
        independent_physical_floor_far=physics.count("far"),
        independent_physical_floor_within=physics.count("within"),
        independent_physical_floor_unresolved=physics.count("unresolved"),
        minimum_native_proved_gap_m=min(
            (r["min_proved_gap_m"] for r in in_window), default=None
        ),
        **receipt_timing(in_window),
        window_receipts=in_window,
        out_of_window=[x for x in receipt if x not in in_window],
        owners=original_owners,
        all_proof_owners=all_owners,
    )
    write(out / (tag + ".json"), result)
    records = [read(p) for p in sorted(out.glob("c616*.json"))]
    write_csv(
        out / "refinement_by_window.csv",
        [
            {
                k: v
                for k, v in r.items()
                if k
                not in (
                    "sources",
                    "window_receipts",
                    "owners",
                    "all_proof_owners",
                    "long_rows",
                    "timing_scope",
                    "out_of_window",
                    "window_ros_ns",
                )
            }
            for r in records
        ],
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("tags", nargs="+")
    args = p.parse_args()
    if os.environ.get("CARE_STOP_CAUSE_AUDIT") != "true":
        p.error("Set CARE_STOP_CAUSE_AUDIT=true for offline scoring")
    for tag in args.tags:
        d = verify(args.workspace.resolve(), "f3", tag)
        print(
            tag,
            d["proved_control_ticks"],
            d["distinct_execution_owners"],
            d["independent_all_sweep_within"],
            flush=True,
        )
