"""Evaluate a bounded H5 episode using the live path owner, signed curve, controller and original packet."""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from audit_mount_envelope import open_bag
from calibrate_tracking_envelope import save_json, sha
from score_oracle_step import score as directed
from audit_oracle_target_rays import inspect
from slow_motion_attribution import archive_case, read, STUDY

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "src/egocentric_arm_planner/scripts")
)
from certified_path_contract import trajectory_digest, verify_segment

EVENT = "/care_planner/certified_path/events"
COMMITTED = "/care_planner/committed_trajectory"


def score(root, tag, spec):
    base = root / STUDY / "612_round8"
    out = base / "h5"
    case, archive, _ = archive_case(root, tag)
    pre = directed(root, out, tag, spec)
    rays = inspect(root, out, tag)
    native = read(out / (tag + "_start_motion.json"))
    contacts = read(base / "contacts" / tag / "window.json")
    receipt = read(case / "baseline/runs" / (tag + ".json"))
    owners = {r["execution_stamp_ns"]: r for r in native["owners"]}
    with ZipFile(archive) as z, open_bag(
        z.read("run/geometry_observations.bag")
    ) as bag:
        events = []
        issued = {}
        for topic, msg, _ in bag.read_messages(topics=[EVENT, COMMITTED]):
            if topic == EVENT:
                events.append(json.loads(msg.data))
            else:
                issued[msg.header.stamp.to_nsec()] = msg
    records = {
        e["record"]["path_id"]: e["record"]
        for e in events
        if e["event"] == "path_bound"
    }
    proposed = {e["raw_ns"]: e for e in events if e["event"] == "submitted"}
    parts = []
    for row in events:
        if row["event"] != "committed":
            continue
        owner = row["execution_ns"]
        actual = issued[owner]
        desc = proposed[row["raw_ns"]]
        err = verify_segment(records[desc["path_id"]], desc, actual)
        if trajectory_digest(actual) != desc["curve_sha256"]:
            raise ValueError("Issued curve differs from the submitted curve")
        first = owners[owner]["first_nonzero_command_ns"]
        parts.append(
            dict(
                **row,
                path_error_rad=err,
                command_ns=first,
                sign_to_motion_ms=(first - row["signed_ns"]) / 1e6 if first else None,
            )
        )
    cell = pre["cell"]["flat"]
    rows = []
    for s in pre["sessions"]:
        if not s["accepted"]:
            continue
        motion = [
            part for part in parts if part["token"] == s["token"] and part["command_ns"]
        ]
        first = min(motion, key=lambda p: p["command_ns"]) if motion else {}
        writers = [r for r in s["raw_packet_proofs"] if r["replay"]["qualified"]]
        written = s.get("target_first_known_snapshot")
        updates = [p["evidence"]["map_ns"] for p in writers]
        elapsed = (
            (min(updates) - first["command_ns"]) / 1e9 if updates and first else None
        )
        pct = s["gain"]["relative_count_error"] if written else None
        entire_floor = pre["whole_window_d_min_m"] >= 0.005
        motion_ok = bool(
            first
            and first["sign_to_motion_ms"] <= 100
            and s["begin_ns"] <= first["command_ns"] <= s["end_ns"]
        )
        pass_a = bool(
            motion_ok
            and written
            and writers
            and entire_floor
            and pre["execution_audit_unsafe"] == 0
            and contacts["whole_window_source_verified"]
            and contacts["moving_robot_contact_frames"] == 0
            and elapsed is not None
            and abs(elapsed - 1.957) <= 0.5
        )
        pass_b = bool(
            first
            and written
            and writers
            and pct is not None
            and pct < 0.2
            and entire_floor
            and pre["execution_audit_unsafe"] == 0
            and contacts["whole_window_source_verified"]
            and contacts["moving_robot_contact_frames"] == 0
        )
        rows.append(
            dict(
                token=s["token"],
                reason=s["end_reason"],
                first_owned_nonzero_ns=first.get("command_ns"),
                sign_to_motion_ms=first.get("sign_to_motion_ms"),
                writer_map_delay_s=elapsed,
                target_known=written,
                proofs=writers,
                pose_to_goal_rad=s["closest_q_distance_rad"],
                gain=s["gain"],
                physical_reached_and_held=s["physically_arrived_and_settled"],
                success=pass_a if cell == 16937 else pass_b,
            )
        )
    searches = [e for e in events if e["event"] == "certification"]
    result = dict(
        tag=tag,
        cell=cell,
        archive_sha256=sha(archive),
        spec_sha256=sha(spec),
        d_min_m=pre["whole_window_d_min_m"],
        penetration_upper_m=pre["max_50mm_cube_depth_m"],
        execution_audit_unsafe=pre["execution_audit_unsafe"],
        complete_contacts=contacts["whole_window_source_verified"],
        moving_contact_frames=contacts["moving_robot_contact_frames"],
        benchmark_window=receipt["result"]["benchmark_window"],
        events=events,
        certifier_elapsed_s=[s["elapsed_wall_s"] for s in searches],
        signed=parts,
        sessions=rows,
        raw_packet_writes=pre["confirmed_packets"],
        raw_evidence_file=tag + "_target_rays.json",
        success=any(s["success"] for s in rows),
        directed_result_available=bool(searches),
    )
    save_json(out / (tag + "_h5.json"), result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("tags", nargs="+")
    a = p.parse_args()
    for t in a.tags:
        result = score(a.workspace.resolve(), t, a.spec.resolve())
        print(
            t,
            result["success"],
            len(result["signed"]),
            result["raw_packet_writes"],
            flush=True,
        )
