"""Replay a recorded, reservation-rejected D4 offer and check its raw geometry on the frozen map.

This experiment produces no executable command. The optical target, measured joint
state, trajectory bytes, original transport digest and admission receipt come from
the same real window. The counterfactual owner annotation is reported separately.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from zipfile import ZipFile

import numpy as np

from observation_feasibility import CASE, FrozenObservation, kernel, read, save
from observation_native_replay import OfflineGates
from observation_routes import frozen_imports
from slow_motion_attribution import rows
from slow_motion_solves import trajectories


def prefix_text(row):
    # This byte representation is part of the original C++ offer checksum.
    number = lambda x: format(float(x), ".17g")
    accelerations = ",".join(number(row["field.acceleration" + str(i)]) for i in range(7))
    return (
        '{"schema":1,"session":' + json.dumps(row["field.session"])
        + ',"revision":' + str(int(row["field.revision"]))
        + ',"prefix_s":' + number(row["field.prefix_s"])
        + ',"brake_dt_s":' + number(row["field.brake_dt_s"])
        + ',"brake_steps":' + str(int(row["field.brake_steps"]))
        + ',"acceleration":[' + accelerations + ']}'
    )


def run(root, dest, tag, scratch):
    audit = read(dest / "audits" / (tag + ".json"))
    witnesses = [(c, s, a) for c in audit["chains"] for s in c["steps"] for a in s["admission"]
                 if a["reason"] == "offer_replacement_in_progress" and a.get("audit_started") == "0"]
    if len(witnesses) != 1:
        raise ValueError("Expected one recorded reservation rejection")
    chain, step, admission = witnesses[0]
    raw = int(admission["raw_candidate_stamp_ns"])
    at = int(admission["receipt_ns"])
    if not chain["identity_in_native_grant_and_published_target"] or len(chain["real_blocker_points"]) != 1:
        raise ValueError("A genuine single-target grant is required")
    scene = FrozenObservation(root, dict(tag=tag, at_ns=at, center=chain["real_blocker_points"][0]),
                              kernel(root, scratch), results=dest)
    if scene.archive_sha != audit["archive_sha256"]:
        raise ValueError("The archive changed")
    rt = scene.runtime
    os.environ["ROS_PACKAGE_PATH"] = str(rt / "src") + ":" + os.environ.get("ROS_PACKAGE_PATH", "")
    dist = str(rt / "devel/lib/python3/dist-packages")
    sys.path.insert(0, dist)
    os.environ["PYTHONPATH"] = dist + ":" + os.environ.get("PYTHONPATH", "")
    os.environ["LD_LIBRARY_PATH"] = str(rt / "devel/lib") + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    frozen_imports(scene)
    # The projection uses the new receiver. Native geometry nodes run from the frozen source trial.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/egocentric_arm_planner/scripts"))
    import rospy
    from candidate_admission import payload_sha256
    from optimized_trajectory_continuity_node import OptimizedTrajectoryContinuityNode as Node
    from repair_prefix_contract import chain_owner, parse
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    with ZipFile(scene.archive) as z:
        values = trajectories(z, "raw_candidate_trajectory")[raw]
        source = next(r for r in rows(z, "raw_candidate_trajectory") if int(r["field.header.stamp"]) == raw)
        prefix = max((r for r in rows(z, "repair_prefix_selection") if int(r["%time"]) <= raw),
                     key=lambda r: int(r["%time"]))
    jt = JointTrajectory()
    jt.header.frame_id = source["field.header.frame_id"]
    jt.header.stamp = rospy.Time(0, raw)
    jt.joint_names = [source["field.joint_names" + str(i)] for i in range(7)]
    for v in values:
        jt.points.append(JointTrajectoryPoint(positions=v[:7], velocities=v[7:14], accelerations=v[14:21],
                                              time_from_start=rospy.Duration(0, int(v[21]))))
    original_prefix = prefix_text(prefix)
    if payload_sha256(jt, original_prefix) != admission["payload_sha256"]:
        raise ValueError("Recorded trajectory and original prefix did not reproduce the actual wire digest")
    owner = {k: chain[k] for k in ("request_id","mode_epoch","query_stamp_ns","observation_token","obligation_id","cell")}
    binding = dict(owner, step=step["step"], raw_stamp_ns=raw)
    annotated = original_prefix[:-1] + ',"observation_chain":' + json.dumps(binding, separators=(",", ":")) + '}'
    bound = parse(annotated, allow_observation_chain=True)["observation_chain"]

    def offer(fields):
        node = Node.__new__(Node)
        node._replacement_fence = dict(request_id=chain["request_id"], wall_v2=True,
                                       wall_deadline=time.monotonic()+5., chain_owner=chain_owner(binding))
        node._chain_admission = None
        node._replacement_closed_id = 0
        node._replacement_raw_floor_ns = chain["grant_csv_ros_ns"][-1]
        return node._chain_offer_locked(dict(raw_stamp=raw, observation_chain=fields), "offer", rospy.Time(0, at))

    with contextlib.ExitStack() as stack:
        run_dir = Path(tempfile.mkdtemp(prefix="offer_", dir=scratch))
        gates = OfflineGates(scene, root, dest, run_dir, stack)
        before, after = offer(None), offer(bound)
        if before != admission["reason"] or after is not None:
            raise ValueError("Replayed reservation decision did not match expectation")
        curve = (values[:,21]*1e-9, values[:,:7], values[:,7:14], values[:,14:21])
        archive_geometry = gates.evaluate(curve)
        report = dict(tag=tag, archived_raw_ns=raw, recorded_rejection_ros_ns=at,
                      original_payload_sha256=admission["payload_sha256"], archived_prefix=original_prefix,
                      original_offer_replayed_reason=before, bound_offer_accepted_by_reservation=(after is None),
                      binding=binding, bound_offer_sha256=payload_sha256(jt, annotated), archive_sha256=scene.archive_sha,
                      actual_measured_stamp_ns=scene.joint_ns, measured_start_inf_error_rad=float(max(abs(scene.q0-curve[1][0]))),
                      frozen_map_sha256=scene.grid_sha, geometry=archive_geometry, native=gates.provenance,
                      scope="Counterfactual reservation and separate numerical check of the original raw curve. "
                            "No live prefix construction, tracker, safe issue, or sensor packet is inferred.")
    save(dest / (tag + "_offer_replay.json"), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--scratch", type=Path, required=True)
    a = p.parse_args()
    root, scratch = a.workspace.resolve(), a.scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    run(root, root / CASE / "612_round4/d4", a.tag, scratch)
